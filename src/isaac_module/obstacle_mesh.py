"""Triangle meshes for the obstacle model: load, scale, decimate, serialize.

Pure numpy, no pxr and no trimesh, so it imports and tests without Isaac Sim.
Loading reads files; call it from reconfigure, never from validate_config.

Units: files are read as meters (the convention Viam's mesh loader uses too:
it multiplies PLY and STL vertices by 1000 to get mm). `scale` multiplies
every vertex, so 0.001 turns a millimeter file into meters. The Isaac stage
takes the meters as they are. The ASCII PLY handed to Viam holds the same
meters, because RDK converts them to mm itself; writing mm here would make
the planner's mesh 1000 times too big.
"""

import hashlib
import math
import os
import struct
from dataclasses import dataclass, field
from typing import Any, List, Tuple

import numpy as np

MESH_EXTENSIONS = (".stl", ".obj", ".ply")
DEFAULT_MAX_TRIANGLES = 5000
# a triangle mesh has no thickness: PhysX only sees a body that arrives within
# this distance (plus the body's own offset) of the surface in one step
DEFAULT_MESH_CONTACT_OFFSET_M = 0.02
MIN_MESH_CONTACT_OFFSET_M = 0.001
MAX_MESH_CONTACT_OFFSET_M = 0.1
MIN_MAX_TRIANGLES = 4
# the PLY (about 30 bytes a triangle) is re-sent to viam-server on every config round
MAX_MAX_TRIANGLES = 50_000
# a bound on load and decimation time, not a quality limit
MAX_INPUT_TRIANGLES = 500_000
# ASCII STL and OBJ cost about 250 bytes a triangle; this is a little over the
# 500k-triangle limit, and refuses a huge file before it is read into memory
MAX_FILE_BYTES = 200_000_000


def _too_many(count: int) -> ValueError:
    return ValueError(
        f"{count} triangles; decimate it below {MAX_INPUT_TRIANGLES} first"
    )


@dataclass(frozen=True)
class MeshData:
    """A welded triangle mesh in meters, in the obstacle frame's axes."""

    vertices: Any = field(compare=False, repr=False)  # float32 (n, 3)
    faces: Any = field(compare=False, repr=False)  # int32 (m, 3)
    ply: bytes = field(compare=False, repr=False)  # the ASCII PLY sent to Viam
    digest: str  # identifies file bytes + scale + cap, for compare and logs
    source_triangles: int
    cell_m: float = 0.0  # decimation grid cell, meters; 0 when not decimated

    @property
    def triangle_count(self) -> int:
        return len(self.faces)

    def bounds(self) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        return (
            tuple(float(v) for v in self.vertices.min(axis=0)),
            tuple(float(v) for v in self.vertices.max(axis=0)),
        )


def check_mesh_source(name: str, mesh: Any) -> str:
    """Syntax checks on the `mesh` attribute, with no file access."""
    if not isinstance(mesh, str) or not mesh.strip():
        raise ValueError(f"{name}: mesh must be a file path")
    if "${" in mesh:
        raise ValueError(
            f"{name}: mesh {mesh!r} still contains a ${{...}} placeholder. viam-server "
            "replaces ${packages.<type>.<name>} before the module sees the config and "
            "only logs a failure, so the package is missing, misspelled or not yet "
            "downloaded. Use ${packages.archive.<package name>}/file.stl for a "
            "package of type archive"
        )
    lowered = mesh.lower()
    if lowered.startswith(("http://", "https://")):
        raise ValueError(f"{name}: mesh must be a file path; URLs are not downloaded")
    extension = os.path.splitext(lowered)[1]
    if extension not in MESH_EXTENSIONS:
        raise ValueError(
            f"{name}: mesh must be a .stl, .obj or .ply file, got {mesh!r}"
        )
    if not os.path.isabs(mesh):
        raise ValueError(
            f"{name}: mesh must be an absolute path, got {mesh!r}. A relative path "
            "would resolve against the module's working directory, which changes "
            "with every module version"
        )
    return mesh


def check_scale(name: str, scale: Any) -> float:
    if isinstance(scale, bool) or not isinstance(scale, (int, float)):
        raise ValueError(f"{name}: scale must be a number")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError(f"{name}: scale must be positive")
    return float(scale)


def check_max_triangles(name: str, value: Any) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or int(value) != value
        or not MIN_MAX_TRIANGLES <= value <= MAX_MAX_TRIANGLES
    ):
        raise ValueError(
            f"{name}: max_triangles must be a whole number from "
            f"{MIN_MAX_TRIANGLES} to {MAX_MAX_TRIANGLES}"
        )
    return int(value)


def check_contact_offset(name: str, value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not MIN_MESH_CONTACT_OFFSET_M <= value <= MAX_MESH_CONTACT_OFFSET_M
    ):
        raise ValueError(
            f"{name}: contact_offset_m must be a number from "
            f"{MIN_MESH_CONTACT_OFFSET_M:g} to {MAX_MESH_CONTACT_OFFSET_M:g} (meters)"
        )
    return float(value)


# ---------------------------------------------------------------- loaders


def _triangulate(polygons: List[List[int]]) -> np.ndarray:
    triangles = []
    for polygon in polygons:
        for i in range(1, len(polygon) - 1):
            triangles.append((polygon[0], polygon[i], polygon[i + 1]))
    return np.asarray(triangles, dtype=np.int64).reshape(-1, 3)


def load_stl(data: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """Binary or ASCII STL as (vertices (3m, 3), faces (m, 3)); unwelded."""
    head = data[:1024].lstrip().lower()
    ascii_looking = head.startswith(b"solid") and b"facet" in head
    if len(data) >= 84 and not ascii_looking:
        (count,) = struct.unpack_from("<I", data, 80)
        # RDK accepts a binary file with bytes past the last triangle
        if count > MAX_INPUT_TRIANGLES:
            raise _too_many(count)
        if count > 0 and len(data) >= 84 + 50 * count:
            if len(data) - (84 + 50 * count) >= 50:
                raise ValueError(
                    f"the header says {count} triangles but the file has room for "
                    f"{(len(data) - 84) // 50}; it is corrupt or its count is wrong"
                )
            record = np.dtype(
                [("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")]
            )
            triangles = np.frombuffer(data, dtype=record, count=count, offset=84)
            vertices = triangles["v"].reshape(-1, 3).astype(np.float64)
            return vertices, np.arange(len(vertices)).reshape(-1, 3)
    if not head.startswith(b"solid"):
        raise ValueError("not a valid STL file")
    lowered = data.lower()
    if lowered.count(b"vertex") // 3 > MAX_INPUT_TRIANGLES:
        raise _too_many(lowered.count(b"vertex") // 3)
    if b"endsolid" not in lowered:
        raise ValueError("ASCII STL has no endsolid; the file is cut short")
    values = []
    for line in data.decode("ascii", errors="replace").splitlines():
        parts = line.split()
        if parts and parts[0].lower() == "vertex":
            values.append([float(p) for p in parts[1:4]])
    if not values or len(values) % 3:
        raise ValueError("STL has no triangles")
    vertices = np.asarray(values, dtype=np.float64)
    return vertices, np.arange(len(vertices)).reshape(-1, 3)


def load_obj(data: bytes) -> Tuple[np.ndarray, np.ndarray]:
    if data.count(b"\nf ") + data.count(b"\nF ") > MAX_INPUT_TRIANGLES:
        raise _too_many(data.count(b"\nf "))
    vertices: List[List[float]] = []
    polygons: List[List[int]] = []
    for line in data.decode("utf-8", errors="replace").splitlines():
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "v":
            vertices.append([float(p) for p in parts[1:4]])
        elif parts[0] == "f":
            polygon = []
            for token in parts[1:]:
                index = int(token.split("/")[0])
                if index == 0:
                    raise ValueError("OBJ face index 0 (indices start at 1)")
                polygon.append(index - 1 if index > 0 else len(vertices) + index)
            if len(polygon) >= 3:
                polygons.append(polygon)
    if not vertices or not polygons:
        raise ValueError("OBJ has no faces")
    faces = _triangulate(polygons)
    if faces.min() < 0 or faces.max() >= len(vertices):
        raise ValueError("OBJ face refers to a vertex that does not exist")
    return np.asarray(vertices, dtype=np.float64), faces


_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}  # fmt: skip


def load_ply(data: bytes) -> Tuple[np.ndarray, np.ndarray]:
    """ASCII or binary PLY. Vertex element first, then the face element."""
    marker = data.find(b"end_header")
    if not data.startswith(b"ply") or marker < 0:
        raise ValueError("not a valid PLY file")
    body_start = data.index(b"\n", marker) + 1
    lines = data[:marker].decode("ascii", errors="replace").splitlines()
    fmt = "ascii"
    elements: List[Tuple[str, int, list]] = []
    for line in lines[1:]:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format":
            fmt = parts[1]
        elif parts[0] == "element":
            elements.append((parts[1], int(parts[2]), []))
        elif parts[0] == "property" and elements:
            if parts[1] == "list":
                elements[-1][2].append(("list", parts[4], parts[2], parts[3]))
            else:
                elements[-1][2].append(("scalar", parts[2], parts[1]))
    if not elements or elements[0][0] != "vertex":
        raise ValueError("PLY must list the vertex element first")
    names = [p[1] for p in elements[0][2]]
    if not {"x", "y", "z"} <= set(names):
        raise ValueError("PLY vertices need x, y and z")
    face_element = next((e for e in elements if e[0] == "face"), None)
    if face_element is None or len(elements) > 1 and elements[1][0] != "face":
        raise ValueError("PLY must list the face element right after the vertices")
    _, vertex_count, vertex_props = elements[0]
    _, face_count, face_props = face_element
    if face_count > MAX_INPUT_TRIANGLES or vertex_count > 6 * MAX_INPUT_TRIANGLES:
        raise _too_many(face_count)
    if len(face_props) != 1 or face_props[0][0] != "list":
        raise ValueError("PLY faces must be a single list property")
    _, _, count_type, index_type = face_props[0]
    body = data[body_start:]
    if fmt == "ascii":
        rows = body.decode("ascii", errors="replace").split("\n")
        rows = [r.split() for r in rows if r.strip()]
        if len(rows) < vertex_count + face_count:
            raise ValueError("PLY is truncated")
        column = {n: i for i, n in enumerate(names)}
        vertices = np.asarray(
            [[float(r[column[a]]) for a in "xyz"] for r in rows[:vertex_count]],
            dtype=np.float64,
        )
        polygons = []
        for r in rows[vertex_count : vertex_count + face_count]:
            if len(r) != 1 + int(r[0]):
                raise ValueError(f"face row {' '.join(r)!r} has the wrong number of indices")
            polygons.append([int(i) for i in r[1:]])
        return vertices, _triangulate(polygons)
    if fmt not in ("binary_little_endian", "binary_big_endian"):
        raise ValueError(f"unsupported PLY format {fmt!r}")
    end = "<" if fmt == "binary_little_endian" else ">"
    try:
        vertex_dtype = np.dtype(
            [(p[1], end + _PLY_TYPES[p[2]]) for p in vertex_props if p[0] == "scalar"]
        )
        count_dtype = np.dtype(end + _PLY_TYPES[count_type])
        index_dtype = np.dtype(end + _PLY_TYPES[index_type])
    except KeyError as error:
        raise ValueError(f"unsupported PLY property type {error}") from None
    if any(p[0] != "scalar" for p in vertex_props):
        raise ValueError("PLY vertex list properties are not supported")
    raw = np.frombuffer(body, dtype=vertex_dtype, count=vertex_count)
    vertices = np.stack([raw[a].astype(np.float64) for a in "xyz"], axis=1)
    offset = vertex_count * vertex_dtype.itemsize
    triangle_dtype = np.dtype([("n", count_dtype), ("i", index_dtype, (3,))])
    if len(body) - offset >= face_count * triangle_dtype.itemsize:
        fast = np.frombuffer(body, dtype=triangle_dtype, count=face_count, offset=offset)
        if (fast["n"] == 3).all():
            return vertices, fast["i"].astype(np.int64)
    polygons = []
    for _ in range(face_count):  # mixed polygon sizes
        n = int(np.frombuffer(body, dtype=count_dtype, count=1, offset=offset)[0])
        offset += count_dtype.itemsize
        polygons.append(
            np.frombuffer(body, dtype=index_dtype, count=n, offset=offset).tolist()
        )
        offset += n * index_dtype.itemsize
    return vertices, _triangulate(polygons)


_LOADERS = {".stl": load_stl, ".obj": load_obj, ".ply": load_ply}


# --------------------------------------------------------------- processing


def _areas(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    a, b, c = (vertices[faces[:, k]].astype(np.float64) for k in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def _compact(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    used, inverse = np.unique(faces, return_inverse=True)
    return vertices[used], inverse.reshape(-1, 3)


def drop_degenerate(
    vertices: np.ndarray, faces: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Drop triangles with repeated indices or (near) zero area. The area test
    catches collinear points and vertices that only merge in float32."""
    extent = float(max(vertices.max(axis=0) - vertices.min(axis=0), default=0.0))
    distinct = (
        (faces[:, 0] != faces[:, 1])
        & (faces[:, 1] != faces[:, 2])
        & (faces[:, 0] != faces[:, 2])
    )
    faces = faces[distinct]
    if not len(faces):
        return vertices[:0], faces
    keep = _areas(vertices, faces) > (1e-7 * extent) ** 2
    return _compact(vertices, faces[keep]) if keep.any() else (vertices[:0], faces[:0])


def weld(vertices: np.ndarray, faces: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Merge identical vertices, then drop degenerate and repeated faces."""
    unique, inverse = np.unique(np.round(vertices, 9), axis=0, return_inverse=True)
    faces = inverse.reshape(-1)[faces]
    return drop_degenerate(unique, faces)


LOST_REACH_CELLS = 2.0


def _farthest_from(points: np.ndarray, anchors: np.ndarray) -> float:
    """The largest distance from a point to its nearest anchor."""
    worst = 0.0
    step = max(1, 4_000_000 // max(1, len(anchors)))
    for start in range(0, len(points), step):
        chunk = points[start : start + step]
        d2 = ((chunk[:, None, :] - anchors[None, :, :]) ** 2).sum(axis=2)
        worst = max(worst, float(np.sqrt(d2.min(axis=1).max())))
    return worst


def decimate(
    vertices: np.ndarray, faces: np.ndarray, max_triangles: int
) -> Tuple[np.ndarray, np.ndarray, float]:
    """At most max_triangles faces, by vertex clustering on a grid that is
    coarsened until the cap holds. A cluster's vertex is its members' mean, so
    the result stays within the original bounding box; edges and corners are
    rounded by up to a cell. Winding is kept. Returns (vertices, faces, cell
    size in meters; 0 when under the cap). A part of the mesh thinner than a
    cell would vanish without a trace, so that raises ValueError instead."""
    if len(faces) <= max_triangles:
        return vertices, faces, 0.0
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    extent = float(max(hi - lo))
    if extent <= 0:
        raise ValueError("mesh has no volume")
    cells = 256
    while True:
        index = np.minimum(
            ((vertices - lo) / extent * cells).astype(np.int64), cells - 1
        )
        key = (index[:, 0] * cells + index[:, 1]) * cells + index[:, 2]
        _, cluster, counts = np.unique(key, return_inverse=True, return_counts=True)
        cluster = cluster.reshape(-1)
        merged = np.zeros((len(counts), 3))
        for axis in range(3):
            merged[:, axis] = np.bincount(
                cluster, weights=vertices[:, axis], minlength=len(counts)
            )
        merged /= counts[:, None]
        mapped = cluster[faces]
        keep = (
            (mapped[:, 0] != mapped[:, 1])
            & (mapped[:, 1] != mapped[:, 2])
            & (mapped[:, 0] != mapped[:, 2])
        )
        mapped = mapped[keep]
        if len(mapped):
            _, first = np.unique(np.sort(mapped, axis=1), axis=0, return_index=True)
            mapped = mapped[np.sort(first)]
        if len(mapped) <= max_triangles or cells <= 1:
            break
        cells = max(1, int(cells * 0.85) if cells > 8 else cells - 1)
    cell = extent / cells
    if not len(mapped):
        raise ValueError(
            f"decimation to {max_triangles} triangles (cell {cell * 1000:.1f} mm) "
            "left no triangles; raise max_triangles"
        )
    # A source vertex whose cluster has no surviving face is "lost". Most are
    # harmless: a corner whose neighbours all fell in one other cell still has
    # that cell's surface within a cell or two. Only a vertex far from every
    # surviving vertex means a whole part (a thin rod, a fin) is gone.
    surviving = np.unique(mapped)
    lost = vertices[~np.isin(cluster, surviving)]
    if len(lost):
        reach = _farthest_from(lost, merged[surviving])
        if reach > LOST_REACH_CELLS * cell:
            raise ValueError(
                f"decimation to {max_triangles} triangles uses a {cell * 1000:.1f} mm "
                f"grid and would delete a thin part of the mesh (it would lose "
                f"material {reach * 1000:.0f} mm from what is left). Raise "
                "max_triangles or simplify the file"
            )
    out_vertices, out_faces = _compact(merged, mapped)
    return out_vertices, out_faces, cell


def ply_ascii_bytes(vertices: np.ndarray, faces: np.ndarray) -> bytes:
    """An ASCII PLY triangle mesh. RDK's PLY reader (goply) reads only ASCII,
    so a binary PLY is dropped by the planner. Vertices are meters; RDK
    multiplies them by 1000."""
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(vertices)}",
        "property float x",
        "property float y",
        "property float z",
        f"element face {len(faces)}",
        "property list uchar int vertex_indices",
        "end_header",
        *(f"{x:.9g} {y:.9g} {z:.9g}" for x, y, z in vertices.tolist()),
        *(f"3 {a} {b} {c}" for a, b, c in faces.tolist()),
    ]
    return ("\n".join(lines) + "\n").encode("ascii")


def load_mesh(path: str, scale: float, max_triangles: int) -> MeshData:
    """Read, scale to meters, weld, decimate to max_triangles and serialize.
    Raises ValueError (missing file, bad contents). Reads the file: not for
    validate_config."""
    extension = os.path.splitext(path.lower())[1]
    if extension not in _LOADERS:
        raise ValueError(f"mesh must be a .stl, .obj or .ply file, got {path!r}")
    try:
        size = os.path.getsize(path)
        if size > MAX_FILE_BYTES:
            raise ValueError(
                f"mesh {path!r} is {size / 1e6:.0f} MB; the limit is "
                f"{MAX_FILE_BYTES / 1e6:.0f} MB. Decimate it first"
            )
        with open(path, "rb") as handle:
            data = handle.read()
    except OSError as error:
        raise ValueError(f"cannot read mesh {path!r}: {error.strerror or error}") from None
    try:
        vertices, faces = _LOADERS[extension](data.removeprefix(b"\xef\xbb\xbf"))
        faces = np.asarray(faces, dtype=np.int64)
        if len(faces) > MAX_INPUT_TRIANGLES:
            raise _too_many(len(faces))
        if faces.size and (faces.min() < 0 or faces.max() >= len(vertices)):
            raise ValueError("a face refers to a vertex that does not exist")
        vertices = vertices * scale
        if not np.isfinite(vertices).all():
            raise ValueError("non-finite vertices")
        vertices, faces = weld(vertices, faces)
        if not len(faces):
            raise ValueError("no triangles with area")
        source_triangles = len(faces)
        vertices, faces, cell = decimate(vertices, faces, max_triangles)
        vertices = vertices.astype(np.float32)
        vertices, faces = drop_degenerate(vertices, faces)
        if not len(faces):
            raise ValueError("no triangles with area after decimation")
    except (ValueError, IndexError, OverflowError, struct.error) as error:
        raise ValueError(f"cannot load mesh {path!r}: {error}") from None
    faces = faces.astype(np.int32)
    digest = hashlib.sha256(
        data + repr((scale, max_triangles)).encode()
    ).hexdigest()[:16]
    return MeshData(
        vertices=vertices,
        faces=faces,
        ply=ply_ascii_bytes(vertices, faces),
        digest=digest,
        source_triangles=source_triangles,
        cell_m=cell,
    )
