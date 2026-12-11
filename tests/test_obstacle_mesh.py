import asyncio
import math
import struct
import threading

import numpy as np
import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module import obstacle_mesh
from isaac_module.models.obstacle import IsaacObstacle, parse_obstacle
from isaac_module.models.world import IsaacWorld
from isaac_module.obstacle_mesh import (
    decimate,
    load_mesh,
    ply_ascii_bytes,
    weld,
)
from isaac_module.sim_manager import SimManager
from isaac_module.world_state import ply_bytes

# ----------------------------------------------------------------- fixtures

CUBE_VERTICES = np.array(
    [[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], dtype=float
)
# outward-facing triangles of the unit cube (vertex index = x + 2y + 4z)
CUBE_FACES = np.array(
    [
        (0, 2, 1), (1, 2, 3),  # z=0
        (4, 5, 6), (5, 7, 6),  # z=1
        (0, 1, 4), (1, 5, 4),  # y=0
        (2, 6, 3), (3, 6, 7),  # y=1
        (0, 4, 2), (2, 4, 6),  # x=0
        (1, 3, 5), (3, 7, 5),  # x=1
    ]
)  # fmt: skip


def cube(side=1.0, origin=(0.0, 0.0, 0.0)):
    return CUBE_VERTICES * side + np.asarray(origin), CUBE_FACES


def stl_binary(vertices, faces, trailing=b"", header=b"x" * 80):
    out = bytearray(header + struct.pack("<I", len(faces)))
    for f in faces:
        out += struct.pack("<3f", 0, 0, 0)
        for i in f:
            out += struct.pack("<3f", *vertices[i])
        out += b"\0\0"
    return bytes(out) + trailing


def stl_ascii(vertices, faces):
    lines = ["solid t"]
    for f in faces:
        lines.append("facet normal 0 0 0\n outer loop")
        lines += [f" vertex {vertices[i][0]!r} {vertices[i][1]!r} {vertices[i][2]!r}" for i in f]
        lines.append(" endloop\nendfacet")
    lines.append("endsolid t")
    return "\n".join(lines).encode()


def obj_text(vertices, faces, style="plain"):
    lines = ["# cube"] + [f"v {x!r} {y!r} {z!r}" for x, y, z in vertices]
    if style == "negative":
        n = len(vertices)
        lines += ["f " + " ".join(str(i - n) for i in f) for f in faces]
    elif style == "slashes":
        lines += ["vn 0 0 1", "vt 0 0"]
        lines += ["f " + " ".join(f"{i + 1}/1/1" for i in f) for f in faces]
    else:
        lines += ["f " + " ".join(str(i + 1) for i in f) for f in faces]
    return "\n".join(lines).encode()


def ply_ascii_file(vertices, faces):
    return ply_ascii_bytes(np.asarray(vertices), np.asarray(faces))


def ply_binary_file(vertices, faces, endian="<"):
    name = "little" if endian == "<" else "big"
    header = (
        f"ply\nformat binary_{name}_endian 1.0\nelement vertex {len(vertices)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(faces)}\nproperty list uchar int vertex_indices\nend_header\n"
    ).encode()
    body = b"".join(struct.pack(endian + "3f", *v) for v in vertices)
    body += b"".join(struct.pack(endian + "B3i", 3, *f) for f in faces)
    return header + body


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    return str(path)


def sphere(radius=0.5, n=60):
    """A closed UV sphere with about 2*n*n triangles."""
    vertices = [(0, 0, radius)]
    for i in range(1, n):
        theta = math.pi * i / n
        for j in range(2 * n):
            phi = math.pi * j / n
            vertices.append(
                (
                    radius * math.sin(theta) * math.cos(phi),
                    radius * math.sin(theta) * math.sin(phi),
                    radius * math.cos(theta),
                )
            )
    vertices.append((0, 0, -radius))
    south = len(vertices) - 1
    ring = lambda i, j: 1 + (i - 1) * 2 * n + j % (2 * n)
    faces = [(0, ring(1, j), ring(1, j + 1)) for j in range(2 * n)]
    for i in range(1, n - 1):
        for j in range(2 * n):
            a, b, c, d = ring(i, j), ring(i, j + 1), ring(i + 1, j), ring(i + 1, j + 1)
            faces += [(a, c, b), (b, c, d)]
    faces += [(ring(n - 1, j + 1), ring(n - 1, j), south) for j in range(2 * n)]
    return np.array(vertices), np.array(faces)


def areas(vertices, faces):
    a, b, c = (vertices[faces[:, k]].astype(float) for k in range(3))
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)


def parse_ply_ascii(data: bytes):
    """A strict, independent ASCII PLY reader, like the one RDK uses."""
    text = data.decode("ascii")
    head, _, body = text.partition("end_header\n")
    lines = head.splitlines()
    assert lines[0] == "ply" and lines[1] == "format ascii 1.0"
    counts = {}
    for line in lines[2:]:
        if line.startswith("element"):
            _, name, n = line.split()
            counts[name] = int(n)
    rows = body.splitlines()
    assert len(rows) == counts["vertex"] + counts["face"]
    vertices = np.array([[float(v) for v in r.split()] for r in rows[: counts["vertex"]]])
    assert vertices.shape == (counts["vertex"], 3)
    faces = []
    for row in rows[counts["vertex"] :]:
        parts = row.split()
        assert parts[0] == "3" and len(parts) == 4
        faces.append([int(p) for p in parts[1:]])
    faces = np.array(faces)
    assert faces.min() >= 0 and faces.max() < len(vertices)
    return vertices, faces


# ------------------------------------------------------------------- config


def _config(name="bin", attrs=None, x=0.0):
    cfg = ComponentConfig(
        name=name,
        attributes=dict_to_struct({"world": "sim-world", **(attrs or {})}),
    )
    cfg.frame.parent = "world"
    cfg.frame.translation.x = x
    return cfg


# ------------------------------------------------------------------- parsing


def test_mesh_attributes_parse_without_touching_the_file():
    cfg = _config(attrs={"mesh": "/no/such/part.stl", "scale": 0.001, "max_triangles": 300})
    cfg.frame.translation.x = 400
    spec = parse_obstacle(cfg)  # the file does not exist: no I/O here
    assert (spec.kind, spec.size) == ("mesh", ())
    assert (spec.mesh_path, spec.mesh_scale, spec.max_triangles) == ("/no/such/part.stl", 0.001, 300)
    assert spec.mesh is None
    assert spec.position == pytest.approx((0.4, 0, 0))
    assert IsaacObstacle.validate_config(cfg) == (["sim-world"], [])


def test_defaults_and_pose_is_the_frame_pose():
    cfg = _config(attrs={"mesh": "/m/a.PLY"})
    cfg.frame.orientation.euler_angles.yaw = math.pi / 2
    spec = parse_obstacle(cfg)
    assert (spec.mesh_scale, spec.max_triangles) == (1.0, 5000)
    assert spec.contact_offset_m == 0.02
    w, _, _, z = spec.orientation_wxyz
    assert 2 * math.atan2(z, w) == pytest.approx(math.pi / 2)


@pytest.mark.parametrize(
    "attrs, message",
    [
        ({"mesh": "${packages.archive.bins}/a.stl"}, r"placeholder"),
        ({"mesh": "${packages.bins}/a.stl"}, r"\$\{packages"),
        ({"mesh": "/m/a.step"}, r"\.stl, \.obj or \.ply"),
        ({"mesh": "/m/a.usd"}, r"\.stl, \.obj or \.ply"),
        ({"mesh": "https://x.org/a.stl"}, "URLs are not downloaded"),
        ({"mesh": "meshes/a.stl"}, "absolute path"),
        ({"mesh": ""}, "file path"),
        ({"mesh": 7}, "file path"),
        ({"mesh": "/m/a.stl", "scale": 0}, "scale must be positive"),
        ({"mesh": "/m/a.stl", "scale": -1}, "scale must be positive"),
        ({"mesh": "/m/a.stl", "scale": True}, "scale must be a number"),
        ({"mesh": "/m/a.stl", "scale": "1"}, "scale must be a number"),
        ({"mesh": "/m/a.stl", "max_triangles": 3}, "max_triangles"),
        ({"mesh": "/m/a.stl", "max_triangles": 1.5}, "max_triangles"),
        ({"mesh": "/m/a.stl", "max_triangles": True}, "max_triangles"),
        ({"mesh": "/m/a.stl", "max_triangles": 10**9}, "max_triangles"),
        ({"mesh": "/m/a.stl", "visual_material": "wood"}, "visual_material"),
        ({"scale": 2}, "go with the mesh attribute"),
        ({"max_triangles": 100}, "go with the mesh attribute"),
        ({"contact_offset_m": 0.02}, "go with the mesh attribute"),
        ({"mesh": "/m/a.stl", "contact_offset_m": 0}, "contact_offset_m"),
        ({"mesh": "/m/a.stl", "contact_offset_m": 0.0005}, "contact_offset_m"),
        ({"mesh": "/m/a.stl", "contact_offset_m": 0.5}, "contact_offset_m"),
        ({"mesh": "/m/a.stl", "contact_offset_m": float("nan")}, "contact_offset_m"),
        ({"mesh": "/m/a.stl", "contact_offset_m": "0.02"}, "contact_offset_m"),
        ({"mesh": "/m/a.stl", "contact_offset_m": True}, "contact_offset_m"),
    ],
)
def test_invalid_mesh_attributes(attrs, message):
    with pytest.raises(ValueError, match=message):
        IsaacObstacle.validate_config(_config(attrs=attrs))


def test_geometry_and_mesh_are_mutually_exclusive():
    cfg = _config(attrs={"mesh": "/m/a.stl"})
    cfg.frame.geometry.box.dims_mm.x = cfg.frame.geometry.box.dims_mm.y = 10
    cfg.frame.geometry.box.dims_mm.z = 10
    with pytest.raises(ValueError, match="not both"):
        parse_obstacle(cfg)


def test_a_mesh_inside_frame_geometry_points_at_the_attribute():
    cfg = _config()
    cfg.frame.geometry.mesh.content_type = "ply"
    with pytest.raises(ValueError, match="mesh attribute"):
        parse_obstacle(cfg)


def test_a_literal_placeholder_is_refused_on_reconfigure_too():
    with pytest.raises(ValueError, match="placeholder"):
        IsaacObstacle.new(_config(attrs={"mesh": "${packages.archive.x}/a.stl"}), {})


def test_primitive_specs_are_unchanged():
    cfg = _config()
    cfg.frame.geometry.box.dims_mm.x = 600
    cfg.frame.geometry.box.dims_mm.y = 800
    cfg.frame.geometry.box.dims_mm.z = 20
    spec = parse_obstacle(cfg)
    assert spec.kind == "box"
    assert (spec.mesh, spec.mesh_path, spec.mesh_digest) == (None, None, None)
    assert spec.max_triangles == 5000
    assert obstacle_mesh.load_mesh is not None


# ------------------------------------------------------------------- loading


FORMATS = {
    "stl_binary": ("a.stl", lambda v, f: stl_binary(v, f)),
    "stl_binary_trailing": ("a.stl", lambda v, f: stl_binary(v, f, trailing=b"\0\0")),
    "stl_binary_solid_header": (
        "a.stl",
        lambda v, f: stl_binary(v, f, header=b"solid binary".ljust(80, b" ")),
    ),
    "stl_ascii": ("a.stl", stl_ascii),
    "obj": ("a.obj", obj_text),
    "obj_negative": ("a.obj", lambda v, f: obj_text(v, f, "negative")),
    "obj_slashes": ("a.obj", lambda v, f: obj_text(v, f, "slashes")),
    "ply_ascii": ("a.ply", ply_ascii_file),
    "ply_binary_le": ("a.ply", ply_binary_file),
    "ply_binary_be": ("a.ply", lambda v, f: ply_binary_file(v, f, ">")),
}


@pytest.mark.parametrize("fmt", FORMATS)
def test_each_format_loads_a_unit_cube(tmp_path, fmt):
    name, build = FORMATS[fmt]
    mesh = load_mesh(write(tmp_path, name, build(*cube(0.1))), 1.0, 5000)
    assert (len(mesh.vertices), mesh.triangle_count) == (8, 12)
    lo, hi = mesh.bounds()
    assert lo == pytest.approx((0, 0, 0), abs=1e-6)
    assert hi == pytest.approx((0.1, 0.1, 0.1), abs=1e-6)
    assert mesh.cell_m == 0.0


def test_obj_quads_are_split_into_triangles(tmp_path):
    text = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\nf 1 2 3 4\n"
    mesh = load_mesh(write(tmp_path, "q.obj", text), 1.0, 5000)
    assert mesh.triangle_count == 2


def test_ply_with_quad_and_extra_vertex_properties(tmp_path):
    text = (
        b"ply\r\nformat ascii 1.0\r\ncomment hi\r\nelement vertex 4\r\n"
        b"property float nx\r\nproperty float x\r\nproperty float y\r\nproperty float z\r\n"
        b"element face 1\r\nproperty list uchar int vertex_index\r\nend_header\r\n"
        b"9 0 0 0\r\n9 1 0 0\r\n9 1 1 0\r\n9 0 1 0\r\n4 0 1 2 3\r\n"
    )
    mesh = load_mesh(write(tmp_path, "q.ply", text), 1.0, 5000)
    assert mesh.triangle_count == 2
    assert mesh.bounds()[1] == pytest.approx((1, 1, 0))


@pytest.mark.parametrize("fmt", ["stl_binary", "stl_ascii", "obj", "ply_ascii", "ply_binary_le"])
def test_loaders_agree_with_trimesh(tmp_path, fmt):
    trimesh = pytest.importorskip("trimesh")
    v, f = sphere(0.3, 8)
    name, build = FORMATS[fmt]
    path = write(tmp_path, name, build(v, f))
    ours = load_mesh(path, 1.0, 50000)
    theirs = trimesh.load(path, force="mesh", process=True)
    assert ours.triangle_count == len(theirs.faces)
    assert np.allclose(ours.vertices.min(axis=0), theirs.bounds[0], atol=1e-5)
    assert np.allclose(ours.vertices.max(axis=0), theirs.bounds[1], atol=1e-5)


@pytest.mark.parametrize(
    "name, data, message",
    [
        ("a.stl", b"", "cannot load mesh"),
        ("a.stl", b"hello", "not a valid STL"),
        ("a.stl", stl_binary(*cube())[:-60], "not a valid STL"),
        ("a.obj", b"v 0 0 0\n", "no faces"),
        ("a.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 0 1 2\n", "index 0"),
        ("a.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 9\n", "does not exist"),
        ("a.obj", b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 -9\n", "does not exist"),
        ("a.ply", b"nope", "not a valid PLY"),
        (
            "a.ply",
            (
                b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
                b"property float z\nelement face 1\nproperty list uchar int vertex_indices\n"
                b"end_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 9\n"
            ),
            "does not exist",
        ),
        (
            "a.ply",
            (
                b"ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\n"
                b"property float z\nelement face 1\nproperty list uchar int vertex_indices\n"
                b"end_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 -1\n"
            ),
            "does not exist",
        ),
        ("a.stl", stl_binary(np.array([[0, 0, 0], [1, 0, 0], [float("nan"), 1, 0]]), [(0, 1, 2)]), "non-finite"),
        ("a.stl", stl_binary(np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]]), [(0, 1, 2)]), "no triangles with area"),
    ],
)
def test_bad_files_raise_value_error_naming_the_file(tmp_path, name, data, message):
    path = write(tmp_path, name, data)
    with pytest.raises(ValueError, match=message) as info:
        load_mesh(path, 1.0, 5000)
    assert path in str(info.value)


def test_missing_file(tmp_path):
    with pytest.raises(ValueError, match="cannot read mesh"):
        load_mesh(str(tmp_path / "gone.stl"), 1.0, 5000)


def test_zero_area_triangles_are_dropped(tmp_path):
    v, f = cube()
    v = np.vstack([v, [[2, 0, 0], [3, 0, 0], [4, 0, 0]]])  # a collinear triangle
    f = np.vstack([f, [(8, 9, 10)]])
    mesh = load_mesh(write(tmp_path, "a.stl", stl_binary(v, f)), 1.0, 5000)
    assert mesh.triangle_count == 12
    assert (areas(mesh.vertices, mesh.faces) > 0).all()


def test_vertices_that_only_merge_in_float32_leave_no_sliver(tmp_path):
    v, f = cube(1000.0)
    v = np.vstack([v, v[0] + [1e-5, 0, 0], v[1] + [0, 0, 0]])  # a 1e-5 sliver on a 1 km part
    f = np.vstack([f, [(0, 1, 8)]])
    mesh = load_mesh(write(tmp_path, "a.stl", stl_binary(v, f)), 1.0, 5000)
    assert (areas(mesh.vertices, mesh.faces) > 1e-6).all()


# --------------------------------------------------------------------- units


def test_files_are_meters_and_scale_converts_millimeters(tmp_path):
    meters = load_mesh(write(tmp_path, "m.stl", stl_binary(*cube(0.2))), 1.0, 5000)
    mm = load_mesh(write(tmp_path, "mm.stl", stl_binary(*cube(200.0))), 0.001, 5000)
    for mesh in (meters, mm):
        lo, hi = mesh.bounds()
        assert np.subtract(hi, lo) == pytest.approx((0.2, 0.2, 0.2), abs=1e-6)
    assert meters.digest != mm.digest


def test_the_ply_holds_the_stage_meters_and_rdk_would_read_mm(tmp_path):
    mesh = load_mesh(write(tmp_path, "m.stl", stl_binary(*cube(0.2))), 1.0, 5000)
    vertices, faces = parse_ply_ascii(mesh.ply)
    assert vertices.max() == pytest.approx(0.2)
    assert vertices.max() * 1000 == pytest.approx(200.0)  # RDK's x1000: a 200 mm cube
    assert np.allclose(vertices, mesh.vertices, atol=1e-6)
    assert (faces == mesh.faces).all()


# ------------------------------------------------------------------- PLY out


def test_ascii_ply_round_trips_through_an_independent_parser():
    v, f = cube(0.37)
    data = ply_ascii_bytes(v.astype(np.float32), f)
    assert data.startswith(b"ply\nformat ascii 1.0\n")
    pv, pf = parse_ply_ascii(data)
    assert np.allclose(pv, v, atol=1e-6) and (pf == f).all()


def test_the_binary_store_ply_is_not_something_this_parser_or_goply_reads():
    v, f = cube()
    with pytest.raises((AssertionError, UnicodeDecodeError)):
        parse_ply_ascii(ply_bytes(v.tolist(), f.tolist()))


def test_small_values_keep_their_precision_and_parse():
    v = np.array([[0, 0, 0], [1.234e-5, 0, 0], [0, 1.234e-5, 0]], dtype=np.float32)
    pv, _ = parse_ply_ascii(ply_ascii_bytes(v, np.array([[0, 1, 2]])))
    assert pv[1, 0] == pytest.approx(1.234e-5, rel=1e-5)


# -------------------------------------------------------------- decimation


def test_decimation_honours_the_cap_and_keeps_the_bounds(tmp_path):
    v, f = sphere(0.5, 60)  # about 7000 triangles
    assert len(f) > 5000
    mesh = load_mesh(write(tmp_path, "s.stl", stl_binary(v, f)), 1.0, 1000)
    assert 100 < mesh.triangle_count <= 1000
    assert mesh.source_triangles == len(f)
    assert mesh.cell_m > 0
    lo, hi = mesh.bounds()
    assert np.allclose(lo, -0.5, atol=0.03) and np.allclose(hi, 0.5, atol=0.03)
    assert mesh.vertices.min() >= -0.5 - 1e-6 and mesh.vertices.max() <= 0.5 + 1e-6
    assert (areas(mesh.vertices, mesh.faces) > 0).all()
    assert mesh.faces.min() >= 0 and mesh.faces.max() < len(mesh.vertices)
    assert len(parse_ply_ascii(mesh.ply)[1]) == mesh.triangle_count


def test_decimation_keeps_the_winding(tmp_path):
    v, f = sphere(0.5, 40)
    mesh = load_mesh(write(tmp_path, "s.stl", stl_binary(v, f)), 1.0, 800)
    a, b, c = (mesh.vertices[mesh.faces[:, k]].astype(float) for k in range(3))
    normals = np.cross(b - a, c - a)
    centers = (a + b + c) / 3
    assert (np.einsum("ij,ij->i", normals, centers) > 0).mean() > 0.99  # outward


def test_a_mesh_under_the_cap_is_untouched(tmp_path):
    v, f = cube()
    mesh = load_mesh(write(tmp_path, "a.stl", stl_binary(v, f)), 1.0, 5000)
    assert mesh.triangle_count == 12 and mesh.cell_m == 0.0


def test_the_cap_is_hit_even_when_it_takes_several_coarsenings():
    v, f = sphere(0.5, 70)
    v, f = weld(v, f)
    for cap in (4000, 900, 60):
        dv, df, cell = decimate(v, f, cap)
        assert 0 < len(df) <= cap and cell > 0


def test_a_thin_part_that_decimation_would_delete_is_an_error(tmp_path):
    # a 10 mm x 1 m rod standing beside a 0.3 m block, plus enough triangles to need a cap
    bv, bf = cube(0.3, (0.6, 0, 0))
    sv, sf = sphere(0.1, 50)
    sv = sv + [0.6, 1.5, 0.15]
    rv, rf = cube(1.0)
    rv = rv * [0.01, 0.01, 1.0] + [0.0, 0.0, 0.0]
    vertices = np.vstack([bv, sv, rv])
    faces = np.vstack([bf, sf + len(bv), rf + len(bv) + len(sv)])
    path = write(tmp_path, "rod.stl", stl_binary(vertices, faces))
    with pytest.raises(ValueError, match="thin part") as info:
        load_mesh(path, 1.0, 400)
    assert "mm grid" in str(info.value) and "max_triangles" in str(info.value)


def test_oversized_input_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(obstacle_mesh, "MAX_INPUT_TRIANGLES", 10)
    with pytest.raises(ValueError, match="decimate it below"):
        load_mesh(write(tmp_path, "a.stl", stl_binary(*sphere(0.5, 6))), 1.0, 5000)


def test_the_digest_follows_content_scale_and_cap(tmp_path):
    path = write(tmp_path, "a.stl", stl_binary(*cube()))
    a = load_mesh(path, 1.0, 5000)
    assert a.digest == load_mesh(path, 1.0, 5000).digest
    assert a.digest != load_mesh(path, 2.0, 5000).digest
    assert a.digest != load_mesh(path, 1.0, 4000).digest
    other = write(tmp_path, "b.stl", stl_binary(*cube(2.0)))
    assert a.digest != load_mesh(other, 1.0, 5000).digest


# -------------------------------------------------------------- mock sim


@pytest.fixture(scope="module")
def sim():
    previous = SimManager._instance
    manager = SimManager()
    SimManager._instance = manager
    thread = threading.Thread(target=manager.main_loop, daemon=True)
    thread.start()
    IsaacWorld.new(
        ComponentConfig(name="sim-world", attributes=dict_to_struct({"mock": True})), {}
    )
    yield manager
    manager.request_stop()
    thread.join(timeout=5)
    SimManager._instance = previous


def test_lifecycle_reports_the_same_mesh_to_the_planner(sim, tmp_path):
    path = write(tmp_path, "a.stl", stl_binary(*cube(0.2)))
    obstacle = IsaacObstacle.new(_config("bin", {"mesh": path}, x=400), {})
    spec = sim.obstacle_specs()["bin"]
    assert spec.kind == "mesh" and spec.mesh.triangle_count == 12
    assert spec.position == pytest.approx((0.4, 0, 0))
    assert spec.mesh_digest == spec.mesh.digest

    (geometry,) = asyncio.run(obstacle.get_geometries())
    assert geometry.label == "bin"
    assert geometry.WhichOneof("geometry_type") == "mesh"
    assert geometry.mesh.content_type == "ply"
    assert (geometry.center.o_x, geometry.center.o_y, geometry.center.o_z) == (0, 0, 1)
    vertices, faces = parse_ply_ascii(geometry.mesh.mesh)
    assert vertices.max() == pytest.approx(0.2)
    assert np.allclose(vertices, spec.mesh.vertices, atol=1e-6)  # one mesh for both

    asyncio.run(obstacle.close())
    assert "bin" not in sim.obstacle_specs()


def test_a_bad_mesh_fails_that_component_before_the_stage_is_touched(sim, tmp_path):
    with pytest.raises(ValueError, match="cannot read mesh"):
        IsaacObstacle.new(_config("ghost", {"mesh": str(tmp_path / "no.stl")}), {})
    assert "ghost" not in sim.obstacle_specs()


def test_a_changed_file_is_a_changed_spec(sim, tmp_path):
    path = tmp_path / "a.stl"
    path.write_bytes(stl_binary(*cube(0.2)))
    first = IsaacObstacle.new(_config("flux", {"mesh": str(path)}), {})
    before = sim.obstacle_specs()["flux"]
    path.write_bytes(stl_binary(*cube(0.3)))
    second = IsaacObstacle.new(_config("flux", {"mesh": str(path)}), {})
    after = sim.obstacle_specs()["flux"]
    assert before != after
    asyncio.run(first.close())
    asyncio.run(second.close())


# -------------------------------------------------------------- the stage


@pytest.fixture
def stage_manager(monkeypatch):
    import sys
    from types import SimpleNamespace

    pytest.importorskip("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    class FakePhysxCollisionAPI:
        def __init__(self, prim):
            self.path = str(prim.GetPath())

        @classmethod
        def Apply(cls, prim):
            return cls(prim)

        def CreateRestOffsetAttr(self, value):
            self.offsets[(self.path, "rest")] = value

        def CreateContactOffsetAttr(self, value):
            self.offsets[(self.path, "contact")] = value

    FakePhysxCollisionAPI.offsets = {}
    monkeypatch.setitem(
        sys.modules,
        "pxr",
        SimpleNamespace(
            Gf=Gf, Sdf=Sdf, Usd=Usd, UsdGeom=UsdGeom, UsdPhysics=UsdPhysics,
            UsdShade=UsdShade,
            PhysxSchema=SimpleNamespace(PhysxCollisionAPI=FakePhysxCollisionAPI),
        ),
    )  # fmt: skip
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    manager = SimManager()
    manager.world = SimpleNamespace(stage=stage)
    manager._isaac = SimpleNamespace(get_prim_at_path=stage.GetPrimAtPath)
    return manager, stage, FakePhysxCollisionAPI.offsets


def _spec(tmp_path, attrs=None, cube_side=0.2, **frame):
    path = write(tmp_path, "a.stl", stl_binary(*cube(cube_side)))
    cfg = _config("bin", {"mesh": path, **(attrs or {})})
    for key, value in frame.items():
        setattr(cfg.frame.translation, key, value)
    from isaac_module.models.obstacle import load_obstacle_mesh

    return load_obstacle_mesh(parse_obstacle(cfg))


def test_a_mesh_obstacle_is_a_static_triangle_collider(stage_manager, tmp_path):
    from pxr import Usd, UsdGeom, UsdPhysics

    manager, stage, offsets = stage_manager
    cfg_spec = _spec(tmp_path, x=400, z=100)
    manager._author_obstacle(cfg_spec)

    path = "/World/Obstacles/bin"
    prim = stage.GetPrimAtPath(path)
    assert prim.GetTypeName() == "Mesh"
    mesh = UsdGeom.Mesh(prim)
    assert len(mesh.GetPointsAttr().Get()) == 8
    assert list(mesh.GetFaceVertexCountsAttr().Get()) == [3] * 12
    assert len(mesh.GetFaceVertexIndicesAttr().Get()) == 36
    assert mesh.GetSubdivisionSchemeAttr().Get() == "none"
    assert mesh.GetDoubleSidedAttr().Get() is True
    assert mesh.GetExtentAttr().Get()[1] == pytest.approx((0.2, 0.2, 0.2))

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    assert tuple(box.GetMin()) == pytest.approx((0.4, 0, 0.1), abs=1e-6)
    assert tuple(box.GetMax()) == pytest.approx((0.6, 0.2, 0.3), abs=1e-6)

    assert prim.HasAPI(UsdPhysics.CollisionAPI)
    assert prim.HasAPI(UsdPhysics.MeshCollisionAPI)
    assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "none"
    assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)
    # a mesh has no thickness: it sees a body from further away; the rest offset
    # (the resting height) is the same as for every other collider
    assert offsets == {(path, "rest"): 0.0, (path, "contact"): 0.02}


def test_a_mesh_contact_offset_follows_the_attribute(stage_manager, tmp_path):
    manager, stage, offsets = stage_manager
    manager._author_obstacle(_spec(tmp_path, {"contact_offset_m": 0.05}))
    assert offsets == {
        ("/World/Obstacles/bin", "rest"): 0.0,
        ("/World/Obstacles/bin", "contact"): 0.05,
    }


def test_the_contact_offset_is_part_of_the_spec(tmp_path):
    assert _spec(tmp_path) != _spec(tmp_path, {"contact_offset_m": 0.04})


def test_primitives_keep_the_grasp_contact_offset(stage_manager):
    manager, stage, offsets = stage_manager
    cfg = _config("blk")
    cfg.frame.geometry.box.dims_mm.x = cfg.frame.geometry.box.dims_mm.y = 100
    cfg.frame.geometry.box.dims_mm.z = 100
    manager._author_obstacle(parse_obstacle(cfg))
    assert offsets == {
        ("/World/Obstacles/blk", "rest"): 0.0,
        ("/World/Obstacles/blk", "contact"): 0.001,
    }


def test_primitives_get_no_mesh_collision_api(stage_manager):
    from pxr import UsdPhysics

    manager, stage, _ = stage_manager
    cfg = _config("blk")
    cfg.frame.geometry.box.dims_mm.x = cfg.frame.geometry.box.dims_mm.y = 100
    cfg.frame.geometry.box.dims_mm.z = 100
    manager._author_obstacle(parse_obstacle(cfg))
    assert not stage.GetPrimAtPath("/World/Obstacles/blk").HasAPI(UsdPhysics.MeshCollisionAPI)


def test_a_mesh_rebuilds_in_place_as_a_box_and_removes_cleanly(stage_manager, tmp_path):
    manager, stage, _ = stage_manager
    manager._booted.set()
    manager.mock = False
    manager.run = lambda fn, timeout=30.0: fn()
    token = manager.add_obstacle(_spec(tmp_path))
    assert stage.GetPrimAtPath("/World/Obstacles/bin").GetTypeName() == "Mesh"
    cfg = _config("bin")
    cfg.frame.geometry.sphere.radius_mm = 100
    new_token = manager.add_obstacle(parse_obstacle(cfg))
    assert stage.GetPrimAtPath("/World/Obstacles/bin").GetTypeName() == "Sphere"
    manager.remove_obstacle("bin", token)
    assert stage.GetPrimAtPath("/World/Obstacles/bin").IsValid()
    manager.remove_obstacle("bin", new_token)
    assert not stage.GetPrimAtPath("/World/Obstacles/bin").IsValid()


# ------------------------------------------------- review round: more cases


def grid_box(size, origin, n):
    """A closed box, tessellated about n cells along its longest side."""
    size = np.asarray(size, float)
    counts = np.maximum(1, np.round(size / (size.max() / n)).astype(int))
    vertices, faces = [], []
    for axis in range(3):
        u, w = [a for a in range(3) if a != axis]
        for side in (0, 1):
            base = len(vertices)
            for i in range(counts[u] + 1):
                for j in range(counts[w] + 1):
                    p = [0.0, 0.0, 0.0]
                    p[axis], p[u], p[w] = (
                        size[axis] * side,
                        size[u] * i / counts[u],
                        size[w] * j / counts[w],
                    )
                    vertices.append(p)
            for i in range(counts[u]):
                for j in range(counts[w]):
                    a = base + i * (counts[w] + 1) + j
                    b, c = a + 1, a + counts[w] + 1
                    faces += [(a, c, b), (b, c, c + 1)] if side else [(a, b, c), (b, c + 1, c)]
    return np.array(vertices) + np.asarray(origin), np.array(faces)


def rotated(vertices, angle_deg):
    """Turned about z by the angle, then about x by 0.37 of it."""
    out = vertices
    for axis, deg in (("z", angle_deg), ("x", angle_deg * 0.37)):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        r = {"z": [[c, -s, 0], [s, c, 0], [0, 0, 1]], "x": [[1, 0, 0], [0, c, -s], [0, s, c]]}[axis]
        out = out @ np.array(r).T
    return out


def joined(*parts):
    vertices, faces, offset = [], [], 0
    for v, f in parts:
        vertices.append(v)
        faces.append(f + offset)
        offset += len(v)
    return np.vstack(vertices), np.vstack(faces)


def _shape(name):
    if name == "box":
        return grid_box((0.6, 0.4, 0.3), (0, 0, 0), 60)
    if name == "bracket":
        return joined(
            grid_box((0.6, 0.3, 0.08), (0, 0, 0), 70), grid_box((0.08, 0.3, 0.5), (0, 0, 0.08), 60)
        )
    legs = [grid_box((0.06, 0.06, 0.6), (x, y, 0), 60) for x in (0, 0.94) for y in (0, 0.54)]
    return joined(grid_box((1.0, 0.6, 0.06), (0, 0, 0.6), 80), *legs)


# every one of these was refused as a "thin part" by the first detector, though
# nothing in them is thinner than 60 mm
@pytest.mark.parametrize(
    "name, angle, cap",
    [
        ("box", 30, 2000), ("bracket", 50, 2000), ("bracket", 75, 5000),
        ("table", 10, 2000), ("table", 30, 2000), ("table", 30, 5000), ("table", 40, 2000),
    ]
    + [("table", a, 2000) for a in range(0, 90, 10)],
)  # fmt: skip
def test_chunky_rotated_shapes_are_not_mistaken_for_thin_parts(name, angle, cap):
    vertices, faces = weld(rotated(_shape(name)[0], angle), _shape(name)[1])
    out_vertices, out_faces, cell = decimate(vertices, faces, cap)
    assert 0 < len(out_faces) <= cap and cell > 0


def test_a_thin_rod_beside_a_block_is_still_refused():
    block = grid_box((0.3, 0.3, 0.3), (0.5, 0, 0), 40)
    rod = grid_box((0.01, 0.01, 1.0), (0, 0, 0), 200)
    vertices, faces = weld(*joined(block, rod))
    with pytest.raises(ValueError, match="thin part"):
        decimate(vertices, faces, 5000)


def _binary_stl_header(count, payload=b""):
    return b"x" * 80 + struct.pack("<I", count) + payload


def test_a_huge_binary_header_is_refused_before_any_parsing(tmp_path):
    path = write(tmp_path, "a.stl", _binary_stl_header(50_000_000, b"\0" * 100))
    with pytest.raises(ValueError, match="decimate it below"):
        load_mesh(path, 1.0, 5000)


def test_a_huge_file_is_refused_before_it_is_read(tmp_path, monkeypatch):
    path = write(tmp_path, "a.stl", stl_binary(*cube()))
    monkeypatch.setattr(obstacle_mesh, "MAX_FILE_BYTES", 100)

    def boom(*args):
        raise AssertionError("the file was read")

    monkeypatch.setitem(obstacle_mesh._LOADERS, ".stl", boom)
    with pytest.raises(ValueError, match="MB; the limit"):
        load_mesh(path, 1.0, 5000)


@pytest.mark.parametrize(
    "name, data",
    [
        ("a.stl", stl_ascii(*cube())),
        ("a.obj", obj_text(*cube())),
        ("a.ply", ply_ascii_file(*cube())),
    ],
)
def test_the_triangle_count_is_checked_before_lists_are_built(tmp_path, monkeypatch, name, data):
    monkeypatch.setattr(obstacle_mesh, "MAX_INPUT_TRIANGLES", 2)
    monkeypatch.setattr(np, "asarray", None)  # building the vertex arrays would crash
    with pytest.raises((ValueError, TypeError)) as info:
        load_mesh(write(tmp_path, name, data), 1.0, 5000)
    assert "decimate it below" in str(info.value)


def test_a_huge_obj_index_is_a_value_error_naming_the_file(tmp_path):
    text = b"v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 99999999999999999999999\n"
    path = write(tmp_path, "a.obj", text)
    with pytest.raises(ValueError, match="cannot load mesh") as info:
        load_mesh(path, 1.0, 5000)
    assert path in str(info.value)


def test_a_binary_stl_whose_count_is_too_low_is_refused(tmp_path):
    v, f = cube()
    data = bytearray(stl_binary(v, f))
    data[80:84] = struct.pack("<I", 6)  # six of twelve triangles
    with pytest.raises(ValueError, match="count is wrong"):
        load_mesh(write(tmp_path, "a.stl", bytes(data)), 1.0, 5000)


def test_a_cut_ascii_stl_is_refused(tmp_path):
    text = stl_ascii(*cube())
    cut = text[: text.index(b"endsolid")]  # whole facets, no endsolid
    with pytest.raises(ValueError, match="cut short"):
        load_mesh(write(tmp_path, "a.stl", cut), 1.0, 5000)


def test_upper_case_ascii_stl_and_a_byte_order_mark_load(tmp_path):
    upper = stl_ascii(*cube()).upper()
    assert load_mesh(write(tmp_path, "a.stl", upper), 1.0, 5000).triangle_count == 12
    bom = b"\xef\xbb\xbf" + obj_text(*cube()).split(b"\n", 1)[1]  # BOM on the first vertex
    assert load_mesh(write(tmp_path, "a.obj", bom), 1.0, 5000).triangle_count == 12


def test_a_ply_face_row_with_the_wrong_index_count_is_refused(tmp_path):
    data = ply_ascii_file(*cube()).replace(b"\n3 0 2 1\n", b"\n5 0 2 1\n")
    assert data != ply_ascii_file(*cube())
    with pytest.raises(ValueError, match="wrong number of indices"):
        load_mesh(write(tmp_path, "a.ply", data), 1.0, 5000)


def test_a_degenerate_triangle_decimation_leaves_behind_is_dropped(tmp_path, monkeypatch):
    path = write(tmp_path, "a.stl", stl_binary(*cube()))
    real = obstacle_mesh.decimate

    def sliver_maker(vertices, faces, cap):
        v, f, cell = real(vertices, faces, cap)
        extra = np.vstack([v, v[0], v[0] * 2 - v[1] * 0, v[0] * 3])  # collinear with the origin
        return extra, np.vstack([f, [(len(v), len(v) + 1, len(v) + 2)]]), cell

    monkeypatch.setattr(obstacle_mesh, "decimate", sliver_maker)
    mesh = load_mesh(path, 1.0, 5000)
    assert mesh.triangle_count == 12 and (areas(mesh.vertices, mesh.faces) > 0).all()


def test_a_failed_reattach_does_not_leave_the_old_mesh_for_the_planner(sim, tmp_path):
    path = tmp_path / "a.stl"
    path.write_bytes(stl_binary(*cube(0.2)))
    cfg = _config("stale", {"mesh": str(path)})
    obstacle = IsaacObstacle.new(cfg, {})
    assert len(asyncio.run(obstacle.get_geometries())) == 1
    path.unlink()
    with pytest.raises(ValueError, match="cannot read mesh"):
        obstacle.reconfigure(cfg, {})  # what a stage rebuild does to each component
    assert asyncio.run(obstacle.get_geometries()) == []
    asyncio.run(obstacle.close())


def test_the_planner_geometry_is_centred_on_the_frame(sim, tmp_path):
    path = write(tmp_path, "a.stl", stl_binary(*cube(0.2)))
    obstacle = IsaacObstacle.new(_config("centred", {"mesh": path}, x=400), {})
    (geometry,) = asyncio.run(obstacle.get_geometries())
    center = geometry.center
    assert (center.x, center.y, center.z, center.theta) == (0, 0, 0, 0)  # frame carries the pose
    asyncio.run(obstacle.close())


def test_the_load_line_reports_bounds(sim, tmp_path, caplog):
    path = write(tmp_path, "a.stl", stl_binary(*cube(200.0)))  # mm file, no scale
    with caplog.at_level("INFO"):
        obstacle = IsaacObstacle.new(_config("big", {"mesh": path}), {})
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("big:"))
    assert "12 -> 12 triangles" in line
    assert "bounds (0.0, 0.0, 0.0) to (200.0, 200.0, 200.0) m" in line
    asyncio.run(obstacle.close())


def test_the_load_line_goes_out_through_the_module_logger(sim, tmp_path):
    """viam-server forwards the "viam-isaac-sim" loggers to machine logs; a
    plain logging.getLogger(__name__) never reaches them (found live)."""
    import logging

    from isaac_module.models import obstacle as obstacle_module

    assert obstacle_module.LOGGER.name.startswith("viam-isaac-sim")
    seen = []

    class Collect(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    handler = Collect(level=logging.INFO)
    parent = logging.getLogger("viam-isaac-sim")
    parent.addHandler(handler)
    try:
        path = write(tmp_path, "a.stl", stl_binary(*cube(0.2)))
        obstacle = IsaacObstacle.new(_config("logged", {"mesh": path}), {})
    finally:
        parent.removeHandler(handler)
    assert any(m.startswith("logged: 12 -> 12 triangles") for m in seen)
    asyncio.run(obstacle.close())


def test_the_stage_gets_the_loaded_triangles_in_a_turned_frame(stage_manager, tmp_path):
    from pxr import Usd, UsdGeom

    manager, stage, _ = stage_manager
    path = write(tmp_path, "a.stl", stl_binary(*cube(0.2)))
    cfg = _config("turned", {"mesh": path}, x=1000)
    cfg.frame.orientation.euler_angles.yaw = math.pi / 2  # +x of the part runs along world +y
    from isaac_module.models.obstacle import load_obstacle_mesh

    spec = load_obstacle_mesh(parse_obstacle(cfg))
    manager._author_obstacle(spec)
    prim = stage.GetPrimAtPath("/World/Obstacles/turned")
    mesh = UsdGeom.Mesh(prim)
    assert list(mesh.GetFaceVertexIndicesAttr().Get()) == spec.mesh.faces.reshape(-1).tolist()
    points = np.array([tuple(p) for p in mesh.GetPointsAttr().Get()])
    assert np.allclose(points, spec.mesh.vertices, atol=1e-6)
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    assert tuple(box.GetMin()) == pytest.approx((0.8, 0.0, 0.0), abs=1e-5)  # the part's y runs along world -x
    assert tuple(box.GetMax()) == pytest.approx((1.0, 0.2, 0.2), abs=1e-5)
