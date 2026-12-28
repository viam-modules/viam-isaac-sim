# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = [
#   "numpy",
#   "open3d",
#   "pillow",
#   "pycollada",
#   "pyyaml",
#   "scipy",
#   "trimesh",
#   "xacro",
# ]
# ///
"""Compares the shipped link meshes with the maker's originals.

    uv run tools/compare_kinematic_meshes.py [--only lite6 ur5e ...] [--images DIR]

For every link of every asset tools/build_kinematic_models.py builds, the
shipped GLB and collision STL are placed as <asset>.json places them and
measured against the mesh the robot description names at the pinned commit:

  lost    how far the original's surface is from the shipped one (p99, max):
          a part or detail that was dropped or shaved off
  added   the same from shipped to original: a spike, or a bridged gap
  size    the largest shift of a side of the bounding box
  open    how much longer the open edges of its parts got: torn seams and holes
  shade   share of the surface whose normals, as a viewer shades them, are over
          30 degrees off both the original's and its faces' (visual only)
  color   share of the surface whose color is not the original's (visual only)

A mesh over a limit in LIMITS (or its own in EXCEPTIONS) is a FAIL and the exit status is 1. --images
writes a picture per mesh, two views of original | shipped | distance (blue 0
to red, the mesh's limit), to judge by eye what the numbers cannot say.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import build_kinematic_models as builder

SAMPLES = 100_000  # points per surface, each measured exactly to the other mesh
SHADE_DEG = 30.0
COLOR_STEP = 13  # of 255, on any channel
REACH_M = 0.0005  # how far from a point its counterpart may be, for shade and color
# distances in mm, shares in percent of the surface
LIMITS = {
    "visual": {"lost_p99": 0.5, "lost_max": 2.0, "added_p99": 0.5, "added_max": 2.0,
               "size": 0.5, "open": 50.0, "shade": 2.0, "color": 1.0},
    "collision": {"lost_p99": 2.0, "lost_max": 5.0, "added_p99": 2.0, "added_max": 5.0, "size": 2.0},
}
# (asset, link, kind): limits of its own.
EXCEPTIONS = {
    # its parts, of different colors, overlap in the original itself, nearly all
    # of it inside the arm where nothing shows
    ("ur10", "forearm_link", "visual"): {"color": 2.0},
}


@dataclass
class Surface:
    """Triangles in the link's frame, in meters, as a viewer would draw them."""

    corners: np.ndarray  # faces x 3 x xyz
    normals: np.ndarray  # faces x 3 x xyz: the shading normal at each corner
    colors: np.ndarray  # faces x rgb, 0-255
    parts: np.ndarray  # faces: which of the file's meshes each belongs to

    @classmethod
    def of(cls, scene, flat: bool) -> Surface:
        """A trimesh scene's. `flat`: the file has no vertex normals (an STL)."""
        corners, normals, colors, parts = [], [], [], []
        for number, mesh in enumerate(scene.dump()):
            corners.append(mesh.triangles)
            normals.append(
                np.repeat(mesh.face_normals[:, None], 3, axis=1) if flat else mesh.vertex_normals[mesh.faces]
            )
            source = getattr(mesh.visual, "material", mesh.visual)
            colors.append(np.tile(np.asarray(source.main_color, float)[:3], (len(mesh.faces), 1)))
            parts.append(np.full(len(mesh.faces), number))
        surface = cls(*(np.concatenate(values) for values in (corners, normals, colors, parts)))
        solid = np.linalg.norm(np.cross(*surface._edges()), axis=1) > 0
        return cls(surface.corners[solid], surface.normals[solid], surface.colors[solid], surface.parts[solid])

    @classmethod
    def joined(cls, surfaces: list[Surface]) -> Surface:
        offsets = np.cumsum([0] + [int(s.parts.max()) + 1 for s in surfaces])
        return cls(
            *(np.concatenate([getattr(s, key) for s in surfaces]) for key in ("corners", "normals", "colors")),
            np.concatenate([s.parts + offset for s, offset in zip(surfaces, offsets)]),
        )

    def _edges(self) -> tuple[np.ndarray, np.ndarray]:
        return self.corners[:, 1] - self.corners[:, 0], self.corners[:, 2] - self.corners[:, 0]

    def bounds(self) -> np.ndarray:
        points = self.corners.reshape(-1, 3)
        return np.array([points.min(axis=0), points.max(axis=0)])

    def raycaster(self):
        import open3d

        scene = open3d.t.geometry.RaycastingScene()
        scene.add_triangles(
            open3d.core.Tensor(self.corners.reshape(-1, 3).astype(np.float32)),
            open3d.core.Tensor(np.arange(len(self.corners) * 3, dtype=np.uint32).reshape(-1, 3)),
        )
        return scene

    def shading(self, faces: np.ndarray, uv: np.ndarray) -> np.ndarray:
        """The interpolated normals at barycentric (u, v) of `faces`."""
        weights = np.stack([1 - uv.sum(axis=1), uv[:, 0], uv[:, 1]], axis=1)
        blended = (self.normals[faces] * weights[:, :, None]).sum(axis=1)
        return blended / np.maximum(np.linalg.norm(blended, axis=1, keepdims=True), 1e-12)

    def sample(self, count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Points spread evenly over the surface: (points, faces, uv)."""
        rng = np.random.default_rng(0)
        area = np.linalg.norm(np.cross(*self._edges()), axis=1)
        faces = rng.choice(len(area), count, p=area / area.sum())
        uv = rng.random((count, 2))
        uv = np.where(uv.sum(axis=1, keepdims=True) > 1, 1 - uv, uv)
        a, (ab, ac) = self.corners[faces, 0], self._edges()
        return a + ab[faces] * uv[:, :1] + ac[faces] * uv[:, 1:], faces, uv

    def open_edges(self) -> float:
        """The length (m) of the edges with a triangle of their part on one side only."""
        points = np.column_stack([np.round(self.corners.reshape(-1, 3), 6), np.repeat(self.parts, 3)])
        _, ids = np.unique(points, axis=0, return_inverse=True)
        tri = ids.reshape(-1, 3)
        ends = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        place = np.concatenate([self.corners[:, [0, 1]], self.corners[:, [1, 2]], self.corners[:, [2, 0]]])
        real = ends[:, 0] != ends[:, 1]
        _, first, uses = np.unique(np.sort(ends[real], axis=1), axis=0, return_index=True, return_counts=True)
        alone = place[real][first[uses == 1]]
        return float(np.linalg.norm(alone[:, 1] - alone[:, 0], axis=1).sum())


def nearest(points: np.ndarray, scene) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each point's distance to the scene's surface, and where: (m, face, uv)."""
    hit = scene.compute_closest_points(points.astype(np.float32))
    distance = np.linalg.norm(points - hit["points"].numpy(), axis=1)
    return distance, hit["primitive_ids"].numpy().astype(int), hit["primitive_uvs"].numpy()


def unlike(original: Surface, shipped: Surface, points, faces, uv, at, at_uv) -> tuple[np.ndarray, np.ndarray]:
    """Which of the original's points the shipped mesh shades, and colors,
    differently. Parts that touch and faces back to back put several surfaces in
    one place, so a point is alike when any shipped surface there is: the
    nearest one, or one a ray through the point meets within REACH_M of it."""
    import open3d

    edges = original._edges()
    out = np.cross(edges[0][faces], edges[1][faces])
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    drawn = original.shading(faces, uv)

    def differs(sample, face, face_uv) -> tuple[np.ndarray, np.ndarray]:
        normal = shipped.shading(face, face_uv)
        cosine = np.maximum((normal * drawn[sample]).sum(axis=1), (normal * out[sample]).sum(axis=1))
        step = np.abs(original.colors[faces[sample]] - shipped.colors[face]).max(axis=1)
        return cosine < np.cos(np.radians(SHADE_DEG)), step > COLOR_STEP

    shade, color = differs(np.arange(len(points)), at, at_uv)
    rays = np.concatenate([points + out * REACH_M, -out], axis=1).astype(np.float32)
    hits = shipped.raycaster().list_intersections(open3d.core.Tensor(rays))
    near = hits["t_hit"].numpy() <= 2 * REACH_M
    sample = hits["ray_ids"].numpy().astype(int)[near]
    hit_shade, hit_color = differs(
        sample, hits["primitive_ids"].numpy().astype(int)[near], hits["primitive_uvs"].numpy()[near]
    )
    shade[sample[~hit_shade]] = False
    color[sample[~hit_color]] = False
    return shade, color


def measure(original: Surface, shipped: Surface, kind: str) -> dict[str, float]:
    points, faces, uv = original.sample(SAMPLES)
    lost, at, at_uv = nearest(points, shipped.raycaster())
    added = nearest(shipped.sample(SAMPLES)[0], original.raycaster())[0]
    result = {
        "lost_p99": np.percentile(lost, 99) * 1000, "lost_max": lost.max() * 1000,
        "added_p99": np.percentile(added, 99) * 1000, "added_max": added.max() * 1000,
        "size": np.abs(original.bounds() - shipped.bounds()).max() * 1000,
    }
    if kind == "visual":
        shade, color = unlike(original, shipped, points, faces, uv, at, at_uv)
        # nor where the original is not even like itself: the ray meets one of
        # two faces in exactly the same place, and it can be the other one
        shade_unsure, color_unsure = unlike(
            original, original, points, faces, uv, *nearest(points, original.raycaster())[1:]
        )
        result |= {
            "open": max(shipped.open_edges() - original.open_edges(), 0.0) * 1000,
            "shade": (shade & ~shade_unsure).mean() * 100,
            "color": (color & ~color_unsure).mean() * 100,
        }
    return {key: float(value) for key, value in result.items()}


def picture(original: Surface, shipped: Surface, limit_mm: float, path: Path, size: int = 480) -> None:
    from PIL import Image

    low, high = original.bounds()
    center, radius = (low + high) / 2, np.linalg.norm(high - low) / 2
    steps = (np.arange(size) + 0.5) / size * 2 - 1
    across, down = np.meshgrid(steps * radius, steps * radius)
    casters = {id(s): s.raycaster() for s in (original, shipped)}
    rows = []
    for view in ((1.0, 0.7, 0.5), (-0.8, -1.0, -0.4)):
        toward = np.array(view) / np.linalg.norm(view)
        right = np.cross([0, 0, 1], toward)
        right /= np.linalg.norm(right)
        up = np.cross(toward, right)
        starts = center + toward * radius * 2 + across[..., None] * right - down[..., None] * up
        rays = np.concatenate([starts, np.broadcast_to(-toward, starts.shape)], axis=2).reshape(-1, 6)
        panels = []
        for surface, distance in ((original, False), (shipped, False), (original, True)):
            hit = casters[id(surface)].cast_rays(rays.astype(np.float32))
            depth = hit["t_hit"].numpy()
            seen = np.isfinite(depth)
            faces, uv = hit["primitive_ids"].numpy()[seen].astype(int), hit["primitive_uvs"].numpy()[seen]
            light = 0.3 + 0.7 * np.clip(surface.shading(faces, uv) @ (toward + 0.5 * up) / 1.12, 0, 1)
            color = surface.colors[faces]
            if distance:
                places = rays[seen, :3] + rays[seen, 3:] * depth[seen, None]
                share = np.clip(nearest(places, casters[id(shipped)])[0] * 1000 / limit_mm, 0, 1)
                color = np.stack([share, 1 - np.abs(2 * share - 1), 1 - share], axis=1) * 255
            image = np.full((size * size, 3), 255.0)
            # lifted, or a black part would show no shading at all
            image[seen] = (50 + color * 0.8) * light[:, None]
            panels.append(image.reshape(size, size, 3))
        rows.append(np.concatenate(panels, axis=1))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows).clip(0, 255).astype(np.uint8)).save(path)


def originals(name: str, cache: Path):
    """Each link's (name, kind, surface) from the maker's description. A
    primitive shape has no mesh to compare and is left out."""
    spec = builder.ASSETS[name]
    repo = builder.fetch(spec["source"], cache)
    packages = {pkg: (repo / path).resolve() for pkg, path in builder.SOURCES[spec["source"]][2].items()}
    urdf = builder.expand(repo / spec["xacro"], packages, spec["args"])
    materials = {
        material.get("name"): [float(v) for v in material.find("color").get("rgba").split()]
        for material in urdf.findall("material")
        if material.find("color") is not None
    }
    for link in builder.cut(urdf, name, spec["root"], spec["leaves"], "tcp_offset_m" not in spec).findall("link"):
        for kind in ("visual", "collision"):
            parts = []
            for element in link.findall(kind):
                scene = builder._load(element, packages)
                if scene is not None:
                    flat = element.find("geometry/mesh").get("filename").lower().endswith(".stl")
                    if kind == "visual":
                        scene = builder._colored(scene, element, materials)
                    parts.append(Surface.of(scene, flat))
            if parts:
                yield link.get("name"), kind, Surface.joined(parts)


def served(name: str) -> dict[tuple[str, str], Surface]:
    """Each (link, kind)'s shipped meshes, placed as the model file has them."""
    import trimesh

    folder = builder.OUTPUT / name
    found: dict[tuple[str, str], Surface] = {}
    for link in json.loads((folder / f"{name}.json").read_text())["links"]:
        for kind in ("visual", "collision"):
            parts = []
            for geometry in link.get(kind, []):
                if "mesh" not in geometry:
                    continue
                center = geometry.get("center", {})
                if center.get("theta") or center.get("o_x") or center.get("o_y") or center.get("o_z", 1) <= 0:
                    raise ValueError(f"{name}: {link['id']}'s {kind} mesh is turned, which this tool cannot place")
                path = folder / geometry["mesh"]["original_file_source_path_diagnostic"]
                scene = trimesh.load(path, force="scene", process=False)
                scene.apply_translation([center.get(axis, 0) / 1000 for axis in "xyz"])
                parts.append(Surface.of(scene, path.suffix == ".stl"))
            if parts:
                found[link["id"], kind] = Surface.joined(parts)
    return found


def compare(name: str, cache: Path, images: Path | None) -> list[dict]:
    rows, shipped = [], served(name)
    for link, kind, original in originals(name, cache):
        row = {"asset": name, "link": link, "kind": kind, "faces": len(original.corners), "shipped": 0}
        rows.append(row)
        ours = shipped.pop((link, kind), None)
        if ours is None:
            row["over"] = ["not shipped"]
            continue
        row["shipped"] = len(ours.corners)
        row |= measure(original, ours, kind)
        limits = LIMITS[kind] | EXCEPTIONS.get((name, link, kind), {})
        row["over"] = [key for key, limit in limits.items() if row[key] > limit]
        if images:
            picture(original, ours, LIMITS[kind]["lost_max"], images / name / f"{link}_{kind}.png")
    for link, kind in shipped:
        rows.append({"asset": name, "link": link, "kind": kind, "faces": 0,
                     "shipped": len(shipped[link, kind].corners), "over": ["not in the original"]})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=sorted(builder.ASSETS), help="compare just these assets")
    parser.add_argument("--cache", type=Path, help="keep the fetched sources here between runs")
    parser.add_argument("--images", type=Path, help="write a picture of each mesh under this folder")
    parser.add_argument("--json", type=Path, help="write the measurements here too")
    args = parser.parse_args()
    names = args.only or sorted(builder.ASSETS)
    with tempfile.TemporaryDirectory() as temporary:
        cache = args.cache or Path(temporary)
        cache.mkdir(parents=True, exist_ok=True)
        for source in {builder.ASSETS[name]["source"] for name in names}:
            builder.fetch(source, cache)  # before the workers, so no two clone one repo
        with ProcessPoolExecutor(4) as pool:
            jobs = [pool.submit(compare, name, cache, args.images) for name in names]
            rows = [row for job in jobs for row in job.result()]
    print(f"{'':34}{'triangles':>15}{'lost mm':>13}{'added mm':>13}{'size':>6}{'open':>6}{'shade':>7}{'color':>7}")
    print(f"{'':34}{'orig':>8}{'ours':>7}{'p99':>7}{'max':>6}{'p99':>7}{'max':>6}{'mm':>6}{'mm':>6}{'%':>7}{'%':>7}")
    for index, row in enumerate(rows):
        if index == 0 or rows[index - 1]["asset"] != row["asset"]:
            print(row["asset"])
        line = f"  {row['link'].removeprefix('robotiq_85_')[:21]:22}{row['kind']:10}{row['faces']:8}{row['shipped']:7}"
        for key, width, places in (("lost_p99", 7, 2), ("lost_max", 6, 2), ("added_p99", 7, 2), ("added_max", 6, 2),
                                   ("size", 6, 2), ("open", 6, 0), ("shade", 7, 1), ("color", 7, 1)):
            line += f"{row[key]:{width}.{places}f}" if key in row else " " * width
        print(line + (f"  FAIL {', '.join(row['over'])}" if row["over"] else ""))
    failed = sum(bool(row["over"]) for row in rows)
    print(f"\n{len(rows) - failed} of {len(rows)} meshes within limits")
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
