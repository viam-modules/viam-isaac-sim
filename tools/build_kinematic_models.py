# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "meshoptimizer==0.2.30a0",
#   "numpy",
#   "pycollada",
#   "pyyaml",
#   "scipy",
#   "trimesh",
#   "xacro",
# ]
# ///
"""Builds the kinematic model files the known arms and grippers serve.

    uv run tools/build_kinematic_models.py [--only lite6 ur5e ...] [--viam viam]

Each asset is cut out of its maker's robot description (a xacro, fetched at a
pinned commit), its visual meshes become one GLB per link and its collision
meshes binary STL, and `viam kinematics convert` writes

    src/isaac_module/assets/kinematic_models/<asset>/<asset>.json
    src/isaac_module/assets/kinematic_models/<asset>/meshes/...

which the arm and gripper models serve through GetKinematics and Get3DModels.
The output is committed; rerun this only to change it. Needs git and a viam
CLI whose `kinematics convert` takes `--output-frame` (the grippers branch
into fingers); pass an RDK build's with `--viam`.

A link's GLB is in the frame of the link's collision geometry, in meters,
since that geometry is what a viewer hangs the link's 3D model on.
"""

from __future__ import annotations

import argparse
import copy
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

OUTPUT = Path(__file__).resolve().parents[1] / "src/isaac_module/assets/kinematic_models"
# A link with more triangles than this is simplified, as far as its tolerance
# lets it be: the surface moves by about that much and no more.
VISUAL_FACES, VISUAL_TOLERANCE_M = 10_000, 0.0001
COLLISION_FACES, COLLISION_TOLERANCE_M = 2_000, 0.0005  # every GetKinematics answer carries these
WELD_DIGITS = 6  # vertices this close (decimals of a meter) are one
CREASE_DEG = 40.0  # an edge that bends more than this is shaded sharp
EXTENT_TOLERANCE_M = 0.02  # a link's visual and collision meshes must span the same box

# name: (git url, commit, {ROS package name: its directory in the repo})
SOURCES = {
    "xarm": (
        "https://github.com/xArm-Developer/xarm_ros2",
        "34f6b76",
        {"xarm_description": "xarm_description"},
    ),
    "ur": (
        "https://github.com/UniversalRobots/Universal_Robots_ROS2_Description",
        "d2d53bb",
        {"ur_description": "."},
    ),
    "franka": (
        "https://github.com/frankaemika/franka_description",
        "7aeeddc",
        {"franka_description": "."},
    ),
    "robotiq": (
        "https://github.com/PickNikRobotics/ros2_robotiq_gripper",
        "5cede13",
        {"robotiq_description": "robotiq_description"},
    ),
}

_XARM = "xarm_description/urdf/xarm_device.urdf.xacro"


def _ur(kind: str, base_yaw_deg: float = 0.0) -> dict:
    # base_link is the REP-103 base the Isaac UR USDs are rooted at; the model
    # ends at wrist_3_link, the link the arm reports its end position from.
    # base_yaw_deg turns the model's base to the controller's base frame, as
    # the asset is spawned turned (its base_yaw_offset_deg in KNOWN_ASSETS).
    spec = {
        "source": "ur", "xacro": "urdf/ur.urdf.xacro", "args": {"ur_type": kind, "name": kind},
        "root": "base_link", "leaves": ["wrist_3_link"],
    }
    if base_yaw_deg:
        spec["base_yaw_deg"] = base_yaw_deg
    if kind in ("ur3e", "ur10"):
        spec["visual_tolerance_m"] = 0.00005
    if kind == "ur20":
        # its meshes are under Universal Robots' terms for graphical
        # documentation, which must travel with every copy of them
        spec["mesh_license"] = "meshes/ur20/LICENSE.txt"
    return spec


# root: the link the model starts at. leaves: the links it is cut off below
# (their children are dropped); an arm keeps only the links on the way to them.
# tcp_offset_m: a gripper's model is rooted this far behind its component
# frame, which sits at the TCP, and turned tcp_yaw_deg about z from it, as the
# simulated hand is. end_yaw_deg: an arm's model ends in a frame turned this far
# about z from its last link. limits: joint limits (lower, upper; rad or m)
# that replace the description's, where the simulated joint travels further.
# visual_tolerance_m: for an asset that needs more detail than VISUAL_TOLERANCE_M
# leaves it to pass tools/compare_kinematic_meshes.py.
# mesh_license: the terms of the asset's meshes, where the source's own LICENSE
# (copied beside every model) does not cover them.
ASSETS: dict[str, dict] = {
    "lite6": {
        "source": "xarm", "xacro": _XARM, "args": {"robot_type": "lite", "dof": "6"},
        "root": "link_base", "leaves": ["link6"],
        # the end frame of Viam's driver for the real arm (viam-ufactory-xarm)
        "end_yaw_deg": 180.0,
    },
    "uf850_g2": {
        "source": "xarm", "xacro": _XARM, "args": {"robot_type": "uf850", "dof": "6"},
        "root": "link_base", "leaves": ["link6"], "visual_tolerance_m": 0.00005,
    },
    "franka": {
        "source": "franka", "xacro": "robots/fer/fer.urdf.xacro", "args": {"hand": "false"},
        "root": "fer_link0", "leaves": ["fer_link8"],
        "end_yaw_deg": -45.0,  # panda_hand, as the hand is mounted on link8 (the USD has no link8)
    },
    **{kind: _ur(kind) for kind in ("ur3e", "ur10", "ur10e", "ur16e")},
    **{kind: _ur(kind, 180.0) for kind in ("ur5e", "ur20")},
    "lite6_gripper": {
        "source": "xarm", "xacro": _XARM,
        "args": {"robot_type": "lite", "dof": "6", "add_gripper": "true"},
        "root": "uflite_gripper_link", "leaves": ["link_tcp"], "tcp_offset_m": 0.0836,
        "tcp_yaw_deg": 180.0,  # undoes the lite6's end_yaw_deg: the hand is fixed to link6
    },
    "g2": {
        "source": "xarm", "xacro": _XARM,
        "args": {"robot_type": "uf850", "dof": "6", "add_gripper": "true", "gripper_version": "G2"},
        "root": "xarm_gripper_base_link", "leaves": ["link_tcp"], "tcp_offset_m": 0.172,
        # the uf850_g2 USD's drive range, set to a measured G2 (see its NOTICE.md)
        "limits": {"drive_joint": (-0.074618, 0.865155)},
    },
    "robotiq_2f_85": {
        "source": "robotiq", "xacro": "robotiq_description/urdf/robotiq_2f_85_gripper.urdf.xacro",
        "args": {}, "root": "robotiq_85_base_link", "leaves": [], "tcp_offset_m": 0.134,
        "tcp_yaw_deg": 90.0,  # the simulated hand's jaws open along y, the description's along x
    },
}


def fetch(name: str, cache: Path) -> Path:
    """The source repo checked out at its pinned commit, under cache."""
    url, commit, _ = SOURCES[name]
    repo = cache / f"{name}-{commit}"
    if not repo.exists():
        print(f"fetching {url} at {commit}")
        subprocess.run(["git", "clone", "--quiet", url, str(repo)], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", "--quiet", commit], check=True)
    return repo


def expand(xacro_file: Path, packages: dict[str, Path], args: dict[str, str]) -> ElementTree.Element:
    """A xacro expanded to URDF. `$(find pkg)` resolves through `packages`
    rather than a ROS install, which xacro otherwise needs for it."""
    index = types.ModuleType("ament_index_python")
    index.packages = types.ModuleType("ament_index_python.packages")  # type: ignore[attr-defined]
    index.packages.get_package_share_directory = lambda pkg: str(packages[pkg])  # type: ignore[attr-defined]
    sys.modules["ament_index_python"] = index
    sys.modules["ament_index_python.packages"] = index.packages  # type: ignore[attr-defined]
    import xacro

    return ElementTree.fromstring(xacro.process_file(str(xacro_file), mappings=args).toxml())


def cut(
    robot: ElementTree.Element, name: str, root: str, leaves: list[str], chain: bool
) -> ElementTree.Element:
    """The links from `root` down to `leaves` and the joints between them, as a
    robot of their own. With `chain`, only the links on the way to a leaf are
    kept (an arm: no sensor frames branching off it). A mimic joint must
    follow a joint that was kept."""
    links = {link.get("name"): link for link in robot.findall("link")}
    below: dict[str, list[ElementTree.Element]] = {}
    above: dict[str, str] = {}
    for joint in robot.findall("joint"):
        if joint.get("type"):  # ros2_control and gazebo blocks hold untyped <joint>s
            parent = joint.find("parent").get("link")  # type: ignore[union-attr]
            below.setdefault(parent, []).append(joint)
            above[joint.find("child").get("link")] = parent  # type: ignore[union-attr]
    if root not in links:
        raise ValueError(f"{name}: no link {root!r}; links are {sorted(links)}")
    wanted = None
    if chain:
        wanted = set()
        for leaf in leaves:
            while leaf != root:
                wanted.add(leaf)
                if leaf not in above:
                    raise ValueError(f"{name}: {leaf!r} is not below {root!r}")
                leaf = above[leaf]
    result = ElementTree.Element("robot", name=name)
    queue = [root]
    while queue:
        link = queue.pop(0)
        result.append(copy.deepcopy(links[link]))
        if link in leaves:
            continue
        for joint in below.get(link, []):
            child = joint.find("child").get("link")  # type: ignore[union-attr]
            if wanted is None or child in wanted:
                result.append(copy.deepcopy(joint))
                queue.append(child)
    missing = [leaf for leaf in leaves if result.find(f"link[@name='{leaf}']") is None]
    if missing:
        raise ValueError(f"{name}: {missing} are not below {root!r}")
    kept = {joint.get("name") for joint in result.findall("joint")}
    for joint in result.findall("joint"):
        mimic = joint.find("mimic")
        if mimic is not None and mimic.get("joint") not in kept:
            raise ValueError(f"{name}: {joint.get('name')} mimics {mimic.get('joint')}, which was cut")
    return result


def _matrix(origin: ElementTree.Element | None) -> np.ndarray:
    """A URDF <origin> (xyz, fixed-axis rpy) as a 4x4."""
    matrix = np.eye(4)
    if origin is None:
        return matrix
    roll, pitch, yaw = (float(v) for v in origin.get("rpy", "0 0 0").split())
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    matrix[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    matrix[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return matrix


def _load(element: ElementTree.Element, packages: dict[str, Path]):
    """A URDF <visual> or <collision> mesh as a trimesh scene in the link's
    frame, in meters; None for a primitive shape."""
    import trimesh

    mesh = element.find("geometry/mesh")
    if mesh is None:
        return None
    filename = mesh.get("filename", "")
    if filename.startswith("package://"):
        package, _, rest = filename[len("package://"):].partition("/")
        path = packages[package] / rest
    else:
        path = Path(filename.removeprefix("file://"))
    scene = trimesh.load(path, force="scene")
    scale = np.ones(3) * [float(v) for v in mesh.get("scale", "1 1 1").split()]
    transform = _matrix(element.find("origin")) @ np.diag([*scale, 1.0])
    scene.apply_transform(transform)
    return scene


def _simplified(mesh, tolerance: float):
    """The mesh with as few triangles as keep its surface within about
    `tolerance` meters of where it was."""
    import meshoptimizer
    import trimesh

    # A DAE splits its vertices along normal and texture seams, and simplifying
    # split vertices tears holes: weld them by position first.
    welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    welded.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=WELD_DIGITS)
    welded.update_faces(welded.nondegenerate_faces())
    before = welded.faces.astype(np.uint32).ravel()
    after = np.zeros_like(before)
    count = meshoptimizer.simplify(
        after, before, welded.vertices.astype(np.float32), target_index_count=0, target_error=tolerance,
        options=meshoptimizer.SIMPLIFY_ERROR_ABSOLUTE,
    )
    simplified = trimesh.Trimesh(welded.vertices, after[:count].reshape(-1, 3), process=False)
    simplified.remove_unreferenced_vertices()
    simplified.visual = _flat_visual(mesh)
    return simplified


def _creased(mesh):
    """The mesh with vertex normals that shade its curves smooth and its edges
    sharp: a corner averages only the faces around it that lie within
    CREASE_DEG of its own. (One normal per vertex smears light over an edge.)"""
    import trimesh

    welded = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    welded.merge_vertices(merge_tex=True, merge_norm=True, digits_vertex=WELD_DIGITS)
    welded.update_faces(welded.nondegenerate_faces())
    vertex = welded.faces.ravel()
    normal = np.repeat(welded.face_normals, 3, axis=0)
    weighted = normal * welded.face_angles.ravel()[:, None]
    # every pair (one, other) of corners that share a vertex
    order = np.argsort(vertex, kind="stable")
    _, first, uses = np.unique(vertex[order], return_index=True, return_counts=True)
    start, use = np.repeat(first, uses), np.repeat(uses, uses)
    one = np.repeat(np.arange(len(order)), use)
    other = np.arange(len(one)) - np.repeat(np.cumsum(use) - use, use) + start[one]
    one, other = order[one], order[other]
    near = (normal[one] * normal[other]).sum(axis=1) > np.cos(np.radians(CREASE_DEG))
    summed = np.stack([np.bincount(one[near], weighted[other[near], axis], len(vertex)) for axis in range(3)], axis=1)
    summed /= np.linalg.norm(summed, axis=1, keepdims=True)
    # corners that agree share a vertex again
    _, keep, faces = np.unique(
        np.column_stack([vertex, np.round(summed, 4)]), axis=0, return_index=True, return_inverse=True
    )
    return trimesh.Trimesh(
        welded.vertices[vertex[keep]], faces.reshape(-1, 3), vertex_normals=summed[keep],
        visual=_flat_visual(mesh), process=False,
    )


def _material(rgba):
    """A plain glTF material of one color (0-255 RGBA)."""
    import trimesh

    color = np.asarray(rgba, np.uint8)
    return trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(
            baseColorFactor=color, metallicFactor=0.2, roughnessFactor=0.6
        )
    )


def _flat_visual(geometry):
    """A rebuilt mesh has lost its colors and texture coordinates: give it one
    material of the original's main color."""
    import trimesh

    visual = geometry.visual
    if isinstance(visual, trimesh.visual.TextureVisuals):
        return _material(visual.material.main_color)
    return _material(visual.main_color)


def _colored(scene, visual: ElementTree.Element, materials: dict[str, list[float]]):
    """An STL has no color of its own: give it the URDF material's."""
    import trimesh

    material = visual.find("material")
    if material is None:
        return scene
    color = material.find("color")
    rgba = (
        [float(v) for v in color.get("rgba", "").split()]
        if color is not None
        else materials.get(material.get("name", ""))
    )
    if not rgba:
        return scene
    for geometry in scene.geometry.values():
        if not isinstance(geometry.visual, trimesh.visual.TextureVisuals):
            geometry.visual = _material(np.array(rgba) * 255)
    return scene


def stage(
    robot: ElementTree.Element, packages: dict[str, Path], folder: Path, materials: dict, tolerance: float
) -> None:
    """Rewrites each link to one GLB <visual> and binary STL <collision>s whose
    files are written under folder/meshes, and drops everything a kinematic
    model has no use for."""
    import trimesh

    meshes = folder / "meshes"
    meshes.mkdir(parents=True)
    for link in robot.findall("link"):
        name = link.get("name")
        for extra in [child for child in link if child.tag not in ("visual", "collision")]:
            link.remove(extra)
        collisions, bounds = link.findall("collision"), []
        for number, collision in enumerate(collisions):
            scene = _load(collision, packages)
            if scene is None:
                continue  # a primitive stays as the URDF has it
            mesh = scene.to_geometry()
            if len(mesh.faces) > COLLISION_FACES:
                mesh = _simplified(mesh, COLLISION_TOLERANCE_M)
            bounds.append(mesh.bounds)
            suffix = "" if len(collisions) == 1 else f"_{number}"
            (meshes / f"{name}_collision{suffix}.stl").write_bytes(mesh.export(file_type="stl"))
            _set_mesh(collision, f"meshes/{name}_collision{suffix}.stl")
        # the first collision's frame is where a viewer draws the link's model
        frame = _matrix(collisions[0].find("origin")) if collisions and bounds else np.eye(4)
        if bounds:
            for collision in collisions:
                if collision.find("geometry/mesh") is not None:
                    _set_origin(collision, None)  # baked into the STL
            frame = np.eye(4)
        visuals = link.findall("visual")
        parts = []  # (mesh in the link's frame, whether its file is an STL, which has no vertex normals)
        for visual in visuals:
            if (scene := _load(visual, packages)) is not None:
                stl = visual.find("geometry/mesh").get("filename").lower().endswith(".stl")  # type: ignore[union-attr]
                parts += [(mesh, stl) for mesh in _colored(scene, visual, materials).dump()]
        for visual in visuals:
            link.remove(visual)
        if not parts:
            continue
        dense = sum(len(mesh.faces) for mesh, _ in parts) > VISUAL_FACES
        scene = trimesh.Scene()
        for mesh, stl in parts:
            if dense:
                mesh = _simplified(mesh, tolerance)
            if len(mesh.faces):
                scene.add_geometry(_creased(mesh) if dense or stl else mesh)
        scene.apply_transform(np.linalg.inv(frame))
        if bounds:
            lo = np.min([b[0] for b in bounds], axis=0)
            hi = np.max([b[1] for b in bounds], axis=0)
            off = max(np.abs(scene.bounds[0] - lo).max(), np.abs(scene.bounds[1] - hi).max())
            if off > EXTENT_TOLERANCE_M:
                print(f"  warning: {name}: visual and collision extents differ by {off * 1000:.0f} mm")
        (meshes / f"{name}.glb").write_bytes(scene.export(file_type="glb", include_normals=True))
        visual = ElementTree.Element("visual")
        _set_origin(visual, frame)
        ElementTree.SubElement(ElementTree.SubElement(visual, "geometry"), "mesh", filename=f"meshes/{name}.glb")
        link.insert(0, visual)
    for joint in robot.findall("joint"):
        for extra in [child for child in joint if child.tag in ("dynamics", "calibration", "safety_controller")]:
            joint.remove(extra)
        if joint.get("type") == "continuous":
            # viam-server cannot write an unbounded joint into its frame system
            # config: serve one over a turn each way, as a stage-derived arm does
            joint.set("type", "revolute")
            limit = joint.find("limit")
            if limit is None:
                limit = ElementTree.SubElement(joint, "limit", effort="0", velocity="0")
            limit.set("lower", f"{-2 * np.pi:.12g}")
            limit.set("upper", f"{2 * np.pi:.12g}")


def _set_mesh(element: ElementTree.Element, filename: str) -> None:
    mesh = element.find("geometry/mesh")
    mesh.attrib.clear()  # type: ignore[union-attr]
    mesh.set("filename", filename)  # type: ignore[union-attr]


def _set_origin(element: ElementTree.Element, matrix: np.ndarray | None) -> None:
    for origin in element.findall("origin"):
        element.remove(origin)
    if matrix is None or np.allclose(matrix, np.eye(4)):
        return
    if not np.allclose(matrix[:3, :3], np.eye(3)):
        raise ValueError("a rotated collision primitive cannot anchor a link's visual model")
    ElementTree.SubElement(element, "origin", xyz=" ".join(f"{v:.9g}" for v in matrix[:3, 3]), rpy="0 0 0")


def rooted(robot: ElementTree.Element, name: str, child: str, xyz: str, rpy: str) -> None:
    """Gives the robot a new root link `name`, with `child` (its old root)
    fixed to it at xyz, rpy."""
    robot.insert(0, ElementTree.Element("link", name=name))
    joint = ElementTree.Element("joint", name=f"{name}_mount", type="fixed")
    ElementTree.SubElement(joint, "origin", xyz=xyz, rpy=rpy)
    ElementTree.SubElement(joint, "parent", link=name)
    ElementTree.SubElement(joint, "child", link=child)
    robot.insert(1, joint)


def ended(robot: ElementTree.Element, name: str, parent: str, yaw_deg: float) -> None:
    """Gives the robot a new last link `name`, fixed to `parent` (its old last
    link) and turned about z from it."""
    joint = ElementTree.SubElement(robot, "joint", name=f"{name}_mount", type="fixed")
    ElementTree.SubElement(joint, "origin", xyz="0 0 0", rpy=f"0 0 {np.radians(yaw_deg):.12g}")
    ElementTree.SubElement(joint, "parent", link=parent)
    ElementTree.SubElement(joint, "child", link=name)
    ElementTree.SubElement(robot, "link", name=name)


def build(name: str, cache: Path, work: Path, viam: str) -> None:
    spec = ASSETS[name]
    repo = fetch(spec["source"], cache)
    packages = {pkg: (repo / path).resolve() for pkg, path in SOURCES[spec["source"]][2].items()}
    print(f"building {name}")
    urdf = expand(repo / spec["xacro"], packages, spec["args"])
    materials = {
        material.get("name"): [float(v) for v in material.find("color").get("rgba").split()]  # type: ignore[union-attr]
        for material in urdf.findall("material")
        if material.find("color") is not None
    }
    robot = cut(urdf, name, spec["root"], spec["leaves"], "tcp_offset_m" not in spec)
    for joint, (lower, upper) in spec.get("limits", {}).items():
        limit = robot.find(f"joint[@name='{joint}']/limit")
        limit.set("lower", f"{lower:.9g}")  # type: ignore[union-attr]
        limit.set("upper", f"{upper:.9g}")  # type: ignore[union-attr]
    folder = work / name
    stage(robot, packages, folder, materials, spec.get("visual_tolerance_m", VISUAL_TOLERANCE_M))
    if "tcp_offset_m" in spec:
        # a gripper's component frame sits at its TCP, the hand behind it along -z
        yaw = np.radians(spec.get("tcp_yaw_deg", 0.0))
        rooted(robot, f"{name}_tcp", spec["root"], f"0 0 {-spec['tcp_offset_m']:.9g}", f"0 0 {yaw:.12g}")
    if "base_yaw_deg" in spec:
        rooted(robot, f"{name}_base", spec["root"], "0 0 0", f"0 0 {np.radians(spec['base_yaw_deg']):.12g}")
    if "end_yaw_deg" in spec:
        ended(robot, f"{name}_end", spec["leaves"][0], spec["end_yaw_deg"])
    ElementTree.indent(robot)
    (folder / f"{name}.urdf").write_bytes(ElementTree.tostring(robot))

    output = OUTPUT / name
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True)
    command = [viam, "kinematics", "convert", "--input-file", str(folder / f"{name}.urdf"),
               "--output-file", str(output / f"{name}.json")]
    if "tcp_offset_m" in spec:
        # a hand branches into fingers: its pose is its component frame's, the TCP
        command += ["--output-frame", f"{name}_tcp"]
    subprocess.run(command, check=True)
    for terms in ("LICENSE", "NOTICE"):  # they must travel with every copy
        if (repo / terms).exists():
            shutil.copy(repo / terms, output / terms)
    if "mesh_license" in spec:
        shutil.copy(repo / spec["mesh_license"], output / "LICENSE-meshes.txt")
    size = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    print(f"  {output.relative_to(OUTPUT.parents[3])}: {size / 1e6:.1f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", choices=sorted(ASSETS), help="build just these assets")
    parser.add_argument("--viam", default="viam", help="the viam CLI to convert with")
    parser.add_argument("--cache", type=Path, help="keep the fetched sources here between runs")
    parser.add_argument("--keep", type=Path, help="keep the staged URDFs and meshes here")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        cache = args.cache or Path(temporary) / "sources"
        work = args.keep or Path(temporary) / "work"
        cache.mkdir(parents=True, exist_ok=True)
        for name in args.only or sorted(ASSETS):
            shutil.rmtree(work / name, ignore_errors=True)
            build(name, cache, work, args.viam)


if __name__ == "__main__":
    main()
