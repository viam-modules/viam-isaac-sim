"""Cone range sensor: ray-pattern math, clamping and PhysX raycasting.

Mirrors the MuJoCo module's range_sensor so configs and scripts port
unchanged. Isaac imports stay inside IsaacRangeSensorHandle, which only runs
on the sim thread in Isaac mode.
"""

import math
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence

from .spatial import Quat, Vec3, quat_from_euler_deg, quat_mul, quat_rotate

# distance along one unit ray (sensor frame) to the nearest non-own hit, or None
Cast = Callable[[Vec3], Optional[float]]


@dataclass(frozen=True)
class RangeSpec:
    parent_prim: str
    cone_deg: float = 20.0
    rings: int = 2
    rays_per_ring: int = 8
    range_min_m: float = 0.02
    range_max_m: float = 4.0
    local_position: Vec3 = (0.0, 0.0, 0.0)
    local_orientation_wxyz: Quat = (1.0, 0.0, 0.0, 0.0)
    mock_distance_m: Optional[float] = None

    @classmethod
    def from_attrs(cls, attrs: dict[str, Any]) -> "RangeSpec":
        parent = attrs.get("parent_prim")
        if not parent or not isinstance(parent, str):
            raise ValueError(
                'set "parent_prim" to the prim the sensor is mounted on (a link '
                "of a base or arm, or a world-fixed Xform)"
            )
        cone = float(attrs.get("cone_deg", 20.0))
        if not (0.0 <= cone < 180.0):
            raise ValueError("cone_deg must be at least 0 and under 180")
        rings = _int(attrs, "rings", 2)
        per_ring = _int(attrs, "rays_per_ring", 8)
        if rings < 1:
            raise ValueError("rings must be >= 1")
        if per_ring < 1:
            raise ValueError("rays_per_ring must be >= 1")
        r_min = float(attrs.get("range_min_m", 0.02))
        r_max = float(attrs.get("range_max_m", 4.0))
        if r_min <= 0:
            raise ValueError("range_min_m must be > 0")
        if r_max <= 0:
            raise ValueError("range_max_m must be > 0")
        if r_min >= r_max:
            raise ValueError("range_min_m must be < range_max_m")
        pos = _vec3(attrs.get("local_position", (0.0, 0.0, 0.0)), "local_position")
        rpy = _vec3(
            attrs.get("local_orientation_rpy_deg", (0.0, 0.0, 0.0)),
            "local_orientation_rpy_deg",
        )
        mock = attrs.get("mock_distance_m")
        return cls(
            parent_prim=parent,
            cone_deg=cone,
            rings=rings,
            rays_per_ring=per_ring,
            range_min_m=r_min,
            range_max_m=r_max,
            local_position=pos,
            local_orientation_wxyz=quat_from_euler_deg(*rpy),
            mock_distance_m=float(mock) if mock is not None else None,
        )


def _int(attrs: dict[str, Any], key: str, default: int) -> int:
    value = float(attrs.get(key, default))
    if value != int(value):
        raise ValueError(f"{key} must be an integer")
    return int(value)


def _vec3(value: Sequence[float], key: str) -> Vec3:
    vals = [float(v) for v in value]
    if len(vals) != 3:
        raise ValueError(f"{key} must have 3 values")
    return (vals[0], vals[1], vals[2])


def ray_directions(spec: RangeSpec) -> list[Vec3]:
    """Unit ray directions in the sensor frame (+X is the cone axis): the axis
    ray first, then `rings` rings of `rays_per_ring`. Ring i sits i/rings *
    cone/2 off the axis; the first ray of a ring points toward +Y, the rest
    follow evenly toward +Z. cone 0 is the axis ray alone."""
    rays: list[Vec3] = [(1.0, 0.0, 0.0)]
    if spec.cone_deg <= 0:
        return rays
    half = math.radians(spec.cone_deg) / 2.0
    for i in range(1, spec.rings + 1):
        theta = i / spec.rings * half
        for k in range(spec.rays_per_ring):
            phi = 2.0 * math.pi * k / spec.rays_per_ring
            rays.append(
                (
                    math.cos(theta),
                    math.sin(theta) * math.cos(phi),
                    math.sin(theta) * math.sin(phi),
                )
            )
    return rays


def measure(spec: RangeSpec, cast: Cast) -> float:
    """Nearest hit across the cone, clamped: range_min_m if nearer than that,
    range_max_m if nothing (within range) is hit."""
    nearest = spec.range_max_m
    for direction in ray_directions(spec):
        d = cast(direction)
        if d is not None and d < nearest:
            nearest = d
    return max(nearest, spec.range_min_m)


def under(path: str, root: str) -> bool:
    return bool(path) and (path == root or path.startswith(root.rstrip("/") + "/"))


def own_root(
    prim_path: str,
    has_articulation_root: Callable[[str], bool],
    is_rigid_body: Callable[[str], bool],
) -> str:
    """The prim path whose subtree is the sensor's own robot: the nearest
    ancestor (or the prim itself) carrying ArticulationRootAPI. When that root
    is itself a link (a rigid body), the robot is its parent unless the parent
    is the stage root or /World. With no articulation, the mount prim itself."""
    path = prim_path.rstrip("/")
    while path and path != "/":
        if has_articulation_root(path):
            parent = path.rsplit("/", 1)[0]
            if is_rigid_body(path) and parent not in ("", "/World"):
                return parent
            return path
        path = path.rsplit("/", 1)[0]
    return prim_path.rstrip("/")


class RangeSensorHandle:
    spec: RangeSpec

    def readings(self) -> dict[str, Any]:
        raise NotImplementedError


class MockRangeSensorHandle(RangeSensorHandle):
    """Deterministic: `mock_distance_m` if set (clamped), else range_max_m."""

    def __init__(self, spec: RangeSpec) -> None:
        self.spec = spec

    def readings(self) -> dict[str, Any]:
        spec = self.spec
        d = spec.mock_distance_m if spec.mock_distance_m is not None else spec.range_max_m
        return {"distance": min(max(d, spec.range_min_m), spec.range_max_m)}


class IsaacRangeSensorHandle(RangeSensorHandle):
    def __init__(self, sim: Any, spec: RangeSpec) -> None:
        self._sim = sim
        self.spec = spec

    def readings(self) -> dict[str, Any]:
        return {"distance": float(self._sim.run(self._read))}

    def _own_root(self) -> str:
        from pxr import UsdPhysics

        get_prim = self._sim._isaac.get_prim_at_path

        def has_root(path: str) -> bool:
            prim = get_prim(path)
            return bool(prim and prim.IsValid() and prim.HasAPI(UsdPhysics.ArticulationRootAPI))

        def is_body(path: str) -> bool:
            prim = get_prim(path)
            return bool(prim and prim.IsValid() and prim.HasAPI(UsdPhysics.RigidBodyAPI))

        return own_root(self.spec.parent_prim, has_root, is_body)

    def _read(self) -> float:
        """On the sim thread."""
        from omni.physx import get_physx_scene_query_interface

        spec = self.spec
        pos, quat = self._sim._isaac.SingleXFormPrim(spec.parent_prim).get_world_pose()
        pos = tuple(float(v) for v in pos)
        quat = tuple(float(v) for v in quat)
        # sensor frame -> world: parent pose composed with the local offset
        off = quat_rotate(quat, spec.local_position)
        origin = [pos[i] + off[i] for i in range(3)]
        sensor_quat = quat_mul(quat, spec.local_orientation_wxyz)
        root = self._own_root()
        query = get_physx_scene_query_interface()

        def cast(direction: Vec3) -> Optional[float]:
            world_dir = list(quat_rotate(sensor_quat, direction))
            best: list[float] = []

            def report(hit: Any) -> bool:
                body = str(getattr(hit, "rigid_body", "") or "")
                collider = str(getattr(hit, "collision", "") or "")
                if under(body, root) or under(collider, root):
                    return True  # the sensor's own robot: keep looking
                d = float(getattr(hit, "distance", 0.0))
                if not best or d < best[0]:
                    best[:] = [d]
                return True  # raycast_all is unordered: visit every hit

            query.raycast_all(origin, world_dir, spec.range_max_m, report)
            return best[0] if best else None

        return measure(spec, cast)

