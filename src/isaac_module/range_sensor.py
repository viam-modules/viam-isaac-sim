"""Cone range sensor: ray-pattern math, clamping and PhysX raycasting.

Mirrors the MuJoCo module's range_sensor so configs and scripts port
unchanged. Isaac imports stay inside IsaacRangeSensorHandle, which only runs
on the sim thread in Isaac mode.
"""

import functools
import math
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping, Optional

from .spatial import Quat, Vec3, quat_from_euler_deg, quat_mul, quat_rotate

WORLD_PRIM = "/World"

# distance along one unit ray (sensor frame) to the nearest non-own hit, or None
Cast = Callable[[Vec3], Optional[float]]


MAX_RINGS_X_RAYS = 10000  # one read casts them all on the sim thread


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
                "of a base or arm, or a world-fixed Xform), or give the component "
                "a frame whose parent is a base"
            )
        cone = _num(attrs, "cone_deg", 20.0)
        if not (0.0 <= cone < 180.0):
            raise ValueError("cone_deg must be at least 0 and under 180")
        rings = _int(attrs, "rings", 2)
        per_ring = _int(attrs, "rays_per_ring", 8)
        if rings < 1:
            raise ValueError("rings must be >= 1")
        if per_ring < 1:
            raise ValueError("rays_per_ring must be >= 1")
        if rings * per_ring > MAX_RINGS_X_RAYS:
            raise ValueError(
                f"rings * rays_per_ring must be at most {MAX_RINGS_X_RAYS} "
                f"(got {rings * per_ring}): every ray is a physics raycast per reading"
            )
        r_min = _num(attrs, "range_min_m", 0.02)
        r_max = _num(attrs, "range_max_m", 4.0)
        if r_min < 0:
            raise ValueError("range_min_m must be >= 0")
        if r_max <= 0:
            raise ValueError("range_max_m must be > 0")
        if r_min >= r_max:
            raise ValueError("range_min_m must be < range_max_m")
        pos = _vec(attrs.get("local_position", (0.0, 0.0, 0.0)), "local_position", 3)
        if attrs.get("local_orientation_wxyz") is not None:
            quat = _vec(attrs["local_orientation_wxyz"], "local_orientation_wxyz", 4)
            norm = math.sqrt(sum(v * v for v in quat))
            if norm == 0:
                raise ValueError("local_orientation_wxyz must not be all zeros")
            orientation: Quat = tuple(v / norm for v in quat)  # type: ignore[assignment]
        else:
            rpy = _vec(
                attrs.get("local_orientation_rpy_deg", (0.0, 0.0, 0.0)),
                "local_orientation_rpy_deg",
                3,
            )
            orientation = quat_from_euler_deg(*rpy)
        mock = attrs.get("mock_distance_m")
        return cls(
            parent_prim=parent,
            cone_deg=cone,
            rings=rings,
            rays_per_ring=per_ring,
            range_min_m=r_min,
            range_max_m=r_max,
            local_position=pos,  # type: ignore[arg-type]
            local_orientation_wxyz=orientation,
            mock_distance_m=_finite("mock_distance_m", mock) if mock is not None else None,
        )


def _finite(key: str, value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{key} must be a number")
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number") from None
    if not math.isfinite(out):
        raise ValueError(f"{key} must be finite")
    return out


def _num(attrs: dict[str, Any], key: str, default: float) -> float:
    return _finite(key, attrs.get(key, default))


def _int(attrs: dict[str, Any], key: str, default: int) -> int:
    value = _num(attrs, key, default)
    if value != int(value):
        raise ValueError(f"{key} must be an integer")
    return int(value)


def _vec(value: Any, key: str, n: int) -> tuple[float, ...]:
    if not isinstance(value, Iterable) or isinstance(value, (str, bytes, Mapping)):
        raise ValueError(f"{key} must be a list of {n} numbers")
    value = list(value)
    vals = [_finite(key, v) for v in value]
    if len(vals) != n:
        raise ValueError(f"{key} must have {n} values")
    return tuple(vals)


def ray_directions(spec: RangeSpec) -> tuple[Vec3, ...]:
    """Unit ray directions in the sensor frame (+X is the cone axis): the axis
    ray first, then `rings` rings of `rays_per_ring`. Ring i sits i/rings *
    cone/2 off the axis; the first ray of a ring points toward +Y, the rest
    follow evenly toward +Z. cone 0 is the axis ray alone. Computed once per
    cone shape, since every read casts the same rays."""
    return _ray_directions(spec.cone_deg, spec.rings, spec.rays_per_ring)


@functools.lru_cache(maxsize=32)
def _ray_directions(cone_deg: float, rings: int, rays_per_ring: int) -> tuple[Vec3, ...]:
    rays: list[Vec3] = [(1.0, 0.0, 0.0)]
    if cone_deg <= 0:
        return tuple(rays)
    half = math.radians(cone_deg) / 2.0
    for i in range(1, rings + 1):
        theta = i / rings * half
        for k in range(rays_per_ring):
            phi = 2.0 * math.pi * k / rays_per_ring
            rays.append(
                (
                    math.cos(theta),
                    math.sin(theta) * math.cos(phi),
                    math.sin(theta) * math.sin(phi),
                )
            )
    return tuple(rays)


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


def own_link_paths(
    mount: str,
    articulation_root: Optional[str],
    bodies_under: Callable[[str], Iterable[str]],
    joints: Iterable[tuple[str, str]],
    owner_body: Optional[str],
) -> frozenset[str]:
    """Prim paths whose subtrees are the sensor's own robot: the mount prim,
    every rigid body under the articulation root, and every rigid body reachable
    from the mount's body through joints (links of an articulation whose root
    sits on one link, e.g. a wheeled base). With no articulation and no body
    joints, only the mount subtree."""
    mount = mount.rstrip("/")
    if mount in ("", WORLD_PRIM):
        # A world mount rides on no robot; "/World" as an own link would match
        # every hit under the stage and hide the whole scene.
        return frozenset()
    links = {mount}
    if articulation_root:
        links.update(p.rstrip("/") for p in bodies_under(articulation_root))
    if owner_body:
        adjacent: dict[str, set[str]] = {}
        for b0, b1 in joints:
            if b0 and b1:
                adjacent.setdefault(b0, set()).add(b1)
                adjacent.setdefault(b1, set()).add(b0)
        todo = [owner_body]
        seen = {owner_body}
        while todo:
            for nxt in adjacent.get(todo.pop(), ()):
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        links.update(p.rstrip("/") for p in seen)
    return frozenset(links)


def is_own(path: str, links: frozenset[str]) -> bool:
    return any(under(path, link) for link in links)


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
    def __init__(self, sim: Any, spec: RangeSpec, name: str = "range sensor") -> None:
        self._sim = sim
        self.spec = spec
        self.name = name
        self._xform: Any = None
        self._links: Optional[frozenset[str]] = None
        self._links_epoch = -1

    def readings(self) -> dict[str, Any]:
        return {"distance": float(self._sim.run(self._read))}

    def _scene_query(self) -> Any:
        from omni.physx import get_physx_scene_query_interface

        return get_physx_scene_query_interface()

    def _compute_links(self) -> frozenset[str]:
        """The sensor's own robot, from the stage. Sim thread."""
        from pxr import Usd, UsdPhysics

        stage = self._sim.world.stage
        mount = self.spec.parent_prim.rstrip("/")
        prim = stage.GetPrimAtPath(mount)

        def ancestor(has) -> Optional[str]:
            p = prim
            while p and p.IsValid() and p.GetPath().pathString != "/":
                if has(p):
                    return p.GetPath().pathString
                p = p.GetParent()
            return None

        art_root = ancestor(lambda p: p.HasAPI(UsdPhysics.ArticulationRootAPI))
        body = ancestor(lambda p: p.HasAPI(UsdPhysics.RigidBodyAPI))

        def bodies_under(root: str) -> list[str]:
            return [
                q.GetPath().pathString
                for q in Usd.PrimRange(stage.GetPrimAtPath(root))
                if q.HasAPI(UsdPhysics.RigidBodyAPI)
            ]

        joints = []
        if body:
            for q in stage.Traverse():
                if q.IsA(UsdPhysics.Joint):
                    joint = UsdPhysics.Joint(q)
                    t0 = joint.GetBody0Rel().GetTargets()
                    t1 = joint.GetBody1Rel().GetTargets()
                    joints.append(
                        (
                            t0[0].pathString if t0 else "",
                            t1[0].pathString if t1 else "",
                        )
                    )
        return own_link_paths(mount, art_root, bodies_under, joints, body)

    def own_links(self) -> frozenset[str]:
        """Cached; recomputed after a world reset."""
        epoch = getattr(self._sim, "_reset_epoch", 0)
        if self._links is None or epoch != self._links_epoch:
            self._links = self._compute_links()
            self._links_epoch = epoch
        return self._links

    def _read(self) -> float:
        """On the sim thread."""
        if not self._sim.world.is_playing():
            raise RuntimeError(
                f"{self.name}: the simulation is not playing, so there is no "
                "physics scene to raycast; play the simulation first"
            )
        return measure(self.spec, self._make_cast())

    def _mount_pose(self) -> tuple[Any, Any]:
        """World (position, wxyz quaternion) of the mount prim, on the sim thread."""
        # A fresh wrapper each read: one cached with reset_xform_properties=False
        # kept returning the spawn pose for a physics-driven chassis in Isaac 5.0
        # (the rays never moved with the rover); the per-read wrapper tracks it.
        # reset_xform_properties=False: the default rewrites the prim's xform ops,
        # which invalidates PhysX tensor views on a physics body while playing.
        return self._sim._isaac.SingleXFormPrim(
            self.spec.parent_prim, reset_xform_properties=False
        ).get_world_pose()

    def _make_cast(self) -> Cast:
        """A single-ray caster from the mount's pose right now (sim thread):
        distance along a unit ray in the sensor frame to the nearest hit
        outside the sensor's own robot, or None."""
        spec = self.spec
        pos, quat = self._mount_pose()
        pos = tuple(float(v) for v in pos)
        quat = tuple(float(v) for v in quat)
        # sensor frame -> world: parent pose composed with the local offset
        off = quat_rotate(quat, spec.local_position)
        origin = [pos[i] + off[i] for i in range(3)]
        sensor_quat = quat_mul(quat, spec.local_orientation_wxyz)
        links = self.own_links()
        query = self._scene_query()

        def cast(direction: Vec3) -> Optional[float]:
            world_dir = list(quat_rotate(sensor_quat, direction))
            best: list[float] = []

            def report(hit: Any) -> bool:
                body = str(getattr(hit, "rigid_body", "") or "")
                collider = str(getattr(hit, "collision", "") or "")
                if is_own(body, links) or is_own(collider, links):
                    return True  # the sensor's own robot: keep looking
                d = float(getattr(hit, "distance", 0.0))
                if not best or d < best[0]:
                    best[:] = [d]
                return True  # raycast_all is unordered: visit every hit

            query.raycast_all(origin, world_dir, spec.range_max_m, report)
            return best[0] if best else None

        return cast
