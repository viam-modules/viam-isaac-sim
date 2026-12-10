"""Wheeled (differential / skid-steer / car-like) bases: attribute parsing, the
car-like turning-radius limit, and the chassis footprint and wheel numbers read
from a USD stage.

Ported in spirit from viam-mujoco-sim's base (wheels, kinematics "ackermann",
planning_geometry "box"), with the same Viam semantics. The base frame is the
chassis link's own frame (the base component's frame orientation is applied to
that link), so +x is the link's x whatever its forward_axis (metres, radians).
Everything is pure Python and numpy except the stage_* functions (pxr, sim
thread only).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from viam.logging import getLogger

from .swerve import FORWARD_AXES, to_viam_xy

LOGGER = getLogger("viam-isaac-sim")

KINEMATICS = ("differential", "ackermann")
PLANNING_GEOMETRIES = ("box", "mesh")
WHEEL_AGREEMENT = 0.05  # driven wheels' radii must agree within this fraction


def _names(value: Any, what: str) -> list[str]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, str)
        or not value
        or not all(isinstance(v, str) and v for v in value)
    ):
        raise ValueError(f"{what} must be a non-empty list of joint names")
    names = list(value)
    if len(set(names)) != len(names):
        raise ValueError(f"{what} lists a joint twice")
    return names


def parse_wheel_sides(
    attrs: Mapping[str, Any], preset: Mapping[str, Any] | None = None
) -> tuple[list[str], list[str]] | None:
    """The driven joints per side, (left, right), from `wheels`
    ({"left": [...], "right": [...]}) or `wheel_joints` ([left, right]), else
    the asset's `wheels`/`wheel_joints`; None when none are given. Every joint
    on a side gets that side's wheel speed."""
    wheels, pair = attrs.get("wheels"), attrs.get("wheel_joints")
    if wheels is not None and pair is not None:
        raise ValueError("set wheels or wheel_joints, not both")
    if wheels is None and pair is None and preset:
        wheels, pair = preset.get("wheels"), preset.get("wheel_joints")
    if wheels is not None:
        if not isinstance(wheels, Mapping) or set(wheels) != {"left", "right"}:
            raise ValueError('wheels must be {"left": [joint, ...], "right": [joint, ...]}')
        left = _names(wheels["left"], "wheels.left")
        right = _names(wheels["right"], "wheels.right")
    elif pair is not None:
        if (
            not isinstance(pair, Sequence)
            or isinstance(pair, str)
            or len(pair) != 2
            or not all(isinstance(v, str) and v for v in pair)
        ):
            raise ValueError("wheel_joints must be [left_joint_name, right_joint_name]")
        left, right = [pair[0]], [pair[1]]
    else:
        return None
    both = set(left) & set(right)
    if both:
        raise ValueError(f"wheels: {sorted(both)} are on both sides")
    return left, right


def parse_wheeled_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Check a wheeled base's attributes; returns kinematics,
    min_turning_radius_m (None unless ackermann), planning_geometry and
    forward_axis. The wheel sides are checked by parse_wheel_sides."""
    kinematics = attrs.get("kinematics") or "differential"
    if kinematics == "swerve":
        raise ValueError('kinematics "swerve": describe the modules with swerve_modules')
    if kinematics not in KINEMATICS:
        raise ValueError(f"kinematics must be one of {list(KINEMATICS)}, not {kinematics!r}")
    radius = attrs.get("min_turning_radius_m")
    if kinematics == "ackermann":
        try:
            radius = float(radius)
        except (TypeError, ValueError):
            raise ValueError(
                'kinematics "ackermann" needs min_turning_radius_m (metres, at the base origin)'
            ) from None
        if not (math.isfinite(radius) and radius > 0):
            raise ValueError("min_turning_radius_m must be a positive number")
    elif radius is not None:
        raise ValueError('min_turning_radius_m is for kinematics "ackermann"')
    geometry = attrs.get("planning_geometry") or "box"
    if geometry not in PLANNING_GEOMETRIES:
        raise ValueError(f'planning_geometry must be "box" or "mesh", not {geometry!r}')
    if geometry == "mesh":
        raise ValueError(
            'planning_geometry "mesh" is not implemented for wheeled bases in Isaac Sim; use "box"'
        )
    forward_axis = attrs.get("forward_axis") or "+x"
    if forward_axis not in FORWARD_AXES:
        raise ValueError(f"forward_axis must be one of {sorted(FORWARD_AXES)}, not {forward_axis!r}")
    closed_loop = attrs.get("closed_loop")
    if closed_loop is not None and not isinstance(closed_loop, bool):
        raise ValueError("closed_loop must be true or false")
    return {
        "kinematics": kinematics,
        "min_turning_radius_m": radius,
        "planning_geometry": geometry,
        "forward_axis": forward_axis,
        "closed_loop": closed_loop,
    }


# viam-mujoco-sim attributes this module doesn't read: refused rather than silently
# ignored, so a ported config doesn't run with different limits than it says.
MUJOCO_ATTRS = {
    "max_angular_dps": 'use max_angular_rps (rad/s; degrees per second x 0.01745)',
    "move_timeout_margin_sec": "there is no such setting; closed-loop moves fail on a 3 s stall or a generous wall-clock budget",
    "mjcf": "there are no MJCF files here; use asset (jetbot, jackal) or usd_path",
    "chassis": "use chassis_link",
}
MUJOCO_WHEELED_ATTRS = {"wheel_radius_m": "use wheel_radius (metres)"}


def reject_mujoco_attrs(attrs: Mapping[str, Any], wheeled: bool) -> None:
    """Refuse viam-mujoco-sim base attributes that would be silently ignored,
    naming this module's equivalent. `wheeled`: a wheel-driven base (swerve
    bases do take wheel_radius_m)."""
    for key, hint in {**MUJOCO_ATTRS, **(MUJOCO_WHEELED_ATTRS if wheeled else {})}.items():
        if key in attrs:
            raise ValueError(f"attribute {key!r} is a viam-mujoco-sim one and has no effect here: {hint}")
    if "drive" in attrs:
        raise ValueError(
            'attribute "drive" is a viam-mujoco-sim one and has no effect here: "ideal" drive is not '
            "available (wheels are always driven through their joints); MoveStraight and Spin are "
            "closed on the chassis pose by default for a skid-steer, or set closed_loop: true"
        )


def wants_closed_loop(closed_loop: bool | None, sides: Sequence[int]) -> bool:
    """MoveStraight/Spin close on the chassis pose when closed_loop says so, else
    for a skid-steer (any side with more than one wheel joint), which slips."""
    if closed_loop is not None:
        return closed_loop
    return any(n > 1 for n in sides)


GOAL_ACCEL_MPS2 = 0.5  # MoveStraight braking ramp
GOAL_ANGULAR_ACCEL = 1.0  # Spin braking ramp, rad/s^2
GOAL_MIN_MPS = 0.02  # the ramp's least speed (or the command, if slower)
GOAL_MIN_RAD_S = math.radians(8)  # slower and a skid-steer's wheels slip without turning it (Jackal)
GOAL_PROGRESS_M = 1e-3  # less progress than this (or its angle) counts as none
GOAL_STALL_S = 3.0
# close enough to finish: at its creep speed a slipping skid-steer can't make the
# last few tenths of a degree (seen in Isaac: a Jackal stopped 0.3 deg short of 90)
GOAL_DONE_RAD = math.radians(1.0)
GOAL_DONE_M = 0.003
GOAL_HEADING_GAIN = 2.0  # 1/s: yaw rate per radian off the heading a straight move set off on


class DiffGoal:
    """One closed-loop MoveStraight (metres) or Spin (radians) of a differential
    or skid-steer base, steered from the chassis pose (x, y and unwrapped yaw,
    in the world). The sign of target is the direction; rate (m/s or rad/s) the
    cruise speed, slowed on the way in. Fed once per physics step."""

    def __init__(self, kind: str, target: float, rate: float, stall_s: float = GOAL_STALL_S) -> None:
        import threading

        if kind not in ("straight", "spin"):
            raise ValueError(f"unknown goal {kind!r}")
        self.kind = kind
        self.target = float(target)
        self.rate = abs(float(rate))
        self.stall_s = stall_s
        self.done = threading.Event()
        self.error: Exception | None = None
        self._start: tuple[float, float, float] | None = None
        self._best = abs(self.target)
        self._best_t = 0.0
        # progress that resets the stall clock: the fixed floor, but no more than a
        # tenth of what the slowest commanded speed covers in the stall window, so a
        # very slow move is not called stalled while it creeps along
        spin = kind == "spin"
        self._least = min(self.rate, max(0.1 * self.rate, GOAL_MIN_RAD_S if spin else GOAL_MIN_MPS))
        self._epsilon = min(
            math.radians(0.1) if spin else GOAL_PROGRESS_M, 0.1 * self._least * stall_s
        )
        if self.target == 0.0:
            self.done.set()

    def finish(self, error: Exception | None = None) -> None:
        if not self.done.is_set():
            self.error = error
            self.done.set()

    def command(self, x: float, y: float, yaw: float, now: float) -> tuple[float, float]:
        """(linear m/s, angular rad/s) for the base now; (0, 0) once done."""
        if self.done.is_set():
            return 0.0, 0.0
        if self._start is None:
            self._start, self._best_t = (x, y, yaw), now
        x0, y0, yaw0 = self._start
        spin = self.kind == "spin"
        sign = math.copysign(1.0, self.target)
        progress = yaw - yaw0 if spin else (x - x0) * math.cos(yaw0) + (y - y0) * math.sin(yaw0)
        remaining = abs(self.target) - progress * sign
        if remaining <= (GOAL_DONE_RAD if spin else GOAL_DONE_M):
            self.finish()
            return 0.0, 0.0
        if remaining < self._best - self._epsilon:
            self._best, self._best_t = remaining, now
        elif now - self._best_t >= self.stall_s:
            done = math.degrees(progress) if spin else 1000 * progress
            wanted = math.degrees(self.target) if spin else 1000 * self.target
            self.finish(RuntimeError(
                f"base stalled: moved {done:.0f} of {wanted:.0f} {'deg' if spin else 'mm'}, "
                f"then made no progress for {self.stall_s:g} s (blocked?)"
            ))
            return 0.0, 0.0
        accel = GOAL_ANGULAR_ACCEL if spin else GOAL_ACCEL_MPS2
        speed = sign * max(self._least, min(self.rate, math.sqrt(2 * accel * remaining)))
        if spin:
            return 0.0, speed
        return speed, GOAL_HEADING_GAIN * math.remainder(yaw0 - yaw, math.tau)


def ackermann_clamp(linear: float, yaw_rate: float, radius: float) -> float:
    """The yaw rate (rad/s) a car-like base with this tightest turn (m) can
    make at this speed (m/s): |yaw rate| <= |speed| / radius, so none at
    standstill. Wheels don't steer: it limits the diff-drive command."""
    limit = abs(linear) / radius
    return max(-limit, min(limit, yaw_rate))


def footprint_box(
    points: Sequence[Sequence[float]],
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """The box around points (n x 3, the chassis link's frame, metres) as
    (dims, center) in that same frame, which is the base component's frame
    axes (the frame's orientation goes straight onto the chassis link): dims
    are the extents along x, y, z; None for no points."""
    pts = np.asarray(points, float).reshape(-1, 3)
    if not len(pts):
        return None
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    return tuple(float(v) for v in hi - lo), tuple(float(v) for v in (lo + hi) / 2)  # type: ignore[return-value]


def track_from_joints(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]], forward_axis: str
) -> float:
    """The distance between the sides' mean joint positions (the chassis
    link's frame, metres), measured across the base."""
    side = lambda joints: float(np.mean([to_viam_xy(p[:2], forward_axis)[0] for p in joints]))
    track = abs(side(right) - side(left))
    if not track > 0.01:
        raise ValueError(f"the wheel sides are {track:.4f} m apart")
    return track


def sides_swapped(
    left: Sequence[Sequence[float]], right: Sequence[Sequence[float]], forward_axis: str
) -> bool:
    """True when the mean left wheel is not on the vehicle's left (Viam +x is
    right) given forward_axis."""
    side = lambda joints: float(np.mean([to_viam_xy(p[:2], forward_axis)[0] for p in joints]))
    return side(left) > side(right)


def radius_from_points(
    points: Sequence[Sequence[float]], anchor: Sequence[float], axle: Sequence[float]
) -> float:
    """A wheel's radius: its furthest point from the axle line through
    anchor along axle."""
    a = np.asarray(axle, float)
    a = a / np.linalg.norm(a)
    d = np.asarray(points, float).reshape(-1, 3) - np.asarray(anchor, float)
    return float(np.linalg.norm(d - np.outer(d @ a, a), axis=1).max())


def agreed_radius(radii: Sequence[float]) -> float:
    if not radii or min(radii) <= 0:
        raise ValueError("a wheel has no collision geometry")
    if max(radii) > min(radii) * (1.0 + WHEEL_AGREEMENT):
        raise ValueError(f"the wheels' radii disagree: {[round(r, 4) for r in radii]}")
    return float(np.mean(radii))


# --- reading the stage (pxr, sim thread) ---


def _gprim_points(prim: Any) -> np.ndarray:
    """A gprim's extreme points in its own frame: a cylinder, capsule or sphere
    by its dimensions, anything else by its mesh (or extent box)."""
    from pxr import UsdGeom

    from .stage_geometry import _triangles

    ring = lambda r, h, axis: np.array(
        [
            np.roll([r * math.cos(t), r * math.sin(t), z], "XYZ".index(axis) + 1)
            for z in (-h, h)
            for t in np.linspace(0.0, math.tau, 16, endpoint=False)
        ]
    )  # the ring's normal axis is z before the roll
    if prim.IsA(UsdGeom.Cylinder):
        c = UsdGeom.Cylinder(prim)
        return ring(float(c.GetRadiusAttr().Get()), float(c.GetHeightAttr().Get()) / 2, str(c.GetAxisAttr().Get()))
    if prim.IsA(UsdGeom.Capsule):
        c = UsdGeom.Capsule(prim)
        r, h = float(c.GetRadiusAttr().Get()), float(c.GetHeightAttr().Get()) / 2
        return ring(r, h + r, str(c.GetAxisAttr().Get()))  # end caps as flat rings: a slight overestimate
    if prim.IsA(UsdGeom.Sphere):
        r = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
        return np.array([s * r * e for s in (-1, 1) for e in np.eye(3)])
    return _triangles(prim)[0]


def metres_per_local_unit(prim: Any) -> float:
    """Metres in one unit of the prim's own frame: the stage's metersPerUnit
    times the scale of the prim's world transform (a robot authored in cm under
    a 0.01-scaled parent has its lengths in cm of that prim's frame)."""
    from pxr import UsdGeom

    meters = UsdGeom.GetStageMetersPerUnit(prim.GetStage()) or 1.0
    world = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    scale = float(np.linalg.norm([world[0][0], world[0][1], world[0][2]]))
    return meters * (scale or 1.0)


def _collision_points(
    root: Any, frame: Any, skip: Sequence[str] = (), keep: Any = None
) -> np.ndarray:
    """Collision prims' extreme points under root, in `frame`'s (a prim)
    axes and metres (the frame's own world scale included), leaving out the
    subtrees at `skip` paths and any prim whose path `keep` (when given)
    rejects."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from .stage_geometry import _matrix, moved

    cache = UsdGeom.XformCache()
    meters = metres_per_local_unit(frame)
    out = []
    it = iter(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    for prim in it:
        path = str(prim.GetPath())
        if any(path == s or path.startswith(s + "/") for s in skip):
            it.PruneChildren()
            continue
        if not prim.IsA(UsdGeom.Gprim) or not prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        if keep is not None and not keep(path):
            continue
        enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        if enabled is False:
            continue
        points = _gprim_points(prim)
        if len(points):
            relative, _ = cache.ComputeRelativeTransform(prim, frame)
            out.append(moved(_matrix(relative), points) * meters)
    return np.vstack(out) if out else np.zeros((0, 3))


def _joint_prims(root: Any) -> dict[str, Any]:
    from pxr import Usd, UsdPhysics

    return {p.GetName(): p for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.Joint)}


def _fixed_to_chassis(root: Any, chassis_path: str) -> tuple[set[str], set[str]]:
    """(links held to the chassis by fixed joints, every link a joint names),
    as prim paths. Fixed joints are followed in either direction."""
    from pxr import UsdPhysics

    bodies: set[str] = {chassis_path}
    fixed: dict[str, set[str]] = {}
    for joint in _joint_prims(root).values():
        j = UsdPhysics.Joint(joint)
        ends = [
            str(t)
            for rel in (j.GetBody0Rel(), j.GetBody1Rel())
            for t in rel.GetTargets()
        ]
        bodies.update(ends)
        if joint.IsA(UsdPhysics.FixedJoint) and len(ends) == 2:
            fixed.setdefault(ends[0], set()).add(ends[1])
            fixed.setdefault(ends[1], set()).add(ends[0])
    held, todo = {chassis_path}, [chassis_path]
    while todo:
        for other in fixed.get(todo.pop(), ()):
            if other not in held:
                held.add(other)
                todo.append(other)
    return held, bodies


def stage_footprint(root: Any, chassis_path: str):
    """(dims, center) in the base component's frame axes (the chassis link's
    own) of the box around the robot's collision geometry, from the prims under
    `root` (the robot prim) in the chassis link's frame; None if it has none.
    Only links held to the chassis through fixed joints count: wheels, casters
    and arms (and whatever is fixed on to them) are not the footprint. Collision
    prims under no link a joint names are kept."""
    held, bodies = _fixed_to_chassis(root, chassis_path)

    def owner(path: str) -> str | None:
        while path and path != "/":
            if path in bodies:
                return path
            path = path.rsplit("/", 1)[0]
        return None

    stage = root.GetStage()
    points = _collision_points(
        root,
        stage.GetPrimAtPath(chassis_path),
        keep=lambda path: owner(path) is None or owner(path) in held,
    )
    return footprint_box(points)


def stage_wheels(
    root: Any, chassis_path: str, left: Sequence[str], right: Sequence[str], forward_axis: str
) -> tuple[float, float]:
    """(track, radius) in metres from the wheel joints under `root`: the track
    from where the joints sit in the chassis link's frame (their authored
    frames, not the links' xforms, which are whatever physics last wrote), the
    radius from the wheels' collision geometry about their axles."""
    from pxr import UsdPhysics

    from .stage_geometry import _pose

    stage = root.GetStage()
    joints = _joint_prims(root)
    by_child = {}
    for prim in joints.values():
        targets = UsdPhysics.Joint(prim).GetBody1Rel().GetTargets()
        if targets:
            by_child[str(targets[0])] = prim
    chassis = chassis_path.rsplit("/", 1)[-1]
    axes = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}

    def frames(j: Any) -> tuple[np.ndarray, np.ndarray]:
        return (
            _pose(j.GetLocalPos0Attr().Get(), j.GetLocalRot0Attr().Get()),
            _pose(j.GetLocalPos1Attr().Get(), j.GetLocalRot1Attr().Get()),
        )

    def in_chassis(j: Any, name: str) -> np.ndarray:
        """The joint's frame on its parent, in the chassis link's frame."""
        path, chain = str(j.GetBody0Rel().GetTargets()[0]), np.eye(4)
        while path.rsplit("/", 1)[-1] != chassis:
            above = by_child.get(path)
            if above is None:
                raise ValueError(f"wheel joint {name!r} doesn't hang off the chassis link {chassis!r}")
            f0, f1 = frames(UsdPhysics.Joint(above))
            chain = f0 @ np.linalg.inv(f1) @ chain
            path = str(UsdPhysics.Joint(above).GetBody0Rel().GetTargets()[0])
        return chain @ frames(j)[0]

    chassis_m = metres_per_local_unit(stage.GetPrimAtPath(chassis_path))
    positions, radii = {}, []
    for name in [*left, *right]:
        prim = joints.get(name)
        if prim is None or not prim.IsA(UsdPhysics.RevoluteJoint):
            raise ValueError(f"no revolute joint {name!r} under {root.GetPath()}")
        j = UsdPhysics.RevoluteJoint(prim)
        positions[name] = in_chassis(j, name)[:3, 3] * chassis_m
        link = stage.GetPrimAtPath(j.GetBody1Rel().GetTargets()[0])
        _, f1 = frames(j)
        points = _collision_points(link, link)  # metres
        anchor = f1[:3, 3] * metres_per_local_unit(link)
        radii.append(radius_from_points(points, anchor, f1[:3, :3] @ axes[j.GetAxisAttr().Get()]) if len(points) else 0.0)
    left_xy, right_xy = [positions[n] for n in left], [positions[n] for n in right]
    if sides_swapped(left_xy, right_xy, forward_axis):
        LOGGER.warning(
            "wheeled base: the left wheels %s sit on the vehicle's right for "
            "forward_axis %s; left and right are the vehicle's own sides, so "
            "check left_wheels / right_wheels (the track is unaffected, but "
            "differential steering turns the wrong way)",
            list(left),
            forward_axis,
        )
    track = track_from_joints(left_xy, right_xy, forward_axis)
    return track, agreed_radius(radii)
