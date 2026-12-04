"""Wheeled (differential / skid-steer / car-like) bases: attribute parsing, the
car-like turning-radius limit, and the chassis footprint and wheel numbers read
from a USD stage.

Ported in spirit from viam-mujoco-sim's base (wheels, kinematics "ackermann",
planning_geometry "box"), with the same Viam semantics. The base frame is the
chassis link's frame turned so +y is forward and +x right (metres, radians).
Everything is pure Python and numpy except the stage_* functions (pxr, sim
thread only).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .swerve import FORWARD_AXES, to_viam_xy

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
    return {
        "kinematics": kinematics,
        "min_turning_radius_m": radius,
        "planning_geometry": geometry,
        "forward_axis": forward_axis,
    }


def ackermann_clamp(linear: float, yaw_rate: float, radius: float) -> float:
    """The yaw rate (rad/s) a car-like base with this tightest turn (m) can
    make at this speed (m/s): |yaw rate| <= |speed| / radius, so none at
    standstill. Wheels don't steer: it limits the diff-drive command."""
    limit = abs(linear) / radius
    return max(-limit, min(limit, yaw_rate))


def footprint_box(
    points: Sequence[Sequence[float]], forward_axis: str
) -> tuple[tuple[float, float, float], tuple[float, float, float]] | None:
    """The box around points (n x 3, the chassis link's frame, metres) as
    (dims, center) in the base frame (x right, y forward, z up); None for no
    points. dims are the extents along x, y, z."""
    pts = np.asarray(points, float).reshape(-1, 3)
    if not len(pts):
        return None
    xy = np.array([to_viam_xy(p[:2], forward_axis) for p in pts])
    lo = np.array([xy[:, 0].min(), xy[:, 1].min(), pts[:, 2].min()])
    hi = np.array([xy[:, 0].max(), xy[:, 1].max(), pts[:, 2].max()])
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


def _collision_points(root: Any, frame: Any, skip: Sequence[str] = ()) -> np.ndarray:
    """Collision prims' extreme points under root, in `frame`'s (a prim)
    coordinates and metres, leaving out the subtrees at `skip` paths."""
    from pxr import Usd, UsdGeom, UsdPhysics

    from .stage_geometry import _matrix, moved

    cache = UsdGeom.XformCache()
    meters = UsdGeom.GetStageMetersPerUnit(root.GetStage()) or 1.0
    out = []
    it = iter(Usd.PrimRange(root, Usd.TraverseInstanceProxies()))
    for prim in it:
        path = str(prim.GetPath())
        if any(path == s or path.startswith(s + "/") for s in skip):
            it.PruneChildren()
            continue
        if not prim.IsA(UsdGeom.Gprim) or not prim.HasAPI(UsdPhysics.CollisionAPI):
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


def stage_footprint(root: Any, chassis_path: str, forward_axis: str):
    """(dims, center) in the base frame of the box around the robot's collision
    geometry, from the prims under `root` (the robot prim) in the chassis link's
    frame; None if it has none. Left out: whatever hangs off a movable joint
    (wheels, casters, arms), which is not the footprint."""
    from pxr import UsdPhysics

    stage = root.GetStage()
    skip = []
    for joint in _joint_prims(root).values():
        if joint.IsA(UsdPhysics.FixedJoint):
            continue
        targets = UsdPhysics.Joint(joint).GetBody1Rel().GetTargets()
        skip.extend(str(t) for t in targets)
    points = _collision_points(root, stage.GetPrimAtPath(chassis_path), skip)
    return footprint_box(points, forward_axis)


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

    positions, radii = {}, []
    for name in [*left, *right]:
        prim = joints.get(name)
        if prim is None or not prim.IsA(UsdPhysics.RevoluteJoint):
            raise ValueError(f"no revolute joint {name!r} under {root.GetPath()}")
        j = UsdPhysics.RevoluteJoint(prim)
        positions[name] = in_chassis(j, name)[:3, 3]
        link = stage.GetPrimAtPath(j.GetBody1Rel().GetTargets()[0])
        _, f1 = frames(j)
        points = _collision_points(link, link)
        radii.append(radius_from_points(points, f1[:3, 3], f1[:3, :3] @ axes[j.GetAxisAttr().Get()]) if len(points) else 0.0)
    track = track_from_joints(
        [positions[n] for n in left], [positions[n] for n in right], forward_axis
    )
    return track, agreed_radius(radii)
