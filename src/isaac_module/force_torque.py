"""Wrist force-torque handle: frame transform, low-pass filter, noise, tare.

The wrench source is the incoming joint force PhysX reports for the child link
of one joint of the arm's articulation: the force and torque the arm side
transmits through that joint to everything beyond it, expressed in the child
side's joint frame. For the arm's last joint that is the load on the flange
(the gripper and what it holds or touches) plus the weight of the last link.

Contract (shared with viam-labs:mujoco-sim:force_torque): readings are the
wrench the tool exerts on the flange, in the arm's end-effector frame (z out of
the flange) and about its origin, so a hanging gripper reads its weight along
+Z. PhysX reports the opposite quantity (what the arm exerts on the tool), so
the transform negates it.
"""

from __future__ import annotations

import math
import random
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional, Sequence

from .spatial import Quat, Vec3, quat_conj, quat_mul, quat_rotate

if TYPE_CHECKING:
    from .sim_manager import SimManager

GRAVITY_M_S2 = 9.81
DEFAULT_FILTER_S = 0.02
# PhysX: the spatial force the parent exerts on the child. The sensor reports
# the reaction, the tool's push on the flange.
INCOMING_SIGN = -1.0

Wrench = tuple[float, float, float, float, float, float]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


@dataclass(frozen=True)
class JointFrame:
    """Where the end-effector frame sits in a joint's child-side frame."""

    link: str  # the child link's name in the articulation
    # joint-frame vectors to end-effector-frame vectors
    rotation: Quat = (1.0, 0.0, 0.0, 0.0)
    # the joint frame's origin, in end-effector-frame coordinates
    origin: Vec3 = (0.0, 0.0, 0.0)


def wrench_in_ee_frame(
    raw: Sequence[float], rotation: Quat, origin: Vec3, sign: float = INCOMING_SIGN
) -> Wrench:
    """Re-express a joint-frame wrench (force xyz, torque xyz) in the end-effector
    frame, about its origin: tau_ee = R tau + d x (R f) with d the joint origin
    in the end-effector frame. sign flips action/reaction."""
    force = quat_rotate(rotation, (raw[0], raw[1], raw[2]))
    torque = quat_rotate(rotation, (raw[3], raw[4], raw[5]))
    torque = _add(torque, _cross(origin, force))
    return (
        sign * force[0],
        sign * force[1],
        sign * force[2],
        sign * torque[0],
        sign * torque[1],
        sign * torque[2],
    )


def frame_between(
    joint_frame_position: Vec3,
    joint_frame_rotation: Quat,
    ee_position: Vec3,
    ee_rotation: Quat,
    link: str,
) -> JointFrame:
    """The joint-to-end-effector transform from the two frames' world poses."""
    inverse_ee = quat_conj(ee_rotation)
    delta = (
        joint_frame_position[0] - ee_position[0],
        joint_frame_position[1] - ee_position[1],
        joint_frame_position[2] - ee_position[2],
    )
    return JointFrame(
        link=link,
        rotation=quat_mul(inverse_ee, joint_frame_rotation),
        origin=quat_rotate(inverse_ee, delta),
    )


@dataclass(frozen=True)
class ForceTorqueSpec:
    arm: str
    filter_s: float = DEFAULT_FILTER_S
    force_noise_n: float = 0.0
    torque_noise_nm: float = 0.0
    seed: int = 0
    joint: Optional[str] = None  # default: the arm's last joint
    mock_mass_kg: float = 0.0  # mock mode: a tool of this mass hangs from the flange

    @classmethod
    def from_attrs(cls, attrs: dict[str, Any]) -> "ForceTorqueSpec":
        arm = attrs.get("arm")
        if not isinstance(arm, str) or not arm:
            raise ValueError(
                'set "arm" to the viam-labs:isaac-sim:arm component name'
            )

        def number(key: str, default: float) -> float:
            value = attrs.get(key, default)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{key} must be a number")
            value = float(value)
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{key} must be finite and 0 or more")
            return value

        seed = attrs.get("seed", 0)
        if (
            isinstance(seed, bool)
            or not isinstance(seed, (int, float))
            or int(seed) != seed
            or seed < 0
        ):
            raise ValueError("seed must be an integer, 0 or more")
        joint = attrs.get("joint")
        if joint is not None and (not isinstance(joint, str) or not joint):
            raise ValueError("joint must be a joint name")
        return cls(
            arm=arm,
            filter_s=number("filter_s", DEFAULT_FILTER_S),
            force_noise_n=number("force_noise_n", 0.0),
            torque_noise_nm=number("torque_noise_nm", 0.0),
            seed=int(seed),
            joint=joint,
            mock_mass_kg=number("mock_mass_kg", 0.0),
        )


# A source reads (raw end-effector-frame wrench, sim time in s) on the sim thread.
WrenchSource = Callable[[], tuple[Wrench, float]]


class ForceTorqueHandle:
    """Filter, noise and tare around a wrench source. Reads from several
    threads take turns on a lock; the source itself runs on the sim thread."""

    def __init__(
        self,
        sim: "SimManager",
        spec: ForceTorqueSpec,
        source: WrenchSource,
    ) -> None:
        self._sim = sim
        self.spec = spec
        self._source = source
        self._rng = random.Random(spec.seed)
        self._filtered: Optional[list[float]] = None
        self._filtered_t = 0.0
        self._tare: Optional[tuple[float, ...]] = None
        self._lock = threading.Lock()

    def _filter(self, raw: Wrench, t: float) -> list[float]:
        tau = self.spec.filter_s
        if self._filtered is None or tau <= 0.0:
            self._filtered = list(raw)
        else:
            dt = max(0.0, t - self._filtered_t)
            alpha = 1.0 - math.exp(-dt / tau)
            self._filtered = [
                old + alpha * (new - old) for old, new in zip(self._filtered, raw)
            ]
        self._filtered_t = t
        return list(self._filtered)

    def _current(self) -> list[float]:
        # mock mode has no sim thread to hop to
        run = self._source if getattr(self._sim, "mock", False) else None
        raw, t = run() if run else self._sim.run(self._source)
        return self._filter(raw, t)

    def readings(self) -> dict[str, Any]:
        with self._lock:
            return self._readings()

    def _readings(self) -> dict[str, Any]:
        value = self._current()
        if self._tare is not None:
            value = [v - t for v, t in zip(value, self._tare)]
        noise = [self.spec.force_noise_n] * 3 + [self.spec.torque_noise_nm] * 3
        value = [
            v + (self._rng.gauss(0.0, sigma) if sigma > 0.0 else 0.0)
            for v, sigma in zip(value, noise)
        ]
        return {
            "force": {"x": value[0], "y": value[1], "z": value[2]},
            "torque": {"x": value[3], "y": value[4], "z": value[5]},
            "tared": self._tare is not None,
        }

    def tare(self) -> None:
        """Subtract the current (noise-free, filtered) reading from now on."""
        with self._lock:
            self._tare = tuple(self._current())

    def untare(self) -> None:
        with self._lock:
            self._tare = None


def mock_source(sim: "SimManager", spec: ForceTorqueSpec) -> WrenchSource:
    """A tool of mock_mass_kg hanging from the flange: its weight along +Z."""
    force_z = spec.mock_mass_kg * GRAVITY_M_S2

    def read() -> tuple[Wrench, float]:
        return (0.0, 0.0, force_z, 0.0, 0.0, 0.0), sim._mock_sim_time_s

    return read


def isaac_source(
    sim: "SimManager",
    spec: ForceTorqueSpec,
    resolve_frame: Optional[Callable[[Any, Optional[str]], JointFrame]] = None,
) -> WrenchSource:
    """Read the wrench from the arm's articulation, on the sim thread.

    The arm is looked up on every read, so a closed arm errors instead of
    reading a stale articulation, and the link row is looked up on every read
    because attaching a gripper rebuilds the articulation view."""
    resolve = resolve_frame or usd_joint_frame
    cached: dict[str, JointFrame] = {}

    def read() -> tuple[Wrench, float]:
        entry = sim._handles.get(spec.arm)
        arm = entry[1] if entry else None
        art = getattr(arm, "_art", None)
        if art is None:
            raise RuntimeError(f"arm {spec.arm!r} is not attached to the sim")
        if "frame" not in cached:
            cached["frame"] = resolve(arm, spec.joint)
        frame = cached["frame"]
        view = art._articulation_view
        row = int(view.get_link_index(frame.link))
        forces = art.get_measured_joint_forces()
        raw = [float(v) for v in forces[row]]
        wrench = wrench_in_ee_frame(raw, frame.rotation, frame.origin)
        return wrench, float(sim.world.current_time)

    return read


def usd_joint_frame(arm: Any, joint_name: Optional[str]) -> JointFrame:
    """Find the joint in the arm's USD (the last arm joint by default) and
    place the end-effector frame in its child-side frame. Sim thread only."""
    from pxr import Usd, UsdPhysics

    sim = arm._sim
    name = joint_name or arm.joint_names()[-1]
    root = sim._isaac.get_prim_at_path(arm._prim_path)
    joint = next(
        (
            prim
            for prim in Usd.PrimRange(root)
            if prim.GetName() == name and prim.IsA(UsdPhysics.Joint)
        ),
        None,
    )
    if joint is None:
        raise ValueError(f"joint {name!r} not found under {arm._prim_path}")
    usd_joint = UsdPhysics.Joint(joint)
    targets = usd_joint.GetBody1Rel().GetTargets()
    if not targets:
        raise ValueError(f"joint {name!r} has no child body")
    body_path = str(targets[0])
    quat = usd_joint.GetLocalRot1Attr().Get()
    local_rotation = (
        float(quat.GetReal()),
        *(float(v) for v in quat.GetImaginary()),
    )
    local_position = tuple(float(v) for v in usd_joint.GetLocalPos1Attr().Get())
    if arm._ee is None:
        raise ValueError(
            "set end_effector_prim in the arm config to place the sensor frame"
        )
    body_position, body_rotation = sim._isaac.SingleXFormPrim(body_path).get_world_pose()
    body_rotation = tuple(float(v) for v in body_rotation)
    joint_position = _add(
        tuple(float(v) for v in body_position),
        quat_rotate(body_rotation, local_position),
    )
    joint_rotation = quat_mul(body_rotation, local_rotation)
    ee_position, ee_rotation = arm._ee.get_world_pose()
    return frame_between(
        joint_position,
        joint_rotation,
        tuple(float(v) for v in ee_position),
        tuple(float(v) for v in ee_rotation),
        body_path.rsplit("/", 1)[-1],
    )
