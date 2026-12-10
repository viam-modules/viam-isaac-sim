"""Wrist force-torque handle: frame transform, low-pass filter, noise, tare.

The wrench source is the incoming joint force PhysX reports for the child link
of one joint of the arm's articulation: the force and torque the arm side
transmits through that joint to everything beyond it, expressed in the child
side's joint frame. By default that joint is the tool's mount (the gripper's
fixed joint to the last arm link), so the wrench is the tool and what it holds
or touches; with no gripper mount it is the arm's last joint, which also
carries the last link's weight. Rows are found by full body path.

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

from viam.logging import getLogger

from .spatial import Quat, Vec3, quat_conj, quat_mul, quat_rotate

if TYPE_CHECKING:
    from .sim_manager import SimManager

LOGGER = getLogger("viam-isaac-sim")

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


class JointLookupError(ValueError):
    """The measured joint (or its bodies) could not be found. Deterministic
    for a given set of link paths, so the failure is cached; other errors are
    retried."""


@dataclass(frozen=True)
class JointFrame:
    """Where the end-effector frame sits in a joint's child-side frame."""

    link: str  # the child link's full body path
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
    joint: Optional[str] = None  # default: the tool's mount joint, else the last arm joint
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
    """Filter, noise and tare around a wrench source.

    Once attach()ed (Isaac mode) the source is sampled and low-passed on every
    physics step, on the sim thread, as the MuJoCo model does; reads return the
    latest filtered value. Before that (mock mode, or no step has run yet) a
    read samples the source itself. The lock only guards the filter state: it
    is never held while waiting for the sim thread."""

    def __init__(
        self,
        sim: "SimManager",
        spec: ForceTorqueSpec,
        source: WrenchSource,
        callback_name: str = "force_torque",
    ) -> None:
        self._sim = sim
        self.spec = spec
        self._source = source
        self._callback_name = callback_name
        self._rng = random.Random(spec.seed)
        self._filtered: Optional[list[float]] = None
        self._filtered_t = 0.0
        self._tare: Optional[tuple[float, ...]] = None
        self._error: Optional[BaseException] = None
        self._attached = False
        self._lock = threading.Lock()

    # -- stepping ---------------------------------------------------------

    def attach(self) -> None:
        """Sample on every physics step. Sim thread, or any thread through run()."""
        if self._attached:
            return
        self._sim.world.add_physics_callback(self._callback_name, self._on_physics_step)
        self._attached = True

    def close(self) -> None:
        """Stop sampling; safe to call twice."""
        if not self._attached:
            return
        self._attached = False
        try:
            self._sim.run(
                lambda: self._sim.world.remove_physics_callback(self._callback_name)
            )
        except Exception:  # sim already stopped: the callback went with it
            pass

    def _on_physics_step(self, _step_size: float = 0.0) -> None:
        try:
            raw, t = self._source()
        except Exception as exc:  # never let a sensor error break the physics step
            with self._lock:
                self._error = exc
            return
        self._ingest(raw, t)

    def before_world_reset(self, user: bool = False) -> None:
        """world.reset() rewinds sim time: drop the filter state before it so
        no physics step during the reset blends across the rewind."""
        self.on_world_reset(user)

    def on_world_reset(self, user: bool = False) -> None:
        """world.reset() rewinds sim time and moves the arm: drop the filter
        state so the next read starts from a fresh sample. The tare stays.
        `user` says whether the reset was requested by the user; it makes no
        difference here, and is accepted so the hook works with callers that
        pass it."""
        reset_cache = getattr(self._source, "reset_cache", None)
        if reset_cache is not None:
            reset_cache()
        with self._lock:
            self._filtered = None
            self._error = None

    def _ingest(self, raw: Wrench, t: float) -> None:
        with self._lock:
            self._error = None
            self._ingest_locked(raw, t)

    def _ingest_locked(self, raw: Wrench, t: float) -> None:
        tau = self.spec.filter_s
        # time going backwards means the sim was reset: restart the filter
        if self._filtered is None or tau <= 0.0 or t < self._filtered_t:
            self._filtered = list(raw)
        else:
            alpha = 1.0 - math.exp(-(t - self._filtered_t) / tau)
            self._filtered = [
                old + alpha * (new - old)
                for old, new in zip(self._filtered, raw)
            ]
        self._filtered_t = t

    def _latest(self) -> list[float]:
        with self._lock:
            ready = self._attached and self._filtered is not None
            if ready and self._error is not None:
                raise RuntimeError(f"force_torque sampling failed: {self._error}")
            if ready:
                # copy under the lock: a reset between the check and the
                # copy must not yield an empty wrench
                return list(self._filtered)  # type: ignore[arg-type]
        # not sampled yet (or just reset): sample once now
        # mock mode has no sim thread to hop to
        if getattr(self._sim, "mock", False):
            raw, t = self._source()
        else:
            raw, t = self._sim.run(self._source)
        with self._lock:
            self._error = None
            self._ingest_locked(raw, t)
            return list(self._filtered)  # type: ignore[arg-type]

    # -- readings ---------------------------------------------------------

    def readings(self) -> dict[str, Any]:
        value = self._latest()
        with self._lock:
            tare = self._tare
            if tare is not None:
                value = [v - t for v, t in zip(value, tare)]
            noise = [self.spec.force_noise_n] * 3 + [self.spec.torque_noise_nm] * 3
            value = [
                v + (self._rng.gauss(0.0, sigma) if sigma > 0.0 else 0.0)
                for v, sigma in zip(value, noise)
            ]
        return {
            "force": {"x": value[0], "y": value[1], "z": value[2]},
            "torque": {"x": value[3], "y": value[4], "z": value[5]},
            "tared": tare is not None,
        }

    def tare(self) -> None:
        """Subtract the current (noise-free, filtered) reading from now on."""
        value = tuple(self._latest())
        with self._lock:
            self._tare = value

    def untare(self) -> None:
        with self._lock:
            self._tare = None


def mock_source(sim: "SimManager", spec: ForceTorqueSpec) -> WrenchSource:
    """A tool of mock_mass_kg hanging from the flange: its weight along +Z."""
    force_z = spec.mock_mass_kg * GRAVITY_M_S2

    def read() -> tuple[Wrench, float]:
        return (0.0, 0.0, force_z, 0.0, 0.0, 0.0), sim._mock_sim_time_s

    return read


def link_paths(view: Any) -> list[str]:
    """The articulation's link body paths, in the row order of the measured
    joint forces."""
    for holder in (view, getattr(view, "_physics_view", None)):
        paths = getattr(holder, "link_paths", None)
        if paths is not None:
            paths = list(paths)
            if paths and isinstance(paths[0], (list, tuple)):
                paths = list(paths[0])
            return [str(path) for path in paths]
    raise RuntimeError("the articulation view does not report its link paths")


def link_row(paths: Sequence[str], body_path: str) -> int:
    """The force-row index of a link, by full body path: leaf names such as
    base_link repeat across the arm and a gripper."""
    try:
        return list(paths).index(str(body_path))
    except ValueError:
        raise ValueError(
            f"link {body_path!r} is not in the arm's articulation; links: {list(paths)}"
        ) from None


# resolve(arm, joint name or None, articulation link paths) -> JointFrame
FrameResolver = Callable[[Any, Optional[str], Sequence[str]], JointFrame]


_MAX_BACKOFF = 60  # physics steps, about one second


def isaac_source(
    sim: "SimManager",
    spec: ForceTorqueSpec,
    resolve_frame: Optional[FrameResolver] = None,
) -> WrenchSource:
    """Read the wrench from the arm's articulation, on the sim thread.

    The arm is looked up on every read, so a closed arm errors instead of
    reading a stale articulation. Attaching a gripper rebuilds the articulation
    view, so the joint frame is re-resolved whenever the link paths change."""
    resolve = resolve_frame or usd_joint_frame
    cached: dict[str, Any] = {}
    # joints whose lookup lines were already logged: kept across world resets,
    # so a re-resolve of the same joint logs at debug
    announced: set[str] = set()

    def read() -> tuple[Wrench, float]:
        entry = sim._handles.get(spec.arm)
        arm = entry[1] if entry else None
        art = getattr(arm, "_art", None)
        if art is None:
            raise RuntimeError(f"arm {spec.arm!r} is not attached to the sim")
        if not sim.world.is_playing():
            raise RuntimeError(
                "joint forces are unavailable: the simulation is not running "
                "(no physics view yet); play the sim and retry"
            )
        paths = link_paths(art._articulation_view)
        key = tuple(paths)
        if cached.get("key") != key:
            cached.clear()
        if "frame" not in cached and "error" not in cached:
            wait = cached.get("wait", 0)
            if wait > 0:
                # backing off after a failed lookup: no stage walk this step
                cached["wait"] = wait - 1
                raise RuntimeError(cached["last_error"])
            try:
                if resolve_frame is None:
                    cached["frame"] = usd_joint_frame(
                        arm, spec.joint, paths, announced=announced
                    )
                else:
                    cached["frame"] = resolve(arm, spec.joint, paths)
                cached["key"] = key
                cached.pop("backoff", None)
            except JointLookupError as exc:
                # cache the message, not the exception: re-raising one stored
                # object grows its __traceback__ on every step. Retrying walks
                # the stage on every physics step. It clears when the link
                # paths change, on world reset, or on reconfigure.
                cached["error"] = str(exc)
                cached["key"] = key
            except Exception as exc:
                # any other error (a pose read failing) retries, but each try
                # walks the stage: back off 1, 2, 4 ... 60 reads between
                # tries. The backoff resets on success, world reset, link-path
                # change or reconfigure (all clear the cache).
                backoff = min(cached.get("backoff", 0) * 2 or 1, _MAX_BACKOFF)
                cached["key"] = key
                cached["backoff"] = backoff
                cached["wait"] = backoff
                cached["last_error"] = str(exc)
                raise
        if "error" in cached:
            raise JointLookupError(cached["error"])
        frame = cached["frame"]
        row = link_row(paths, frame.link)
        forces = art.get_measured_joint_forces()
        if forces is None:
            raise RuntimeError(
                "joint forces are unavailable: the simulation is not running "
                "(no physics view yet); play the sim and retry"
            )
        raw = [float(v) for v in forces[row]]
        wrench = wrench_in_ee_frame(raw, frame.rotation, frame.origin)
        return wrench, float(sim.world.current_time)

    read.reset_cache = cached.clear  # type: ignore[attr-defined]
    return read


def _joint_body_path(usd_joint: Any, rel: str) -> Optional[str]:
    targets = getattr(usd_joint, f"Get{rel}Rel")().GetTargets()
    return str(targets[0]) if targets else None


def usd_joint_frame(
    arm: Any,
    joint_name: Optional[str],
    paths: Sequence[str] = (),
    announced: Optional[set] = None,
) -> JointFrame:
    """Find the measured joint and place the end-effector frame in its
    child-side frame. Sim thread only.

    With joint_name unset, the tool's mount: a fixed joint (the Robotiq's
    WristFixedJoint) whose parent body is the last arm joint's child and whose
    child body is a link of the articulation, so the wrench excludes the last
    arm link's own weight. With no such mount, the last arm joint.

    `announced` holds the joints already logged: a joint in it (re-resolved
    after a world reset) logs its lookup lines at debug instead of info."""
    from pxr import Usd, UsdPhysics

    # log only once the frame resolves: a lookup that keeps failing (and is
    # retried every physics step) must not log on every step
    notes: list = []
    sim = arm._sim
    if arm._ee is None:
        raise JointLookupError(
            "set end_effector_prim in the arm config to place the sensor frame"
        )
    root = sim._isaac.get_prim_at_path(arm._prim_path)
    stage = root.GetStage()

    def joints(under: Any) -> list[Any]:
        return [p for p in Usd.PrimRange(under) if p.IsA(UsdPhysics.Joint)]

    def find(name: str) -> Any:
        # under the arm first; a named override may sit on a gripper elsewhere
        for scope in (root, stage.GetPseudoRoot()):
            found = [p for p in joints(scope) if p.GetName() == name]
            if found:
                return found[0]
        raise JointLookupError(f"joint {name!r} not found under {arm._prim_path}")

    if joint_name:
        prim = find(joint_name)
    else:
        last = find(arm.joint_names()[-1])
        last_body = _joint_body_path(UsdPhysics.Joint(last), "Body1")
        in_arm = set(paths)
        fixed = [
            (p, _joint_body_path(UsdPhysics.Joint(p), "Body0"), _joint_body_path(UsdPhysics.Joint(p), "Body1"))
            for p in joints(stage.GetPseudoRoot())
            if p.IsA(UsdPhysics.FixedJoint)
        ]
        # fixed joints reachable from the last link through fixed joints (an
        # adapter plate between the flange and the gripper), nearest first
        mounts: list[tuple[int, Any]] = []
        frontier, seen, depth = {last_body}, {last_body}, 0
        while frontier:
            depth += 1
            nxt = set()
            for p, b0, b1 in fixed:
                if b0 in frontier and b1 is not None:
                    if b1 in in_arm:
                        mounts.append((depth, p))
                    if b1 not in seen:
                        seen.add(b1)
                        nxt.add(b1)
            frontier = nxt
        mounts.sort(key=lambda m: (m[1].GetName() != "WristFixedJoint", m[0]))
        if mounts:
            best = (mounts[0][1].GetName() != "WristFixedJoint", mounts[0][0])
            tied = [
                m[1].GetName()
                for m in mounts
                if (m[1].GetName() != "WristFixedJoint", m[0]) == best
            ]
            if len(tied) > 1:
                notes.append((
                    LOGGER.warning,
                    (
                        "force_torque: %d fixed joints mount to the last arm link (%s); "
                        "using %s. Set the sensor's `joint` attribute to choose one."
                    ),
                    len(tied),
                    ", ".join(tied),
                    tied[0],
                ))
            prim = mounts[0][1]
        else:
            prim = last
            notes.append((
                LOGGER.info,
                (
                    "force_torque: no gripper mount joint in the arm's articulation; "
                    "measuring the last arm joint %s, which includes the last link's weight"
                ),
                last.GetName(),
            ))
    notes.append((
        LOGGER.info,
        "force_torque: measuring joint %s",
        prim.GetPath() if hasattr(prim, "GetPath") else prim.GetName(),
    ))
    usd_joint = UsdPhysics.Joint(prim)
    body_path = _joint_body_path(usd_joint, "Body1")
    if body_path is None:
        raise JointLookupError(f"joint {prim.GetName()!r} has no child body")
    joint_label = str(prim.GetPath()) if hasattr(prim, "GetPath") else prim.GetName()
    try:
        quat = usd_joint.GetLocalRot1Attr().Get()
        local_rotation = (
            float(quat.GetReal()),
            *(float(v) for v in quat.GetImaginary()),
        )
        local_position = tuple(float(v) for v in usd_joint.GetLocalPos1Attr().Get())
        # reset_xform_properties=False: the default rewrites xform ops, which
        # invalidates PhysX tensor views on a physics body while playing.
        body_position, body_rotation = sim._isaac.SingleXFormPrim(
            body_path, reset_xform_properties=False
        ).get_world_pose()
        body_rotation = tuple(float(v) for v in body_rotation)
        joint_position = _add(
            tuple(float(v) for v in body_position),
            quat_rotate(body_rotation, local_position),
        )
        joint_rotation = quat_mul(body_rotation, local_rotation)
        ee_position, ee_rotation = arm._ee.get_world_pose()
        frame = frame_between(
            joint_position,
            joint_rotation,
            tuple(float(v) for v in ee_position),
            tuple(float(v) for v in ee_rotation),
            body_path,
        )
    except Exception as exc:
        # the notes are dropped on failure, so name the joint here
        raise RuntimeError(f"measuring joint {joint_label}: {exc}") from exc
    repeat = announced is not None and joint_label in announced
    if announced is not None:
        announced.add(joint_label)
    for log, *args in notes:
        (LOGGER.debug if repeat else log)(*args)
    return frame
