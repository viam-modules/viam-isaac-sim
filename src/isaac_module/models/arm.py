"""viam-labs:isaac-sim:arm - a simulated arm.

Attributes:
  world (string, required)         - name of the viam-labs:isaac-sim:world component
  asset (string)                   - known robot, e.g. "lite6", "ur20", "ur10", "franka"
  usd_path (string)                - explicit USD to spawn instead of a known asset;
                                     a .urdf is imported with Isaac's URDF importer
  urdf_fix_base (bool)             - for a .urdf usd_path, fix its root link to the
                                     world on import (default false)
  urdf_drive (object)              - for a .urdf usd_path, joint drive gains:
                                     {"natural_frequency": rad/s (default 100),
                                      "damping_ratio": (default 1.0, critical)}
  prim_path (string)               - where to place it (default /World/<name>), or
                                     an existing articulation in the stage
  position ([x,y,z] meters)        - spawn position
  end_effector_prim (string)       - prim path whose world pose GetEndPosition reports;
                                     known assets provide a default when available
  arm_model (string)               - optional episode manifest label for a custom USD
  fixed_base_link (string)         - link under prim_path to fix to the world at the
                                     spawn pose, for floating-root USDs whose base
                                     moves through virtual joints (RidgebackFranka: "world")
  joint_names ([string])           - articulation DOFs this arm drives, in order;
                                     overrides the known asset's joints (default:
                                     all DOFs). Lets several arms share one
                                     prim_path, each owning a joint subset.
  mount_prim (string)              - mount this arm on a link of an articulation another
                                     component already spawned (e.g. "/World/rail/carriage"):
                                     the asset is spawned under that robot, fixed to the
                                     link, and its joints join the robot's articulation.
                                     Needs asset or usd_path; the mount robot's component
                                     must be the frame parent (or in depends_on). Ignores
                                     position/orientation (the link sets the pose).
  mount_position ([x,y,z] meters)  - pose of the arm's base in the mount link's frame
  mount_orientation_rpy_deg ([r,p,y]) - its orientation there (a known asset's
                                     base_yaw_offset_deg is applied on top)
  move_timeout_sec (float)         - max time to wait for a move (default 30)
  max_joint_deg_s (float)          - optional positive per-joint velocity limit: latched
                                     joint targets ramp at this speed, and it is the
                                     velocity limit reported to trajectory
                                     parameterizers
  max_joint_deg_s2 (float)         - optional positive per-joint acceleration limit
                                     reported for trajectory parameterization
  is_moving_velocity_threshold_rad_s (float) - velocity above which IsMoving
                                     reports true (default 0.01)
  robot_control_freq_hz (float)    - rate at which MoveThroughJointPositions
                                     streams waypoint targets (default 50Hz,
                                     range (0, 1000])
  path_tolerance_delta_deg (float) - final-waypoint convergence tolerance
                                     (default 0.5)
  path_max_step_deg (float)        - max per-joint delta between two pushed
                                     targets; sparse waypoint pairs are
                                     linearly interpolated so drives can
                                     actually track them (default 2.0,
                                     range (0, 30]); when max_joint_deg_s is
                                     set, capped at max_joint_deg_s /
                                     robot_control_freq_hz
  kinematics_url (string)          - where to fetch the kinematics file served
                                     by GetKinematics (.json = SVA, .urdf =
                                     URDF; file:// URLs work). A known asset needs
                                     none: it serves the kinematic model this module
                                     ships for it, and each link's 3D model through
                                     Get3DModels; a kinematics_url replaces both.
                                     Without either, an arm whose base is a link (a .urdf
                                     usd_path, or joint_names on a shared prim_path)
                                     derives URDF kinematics from the live stage: its
                                     joints from the first joint's parent link to
                                     end_effector_prim, each link's collision prims'
                                     convex hulls (else its visible prims') as its
                                     planning geometry
  planning_geometry (string)       - derived kinematics: "shapes" (default), a box
                                     fitted to each link's hulls, or "mesh", the
                                     hulls themselves (served as PLY with
                                     GetKinematics)
  visual_models (bool)             - derived kinematics: serve each link's visible
                                     prims as a GLB through Get3DModels, for the 3D
                                     viewer (default false)
  drive_stiffness (float | [float]) - optional joint drive stiffness (N m/rad, N/m
                                     for prismatic): one positive number for every
                                     joint of this arm, or a list in joint_names
                                     order. Applied to this arm's joints only, in
                                     USD (survives world resets) and live;
                                     changeable on reconfigure. Damping may be 0,
                                     stiffness must be > 0. ur5e keeps its
                                     authored stiffness (see README).
  drive_damping (float | [float])  - same shape, N m s/rad; ur5e defaults to
                                     {pan,lift,elbow: 2000, wrist_1,2: 800,
                                     wrist_3: 200} by joint name; null disables
  initial_joint_positions_deg ([float]) - joint positions the arm spawns at
                                     and returns to on world reset, in the
                                     asset's or joint_names order (default all
                                     zero; known assets or joint_names; degrees
                                     for revolute joints, mm for prismatic; on an
                                     arm sharing another arm's articulation it
                                     moves only this arm's joints). A value past
                                     a joint's USD limit by more than 1 degree
                                     (1 mm) is rejected at spawn; within that
                                     it is clamped to the limit with a warning
"""

import asyncio
import hashlib
import math
import os
import tempfile
import urllib.request
from datetime import timedelta
from typing import (
    Any,
    AsyncIterator,
    ClassVar,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    cast,
)

from typing_extensions import Self
from viam.components.arm import Arm, JointPositions, KinematicsFileFormat, Mesh, Pose
from viam.errors import MethodNotImplementedError
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Geometry, KinematicModel, ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes

from .. import FAMILY, NAMESPACE
from ..kinematic_models import bundled, driven_joints, link_models
from ..sim_manager import (
    DEFAULT_ARM_IS_MOVING_VELOCITY_THRESHOLD_RAD_S,
    KNOWN_ASSETS,
    ArmHandle,
    JointTrajectoryPoint,
    SimManager,
    parse_drive_gain,
)
from ..spatial import quat_from_euler_deg, quat_to_ov
from ..stage_geometry import build_urdf, visual_glbs
from .utils import apply_frame_to_attrs, frame_pose, get_attrs, validate_sim_component

_DEFAULT_TOLERANCE_DEG = 0.5
_DEFAULT_CONTROL_FREQ_HZ = 50.0
_MAX_CONTROL_FREQ_HZ = 1000.0
_DEFAULT_MAX_STEP_DEG = 2.0
_MAX_MAX_STEP_DEG = 30.0


def _densify(
    start: Sequence[float],
    waypoints: Sequence[Sequence[float]],
    max_step_rad: float,
) -> List[List[float]]:
    """Linearly interpolate targets between consecutive waypoints so no single
    step moves any joint by more than `max_step_rad`. First segment runs from
    `start` (the arm's current joint positions) to `waypoints[0]`; the last
    emitted target equals `waypoints[-1]` exactly."""
    out: List[List[float]] = []
    prev: List[float] = list(start)
    for wp in waypoints:
        target = list(wp)
        max_delta = max((abs(a - b) for a, b in zip(prev, target)), default=0.0)
        n = max(1, math.ceil(max_delta / max_step_rad))
        for k in range(1, n + 1):
            t = k / n
            out.append([a + t * (b - a) for a, b in zip(prev, target)])
        prev = target
    return out


def _max_joint_deg_s(
    attrs: Mapping[str, Any], component_name: str
) -> float | None:
    raw = attrs.get("max_joint_deg_s")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{component_name}: max_joint_deg_s must be numeric")
    limit = float(raw)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError(
            f"{component_name}: max_joint_deg_s must be finite and positive"
        )
    return limit


def _max_joint_deg_s2(
    attrs: Mapping[str, Any], component_name: str
) -> float | None:
    raw = attrs.get("max_joint_deg_s2")
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{component_name}: max_joint_deg_s2 must be numeric")
    limit = float(raw)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError(
            f"{component_name}: max_joint_deg_s2 must be finite and positive"
        )
    return limit


def _initial_joint_positions_deg(
    attrs: Mapping[str, Any], component_name: str
) -> List[float] | None:
    raw = attrs.get("initial_joint_positions_deg")
    if raw is None:
        return None
    if (
        not isinstance(raw, (list, tuple))
        or not raw
        or any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in raw
        )
    ):
        raise ValueError(
            f"{component_name}: initial_joint_positions_deg must be a non-empty "
            "list of finite numbers"
        )
    return [float(value) for value in raw]


def _joint_names(
    attrs: Mapping[str, Any], component_name: str
) -> list[str] | None:
    raw = attrs.get("joint_names")
    if raw is None:
        return None
    if (
        not isinstance(raw, (list, tuple))
        or not raw
        or not all(isinstance(name, str) and name for name in raw)
    ):
        raise ValueError(
            f"{component_name}: joint_names must be a non-empty list of strings"
        )
    if len(set(raw)) != len(raw):
        raise ValueError(f"{component_name}: joint_names must be unique")
    return list(raw)


def _is_moving_velocity_threshold(
    attrs: Mapping[str, Any], component_name: str
) -> float:
    raw = attrs.get(
        "is_moving_velocity_threshold_rad_s",
        DEFAULT_ARM_IS_MOVING_VELOCITY_THRESHOLD_RAD_S,
    )
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(
            f"{component_name}: is_moving_velocity_threshold_rad_s must be numeric"
        )
    threshold = float(raw)
    if not math.isfinite(threshold) or threshold < 0.0:
        raise ValueError(
            f"{component_name}: is_moving_velocity_threshold_rad_s must be finite "
            "and non-negative"
        )
    return threshold


def _scales(handle: Any, count: int) -> list[float]:
    """Multipliers from native joint units (rad | m) to Viam's (deg | mm)."""
    flags = getattr(handle, "prismatic", ()) or (False,) * count
    return [1000.0 if flag else 180.0 / math.pi for flag in flags]


def _warn_mount_frame_mismatch(
    logger: Any, config: ComponentConfig, attrs: Mapping[str, Any]
) -> None:
    """Warn when the arm's Viam frame is not mount_position/mount_orientation.

    Motion plans the combined chain from the frame, the simulator places the
    arm from the mount attributes; the two have to describe the same pose."""
    if not attrs.get("mount_prim") or not config.HasField("frame"):
        return
    if config.frame.parent in ("", "world"):
        # a world pose (the mount robot came through depends_on), not a pose
        # relative to the mount robot, so it is not comparable to mount_position
        return
    position, quat = frame_pose(config)
    want_mm = tuple(float(v) * 1000.0 for v in (attrs.get("mount_position") or (0, 0, 0)))
    r, p, y = (float(v) for v in (attrs.get("mount_orientation_rpy_deg") or (0, 0, 0)))
    want_quat = quat_from_euler_deg(r, p, y)
    have_mm = tuple(v * 1000.0 for v in (position or (0.0, 0.0, 0.0)))
    have_quat = quat or (1.0, 0.0, 0.0, 0.0)
    moved = any(abs(a - b) > 0.5 for a, b in zip(have_mm, want_mm))
    dot = abs(sum(a * b for a, b in zip(have_quat, want_quat)))
    turned = dot < math.cos(math.radians(0.25))
    if not (moved or turned):
        return
    logger.warning(
        "%s: frame (translation %s mm, orientation quaternion wxyz %s) differs from "
        "mount_position/mount_orientation_rpy_deg (%s mm, rpy %s deg); the frame must "
        "equal the mount pose relative to the mount robot's end frame, or motion "
        "plans a chain that is not the one simulated",
        config.name,
        tuple(round(v, 3) for v in have_mm),
        tuple(round(v, 4) for v in have_quat),
        tuple(round(v, 3) for v in want_mm),
        (r, p, y),
    )


def _mount_dependency(config: ComponentConfig, attrs: Mapping[str, Any]) -> str | None:
    """Validate the mount_prim attributes; return the mount robot's component
    name (the frame parent, else the one depends_on entry)."""
    mount_prim = attrs.get("mount_prim")
    if mount_prim is None:
        for key in ("mount_position", "mount_orientation_rpy_deg"):
            if key in attrs:
                raise ValueError(f"{config.name}: {key} needs mount_prim")
        return None
    name = config.name
    if not isinstance(mount_prim, str) or not mount_prim.startswith("/"):
        raise ValueError(f"{name}: mount_prim must be an absolute prim path")
    if not (attrs.get("asset") or attrs.get("usd_path")):
        raise ValueError(f'{name}: mount_prim needs "asset" or "usd_path" to mount')
    for key in ("prim_path", "fixed_base_link"):
        if attrs.get(key):
            raise ValueError(f"{name}: {key} cannot be combined with mount_prim")
    for key in ("mount_position", "mount_orientation_rpy_deg"):
        value = attrs.get(key)
        if value is not None and (
            not isinstance(value, (list, tuple))
            or len(value) != 3
            or not all(
                isinstance(v, (int, float))
                and not isinstance(v, bool)
                and math.isfinite(v)
                for v in value
            )
        ):
            raise ValueError(f"{name}: {key} must be three finite numbers")
    # The frame parent is taken to be the mount robot (the arm that owns
    # mount_prim); a parent that is some other component, or the end of a
    # different chain, is not detected and the dependency would be wrong.
    # a remote part's component is "remote:name"; the mount robot is the last part
    parent = config.frame.parent.rsplit(":", 1)[-1] if config.HasField("frame") else ""
    if parent and parent != "world":
        return parent
    depends = [d for d in config.depends_on if d != attrs.get("world")]
    if len(depends) == 1:
        return depends[0]
    raise ValueError(
        f"{name}: mount_prim needs the mount robot's component as the frame parent "
        "(so motion plans the combined chain) or as the one depends_on entry"
    )


class IsaacArm(Arm, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "arm")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[ArmHandle] = None
        self._attrs: Dict[str, Any] = {}
        self._move_timeout = 30.0
        self._tolerance_rad = math.radians(_DEFAULT_TOLERANCE_DEG)
        self._control_period = 1.0 / _DEFAULT_CONTROL_FREQ_HZ
        self._max_step_rad = math.radians(_DEFAULT_MAX_STEP_DEG)
        self._kinematics: Optional[Tuple[Any, ...]] = None
        self._chain: Optional[Dict[str, Any]] = None  # derived kinematics' chain, for Get3DModels
        self._models: Optional[Dict[str, bytes]] = None
        self._generation = 0  # bumped by reconfigure: a load started before it is stale
        self._moving_count = 0

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        arm = cls(config.name)
        arm.reconfigure(config, dependencies)
        return arm

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        result = validate_sim_component(config)
        attrs = get_attrs(config)
        _is_moving_velocity_threshold(attrs, config.name)
        _max_joint_deg_s(attrs, config.name)
        _max_joint_deg_s2(attrs, config.name)
        _initial_joint_positions_deg(attrs, config.name)
        names = _joint_names(attrs, config.name) or KNOWN_ASSETS.get(
            str(attrs.get("asset", "")), {}
        ).get("joint_names")
        for key in ("drive_stiffness", "drive_damping"):
            field = config.attributes.fields.get(key)
            if field is not None and field.WhichOneof("kind") == "null_value":
                value = None  # struct_to_dict turns a JSON null into 0; null means unset
            else:
                value = attrs.get(key)
            try:
                parse_drive_gain(
                    value, key, len(names) if names else None,
                    allow_zero=key == "drive_damping",
                )
            except ValueError as exc:
                raise ValueError(f"{config.name}: {exc}") from exc
        mount = _mount_dependency(config, attrs)
        if mount is not None and mount not in result[0]:
            result = [*result[0], mount], result[1]
        if attrs.get("planning_geometry", "shapes") not in ("shapes", "mesh"):
            raise ValueError(f'{config.name}: planning_geometry must be "shapes" or "mesh"')
        if not isinstance(attrs.get("visual_models", False), bool):
            raise ValueError(f"{config.name}: visual_models must be true or false")
        if attrs.get("kinematics_url") and (
            attrs.get("planning_geometry") == "mesh" or attrs.get("visual_models")
        ):
            raise ValueError(
                f'{config.name}: planning_geometry "mesh" and visual_models are only for '
                "derived kinematics (no kinematics_url)"
            )
        return result

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        attrs = apply_frame_to_attrs(config, get_attrs(config))
        # struct_to_dict turns a JSON null into 0; a gain of null means unset
        for key in ("drive_stiffness", "drive_damping"):
            field = config.attributes.fields.get(key)
            if field is not None and field.WhichOneof("kind") == "null_value":
                attrs[key] = None
        self._move_timeout = float(attrs.get("move_timeout_sec", 30.0))
        self._tolerance_rad = math.radians(
            float(attrs.get("path_tolerance_delta_deg", _DEFAULT_TOLERANCE_DEG))
        )
        freq = float(attrs.get("robot_control_freq_hz", _DEFAULT_CONTROL_FREQ_HZ))
        if freq <= 0 or freq > _MAX_CONTROL_FREQ_HZ:
            raise ValueError(
                f"robot_control_freq_hz must be in (0, {_MAX_CONTROL_FREQ_HZ}]; got {freq}"
            )
        self._control_period = 1.0 / freq
        step_deg = float(attrs.get("path_max_step_deg", _DEFAULT_MAX_STEP_DEG))
        if step_deg <= 0 or step_deg > _MAX_MAX_STEP_DEG:
            raise ValueError(
                f"path_max_step_deg must be in (0, {_MAX_MAX_STEP_DEG}]; got {step_deg}"
            )
        max_step_rad = math.radians(step_deg)
        self._attrs = attrs
        _warn_mount_frame_mismatch(self.logger, config, attrs)
        max_joint_deg_s = _max_joint_deg_s(attrs, config.name)
        if max_joint_deg_s is not None:
            # Don't stream targets faster than the handle ramps them.
            max_step_rad = min(
                max_step_rad, math.radians(max_joint_deg_s) * self._control_period
            )
        attrs["is_moving_velocity_threshold_rad_s"] = (
            _is_moving_velocity_threshold(attrs, config.name)
        )
        if max_joint_deg_s is not None:
            attrs["max_joint_deg_s"] = max_joint_deg_s
        max_joint_deg_s2 = _max_joint_deg_s2(attrs, config.name)
        if max_joint_deg_s2 is not None:
            attrs["max_joint_deg_s2"] = max_joint_deg_s2
        initial_joint_positions_deg = _initial_joint_positions_deg(attrs, config.name)
        if initial_joint_positions_deg is not None:
            attrs["initial_joint_positions_deg"] = initial_joint_positions_deg
        self._kinematics, self._chain, self._models = None, None, None
        self._warned_end = False
        self._generation += 1
        self._handle = SimManager.get().create_arm(self.name, attrs)
        # only once the sim took the save, so a rejected one leaves the step alone
        self._max_step_rad = max_step_rad
        SimManager.get().attached(self, config, dependencies)

    async def close(self) -> None:
        """viam-server removed or renamed this arm: stop it, drop its cached
        handle and its claim on a shared articulation's USD."""
        handle, self._handle = self._handle, None
        try:
            if handle is not None:
                # else its trajectory callback keeps writing the shared joints
                await asyncio.to_thread(handle.stop)
        finally:
            SimManager.get().remove_arm(self.name)

    def _h(self) -> ArmHandle:
        if self._handle is None:
            raise RuntimeError(f"arm {self.name} is not attached to the sim")
        return self._handle

    def policy_metadata(self) -> Mapping[str, Any]:
        """Return the simulator embodiment identity used by policy validation."""
        model = str(self._attrs.get("asset", self._attrs.get("arm_model", "")))
        return {
            "simulation": True,
            "arm_model": model,
            # what the handle drives: a joint_names change needs a restart
            "joint_names": list(self._h().joint_names()),
        }

    async def get_end_position(self, **kwargs) -> Pose:
        (x, y, z), quat = await asyncio.to_thread(self._h().get_end_pose_in_base)
        ox, oy, oz, theta = quat_to_ov(quat)
        return Pose(
            x=x * 1000.0,
            y=y * 1000.0,
            z=z * 1000.0,
            o_x=ox,
            o_y=oy,
            o_z=oz,
            theta=math.degrees(theta),
        )

    async def move_to_position(self, pose: Pose, **kwargs) -> None:
        raise NotImplementedError(
            "IK and motion planning are Viam's job, not the module's: use the "
            "motion service (needs GetKinematics, on the roadmap) or "
            "move_to_joint_positions"
        )

    async def _wait_for_joint_targets(
        self,
        handle: ArmHandle,
        targets: Sequence[float],
        tolerance_rad: float,
        timeout_s: float,
    ) -> bool:
        """Block until the sim thread reports the joints within tolerance.

        The convergence check runs once per simulator frame on the sim thread,
        so there is no RPC polling or wall-clock sleep between checks; the
        wall-clock timeout only bounds a stalled move. Returns False on
        timeout."""
        future = await asyncio.to_thread(
            handle.wait_for_joint_targets, targets, tolerance_rad
        )
        try:
            await asyncio.wait_for(asyncio.wrap_future(future), timeout=timeout_s)
        except TimeoutError:
            future.cancel()
            return False
        return True

    @staticmethod
    def _stuck_joint_detail(
        current: Sequence[float], targets: Sequence[float], tolerance_rad: float
    ) -> str:
        return ", ".join(
            f"j{index}: at {math.degrees(actual):.1f} want {math.degrees(target):.1f}"
            for index, (actual, target) in enumerate(zip(current, targets))
            if abs(actual - target) > tolerance_rad
        )

    async def move_to_joint_positions(
        self, positions: JointPositions, **kwargs
    ) -> None:
        handle = self._h()
        targets = [
            v / s for v, s in zip(positions.values, _scales(handle, len(positions.values)))
        ]
        self._moving_count += 1
        try:
            await asyncio.to_thread(handle.set_joint_targets, targets)
            if await self._wait_for_joint_targets(
                handle, targets, self._tolerance_rad, self._move_timeout
            ):
                return
            current = await asyncio.to_thread(handle.get_joint_positions)
            detail = self._stuck_joint_detail(
                current, targets, self._tolerance_rad
            )
            raise TimeoutError(
                f"arm {self.name} did not reach target within {self._move_timeout}s"
                f" (stuck joints: {detail or 'position unavailable'})"
            )
        finally:
            self._moving_count -= 1

    async def move_through_joint_positions(
        self, positions: Sequence[JointPositions], *args, **kwargs
    ) -> None:
        """Stream waypoint targets at `robot_control_freq_hz`. Sparse waypoint
        pairs are linearly interpolated so no single pushed target moves any
        joint by more than `path_max_step_deg`; otherwise drives would cut
        corners past intermediate waypoints they cannot reach in one tick."""
        handle = self._h()
        raw = [
            [v / s for v, s in zip(wp.values, _scales(handle, len(wp.values)))]
            for wp in positions
        ]
        if not raw:
            return

        self._moving_count += 1
        try:
            start = await asyncio.to_thread(handle.get_joint_positions)
            stream = _densify(start, raw, self._max_step_rad)

            loop = asyncio.get_running_loop()
            push_start = loop.time()
            for i, targets in enumerate(stream):
                await asyncio.to_thread(handle.set_joint_targets, targets)
                target_time = push_start + (i + 1) * self._control_period
                sleep_needed = target_time - loop.time()
                if sleep_needed > 0:
                    await asyncio.sleep(sleep_needed)

            final_targets = raw[-1]
            if await self._wait_for_joint_targets(
                handle, final_targets, self._tolerance_rad, self._move_timeout
            ):
                return
            current = await asyncio.to_thread(handle.get_joint_positions)
            detail = self._stuck_joint_detail(
                current, final_targets, self._tolerance_rad
            )
            raise TimeoutError(
                f"arm {self.name} did not converge on final waypoint "
                f"{len(raw)}/{len(raw)} within {self._move_timeout}s "
                f"(stuck joints: {detail})"
            )
        finally:
            self._moving_count -= 1

    async def move_through_joint_positions_streamed(  # type: ignore
        self,
        batches: AsyncIterator[List[Arm.TrajectoryPoint]],
        **kwargs,
    ) -> AsyncIterator[Arm.TrajectoryUpdate]:
        last_time = timedelta(0)
        first = True
        handle = self._h()
        async for batch in batches:
            trajectory: list[JointTrajectoryPoint] = []
            batch_start = last_time
            for point in batch:
                if first:
                    if point.time != timedelta(0):
                        raise ValueError("first trajectory point must have time zero")
                    first = False
                elif point.time <= last_time:
                    raise ValueError("trajectory point times must strictly increase")
                trajectory.append(
                    JointTrajectoryPoint(
                        time_s=(point.time - batch_start).total_seconds(),
                        positions=tuple(
                            float(value) / scale
                            for value, scale in zip(
                                point.positions, _scales(handle, len(point.positions))
                            )
                        ),
                    )
                )
                last_time = point.time

            if trajectory:
                expected = trajectory[-1].positions
                start_task = asyncio.create_task(
                    asyncio.to_thread(handle.start_trajectory, trajectory)
                )
                started = False
                try:
                    future = await asyncio.shield(start_task)
                    started = True
                    await asyncio.wrap_future(future)
                finally:
                    if not started:
                        try:
                            await start_task
                        except BaseException:
                            started = False
                        else:
                            started = True
                    if started:
                        await asyncio.to_thread(handle.stop_trajectory)
                actual = await asyncio.to_thread(handle.get_joint_positions)
                error_deg = max(
                    (
                        abs(math.degrees(want - got))
                        for want, got in zip(expected, actual)
                    ),
                    default=0.0,
                )
                self.logger.info(
                    "%s: trajectory complete expected=%s actual=%s max_error_deg=%.2f",
                    self.name,
                    [round(math.degrees(value), 2) for value in expected],
                    [round(math.degrees(value), 2) for value in actual],
                    error_deg,
                )
            yield Arm.TrajectoryUpdate()

    async def get_joint_positions(self, **kwargs) -> JointPositions:
        handle = self._h()
        native = await asyncio.to_thread(handle.get_joint_positions)
        return JointPositions(
            values=[v * s for v, s in zip(native, _scales(handle, len(native)))]
        )

    async def stop(self, **kwargs) -> None:
        await asyncio.to_thread(self._h().stop)

    async def is_moving(self) -> bool:
        """True while a MoveTo* RPC is in flight."""
        return self._moving_count > 0

    def _kinematics_url(self) -> Optional[str]:
        url = self._attrs.get("kinematics_url")
        return str(url) if url else None

    def _bundled_model(self) -> Optional[KinematicModel]:
        """The kinematic model shipped for this arm's asset; None when a
        kinematics_url replaces it, when the arm's joints aren't the model's
        (a franka driving its hand's fingers too), or when the arm reports
        another link's pose than the model's end and can do better."""
        meta = KNOWN_ASSETS.get(str(self._attrs.get("asset", "")), {})
        path = meta.get("kinematic_model")
        if not path or self._kinematics_url():
            return None
        model = bundled(path)
        if len(driven_joints(model)) != len(self._h().joint_names()):
            return None
        end = str(self._attrs.get("end_effector_prim") or "").rstrip("/").rsplit("/", 1)[-1]
        ends_at = str(meta["end_effector_link"]).rsplit("/", 1)[-1]
        if end and end != ends_at:
            if self._h().base_is_link():
                return None  # derived from the stage, the kinematics end at end_effector_prim
            if not self._warned_end:
                self._warned_end = True
                self.logger.warning(
                    "%s: GetEndPosition reports end_effector_prim %s, but the kinematics served end at %s; set "
                    "kinematics_url to a file that ends at %s for plans to agree with it",
                    self.name, end, ends_at, end,
                )
        return model

    def _derive_kinematics(self) -> Tuple[Tuple[Any, ...], Dict[str, Any]]:
        chain = self._h().stage_chain(self.name, bool(self._attrs.get("visual_models")))
        urdf, files = build_urdf(chain, self._attrs.get("planning_geometry") == "mesh")
        fmt = KinematicsFileFormat.KINEMATICS_FILE_FORMAT_URDF
        if not files:
            return (fmt, urdf), chain
        # RDK reads a URDF's mesh collisions from these, keyed by filename
        meshes = {path: Mesh(content_type=kind, mesh=data) for path, (kind, data) in files.items()}
        return (fmt, urdf, meshes), chain

    def _load_kinematics(self) -> Tuple[Tuple[Any, ...], Optional[Dict[str, Any]]]:
        """The kinematics GetKinematics serves, and a derived arm's chain."""
        url = self._kinematics_url()
        if not url:
            return self._derive_kinematics()
        ext = os.path.splitext(url)[1].lower()
        fmt = (
            KinematicsFileFormat.KINEMATICS_FILE_FORMAT_URDF
            if ext in (".urdf", ".xml", ".xacro")
            else KinematicsFileFormat.KINEMATICS_FILE_FORMAT_SVA
        )

        cache_dir = os.environ.get("VIAM_MODULE_DATA") or tempfile.gettempdir()
        cache = os.path.join(
            cache_dir,
            f"kinematics-{hashlib.sha1(url.encode()).hexdigest()[:12]}{ext}",
        )
        if os.path.exists(cache):
            with open(cache, "rb") as f:
                return (fmt, f.read()), None

        self.logger.info("fetching kinematics for %s from %s", self.name, url)
        with urllib.request.urlopen(url, timeout=30) as resp:
            data = resp.read()
        try:
            os.makedirs(cache_dir, exist_ok=True)
            tmp = cache + ".tmp"
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, cache)
        except OSError:
            pass  # caching is best-effort
        return (fmt, data), None

    async def get_kinematic_model(self, **kwargs) -> KinematicModel:
        model = await asyncio.to_thread(self._bundled_model)
        if model is None:
            # the SDK then serves get_kinematics: a kinematics_url's file, or
            # kinematics derived from the stage
            raise MethodNotImplementedError("get_kinematic_model")
        return model

    async def get_kinematics(self, **kwargs) -> Any:
        if await asyncio.to_thread(self._bundled_model) is not None:
            # the SDK writes the file an older client wants from the model
            raise MethodNotImplementedError("get_kinematics")
        return await self._file_kinematics()

    async def _file_kinematics(self) -> Tuple[Any, ...]:
        if self._kinematics is not None:
            return self._kinematics
        generation = self._generation
        kinematics, chain = await asyncio.to_thread(self._load_kinematics)
        if generation == self._generation:  # else reconfigured meanwhile: don't keep it
            self._kinematics, self._chain = kinematics, chain
        return kinematics

    async def get_3d_models(self, **kwargs) -> Mapping[str, Mesh]:
        model = await asyncio.to_thread(self._bundled_model)
        if model is not None:
            return link_models(model)
        if not self._attrs.get("visual_models"):
            return {}
        await self._file_kinematics()
        models = self._models
        if models is None:
            if self._chain is None:
                return {}
            generation, meshes = self._generation, self._attrs.get("planning_geometry") == "mesh"
            try:
                models = await asyncio.to_thread(visual_glbs, self._chain, meshes)
            except ImportError as exc:  # trimesh comes with isaacsim, not this module
                self.logger.warning("%s: visual_models needs trimesh (%s); serving none", self.name, exc)
                return {}
            if generation == self._generation:
                self._models = models
        return {
            link: Mesh(content_type="model/gltf-binary", mesh=glb)
            for link, glb in models.items()
        }

    async def set_manual_mode(
        self, manual_mode: bool, enabled_for: int = 0, **kwargs
    ) -> None:
        raise NotImplementedError("manual mode is not supported by the simulated arm")

    async def get_manual_mode(self, **kwargs) -> bool:
        return False

    async def get_properties(self, **kwargs) -> Arm.Properties:
        return Arm.Properties(
            support_manual_mode=False,
            support_cartesian_commands=False,
        )

    async def get_geometries(self, **kwargs) -> List[Geometry]:
        return []

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        cmd = command.get("command")
        if cmd == "policy_metadata":
            return self.policy_metadata()
        if cmd == "get_joint_positions_radians":
            return cast(
                Mapping[str, ValueTypes],
                {"values": await asyncio.to_thread(self._h().get_joint_positions)},
            )
        if cmd == "dynamics_metadata":
            return await asyncio.to_thread(self._h().dynamics_metadata)
        if cmd == "set_joint_targets_radians":
            raw = command.get("values")
            dof = len(self._h().joint_names())
            if not isinstance(raw, (list, tuple)) or len(raw) != dof:
                raise ValueError(f"set_joint_targets_radians requires {dof} values")
            targets = [float(value) for value in cast(Any, raw)]
            if not all(math.isfinite(value) for value in targets):
                raise ValueError("set_joint_targets_radians values must be finite")
            await asyncio.to_thread(self._h().set_joint_targets, targets)
            return {"accepted": True}
        raise ValueError(f"unknown command: {command}")
