"""viam-labs:isaac-sim:base - a simulated differential-drive or holonomic base.

Attributes:
  world (string, required)     - name of the viam-labs:isaac-sim:world component
  asset (string)               - known robot, e.g. "jetbot" (brings sensible
                                 wheel defaults)
  usd_path (string)            - explicit robot USD to spawn
  prim_path (string)           - where to place it / existing robot prim
  position ([x,y,z] meters)    - spawn position
  wheel_joints ([left, right]) - wheel joint names (required unless the asset
                                 provides them)
  wheels ({left: [...], right: [...]})
                               - the same with several joints per side (a
                                 skid-steer's four wheels): every joint on a
                                 side gets that side's wheel speed. Not with
                                 wheel_joints; MuJoCo's attribute of that name
  wheel_radius (meters)        - default from asset (jackal: read from the
                                 stage), else 0.05
  wheel_base (meters)          - the track; same defaults, else 0.3
  kinematics (string)          - "differential" (default) or "ackermann": a car-like
                                 limit on the diff-drive command. The wheels
                                 don't steer
  min_turning_radius_m (float) - with "ackermann": |yaw rate| is clamped to
                                 |speed| / radius, a turn with no speed does
                                 nothing, sideways motion is rejected, Spin
                                 fails and GetProperties reports the radius
  planning_geometry (string)   - "box" (default): GetGeometries serves one box
                                 around the chassis's collision geometry
                                 (wheels, casters and arms left out), in the
                                 base's frame axes (the chassis link's own: x
                                 forward for a ROS-style link, y left, z up).
                                 "mesh" isn't implemented
  forward_axis (string)        - the chassis link's forward axis, "+x" (default),
                                 "-x", "+y" or "-y"; sets the axis
                                 MoveStraight measures along and the sign of
                                 the wheel command
  max_linear_mps (float)       - full-power linear speed, default 0.5
  max_angular_rps (float)      - full-power angular speed (rad/s), default 2.0
  markers (list)               - visual-only colored squares riding on the
                                 chassis for cameras to find, e.g. fiducials
                                 for placing objects on the base:
                                 [{name, color: [r,g,b] 0-1, position:
                                 [x,y,z] m in the chassis link, size_m
                                 (0.03), thickness_m (0.002)}]
  chassis_link (string)        - link the markers ride on and the footprint and
                                 wheels are read from, under prim_path (the
                                 asset's: "chassis" for jetbot, "base_link"
                                 for jackal)
  planar_joints ([x, y, yaw])  - holonomic mode: drive these joints of the
                                 articulation an arm on prim_path loads (e.g.
                                 RidgebackFranka's dummy_base_* joints) instead of
                                 wheels; linear.x strafes. Add that arm to depends_on.
  swerve_modules (list)        - swerve mode: [{steer_joint, drive_joint}, ...] of
                                 the articulation an arm on prim_path loads (add it
                                 to depends_on); needs wheel_radius_m, optional
                                 forward_axis (+x/-x/+y/-y, default +x),
                                 chassis_link (default base_link) and
                                 wheel_drive_damping (N m s/rad, default 10).
                                 linear.x strafes; MoveStraight/Spin are closed loop.
  closed_loop (bool)           - wheeled: close MoveStraight/Spin on the chassis pose
                                 (default true for a skid-steer, false for one wheel
                                 a side).
"""

import asyncio
import logging
import math
from typing import Any, ClassVar, Dict, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.base import Base
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Geometry, Pose, RectangularPrism, ResourceName, Vector3
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily

from .. import FAMILY, NAMESPACE
from ..sim_manager import BaseHandle, SimManager, parse_markers
from ..swerve import parse_swerve_attrs
from ..wheeled import (
    ackermann_clamp,
    parse_wheel_sides,
    parse_wheeled_attrs,
    reject_mujoco_attrs,
    wants_closed_loop,
)
from .utils import apply_frame_to_attrs, get_attrs, validate_sim_component


LOGGER = logging.getLogger(__name__)


def _max_speed(attrs: Mapping[str, Any], key: str, default: float) -> float:
    """A max speed attribute: a positive, finite number (a zero would divide a
    move's duration by zero)."""
    raw = attrs.get(key, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a positive number, not {raw!r}") from None
    if isinstance(raw, bool) or not (math.isfinite(value) and value > 0):
        raise ValueError(f"{key} must be a positive number, not {raw!r}")
    return value


class IsaacBase(Base, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "base")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[BaseHandle] = None
        self._attrs: Dict[str, Any] = {}
        self._max_linear = 0.5
        self._max_angular = 2.0
        self._turning_radius: Optional[float] = None  # ackermann only
        self._holonomic = True  # until reconfigure says it is wheeled
        self._warned_clamp = False
        self._commands = 0  # counts motion commands, so a timed hold sees a newer one

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        base = cls(config.name)
        base.reconfigure(config, dependencies)
        return base

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        deps = validate_sim_component(config)
        attrs = get_attrs(config)
        parse_markers(attrs.get("markers"))
        _max_speed(attrs, "max_linear_mps", 0.5)
        _max_speed(attrs, "max_angular_rps", 2.0)
        reject_mujoco_attrs(attrs, wheeled="swerve_modules" not in attrs and not attrs.get("planar_joints"))
        if "swerve_modules" in attrs:
            parse_swerve_attrs(attrs)
        elif not attrs.get("planar_joints"):
            parse_wheel_sides(attrs)
            parse_wheeled_attrs(attrs)
        return deps

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        attrs = apply_frame_to_attrs(config, get_attrs(config))
        self._max_linear = _max_speed(attrs, "max_linear_mps", 0.5)
        self._max_angular = _max_speed(attrs, "max_angular_rps", 2.0)
        self._attrs = attrs
        self._turning_radius = None
        self._holonomic = "swerve_modules" in attrs or bool(attrs.get("planar_joints"))
        if self._holonomic and attrs.get("kinematics") == "ackermann":
            LOGGER.warning(
                "base %s: kinematics \"ackermann\" is for wheeled bases; this swerve or "
                "planar base is holonomic and ignores it", self.name,
            )
        wheeled = None
        if not self._holonomic:
            wheeled = parse_wheeled_attrs(attrs)
            self._turning_radius = wheeled["min_turning_radius_m"]
        self._handle = SimManager.get().create_base(self.name, attrs)
        configure = getattr(self._handle, "configure", None)
        if wheeled is not None and configure is not None:
            # the handle is cached across reconfigures: hand it what may have changed
            configure(wheeled["closed_loop"], self._turning_radius)
        SimManager.get().attached(self, config, dependencies)

    async def close(self) -> None:
        """End any running move and stop the base."""
        self._commands += 1
        handle, self._handle = self._handle, None
        if handle is not None:
            await asyncio.to_thread(handle.stop)

    def _held(self, speed: float, limit: float, what: str, unit: str) -> float:
        """A move's speed held to its max; says so once, so a holonomic base's
        slower-than-asked move isn't a mystery."""
        if speed > limit and not self._warned_clamp:
            self._warned_clamp = True
            LOGGER.warning(
                "base %s: %s at %.3g %s is held to the %.3g %s maximum "
                "(max_linear_mps / max_angular_rps)", self.name, what, speed, unit, limit, unit,
            )
        return min(speed, limit)

    def _clamp(self, linear: float, angular: float, left: float) -> Tuple[float, float, float]:
        """Hold a velocity to the max speeds (the linear part as one vector)."""
        scale = min(1.0, self._max_linear / max(math.hypot(linear, left), 1e-12))
        angular = max(-self._max_angular, min(self._max_angular, angular))
        return linear * scale, angular, left * scale

    async def _command(self, linear: float, angular: float, left: float):
        """Send a base-frame velocity (m/s, rad/s, leftward m/s) to the handle,
        held to the max speeds. A car-like base turns no tighter than its radius
        and, like any non-holonomic base, can't go sideways."""
        if left and not self._holonomic:
            raise ValueError(
                "an ackermann base can't move sideways"
                if self._turning_radius is not None
                else "a differential base can't move sideways (linear.x must be 0)"
            )
        self._commands += 1  # a refused command above leaves the running one alone
        linear, angular, left = self._clamp(linear, angular, left)
        if self._turning_radius is not None:
            angular = ackermann_clamp(linear, angular, self._turning_radius)
        await asyncio.to_thread(self._h().set_velocity, linear, angular, left)

    def _h(self) -> BaseHandle:
        if self._handle is None:
            raise RuntimeError(f"base {self.name} is not attached to the sim")
        return self._handle

    async def move_straight(self, distance: int, velocity: float, **kwargs) -> None:
        if velocity == 0:
            raise ValueError("velocity must be nonzero")
        self._commands += 1  # only a command that will run supersedes the current one
        meters = distance / 1000.0
        speed = self._held(abs(velocity) / 1000.0, self._max_linear, "MoveStraight", "m/s")
        direction = 1.0 if (meters >= 0) == (velocity >= 0) else -1.0
        if self._closed_loop():
            return await self._goal("straight", direction * abs(meters), speed)
        duration = abs(meters) / speed
        await self._drive(direction * speed, 0.0, duration)

    async def spin(self, angle: float, velocity: float, **kwargs) -> None:
        if self._turning_radius is not None:
            raise ValueError("an ackermann base can't spin in place; drive an arc with SetVelocity")
        if velocity == 0:
            raise ValueError("velocity must be nonzero")
        self._commands += 1
        radians = math.radians(angle)
        speed = self._held(math.radians(abs(velocity)), self._max_angular, "Spin", "rad/s")
        direction = 1.0 if (radians >= 0) == (velocity >= 0) else -1.0
        if self._closed_loop():
            return await self._goal("spin", direction * abs(radians), speed)
        duration = abs(radians) / speed
        await self._drive(0.0, direction * speed, duration)

    def _closed_loop(self) -> bool:
        """Swerve always, a differential or skid-steer base when it is set up to."""
        handle = self._h()
        return hasattr(handle, "run_goal") and getattr(handle, "closed_loop", True)

    async def _goal(self, kind: str, target: float, speed: float) -> None:
        """Closed loop on the chassis pose (swerve, skid-steer): lands on target or raises."""
        handle = self._h()
        mine = self._commands
        try:
            await asyncio.to_thread(handle.run_goal, kind, target, speed)
        finally:
            # a newer command (the one that superseded this move) is not ours to stop
            if self._commands == mine:
                await asyncio.to_thread(handle.stop)

    async def _drive(self, linear: float, angular: float, duration: float) -> None:
        handle = self._h()
        mine = self._commands
        try:
            if hasattr(handle, "drive_for"):  # bounded in sim time: exact distance
                await asyncio.to_thread(handle.drive_for, linear, angular, duration)
                while await asyncio.to_thread(handle.is_moving):
                    await asyncio.sleep(0.02)
            else:  # ponytail: wall-clock timing drifts when the sim runs off real time
                await asyncio.to_thread(handle.set_velocity, linear, angular)
                await asyncio.sleep(duration)
        finally:
            if self._commands == mine:
                await asyncio.to_thread(handle.stop)

    async def set_power(self, linear: Vector3, angular: Vector3, **kwargs) -> None:
        lin = max(-1.0, min(1.0, linear.y)) * self._max_linear
        ang = max(-1.0, min(1.0, angular.z)) * self._max_angular
        left = -max(-1.0, min(1.0, linear.x)) * self._max_linear  # viam +x is right
        await self._command(lin, ang, left)

    async def set_velocity(self, linear: Vector3, angular: Vector3, **kwargs) -> None:
        # viam: linear mm/s, angular deg/s -> isaac: m/s, rad/s
        await self._command(
            linear.y / 1000.0,
            math.radians(angular.z),
            -linear.x / 1000.0,  # viam +x is right
        )

    async def stop(self, **kwargs) -> None:
        self._commands += 1
        await asyncio.to_thread(self._h().stop)

    async def is_moving(self) -> bool:
        return await asyncio.to_thread(self._h().is_moving)

    async def do_command(self, command: Mapping[str, Any], **kwargs) -> Mapping[str, Any]:
        """status (swerve): each module's steer and wheel state.
        set_velocity: SetVelocity's linear/angular ({x, y} mm/s, {z} deg/s) held
        for duration_s of sim time, then Stop; for clients whose SetVelocity is
        stopped as soon as the call (its session) ends."""
        handle = self._h()
        cmd = command.get("command")
        if cmd == "status" and hasattr(handle, "status"):
            return await asyncio.to_thread(handle.status)
        if cmd == "set_velocity":
            try:
                duration = float(command["duration_s"])
            except (KeyError, TypeError, ValueError):
                raise ValueError("set_velocity needs duration_s (sim seconds)") from None
            if not (math.isfinite(duration) and duration > 0):
                raise ValueError("set_velocity duration_s must be a positive number")
            linear = Vector3(**{k: float(v) for k, v in (command.get("linear") or {}).items()})
            angular = Vector3(**{k: float(v) for k, v in (command.get("angular") or {}).items()})
            sim = SimManager.get()
            await self.set_velocity(linear, angular)
            mine = self._commands
            try:
                start = sim.sim_time_s()
                # until the time is up, another command replaces this one, or the base stops
                while self._commands == mine and sim.sim_time_s() - start < duration:
                    if not await self.is_moving():
                        break
                    await asyncio.sleep(0.02)
            finally:
                if self._commands == mine:
                    await self.stop()
            return {}
        raise ValueError(f"unknown command {cmd!r}; supported: status (swerve), set_velocity")

    async def get_geometries(self, **kwargs) -> list[Geometry]:
        """A wheeled base's chassis as one box (planning_geometry "box"), in the
        base's frame axes (the chassis link's own, so x forward for a ROS-style
        link, y left, z up, from the link's origin), read from the stage when
        the base was built. Planar-joint and swerve
        bases, and bases with no collision geometry, serve none."""
        footprint = getattr(self._handle, "footprint", None)
        if footprint is None:
            return []
        dims, center = footprint
        mm = lambda v: v * 1000.0
        return [
            Geometry(
                center=Pose(x=mm(center[0]), y=mm(center[1]), z=mm(center[2]), o_z=1, theta=0),
                box=RectangularPrism(dims_mm=Vector3(x=mm(dims[0]), y=mm(dims[1]), z=mm(dims[2]))),
                label=self.name,
            )
        ]

    async def get_properties(self, **kwargs) -> Base.Properties:
        wheel_radius = getattr(self._h(), "wheel_radius", 0.05)
        wheel_base = getattr(self._h(), "wheel_base", 0.3)
        return Base.Properties(
            width_meters=wheel_base,
            turning_radius_meters=self._turning_radius or 0.0,
            wheel_circumference_meters=2 * math.pi * wheel_radius,
        )
