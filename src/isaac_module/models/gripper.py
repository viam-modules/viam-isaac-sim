"""viam-labs:isaac-sim:gripper - a simulated parallel gripper."""

from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any, ClassVar, Mapping, Optional, Sequence, Tuple

from grpclib import Status
from typing_extensions import Self
from viam.components.gripper import Gripper
from viam.errors import MethodNotImplementedError, ViamGRPCError
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import (
    KinematicModel,
    Geometry,
    KinematicsFileFormat,
    Mesh,
    Pose,
    RectangularPrism,
    ResourceName,
    Vector3,
)
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes

from .. import FAMILY, NAMESPACE
from ..kinematic_models import bundled, driven_joints, input_limits, link_models
from ..sim_manager import (
    LITE6_JAW_LAYOUTS,
    GripperHandle,
    SimManager,
    gripper_meta,
    suction_params,
)
from ..stage_geometry import ply
from .utils import frame_pose, get_attrs

DEFAULT_ASSET = "robotiq_2f_85"
DEFAULT_TCP_OFFSET_M = 0.134
DEFAULT_TIMEOUT_S = 5.0
POLL_INTERVAL_S = 1.0 / 120.0
# A held part's reading, sent back by a motion plan, is within this closure of the jaw.
HELD_CLOSURE_TOLERANCE = 0.02
# How far off its end a Lite6 jaw is reported while it is commanded to the other one.
LEAVING_END_MM = 0.01
JAW_BOX_MM = (36.0, 146.0, 153.0)
JAW_BOX_CENTER_Z_MM = JAW_BOX_MM[2] / 2.0 - DEFAULT_TCP_OFFSET_M * 1000.0


def _kinematics(
    link_id: str,
    jaw_box_mm: tuple[float, float, float],
    jaw_box_center_z_mm: float,
) -> bytes:
    return json.dumps(
        {
            "name": link_id,
            "kinematic_param_type": "SVA",
            "links": [
                {
                    "id": link_id,
                    "parent": "world",
                    "translation": {"x": 0, "y": 0, "z": 0},
                    "orientation": {
                        "type": "ov_degrees",
                        "value": {"x": 0, "y": 0, "z": 1, "th": 0},
                    },
                    "geometry": {
                        "x": jaw_box_mm[0],
                        "y": jaw_box_mm[1],
                        "z": jaw_box_mm[2],
                        "translation": {"x": 0, "y": 0, "z": jaw_box_center_z_mm},
                    },
                }
            ],
            "joints": [],
        }
    ).encode()


class IsaacGripper(Gripper, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "gripper")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[GripperHandle] = None
        self._timeout = DEFAULT_TIMEOUT_S
        self._kinematics: Optional[Tuple[KinematicsFileFormat.ValueType, bytes]] = None
        # a known hand's shipped kinematic model: its fingers as joints, each
        # link's collision mesh and 3D model. None for a suction cup or a
        # joint-name gripper.
        self._model: Optional[KinematicModel] = None
        self._input_scale = 1.0  # the drive joint's sim units (rad, m) to inputs (rad, mm)
        self._jaw_box_mm = JAW_BOX_MM
        self._jaw_box_center_z_mm = JAW_BOX_CENTER_Z_MM
        self._asset = ""
        self._sensorless = False
        self._active_grip = False
        # a joint-name gripper: its links' collision meshes, from its Viam frame
        self._stage_frame: Optional[tuple] = None
        self._move: Optional[asyncio.Future] = None  # the set_percent_open in flight
        self._warned_set_input = False

    @classmethod
    def new(
        cls,
        config: ComponentConfig,
        dependencies: Mapping[ResourceName, ResourceBase],
    ) -> Self:
        gripper = cls(config.name)
        gripper.reconfigure(config, dependencies)
        return gripper

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        attrs = get_attrs(config)
        world = attrs.get("world")
        arm = attrs.get("arm")
        if not isinstance(world, str) or not world:
            raise ValueError(
                f'{config.name}: set "world" to the viam-labs:isaac-sim:world component name'
            )
        if not isinstance(arm, str) or not arm:
            raise ValueError(
                f'{config.name}: set "arm" to the viam-labs:isaac-sim:arm component name'
            )
        if config.HasField("frame") and config.frame.parent.split(":")[0] != arm:
            raise ValueError(
                f"{config.name}: frame.parent must be the attached arm {arm!r}"
            )
        try:
            gripper_meta(attrs)
        except ValueError as exc:
            raise ValueError(f"{config.name}: {exc}") from None
        asset = str(attrs.get("asset", "" if "joint_names" in attrs else DEFAULT_ASSET))
        if asset == "suction":
            try:
                suction_params(attrs)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{config.name}: {exc}") from None
        jaw_layout = attrs.get("jaw_layout")
        if jaw_layout is not None:
            if asset != "lite6_gripper":
                raise ValueError(
                    f"{config.name}: jaw_layout is only supported by "
                    "asset 'lite6_gripper'"
                )
            if not isinstance(jaw_layout, str) or jaw_layout not in LITE6_JAW_LAYOUTS:
                raise ValueError(
                    f"{config.name}: unknown Lite6 jaw_layout {jaw_layout!r}; "
                    f"use one of {sorted(LITE6_JAW_LAYOUTS)}"
                )
        sensorless = attrs.get("sensorless", False)
        if not isinstance(sensorless, bool):
            raise ValueError(f"{config.name}: sensorless must be a boolean")
        timeout = float(attrs.get("grab_timeout_sec", DEFAULT_TIMEOUT_S))
        if not math.isfinite(timeout) or timeout <= 0.0:
            raise ValueError(f"{config.name}: grab_timeout_sec must be positive")
        return [world, arm], []

    def reconfigure(
        self,
        config: ComponentConfig,
        dependencies: Mapping[ResourceName, ResourceBase],
    ) -> None:
        attrs = get_attrs(config)
        if "joint_names" not in attrs:
            attrs.setdefault("asset", DEFAULT_ASSET)
        meta = gripper_meta(attrs)
        sensorless = attrs.get("sensorless", False)
        if not isinstance(sensorless, bool):
            raise ValueError(f"{config.name}: sensorless must be a boolean")
        if attrs.get("asset") == "lite6_gripper":
            if not sensorless:
                self.logger.warning(
                    "%s: lite6_gripper is normally sensorless; set sensorless=true "
                    "to match production IsHolding semantics",
                    config.name,
                )
            attrs.setdefault("jaw_layout", "wide")
        # parent_prim defaults in the sim to the arm's own prim/wrist_3_link: an
        # arm mounted on another robot (mount_prim) lives under that robot's prim
        self._timeout = float(attrs.get("grab_timeout_sec", DEFAULT_TIMEOUT_S))
        self._sensorless = sensorless
        self._active_grip = False
        self._jaw_box_mm = tuple(meta.get("jaw_box_mm", JAW_BOX_MM))
        tcp_offset_m = float(meta.get("tcp_offset_m", DEFAULT_TCP_OFFSET_M))
        self._jaw_box_center_z_mm = self._jaw_box_mm[2] / 2.0 - tcp_offset_m * 1000.0
        self._kinematics = None
        self._stage_frame = None
        self._model = bundled(meta["kinematic_model"]) if meta.get("kinematic_model") else None
        self._input_scale = 1000.0 if meta.get("position_unit", "rad") == "m" else 1.0
        if meta.get("joints_on_arm") and self._model is None:
            position, quat = frame_pose(config)
            self._stage_frame = (position or (0.0, 0.0, 0.0), quat or (1.0, 0.0, 0.0, 0.0))
        self._handle = SimManager.get().create_gripper(self.name, attrs)
        SimManager.get().attached(self, config, dependencies)
        if meta.get("suction"):
            # the box is the cup as authored (a changed size needs a restart),
            # behind the gripper frame, which the Viam frame puts at the cup tip
            radius_m, height_m = self._handle.cup_geometry()
            self._jaw_box_mm = (radius_m * 2000.0, radius_m * 2000.0, height_m * 1000.0)
            self._jaw_box_center_z_mm = self._jaw_box_mm[2] / 2.0 - height_m * 1000.0
        self._asset = str(attrs.get("asset") or attrs.get("gripper_model", "joint_gripper"))

    def policy_metadata(self) -> Mapping[str, Any]:
        """Return the simulator embodiment identity used by policy validation."""
        return {
            "simulation": True,
            "gripper_model": self._asset,
            "gripper_mode": (
                "binary" if self._asset in ("lite6_gripper", "suction") else "position"
            ),
        }

    def _h(self) -> GripperHandle:
        if self._handle is None:
            raise RuntimeError(f"gripper {self.name} is not attached to the sim")
        return self._handle

    async def _wait_stopped(
        self, *, timeout_is_error: bool = True, timeout_s: Optional[float] = None
    ) -> None:
        deadline = time.monotonic() + (
            self._timeout if timeout_s is None else timeout_s
        )
        while await asyncio.to_thread(self._h().is_moving):
            if time.monotonic() >= deadline:
                if timeout_is_error:
                    details = ""
                    contact_summary = getattr(self._h(), "contact_force_summary", None)
                    if contact_summary is not None:
                        summary = await asyncio.to_thread(contact_summary)
                        if summary is not None:
                            details = f"; contact_forces={json.dumps(summary, sort_keys=True)}"
                    raise TimeoutError(
                        f"gripper {self.name} did not settle within {self._timeout}s"
                        f"{details}"
                    )
                return

            await asyncio.sleep(POLL_INTERVAL_S)

    async def open(self, **kwargs) -> None:
        await asyncio.to_thread(self._h().open)
        self._active_grip = False
        if self._asset != "lite6_gripper":
            await self._wait_stopped(timeout_is_error=False, timeout_s=1.0)

    async def grab(self, **kwargs) -> bool:
        await asyncio.to_thread(self._h().close)
        self._active_grip = True
        if self._asset == "lite6_gripper":
            return True
        await self._wait_stopped()
        return await asyncio.to_thread(self._h().is_holding)

    async def is_holding_something(self, **kwargs) -> Gripper.HoldingStatus:
        handle = self._h()
        open_position, closed_position = await asyncio.to_thread(handle.jaw_limits)
        jaw_position = await asyncio.to_thread(handle.get_jaw)
        span = closed_position - open_position
        normalized = (jaw_position - open_position) / span if span else 0.0
        meta = {"input": min(max(normalized, 0.0), 1.0)}
        jaw_unit = await asyncio.to_thread(handle.jaw_unit)
        if jaw_unit == "rad":
            meta.update(
                jaw_deg=math.degrees(jaw_position),
                open_deg=math.degrees(open_position),
                closed_deg=math.degrees(closed_position),
            )
        elif jaw_unit == "m":  # a binary gripper (suction) has no jaw to report
            meta.update(
                jaw_m=jaw_position,
                open_m=open_position,
                closed_m=closed_position,
            )
        contact_summary = getattr(handle, "contact_force_summary", None)
        if contact_summary is not None:
            force_meta = await asyncio.to_thread(contact_summary)
            if force_meta is not None:
                meta.update(force_meta)
        firm_grasp = await asyncio.to_thread(handle.is_holding)
        meta["firm_grasp"] = firm_grasp
        # a suction cup knows whether a weld exists (a world reset or a prop
        # teleport drops it behind this resource's back): never the command
        is_holding = (
            self._active_grip
            if self._sensorless and self._asset != "suction"
            else firm_grasp
        )
        holding_meta = getattr(handle, "holding_meta", None)
        if holding_meta is not None:
            meta.update(await asyncio.to_thread(holding_meta))
        return Gripper.HoldingStatus(
            is_holding_something=is_holding,
            meta=meta,
        )

    async def stop(self, **kwargs) -> None:
        if self._move is not None:
            self._move.cancel()
        await asyncio.to_thread(self._h().stop)
        self._active_grip = False

    async def is_moving(self) -> bool:
        if self._move is not None and not self._move.done():
            return True
        return await asyncio.to_thread(self._h().is_moving)

    async def get_kinematic_model(self, **kwargs) -> KinematicModel:
        if self._model is None:
            raise MethodNotImplementedError("get_kinematic_model")  # get_kinematics serves instead
        return self._model

    async def get_3d_models(self, **kwargs) -> Mapping[str, Mesh]:
        return link_models(self._model) if self._model is not None else {}

    async def get_kinematics(
        self, **kwargs
    ) -> Tuple[KinematicsFileFormat.ValueType, bytes]:
        if self._model is not None:
            # the SDK writes the file an older client wants from the model
            raise MethodNotImplementedError("get_kinematics")
        if self._stage_frame is not None:
            # RDK falls back to GetGeometries, which serves the hand's own shape
            raise NotImplementedError(
                f"gripper {self.name}: its shape is served by GetGeometries"
            )
        if self._kinematics is None:
            self._kinematics = (
                KinematicsFileFormat.KINEMATICS_FILE_FORMAT_SVA,
                _kinematics(
                    self.name,
                    self._jaw_box_mm,
                    self._jaw_box_center_z_mm,
                ),
            )
        return self._kinematics

    async def _closure(self) -> float:
        """How closed the jaw is: 0 open to 1 closed."""
        handle = self._h()
        if self._asset == "lite6_gripper":
            _, state = await asyncio.to_thread(handle.capture_state)
            return state
        open_position, closed_position = await asyncio.to_thread(handle.jaw_limits)
        jaw_position = await asyncio.to_thread(handle.get_jaw)
        span = closed_position - open_position
        normalized = (jaw_position - open_position) / span if span else 0.0
        return min(max(normalized, 0.0), 1.0)

    async def _go_to_closure(self, value: float, what: str = "input") -> None:
        """Drives the jaw to a closure, 0 open to 1 closed, and waits for it."""
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ViamGRPCError(
                f"gripper {self.name}: {what} must be in [0, 1], got {value}",
                Status.INVALID_ARGUMENT,
            )
        handle = self._h()
        if self._asset == "lite6_gripper":
            # The hand only opens or closes. A motion plan that moves the arm sends back a reading of the jaw, often
            # taken mid-close, so a closure between the ends keeps the jaw on its current command.
            if value not in (0.0, 1.0):
                return
            await asyncio.to_thread(handle.open if value == 0.0 else handle.close)
            self._active_grip = value == 1.0
            return
        open_position, closed_position = await asyncio.to_thread(handle.jaw_limits)
        await asyncio.to_thread(
            handle.set_jaw, open_position + value * (closed_position - open_position)
        )
        self._active_grip = value == 1.0
        await self._wait_stopped()

    async def get_current_inputs(self, **kwargs) -> list[float]:
        """A hand with a kinematic model: its drive joint's position as the
        model takes it (radians, or mm for a sliding jaw), held to the joint's
        limits. Any other gripper: its closure, 0 open to 1 closed."""
        if self._model is None:
            return [await self._closure()]
        (drive,) = driven_joints(self._model)
        lower, upper = input_limits(drive)
        handle = self._h()
        closing = self._asset == "lite6_gripper" and (await asyncio.to_thread(handle.capture_state))[1] == 1.0
        position = await asyncio.to_thread(handle.get_jaw) * self._input_scale
        if self._asset == "lite6_gripper":
            # Grab and Open return before the jaw moves. A plan sends this reading back through GoToInputs, where
            # exactly an end is a command: never report the end the jaw is commanded to leave.
            if closing:
                upper -= LEAVING_END_MM
            else:
                lower += LEAVING_END_MM
        return [min(max(position, lower), upper)]

    async def go_to_inputs(self, values: list[float], **kwargs) -> None:
        if len(values) != 1:
            raise ViamGRPCError(
                f"gripper {self.name}: expected one input, got {len(values)}",
                Status.INVALID_ARGUMENT,
            )
        value = float(values[0])
        if self._model is None:
            return await self._go_to_closure(value)
        (drive,) = driven_joints(self._model)
        lower, upper = input_limits(drive)
        tolerance = 1e-6 * max(1.0, upper - lower)
        if not math.isfinite(value) or not lower - tolerance <= value <= upper + tolerance:
            raise ViamGRPCError(
                f"gripper {self.name}: input must be {drive.id}'s position in "
                f"[{lower:.6g}, {upper:.6g}], got {value}",
                Status.INVALID_ARGUMENT,
            )
        open_position, closed_position = await asyncio.to_thread(self._h().jaw_limits)
        span = (closed_position - open_position) * self._input_scale
        # the model's limits can reach past the jaw's open and closed positions
        closure = min(max((value - open_position * self._input_scale) / span, 0.0), 1.0)
        if abs(closure - round(closure)) < 1e-6:
            closure = float(round(closure))  # an end, whatever the rounding
        if (
            self._asset != "lite6_gripper"
            and await asyncio.to_thread(self._h().is_holding)
            and abs(closure - await self._closure()) <= HELD_CLOSURE_TOLERANCE
        ):
            # A plan that moves the arm sends back the jaw's own reading. As a new target it would end the squeeze
            # and drop the part, so keep the command that holds it.
            return
        await self._go_to_closure(closure)

    def _percent_open_supported(self) -> bool:
        return self.policy_metadata()["gripper_mode"] == "position"

    async def set_percent_open(self, percent_open: float, **kwargs) -> None:
        if not self._percent_open_supported():
            return await super().set_percent_open(percent_open, **kwargs)
        value = float(percent_open)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ViamGRPCError(
                f"gripper {self.name}: percent_open must be in [0, 1], got {value}",
                Status.INVALID_ARGUMENT,
            )
        if self._move is not None:
            self._move.cancel()  # a new target replaces the one in flight
        # closure runs 0 = open to 1 = closed; percent_open is the reverse
        self._move = move = asyncio.ensure_future(self._go_to_closure(1.0 - value))
        try:
            await move
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if not move.cancelled() or (current is not None and current.cancelling()):
                raise  # this call itself was cancelled, not replaced or stopped
        finally:
            if self._move is move:
                self._move = None

    async def get_percent_open(self, **kwargs) -> float:
        if not self._percent_open_supported():
            return await super().get_percent_open(**kwargs)
        return 1.0 - await self._closure()

    async def get_properties(self, **kwargs) -> Gripper.Properties:
        return Gripper.Properties(percent_open_supported=self._percent_open_supported())

    async def get_geometries(self, **kwargs) -> list[Geometry]:
        if self._model is not None:
            # viam-server then poses the model's collision meshes at the current
            # inputs, labelled <name>:<link> as a viewer matches 3D models to them
            raise MethodNotImplementedError("get_geometries")
        if self._stage_frame is not None:
            pieces = await asyncio.to_thread(
                self._h().collision_pieces, *self._stage_frame
            )
            return [
                Geometry(
                    center=Pose(o_z=1),
                    mesh=Mesh(content_type="ply", mesh=ply([(vertices, faces)])),
                    label=f"{self.name}:{link}",
                )
                for link, vertices, faces in pieces
            ]
        return [
            Geometry(
                center=Pose(
                    x=0,
                    y=0,
                    z=self._jaw_box_center_z_mm,
                    o_x=0,
                    o_y=0,
                    o_z=1,
                    theta=0,
                ),
                box=RectangularPrism(
                    dims_mm=Vector3(
                        x=self._jaw_box_mm[0],
                        y=self._jaw_box_mm[1],
                        z=self._jaw_box_mm[2],
                    )
                ),
                label=self.name,
            )
        ]

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        if command.get("command") == "policy_metadata":
            return self.policy_metadata()
        if command.get("command") == "set_input":
            if not self._warned_set_input:
                self._warned_set_input = True
                self.logger.warning(
                    "%s: the set_input DoCommand is deprecated; use SetPercentOpen", self.name
                )
            raw_value = command.get("value")
            if not isinstance(raw_value, (int, float)):
                raise ValueError("set_input value must be numeric")
            value = float(raw_value)
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError("set_input value must be finite and in [0, 1]")
            handle = self._h()
            if self._asset == "lite6_gripper":
                if value not in (0.0, 1.0):
                    raise ValueError("Lite6 set_input value must be binary")
                await asyncio.to_thread(handle.open if value == 0.0 else handle.close)
                self._active_grip = value == 1.0
                return {"accepted": True}
            open_position, closed_position = await asyncio.to_thread(handle.jaw_limits)
            await asyncio.to_thread(
                handle.set_jaw,
                open_position + value * (closed_position - open_position),
            )
            self._active_grip = value == 1.0
            return {"accepted": True}
        raise ValueError(f"unknown command: {command}")
