"""viam-labs:isaac-sim:force_torque - a six-axis wrist force-torque sensor.

Matches viam-labs:mujoco-sim:force_torque, so MuJoCo cell configs and scripts
port unchanged apart from the `arm` attribute. The frame, if set, must have the
arm as parent and no translation or orientation. The arm needs
end_effector_prim. Readings are low-passed on every physics step.

Attributes:
  world (string, required)   - name of the viam-labs:isaac-sim:world component
  arm (string, required)     - the viam-labs:isaac-sim:arm it measures; also
                               the frame parent. Defaults to the frame parent.
  filter_s (float)           - low-pass time constant in sim seconds, default
                               0.02; 0 reads each value raw
  force_noise_n (float)      - gaussian noise per force axis, N, default 0
  torque_noise_nm (float)    - gaussian noise per torque axis, N*m, default 0
  seed (int)                 - seeds the noise, default 0
  joint (string)             - measure the incoming force of this joint's child
                               link. Default: the tool's mount (a fixed joint,
                               e.g. the Robotiq's WristFixedJoint, from the last
                               arm link to a link of the arm's articulation), so
                               the last arm link's weight is left out; with no
                               such mount, the arm's last joint (which then
                               includes that link's weight)
  mock_mass_kg (float)       - mock mode only: a tool of this mass hangs from
                               the flange (default 0, a zero wrench)

A `joint` that moves relative to the end effector (a finger or wrist joint
rather than a fixed mount) is not supported: the frame is resolved once per
set of articulation links, so the wrench frame would go stale as it moves.

GetReadings: force {x,y,z} N and torque {x,y,z} N*m of the tool on the flange,
in the arm's end-effector frame about its origin, minus any tare, and tared.
DoCommand: tare -> {"tared": true}; untare -> {"tared": false}.
"""

import asyncio
from typing import Any, ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.sensor import Sensor
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Geometry, ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import SensorReading, ValueTypes

from .. import FAMILY, NAMESPACE
from ..force_torque import ForceTorqueHandle, ForceTorqueSpec
from ..sim_manager import SimManager
from .utils import frame_pose, get_attrs


def _frame_parent(config: ComponentConfig) -> str:
    """The parent's resource name: the part after the last ':' (a remote
    parent reads remote:name)."""
    return config.frame.parent.rsplit(":", 1)[-1]


def _attrs(config: ComponentConfig) -> dict:
    """The attributes, with `arm` taken from the frame parent when unset, so a
    MuJoCo config (which names the arm only as the frame parent) ports as is."""
    attrs = get_attrs(config)
    if "arm" not in attrs and config.HasField("frame") and config.frame.parent:
        parent = _frame_parent(config)
        if parent != "world":
            attrs["arm"] = parent
    return attrs


class IsaacForceTorque(Sensor, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "force_torque")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[ForceTorqueHandle] = None

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        sensor = cls(config.name)
        sensor.reconfigure(config, dependencies)
        return sensor

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        attrs = _attrs(config)
        world = attrs.get("world")
        if not isinstance(world, str) or not world:
            raise ValueError(
                f'{config.name}: set "world" to the viam-labs:isaac-sim:world component name'
            )
        try:
            spec = ForceTorqueSpec.from_attrs(attrs)
        except ValueError as exc:
            raise ValueError(f"{config.name}: {exc}") from None
        if config.HasField("frame"):
            if _frame_parent(config) != spec.arm:
                raise ValueError(
                    f"{config.name}: frame.parent must be the measured arm {spec.arm!r}"
                )
            position, quat = frame_pose(config)
            if any(abs(v) > 1e-9 for v in position or ()) or (
                quat is not None
                and (
                    abs(abs(quat[0]) - 1.0) > 1e-9
                    or any(abs(v) > 1e-9 for v in quat[1:])
                )
            ):
                raise ValueError(
                    f"{config.name}: frame must have no translation or orientation; "
                    "the sensor frame is the arm's end-effector frame"
                )
        return [world, spec.arm], []

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        self._handle = SimManager.get().create_force_torque(
            self.name, _attrs(config)
        )
        SimManager.get().attached(self, config, dependencies)

    def _h(self) -> ForceTorqueHandle:
        if self._handle is None:
            raise RuntimeError(f"force_torque {self.name} is not attached to the sim")
        return self._handle

    async def get_readings(
        self, *, extra: Optional[Mapping[str, Any]] = None, timeout: Optional[float] = None, **kwargs
    ) -> Mapping[str, SensorReading]:
        return await asyncio.to_thread(self._h().readings)

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        name = command.get("command")
        if name == "tare":
            await asyncio.to_thread(self._h().tare)
            return {"tared": True}
        if name == "untare":
            await asyncio.to_thread(self._h().untare)
            return {"tared": False}
        raise ValueError(f"unknown command: {command}")

    async def get_geometries(self, **kwargs) -> list[Geometry]:
        return []

    async def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            await asyncio.to_thread(handle.close)
        SimManager.get().remove_handle(self.name)
