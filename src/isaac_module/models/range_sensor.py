"""viam-labs:isaac-sim:range_sensor - an ultrasonic / time-of-flight range
sensor: a cone of PhysX raycasts cast at read time. Same attributes and
readings as the MuJoCo module's range_sensor.

Attributes:
  world (string, required)       - name of the viam-labs:isaac-sim:world component
  frame                          - mount, as in the MuJoCo module: frame.parent is
                                   a base (or the component owning parent_prim), or
                                   the world (then parent_prim defaults to /World),
                                   translation in mm, orientation in the mount
                                   prim's axes (a base's chassis link: +X forward,
                                   +Y left, +Z up); the sensor's +X is the cone axis.
                                   For a base, parent_prim defaults to its chassis_link
                                   (an asset's, else "chassis"); a base with neither
                                   is an error
  parent_prim (string)           - prim the sensor is mounted on (a link of a
                                   base or arm, or a world-fixed Xform); required
                                   unless the frame's parent is a base
  parent_prim_rpy_deg            - rotation from the frame's axes to the prim's;
                                   default [0,0,0]; [0,0,-90] keeps a MuJoCo base
                                   frame (+Y forward)
  local_position ([x,y,z] m)     - overrides the frame: origin in the prim's frame
  local_orientation_rpy_deg      - overrides the frame: [roll, pitch, yaw] of the
                                   sensor in the prim's frame
  local_orientation_wxyz         - overrides the frame: the same rotation as a
                                   [w, x, y, z] quaternion; wins over
                                   local_orientation_rpy_deg
  cone_deg (float, default 20)   - full cone angle, 0 <= cone < 180; 0 = one ray
  rings (int, default 2)         - rings of rays around the cone axis
  rays_per_ring (int, default 8) - rays in each ring (rings * rays_per_ring
                                   <= 10000)
  range_min_m (float, 0.02)      - nearest reading, >= 0
  range_max_m (float, 4)         - reading when nothing is hit
  mock_distance_m (float)        - mock mode only: the reading (default range_max_m)

GetReadings: {"distance": meters}. DoCommand returns {}. All attributes apply
live on reconfigure.
"""

import asyncio
import math
from typing import Any, ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.sensor import Sensor
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import SensorReading, ValueTypes

from .. import FAMILY, NAMESPACE
from ..range_sensor import RangeSensorHandle, RangeSpec
from ..sim_manager import SimManager
from .utils import (
    apply_range_sensor_frame_to_attrs,
    frame_parent,
    get_attrs,
    has_world_frame,
    validate_sim_component,
)


class IsaacRangeSensor(Sensor, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "range_sensor")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[RangeSensorHandle] = None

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
        attrs = get_attrs(config)
        parent = frame_parent(config)
        if (parent is not None or has_world_frame(config)) and not attrs.get("parent_prim"):
            attrs["parent_prim"] = "/pending"  # resolved from the frame at reconfigure
        offset = attrs.get("parent_prim_rpy_deg")
        if offset is not None:
            try:
                ok = (
                    isinstance(offset, (list, tuple))
                    and len(offset) == 3
                    and not any(isinstance(v, (bool, str, bytes)) for v in offset)
                    and all(math.isfinite(float(v)) for v in offset)
                )
            except (TypeError, ValueError):
                ok = False
            if not ok:
                raise ValueError(f"{config.name}: parent_prim_rpy_deg must be 3 finite numbers")
        try:
            RangeSpec.from_attrs(attrs)
        except ValueError as e:
            raise ValueError(f"{config.name}: {e}") from None
        required, optional = validate_sim_component(config, needs_source=False)
        if parent is not None and parent not in required:
            required = [*required, parent]  # build after the base it rides on
        return required, optional

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        manager = SimManager.get()
        try:
            attrs = apply_range_sensor_frame_to_attrs(
                config, get_attrs(config), manager.base_mount_prim
            )
            RangeSpec.from_attrs(attrs)
        except ValueError as e:
            msg = str(e)
            raise ValueError(msg if msg.startswith(f"{config.name}:") else f"{config.name}: {msg}") from None
        self._handle = manager.create_range_sensor(self.name, attrs)
        SimManager.get().attached(self, config, dependencies)

    def _h(self) -> RangeSensorHandle:
        if self._handle is None:
            raise RuntimeError(f"range sensor {self.name} is not attached to the sim")
        return self._handle

    async def get_readings(
        self, *, extra: Optional[Mapping[str, Any]] = None, timeout: Optional[float] = None, **kwargs
    ) -> Mapping[str, SensorReading]:
        return await asyncio.to_thread(self._h().readings)

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs
    ) -> Mapping[str, ValueTypes]:
        return {}

    async def get_geometries(self, **kwargs):
        return []

    async def close(self) -> None:
        self._handle = None
        SimManager.get().remove_handle(self.name)
