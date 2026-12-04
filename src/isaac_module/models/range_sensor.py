"""viam-labs:isaac-sim:range_sensor - an ultrasonic / time-of-flight range
sensor: a cone of PhysX raycasts cast at read time. Same attributes and
readings as the MuJoCo module's range_sensor.

Attributes:
  world (string, required)       - name of the viam-labs:isaac-sim:world component
  parent_prim (string, required) - prim the sensor is mounted on (a link of a
                                   base or arm, or a world-fixed Xform); it
                                   ignores that prim's whole robot
  local_position ([x,y,z] m)     - sensor origin in the parent prim's frame
  local_orientation_rpy_deg      - [roll, pitch, yaw] of the sensor in that frame;
                                   the sensor's +X is the cone axis
  cone_deg (float, default 20)   - full cone angle, 0 <= cone < 180; 0 = one ray
  rings (int, default 2), rays_per_ring (int, default 8)
  range_min_m (0.02), range_max_m (4)
  mock_distance_m (float)        - mock mode only: the reading (default range_max_m)

GetReadings: {"distance": meters}. DoCommand returns {}. All attributes apply
live on reconfigure.
"""

import asyncio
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
from .utils import get_attrs, validate_sim_component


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
        try:
            RangeSpec.from_attrs(get_attrs(config))
        except ValueError as e:
            raise ValueError(f"{config.name}: {e}") from None
        return validate_sim_component(config, needs_source=False)

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        self._handle = SimManager.get().create_range_sensor(self.name, get_attrs(config))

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
