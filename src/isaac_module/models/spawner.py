"""viam-labs:isaac-sim:spawner - feeds box parcels onto an infeed spot, served
as a sensor. Mirrors viam-labs:mujoco-sim:spawner, and answers viam:workcell-
components box-detect's readings and commands.

Attributes:
  world (string, required)     - name of the viam-labs:isaac-sim:world component
  spawn_pose (object, required) - the infeed spot: {"position": [x, y, z] m
                                  (the surface under the parcel), "yaw_deg": 0}.
                                  There are no conveyor components in this
                                  module yet, so `conveyor` is refused
  classes (list, required)     - parcel classes: {name, weight (default 1),
                                 size_m: [low, high] for every axis or one
                                 [low, high] per axis, mass_kg: [low, high],
                                 color: [r, g, b] or {"min": [r, g, b], "max":
                                 [r, g, b]}, friction (default 1)}
  interval_s (float)           - sim seconds between parcels (default 4)
  pool_size (int)              - most parcels live at once (default 12)
  seed (int)                   - repeat the same parcels (default: random)
  start_paused (bool)          - wait for resume (default false)
  despawn (list)               - boxes in world coordinates, {"center": [x, y, z],
                                 "size": [x, y, z]} m: a parcel whose centre
                                 enters one returns to the pool (as one that
                                 falls below z = -0.5 m does)

Readings: spawned, active, paused, pool_exhausted, seconds_until_next, and
box-detect's enabled, box_present and interval_seconds.

DoCommand: {"command": "spawn", "force": false}, "pause", "resume", "clear",
"get_parcels"; and box-detect's {"take": true} and {"reset": true} (spawn one).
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
from ..sim_manager import SimManager
from ..spawner import SpawnerHandle, do_command, parse_config
from .utils import get_attrs, validate_sim_component


class IsaacSpawner(Sensor, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "spawner")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[SpawnerHandle] = None

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        spawner = cls(config.name)
        spawner.reconfigure(config, dependencies)
        return spawner

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        parse_config(config.name, get_attrs(config))
        return validate_sim_component(config, needs_source=False)

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        attrs = get_attrs(config)
        # create_spawner rebuilds the spawner: its parcels return to the pool
        self._handle = SimManager.get().create_spawner(self.name, attrs)
        SimManager.get().attached(self, config, dependencies)

    def _h(self) -> SpawnerHandle:
        if self._handle is None:
            raise RuntimeError(f"spawner {self.name} is not attached to the sim")
        return self._handle

    async def close(self) -> None:
        self._handle = None
        await asyncio.to_thread(SimManager.get().remove_spawner, self.name)

    async def get_readings(
        self, *, extra: Optional[Mapping[str, Any]] = None, timeout: Optional[float] = None, **kwargs
    ) -> Mapping[str, SensorReading]:
        return await asyncio.to_thread(self._h().readings)

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs
    ) -> Mapping[str, ValueTypes]:
        return await asyncio.to_thread(do_command, self._h(), dict(command))
