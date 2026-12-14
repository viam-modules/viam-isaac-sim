"""viam-labs:isaac-sim:scale - a platform scale, served as a sensor (the same
contract as the viam-labs:mujoco-sim:scale model).

Attributes:
  world (string, required)     - name of the viam-labs:isaac-sim:world component
  size_m ([x, y, z], required) - the platform box, meters
  color ([r, g, b])            - 0 to 1, default [0.6, 0.6, 0.62]
  mock_weight_kg (float)       - the weight a mock-mode scale reads, default 0

Place it with the standard frame, parent "world": the frame is the centre of
the platform's top face and the platform is a box of size_m below it. The scale
weighs the normal contact force from the dynamic props on its platform,
filtered with a 0.1 s time constant.

Readings: weight_kg (minus the tare), stable (the filtered weight moved less
than 5 g over the last 0.3 s). DoCommand {"command": "tare"} sets the tare to
the current weight and returns {"tare_kg"}; a world reset restarts the filter
and keeps the tare. RDK never asks a sensor for its shape: give the frame a
geometry box for the planner (the module logs the one to paste); the world
state store shows the platform in the 3D scene.

The scale weighs the world's dynamic (non-fixed) props, not every contact as
the MuJoCo model does. Adding a scale (or changing its size or frame)
re-authors the platform and rebuilds the physics view with a world reset, which
puts every prop back at its spawn pose; a color change applies on restart. The platform prim stays in the stage when the scale is closed.
"""

import asyncio
import json
from typing import ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.sensor import Sensor
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Geometry, Pose, RectangularPrism, ResourceName, Vector3
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import SensorReading, ValueTypes

from .. import FAMILY, NAMESPACE
from ..scale import ScaleHandle, ScaleSpec
from ..sim_manager import SimManager
from .utils import LOGGER, apply_frame_to_attrs, get_attrs, validate_sim_component


class IsaacScale(Sensor, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "scale")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[ScaleHandle] = None

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        scale = cls(config.name)
        scale.reconfigure(config, dependencies)
        return scale

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        if not config.HasField("frame"):
            raise ValueError(
                f'{config.name}: set a frame with parent "world": the centre of '
                "the platform's top face"
            )
        if config.frame.parent != "world":
            raise ValueError(
                f'{config.name}: frame.parent must be "world", not '
                f"{config.frame.parent!r}"
            )
        ScaleSpec.from_attrs(get_attrs(config), config.name)
        return validate_sim_component(config, needs_source=False)

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        attrs = apply_frame_to_attrs(config, get_attrs(config))
        spec = ScaleSpec.from_attrs(attrs, config.name)
        if not config.frame.HasField("geometry"):
            LOGGER.info(
                "%s: viam-server never asks a sensor for its shape, so the "
                "motion planner can't see the scale. Paste this into its "
                '"frame": "geometry": %s',
                config.name,
                json.dumps(spec.geometry_mm()),
            )
        self._handle = SimManager.get().create_scale(self.name, attrs)
        SimManager.get().attached(self, config, dependencies)

    async def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            await asyncio.to_thread(SimManager.get().remove_scale, self.name, handle)

    def _h(self) -> ScaleHandle:
        if self._handle is None:
            raise RuntimeError(f"scale {self.name} is not attached to the sim")
        return self._handle

    async def get_readings(self, **kwargs) -> Mapping[str, SensorReading]:
        return await asyncio.to_thread(self._h().readings)

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs
    ) -> Mapping[str, ValueTypes]:
        if command.get("command") == "tare":
            return {"tare_kg": await asyncio.to_thread(self._h().tare)}
        raise ValueError(f"unknown command: {dict(command)}")

    async def get_geometries(self, **kwargs) -> list[Geometry]:
        """The platform box in the scale's frame, centred half its height
        below the frame."""
        x, y, z = (v * 1000.0 for v in self._h().size)
        return [
            Geometry(
                center=Pose(z=-z / 2, o_z=1),
                box=RectangularPrism(dims_mm=Vector3(x=x, y=y, z=z)),
                label=f"{self.name}-platform",
            )
        ]
