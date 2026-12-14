"""viam-labs:isaac-sim:photo_eye - a through-beam photo-eye, served as a sensor:
one PhysX ray per physics step, so it counts every parcel that passes. Same
attributes and readings as the MuJoCo module's photo_eye.

Attributes:
  world (string, required) - name of the viam-labs:isaac-sim:world component
  range_m (float, 2)       - beam length
  mock_blocked (bool)      - mock mode only: the beam starts blocked (not counted)

Place it with the standard frame: the beam starts at the frame origin and runs
along its +X. frame.parent is "world" (or none) or a component that stands for
a prim: a base, or a component naming a world prop (`prop`) or a `prim_path`
(an `obstacle` component names neither, so it cannot be a parent).
The eye never sees that parent's prim subtree (nor, for a base or articulated
parent, the rest of its robot); a world-framed eye excludes nothing.

GetReadings: {"blocked", "distance_m" (to the hit, or range_m), "count" (times
the beam became blocked since configure or reset)}. DoCommand
{"command": "reset"} zeroes count; a world reset does too.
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
from ..photo_eye import PhotoEyeHandle, PhotoEyeSpec
from ..sim_manager import ArmHandle, SimManager
from .utils import (
    apply_range_sensor_frame_to_attrs,
    frame_parent,
    frame_pose,
    get_attrs,
    validate_sim_component,
)

WORLD_PRIM = "/World"


class IsaacPhotoEye(Sensor, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "photo_eye")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[PhotoEyeHandle] = None

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        eye = cls(config.name)
        eye.reconfigure(config, dependencies)
        return eye

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        try:
            PhotoEyeSpec.from_attrs({**get_attrs(config), "parent_prim": WORLD_PRIM})
        except ValueError as e:
            raise ValueError(f"{config.name}: {e}") from None
        required, optional = validate_sim_component(config, needs_source=False)
        parent = frame_parent(config)
        if parent is not None and parent not in required:
            required = [*required, parent]  # build after the component it rides on
        return required, optional

    @staticmethod
    def beam_attrs(config: ComponentConfig, manager: Any) -> dict[str, Any]:
        """Mount the beam: on the frame parent's prim (excluded from the beam),
        or on the world with nothing excluded."""
        attrs = get_attrs(config)
        attrs.pop("parent_prim", None)
        attrs.pop("parent_prim_rpy_deg", None)
        attrs.pop("exclude_mount", None)  # decided by the frame parent, not configurable
        # the frame places the beam; these would override it and make the beam
        # and the Viam frame disagree
        for key in ("local_position", "local_orientation_wxyz", "local_orientation_rpy_deg"):
            attrs.pop(key, None)
        if frame_parent(config) is None:
            position, quat = frame_pose(config)
            attrs["parent_prim"] = WORLD_PRIM
            attrs["exclude_mount"] = False
            if position is not None:
                attrs["local_position"] = list(position)
            if quat is not None:
                attrs["local_orientation_wxyz"] = list(quat)
            return attrs
        parent = frame_parent(config)
        entry = manager._handles.get(parent)
        if entry is not None and isinstance(entry[1], ArmHandle):
            raise ValueError(
                f'{config.name}: frame parent "{parent}" is an arm; the eye would '
                "mount on the arm's root prim while Viam places the frame on its end "
                'effector. Use frame.parent "world", a prop component '
                "(with `prop` or `prim_path`), or a base"
            )
        try:
            return apply_range_sensor_frame_to_attrs(
                config, attrs, manager.base_mount_prim, manager.component_prim
            )
        except ValueError as e:
            if "no moving body" in str(e):
                # base_mount_prim suggests parent_prim, which a photo eye discards
                raise ValueError(
                    f'{config.name}: base "{parent}" has no asset or chassis_link, so '
                    "there is no moving body to mount on (its root prim does not "
                    'move): set "chassis_link" on the base'
                ) from None
            if "is not a configured base" not in str(e):
                raise
            raise ValueError(
                f'{config.name}: frame parent "{parent}" is not a prim the eye can '
                'mount on. Set frame.parent to "world", to a prop component '
                "that names its prim with `prop` or `prim_path`, or to a base"
            ) from None

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        manager = SimManager.get()
        try:
            attrs = self.beam_attrs(config, manager)
            PhotoEyeSpec.from_attrs(attrs)
        except ValueError as e:
            msg = str(e)
            raise ValueError(msg if msg.startswith(f"{config.name}:") else f"{config.name}: {msg}") from None
        self._handle = manager.create_photo_eye(self.name, attrs)
        SimManager.get().attached(self, config, dependencies)

    def _h(self) -> PhotoEyeHandle:
        if self._handle is None:
            raise RuntimeError(f"photo eye {self.name} is not attached to the sim")
        return self._handle

    async def get_readings(
        self, *, extra: Optional[Mapping[str, Any]] = None, timeout: Optional[float] = None, **kwargs
    ) -> Mapping[str, SensorReading]:
        # readings() waits on the sim thread; keep the module's event loop free meanwhile
        return await asyncio.to_thread(self._h().readings)

    async def do_command(
        self, command: Mapping[str, ValueTypes], *, timeout: Optional[float] = None, **kwargs
    ) -> Mapping[str, ValueTypes]:
        if command.get("command") == "reset":
            self._h().reset_count()
            return {"count": 0}
        raise ValueError(f"unknown command: {command}")

    async def get_geometries(self, **kwargs):
        return []

    async def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is not None:
            await asyncio.to_thread(handle.close)
        SimManager.get().remove_handle(self.name)
