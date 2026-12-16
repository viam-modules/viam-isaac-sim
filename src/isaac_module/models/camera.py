"""viam-labs:isaac-sim:camera - a simulated RGB camera.

Attributes:
  world (string, required)        - name of the viam-labs:isaac-sim:world component
  prim_path (string)              - existing camera prim to attach to, or
                                    where to create one (default /World/<name>)
  width / height (int)            - resolution, default 640x480
  position ([x,y,z] meters)       - legacy placement when no standard frame is set
  target ([x,y,z] meters)         - aim the camera at this point (easiest way
                                    to make a scene-monitor camera)
  orientation_rpy_deg ([r,p,y])   - legacy orientation when no frame is set
  fov_deg (float)                 - horizontal field of view; newly created
                                    cameras default to 70 (the usd default
                                    lens is a ~24 degree telephoto)
  near_clip_m (float)             - near clipping distance, default 0.01 m
  parent_prim (string)            - create the camera as a child of this prim
                                    so it moves with it, e.g. an arm's wrist
                                    link for an end-effector camera
  local_position / local_orientation_rpy_deg
                                  - legacy pose relative to parent_prim
  parent_prim_rpy_deg ([r,p,y])   - with parent_prim and a frame: orientation of
                                    the frame's parent within parent_prim, when
                                    they differ (e.g. an arm's end frame vs its
                                    USD flange link), so the camera lands where
                                    the frame system thinks it is
  depth (bool)                    - also serve depth (image/vnd.viam.dep) and
                                    point clouds; restart to change. get_images
                                    sources are then "color" and "depth"
                                    (else a single source named after the
                                    component)
  max_depth_m (float)             - drop depth beyond this many meters
  depth_first (bool)              - with depth: return "depth" before "color",
                                    for consumers that decode only the first
                                    image (e.g. obstacles-depth), like a
                                    RealSense with depth listed first
  standard frame                  - preferred placement; conflicting legacy
                                    pose attributes are rejected

Frame-derived pose, target, fov_deg, near_clip_m, width, and height changes
apply live between episodes. prim_path and parent_prim changes require a module
restart.

DoCommand set_view / get_view / reset_view move, aim and re-lens the camera
without a config write; the next reconfigure applies the config's view again.
"""

import asyncio
import threading
from io import BytesIO
from typing import Any, Callable, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple

from google.protobuf.timestamp_pb2 import Timestamp
from typing_extensions import Self
from viam.components.camera import Camera
from viam.media.video import CameraMimeType, NamedImage, ViamImage
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResponseMetadata, ResourceName
from viam.proto.component.camera import GetPropertiesResponse, IntrinsicParameters
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.logging import getLogger
from viam.utils import ValueTypes, dict_to_struct

from .. import FAMILY, NAMESPACE
from ..pointcloud import encode_depth, optical_to_axes, to_pcd, unproject
from ..sim_manager import CameraHandle, SimManager, camera_axes
from .utils import (
    apply_camera_frame_to_attrs,
    camera_frame_orientation,
    finite_number,
    frame_from_json,
    frame_to_json,
    get_attrs,
    validate_sim_component,
)

LOGGER = getLogger("viam-isaac-sim.camera")

_VIEW_FIELDS = ("frame", "target", "fov_deg", "near_clip_m")


class IsaacCamera(Camera, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "camera")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._handle: Optional[CameraHandle] = None
        self._attrs: Dict[str, Any] = {}
        self._depth = False
        self._max_depth_m: Optional[float] = None
        self._depth_first = False
        # The last config from reconfigure, its sim attributes, and the config
        # (possibly a set_view override) whose view is applied.
        self._config: Optional[ComponentConfig] = None
        self._config_attrs: Dict[str, Any] = {}
        self._view: Optional[ComponentConfig] = None
        # View requests are numbered; _requested is the newest one, which the
        # next apply sends to the sim, so queued requests collapse into it.
        self._state_lock = threading.Lock()
        self._apply_lock = threading.Lock()
        self._seq = 0
        self._requested: Optional[ComponentConfig] = None
        self._requested_seq = 0
        self._applied_seq = 0
        self._failure: Optional[Tuple[int, Exception]] = None

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        cam = cls(config.name)
        cam.reconfigure(config, dependencies)
        return cam

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        attrs = get_attrs(config)
        if config.HasField("frame"):
            parented = bool(attrs.get("parent_prim")) and config.frame.parent != "world"
            position_key = "local_position" if parented else "position"
            if attrs.get(position_key) is not None:
                raise ValueError(
                    f"{config.name}: attributes.{position_key} conflicts with "
                    "frame.translation; use the standard frame"
                )
            orientation_keys = (
                ("local_orientation_wxyz", "local_orientation_rpy_deg")
                if parented
                else ("orientation_wxyz", "orientation_rpy_deg")
            )
            has_orientation = (
                config.frame.orientation.WhichOneof("type") is not None
                if parented
                else camera_frame_orientation(config) is not None
            )
            if has_orientation:
                conflicting = [key for key in orientation_keys if attrs.get(key) is not None]
                if conflicting:
                    raise ValueError(
                        f"{config.name}: attributes.{conflicting[0]} conflicts with "
                        "frame.orientation; use the standard frame"
                    )
                if attrs.get("target") is not None:
                    raise ValueError(
                        f"{config.name}: attributes.target conflicts with "
                        "frame.orientation; choose one orientation source"
                    )
        if attrs.get("parent_prim") and attrs.get("target") is not None:
            raise ValueError(
                f"{config.name}: attributes.target is unsupported with parent_prim"
            )
        max_depth = attrs.get("max_depth_m")
        if max_depth is not None:
            if not attrs.get("depth"):
                raise ValueError(f'{config.name}: max_depth_m needs "depth": true')
            if float(max_depth) <= 0:
                raise ValueError(f"{config.name}: max_depth_m must be > 0")
        if attrs.get("depth_first") and not attrs.get("depth"):
            raise ValueError(f'{config.name}: depth_first needs "depth": true')
        # cameras can always be created fresh, no asset/usd required
        return validate_sim_component(config, needs_source=False)

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        with self._apply_lock:
            had_override = self._view is not None and self._differs_from_config()
            self._apply(config)
            with self._state_lock:
                self._config = config
                self._config_attrs = self._attrs
                # a set_view still waiting for the sim is dropped: the
                # config's view replaces it
                self._requested = config
                self._requested_seq = self._applied_seq = self._seq
                self._failure = None
            self._report_override(False)
            if had_override:
                LOGGER.info("%s: the config's view replaced the live view", self.name)

    def _apply(self, config: ComponentConfig) -> None:
        attrs = apply_camera_frame_to_attrs(config, get_attrs(config))
        # viam-side only: never sent to the sim, so it changes even mid-episode
        max_depth = attrs.pop("max_depth_m", None)
        depth_first = bool(attrs.pop("depth_first", False))
        # create_camera may raise (restart required); only commit state after it
        self._handle = SimManager.get().create_camera(self.name, attrs)
        SimManager.get().attached(self, config, dependencies)
        self._max_depth_m = float(max_depth) if max_depth is not None else None
        self._depth = bool(attrs.get("depth", False))
        self._depth_first = depth_first
        self._attrs = attrs
        self._view = config

    def _differs_from_config(self) -> bool:
        return self._attrs != self._config_attrs

    def _report_override(self, differs: bool) -> None:
        SimManager.get().note_camera_view(self.name, differs)

    def _view_result(self) -> Dict[str, ValueTypes]:
        view = self._view
        assert view is not None
        attrs = get_attrs(view)
        return {
            "frame": frame_to_json(view.frame) if view.HasField("frame") else None,
            "target": attrs.get("target"),
            "fov_deg": attrs.get("fov_deg"),
            "near_clip_m": attrs.get("near_clip_m"),
            "differs_from_config": self._differs_from_config(),
        }

    def _merged_view(
        self, base: ComponentConfig, request: Mapping[str, Any]
    ) -> ComponentConfig:
        """base with the fields of a set_view request laid over it."""
        assert self._config is not None
        merged = ComponentConfig()
        merged.CopyFrom(base)
        if "frame" in request:
            parent = (
                self._config.frame.parent if self._config.HasField("frame") else "world"
            )
            frame = frame_from_json(request["frame"], default_parent=parent)
            if frame.parent != parent:
                raise ValueError(
                    f"{self.name}: set_view frame.parent {frame.parent!r} differs from "
                    f"the configured {parent!r}; the parent changes only with the config"
                )
            merged.frame.CopyFrom(frame)
        attrs = get_attrs(merged)
        if "target" in request:
            target = request["target"]
            if target is None:
                attrs.pop("target", None)
            else:
                if not isinstance(target, (list, tuple)) or len(target) != 3:
                    raise ValueError(f"{self.name}: target must be [x, y, z] in meters")
                attrs["target"] = [finite_number(v, "target") for v in target]
        if "fov_deg" in request:
            fov = finite_number(request["fov_deg"], "fov_deg")
            if not 0.0 < fov < 180.0:
                raise ValueError(f"{self.name}: fov_deg must be between 0 and 180")
            attrs["fov_deg"] = fov
        if "near_clip_m" in request:
            near = finite_number(request["near_clip_m"], "near_clip_m")
            if near <= 0.0:
                raise ValueError(f"{self.name}: near_clip_m must be positive")
            attrs["near_clip_m"] = near
        merged.attributes.CopyFrom(dict_to_struct(attrs))
        return merged

    def _request_view(
        self, build: Callable[[ComponentConfig], ComponentConfig]
    ) -> Dict[str, ValueTypes]:
        """Off the event loop: apply the view that build makes from the newest
        requested one. Requests that arrive while an apply waits for the sim
        thread collapse into one apply of the newest, so the sim never works
        through a backlog of stale views."""
        with self._state_lock:
            assert self._requested is not None
            view = build(self._requested)
            self._seq += 1
            seq = self._seq
            self._requested, self._requested_seq = view, seq
        with self._apply_lock:
            with self._state_lock:
                due = self._requested_seq > self._applied_seq
                newest_seq, newest = self._requested_seq, self._requested
            if due:
                had_override = self._differs_from_config()
                try:
                    self._apply(newest)
                except Exception as e:
                    with self._state_lock:
                        self._applied_seq = newest_seq
                        self._failure = (newest_seq, e)
                        if self._requested_seq == newest_seq:
                            self._requested = self._view
                    raise
                with self._state_lock:
                    self._applied_seq = newest_seq
                    self._failure = None
                differs = self._differs_from_config()
                if differs != had_override:
                    self._report_override(differs)
                    LOGGER.info(
                        "%s: %s",
                        self.name,
                        "a live view that differs from the config is in effect"
                        if differs
                        else "the config's view is in effect again",
                    )
            elif self._failure is not None and self._failure[0] >= seq:
                # a newer request that included this one failed
                raise RuntimeError(f"{self.name}: {self._failure[1]}")
            return self._view_result()

    def _set_view(self, command: Mapping[str, Any]) -> Dict[str, ValueTypes]:
        request = {key: value for key, value in command.items() if key != "command"}
        unknown = set(request) - set(_VIEW_FIELDS)
        if unknown:
            raise ValueError(
                f"{self.name}: set_view has unknown fields {sorted(unknown)}; "
                f"it takes {list(_VIEW_FIELDS)}"
            )

        def build(base: ComponentConfig) -> ComponentConfig:
            merged = self._merged_view(base, request)
            IsaacCamera.validate_config(merged)
            return merged

        return self._request_view(build)

    def _reset_view(self) -> Dict[str, ValueTypes]:
        assert self._config is not None
        config = self._config
        return self._request_view(lambda _: config)

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        cmd = str(command.get("command", ""))
        if cmd == "get_view":
            return self._view_result()
        # the apply waits for the sim thread, so keep it off the event loop
        if cmd == "set_view":
            return await asyncio.to_thread(self._set_view, command)
        if cmd == "reset_view":
            return await asyncio.to_thread(self._reset_view)
        raise ValueError(
            f"{self.name}: unknown command {cmd!r}; have set_view, get_view, reset_view"
        )

    def _h(self) -> CameraHandle:
        if self._handle is None:
            raise RuntimeError(f"camera {self.name} is not attached to the sim")
        return self._handle

    @staticmethod
    def _encode_rgb(arr, mime_type: str = "") -> ViamImage:
        from PIL import Image

        img = Image.fromarray(arr, mode="RGB")
        buf = BytesIO()
        if mime_type == CameraMimeType.PNG:
            img.save(buf, format="PNG")
            return ViamImage(buf.getvalue(), CameraMimeType.PNG)
        img.save(buf, format="JPEG", quality=90)
        return ViamImage(buf.getvalue(), CameraMimeType.JPEG)

    async def get_image(self, mime_type: str = "", **kwargs) -> ViamImage:
        return await asyncio.to_thread(
            lambda: self._encode_rgb(self._h().get_rgb(), mime_type)
        )

    def _named_images(self, names: Optional[Sequence[str]] = None) -> List[NamedImage]:
        # depth on: "color"/"depth" (RealSense convention, what
        # detections-to-segments expects); off: the component name.
        color_name = "color" if self._depth else self.name
        want = set(names or [color_name, "depth"])
        want_color = color_name in want
        want_depth = self._depth and "depth" in want
        h = self._h()
        rgb, depth = h.get_rgbd() if want_depth else (h.get_rgb(), None)
        out = []
        if want_color:
            color = self._encode_rgb(rgb)
            out.append(NamedImage(color_name, color.data, color.mime_type))
        if want_depth:
            out.insert(
                0 if self._depth_first else len(out),
                NamedImage(
                    "depth",
                    encode_depth(depth, self._max_depth_m),
                    CameraMimeType.VIAM_RAW_DEPTH,
                ),
            )
        return out

    async def get_images(
        self, *, filter_source_names: Optional[Sequence[str]] = None, **kwargs
    ) -> Tuple[List[NamedImage], ResponseMetadata]:
        images = await asyncio.to_thread(self._named_images, filter_source_names)
        # rdk's collector stores captured_at as time_received, so an unset value lands as the
        # epoch; stamped after the read because the render precedes the request.
        captured_at = Timestamp()
        captured_at.GetCurrentTime()
        return images, ResponseMetadata(captured_at=captured_at)

    def _point_cloud(self) -> bytes:
        handle = self._h()
        rgb, depth = handle.get_rgbd()
        points, colors = unproject(depth, handle.intrinsics(), rgb, self._max_depth_m)
        return to_pcd(optical_to_axes(points, camera_axes(self._attrs)), colors)

    async def get_point_cloud(self, **kwargs) -> Tuple[bytes, str]:
        if not self._depth:
            raise NotImplementedError(f'{self.name}: point clouds need "depth": true')
        return await asyncio.to_thread(self._point_cloud), CameraMimeType.PCD

    async def get_geometries(self, **kwargs):
        # cameras occupy no space; needed so the motion service can build a
        # world state when this camera has a frame
        return []

    async def get_properties(self, **kwargs) -> GetPropertiesResponse:
        fx, fy, cx, cy = await asyncio.to_thread(self._h().intrinsics)
        return GetPropertiesResponse(
            supports_pcd=self._depth,
            intrinsic_parameters=IntrinsicParameters(
                width_px=int(self._attrs.get("width", 640)),
                height_px=int(self._attrs.get("height", 480)),
                focal_x_px=fx,
                focal_y_px=fy,
                center_x_px=cx,
                center_y_px=cy,
            ),
        )
