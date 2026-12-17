"""viam-labs:isaac-sim:world - the generic component that owns the simulator.

Configure exactly one of these per machine. All other isaac-sim components
name it in their "world" attribute; their validate_config returns it as an
implicit dependency so viam-server boots the world first.

Attributes:
  mock (bool, default false)        - run without isaac sim (for dev/testing)
  headless (bool, default true)     - run kit without a local GUI window
  livestream (bool, default true)   - enable WebRTC livestreaming (view with
                                      the Isaac Sim WebRTC Streaming Client)
  dome_light (bool, default false)  - add a neutral dome light to the stage
  livestream_public_ip (string)     - IP advertised to streaming clients;
                                      auto-detected if unset
  livestream_width / _height (int)  - streamed resolution, default 1280x720
  usd_stage (string)                - USD file/omniverse URL to open; if unset
                                      an empty stage with a ground plane is used
  isaac_default_environment (bool)  - default true. When false, skip Isaac's
                                      default environment (which bundles a
                                      floor collider AND the scene lighting)
                                      and instead add a plain DistantLight +
                                      DomeLight. Use this when the arm needs
                                      to reach negative z; the default floor
                                      otherwise pins it
  physics_dt (float)                - physics step size, default 1/60
  rendering_dt (float)              - render period; must be an integer
                                      multiple of physics_dt. Defaults to one
                                      render per capture sample
                                      (1/capture_rate_hz) when that is a whole
                                      number of physics steps, else physics_dt
  real_time (bool)                  - hold simulator time to wall time so it
                                      never runs faster than real time
                                      (default false: step as fast as the
                                      GPU allows). Clients that integrate
                                      over the wall clock, such as odometry
                                      and SLAM, need the sim at 1x
  capture_rate_hz (float)           - episode capture rate, default 15
  capture_after_render (bool)       - sample episodes after each rendered
                                      frame with synchronous rendering, so
                                      images match joint state (default false)
  boot_timeout_sec (float)          - how long to wait for kit to boot
  kit_log_level (string)            - kit console verbosity, default "warning"
  render_quality (string)           - "default" (unchanged images) or
                                      "performance" (cheaper RTX lighting;
                                      changes camera images)
  kit_settings (object)             - carb settings set at boot, e.g.
                                      {"/rtx/reflections/enabled": false}.
                                      Keys are carb paths starting with
                                      "/", segments using letters, digits,
                                      _ . or -; string values can't contain
                                      spaces or =. Overrides render_quality
  camera_idle_sec (float)           - pause a camera's rendering after this
                                      many seconds unread; 0 (default) is
                                      off, otherwise >= 0.5. The first read
                                      after a pause waits for a fresh frame
  props (list)                      - objects spawned into the scene at boot:
                                      {"name", "type": "cube"|"usd",
                                       "position": [x,y,z] meters,
                                       "size" (m), "scale" [sx,sy,sz],
                                       "color" [r,g,b] 0-1, "fixed" (bool),
                                       "visual_material": "wood"|"brushed_metal",
                                       "usd_path" (for type usd),
                                       "mass" (kg, dynamic props),
                                       "ccd": true|false|"speculative"|"swept"
                                       (continuous collision detection, off by
                                       default; set it on props that fall onto
                                       a mesh obstacle, which has no
                                       thickness; see the README),
                                       "buoyancy": true | {...} (the prop floats
                                       on the world's water; see
                                       bodies.BuoyancySpec for the block),
                                       "world_state" (bool) and "collider":
                                       see the world state store below}
  water (object)                    - a flat water surface for floating props:
                                      {"level_m": 0, "size_m": 400,
                                      "depth_m": 10, "color": [r,g,b],
                                      "roughness": 0.6 (0 mirror .. 1 matte)}. Replaces
                                      the default ground plane with a visual
                                      surface (no collision) and a seabed
                                      collider depth_m below it
  lighting (object)                 - lights, set as in viam-labs:mujoco-sim:
                                      {"lights": [{"type": "directional"|
                                      "spot"|"point", "position": [x,y,z] m,
                                      "direction": [x,y,z], "color": [r,g,b]
                                      0-1 (also brightness), "shadows": bool,
                                      "cutoff_deg": spot half-angle}],
                                      "keep_default_light": bool}. lights
                                      replaces the default lights unless
                                      keep_default_light. Applies without a
                                      restart. See isaac_module.lighting
  world_state_store (string)        - name of a world state store service to
                                      publish props to, default
                                      "world_state_store" (the name rdk gives
                                      an unnamed one). Without that service in
                                      the machine config nothing is published;
                                      "" turns publishing off
  world_state_sync_hz (float)       - how often prop poses are sent, default 5
  world_state_render (string)       - "colliders" (default): each prop is a
                                      box, sphere or capsule. "both": usd props
                                      also publish their mesh. "models": as
                                      "both", with the primitive hidden

World state store: props and add_usd prims are not in the frame system. When
the machine has a world state store, the world keeps one transform per prop in
it, named after the prop, in the "world" frame, following the prop as it
moves. Set "world_state": false on a prop to leave it out (the default for
"from_toggler" props, which mirror frame system geometry). A cube prop is
published as its box. A usd prop is published as a box around its bounds, or
as its "collider", in meters:
  {"type": "box", "size": [x, y, z]} | {"type": "sphere", "radius": r} |
  {"type": "capsule", "radius": r, "length": l}, each with an optional
  "center": [x, y, z] offset from the prop's origin.
With world_state_render "both" or "models", a usd prop publishes its mesh too.

DoCommand:
  {"command": "status"} | {"command": "play"} | {"command": "pause"} |
  {"command": "reset"} |
  {"command": "stream_joint_and_gripper", "arm": "arm", "gripper": "gripper",
   "actions": [{"joint_deltas": [0.01, 0, 0, 0, 0, 0, 0], "percent_open": 0.5}]} |
  {"command": "park_props", "props": ["pick_block"]} |
  {"command": "get_prop_pose", "prop": "pick_block"} |
  {"command": "set_prop_pose", "prop": "pick_block", "position": [x, y, z],
   "orientation_wxyz": [w, x, y, z]} |
  {"command": "start_episode", "output_dir": "runs/demo/episodes",
   "cosmos_output_dir": "runs/demo/cosmos", "episode_id": "000042",
   "seed": 42, "task": "Pick up the block", "arm": "pick-arm",
   "fixed_camera": "scene-cam", "fixed_camera_2": "third-cam",
   "wrist_camera": "wrist-cam",
   "target": {"prop_name": "pick_block", "position_m": [x,y,z],
              "rotation_wxyz": [w,x,y,z]},
   "nudge": {"amplitude_deg": 5, "interval_s": 1.2, "duration_s": 0.6}} |
  {"command": "mark_episode_stage", "task": "Lower the gripper"} |
  {"command": "stop_episode", "outcome": "success",
   "upload": {"dataset_id": "...", "tags": ["..."], "app_url": "..."}} |
  {"command": "upload_episode", "path": "runs/demo/episodes/000042",
   "upload": {"dataset_id": "...", "tags": ["..."],
              "cosmos_path": "runs/demo/cosmoswriter/000042"}} |
  {"command": "add_usd", "usd_path": "...", "prim_path": "/World/thing",
   "position": [x, y, z], "world_state": true, "collider": {...}}

stream_joint_and_gripper applies up to fifteen paired actions at 15 Hz of
simulation time and returns each target and its next-tick readback. Each
action sets either joint_deltas (relative to measured joints, radians or
metres) or joint_positions (absolute native joint targets); percent_open is 0
closed to 1 open, based on actuator position, not pad spacing. This is
direct control, not motion planning; do not command the same arm or gripper
concurrently. A cancelled stream stops submitting targets but leaves the last
one in effect.
"""

import asyncio
import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, Self

from google.protobuf import json_format
from viam.components.generic import Generic
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.services.worldstatestore import WorldStateStore
from viam.utils import ValueTypes, struct_to_dict

from .. import FAMILY, NAMESPACE
from ..dataset_upload import UploadRequest, upload_episode
from ..episode_schema import MINIMUM_STAGE_FRAMES
from ..nudge import NudgeConfig
from ..lighting import parse_lighting
from ..sim_manager import (
    RENDER_QUALITY_PRESETS,
    SimConfig,
    SimManager,
    normalised_prop,
    validate_kit_settings,
    validate_rendering_dt,
)
from ..world_state import (
    DEFAULT_STORE_NAME,
    DEFAULT_SYNC_HZ,
    RENDER_MODES,
    WorldStateSync,
)

LOGGER = getLogger("viam-isaac-sim.world")


def _props_with_nulls(config: ComponentConfig, attrs: dict[str, Any]) -> list[dict[str, Any]]:
    """The props list with JSON nulls kept as None: struct_to_dict turns a null
    into 0, which would make `"size": null` a zero-size cube instead of the
    default, and `"mass": null` or `"ccd": null` a refusal."""
    field = config.attributes.fields.get("props")
    if field is None or field.WhichOneof("kind") != "list_value":
        return [dict(p) for p in attrs.get("props", [])]
    return [normalised_prop(p) for p in json_format.MessageToDict(field)]


@dataclass(frozen=True)
class _SyncSettings:
    """What a world state sync was started with."""

    store: WorldStateStore
    hz: float
    render: str

    def same_as(self, other: "_SyncSettings | None") -> bool:
        # the store by identity: a rebuilt one is a new client, even if it
        # compares or hashes like the old
        return (
            other is not None
            and self.store is other.store
            and self.hz == other.hz
            and self.render == other.render
        )


class IsaacWorld(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "world")

    _world_state: WorldStateSync | None = None
    # what the running sync was started with
    _world_state_settings: _SyncSettings | None = None
    # the newest link in a chain of sync changeovers, each waiting on the last
    _world_state_swap: asyncio.Task | None = None

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        w = cls(config.name)
        w.reconfigure(config, dependencies)
        return w

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        for key in (
            "physics_dt",
            "rendering_dt",
            "capture_rate_hz",
            "boot_timeout_sec",
            "livestream_width",
            "livestream_height",
            "world_state_sync_hz",
        ):
            if key in attrs:
                value = float(attrs[key])
                if not math.isfinite(value) or value <= 0.0:
                    raise ValueError(f"{key} must be finite and positive")
        if "rendering_dt" in attrs:
            validate_rendering_dt(
                float(attrs.get("physics_dt", 1.0 / 60.0)),
                float(attrs["rendering_dt"]),
            )
        water = attrs.get("water")
        if water is not None:
            if not isinstance(water, dict):
                raise ValueError("water must be an object: {level_m, size_m, depth_m, color}")
            for key in ("size_m", "depth_m"):
                if key in water and float(water[key]) <= 0.0:
                    raise ValueError(f"water.{key} must be positive")
            if "level_m" in water and not math.isfinite(float(water["level_m"])):
                raise ValueError("water.level_m must be finite")
            if "roughness" in water and not 0.0 <= float(water["roughness"]) <= 1.0:
                raise ValueError("water.roughness must be between 0 and 1")
        quality = attrs.get("render_quality", "default")
        if not isinstance(quality, str) or quality not in RENDER_QUALITY_PRESETS:
            raise ValueError(
                f"render_quality must be one of {sorted(RENDER_QUALITY_PRESETS)}"
            )
        if "camera_idle_sec" in attrs:
            idle = float(attrs["camera_idle_sec"])
            if not math.isfinite(idle) or (idle != 0.0 and idle < 0.5):
                raise ValueError("camera_idle_sec must be 0 (off) or >= 0.5")
        if "kit_settings" in attrs:
            validate_kit_settings(attrs["kit_settings"])
        parse_lighting(attrs.get("lighting"))
        if attrs.get("world_state_render", "colliders") not in RENDER_MODES:
            raise ValueError(f"world_state_render must be one of {list(RENDER_MODES)}")
        store = attrs.get("world_state_store", DEFAULT_STORE_NAME)
        if not isinstance(store, str):
            raise ValueError(
                'world_state_store must be the name of a service, or "" to '
                "publish nothing"
            )
        # optional: the world runs the same without a store in the config
        return [], [store] if store else []

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        attrs = struct_to_dict(config.attributes)
        cfg = SimConfig(
            mock=bool(attrs.get("mock", False)),
            headless=bool(attrs.get("headless", True)),
            livestream=bool(attrs.get("livestream", True)),
            dome_light=bool(attrs.get("dome_light", False)),
            usd_stage=attrs.get("usd_stage") or None,
            physics_dt=float(attrs.get("physics_dt", 1.0 / 60.0)),
            rendering_dt=(
                float(attrs["rendering_dt"])
                if attrs.get("rendering_dt") is not None
                else None
            ),
            capture_rate_hz=float(attrs.get("capture_rate_hz", 15.0)),
            capture_after_render=bool(attrs.get("capture_after_render", False)),
            real_time=bool(attrs.get("real_time", False)),
            boot_timeout=float(attrs.get("boot_timeout_sec", 300.0)),
            kit_log_level=str(attrs.get("kit_log_level", "warning")),
            kit_settings=dict(attrs.get("kit_settings") or {}),
            render_quality=str(attrs.get("render_quality", "default")),
            camera_idle_sec=float(attrs.get("camera_idle_sec", 0.0)),
            livestream_public_ip=str(attrs.get("livestream_public_ip", "")),
            livestream_width=int(attrs.get("livestream_width", 1280)),
            livestream_height=int(attrs.get("livestream_height", 720)),
            props=_props_with_nulls(config, attrs),
            isaac_default_environment=bool(attrs.get("isaac_default_environment", True)),
            water=dict(attrs["water"]) if attrs.get("water") is not None else None,
        )
        sim = SimManager.get()
        sim.ensure_booted(cfg)
        # lights, unlike the rest of the world config, apply without a restart
        sim.apply_lighting(parse_lighting(attrs.get("lighting")))
        self._sync_world_state(attrs, dependencies, sim)

    def _sync_world_state(
        self,
        attrs: Mapping[str, ValueTypes],
        dependencies: Mapping[ResourceName, ResourceBase],
        sim: SimManager,
    ) -> None:
        """Start the background task that keeps publishing props to the
        configured world state store, if the machine has it. Called on every
        reconfigure, so the store can come and go; a changed setting replaces
        the running task."""
        # "" turns publishing off: no resource has that name
        store_name = str(attrs.get("world_state_store", DEFAULT_STORE_NAME))
        store = next(
            (
                resource
                for name, resource in dependencies.items()
                if isinstance(resource, WorldStateStore) and name.name == store_name
            ),
            None,
        )
        hz = float(attrs.get("world_state_sync_hz", DEFAULT_SYNC_HZ))
        render = str(attrs.get("world_state_render", "colliders"))
        settings = _SyncSettings(store, hz, render) if store is not None else None
        current = self._world_state_settings
        unchanged = (
            settings.same_as(current) if settings is not None else current is None
        )
        if unchanged:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if store is not None:
                LOGGER.warning("no event loop; not syncing props to %r", store_name)
            return
        previous, self._world_state = self._world_state, None
        self._world_state_settings = settings
        replacement: WorldStateSync | None = None
        if store is not None:
            include_meshes = render != "colliders"
            replacement = self._world_state = WorldStateSync(
                store,
                lambda: sim.world_state_obstacles(include_meshes),
                self.name,
                hz,
                render,
            )
            LOGGER.info("publishing props to world state store %r", store_name)

        earlier = self._world_state_swap

        async def swap() -> None:
            # One changeover at a time, in order: reconfigures can arrive
            # faster than a sync takes to stop, and an old sync clearing the
            # store must never run after a newer one has filled it.
            if earlier is not None:
                await asyncio.wait([earlier])
            try:
                if previous is not None:
                    await previous.stop()
                # a later reconfigure, or close, may have replaced it already
                if replacement is not None and self._world_state is replacement:
                    replacement.start()
            except Exception:
                LOGGER.exception("could not change the world state sync")

        self._world_state_swap = loop.create_task(swap())

    async def close(self) -> None:
        sync, self._world_state = self._world_state, None
        self._world_state_settings = None
        swap, self._world_state_swap = self._world_state_swap, None
        if swap is not None:
            # let pending changeovers finish; none will start a sync now
            await asyncio.wait([swap])
        if sync is not None:
            await sync.stop()

    @staticmethod
    async def _wait_for_trainable_stage(sim: SimManager) -> None:
        """Let capture advance without blocking the serialized simulator thread."""
        while True:
            frame_count = await asyncio.to_thread(sim.active_episode_stage_frame_count)
            if frame_count is None or frame_count >= MINIMUM_STAGE_FRAMES:
                return
            capture_rate_hz = sim.cfg.capture_rate_hz if sim.cfg is not None else 15.0
            await asyncio.sleep(1.0 / capture_rate_hz)

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: float | None = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        sim = SimManager.get()
        cmd = str(command.get("command", ""))
        if cmd == "status":
            status = sim.status()
            sync = self._world_state
            if sync is not None:
                status["world_state"] = {
                    "store": sync.store_name,
                    "transforms": sync.published_count,
                    "last_error": sync.last_error,
                }
            return status
        if cmd == "play":
            sim.play()
            return {"ok": True}
        if cmd == "pause":
            sim.pause()
            return {"ok": True}
        if cmd == "reset":
            sim.reset()
            return {"ok": True}
        if cmd == "stream_joint_and_gripper":
            # Direct simulated control: no path planning or collision checks.
            # Deltas use native joint units (radians/metres); percent_open
            # follows the Gripper API, not a calibrated jaw width.
            cancelled = threading.Event()
            try:
                ticks = await asyncio.to_thread(
                    sim.stream_joint_and_gripper,
                    str(command.get("arm", "")),
                    str(command.get("gripper", "")),
                    command.get("actions"),
                    cancelled,
                    min(timeout, 8.0) if timeout is not None else 8.0,
                )
                return {"ticks": ticks}
            finally:
                cancelled.set()
        if cmd == "park_props":
            props = command.get("props") or []
            return sim.park_props([str(name) for name in props])
        if cmd == "get_prop_pose":
            prop = str(command.get("prop", ""))
            if not prop:
                raise ValueError("get_prop_pose requires prop")
            return {"prop": prop, "pose": sim.get_prop_pose(prop)}
        if cmd == "set_prop_pose":
            prop = str(command.get("prop", ""))
            if not prop:
                raise ValueError("set_prop_pose requires prop")
            position = command.get("position")
            if not position:
                raise ValueError("set_prop_pose requires position")
            orientation = command.get("orientation_wxyz")
            if not orientation:
                raise ValueError("set_prop_pose requires orientation_wxyz")
            return sim.set_prop_pose(prop, position, orientation)
        if cmd == "start_episode":
            target = command.get("target")
            if not isinstance(target, Mapping):
                raise ValueError("start_episode requires target metadata")
            required = (
                "episode_id",
                "arm",
                "task",
                "gripper",
                "fixed_camera",
                "wrist_camera",
            )
            missing = [key for key in required if not command.get(key)]
            if missing:
                raise ValueError(f"start_episode missing required fields: {missing}")
            if not command.get("output_dir") and not command.get("cosmos_output_dir"):
                raise ValueError(
                    "start_episode requires output_dir or cosmos_output_dir"
                )
            nudge = command.get("nudge")
            if nudge is not None and not isinstance(nudge, Mapping):
                raise ValueError("start_episode nudge must be an object")
            return await asyncio.to_thread(
                sim.start_episode,
                str(command["output_dir"]) if command.get("output_dir") else None,
                str(command["episode_id"]),
                int(command.get("seed", 0)),
                str(command["task"]),
                str(command["arm"]),
                str(command["gripper"]),
                str(command["fixed_camera"]),
                str(command["wrist_camera"]),
                target,
                str(command["cosmos_output_dir"])
                if command.get("cosmos_output_dir")
                else None,
                str(command.get("fixed_camera_2", "")),
                NudgeConfig(**nudge) if nudge else None,
            )
        if cmd == "mark_episode_stage":
            task = str(command.get("task", "")).strip()
            if not task:
                raise ValueError("mark_episode_stage requires task")
            if not await asyncio.to_thread(sim.is_playing):
                raise RuntimeError(
                    "mark_episode_stage requires the simulation to be playing"
                )
            await self._wait_for_trainable_stage(sim)
            return await asyncio.to_thread(sim.mark_episode_stage, task)
        if cmd == "stop_episode":
            raw_upload = command.get("upload")
            await self._wait_for_trainable_stage(sim)
            result = await asyncio.to_thread(
                sim.stop_episode,
                str(command.get("outcome", "incomplete")),
            )
            if raw_upload:
                if not result.get("path"):
                    raise RuntimeError("episode upload requires native episode capture")
                upload_payload = dict(raw_upload)
                cosmos_dir = result.get("cosmos_output_dir")
                if cosmos_dir and not upload_payload.get("cosmos_path"):
                    upload_payload["cosmos_path"] = cosmos_dir
                upload = UploadRequest.from_command(upload_payload)
                result["upload"] = await upload_episode(
                    Path(result["path"]), upload, self.name
                )
            return result
        if cmd == "upload_episode":
            if not command.get("path"):
                raise ValueError("upload_episode requires path")
            return await upload_episode(
                Path(str(command["path"])),
                UploadRequest.from_command(command.get("upload")),
                self.name,
            )
        if cmd == "add_usd":
            usd_path = str(command.get("usd_path", ""))
            prim_path = str(command.get("prim_path", ""))
            if not usd_path or not prim_path:
                raise ValueError("add_usd requires usd_path and prim_path")
            position = command.get("position") or [0.0, 0.0, 0.0]
            sim.add_usd_reference(
                usd_path,
                prim_path,
                tuple(float(v) for v in position),
                world_state=bool(command.get("world_state", True)),
                collider=command.get("collider"),
            )
            return {"ok": True}
        raise ValueError(
            f"unknown command {cmd!r}; supported: status, play, pause, reset, "
            "park_props, get_prop_pose, set_prop_pose, start_episode, stop_episode, "
            "upload_episode, add_usd"
        )
