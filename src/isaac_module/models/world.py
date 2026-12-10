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
                                       "buoyancy": true | {...} (the prop floats
                                       on the world's water; see
                                       bodies.BuoyancySpec for the block)}
  water (object)                    - a flat water surface for floating props:
                                      {"level_m": 0, "size_m": 400,
                                      "depth_m": 10, "color": [r,g,b]}. Replaces
                                      the default ground plane with a visual
                                      surface (no collision) and a seabed
                                      collider depth_m below it

DoCommand:
  {"command": "status"} | {"command": "play"} | {"command": "pause"} |
  {"command": "reset"} |
  {"command": "park_props", "props": ["pick_block"]} |
  {"command": "get_prop_pose", "prop": "pick_block"} |
  {"command": "set_prop_pose", "prop": "pick_block", "position": [x, y, z],
   "orientation_wxyz": [w, x, y, z]} |
  {"command": "attach_prop", "prop": "pick_block", "gripper": "pick-gripper",
   "position": [x, y, z], "orientation_wxyz": [w, x, y, z],
   "frame": "world" | "end"} (pose optional; "end" is the arm's end effector) |
  {"command": "detach_prop", "prop": "pick_block"} |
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
   "position": [x, y, z]} |
  {"command": "set_belt", "start": [x, y, z], "end": [x, y, z],
   "speed_mps": 0.08, "wrap": true, "props": ["pool-0", "pool-1"],
   "spacing_m": 0.325, "orientation_wxyz": [1, 0, 0, 0]} |
  {"command": "belt_add", "prop": "pool-2", "at_m": 0.0,
   "offset": [dx, dy, dz], "stop_m": 0.5} |
  {"command": "belt_remove", "prop": "pool-2"} |
  {"command": "get_belt"} | {"command": "stop_belt"}

  Every belt command takes an optional "belt" name (default "default");
  named belts run at once, and a prop rides one belt at a time.

  The belt carries props along the segment start->end at speed_mps
  (simulator time), teleporting them every rendered step at the given
  positions' z and orientation_wxyz, with zero velocity. set_belt places
  props from start, spacing_m apart (default: spread over the belt), and
  replaces the load; without props it keeps the load and changes the
  geometry or speed. With wrap (default true) a prop past the end returns
  to start; without, it stops at the end and leaves the belt. belt_add puts
  a prop on at_m meters from start (default 0), riding offset meters from
  the belt line (default none) and leaving the belt at stop_m meters from
  start when given, wrap or not; belt_remove takes it off
  where it is, stop_belt halts and empties the belt. Each returns the
  belt: {"running", "start", "end", "speed_mps", "wrap",
  "props": {name: meters from start}}
"""

import asyncio
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import ClassVar, Self

from viam.components.generic import Generic
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes, struct_to_dict

from .. import FAMILY, NAMESPACE
from ..belt import DEFAULT_BELT
from ..dataset_upload import UploadRequest, upload_episode
from ..episode_schema import MINIMUM_STAGE_FRAMES
from ..nudge import NudgeConfig
from ..sim_manager import (
    RENDER_QUALITY_PRESETS,
    SimConfig,
    SimManager,
    validate_kit_settings,
    validate_rendering_dt,
)


class IsaacWorld(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "world")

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
        return [], []

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        attrs = struct_to_dict(config.attributes)
        cfg = SimConfig(
            mock=bool(attrs.get("mock", False)),
            headless=bool(attrs.get("headless", True)),
            livestream=bool(attrs.get("livestream", True)),
            dome_light=bool(attrs.get("dome_light", False)),
            dome_light_intensity=(
                float(attrs["dome_light_intensity"]) if attrs.get("dome_light_intensity") is not None else None
            ),
            distant_light_intensity=(
                float(attrs["distant_light_intensity"]) if attrs.get("distant_light_intensity") is not None else None
            ),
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
            props=[dict(p) for p in attrs.get("props", [])],
            isaac_default_environment=bool(attrs.get("isaac_default_environment", True)),
            water=dict(attrs["water"]) if attrs.get("water") is not None else None,
        )
        SimManager.get().ensure_booted(cfg)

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
            return await asyncio.to_thread(sim.status)
        if cmd == "play":
            await asyncio.to_thread(sim.play)
            return {"ok": True}
        if cmd == "pause":
            await asyncio.to_thread(sim.pause)
            return {"ok": True}
        if cmd == "reset":
            await asyncio.to_thread(sim.reset)
            return {"ok": True}
        if cmd == "park_props":
            props = command.get("props") or []
            return await asyncio.to_thread(
                sim.park_props, [str(name) for name in props]
            )
        if cmd == "get_prop_pose":
            prop = str(command.get("prop", ""))
            if not prop:
                raise ValueError("get_prop_pose requires prop")
            pose = await asyncio.to_thread(sim.get_prop_pose, prop)
            return {"prop": prop, "pose": pose}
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
            return await asyncio.to_thread(
                sim.set_prop_pose, prop, position, orientation
            )
        if cmd == "attach_prop":
            prop = str(command.get("prop", ""))
            gripper = str(command.get("gripper", ""))
            if not prop or not gripper:
                raise ValueError("attach_prop requires prop and gripper")
            return await asyncio.to_thread(
                sim.attach_prop,
                prop,
                gripper,
                command.get("position"),
                command.get("orientation_wxyz"),
                str(command.get("frame") or "world"),
            )
        if cmd == "detach_prop":
            prop = str(command.get("prop", ""))
            if not prop:
                raise ValueError("detach_prop requires prop")
            return await asyncio.to_thread(sim.detach_prop, prop)
        belt = str(command.get("belt") or DEFAULT_BELT)
        if cmd == "set_belt":
            for key in ("start", "end", "speed_mps"):
                if command.get(key) is None:
                    raise ValueError(f"set_belt requires {key}")
            props = command.get("props")
            spacing = command.get("spacing_m")
            return await asyncio.to_thread(
                sim.set_belt,
                command["start"],
                command["end"],
                float(command["speed_mps"]),
                bool(command.get("wrap", True)),
                None if props is None else [str(name) for name in props],
                None if spacing is None else float(spacing),
                command.get("orientation_wxyz") or (1.0, 0.0, 0.0, 0.0),
                belt,
            )
        if cmd in ("belt_add", "belt_remove"):
            prop = str(command.get("prop", ""))
            if not prop:
                raise ValueError(f"{cmd} requires prop")
            if cmd == "belt_remove":
                return await asyncio.to_thread(sim.belt_remove, prop, belt)
            stop = command.get("stop_m")
            return await asyncio.to_thread(
                sim.belt_add,
                prop,
                float(command.get("at_m", 0.0)),
                command.get("offset") or (0.0, 0.0, 0.0),
                None if stop is None else float(stop),
                belt,
            )
        if cmd == "get_belt":
            return await asyncio.to_thread(sim.get_belt, belt)
        if cmd == "stop_belt":
            return await asyncio.to_thread(sim.stop_belt, belt)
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
                usd_path, prim_path, tuple(float(v) for v in position)
            )
            return {"ok": True}
        raise ValueError(
            f"unknown command {cmd!r}; supported: status, play, pause, reset, "
            "park_props, get_prop_pose, set_prop_pose, start_episode, stop_episode, "
            "upload_episode, add_usd, set_belt, belt_add, belt_remove, get_belt, "
            "stop_belt"
        )
