# viam-isaac-sim

A [Viam](https://www.viam.com) module for controlling and simulating robots in
[NVIDIA Isaac Sim](https://developer.nvidia.com/isaac/sim).

What it is/does
====
* Lets you use Viam to control robots in NVIDIA Isaac Sim
* Models
  * Core simulator model (`world`) that configures the world and runs Isaac Sim
  * A model for each arm, camera, base or other component you want to control/simulate from Viam
* User does:
  * creates the core sim/world component in Viam
  * adds their components, e.g. an arm with `"asset": "ur20"`
  * the world model starts the sim and the component models spawn the right prims
  * views the simulator via the built-in WebRTC livestream or through Viam camera components
  * controls robots and sees cameras through the normal Viam APIs

## Models

| Model | Viam API | What it does |
|---|---|---|
| `viam-labs:isaac-sim:world` | `generic` | Boots Isaac Sim, opens the USD stage, runs the sim loop. Configure exactly one. |
| `viam-labs:isaac-sim:arm` | `arm` | Spawns (or attaches to) an articulation - UR arms, Franka, or any USD - and exposes joint control. |
| `viam-labs:isaac-sim:gripper` | `gripper` | Exposes a supported parallel gripper, including the Lite 6's integrated gripper. |
| `viam-labs:isaac-sim:camera` | `camera` | Creates (or attaches to) a camera prim and serves RGB, and optionally depth and point clouds. |
| `viam-labs:isaac-sim:lidar` | `camera` | An RTX lidar (RPLidar S2E, Ouster OS1-32) served as a point-cloud camera. |
| `viam-labs:isaac-sim:base` | `base` | Spawns a differential-drive or skid-steer robot (jetbot, jackal) and drives it, or drives a robot's planar joints or swerve modules. |
| `viam-labs:isaac-sim:motor` | `motor` | A thruster that pushes a rigid body (a floating prop, say); two of them steer by differential thrust. |
| `viam-labs:isaac-sim:movement_sensor` | `movement_sensor` | GPS, IMU and compass readings from a rigid body. |
| `viam-labs:isaac-sim:spawner` | `sensor` | Feeds randomised box parcels onto an infeed spot from a pool of physics cubes. |
| `viam-labs:isaac-sim:scale` | `sensor` | A platform scale: weighs the props resting on its platform, with tare. |
| `viam-labs:isaac-sim:force_torque` | `sensor` | A six-axis wrist force-torque sensor on an arm, like `viam-labs:mujoco-sim:force_torque`. |
| `viam-labs:isaac-sim:range_sensor` | `sensor` | An ultrasonic / time-of-flight style range sensor: a cone of PhysX raycasts read as one `distance`. |
| `viam-labs:isaac-sim:photo_eye` | `sensor` | A through-beam photo-eye: one PhysX ray sampled every physics step, counting each time the beam becomes blocked. |
| `viam-labs:isaac-sim:obstacle` | `generic` | A fixed box, sphere, capsule or mesh, such as a table or wall, that both Isaac Sim and Viam's motion planner see. |

Known robot assets (usable via the `asset` attribute): `lite6`, `ur3e`, `ur5e`,
`ur10`, `ur10e`, `ur16e`, `ur20`, `franka`, and `jetbot`. Known grippers
are `lite6_gripper`, `robotiq_2f_85` and `suction`. The Lite 6 assets require Isaac Sim
5.0 or newer. Anything else can be loaded with `usd_path`, or attached to prims
already in your stage with `prim_path`.

## Example machine config

```json
{
  "components": [
    {
      "name": "sim-world",
      "model": "viam-labs:isaac-sim:world",
      "type": "generic",
      "attributes": {
        "headless": true,
        "livestream": true
      }
    },
    {
      "name": "my-ur20",
      "model": "viam-labs:isaac-sim:arm",
      "type": "arm",
      "frame": { "parent": "world" },
      "attributes": {
        "world": "sim-world",
        "asset": "ur20"
      }
    },
    {
      "name": "overhead-cam",
      "model": "viam-labs:isaac-sim:camera",
      "type": "camera",
      "frame": {
        "parent": "world",
        "translation": { "x": 2000, "y": 2000, "z": 2000 }
      },
      "attributes": {
        "world": "sim-world",
        "target": [0, 0, 0.5],
        "width": 1280,
        "height": 720
      }
    },
    {
      "name": "my-jetbot",
      "model": "viam-labs:isaac-sim:base",
      "type": "base",
      "frame": {
        "parent": "world",
        "translation": { "x": 1000, "y": 0, "z": 100 }
      },
      "attributes": {
        "world": "sim-world",
        "asset": "jetbot"
      }
    }
  ]
}
```

### Sim/real config toggler

`config_toggler.py` transforms local JSON or a Viam Cloud machine-part config.
The initial `lite6-sim-real-mapping.json` maps the Lite 6 arm, fixed camera,
and wrist camera from `lite-realsense-wrist-mount.json` to their simulator
equivalents. The simulator world, policy, and modules are not mapped yet.
Local fragment sources can be supplied before transformation with `--fragment
FRAGMENT_ID:PATH ...`; `--part-id` instead downloads the part config and all
referenced fragments. The transformer applies fragment variables and
`$set`/`$unset` modifications in memory, but preserves the cloud fragment
references in its output. Generated local twins stay top-level; toggler-owned
fragment modifications enable or disable fragment-backed real resources.
Mapping entries with `"copy_real_frame_to_sim": true` copy the effective real
component frame—including geometry—onto the generated sim twin before
reference rewriting. This keeps measured placement authoritative while the sim
template remains the fallback when no real component is present.
For a simulated camera with `parent_prim`, a copied non-world frame is applied
as the camera's local pose in Viam optical axes (X right, Y down, Z forward).
`parent_prim` selects the moving USD parent; it no longer requires a duplicate
`local_position` or `local_orientation_rpy_deg`.

When an `viam-labs:isaac-sim:world` component named `sim-world` is present, enabled
world-parented `rdk:builtin:fake` generic components with axis-aligned box
geometry are also emitted into its existing `attributes.props` list as fixed
Isaac cubes. Generated entries have `"from_toggler": true`; each run replaces
those entries while preserving authored props. Dimensions and positions are
converted from Viam millimeters to Isaac meters. Rotated boxes are rejected
until orientation composition is supported.
For a new fixed shape, an [obstacle](#obstacle-attributes) does the same in one
component, with rotations, spheres and capsules, and needs no toggler run.
The mapping's `static_materials` object optionally assigns the lightweight
`wood` and `brushed_metal` USD Preview Surface presets to generated props. These
presets set base color, roughness, and metallic response; they do not use image
textures.

```sh
# Add/update twins while preserving the currently active lane.
./config_toggler.py sync --mapping lite6-sim-real-mapping.json input.json -o output.json

# Read one or more cloud fragments locally while preserving their references.
./config_toggler.py sync --mapping lite6-sim-real-mapping.json live-config.json \
  --fragment 1141b2a7-1b20-4047-8766-12da9524c80f:lite-realsense-wrist-mount.json \
  -o synced-config.json

# Preview a cloud transformation using credentials from a viam.json file.
./config_toggler.py set --to sim --mapping lite6-sim-real-mapping.json \
  --part-id PART_ID --creds viam-twinning-demo.json --dry-run

# Update the part only if its cloud config has not changed since download.
./config_toggler.py set --to sim --mapping lite6-sim-real-mapping.json \
  --part-id PART_ID --creds viam-twinning-demo.json --write-cloud

# Update cloud and also save the resulting JSON locally.
./config_toggler.py sync --mapping lite6-sim-real-mapping.json \
  --part-id PART_ID --creds viam-twinning-demo.json --write-cloud \
  -o synced-config.json

# Select a lane repeatedly without flip-state ambiguity.
./config_toggler.py set --to sim --mapping lite6-sim-real-mapping.json input.json -o output.json
./config_toggler.py set --to real --mapping lite6-sim-real-mapping.json input.json -o output.json

# Exit 1 when sync or the requested lane would change the input; exit 2 on invalid input.
./config_toggler.py check --to sim --mapping lite6-sim-real-mapping.json input.json
```

Use `-` as the local input for stdin. `--creds` reads
`cloud.api_key.key` and `cloud.api_key.id` from a viam.json file and sets
`VIAM_API_KEY` and `VIAM_API_KEY_ID`; without it, the existing environment is
used. Cloud mode is read-only unless `--write-cloud` is present. `--dry-run`
always prints and suppresses local and cloud writes. A cloud write is skipped
when the transformation makes no change and uses the downloaded part's update
timestamp to reject concurrent edits. With `--write-cloud`, JSON is emitted
only when `-o` or `--dry-run` is also requested. Output-file replacement is
atomic. Only reference fields declared by the mapping are rewritten; an
undeclared field containing a mapped resource name is rejected rather than
changed recursively.

Every non-world component must set `"world"` to the world component's name.
That attribute is also returned as an implicit dependency from each model's
validate, so viam-server starts the world first - no `depends_on` needed.

Components are **placed with the standard frame config** (translations in mm,
any orientation representation) - the spawn pose in Isaac and viam's frame
system then agree, so things like the motion service see components where
they actually are. The `position` (meters) / `orientation_rpy_deg` attributes
still work as a fallback when no frame is set; a camera `target` attribute
overrides orientation to aim at a point. Only a frame whose parent is `world`
is a spawn pose: an arm or base framed under another component (a humanoid's
torso under its lift) spawns at its `position` attribute (default the
origin), since the module can't resolve the parent's pose.

### world attributes

| attribute | default | notes |
|---|---|---|
| `mock` | `false` | run without Isaac Sim installed (development/testing) |
| `headless` | `true` | no local GUI window |
| `livestream` | `true` | WebRTC viewer at `http://<host>:8211/streaming/webrtc-client` (headless only). Without a livestream, headless runs stop rendering the viewport (about 8% faster) |
| `livestream_public_ip` | _auto-detected_ | IP advertised to streaming clients |
| `livestream_width` / `livestream_height` | `1280` / `720` | streamed resolution |
| `dome_light` | `false` | add a neutral dome light at `/World/DomeLight` with intensity 1000 |
| `lighting` | _Isaac's default lights_ | lights set the same way as in `viam-labs:mujoco-sim`; see [Lighting](#lighting) |
| `usd_stage` | _empty stage + ground plane_ | USD file or omniverse:// URL to open |
| `physics_dt` | `1/60` | physics step size in seconds |
| `rendering_dt` | one render per capture sample | render period in seconds; must be an integer multiple of `physics_dt`. Defaults to `1/capture_rate_hz` when that is a whole number of physics steps (`1/20` for 20 Hz capture at 60 Hz physics), else `physics_dt`. Set it explicitly to `physics_dt` for a smooth livestream |
| `real_time` | `false` | hold simulator time to wall time so the sim never runs faster than real time. Clients that integrate over the wall clock (odometry, SLAM, navigation) need the sim at 1×; check `status` (`sim_time_s`) against the clock, and lighten rendering if it still runs slow |
| `capture_rate_hz` | `15` | episode capture rate in simulator time |
| `boot_timeout_sec` | `300` | Isaac Sim can take a while on first boot |
| `kit_log_level` | `warning` | kit console verbosity |
| `render_quality` | `"default"` | `"performance"` applies the rendering settings from Isaac Lab v2.2.0's performance.kit: reflections, translucency, ambient occlusion and DLSS frame generation off; indirect diffuse on; non-sampled direct lighting; DLSS in performance mode. It mainly speeds up the viewport: about 10% faster with `livestream` on, and no measurable gain headless without a livestream, where the viewport is already off. Camera images change slightly, so don't switch it mid-dataset |
| `kit_settings` | `{}` | carb settings applied at boot, e.g. `{"/rtx/reflections/enabled": false}`. Keys are carb paths starting with `/` whose segments use letters, digits, `_`, `.` or `-`; values are bools, numbers or strings (strings can't contain spaces or `=`), and override `render_quality`. Each is logged with its value before and after, and unknown paths are warned about |
| `camera_idle_sec` | `0` (off) | `0` or at least `0.5`. Stop rendering a camera nobody has read for this many seconds. Each unread camera otherwise renders every step (about 11-17 ms each on a cloud GPU). The next read waits three rendered frames for a fresh image. World `status` lists each camera's `paused` and `last_read_s_ago`. Cameras recording an episode never pause, and paused cameras are resumed before an episode starts |
| `water` | _none_ | `{"level_m": 0, "size_m": 400, "depth_m": 10, "color": [r,g,b], "roughness": 0.6}`: a flat water surface for floating props (`roughness` 0 is a mirror that reflects the sun into overhead cameras, 1 is matte). Replaces the default ground plane with a visual surface (no collision) at `level_m` and a seabed collider `depth_m` below it |
| `world_state_store` | `"world_state_store"` | name of a world state store service to publish props to; see [World state store](#world-state-store). Nothing is published unless that service is in the machine config; `""` turns publishing off |
| `world_state_sync_hz` | `5` | how often prop poses are sent to the store. The world logs a warning when syncs keep taking more than half of that period |
| `world_state_render` | `"colliders"` | `"colliders"`: each prop is published as a box, sphere or capsule. `"both"`: `usd` props also publish their mesh. `"models"`: as `"both"`, with the primitive hidden by default |

`{"command": "status"}` also reports `perf`, a rolling 2-second window of `real_time_factor`, `step_ms`, `loop_ms` and `render_hz`, plus `perf_totals` (cumulative counters since boot) and the effective `settings`. To measure a change, use `examples/bench_sweep.py`. It records an episode on both cameras while sweeping the arm's base joint for a fixed time, and prints whole-run averages over playing loops:

```sh
python examples/bench_sweep.py <machine-address> runs/perf/my-run
```

`examples/batch_picks.py --perf` adds the same whole-run block to a scripted-pick batch.

Editing `props` live needs no restart: a successful save resets the world (everything returns to its spawn pose), and a failed save that had already spawned or removed a prop also resets it after rolling back. A `null` prop key means the key is absent (its default), for every key, including the keys inside the `buoyancy` and `collider` blocks (`"water_level_m": null` is the same as leaving it out; a block with only null keys still floats). A null inside a list, such as `[null, 0, 0]`, is not a key and is refused. Settings a spawn would refuse (an unknown `type`, a `usd` prop without `usd_path`, a `usd_path` that is not a non-empty string or does not exist, a non-numeric `size`, `scale`, `color` or friction on a cube prop, a `size` that is zero, NaN or infinite, a `scale` that is not one or three finite positive numbers, a `color` that is not one or three numbers, a negative or NaN friction, a bad `ccd`) are refused before anything is spawned or removed, so such a save makes `sim-world` report the error without spawning, removing or resetting any prop, however often viam-server retries it. Every `sim-world` reconfigure, a successful props save as well as a refused one, makes viam-server rebuild its dependents: obstacles are removed and re-added, so a prop resting on or falling onto an obstacle at that moment can fall through and is not put back. Send `reset` after a props save (and after you correct a refused one). A one-number `scale` or `color` is used for all three axes or channels. A prop whose spawn fails for a reason that cannot be seen in advance (for example `mass` on a `usd` whose root is not a rigid body) still rolls back and resets, as above. Mock mode applies the same checks to the settings (an unknown `type` or a `usd` prop without `usd_path` is now an error there too).

Falling props and mesh obstacles: a prop can carry `ccd`, continuous collision detection (default off; `true` or `"speculative"` widens the body's contact distance with its speed, `"swept"` sweeps it between steps and works with CPU dynamics only, which is what the world uses; a `swept` prop on a scene with GPU dynamics logs a warning and is not protected; its scene flag may not act on a prop created while the sim runs until the next `reset`). Set it on props that fall onto a [mesh obstacle](#mesh-obstacles), which has no thickness. It is applied to the prop's dynamic rigid bodies only; the stage decides, not the `fixed` and `kinematic` flags. A prop with no dynamic body (a `fixed` cube, or a `usd` prop whose bodies are all kinematic or absent) gets a warning in the log instead. The boot log line `physics: ... ccd_enabled=...` shows the scene's CCD flag.

Put `ccd` on the prop in the save that creates it. Changing any field of a prop that already exists (including adding `ccd`) respawns it: `sim-world` reports one error, the world resets twice and it recovers by itself within a few seconds.

The world supports low-level `DoCommand` operations for pre-created props. Use
`set_prop_pose` to place a prop at a specific world pose:

```json
{
  "command": "set_prop_pose",
  "prop": "pick_block",
  "position": [0.3, 0.0, 0.025],
  "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]
}
```

`get_prop_pose` returns the current measured world pose, while `park_props`
restores configured spawn poses. Pose changes zero linear and angular velocity.
Task-specific placement and randomization belong in caller logic; see
`examples/scripted_pick.py` for seeded workspace sampling. Existing `status`,
`play`, `pause`, `reset`, and `add_usd` commands remain available.

### World-reset hooks

A handle can define `before_world_reset(self, user=False)` (called before
`world.reset()`) and `on_world_reset(self, user=False)` (called after the
reset and its fix-ups). `user` is True for the `reset` command and False for
resets a component spawn needs. A failing hook is logged and the others still
run. A reset requested from inside a hook is skipped with a warning.

If `world.reset()` itself raises, `on_world_reset` is not called, so a hook
must not rely on before/after pairing: state set in `before_world_reset` has
to be recoverable without the after hook. `SimManager._in_reset` is False again
once the reset is over, including after a failure, which is how a hook can
detect that.

### Lighting

`lighting` adds lights to the world. It takes the same config as the
`viam-labs:mujoco-sim` world, so a MuJoCo world's lights work here unchanged.
Without it, the world keeps Isaac's default lights.

```json
"lighting": {
  "lights": [
    {"type": "directional", "direction": [0, 1, 0], "position": [0, -6.8, 1.25]},
    {"type": "spot", "position": [0.5, 0, 1.5], "direction": [0, 0, -1], "cutoff_deg": 40, "shadows": false}
  ]
}
```

| Name | Type | Default | Description |
|---|---|---|---|
| `lights` | list | Isaac's default lights | The world's lights. Setting it switches off the module's default lights (those of Isaac's default environment, or the fallback lights added without it). `[]` leaves the world unlit apart from `dome_light` and any lights in a `usd_stage`, which are never switched off. |
| `keep_default_light` | bool | `false` | Keep the default lights as well as `lights`. |

Each light:

| Name | Type | Default | Description |
|---|---|---|---|
| `type` | string | `"directional"` | `"directional"` (parallel rays, like the sun), `"spot"` or `"point"`. |
| `position` | [x, y, z] | see description | Meters, in the world frame. A directional light pointing down defaults to 3 m up along its ray through the world origin (`[0, 0, 3]` for a light straight down); anything else defaults to `[0, 0, 3]`. Only spot and point lights depend on it. |
| `direction` | [x, y, z] | `[0, 0, -1]` | Where it points; any length but zero. A point light ignores it. |
| `color` | [r, g, b] | `[0.7, 0.7, 0.7]` | 0 to 1; also its brightness, which scales linearly with it. The default was tuned to light a scene well as its only light. |
| `shadows` | bool | `true` | Whether it casts shadows. |
| `cutoff_deg` | float | `45` | `"spot"` only: the cone's half-angle, up to 90. |

Lights are rebuilt whenever the world is reconfigured, so editing them takes
effect without restarting the module. Unlike the rest of the world config,
they don't need a restart. They are under `/World/Lights`. Spot and point
lights are 5 cm sphere lights, as bright at 2 m as a default directional
light. With the default lights off, the sky is black, as in MuJoCo.

MuJoCo's other lighting keys (`headlight`, `skybox`, `shadows`,
`shadow_size`, `reflections`, `antialias`) are accepted, so a MuJoCo config
still loads, but have no effect here; each is logged as a warning. For global
shadows and reflections, use `kit_settings`, for example
`{"/rtx/reflections/enabled": false}`.

### World state store

Props and `add_usd` prims exist only in the simulator: they are not in the
machine's frame system, so the 3D scene doesn't show them. Add rdk's builtin
world state store to the machine config and the world keeps them in it:

```json
{
  "services": [
    {
      "name": "world_state_store",
      "api": "rdk:service:world_state_store",
      "model": "rdk:builtin:builtin"
    }
  ]
}
```

The world finds a store named `world_state_store` on its own. For a store with
another name, set the world's `world_state_store` attribute to it. To keep the
world from publishing to a store the machine has, set it to `""`.

Each prop becomes one transform in the `world` frame, named after the prop. Its
pose is re-sent whenever the prop moves, checked `world_state_sync_hz` times a
second. The sync is one-way, from the simulator to the store. The world removes
its transforms when it closes, and never touches transforms it didn't publish.

| prop | published as |
|---|---|
| `cube` | its exact box (`size` times `scale`) |
| `usd`, or an `add_usd` prim | a box around the prim's bounds, or the prop's `collider` |

Per-prop settings, which the `add_usd` command also accepts:

| key | default | notes |
|---|---|---|
| `world_state` | `true` | `false` leaves the prop out of the store. Defaults to `false` for `from_toggler` props, which mirror geometry that is already in the frame system |
| `collider` | _none_ | the primitive to publish instead of a bounding box, in meters: `{"type": "box", "size": [x, y, z]}`, `{"type": "sphere", "radius": r}` or `{"type": "capsule", "radius": r, "length": l}` (length runs along z and includes both caps). Each takes an optional `"center": [x, y, z]` offset from the prop's origin. Required for a `usd` prop in mock mode, where there is no stage to measure |

The 3D scene's colliders/models setting only applies to arms; a store transform
always draws the one shape it carries. Use `world_state_render` to choose what
the world publishes instead. With `"both"` or `"models"`, a `usd` prop also
publishes its mesh as a second transform, `<prop>_visual`, parented to the
prop's frame. Meshes over 4 MB are skipped.

A prop held by a gripper is still published, touching the gripper. If something
that plans around the store's contents can't plan with a held object, set
`"world_state": false` on that prop.

#### The store is for the 3D scene, not the planner

The world state store feeds the 3D scene viewer. It does **not** feed the
motion planner: `motion.move` never reads the store (the planner's own source
notes, in `motionplan/armplanning/api.go`, that using the store is future
work). The planner avoids only what the frame system holds (arms, and
`obstacle` components) and the `world_state` argument of that one call. A
prop that moves, or that you only configured as a prop, is invisible to the
planner unless you pass it there.

The builtin store model is not in older viam-server releases (it is absent
from RDK v1.15.0 and present in v1.19.0; the exact first release was not
checked), so use a recent viam-server.

To plan around props, read their poses with `get_prop_pose` and build a
`WorldState` for each move. Leave out the prop the gripper holds (it moves
with the gripper, so a box at its start pose would be an obstacle where the
gripper has already carried it) and
the prop you are about to pick (it would block the approach). The store's own
geometries are not a substitute: a `usd` prop's mesh is published as binary
PLY, which RDK's reader rejects, so only primitive geometries (box, sphere,
capsule) can be passed to the planner as they are. Poses are meters and a
`wxyz` quaternion; the planner wants millimeters and an orientation vector.
The helper below needs only `src/isaac_module/spatial.py` from this
repository, which has no dependencies outside the standard library. Copy that
one file next to your script as `spatial.py`.

<!-- planner-example -->
```python
from viam.proto.common import (
    Geometry,
    GeometriesInFrame,
    Pose,
    RectangularPrism,
    Vector3,
    WorldState,
)

from spatial import quat_to_ov


async def world_state_from_props(world, sizes_mm, exclude=()):
    """A WorldState with one box per prop, at the prop's pose right now.

    world: the isaac-sim world component. sizes_mm: {prop name: (x, y, z) in
    mm}, taken from your own config. exclude: props to leave out, such as the
    one held and the one about to be picked."""
    geometries = []
    for name, (dx, dy, dz) in sizes_mm.items():
        if name in exclude:
            continue
        reply = await world.do_command({"command": "get_prop_pose", "prop": name})
        x, y, z = (1000.0 * v for v in reply["pose"]["position"])
        ox, oy, oz, theta = quat_to_ov(tuple(reply["pose"]["orientation_wxyz"]))
        geometries.append(
            Geometry(
                label=name,  # labels must be unique within a WorldState
                center=Pose(
                    x=x, y=y, z=z, o_x=ox, o_y=oy, o_z=oz, theta=theta * 180 / 3.141592653589793
                ),
                box=RectangularPrism(dims_mm=Vector3(x=dx, y=dy, z=dz)),
            )
        )
    return WorldState(obstacles=[GeometriesInFrame(reference_frame="world", geometries=geometries)])


# world_state = await world_state_from_props(
#     world, {"pick_block": (100, 50, 25), "pad": (80, 80, 10)}, exclude={"pick_block"}
# )
# await motion.move(component_name=arm_name, destination=goal, world_state=world_state)
```

The helper places each box with the prop's origin at the box's centre, which
holds for `cube` props. A `usd` prop whose `collider` has a `center` offset
needs that offset added (rotated by the prop's orientation) to the position.
A pose is read once, when you build the `WorldState`, so build a new one for
each move. If you merge in your own obstacles, keep every label unique. To
keep a prop as an obstacle for the rest of the arm but let the gripper touch
it, pass a collision specification that allows the pair (gripper frame, prop
label) instead of excluding it. A prop resting against an arm link when a move
starts has that pair left unchecked for the whole move; RDK ignores pairs
already in collision at the start.


### obstacle attributes

An obstacle is a fixed box, sphere or capsule, such as a table, wall, bin or
post. Its shape is the frame's `geometry`. RDK puts that geometry in the frame
system, so Viam's motion planner avoids it and the 3D scene shows it, and the
module adds the same shape to the stage as a fixed collider, so the arm, props
and cameras meet it too. Configure the shape once:

```json
{
  "name": "table",
  "api": "rdk:component:generic",
  "model": "viam-labs:isaac-sim:obstacle",
  "frame": {
    "parent": "world",
    "translation": { "x": 400, "y": 0, "z": 0 },
    "geometry": { "type": "box", "x": 600, "y": 800, "z": 20,
                  "translation": { "x": 0, "y": 0, "z": -10 } }
  },
  "attributes": { "world": "sim-world", "color": [0.6, 0.5, 0.4] }
}
```

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `color` | [r, g, b] | No | `[0.7, 0.7, 0.7]` | RGB, 0 to 1. |
| `visual_material` | string | No | | `wood` or `brushed_metal`, as for props; replaces `color` in camera images. |
| `static_friction` | float | No | `1.0` | Non-negative. |
| `dynamic_friction` | float | No | `1.0` | Non-negative. |
| `mesh` | string | No | | Absolute path to a `.stl`, `.obj` or `.ply` file, instead of `frame.geometry`. See [mesh obstacles](#mesh-obstacles). |
| `scale` | float | No | `1.0` | Positive. Multiplies the mesh's vertices; `0.001` for a file in mm. Only with `mesh`. |
| `max_triangles` | int | No | `5000` | 4 to 50000. A bigger mesh is decimated to fit. Only with `mesh`. |
| `contact_offset_m` | float | No | `0.02` | 0.001 to 0.1. How far from the surface PhysX starts to see a body, for a mesh (box, sphere and capsule keep 0.001). A mesh has no thickness, so raise it for faster falls; the resting height does not change. `0.001` is the value before 0.0.8-rc2. Only with `mesh`. |

The frame's `parent` must be `world`. A geometry is a `box` (`x`, `y`, `z` in
mm), a `sphere` (`r`) or a `capsule` (`r`, and `l` tip to tip along the
geometry's Z; `l` must be at least `2r`). The geometry's `translation` and
`orientation` place the shape within the frame, and the frame's orientation
turns both. A mesh goes in the `mesh` attribute, not in `frame.geometry`.
Viam's geometry API has no cylinder, so use a capsule or box for a round post.

Obstacles never move, and `reset` leaves them where they are. Unlike arms and
cameras, editing or removing an obstacle takes effect without restarting the
module: its prim is rebuilt or removed. The prim is at
`/World/Obstacles/<name>`. It is a static collider with no rigid body, so
props rest on it. It isn't published to the world state store, because the
frame system already has it.

#### mesh obstacles

For a part that is not a box, sphere or capsule (a bin, a fixture with legs),
set `mesh` instead of `frame.geometry`; setting both is an error. The file is
a binary or ASCII STL, an OBJ or a PLY (ASCII or binary), read as **meters** in
the frame's own axes, so the frame's `translation` and `orientation` place it.
The frame origin is the file's origin, not the mesh's centre: an STL whose
vertices run 0 to 0.2 m has its corner at the frame, and its top face at
the frame's z plus 200 mm.
Use `scale` for a file in other units (`0.001` for mm). Quads and larger
polygons are split into triangles by fanning, which is wrong for a concave
polygon. A PLY needs the vertex element first, then one face element with a
single list property. USD files and URLs are not supported.

viam-server replaces `${packages.<type>.<name>}` in attributes before the
module sees them, so a mesh shipped in a package of type `archive` is:

```json
{
  "name": "bin",
  "api": "rdk:component:generic",
  "model": "viam-labs:isaac-sim:obstacle",
  "frame": { "parent": "world", "translation": { "x": 400, "y": 0, "z": 0 } },
  "attributes": {
    "world": "sim-world",
    "mesh": "${packages.archive.cell-meshes}/part.stl",
    "scale": 0.001,
    "max_triangles": 5000
  }
}
```

The path must be absolute once substituted. If a package is missing or
misspelled, viam-server only logs the failure and hands the module the literal
`${...}` text; the module rejects it with a message that names the
placeholder.

The module reads the file when the component is built or reconfigured, not
when the config is validated, so a missing or unusable file fails that one
component with the reason in its log. The same triangles go to both places:
the stage gets a static triangle-mesh collider (no rigid body), and Viam's
planner gets them as one ASCII PLY geometry in meters, which RDK converts to
mm. Keep `max_triangles` modest: the PLY is re-sent to viam-server on every
config round, and the planner builds a collision tree from it.

A mesh with more than `max_triangles` triangles is decimated by merging
vertices on a grid. The cell size is chosen to meet the cap and is logged at
load (`<name>: N -> M triangles (grid cell X mm), ... bounds A to B m`); it
depends on the mesh's surface area, so no fixed thickness can be promised (15
to 53 mm on 1 m meshes at the default cap). Edges and corners are rounded by up
to a cell, and the mesh is a little smaller than the file. A mesh a little over
the cap loses far more than the excess (10200 to 3532 triangles at a cap of
5000), because the grid steps in whole cells. A closed shape cannot be reduced
below about a dozen triangles.

A part thinner than a cell is not guaranteed to survive. When decimation would
remove a whole part, leaving material more than two cells from what is left (a
10 mm rod standing beside a block), the load fails and names the cell size;
raise `max_triangles` or simplify the file. A thin part that is only
flattened rather than removed (a 10 mm rod tilted 20 degrees becomes a
zero-thickness ribbon) loads without an error, so compare the logged bounds
and `max_triangles` with your part. Check the bounds in the log line for a
wrong `scale`: a mm file loaded without `scale` is 1000 times too big and
loads cleanly.

Files are refused before they are parsed if they are over 200 MB or hold more
than 500,000 triangles; decimate them first. A mesh is read when the component
is built or reconfigured, so replacing the file at the same path does nothing
until the component is reconfigured (edit its config) or the module restarts;
a new package version changes the path, and so does reconfigure.

A mesh is a surface. The planner does not flag a link that sits wholly inside
a closed mesh, and RDK ignores any pair already touching when a move starts.
Winding and normals do not matter to the planner.

In the simulation a mesh collider has no thickness either, so a body that moves
more than about its half size plus `contact_offset_m` in one physics step
(`speed * physics_dt`) can pass through it; a 0.04 m cube dropped 0.3 m onto a
mesh sphere reaches 2.4 m/s, 40 mm per step at the default 1/60 s. The default
`contact_offset_m` of 0.02 only just covers that, and not faster falls. Measured on CPU dynamics with
31 to 40 mm cubes: with the defaults, every drop up to a fall of about 0.33 m held (20 of 20), while 7 of 20
drops tunnelled at falls of 0.6 to 1.1 m; with `ccd: true`, 0 of 61 drops tunnelled, up to 1.5 m start
heights, on a mesh sphere and a mesh cube (0 of 61 cells of a deterministic grid, not a rate; larger falls,
smaller props, `usd` props and GPU dynamics were not tested). The symptom is a prop that ends up inside or
under the mesh. For props that fall onto a
mesh set `ccd: true` (or `"swept"`) on the prop, spawn props at rest, use a
box, sphere or capsule for a surface things land on, or lower `physics_dt`.

If a move onto a mesh is planned and then fails with `error moving component`,
the arm's start pose already touches the mesh (RDK ignores pairs that touch at
the start while the physics pushes the arm out); move the arm to a pose clear of
the mesh first.

If a mesh obstacle builds but the planner ignores it, RDK failed to read the
geometry and logs that at debug level only. Check that
`robot.get_frame_system_config()` shows the obstacle's frame with a non-empty
mesh.

### arm attributes

`world` (required), one of `asset` / `usd_path` / `prim_path`, plus optional
`position` ([x,y,z] meters), `end_effector_prim` (prim path whose world pose is
reported by `GetEndPosition`, converted to Viam's orientation-vector
convention), `move_timeout_sec`, and `arm_model` as a manifest label for custom
USDs. `max_joint_deg_s` sets one positive finite speed limit, in degrees per
second, for every configured arm joint. It limits how fast latched joint
targets move (`MoveToJointPositions`, `MoveThroughJointPositions`,
`set_joint_targets_radians`): joints move together along the straight
joint-space segment, with the fastest joint running at the limit. It is also
the velocity limit reported to trajectory parameterizers. Streamed trajectories
follow their own timestamps. Gripper joints on an integrated articulation are
unchanged. `drive_stiffness` (N m/rad) and `drive_damping` (N m s/rad) set the
joint drives: one positive number for every joint of this arm (damping may be
0; stiffness must be above 0), or a list in `joint_names` order. The values are
torque gains for force drives and are scaled by joint inertia for acceleration
drives; `dynamics_metadata` reports each joint's `drive_type` (`force` or
`acceleration`). Both can be changed by reconfiguring the arm: the new values
are written to USD and applied live (removing an attribute, or setting it to
`null`, does not restore the authored value until the module restarts; a reconfigure
that changes a gain to `null` logs a warning and keeps that gain in effect. The one
exception is the `ur5e` default: removing `drive_damping` applies that default
again live and logs it, while `null` still keeps the gain in effect). They apply to this arm's joints only (arms can share an
articulation; on an arm with no `joint_names` from config or from a known
asset (`franka`, for one, has none, so its arm is every DOF of the articulation,
fingers included), a gain reaches every DOF of the articulation, which may
include gripper joints, and the module logs a warning once: set `joint_names`
(for `franka`, `panda_joint1` to `panda_joint7`) to restrict it; that also makes
the arm 7 joints, so a 9-value target is then rejected, and on a running arm it
needs a module restart. A list must
have one value per joint the arm drives, else the config is
rejected (at validation when the joint order is known, otherwise at spawn). A
`franka` arm without `joint_names` has 9 joints on a real articulation but 6 in
mock unless `mock_dof` is set, so a list for it can match only one of the two:
use a scalar, or set `joint_names` (or `mock_dof: 9`) so both agree. Gains of a
gripper asset such as `lite6_gripper` or `g2` are never an arm's default), are written to USD so a world reset keeps them, and are
reapplied to the live controller after every reset; `dynamics_metadata`
reports the values in effect. **UR5e default changed:** `ur5e` now defaults to
`drive_damping` `[2000, 2000, 2000, 800, 800, 200]` (keyed by joint name, so a
`joint_names` subset or reorder still gets each joint's own value) and keeps its
authored stiffness. Set `"drive_damping": null` to disable that default. The default applies only to the asset's own USD: with a `usd_path` (a URDF or a custom USD) it is not applied. Changing `usd_path` on a running arm needs a module restart, so removing it live does not start applying the default to the file already loaded. Isaac's UR5e USD authors damping `[21.7, 23.6, 234.5, 90.4, 3.5,
0.25]` against stiffness up to 5e5, so joints ring and moves report "did not
converge ... stuck joints" even at 30 deg/s. Measured with a Robotiq 2F-85 in the
simulation sandbox, this damping passed a rail + UR5e machine-tending cell twice (4 of
4 parts each time; the authored drives stalled every run) and a 12-carton depalletize; a
softer stiffness (20000) sagged 0.9 degrees on the wrist and failed. To get the
old behaviour, set `drive_damping` to the authored values above. Other assets keep their authored
drives unless you set the attributes. `max_joint_deg_s2` sets the
positive finite per-joint acceleration limit reported to trajectory
parameterizers. `is_moving_velocity_threshold_rad_s` sets the per-joint velocity
noise floor used by `IsMoving`; it defaults to `0.01` rad/s and must be finite
and non-negative. `Stop` holds the measured position, except when no
trajectory is running and every joint is within 2° of its current target: then
it keeps the target, so a settled arm doesn't latch drive jitter as its new
pose. Known UR assets default to `wrist_3_link`; `lite6` selects
NVIDIA's integrated gripper variant and defaults to its gripper body.
`uf850_g2` is a UFACTORY 850 with its Gripper G2, shipped with this module
rather than the Isaac content server (`src/isaac_module/assets/uf850_g2`, with
its source and license in `NOTICE.md`); it defaults to `link6`, the flange.
`initial_joint_positions_deg` (known assets or arms with `joint_names`, in that
joint order; degrees for a revolute joint, mm for a prismatic one such as a rail; a value outside the joint's limits is rejected, except that one within 1 degree or 1 mm past a limit is clamped to it with a warning) spawns the arm at that pose instead of zero joints, and a world
`reset` returns it there. An arm attached to another arm's articulation applies
it to its own joints only, leaving the sibling's joints where they are.

`usd_path` can also point at a `.urdf`: the module imports it with Isaac's
URDF importer into a USD in its data directory (`VIAM_MODULE_DATA`), cached by
the URDF's contents, and loads that. Mesh paths resolve relative to the URDF
file. Links stay separate prims under `prim_path` (fixed joints are not
merged), self-collision is off, and joints get position drives tuned like the
importer's joint panel: `urdf_drive: {"natural_frequency": 750,
"damping_ratio": 1.0}` by default (rad/s; stiffness = natural_frequency², or
times the joint inertia for force drives; damping = 2 × natural_frequency ×
damping_ratio, so 1.0 is critically damped). The default gives every joint
562500 per rad (or per m) stiffness and 1500 damping (acceleration drives);
USD stores revolute gains per degree, 9817 and 26.2. On Mabel (humanoid) five
arms track within 0.05° and the lift sags 0.3 mm. Earlier imports wrote the
per-radian numbers into the per-degree USD attributes, so revolute joints were
57× stiffer than `natural_frequency` said (the old default of 100 acted like
757); the cache re-imports with the fixed units. The importer's own default (25 rad/s, damping
from `<dynamics damping>`) lets a humanoid torso sag. URDF
effort limits cap the drive force. The root floats unless `urdf_fix_base:
true`; `fixed_base_link` pins any link instead, at the arm's spawn pose: lift
it by the depth of anything below that link's origin (wheels, feet) with
`position`, or the floor pushes against the pin and the whole articulation
jitters. The first import of a large
robot can take minutes; it is cached, so later starts are fast. Editing meshes next to
the URDF doesn't invalidate the cache: edit the URDF or delete the cached
`urdf-*` directory. Set `max_joint_deg_s` on
URDF arms that carry other limbs (a humanoid torso): an unramped step saturates
the drive and can slam the joint into its limit, where it may stay wedged; a
ramp (e.g. 90) avoids it. A lower `natural_frequency` also avoids it but lets
the joint sag under load, and a smaller `physics_dt` does not help.

`joint_names` (optional, non-empty list of unique strings) names the
articulation DOFs this arm drives, in order. It overrides a known asset's
joints; without it a custom `usd_path`/`prim_path` arm drives every DOF. Names
missing from the articulation fail at startup with an error naming the arm.
Several arms can split one articulation, such as a humanoid's torso, head, and
two arms: one arm (or a base) loads the USD, and the others attach to the same
`prim_path` with no `usd_path`/`asset`. The attaching arms reuse the loader's
articulation, so they don't move its base or reset the scene, and their
`position` is ignored. Each attaching arm needs the loader in its
`depends_on`, so the USD is in the stage before it attaches:

```json
{"name": "torso", "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
 "attributes": {"world": "sim-world", "usd_path": "/robots/vega.usd",
   "prim_path": "/World/vega", "joint_names": ["torso_j1", "torso_j2", "torso_j3"]}},
{"name": "left_arm", "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
 "depends_on": ["torso"],
 "attributes": {"world": "sim-world", "prim_path": "/World/vega",
   "joint_names": ["L_arm_j1", "L_arm_j2", "L_arm_j3", "L_arm_j4",
                   "L_arm_j5", "L_arm_j6", "L_arm_j7"]}}
```

Multi-arm articulations are verified in Isaac Sim 5.0 on a five-arm humanoid
(URDF import): each arm's partial `ArticulationAction` changes only its own
joint targets, and the other arms hold within 0.1°. After every `world.reset()` (the world `reset` command, a
gripper attaching) each arm looks up its joint indices again, and a shared
base's arm joints get their USD drive gains back.

`MoveToJointPositions`, `MoveThroughJointPositions`, and
`MoveThroughJointPositionsStreamed` work today. Streamed trajectories use their
timestamps as simulator time: a physics callback applies each complete
`ArticulationAction`, holds the measured joint positions, and clears measured
joint velocity when the trajectory finishes or the request is cancelled. IK
and motion planning are deliberately left to Viam (the motion service), not
Isaac—the module's job is just to expose the simulated arm.

`GetKinematics` works: every known arm asset (`lite6`, `uf850_g2`, `ur3e`,
`ur5e`, `ur10`, `ur10e`, `ur16e`, `ur20`, `franka`) serves a kinematic model
the module ships, built from its maker's robot description: its joints and
limits, a collision mesh for each link, and each link's 3D model, which
`Get3DModels` serves as GLB so Viam's 3D scene draws the arm as its real shape.
The model's base is the asset's root link (for `ur5e` and `ur20`, turned half a
turn to the controller's base frame, as those assets are spawned) and its end is
the asset's default end effector link. For `lite6` that end is turned half a turn
about z, to the end frame Viam's driver for the real arm serves; `GetEndPosition`
still reports the USD link's own orientation. `franka` serves its model, which
ends at `panda_hand`, once `joint_names` limits the arm to its seven joints. An
arm whose `end_effector_prim` is another link derives its kinematics from the
stage where it can (see below), so that they end there too; otherwise it serves
its asset's model and logs a warning. To serve other kinematics, such as the file
a real arm's module serves, set `kinematics_url` to an SVA `.json` or `.urdf`
(http(s):// or file://); `Get3DModels` then serves nothing, since the 3D
models belong to the shipped model's links. For any other robot set
`kinematics_url` too. With kinematics served, the motion service can plan for
the simulated arm. Module-level `MoveToPosition` still raises - use the motion
service. The models live in `src/isaac_module/assets/kinematic_models` (see its
`NOTICE.md` for sources and licenses) and are rebuilt with
`make kinematic-models`. Drawing them needs a `viam-server` whose components
serve `Get3DModels` (RDK #6902 or newer).

An arm with no `kinematics_url` whose base is a link (a `.urdf` `usd_path`,
or `joint_names` on a shared `prim_path`) derives its kinematics from the live
stage instead, served as URDF: the joints from the link its first joint hangs
off to `end_effector_prim` (fixed joints included, in meters and radians; the
movable ones must be `joint_names`, in order), each URDF joint at the USD
joint's frame on its parent link. Each link's planning geometry is the convex
hull of each of its collision prims (what PhysX collides with: the importer's
`convexHull` approximation), or of each visible prim for a link with no
collision prims (a URDF link with only `<visual>`s); a primitive collider
(cylinder, sphere) counts as its extent box. It is served as a box fitted to
those hulls by default, or with `planning_geometry: "mesh"` as the hulls
themselves, PLY with `GetKinematics`. The base link carries no geometry: it
belongs to the limb above. `visual_models: true` serves each link's visible
prims as an untextured GLB through `Get3DModels`, for the 3D viewer: up to
10,000 triangles a link (~470 KB of GLB), decimated past that by quadric
decimation (with `fast_simplification` installed) or else by vertex
clustering, welded and shaded smooth with creases kept, never a hull. It needs
`trimesh`, which comes with Isaac Sim; without it `Get3DModels` logs a warning
and serves none. Stage units are converted to meters (`metersPerUnit`).

```json
{ "prim_path": "/World/mabel", "end_effector_prim": "/World/mabel/l_hand_mount",
  "joint_names": ["left_arm_1", "left_arm_2", "left_arm_3", "left_arm_4",
                  "left_arm_5", "left_arm_6", "left_arm_7"],
  "planning_geometry": "mesh", "visual_models": true }
```

#### Mounting an arm on another robot

`mount_prim` mounts a known `asset` (or a `usd_path`) on a link of a robot
another arm component already spawned, such as a UR5e on a rail's carriage,
without one URDF holding both robots. The module
references the asset under the mount robot's prim (`/World/rail/<arm name>`),
removes its own articulation root, and fixes the mount link to the asset's root
link (the link its first joint hangs off, or `base_link`), the way a gripper
joins an arm. The asset's joints then appear in the mount robot's articulation
and this arm drives them with the asset's `joint_names`; `initial_joint_positions_deg`
and the known asset's kinematics and `base_yaw_offset_deg` keep working.
`mount_position` (meters) and `mount_orientation_rpy_deg` place the arm's base in the
mount link's USD axes. Make the mount robot's component the arm's Viam frame
parent, so motion plans the combined chain. The frame must equal the mount
pose relative to the mount robot's end frame, in millimeters and the frame's
own orientation: the simulator places the arm from `mount_position` and
`mount_orientation_rpy_deg`, motion plans from the frame, and nothing makes them
agree. The module logs a warning naming both when they differ. For a mount robot
loaded from a known asset (one with a `base_yaw_offset_deg`, or a tool or wrist
link whose axes differ from the end frame), the end frame is not the USD link's
axes, so the frame is not simply `mount_position` and the warning is a prompt to
check, not always an error. `position` and `orientation` are not used, and `prim_path` is rejected with `mount_prim`.
Each joint name of the mounted asset (and of a gripper on it) must be new to the
mount robot's articulation, so one rail takes one UR5e, not two; a duplicate is
rejected with an error. `mount_prim` must be a rigid link (a prim with `UsdPhysics.RigidBodyAPI`), and the
asset's prim path under the mount robot must not already exist. If an arm is
closed and comes back, its authored mount is reused; the module warns when
`mount_prim`, `mount_position` or `mount_orientation_rpy_deg` now differ, and the
new values take effect after a module restart. If the mount fails after the asset
is referenced (a bad `joint_names`, or the handle cannot be built), the module
removes the asset prim, its mount joint and its registrations again. A
differential or skid-steer base (`viam-labs:isaac-sim:base` with `wheel_joints`) can't be a mount
robot yet: in Isaac the mounted arm's joints disturbed the base's spawn pose and
wheel drive, so the module rejects it with an error. Mounting on a swerve or
planar-joint base (`swerve_modules`, `planar_joints`) is untested and not refused.

```json
[
  { "name": "rail", "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
    "attributes": { "world": "sim-world", "usd_path": "/path/to/rail.urdf",
                    "joint_names": ["rail_joint"], "prim_path": "/World/rail",
                    "end_effector_prim": "/World/rail/carriage" },
    "frame": { "parent": "world" } },
  { "name": "ur", "api": "rdk:component:arm", "model": "viam-labs:isaac-sim:arm",
    "attributes": { "world": "sim-world", "asset": "ur5e",
                    "mount_prim": "/World/rail/carriage",
                    "mount_position": [0, 0, 0.05] },
    "frame": { "parent": "rail", "translation": { "x": 0, "y": 0, "z": 50 } } }
]
```

The mount robot is spawned first (the frame parent becomes a dependency). Set
`joint_names` on the mount robot (`["rail_joint"]` above): without it, the robot
takes every joint of its articulation when it is re-created, including the
mounted arm's, and the module logs a warning when it mounts onto such a robot.
Adding a mounted arm resets the world, as attaching a gripper does: every
robot returns to its initial joint positions. The mount
link must be a rigid body of that robot's articulation; renaming the
mounted arm needs a module restart (the module refuses a renamed arm until then).

For timestamped controllers, arm `DoCommand` accepts
`{"command":"set_joint_targets_radians","values":[q0,...,qN]}`. It validates
one finite radians target per arm joint, latches them, and returns immediately without waiting
for waypoint settlement. `get_joint_positions_radians` returns the matching
radian state used by policy clients.

### gripper attributes

`world` and `arm` are required. `lite6_gripper` exposes the gripper already
composed into NVIDIA's `lite6` asset; `robotiq_2f_85` is mounted under a UR
wrist and accepts an optional local mount pose. `g2` drives the Gripper G2
inside the `uf850_g2` arm: 95 mm between the pads open, 0 mm closed, with the
grip point 172 mm past the flange.

```json
{"name": "arm", "model": "viam-labs:isaac-sim:arm", "attributes": {"world": "sim-world", "asset": "uf850_g2"}}
{"name": "gripper", "model": "viam-labs:isaac-sim:gripper", "attributes": {"world": "sim-world", "arm": "arm", "asset": "g2"}}
```

`robotiq_2f_85`, `lite6_gripper` and `g2` each serve a kinematic model the
module ships, built from the maker's robot description: the hand's base and
fingers as links, the fingers on joints that follow one drive joint, a
collision mesh for each link, and each link's 3D model through `Get3DModels`,
so Viam's 3D scene draws the hand and its fingers move with the jaw. The
model's root is the gripper's frame, which sits at the tool center point; the
hand hangs behind it along -z by the asset's TCP offset (134 mm, 83.6 mm and
172 mm), and its jaws open along y. `GetGeometries` is left to `viam-server`, which poses the model's
collision meshes at the current inputs.

`GetCurrentInputs` and `GoToInputs` speak the model's drive joint, not a
0-to-1 closure as they did before these models: radians for the 2F-85
(`robotiq_85_left_knuckle_joint`, 0 open) and the G2 (`drive_joint`), and mm of
finger travel for the Lite6 gripper (`finger_joint1`, 8.9 open to 0 closed). A
value outside the joint's limits is rejected. A motion plan that moves the arm
sends the gripper its own reading back; a 2F-85 or G2 that is holding a part
keeps its grip when it gets one (an input within 2% of its travel). `SetPercentOpen`, `GetPercentOpen`
and the `set_input` DoCommand are unchanged. A `suction` cup and a `joint_names`
gripper have no model and keep the 0-to-1 input.

With the default mounting the 2F-85's jaws open along the gripper frame's y
axis. A grasp planner that assumes they open along x closes them across the
wrong side of a part, so configure it for y or turn its grasps 90 degrees about
the tool's z axis.

`suction` is a vacuum cup for picking parts from the top (a depalletizer, a
conveyor pick, a gantry sorter). It mounts like the `robotiq_2f_85`: under the
`parent_prim` link (default `<arm>/wrist_3_link`) at an optional
`local_position` (m) and `local_orientation_rpy_deg`, with the tool axis along
the mount frame's +z. The module authors a small cylinder with collision on
there, so it shows in Isaac, and `GetGeometries` and the kinematics serve it as
a box behind the gripper frame's origin.

That origin is wherever the gripper's Viam `frame` puts it; the module does not
move it. Set the frame translation to the cup tip, which is `local_position`
plus `cup_height_m` along the tool z. For a cup mounted at `local_position`
`[0, 0, 0.05]` with `cup_height_m` `0.02` and no rotation, the frame is
`"translation": {"x": 0, "y": 0, "z": 70}` (mm) in the parent arm's frame.
Without it the served box sits `cup_height_m` too far back and motion planning
puts the tip in the wrong place.

| attribute | default | meaning |
| --- | --- | --- |
| `cup_radius_m` | `0.02` | cup radius |
| `cup_height_m` | `0.02` | cup length from the mount to the tip |
| `reach_m` | `0.01` | how far past the tip a part's surface may be and still be picked |
| `max_payload_kg` | none | a part heavier than this is not picked |
| `suction_backend` | `"native"` | `"native"` uses Isaac's surface gripper; `"weld"` uses the module's own search and fixed joint (see below) |
| `coaxial_force_limit_n` | none | native only: pulling the part off along the cup axis with more than this force releases it |
| `shear_force_limit_n` | none | native only: sliding the part sideways with more than this force releases it |

With no force limit set, a hold is effectively unbreakable (1e6 N).
`reach_m`, `max_payload_kg` and the force limits apply on reconfigure. The cup's size and mount
are authored into the stage once, so changing them logs a warning and needs a
module restart; until then `GetGeometries` keeps serving the cup as authored.

**Changed default:** a #58 suction config with no `suction_backend` now runs on
the native backend. The first time such a cup is created the world is reset
(see below), Isaac chooses the part instead of the weld backend's entry-surface
search (no 2 mm penetration tolerance, no lower-name tie-break), and when the
part Isaac chooses is over `max_payload_kg`, `Grab` returns `false` where the
weld backend would have tried the next candidate. Set `suction_backend: "weld"`
to keep the #58 behaviour.

By default (`suction_backend: "native"`) the cup runs on Isaac's own
`isaacsim.robot.surface_gripper` extension, which the module enables the first
time a suction gripper is created. The module authors an Isaac `SurfaceGripper`
prim under the cup, with one attachment-point joint at the cup tip (body0 is
the parent link, the cup axis is the joint's forward axis, all six axes locked).
`reach_m` is the gripper's max grip distance and the force limits are its
coaxial and shear limits. `Grab` closes the gripper and waits while it is
closing, retrying for 0.25 s; it returns `true` if the extension attached a
part and `false` if none was in reach by then. Isaac decides which part it
attaches to, so the entry-surface search below does not apply. The module then
accepts the part only if it is a movable prop declared in the world's `props`
(not `fixed`, not a kinematic body) and within `max_payload_kg`; otherwise it
opens the gripper again and `Grab` returns `false`. `meta.held_prop` comes from
the extension's gripped objects. If the extension, its Python binding or its schema cannot be
imported (the binding moved in Isaac 6.1), or the gripper cannot be created, the module logs a warning and uses
the `"weld"` backend instead. Creating the native gripper resets the world (the
extension registers its SurfaceGripper prim when the simulation starts), so
arms return to their default pose and held parts are released. The extension's hold breaks when a force limit is
exceeded, and `IsHoldingSomething` then reports `false`.

With `suction_backend: "weld"`, `Grab` looks for the free rigid prop that the
cup's axis enters nearest the tip:
the surface where the axis enters the prop's collider box has to be between 2 mm
inside the tip and `reach_m` past it (a tip buried deep inside a large collider
does not match). Equal distances go to the lower prop name. Sphere and capsule
colliders are tested as their bounding boxes. A prop qualifies if it is not
`fixed`, has a rigid body that is not kinematic, and is within
`max_payload_kg`. The rigid body is the prop's own prim if it has `RigidBodyAPI`,
else the single descendant that does; a `usd` prop that is scenery, or whose
body is ambiguous, is skipped. If a prop qualifies, `Grab` welds that body to
the parent link with a `UsdPhysics.FixedJoint` (excluded from the articulation,
as Isaac's surface gripper does), placed so the part does not move, and returns
`true`; the arm carries the part's mass physically. Otherwise it returns
`false`.

The payload is checked against the body's `MassAPI` mass in Isaac, or the
prop's configured `mass` where that is not authored. When `max_payload_kg` is
set and neither is known, the prop is still picked and `IsHoldingSomething`
reports `meta.payload_unknown: true`; it is `false` otherwise.

`Open` and `Stop` release the part (the native backend opens the gripper; the
weld backend removes the joint). `IsHoldingSomething` reports whether the
gripper is holding a part (it ignores `sensorless`), `meta.held_prop` names the prop, and
there are no `jaw_*` keys because the cup is binary. `GetCurrentInputs` is `[1]`
while holding and `[0]` otherwise, and `policy_metadata` reports
`gripper_mode: binary`. A world reset, or moving the held prop with
`set_prop_pose` or `park_props`, releases it first. The cup only picks props
declared in the world's `props`.

Mock mode ignores `suction_backend` and runs the weld backend's search from the mock arm's fixed end pose and does not
move the prop. Mock cube props are rigid bodies; a mock `usd` prop is one only
when it has a `mass` or `rigid_body: true`, and `kinematic: true` excludes it.

```json
{"name": "gripper", "model": "viam-labs:isaac-sim:gripper", "attributes": {"world": "sim-world", "arm": "arm", "asset": "suction", "parent_prim": "/World/arm/wrist_3_link", "local_position": [0, 0, 0.05], "local_orientation_rpy_deg": [0, 0, 0], "cup_radius_m": 0.025, "reach_m": 0.01, "max_payload_kg": 2.0}}
```

`sensorless` is an optional boolean, defaulting to `false`. When `false`,
`IsHolding` retains the simulator's contact/stall detection. When `true`,
`IsHolding` reports whether a closed grip command is active; `Open`, `Stop`, and
non-closed input commands clear that state; it does not depend on contact
forces. If the physics backend fails a contact-force read, the simulator logs a
warning once, keeps the last known forces, reports the failure as
`contact_forces_error` in the `IsHoldingSomething` meta, and `firm_grasp` stays
false until reads succeed again. Set `sensorless: true` for the Lite6
to match the production gripper. The module logs a warning when a
`lite6_gripper` is configured without it.

Lite6 policy controls are binary. `Open`, `Grab`, `GoToInputs` (exactly the
jaw's open or closed position, 8.9 or 0 mm; anything between keeps the last
command), and binary `set_input` latch an open/closed target and return
immediately, matching the production driver's command timing. `GetCurrentInputs`
reports the measured finger position in mm, which is what poses the fingers in a
3D scene. A jaw that is commanded to leave an end is never reported exactly at
it, so a motion plan that sends the reading back does not undo the command. Position-capable
grippers accept any position in their drive joint's range, and any value in
`[0,1]` for `set_input`.

Internally, Isaac still simulates continuous jaw position and contact. After
bilateral fingertip contact, the Lite6 gripper switches its drive to a continuous
2 N closing effort applied every physics step. The next jaw command clears that
effort and restores the configured position gains.

The Lite6 gripper accepts `jaw_layout`: `narrow`, `middle_positive_y`,
`middle_negative_y`, or `wide` (the default, matching NVIDIA's asset). The two
middle layouts are intentionally named in the gripper's local Y axis for this
simulator spike; the physical module can replace that convention with
plug-relative names once the deployed mounting orientation is measured. The
layout rotates each visual bracket and its compound contact colliders together;
the served kinematic model and 3D models are the same for every layout (the
maker's fingers, not the brackets). `jaw_layout` does not
automatically update the configured TCP frame. For this Lite6 simulator model,
planner Y is opposite the USD gripper-body Y. Set `frame.translation` X to `0`
and Z to `83.6` mm, and select Y explicitly with the layout:

| `jaw_layout` | Planner TCP Y (mm) |
| --- | ---: |
| `narrow` | 0 |
| `wide` | 0 |
| `middle_positive_y` | -5.6 |
| `middle_negative_y` | +5.6 |

`lite6-sim-real-mapping.json` selects the symmetric `wide` layout with zero
planner TCP Y offset. The real-robot frame remains unchanged.

For direct `DoCommand` callers, `set_input` accepts only `0` or `1` on Lite6;
position-capable grippers accept any finite value in `[0,1]`. Both forms latch
the target without waiting for settlement. `set_input` is deprecated in favour
of `SetPercentOpen` and logs a warning on its first use; it still works.

Position-capable grippers also implement `SetPercentOpen` / `GetPercentOpen`
(`0` = closed, `1` = open, the inverse of the input scale). `SetPercentOpen`
waits for the jaw like `GoToInputs`, and `IsMoving` is true meanwhile; a newer
`SetPercentOpen` or `Stop` ends the one in flight. `GetProperties` reports
`percent_open_supported: false` for the binary `lite6_gripper` and `suction`.
`SetPercentOpen`, `GetPercentOpen` and `GetProperties` need viam-server 1.19.0 or
later; earlier servers (cloud simulations run 1.18.x today) answer
`UNIMPLEMENTED` for every gripper. `SetPercentOpen` toward a target the fingers
cannot reach because an object is in the way waits for the jaw and times out;
use `Grab` to close on an object.

A hand whose fingers are already joints of the arm's USD (e.g. the Franka hand
on RidgebackFranka) needs no preset: replace `asset` with `joint_names`
(first is the drive joint; the rest are driven to the same target),
`open_position` and `closed_position` in the joints' native units
(`position_unit`: `m` default, or `rad`). `drive_stiffness` / `drive_damping`
(default 2000 / 100) override the USD's finger gains, which can be stiff
enough to squeeze a held object out (RidgebackFranka ships 1e7 and 1200 N).
`holding_tolerance` and `tcp_offset_m` are optional. Such a hand serves no
kinematics: `GetGeometries` returns the links hanging below the arm's
`end_effector_prim` link (palm, fingers), each as the convex hulls of its
collision prims (PLY) in the gripper's frame at the fingers' current pose, and
the motion planner reads them from there. Preset
grippers keep their jaw box.

```json
{ "arm": "franka", "joint_names": ["panda_finger_joint1", "panda_finger_joint2"],
  "open_position": 0.04, "closed_position": 0.0 }
```

### force_torque attributes

A six-axis wrist force-torque sensor, compatible with
`viam-labs:mujoco-sim:force_torque` so MuJoCo cell configs and scripts port
unchanged. It reads PhysX's incoming joint force for the tool's mount link: the
wrench the arm transmits to the gripper, what it holds and what it touches. The
mount is the gripper's fixed joint (the Robotiq's `WristFixedJoint`) when it is
a link of the arm's articulation: a fixed joint from the last arm link, directly
or through other fixed joints (an adapter plate), preferring `WristFixedJoint`,
then the nearest. If several fixed joints tie, the first in stage order is used
and the log warns; set `joint` to choose one. The chosen joint is logged at
startup. Otherwise the arm's last joint, which also
carries the last arm link's weight. It adds no mass or geometry. The arm needs
`end_effector_prim`.

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `arm` | string | Yes* | the frame parent | The arm component to measure. Set the frame's `parent` to the same arm, with no translation or orientation. |
| `filter_s` | float | No | `0.02` | Low-pass time constant in simulator seconds, applied on every physics step. `0` reads the latest raw step value. |
| `force_noise_n` | float | No | `0` | Force noise, a standard deviation in N on each axis. |
| `torque_noise_nm` | float | No | `0` | Torque noise, a standard deviation in N·m on each axis. |
| `seed` | int | No | `0` | Seeds the noise so a run repeats. |
| `joint` | string | No | the gripper mount joint, else the arm's last joint | Measure the incoming force of this joint's child link instead. The end effector must be fixed to that link: a joint that moves relative to the end effector (a finger or wrist joint) is not supported. |
| `mock_mass_kg` | float | No | `0` | Mock mode only: a tool of this mass hangs from the flange. |

`GetReadings` returns `force` `{x, y, z}` in N and `torque` `{x, y, z}` in N·m
of the tool on the flange, in the arm's end-effector frame (z out of the
flange) and about its origin, minus any tare, plus `tared`. A hanging gripper
reads its weight along +Z. Readings error until the arm is in the scene.
`DoCommand` `{"command": "tare"}` returns `{"tared": true}` and later readings
subtract the current one; `{"command": "untare"}` returns `{"tared": false}`.
With no gripper mount the measured link includes the arm's last link, so tare to
read the tool alone; that tare holds for the pose it was taken in, since the last
link's weight rotates with it. `world.reset()` restarts the filter and keeps the tare.

```json
{
  "name": "wrist-ft",
  "type": "sensor",
  "model": "viam-labs:isaac-sim:force_torque",
  "frame": { "parent": "my-ur5e" },
  "attributes": {
    "world": "sim-world",
    "arm": "my-ur5e",
    "force_noise_n": 0.1,
    "torque_noise_nm": 0.005
  }
}
```

Use it with an arm that has `"asset": "ur5e"` and a `viam-labs:isaac-sim:gripper`
(`robotiq_2f_85`, the default) naming the same arm.

### camera attributes

`world` is required. Prefer the component's standard `frame` for placement;
without a frame, legacy `position` plus `target` (aim-at point) or
`orientation_rpy_deg` can create and orient a camera. Conflicting frame and
legacy pose fields are rejected. `width`/`height` default to 640x480 and
`near_clip_m` defaults to 0.01 m so close-range robot views are not clipped. A
wrist-mounted camera uses `parent_prim` plus a non-world standard frame. The pick
examples place it outside the tool envelope while centering it on gripper Y.

Frame pose, `target`, `fov_deg`, and `near_clip_m` updates apply live when no
episode is being captured. Changing `prim_path`, `parent_prim`, `width`, or
`height` requires restarting the module. Camera changes are rejected during
native or CosmosWriter episode capture.

`depth: true` (restart to change) also serves a depth image and point clouds.
`get_images` returns sources named `color` and `depth` (`image/vnd.viam.dep`),
matching the RealSense module and what `detections-to-segments` expects;
RGB-only cameras keep a single `<name>` source, and honors `filter_source_names`; `get_point_cloud`
returns a PCD in meters in the camera's frame. `max_depth_m` (needs `depth`,
must be > 0) drops points beyond that range and zeroes those pixels in the depth
image. `depth_first: true` (needs `depth`) returns `depth` before `color`, for
consumers that decode only the first image, such as `obstacles-depth`.
`get_properties` reports `supports_pcd` and the pinhole intrinsics
(`width_px`, `height_px`, `focal_x_px`, `focal_y_px`, `center_x_px`,
`center_y_px`). Without `depth`, `get_point_cloud` is not implemented.

`noise` adds RealSense D4xx-like sensor noise to what the camera serves (`get_image`,
`get_images`, `get_point_cloud`). It is off unless `"enabled": true`, and it applies
live. Sensor noise is applied only to what the camera serves; episode captures read the
sim directly and carry none of it. With `pose_mm`/`pose_deg`, though, the sim camera itself
sits at the moved pose, so anything that reads it sees that pose.

- **Depth:**
  - axial noise in disparity, correlated over a `grid_px` window, so
    σz = z² · `subpixel` / (f · `baseline_mm`);
  - flying pixels at depth edges;
  - the IR shadow beside near objects, along `baseline_axis`;
  - random and dark-pixel holes (`hole_p`, `dark_p`, `dark_level`);
  - `min_range_mm`/`max_range_mm`.
- **Colour:** shot and read noise after a slight blur (`shot`, `read`, `blur_px`).
- **Reproducibility:** with the same `seed`, each camera's noise sequence repeats from
  start-up.
- **Placement error:** `pose_mm`/`pose_deg` place a fixed camera off its configured
  pose by an error drawn once: an offset (`pose_mm` per axis) and a small rotation whose
  components about the three world axes, roll included, are N(0, `pose_deg`); draws are
  clipped at 3σ. The sim renders from the true pose and the frame system keeps the
  configured one, so the frame is slightly wrong as it is on a real cell. A camera
  oriented through the standard `frame` (Z out of the lens) is the case that matches a
  real cell's calibration error. A `target` camera also works (the sim gets the rotated
  look-at orientation instead of a moved target, so a straight-down camera does not
  flip), but its clouds are returned in Isaac's world axes (see the point cloud
  note below). `pose_deg` is at most 30, so the reported `angle_deg` (at most
  3σ·√3, about 156° at the cap) is always the actual rotation, which stays under 180°.
  A camera needs a position and an orientation (frame orientation,
  `orientation_wxyz`, `orientation_rpy_deg` or `target`; an identity frame
  orientation counts as unset); `parent_prim` cameras are not supported. DoCommand `{"command": "noise"}` reports
  `dx_mm`/`dy_mm`/`dz_mm`, `rx_deg`/`ry_deg`/`rz_deg` (about the world axes) and
  `angle_deg`.
- **Validation:** whole-number keys (`seed`, `grid_px`, `flying_px`, `dark_level`,
  `shadow_sign`) accept `2` or `2.0`; non-numbers, out-of-range values (probabilities
  outside 0-1, `flying_px` > 100, `blur_px` > 20, `pose_deg` > 30, `min_range_mm` at or
  above `max_range_mm`) are rejected when the config is validated.

The defaults are a D455 at 1280×720. For a D435, set `baseline_mm` to 50 and
`min_range_mm` to about 280. See `src/isaac_module/noise.py` for every key; an
unknown key is rejected.

```json
"noise": {"enabled": true, "seed": 7, "baseline_axis": "y", "pose_mm": 8, "pose_deg": 0.4}
```

**Breaking change / migration:** a fixed camera oriented through the standard
`frame` now uses Viam's camera convention, Z out of the lens (X right, Y down),
matching real cameras and Viam's `obstacles_depth`; this is the same optical
convention parented cameras' copied frames already use. Previously the frame was
read in Isaac's world camera axes (X forward, Z up). Re-express those
orientations: a camera that used to have identity orientation (looking along
world +X, level) now needs orientation vector `(1, 0, 0)` with theta `-90`
degrees:

```json
"frame": { "parent": "world", "orientation": { "type": "ov_degrees",
  "value": { "x": 1, "y": 0, "z": 0, "th": -90 } } }
```

An identity/default frame orientation is treated as unset for fixed cameras (so
`target` and translation-only frames keep working); set a non-identity
orientation to orient the camera via the frame.

Cameras placed with `target`, legacy `orientation_rpy_deg`/`orientation_wxyz`,
or `parent_prim` are unaffected by the convention change. Check local sim
configs such as the `lite6-sim-real-mapping.json` templates.

A camera's point cloud is returned in the axes Isaac posed it with, and Viam
places it using the component's frame. That only lines up when the camera's
orientation comes from the standard frame (fixed cameras) or the camera is
parented through a frame (`parent_prim` plus a non-world frame parent). Cameras
placed with `target` or legacy `orientation_*` / `local_orientation_rpy_deg`
attributes have a look-at or legacy rotation Viam's frame system doesn't know
about, so both `obstacles_depth` and `obstacles_pointcloud` will place their
obstacles rotated. Orient such cameras with the standard frame instead.

### lidar attributes

`world` and `sensor` are required. `sensor` is a preset:

| `sensor` | type | native rate |
|---|---|---|
| `rplidar_s2e` | 2D (planar) | 10 Hz |
| `ouster_os1_32` | 3D, 32 beams | 10 Hz |
| `robosense_vega` | stand-in for the Dexmate Vega's RoboSense; currently the OS1-32 | 10 Hz |

`get_point_cloud` returns a PCD of the latest scan in meters in the lidar frame
(axes X forward, Z up, not the camera optical axes); there are no images.
`min_range_m` / `max_range_m` drop returns outside that range. `rate_hz` is a
publish rate by decimation: scans land on rendered frames, so it is "at most"
the requested rate (and at most the world's render rate, `1 / rendering_dt`; the
module logs a warning when `rate_hz` is higher), and it cannot exceed the
preset's native rate (rejected at validation). Place it with the standard `frame`. With `parent_prim` the lidar
moves with that prim and the frame is relative to it, so `frame.parent` must be
the component the prim belongs to, not `world` (rejected).

| change | takes effect |
|---|---|
| `sensor`, `parent_prim` | restart the module |
| `frame`, `min_range_m`, `max_range_m`, `rate_hz` | live |

```json
{
  "name": "base-lidar",
  "model": "viam-labs:isaac-sim:lidar",
  "type": "camera",
  "frame": { "parent": "my-jetbot", "translation": { "x": 0, "y": 0, "z": 150 } },
  "attributes": {
    "world": "sim-world",
    "sensor": "rplidar_s2e",
    "parent_prim": "/World/my_jetbot/chassis",
    "max_range_m": 12,
    "rate_hz": 5
  }
}
```

### scale attributes

A platform scale, with the same contract as `viam-labs:mujoco-sim:scale`. `world`
and `size_m` (`[x, y, z]` meters) are required; `color` (`[r, g, b]`, 0 to 1,
default `[0.6, 0.6, 0.62]`) and `mock_weight_kg` (what a mock-mode scale reads,
default 0) are optional. Place it with the standard `frame`, parent `world`: the
frame is the centre of the platform's **top face**, and the platform is a box of
`size_m` below it (the frame's orientation tilts it).

`GetReadings` returns `weight_kg` (minus the tare) and `stable` (the weight moved
less than 5 g over the last 0.3 s). The weight is the normal contact force from
the dynamic props on the platform, divided by g, filtered with a 0.1 s time
constant, so a parcel reads stable about a second after it lands.
`DoCommand {"command": "tare"}` sets the tare to the current weight and returns
`{"tare_kg": ...}`; a world reset restarts the filter and keeps the tare.

viam-server never asks a sensor for its geometry, so give the frame the
platform box or the motion planner can't see the scale. When the frame has no
geometry the module logs the one to paste. The platform is also published to the
[world state store](#world-state-store), so the 3D scene shows it.

The scale weighs the world's **dynamic props**, not every contact: a fixed prop,
a `usd` prop with no dynamic rigid body (on its root or a descendant), a body added
with `add_usd`, or anything else that isn't a configured world prop adds nothing,
where `viam-labs:mujoco-sim:scale` weighs any contact. The list of props is read
when the scale is created. The module sets a zero sleep threshold on those bodies only, so that a parcel
left on the platform keeps reading its weight, and puts back the threshold
authored before (or clears it) when the last scale weighing a body is removed.
Adding, editing or removing an `obstacle` component while a scale exists marks
the scale's contact view stale and the scale re-initializes it on its next read;
the world is not reset, so arms, props and suction are untouched. If that
re-initialize fails, the obstacle edit still succeeds and the scale retries on
each step. If the physics
view goes stale, `GetReadings` returns an error after 30 consecutive physics
steps without a contact reading rather than the last weight.

The platform is a kinematic box, so adding a scale (or changing its size or
frame) re-authors it and resets the world, which puts every prop back at its
spawn pose. A `color` change shows in the 3D scene (the world state store) at once, but
the platform's Isaac prim keeps its colour until viam-server restarts. A reconfigure creates a new scale, so it zeroes the tare. The prim
stays in the stage after the scale is removed: it still collides with props but
is no longer in the motion planner's world. The
platform can't be moved with `set_prop_pose` or `park_props` (they refuse it);
change the scale's frame instead.

```json
{
  "name": "scale",
  "api": "rdk:component:sensor",
  "model": "viam-labs:isaac-sim:scale",
  "frame": {
    "parent": "world",
    "translation": { "x": 0, "y": 550, "z": 450 },
    "geometry": { "type": "box", "x": 350, "y": 350, "z": 450, "translation": { "x": 0, "y": 0, "z": -225 } }
  },
  "attributes": { "world": "sim-world", "size_m": [0.35, 0.35, 0.45] }
}
```

### range_sensor attributes

A cone of PhysX raycasts cast when you read it, reporting the nearest hit as
`distance` in meters (like RDK's ultrasonic sensor). Same attributes and
readings as the MuJoCo module's `range_sensor`. A sensor on a base is placed with
a `frame` whose parent is the base: translation in mm, orientation in the base's
chassis link axes (+X forward, +Y left, +Z up), the same axes the wheeled bases
use. Isaac wheeled-base frames stay at the spawn, so the sensor is
attached to a prim and rides with it: `parent_prim` defaults to the frame
parent base's `chassis_link` under its `prim_path` (an `asset` base defaults to
the asset's chassis link, else `chassis`; swerve bases default to `base_link`).
A base made from `usd_path` / `prim_path` with no `chassis_link` has no moving
body to default to, so the config errors: set `chassis_link` on the base or
`parent_prim` on the sensor. The frame is read in that prim's axes;
`parent_prim_rpy_deg` rotates it first. A MuJoCo base frame is +X right, +Y
forward: keep a MuJoCo sensor frame unchanged by setting
`"parent_prim_rpy_deg": [0, 0, -90]`, or convert it (an offset `(x, y, z)` is
`(y, -x, z)` here, and the orientation turns -90 degrees about z). The frame
parent is a dependency, so the sensor builds after its base. The sensor's +X is
the cone axis, so a frame with no orientation points the cone forward.

A base's chassis link can sit off its root (the Jetbot's is about 42 mm behind it), so a sensor mounted on it sits that far from where the frame system places it; see
[item 3, Heights, under Porting a viam-mujoco-sim base config](#porting-a-viam-mujoco-sim-base-config).

A frame whose parent is the world is the sensor's world pose, as in MuJoCo:
`parent_prim` defaults to `/World` and the pose is taken in that prim's frame.
With a world frame and an explicit `parent_prim`, the frame is ignored (the
module logs a warning); place the sensor on that prim with `local_position` /
`local_orientation_*`. A sensor mounted on `/World` has no robot of its own, so
its rays report every hit.

To mount on a specific link of a base or arm, set `parent_prim` and
`local_position` / `local_orientation_rpy_deg` (or `local_orientation_wxyz`);
these win over the frame. `parent_prim` is required unless the frame's parent is
a base or the world.

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `frame` | frame | No | | Mount pose relative to a base (see above). |
| `parent_prim` | string | Unless `frame.parent` is a base or the world | the base's chassis prim, or `/World` for a world frame | Prim the sensor is mounted on: a link of a base or arm, or a world-fixed Xform. Rays ignore the rigid bodies of that prim's own robot (those under its articulation root, plus those joined to its body); with no articulation, only the prim's subtree. |
| `parent_prim_rpy_deg` | [r, p, y] | No | `[0,0,0]` | Rotation from the frame's axes into the prim's axes; `[0,0,-90]` keeps a MuJoCo base frame (+Y forward). |
| `local_position` | [x, y, z] m | No | from `frame`, else `[0,0,0]` | Sensor origin in the parent prim's frame. |
| `local_orientation_rpy_deg` | [r, p, y] | No | from `frame`, else `[0,0,0]` | Sensor orientation in the parent prim's frame; the sensor's +X is the cone axis. |
| `local_orientation_wxyz` | [w, x, y, z] | No | from `frame`, else identity | Same as a quaternion; wins over `local_orientation_rpy_deg`. |
| `cone_deg` | float | No | `20` | Full cone angle, at least 0 and under 180. `0` is a single ray along +X. |
| `rings` | int | No | `2` | Rings of rays around the axis ray. Ring `i` sits at `i / rings * cone_deg / 2` off the axis. |
| `rays_per_ring` | int | No | `8` | Rays per ring, evenly spaced, the first toward the sensor's +Y. `rings * rays_per_ring` is at most 10000 (every ray is a raycast per reading). |
| `range_min_m` | float | No | `0.02` | At least 0. Nearer hits read as `range_min_m`. |
| `range_max_m` | float | No | `4` | The reading when nothing is hit within range. |
| `mock_distance_m` | float | No | `range_max_m` | Mock mode only: the reading, clamped to the range. |

Numeric attributes must be finite. `GetReadings` returns `{"distance": <m>}`;
`DoCommand` returns `{}`; reading while the simulation is paused returns an
error rather than a distance. All attributes apply live. A level cone sees the
floor if it is mounted low: pitch the sensor up by about half the cone, or use
`cone_deg: 0`.

```json
{
  "name": "bumper",
  "model": "viam-labs:isaac-sim:range_sensor",
  "type": "sensor",
  "frame": {
    "parent": "my-jetbot",
    "translation": { "x": 60, "y": 0, "z": 20 }
  },
  "attributes": {
    "world": "sim-world",
    "cone_deg": 0,
    "range_max_m": 1.5
  }
}
```

The frame is in the chassis link's axes (60 mm forward along +X, and with no
orientation the cone points forward), and the base's `chassis_link` supplies
the mount prim.

### photo_eye attributes

A through-beam photo-eye with the MuJoCo module's `photo_eye` attributes and
readings. The beam starts at the frame's origin and runs along its +X. It is
sampled in a physics callback on every physics step (not at read time), so a
parcel that passes between two reads is still counted; `GetReadings` returns the
latest state; it raises while the simulation is not playing or before the first
physics step, as `range_sensor` does. It reuses `range_sensor`'s mounting, own-robot exclusion and
raycast.
A base's chassis link can sit off its root (the Jetbot's is about 42 mm behind it), so the eye sits that far from where the frame system places it; see
[item 3, Heights, under Porting a viam-mujoco-sim base config](#porting-a-viam-mujoco-sim-base-config).

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `range_m` | float | No | `2` | Beam length, finite and above 0. |
| `mock_blocked` | bool | No | `false` | Mock mode only: the beam starts blocked (not counted). |

`GetReadings` returns `blocked` (something within range), `distance_m` (to the
hit, or `range_m`) and `count` (times the beam became blocked since configure or
reset; a beam already broken at the first step counts once). `DoCommand`
`{"command": "reset"}` zeroes `count` and returns `{"count": 0}`; a user
`reset` of the world zeroes it too, and clears `blocked`. A reset triggered by
another component spawning leaves `count` and `blocked` alone.

`frame.parent` is `world` (or no frame): the frame is in world coordinates and
the eye excludes nothing but itself, so it sees everything in the beam's path.
Otherwise the parent must be a component that stands for a prim: a base, or a
component whose attributes name a world prop (`prop`) or a `prim_path`. The
frame pose is relative to that prim, in its axes (for a base, the chassis
link's: +X forward, +Y left, +Z up; `photo_eye` has no `parent_prim_rpy_deg`, so
convert a MuJoCo base frame: an offset `(x, y, z)` is `(y, -x, z)` and the
orientation turns -90 degrees about z), and the eye never sees that prim's subtree
(for a base or an articulated parent, its whole robot, as in `range_sensor`).
This approximates MuJoCo's "ignores its parent and everything attached below
it": Isaac has no kinematic-tree attachment for props, so objects fixed to the
parent by a physics joint are excluded but objects merely placed under it in the
USD hierarchy are excluded only if they are under the prim's path. A component
that is only a world prop (not a Viam component) cannot be a frame parent, since
viam-server resolves frame parents among components. An `obstacle` component
names no prim, so it cannot be a frame parent either. `local_position` and
`local_orientation_*` are ignored: the frame places the beam.

Looking across a conveyor, with the eye framed on the belt so the rails and belt
are not in the way:

```json
{
  "name": "eye",
  "model": "viam-labs:isaac-sim:photo_eye",
  "type": "sensor",
  "frame": {
    "parent": "belt",
    "translation": { "x": -250, "y": -400, "z": 30 }
  },
  "attributes": { "world": "sim-world", "range_m": 0.5 }
}
```

Here `belt` is a component whose `prop` (or `prim_path`) is the conveyor's prim.
An arm cannot be the frame parent (the beam would mount on the arm's root while
Viam places the frame on its end effector).

This module has no conveyor belt component yet, so the MuJoCo parcel-sort
config's `frame.parent: "belt"` is not available. Until it has one, use the
world-framed equivalent: `frame.parent: "world"` with the beam's pose in world
coordinates (translation in mm, any orientation, e.g. `ov_degrees` yaw 90 to
point +X across the belt). A world-framed eye excludes nothing, so it sees the
belt's own rails if the beam crosses them; keep the beam above them.

### Policy execution

Policy execution is provided by the separate
`awinter:arm-policy:policy` generic component. It depends on this module's
world, arm, gripper, and camera resources but runs in its own lightweight module
process; the Cosmos/OpenPI inference server remains external. See
`../arm-policy/awinter_arm-policy_policy.md` for its configuration and command
contract. `lite6-config.json` shows the two modules wired together.

### Lite6 policy dynamics calibration

Calibrate the Lite6 simulator-only dynamic profile against the loaded Isaac
articulation before changing its versioned limits:

```sh
python3 examples/measure_lite6_dynamics.py <machine-address> \
  --output runs/live/lite6-dynamics-measurement.json
```

The measurement records 20 Hz positions, achieved velocity and acceleration,
tracking error, overshoot, stop displacement, and the articulation's available
drive/controller fields across three safe poses. Its separate physical reference
is the UFACTORY Lite6 Hardware Manual V2.6.0 (joint motion: 180 deg/s and
1145 deg/s²); physical values never authorize policy execution.

`lite6-integrated-gripper-sim-v2` comes from the 2026-09-17 Isaac 5.0 run of
that command. The loaded articulation reported per-joint drive stiffness,
damping, and effort but no explicit velocity or acceleration caps. Across all
three transitions every joint achieved at least 0.593 rad/s and 8.242 rad/s²;
the simulator-only profile therefore uses conservative uniform limits of
0.5 rad/s and 8.0 rad/s². The archived 30m and 60m raw chunks peak at
7.502/9.642 rad/s and 143.247/157.329 rad/s² respectively, so both old
rejections were genuine rather than provisional-limit false positives. The
time parameterizer preserves all 32 waypoints in 152 and 146 samples (7.6 s
and 7.3 s) at 20 Hz; the unchanged workspace gate still rejects any waypoint
whose FK falls below the configured floor.

### base attributes

`world` (required), `asset` (`jetbot` or `jackal`, which bring wheel defaults) or
`usd_path`/`prim_path` plus the wheels. `max_linear_mps` / `max_angular_rps`
scale `SetPower` and also cap `SetVelocity`, `MoveStraight` and `Spin` on every
base, including the Jetbot and planar-joint bases (**behaviour change:** these
were uncapped before; set the two attributes higher for faster moves). A differential or skid-steer base drives its wheel joints
through the articulation's velocity targets; a swerve or planar-joint base
(below) uses its own attributes.

| Attribute | Default | Meaning |
|---|---|---|
| `wheel_joints` | the asset's | `[left, right]` joint names, one wheel a side. |
| `wheels` | the asset's | `{"left": [...], "right": [...]}`: every joint on a side gets that side's wheel speed (a skid-steer's four wheels). MuJoCo's attribute of the same name; not with `wheel_joints`. |
| `wheel_radius`, `wheel_base` | asset's, else 0.05, 0.3 | Wheel radius and track in meters. For `jackal` (and a `usd_path` base given neither) they are read from the stage when the base is built: the track from where the wheel joints sit in the chassis link, the radius from the wheels' collision geometry; if that fails the asset's numbers are used and a warning is logged. Set either to override. |
| `kinematics` | `"differential"` | `"differential"` or `"ackermann"`. |
| `min_turning_radius_m` | | Required with `"ackermann"`: the tightest turn at the base origin. `SetVelocity` and `SetPower` clamp \|yaw rate\| to \|linear speed\| / radius, a turn with no linear speed does nothing, sideways motion (`linear.x`) is rejected, `Spin` fails and `GetProperties` reports the turning radius. It limits the diff-drive command, as in MuJoCo: the wheels don't steer. |
| `planning_geometry` | `"box"` | What `GetGeometries` serves: `"box"`, one box around the robot's collision geometry, found on the stage when the base is built, in the base's frame axes (the chassis link's own axes: x forward for a ROS-style link, y left, z up, about the chassis link's origin), in mm. Only links held to the chassis by fixed joints count; wheels, casters, arms and anything fixed onto them are left out. `"mesh"` is not implemented and is rejected. Swerve and planar-joint bases serve no geometry. |
| `forward_axis` | the asset's, else `"+x"` | The chassis link's forward axis (`"+x"`, `"-x"`, `"+y"`, `"-y"`); sets the axis `MoveStraight` measures progress along. A `"-x"` or `"-y"` link drives forward on negative wheel speeds, so both the linear and the angular command are negated (left and right are the vehicle's own sides). |
| `chassis_link` | the asset's (`chassis`; `base_link` for `jackal`) | The link under `prim_path` the markers ride on and the wheels and footprint are read from. |
| `closed_loop` | `true` for a skid-steer, else `false` | Whether `MoveStraight` and `Spin` are closed on the chassis link's world pose. Unset, a base with more than one wheel joint on a side closes them and a one-wheel-a-side base (the Jetbot) stays open loop; `true` / `false` force either. It can be changed on a live reconfigure when the chassis link was found at build time (the base then holds its pose); with no chassis link, `closed_loop: true` needs `chassis_link` and a module restart. `kinematics` and `min_turning_radius_m` also apply live. |

`jackal` is the Clearpath Jackal from the Isaac asset server
(`/Isaac/Robots/Clearpath/Jackal/jackal.usd`): a four-wheel skid-steer, wheels
`front_left`/`rear_left` on the left and `front_right`/`rear_right` on the
right. It stands in for MuJoCo's `clearpath_husky` when porting a mobile-nav
config (Isaac Sim 5.0's asset server has no Husky): a Husky config's
`"asset": "clearpath_husky"` becomes `"asset": "jackal"`, and a Jackal is
smaller and slower than a Husky (0.508 x 0.430 m against 0.990 x 0.571 m), so
set `max_linear_mps` and `max_angular_rps` for the limits you want. A car-like
vehicle such as MuJoCo's `car-nav.json`:
`"kinematics": "ackermann", "min_turning_radius_m": 0.8`.

#### Porting a viam-mujoco-sim base config

The MuJoCo base's frame is on the floor under the chassis, +Y forward, and a
`+X`-forward base is turned a quarter turn left so an identity frame faces
world +Y. Here the frame's orientation goes straight onto the chassis link, so
**an identity frame faces world +X** (the Jetbot and Jackal drive along their
link's +x; the spawn is unchanged so existing configs keep working), and the
`GetGeometries` box is served in those same axes.
When moving a MuJoCo config:

1. **Heading.** To face the way the MuJoCo config did, add a 90 degree yaw to
   the base's frame: `"orientation": {"type": "ov_degrees", "value": {"x": 0, "y": 0, "z": 1, "th": 90}}`.
   The children's frames compose with it, so they turn with the base.
2. **Children (lidars, cameras).** A child's frame is read in the chassis
   link's axes (x forward, y left, z up), not the MuJoCo base's (x right, y
   forward): a MuJoCo offset `(x, y, z)` is `(y, -x, z)` here, and an
   orientation is turned by -90 degrees about z first. A camera that sets
   `parent_prim` can instead keep its MuJoCo frame and set
   `"parent_prim_rpy_deg": [0, 0, -90]` (the sim then mounts it right, but the
   frame system still reads the frame in the base's axes); a lidar has no such
   attribute, so give it the converted frame. `parent_prim` is the chassis link
   (`/World/<base>/base_link` for `jackal`).
3. **Heights.** MuJoCo's z is from the floor. The box and a child's z here are
   from the chassis link's origin (Jackal `base_link`, near axle height), so
   subtract that height from a MuJoCo z.
   The base's own frame is where its root prim spawns, and the chassis link
   need not sit there: the Jetbot's link is about 42 mm behind its root, and a
   base settles onto the floor from its spawn height. A child mounted on the
   link (a range sensor, a photo-eye) therefore sits that much off from where
   the frame system places it; read the link's pose with a `movement_sensor`
   on it when that matters.
4. **The box.** `GetGeometries` serves the chassis box in the frame's own axes
   (the chassis link's, x forward), about the link's origin and not the floor,
   so it matches the simulated chassis in the frame system. A MuJoCo box is
   x right, y forward: a config that relied on that long side being along y
   needs its length read along x here.
5. **Attributes.** `max_angular_dps`, `wheel_radius_m` (wheeled bases),
   `move_timeout_margin_sec`, `chassis`, `drive` and `mjcf` are refused at
   validation rather than ignored: use `max_angular_rps`, `wheel_radius`,
   nothing, `chassis_link`, `closed_loop` (`drive: "ideal"` has no equivalent)
   and `asset`/`usd_path`.

MuJoCo's `husky-lidar.json` (a base `husky` with `"asset": "clearpath_husky"`,
`"drive": "wheels"` and a lidar at `{"x": 0, "y": 250, "z": 420}` mm under it)
becomes, for a Jackal with its chassis origin 0.1 m up:

```json
{
  "name": "husky", "api": "rdk:component:base", "model": "viam-labs:isaac-sim:base",
  "frame": {
    "parent": "world",
    "orientation": {"type": "ov_degrees", "value": {"x": 0, "y": 0, "z": 1, "th": 90}}
  },
  "attributes": {"world": "sim-world", "asset": "jackal", "max_linear_mps": 1.0, "max_angular_rps": 1.5}
},
{
  "name": "lidar", "api": "rdk:component:camera", "model": "viam-labs:isaac-sim:lidar",
  "frame": {"parent": "husky", "translation": {"x": 250, "y": 0, "z": 320}},
  "attributes": {
    "world": "sim-world", "sensor": "rplidar_s2e",
    "parent_prim": "/World/husky/base_link"
  }
}
```

(The lidar offset `(0, 250, 420)` becomes `(250, 0, 320)`: forward 250 mm,
and 420 mm above the floor is 320 mm above the chassis origin.)

A skid-steer slips when it turns, so wheel speed alone doesn't give the
distance or angle commanded (a Jackal open loop moved 345 of 400 mm and turned
26 of 90 degrees). With `closed_loop`, `MoveStraight` drives at the requested
speed until the distance travelled along its starting heading reaches the
target, and `Spin` until the (unwrapped) yaw change does, slowing over the last
stretch; both then stop, and fail with a stall error if the base makes no
progress for 3 s or with a timeout error if the sim is paused. `SetVelocity`
and `SetPower` stay open loop: a skid-steer under-turns there, as MuJoCo notes
for its Husky in `wheels` drive.

`markers` adds visual-only colored squares (no collision) that ride on the
base, e.g. fiducials a camera finds to place objects on it. Each is `{name,
color: [r, g, b] 0-1, position: [x, y, z]}` in meters in the chassis link,
with optional `size_m` (default 0.03) and `thickness_m` (0.002).
`chassis_link` names that link under the base prim (`chassis` for `jetbot`).

```json
"markers": [
  {"name": "front", "color": [1, 0.85, 0], "position": [0.05, 0, 0.08]},
  {"name": "rear", "color": [0.9, 0, 0], "position": [-0.05, 0, 0.08]}
]
```

Holonomic mode: `planar_joints: [x, y, yaw]` drives those joints of the
articulation an arm on the same `prim_path` loads, instead of wheels, and
`linear.x` strafes. Add that arm to `depends_on`. For mobile manipulators like
RidgebackFranka whose base moves through virtual joints off a floating root,
set `fixed_base_link` on that arm (`"world"` there) so the root is fixed to the
world, and give it `kinematics/ridgeback_planar.urdf` as `kinematics_url` so an
arm parented to it in the frame system follows the base. Arms report prismatic
joints in millimeters and revolute joints in degrees.

#### Swerve

Swerve mode drives a robot on its own wheels: `swerve_modules` lists each
module's steering and wheel joints of the articulation an arm on the same
`prim_path` loads (add that arm to `depends_on`). Every physics step each module
turns to its share of the body velocity (v + ω × r, r the steer axis from the
chassis) and its wheel rolls at that speed. A module turns the short way and
reverses its wheel rather than steering past 90°, steers to the commanded angle
(never to the measured one, which wobbles), and drives only its aligned share
while it turns. Moving without turning holds the heading the base set off on, so
direction changes don't twist it.

```json
{
  "name": "mabel-base", "model": "viam-labs:isaac-sim:base", "type": "base",
  "depends_on": ["torso"],
  "attributes": {
    "world": "sim-world", "prim_path": "/World/mabel",
    "swerve_modules": [
      {"steer_joint": "fl_steer", "drive_joint": "fl_drive"},
      {"steer_joint": "fr_steer", "drive_joint": "fr_drive"},
      {"steer_joint": "b_steer", "drive_joint": "b_drive"}
    ],
    "wheel_radius_m": 0.038, "forward_axis": "-x",
    "max_linear_mps": 0.5, "max_angular_rps": 1.0
  }
}
```

| attribute | |
|---|---|
| `swerve_modules` | `[{steer_joint, drive_joint}, ...]`, at least two. Module positions and wheel directions are read from the stage at spawn (the joints' frames at steer 0), so any steer angle the robot starts at is fine |
| `wheel_radius_m` | required |
| `forward_axis` | the robot file's forward: `+x` (default, ROS), `-x`, `+y`, `-y` |
| `chassis_link` | the link the modules are fixed to, under `prim_path`; its pose is the base's pose. Default `base_link` |
| `max_linear_mps`, `max_angular_rps` | clamp `SetVelocity` (the linear part as one vector) and scale `SetPower`. Defaults 0.5, 2.0; must be positive. A move asked to go faster runs at the limit and logs it once |
| `wheel_drive_damping` | the wheels' velocity drive gain, N·m·s/rad (default 10): the torque per rad/s of speed error, up to the joint's effort limit |

Same API as the other bases: `SetVelocity` takes `linear.y` forward mm/s,
`linear.x` right mm/s and `angular.z` left deg/s; `SetPower` the same in
[-1, 1]. `MoveStraight` and `Spin` are closed loop on the chassis pose: they
brake onto the target along the start heading (holding it), and fail if the
base makes no progress for 3 s of sim time (blocked), on `Stop`, a new
command or a world reset, or when the sim doesn't finish them within a
generous wall-clock budget (paused). A world reset also clears a stopped base's
brake and held heading.

A stopped base brakes each wheel where it stopped (a velocity target pulling it
back, like a 100 N·m/rad spring), so a shove or the lift's reaction doesn't
roll it away. DoCommand `{"command": "status"}` reports each module's steer
angle (measured and commanded), wheel angle and speed, and drive gains;
`{"command": "set_velocity", "linear": {"x": 300}, "angular": {"z": 0},
"duration_s": 2}` holds a `SetVelocity` for that much sim time and then stops,
for clients whose `SetVelocity` is stopped when the call's session ends; it
returns early, without stopping, when another motion command replaces it, and
when the base stops.

Joint drives: steer joints keep the position drives the URDF import gave them.
At attach the module makes each drive joint a **force** velocity drive,
stiffness 0 and `wheel_drive_damping`, with 0.01 kg·m² joint armature, and
resets the world once so PhysX rebuilds the articulation with them (it reads a
drive's type only then). That reset returns the robot to its spawn pose, clears
the targets of arms already attached to it (they hold their reset pose), and
puts props spawned before the base back at their spawn poses; configure the
base at boot rather than mid-session. Why: the URDF
import writes acceleration drives, whose gain is scaled by the joint's own
inertia (a wheel's ~1e-4 kg·m²), so the wheels had no torque; and a wheel that
light under a 40 kg robot is a mass ratio the contact solver can't resolve, so
without armature the wheels skidded and the base slid instead of rolling (spins
stalled). The USD gets the gains too, where angular drive gains are per
**degree** (damping × π/180), so later resets keep them.

The robot must float on its wheels: load it with no `urdf_fix_base` and no
`fixed_base_link`, with wheel colliders, at a spawn `position` that puts the
wheels on (or just above) the floor. The frame system does not follow a
wheeled base: frames for the robot's arms and cameras are static, so parent
them to `world` at the spawn pose and expect them to be right only there (the
same limitation viam-mujoco-sim has).

### Floating props, thrusters and movement sensors

Any dynamic prop can float: give it a `mass` and a `buoyancy` block, and put
`water` on the world so there is a surface. Every physics step the module sums
buoyancy, hydrodynamic drag and the thrusters attached to that body into one
wrench and applies it through PhysX, so the prop heaves, rolls, pitches and
yaws like a boat and collides with other props (docks, pilings) like anything
else in the stage. `motor` components push a body, `movement_sensor`
components read one, and both name it by prop (or, with Isaac, by `prim_path`
for any rigid-body prim already in the stage).

Body frame: +X forward, +Y left, +Z up, origin at the prop's origin (a cube's
center). The world's +X is east and +Y north for the movement sensor's GPS and
compass.

```json
{
  "name": "sim-world", "model": "viam-labs:isaac-sim:world", "type": "generic",
  "attributes": {
    "water": { "level_m": 0, "size_m": 300, "depth_m": 6 },
    "props": [
      { "name": "boat", "type": "cube", "size": 1, "scale": [1.0, 0.6, 0.3],
        "position": [0, 0, 0.1], "mass": 20, "color": [0.9, 0.9, 0.85],
        "buoyancy": true },
      { "name": "piling", "type": "cube", "fixed": true,
        "position": [5, 5, 0.5], "scale": [0.3, 0.3, 2] }
    ]
  }
},
{
  "name": "left-thruster", "model": "viam-labs:isaac-sim:motor", "type": "motor",
  "attributes": { "world": "sim-world", "prop": "boat",
                  "position": [-0.45, 0.25, -0.1], "max_thrust_n": 49 }
},
{
  "name": "right-thruster", "model": "viam-labs:isaac-sim:motor", "type": "motor",
  "attributes": { "world": "sim-world", "prop": "boat",
                  "position": [-0.45, -0.25, -0.1], "max_thrust_n": 49 }
},
{
  "name": "nav", "model": "viam-labs:isaac-sim:movement_sensor", "type": "movement_sensor",
  "attributes": { "world": "sim-world", "prop": "boat",
                  "origin": { "latitude": 40.7858, "longitude": -73.9846 } }
}
```

#### prop `buoyancy` block

`"buoyancy": true` takes every default from the prop (a cube's `size * scale`
and its `mass`); an object overrides:

| key | default | notes |
|---|---|---|
| `size_m` | cube `size * scale` | `[length, width, height]`; required for a `usd` prop, whose root prim must already carry `RigidBodyAPI` (the configured `mass` is applied to it) |
| `waterplane_area_m2` | length × width | sets the rest draft (`mass / (density * area)`); a catamaran is smaller than its footprint |
| `points` | the four corners at ±L/4, ±W/4 | `[[x, y], ...]` body-frame sample points; each is a water column that pushes up by how deep that point sits, which is what gives roll and pitch restoring moments |
| `bottom_z_m` | −height / 2 | body-frame z of the underside |
| `water_level_m` | world `water.level_m` | |
| `water_density` | `1000` | kg/m³ |
| `linear_damping` | `[2, 20, 150]` | surge, sway, heave N·s/m |
| `quadratic_damping` | `[4.5, 60, 80]` | surge, sway, heave N·s²/m² |
| `angular_damping` | `[5, 5, 3]` | roll, pitch, yaw N·m·s |
| `angular_quadratic_damping` | `[2, 2, 8]` | roll, pitch, yaw N·m·s² |

The defaults suit a ~1 m unmanned surface vessel: with two 49 N thrusters a
20 kg box tops out near 4.5 m/s. The world's `get_prop_pose` / `set_prop_pose`
/ `park_props` commands work on a floating prop (`set_prop_pose` also stops it),
which is how a docking attempt is reset to a known approach.

#### A real marina from OpenStreetMap

`examples/osm_marina/osm_to_props.py` turns OSM pier, marina and coastline
ways into world props: fixed piers get a raised deck on pilings with a wave
screen, floating docks sit at the waterline, unnamed floating ways become
finger piers, and the coastline becomes a seawall. It anchors the sim's
+X east / +Y north frame at the marina polygon's centroid and prints that as
the `origin` for a `movement_sensor`, so `GetPosition` reports real lat/lon.
`79th-street-boat-basin.osm.json` is the input for Manhattan's 79th Street
Boat Basin (A, B and C docks, ~50 finger piers), fetched from the OSM map
API and filtered to waterfront features.

#### motor (thruster) attributes

`world` and `prop` (or `prim_path`) are required. `position` (meters, body
frame, default the origin) is where it pushes and `direction` (body frame,
default `[1, 0, 0]`) which way at full forward power. `max_thrust_n` (default
20) is the push at full forward power, `reverse_thrust_n` (default
`max_thrust_n`) at full reverse, and `max_rpm` (default 3000) only scales
`SetRPM` and the odometry: the thruster has no encoder, so `GetPosition`
integrates the commanded rpm in simulator time, and `GoFor` / `GoTo` wait on
that odometry (not the wall clock), so they stay correct when Isaac runs
slower than real time and time out if it is paused. The physics step that
reaches a `GoFor` target cuts the thrust itself, so two thrusters commanded
together (a `MoveStraight` on the base) stop on the same step instead of
whenever each RPC handler next polls, which would yaw a light hull several
degrees at the end of every straight run. `SetPower` is the real control. Two
thrusters either side of the centerline steer by differential thrust, and
`rdk:builtin:wheeled` drives them as a `base` for the app's control tab and
the navigation service.

#### movement_sensor attributes

`world` and `prop` (or `prim_path`) are required. `origin` (`{latitude,
longitude, altitude_m}`) is the geographic location of the sim world origin,
so `GetPosition` reports real lat/lon with world +X as east and +Y as north.
`GetLinearVelocity` is in the world frame (m/s), or in Viam base axes (+Y
forward, +X right, taking the body's +X as forward) with `velocity_frame:
"base"`, as wheel-odometry consumers such as nav-stack SLAM expect; `GetAngularVelocity` (deg/s)
and `GetLinearAcceleration` (m/s²) are in the body frame, the latter as
IMU-style specific force (+9.81 on z at rest; `include_gravity: false` for
pure motion); `GetCompassHeading` is the bearing of the body's +X axis
clockwise from north; `GetOrientation` is the body's world orientation.
`position_noise_m`, `heading_noise_deg` and `velocity_noise_mps` add gaussian
noise (`seed` fixes the stream). `GetReadings` returns all of it plus
`sim_position_m`, `yaw_deg` and `speed_mps`.

### spawner attributes

Feeds box parcels onto an infeed spot, as a sensor. It mirrors
`viam-labs:mujoco-sim:spawner` (same classes, draws, readings and commands) and
answers `viam:workcell-components` `box-detect`'s readings and commands.

```json
{
  "name": "feed", "api": "rdk:component:sensor", "model": "viam-labs:isaac-sim:spawner",
  "attributes": {
    "world": "sim-world",
    "spawn_pose": {"position": [0.0, -0.6, 0.8], "yaw_deg": 0},
    "interval_s": 5, "seed": 42,
    "classes": [
      {"name": "small", "weight": 2, "size_m": [0.1, 0.15], "mass_kg": [0.4, 0.8]},
      {"name": "large", "size_m": [[0.22, 0.3], [0.18, 0.24], [0.14, 0.2]], "mass_kg": [2.5, 3.0],
       "color": {"min": [0.55, 0.4, 0.25], "max": [0.8, 0.62, 0.42]}}
    ],
    "despawn": [{"center": [0.6, 1.5, 0.25], "size": [1.0, 1.0, 0.5]}]
  }
}
```

| Name | Type | Required | Default | Description |
|---|---|---|---|---|
| `world` | string | Yes | | The world component's name. |
| `spawn_pose` | object | Yes | | The infeed spot: `{"position": [x, y, z], "yaw_deg": 0}`, meters. `position` is the surface under the parcel; a parcel's underside rests on it. |
| `classes` | list | Yes | | Parcel classes (at least one): `name`, `weight` (1), `size_m` (`[low, high]` for every side or one range per axis), `mass_kg` `[low, high]`, `color` (`[r, g, b]` or `{"min", "max"}`; default `[0.6, 0.45, 0.3]`), `friction` (1). |
| `interval_s` | float | No | `4` | Sim seconds between parcels. The first comes at once. |
| `pool_size` | int | No | `12` | The most parcels live at once. |
| `seed` | int | No | random | The same seed gives the same parcels, again after a world `reset`. Unseeded, one seed is drawn per spawner name and kept across reconfigures. |
| `start_paused` | bool | No | `false` | Wait for `resume`. |
| `despawn` | list | No | `[]` | Boxes `{"center", "size"}` in world meters. A parcel whose centre enters one, or that falls below z = -0.5 m, returns to the pool. A box that contains `spawn_pose` is refused. |

Differences from the MuJoCo spawner: there is no conveyor component in this
module yet, so `conveyor` is refused ("conveyor components aren't available in
this module yet; use spawn_pose") and the infeed spot is `spawn_pose`. A class
never "does not fit", so `spawn` never returns that reason. Parcels are named
`<spawner>_<i>`.

The pool is `pool_size` dynamic cube props authored when the spawner is
created (one internal world reset, like any late-authored prim), registered
like world props, so `set_prop_pose`, `get_prop_pose`, the world state store
and rays see them. Isaac invalidates its live physics views when
physics-relevant USD (scale, mass, friction, kinematic, collision) is edited
while the simulation plays, so the spawner never does that at run time. Each
pool slot draws its class, size, mass, colour and friction once, when the pool
is authored and again on a user world `reset` (inside the reset, so its
`world.reset()` rebuilds the views). A spawn takes the next free slot in a
seeded order, so **a slot's size is fixed between user resets** (the MuJoCo
spawner draws per spawn); the same seed gives the same slots, order and
parcels. Successive spawns walk through that order (each slot in turn, so
class weights hold across a pool, even when parcels leave one at a time). Parked parcels stay dynamic, at rest on the
ground in a grid 50 m out in x (one 200 m lane in y per spawner, spaced wider
than the largest parcel), so they never touch each other or another spawner's
so a fixed cell sensor does not see them. They are real bodies on the ground, though, so a driving base or a long-range lidar in a default-environment world can reach them. The default ground plane is a collision
half-space, so parcels are not parked below it; a world with no default ground
plane (`isaac_default_environment: false`, a `usd_stage` or `water`) gets a
static shelf (`<spawner>_shelf`) at z = -50 m instead (a `usd_stage` world that
brings its own ground plane gets the shelf too: the module only knows about its
own default plane). Slots left over when
`pool_size` shrinks stay parked in their own grid cells. Spawning and
despawning teleport the cube (pose and zero velocities through the tensor
API) and drop it on the spot at rest, turned up to 10 degrees. Time is sim
time, advanced in a physics callback. Parcels appear in the world state store
only while live. Creating a spawner, or reconfiguring it so its slots change (classes, sizes,
mass, friction, seed, or a larger pool size), resets the world: arms and props go back to
their defaults (live parcels of other spawners are kept). A colour-only change
is applied without a reset, and so are an `interval_s` change and a smaller `pool_size` (the park grid keeps its size). A reconfigure that fails (for example, a bigger pool whose new prop names clash with an existing world prop) leaves the running spawner as it was.
A scale, or a Lite6 gripper, weighs or feels only the props that existed when
it was created, so list the spawner in its `depends_on` (or create the spawner
first). A parcel held by a suction gripper is released before it is parked
(`set_prop_pose` does this for any teleport).

A user `reset` of the world returns every parcel to the pool and restarts the
timer and the random stream. The slots are fixed per seed, so a user reset
re-parks and restarts with the same parcels; it redraws them only if the seed
changed. An internal reset (another component spawning) keeps live parcels
where they were (their last physics-step pose) and the timer running, but
zeroes their velocities. Reconfiguring the spawner returns its parcels to the pool and
reuses the authored prims. Readings and commands:

| `GetReadings` key | Meaning |
|---|---|
| `spawned`, `active`, `paused`, `pool_exhausted`, `seconds_until_next` | Spawns since the last reset, live parcels, paused, no free parcel, sim seconds to the next. |
| `enabled`, `box_present`, `interval_seconds` | `box-detect`'s: not paused, a parcel on the spot, `interval_s`. |

| `DoCommand` | Returns |
|---|---|
| `{"command": "spawn", "force": false}` | `{"spawned": name}`, or `{"spawned": null, "reason": "infeed occupied" \| "pool exhausted"}`. `force` spawns onto an occupied spot, as in the MuJoCo spawner (the new parcel lands in the occupant). |
| `{"command": "pause"}` / `{"command": "resume"}` | `{"paused": bool}` |
| `{"command": "clear"}` | `{"cleared": n}` |
| `{"command": "get_parcels"}` | `{"parcels": [{name, class, pose: {position, orientation_wxyz}, size, mass_kg}]}` |
| `{"take": true}` | `{"taken": bool}`: the parcel on the spot returns to the pool. |
| `{"reset": true}` | Spawns one now, as `spawn`. |

## Pick-and-place fragment

The `isaac-sim-pick-and-place` fragment (source in
`fragments/pick-and-place.json`) is a ready-made scene: a UFactory
Lite 6 (`pick-arm`) with symmetric wide jaws (`pick-gripper`), a red 31.3 mm
cube (`pick_block`), a flat blue pad, and wrist cameras. The cube width is
halfway between the wide layout's 22.4 mm closed gap and 40.2 mm open gap. The
wrist camera and planner TCP are centered on the gripper Y axis.
`park_props` restores the cube to its configured parking pose.
`examples/scripted_pick.py` deterministically samples a reachable pose and
applies it with `set_prop_pose`.

Props are configured on the world with the `props` attribute (cubes or USD
references, fixed or dynamic). Cube dimensions are `size * scale`; optional
`static_friction` and `dynamic_friction` default to `1.0`. See the fragment for
the configuration shape.

Run one deterministic top-down pick through the configured machine's normal
world, gripper, and built-in motion APIs. CosmosWriter output is an explicit
boolean opt-in and requires native episode capture:

```sh
VIAM_API_KEY=... VIAM_API_KEY_ID=... \
  python3 examples/scripted_pick.py <machine-address> --seed 42 \
  --episode-output-dir runs/demo --cosmos-output
```

The included `pick_block` is the default target. Run three seeds serially while
watching the scene camera:

```sh
export VIAM_API_KEY=...
export VIAM_API_KEY_ID=...
for seed in 54 55 56; do
  python3 examples/scripted_pick.py localhost:8080 --disable-webrtc \
    --seed "$seed"
done
```

The action resets `pick_block`, randomizes the wrist's starting point, plans the
centering approach, and opens and settles the gripper before episode capture
starts. All random values use independent streams derived from the episode seed,
so an episode is reproducible and adding one noise source does not perturb the
others.

| Action point | Default noise |
|---|---|
| Start position | Gaussian XYZ; standard deviation 10% of waypoint Z |
| Centering midpoint | Gaussian XYZ; standard deviation 10% of waypoint Z |
| Centering arrival | Gaussian XYZ; standard deviation 5% of waypoint Z |
| Descent midpoint | Gaussian XY; standard deviation 5% of waypoint Z; exact Z |
| Correction-plane arrival | Gaussian XY with 1 cm standard deviation; exact Z; Gaussian yaw with 15° standard deviation |
| Grasp height | Seeded uniform sample from 1.252–1.565 cm |
| Lift destination | Gaussian XYZ; standard deviation 10% of waypoint Z |

The noisy arrival, yaw correction, and position correction all occur at the
pre-grasp clearance plane, 5 cm above grasp height. After correction, one exact
vertical move descends between the open jaws to the grasp pose. Pass
`--no-noise` to disable every row above and use `PickConfig.grasp_height_m`
exactly. The first captured stage begins with centering motion. Every
non-grip-only arm subtask turns its `DoPlan` joint path into a
zero-boundary-velocity TOPP-RA trajectory using the arm's reported velocity and
acceleration limits, samples targets at 20 Hz, and sends one complete batch
through `MoveThroughJointPositionsStreamed`. For compatibility with older arm
modules that omit acceleration metadata, the script uses a conservative
60 degrees per second squared fallback.

Centering and the two-waypoint approach to the correction plane each total at
least 2.2 seconds (33 frames at 15 Hz). Yaw and position corrections each run
for at least 0.183 seconds. The final 5 cm vertical descent runs for at least
0.733 seconds. The grasp subtask closes until the simulator reports a firm
grasp, waits another 0.25 simulator seconds, then streams either the successful
lift or the closed-jaw miss retreat. `--gripper-settle-sec` is the maximum
simulator-time close wait; a timeout is treated as a missed grasp. The wait
also ends as soon as the jaw has moved and stopped without latching (a
closed-jaw miss), and the open wait ends as soon as the jaw stops; a gripper
that does not implement `IsMoving`, or whose `IsMoving` never reports motion,
keeps the full fixed wait, so real-robot runs behave as before. Gripper time
does not count toward the arm-motion duration guarantee. A successful lift
starts the labeled `hold still` stage, which captures a full 33-frame action
chunk before the episode ends.
Simulator physics pauses while plans are computed, so planning latency does not
produce idle capture frames. The included pick fragment caps the arm at 30
degrees per second and 60 degrees per second squared; changing
`max_joint_deg_s` applies live, without restarting the module: adding,
changing or removing it takes effect on the next move (a move already under way
continues at the new limit, or straight to its target once the limit is
removed). Changing `max_joint_deg_s2` updates the value reported in
`dynamics_metadata` and to trajectory parameterizers; the simulator does not
enforce it.

The firm-grasp signal is reported in `IsHoldingSomething` metadata independently
of sensorless binary `IsHolding` semantics. It exits nonzero when the verified
outcome is failure.
Use `--yaw-offset-deg` if the asset's jaw axis is rotated relative to the block's
long axis.
The pick region is defined relative to the arm base and transformed through
`<arm>:base` into world coordinates once per machine connection. Moving or
rotating the configured arm frame therefore moves the generated target region
without script constants tied to a particular table layout.

Set the simulator world attribute `capture_rate_hz` to control synchronized
episode capture; it defaults to 15 Hz and must be positive, finite, and exactly
representable by the configured `physics_dt`. By default the simulator renders
once per capture sample (`rendering_dt = 1/capture_rate_hz`) rather than every
physics step, since frames between samples are never read.

`batch_picks.py` records per-attempt `started_at`, `wall_time_sec`, and
`home_move_sec` in `run.json`, and each attempt's `result.timing` breaks the
pick down by phase (`phases_sec`), per streamed move (`moves`, with the planned
trajectory duration beside the wall time it took), gripper waits, and simulator
seconds elapsed, so throughput changes can be measured directly:

```sh
python3 -c 'import json,statistics; a=json.load(open("runs/demo/run.json"))["attempts"]; w=[x["wall_time_sec"] for x in a if "wall_time_sec" in x]; print(len(w), "episodes, mean wall", round(statistics.mean(w),2), "s")'
```

With `--episode-output-dir`, the action captures joint position, velocity and
command, end-effector pose, gripper command and observation state, and the
fixed and wrist RGB cameras at `capture_rate_hz` of simulator time. Set
`--fixed-camera-2 third-cam` to capture an optional second fixed view; its
default is empty, so existing two-camera runs are unchanged. Episode schema v3
records the episode-level `task` and contiguous, end-exclusive frame ranges for
three scripted stages: center above the block, rotate-and-descend to the
pre-grasp pose, and final descent/grip/lift. The final descent uses one linear
Cartesian move with the pre-grasp and grasp poses at the same yaw, reducing the
risk of a rotating jaw contacting the block. Every annotated stage contains at
least 33 frames, enough to yield a 32-action training window. Set
the task with `--task`; it defaults to `Pick up the block`. Lite6 gripper
command/state remain binary `0=open`, `1=closed`; continuous jaw physics is not
policy state.
Encoding and Parquet writes use a bounded worker queue. Each episode is written
under `.<episode-id>.partial` and renamed to `<episode-id>` only after
`samples.parquet`, every configured camera MP4 (`fixed.mp4`, `wrist.mp4`, and
optional `fixed_2.mp4`), and `manifest.json` close successfully; a dropped or
inconsistent sample fails the episode and leaves the partial directory unpublished.

`scripted_pick.py` treats `--episode-output-dir` as a run root: native output
goes under `runs/demo/episodes/<episode-id>` and, with `--cosmos-output`, its
CosmosWriter output goes under `runs/demo/cosmoswriter/<episode-id>`. It does
not create `run.json`; use `batch_picks.py` for the complete resumable
dataset-run path.

`--cosmos-output` attaches one multi-render-product CosmosWriter pipeline to
dedicated render products for `--fixed-camera`, `--wrist-camera`, and the
optional `--fixed-camera-2`. It requires `--episode-output-dir` and writes the
matching sibling tree to `<run-root>/cosmoswriter/<episode-id>`; CosmosWriter
files are never written into the native episode directory. Native and
CosmosWriter finalization remain independent. Clips are written under `fixed/`,
`wrist/`, and, when configured, `fixed_2/`, each with a `clip_0000/` directory.
The contiguous `{rgb,depth,edges,segmentation,shaded_seg}_NNNN.png` sequences
are authoritative. After CosmosWriter drains and closes, every modality is
deterministically encoded from those PNGs as H.264/yuv420p at the episode
capture rate; the PNGs remain in place. Successful finalization returns every configured role
in `cosmos_paths`. Mock mode rejects the option.

The manifest derives the arm model, canonical joint names, gripper model, and
gripper mode from the instantiated component assets; callers do not supply
embodiment labels.

Custom capture clients pass `task` to `start_episode`, then await
`mark_episode_stage` with the next stage task at each boundary. The first mark
starts at frame 0. A later mark keeps capturing the completed state until the
current stage reaches 33 frames, then closes that range and starts the next
stage; the simulator thread remains unblocked while the command waits.
`stop_episode` similarly pads the final stage before closing it at
`sample_count`.
Native camera encoding forces a closed-GOP H.264 IDR at every recorded stage
start. CosmosWriter finalization applies the same stage boundaries to every
role and modality, allowing downstream stage clips to be remuxed without
decoding or re-encoding.

Generate a numbered, resumable run through one machine connection:

```sh
python3 examples/batch_picks.py localhost:8080 runs/picks-001 \
  --disable-webrtc --count 100 --start-seed 1000 --noise-fraction 0.6 \
  --upload-dataset-id <dataset-id> --upload-part-id <part-id>
```

`batch_picks.py` derives CosmosWriter output from its positional run directory:

```text
runs/picks-001/
├── run.json
├── episodes/
│   └── 000000/
│       ├── manifest.json
│       ├── samples.parquet
│       ├── fixed.mp4
│       └── wrist.mp4
└── cosmoswriter/
    └── 000000/
        ├── fixed/clip_0000/{rgb,depth,edges,segmentation,shaded_seg}.mp4
        └── wrist/clip_0000/{rgb,depth,edges,segmentation,shaded_seg}.mp4
```

`run.json` records every attempt and `episodes/000000`, `000001`, ... contain
finalized native episodes. New batch runs use schema 5. `--noise-fraction`
accepts a value from 0 through 1 and defaults to `0.6`; each episode's seed
deterministically selects whether that episode receives action noise, so resume
and count expansion preserve all previous selections. Every attempt records its
resolved `noise` boolean. The persisted configuration stores `cosmos_output` and
`noise_fraction`, never a caller-selected CosmosWriter root. With
`cosmos_output: true`, matching CosmosWriter episodes are written to
`cosmoswriter/000000`, `cosmoswriter/000001`, ..., preserving the fixed and
wrist `clip_0000` layouts above. A resumed command must use the same schema-5
configuration, including `--noise-fraction`, except that `--count` may increase
to append more episodes. Decreasing `--count` or changing another setting is
rejected.

`--upload-dataset-id` has the machine upload each finalized native episode to
that Viam dataset as `episode-<episode-id>.zip`. The upload runs inside the
module (`stop_episode`), next to the episode files, using the API key and
machine part ID viam-server provides to the module, so the computer running
`batch_picks.py` needs no extra credentials or filesystem access. Uploads use
component type `generic` and the `--world` component name, are tagged with the
run directory name, `isaac-episode`, and any `--upload-tag` values, and are
retried a few times before being reported as failed. Use `--app-url` if the
machine belongs to a non-production app host.

Each attempt in `run.json` records its upload `file_id` and size, or the upload
error. Resuming asks the module to retry failed uploads (`upload_episode`) and
skips episodes already uploaded to the same dataset; resuming with upload flags
on an existing run uploads its already-finalized episodes. The command exits
nonzero if any upload failed.

When episode files are written on the machine and are not visible from the
computer running `batch_picks.py`, the run records each episode from the
module's `stop_episode` result (marked `on_machine` in `run.json`), and a resume
skips those episodes instead of recapturing them.

For a CosmosWriter-enabled run, the shared finalizer fully decodes and validates
all five modality MP4s for every configured camera before accepting the episode.
Each must have one H.264/yuv420p video stream, the expected frame count, constant
geometry, timing at the manifest `sample_rate_hz`, decoded timestamps spaced by
its reciprocal, and a duration consistent with `frame_count / sample_rate_hz`. All five modalities for a camera
must agree on count and geometry, and all cameras must match the scheduled
Cosmos frame count. That count must also equal the required native sample count.
JSON-native stream facts are recorded in attempt metadata. If encoding or
validation fails, no `cosmos_paths` are returned and
the output, including diagnostic artifacts, is preserved in place.

Re-running the same command skips valid finalized episodes. If a finalized
native episode has missing or invalid required CosmosWriter output, batch records
an actionable error without recapturing or overwriting either output. It
preserves failures and never treats `.partial` directories as finalized. Bulk
generation uses a single serial Viam connection. The pick fragment disables the
Isaac WebRTC livestream by default to avoid its GPU and encoding overhead; set
`livestream` to `true` only for interactive auditing.

The same completed source run can be packaged as either direct LeRobot v3
variant used by Cosmos Policy:

```sh
cd ../cosmos-spike
uv run cosmos-convert-native ../viam-isaac-sim/runs/picks-001 datasets/picks-001 \
  --action-space joint_absolute
uv run cosmos-convert-native ../viam-isaac-sim/runs/picks-001 \
  datasets/picks-001-with-cosmoswriter --action-space joint_absolute \
  --include-cosmoswriter
```

Successful episodes are selected by default. `--outcomes success,failure,incomplete`
packages all finalized outcomes for world/value experiments. Each conversion
contains both 7-D absolute joint actions and 10-D relative end-effector actions;
`--action-space` chooses which is exposed through the canonical `action` feature.
Both variants retain the canonical fixed/wrist RGB videos, states, tasks, and
native action representations. The opt-in variant adds only auxiliary
CosmosWriter controls. `cosmos-prepare-droid` creates a separate job-local
DROID derivative that strips those auxiliary controls; it does not alter the
primary direct dataset.

## Viewing the simulator

* **Through Viam (recommended)**: add an `viam-labs:isaac-sim:camera` component with
  `position` + `target` (see the example config) and watch it in the Viam app
  like any other camera - control tab, data capture, SDKs, everything works.
* **Full interactive viewport**: install NVIDIA's
  [Isaac Sim WebRTC Streaming Client](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/manual_livestream_clients.html)
  and connect it to the sim machine's IP (plain IP, no port - TCP 49100 and
  UDP 47998 are hardcoded and must be reachable). If the machine has multiple
  interfaces, set `livestream_public_ip` on the world.
* **Local GUI**: set `"headless": false` on the world (needs a display on the
  sim machine).

## How it works

Isaac Sim's Python API only runs inside Isaac Sim's own interpreter, and
Omniverse Kit wants to own the thread it runs on. So:

* `run.sh` launches the module with Isaac Sim's bundled python (found via
  `$ISAAC_SIM_PATH/python.sh` or `$ISAAC_PYTHON`), installing `viam-sdk` into
  it on first run.
* The **main thread** runs the simulation loop (`SimulationApp` boot, stepping,
  and a task queue). The **Viam module server** runs on a side thread; all
  component calls are marshalled onto the sim thread.
* All models live in one module process and share the sim through a singleton,
  so arms/cameras/bases just name their world component and get attached.

## Machine requirements & automatic setup

On a standard Ubuntu 22.04/24.04 x86_64 machine, the module sets itself up:
when first installed, viam-server runs `first_run.sh`, which installs the
system libraries kit needs (vulkan/GL), the right python (via deadsnakes on
24.04), an NVIDIA driver if none is present (the validated 580 branch - newer
is not better here, see below), and Isaac Sim itself
(pip-installed into a venv under the module's data directory; the version
is pinned in `pyproject.toml`, currently 5.0.0). `run.sh` finds that install automatically; the EULA
is accepted via environment variable.

Isaac Sim is isolated in the `full` project extra. Module setup and launch use
`uv sync --extra full` / `uv run --extra full`; CPU-only development and CI can
use the default `uv sync` without downloading Isaac Sim.

Notes on the automatic setup:

* The Isaac Sim download is 10GB+. If it exceeds viam-server's default
  first-run timeout, set `"first_run_timeout": "2h0m0s"` on the module entry
  in your machine config.
* If the script had to install the NVIDIA driver, **reboot** before
  configuring the world component.
* Already have Isaac Sim? Set `ISAAC_SIM_PATH` (dir containing `python.sh`)
  or `ISAAC_PYTHON` in the module's environment variables and the script
  skips everything.

What the machine must already be/have (the script can't do these for you):

* Ubuntu 22.04 or 24.04 on x86_64 with an RTX-capable NVIDIA GPU (8GB+ VRAM
  minimum, RTX 4080+/L40 recommended), 32GB+ RAM, ~60GB free disk. See
  NVIDIA's [requirements](https://docs.isaacsim.omniverse.nvidia.com/latest/installation/requirements.html).
* An NVIDIA driver from a branch Isaac Sim validates against - **use the 580
  branch**. Newer branches (590/595+) are known to crash Isaac's RTX renderer
  on startup (`librtx.scenedb.plugin.so`) and break CUDA init
  (`cuDeviceGetUuid` Warp errors); see
  [isaac-sim/IsaacSim#537](https://github.com/isaac-sim/IsaacSim/issues/537).
  If you're on 595+: `sudo apt-get install -y nvidia-driver-580 && sudo reboot`.
* viam-server installed, machine online in the Viam app, running as root (or
  a user with passwordless sudo) for the apt/driver steps.
* Network access to pypi.nvidia.com, pypi.org, and NVIDIA's asset servers.
* Open ports for the livestream viewer if you want it: TCP 49100 (signaling)
  plus UDP 47998 (media) - both hardcoded in NVIDIA's streaming client.

Before a GPU data-generation run, exercise the complete headless UR/Robotiq
cell with the Isaac interpreter:

```sh
PYTHONPATH=src "$ISAAC_PYTHON" examples/l4_smoke.py
```

Success prints one JSON line with `"status":"PASS"`, six arm joints, a
normalized gripper position, and `640x360` frames from both cameras.

No GPU/Isaac at all? `"mock": true` on the world runs the module anywhere for
development.

## Development without Isaac Sim (mock mode)

Set `"mock": true` on the world component and the module runs anywhere python
does - arms integrate joint targets over time, cameras produce synthetic
frames, bases accept velocity commands, and floating props integrate the
same buoyancy/drag/thruster force model in the plane so a boat actually
moves. This is what the test suite uses:

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt pytest
.venv/bin/python -m pytest tests/
```

A live check of a release candidate on a real Isaac machine, the smoke cell,
is described in [`examples/smoke/README.md`](examples/smoke/README.md); running
it is a release-checklist step on every rc.

## Running policies

- in `../cosmos-spike`, start `scripts/launch_ur20_policy_server.py`
- in `../arm-policy`, run `examples/policy_workflow.py` with the desired prompt

## Status / roadmap

- [x] world boot, stage loading, livestream, reset, seeded prop randomization/query
- [x] arm joint control (UR family, Franka, arbitrary USD articulations)
- [x] RGB cameras
- [x] differential-drive bases
- [x] cloud builds / registry publishing (tag a release)
- [x] serve kinematics files (`GetKinematics`) so Viam's motion service can do
      IK and planning for simulated arms (all motion stays in Viam, not Isaac)
- [x] depth / point clouds from cameras
- [x] RTX lidar (RPLidar S2E, Ouster OS1-32)
- [ ] exact RoboSense lidar profile (Dexmate Vega)
- [x] floating props (buoyancy + drag), thruster motors, GPS/IMU movement sensor, water
- [x] UR-mounted Robotiq 2F-85 gripper support
