# RC smoke cell

A live check of the release candidate: one small Isaac cell that exercises the
RC6 models together, and a script that drives it and prints PASS or FAIL per
check. It is run by hand against a sandbox machine, not by pytest. (The
offline half is `tests/test_integration_rc6.py` and `tests/test_rc_smoke_config.py`,
which run in `make test`; the second one validates `rc_smoke.json` against each
model.)

## The cell

`rc_smoke.json` is one machine config. It pins the registry module
`viam-labs:isaac-sim` to `"version": "0.0.7-rc6"`, so a machine given this
config runs the published release candidate. Positions in `frame` are in mm and
attributes are in metres; a base's children are placed in its chassis axes (+X
forward).

| Component | Model | What it is |
|---|---|---|
| `sim-world` | `world` | headless, no livestream; a 0.2 kg red cube prop (`payload`) |
| `arm` | `arm` | a UR5e at the world origin, spawned at `initial_joint_positions_deg` `[0, -90, 90, -90, -90, 0]`, with `drive_damping` set |
| `cup` | `gripper` | native suction (`asset: "suction"`) on the arm; its frame is the cup tip (z 70 mm) |
| `wrist-ft` | `force_torque` | on the arm |
| `table` | `obstacle` | a table top at z 400 mm, on the arm's -Y side |
| `wall` | `obstacle` | a wall at x 2200 mm, ahead of the jetbot |
| `feed` | `spawner` | three parcels, paused, in a far corner |
| `scale` | `scale` | a 300 mm platform at (0, 550); the cube sits on it |
| `eye` | `photo_eye` | a beam along +X across the scale, 30 mm above the platform, through the cube |
| `jetbot` | `base` | closed loop, at (1000, -1000), facing the wall |
| `range` | `range_sensor` | on the jetbot, 60 mm forward, one ray (`cone_deg` 0) |
| `overview-cam` | `camera` | a world camera |
| `world_state_store` | builtin `world_state_store` service | |

`scale` depends on `feed` so the scale is built after the spawner's pool exists.
The motion service is the machine's default one, `builtin`.

## The checks

`rc_smoke.py` connects, waits for the world's `status` to report it booted and
playing (and for every component to appear), then runs these in order. Each
prints `PASS` or `FAIL` with what it measured, and the script exits 1 if any
failed. A failed check does not stop the run.

1. The arm joints read the initial pose within 1 degree.
2. `force_torque` reads finite values; `tare` works.
3. The scale weighs the cube within 10% of its mass.
4. The range sensor reads the distance to the wall within 2 cm.
5. `move_straight` of 200 mm changes the range by about 200 mm (within 40 mm).
6. The suction picks the cube with `motion.move`; `is_holding_something` is true and the scale unloads.
7. Dropping the cube through the photo_eye beam raises its count.
8. The spawner spawns a parcel, its readings change, and `clear` empties it.
9. A world `reset` returns the arm to its initial pose, the cube is on the scale again and the photo_eye sees it.
10. The camera serves an image.

The expected values (the wall face, the sensor's 60 mm mount offset, the cube
mass, the scale position) are read from `rc_smoke.json`, so editing the cell
changes what the script expects. The one exception is where the Jetbot's chassis
link actually is: check 4 reads it from the `odo` movement sensor, because the
link sits about 42 mm behind the base's root prim and the robot settles from its
spawn height.

## Running it

Put the config on a sandbox machine (an Isaac Sim host with a GPU), then run the
script with that machine's address and an API key. From the repository root:

```sh
python examples/rc_smoke/rc_smoke.py <address> <api key id> <api key>
```

`--disable-webrtc` dials directly (for a viam-server on localhost) and
`--boot-timeout` sets how many seconds to wait for the world (default 600; the
first Isaac boot is slow). The script needs the Viam Python SDK (`uv run
python ...` in this repository has it).

### The registry release candidate

Use `rc_smoke.json` as the machine's config. viam-server downloads
`viam-labs:isaac-sim` `0.0.7-rc6` from the registry and starts it.

### A local build

`reload-local` replaces the registry module with your build, so the `version`
in `rc_smoke.json` is ignored while it is in effect. Build the archive and
reload it onto the part:

```sh
make module.tar.gz
viam module reload-local --part-id <part id> --no-build
```

(`--no-build` uses the `module.tar.gz` you just made.) Keep the rest of the
config as it is: only the module changes.

## What this cell does not cover

It runs on the native suction backend only (the weld backend is covered offline),
one wheeled base (the swerve base is covered offline) and the default Isaac
environment.
