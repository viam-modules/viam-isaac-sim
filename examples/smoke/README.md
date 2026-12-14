# Smoke cell

A live check of any build of the module: one small Isaac cell that exercises
most of the models together, and a script that drives it and prints PASS, FAIL
or SKIP per check. It is run by hand against a sandbox machine, not by pytest.
The offline half is `tests/test_smoke_cell_config.py`, which runs in `make test`
and validates `smoke.json` against each model's own `validate_config` and builds
it in mock mode, so the cell cannot drift from the models.

**Running the cell is a release-checklist step on every release candidate.**
Put the run log in `docs/runs/` of
[viam-labs/example-isaac-simulations](https://github.com/viam-labs/example-isaac-simulations).

The cell catches what the offline tests cannot: real physics and the real prim
layout of the assets (it found the Jetbot's chassis offset and its idle creep).

## The cell

`smoke.json` is one machine config. Positions in `frame` are in mm and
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
| `odo` | `movement_sensor` | on the jetbot's chassis link; the range check reads where the sensor's mount really is from it, because the link sits about 42 mm behind the base's root prim and the robot settles from its spawn height |
| `overview-cam` | `camera` | a world camera |
| `world_state_store` | builtin `world_state_store` service | |

`scale` depends on `feed` so the scale is built after the spawner's pool exists.
The motion service is the machine's default one, `builtin`.

## The checks

`python examples/smoke/smoke.py --list` prints them. Each has a stable id; run
logs are compared across release candidates by id, so ids are never renumbered
or renamed. Checks run in this order, and a failed check does not stop the run.

| Id | Guards |
|---|---|
| `initial-pose` | the arm spawns at `initial_joint_positions_deg` (within 1 degree) |
| `force-torque-tare` | `force_torque` reads finite values; `tare` and `untare` work |
| `scale-weighs-cube` | the scale weighs the cube within 10% of its mass |
| `range-reads-wall` | `range_sensor` reads the distance to the wall within 2 cm |
| `jetbot-drives` | `move_straight` of 200 mm changes the range by about 200 mm (within 40 mm) |
| `suction-picks-cube` | suction picks the cube with `motion.move`; `is_holding_something` is true and the scale unloads |
| `photo-eye-counts-drop` | dropping the cube through the beam raises the `photo_eye` count |
| `spawner` | the spawner spawns a parcel, its readings change, and `clear` empties it |
| `world-reset` | a world `reset` returns the arm to its initial pose and the cube to the scale |
| `camera-captured-at` | `get_images` returns an image, and the response's `captured_at` is non-zero and advances between two reads (#51). It is not compared with this machine's clock, since hosts skew |
| `live-reconfigure` | opt-in, last: a cloud config edit applies without restarting Kit (#76, #91) |

`photo-eye-counts-drop` needs `suction-picks-cube` to have run first; with
`--only` it reports SKIP when that check was not selected.

The expected values (the wall face, the sensor's mount offset, the cube mass,
the scale position) are read from `smoke.json`, so editing the cell changes what
the script expects. The offline test proves each model is configured and
consistent, not that it is checked here or that every asset is covered.

## Running it

Put the config on a sandbox machine (an Isaac Sim host with a GPU), then run the
script with that machine's address and an API key. The script needs the Viam
Python SDK (`uv run python ...` in this repository has it). From the repository
root:

```sh
export VIAM_API_KEY_ID=<key id>
export VIAM_API_KEY=<key>
uv run python examples/smoke/smoke.py <address> --label 0.0.8-rc2
```

The key and key id are read from the environment (or `--api-key-id` and
`--api-key`). The script never prints them: the key id must be a UUID and is
checked before any SDK call, so swapped variables are rejected with a fixed
message that does not echo either value. Prefer the environment, because argv shows
in process listings. `--label` is printed in the first line of the run, so a log
says what it tested. `--only id,id` runs a subset, `--list` lists the ids,
`--disable-webrtc` dials directly (for a viam-server on localhost) and
`--boot-timeout` sets how many seconds to wait for the world (default 600; the
first Isaac boot is slow).

Exit code: 0 if no check failed (SKIP does not fail), 1 if a check failed, 2 if
the run could not start (bad arguments, no connection, the world did not boot,
the run was interrupted). A setup or check failure prints the exception type (and the gRPC status name,
such as `PERMISSION_DENIED`) but not its message, which can carry the machine
address; `--debug` prints the traceback to stderr. Before committing a run log, still
read it for the address: the SDK can log it.

### Pinning the module version

For a release run, pin the version under test. `smoke.json` is committed with
`latest-with-prerelease` because the file must hold some valid version; the
script never edits it. Print a pinned copy and put that on the machine:

```sh
uv run python examples/smoke/smoke.py --print-config --version 0.0.8-rc2 > smoke-rc2.json
```

`--version` accepts a semver version or `latest` or `latest-with-prerelease`.
The module reports no version through `status`, so a run cannot prove what it
tested: confirm the version viam-server loaded from the machine's logs. With
`latest-with-prerelease`, a module upload during a run restarts the module in
the middle of it.

### A local build

To smoke a branch before a candidate exists, `reload-local` replaces the
registry module with your build, so the `version` in the config is ignored while
it is in effect. Build the archive and reload it onto the part:

```sh
make module.tar.gz
viam module reload-local --part-id <part id> --no-build
```

(`--no-build` uses the `module.tar.gz` you just made.) Keep the rest of the
config as it is: only the module changes.

### Live reconfigure (opt-in)

`live-reconfigure` is skipped unless asked for, because it changes the machine's
cloud config. It needs the part id and a key with write access to the part:

```sh
uv run python examples/smoke/smoke.py <address> --with-config-edits --part-id <part id>
```

It reads the part's current config text from the cloud (not `smoke.json`, so
the version pin survives), adds one small cube prop (`smoke-probe`) to
`sim-world`, and waits up to 90 s for the prop to appear, every component the
script reads (the world, arm, cup, wrist-ft, scale, eye, range, feed, odo,
jetbot and camera) to answer, and the world's `perf_totals.loops` counter to
rise. The counter is sampled on every poll; it is never reset while Kit lives,
so any fall means Kit restarted.

It then puts the config back, in a `finally`:

- The first push is inside the `try`, so a push that timed out after
  the server applied it is still undone.
- The original text read at the start is pushed back, overwriting any edit made
  to the part while the check ran. A failed push is retried a few times with a
  growing pause.
- The config is read back and compared with the original. Only a matching
  read-back is reported as restored. If it never matches and still contains
  `smoke-probe`, the check FAILs with a line saying the part's cloud config may
  still contain it; fix it by hand by deleting that prop from `sim-world` in the
  part's config. If it differs but the probe is gone (the app stored the text
  differently), the check FAILs with a message saying the config was normalised
  and nothing needs fixing by hand.
- If the edit push is refused (for example, the key cannot write the part), the
  config is read back, found unchanged, and the check reports the refusal
  itself.
- SIGTERM (`timeout`, `kill`) cancels the run the way Ctrl-C does, so the
  restore still runs. SIGKILL cannot be handled. To time-box a run, put
  `timeout` around the interpreter directly (`timeout 1800 .venv/bin/python
  examples/smoke/smoke.py ...`), not around `uv run`, which may not forward the
  signal. Give it a generous `-k` grace (a restore can take about a minute with
  retries); a short one SIGKILLs the restore.
- Every cloud call is bounded to 30 s.
- If the part's `robot_config_json` is empty, the check SKIPs and pushes nothing,
  since an approximation of the config is not restored exactly.

After the config is restored the check waits for the prop to go and resets the
world.

A run killed between the two pushes (SIGKILL, power loss) leaves the prop in the
cloud config. A normal run does not notice it. Only a run with
`--with-config-edits` does, as a FAIL of `live-reconfigure` after every other
check has run. To recover, delete the `smoke-probe` prop from `sim-world`'s
`props` in the part's config.

## What this cell does not cover

- `world-reset` in a full run does not test the cube's return to the scale: the
  previous check has already left the cube on it, so only the arm's return and
  the photo-eye count are exercised. Known; inherited from the rc6 harness.
- The weld suction backend (covered offline), the swerve base (covered offline)
  and the default Isaac environment only.
- Props with `"size": null`, and mesh obstacles with `ccd`, which are waiting
  on #96. A prop with a null size is a zero-size cube on builds without it, and
  a mesh needs a file on the Isaac host or an archive package, which a public
  cell cannot name. Mesh loading is covered offline by
  `tests/test_obstacle_mesh.py`.
- Gripper percent-open (#83): the cell's only gripper is suction, which refuses
  it, and a position gripper needs a second arm. A `get_properties` check would
  fail on cloud simulations for reasons outside the module.
- The `lidar` and `motor` models, which the offline partition test lists as not
  in the cell, with reasons.
