"""Live smoke test for viam-isaac-sim, run by hand against a sandbox machine.

    python examples/smoke/smoke.py <machine address> [--label TEXT]
    python examples/smoke/smoke.py --list
    python examples/smoke/smoke.py --print-config [--version 0.0.8-rc2]

The machine must run examples/smoke/smoke.json (see the README next to this
file). The script connects, waits for the world to boot, then runs the checks
against the cell and prints PASS, FAIL or SKIP for each one with the values it
measured. A failed check does not stop the run; the checks that depend on it
say so. Exit code: 0 if no check failed and at least one passed; 1 if a check
failed or none passed (a check you asked for with --only or --with-config-edits
that cannot run is a FAIL, not a SKIP); 2 if the run could not start (bad
arguments, no connection, the world did not boot).

The API key and key id come from the environment (VIAM_API_KEY_ID and
VIAM_API_KEY) or --api-key-id and --api-key. The script never prints them: a
key id that is not a UUID is rejected before any SDK call, with a fixed message.

The geometry the checks compare against (the wall, the scale, the cube, the
initial pose) is read from smoke.json, so the two cannot drift apart.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import itertools
import json
import math
import os
import re
import signal
import sys
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, NamedTuple

from viam.components.arm import Arm, JointPositions
from viam.components.base import Base
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.components.movement_sensor import MovementSensor
from viam.components.sensor import Sensor
from viam.proto.common import Pose, PoseInFrame
from viam.robot.client import RobotClient
from viam.rpc.dial import DialOptions
from viam.services.motion import MotionClient

CONFIG = Path(__file__).with_name("smoke.json")

# component names in smoke.json
WORLD, ARM, CUP, FT = "sim-world", "arm", "cup", "wrist-ft"
SCALE, EYE, BASE, RANGE = "scale", "eye", "jetbot", "range"
FEED, CAMERA, MOTION, ODO = "feed", "overview-cam", "builtin", "odo"
PAYLOAD = "payload"  # the cube prop
PROBE = "smoke-probe"  # the prop the live-reconfigure check adds, then removes
# every component the checks use (the motion service "builtin" is not in the config)
COMPONENTS_USED = frozenset({WORLD, ARM, CUP, FT, SCALE, EYE, BASE, RANGE, FEED, CAMERA, ODO})
LATEST = ("latest", "latest-with-prerelease")
SEMVER = re.compile(r"\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?(\+[0-9A-Za-z.-]+)?")
PICK_CHECK = "suction-picks-cube"  # the check photo-eye-counts-drop builds on
APP_TIMEOUT_S = 30.0  # one app (cloud) call
RESTORE_ATTEMPTS = 4
RESTORE_BACKOFF_S = 2.0
RESTORE_BOUND_S = 480.0  # the whole restore, shielded from a cancel: the re-read and 4 pushes with read-backs take 384 s at worst
RECONFIGURE_TIMEOUT_S = 90.0  # a config push takes about 25 s to land
PROBE_TIMEOUT_S = 30.0  # one poll of wait_until
RESET_TIMEOUT_S = 60.0  # the world reset that opens a run
CHECK_TIMEOUT_S = 120.0  # default time limit of one check; the slowest live check takes 6.6 s
# live-reconfigure: 90 s for the prop to appear, 90 s for it to go, and the cloud calls with retries
CHECK_TIMEOUTS_S = {"suction-picks-cube": 240.0, "live-reconfigure": 900.0}

JOINT_TOLERANCE_DEG = 1.0
WEIGHT_TOLERANCE = 0.10  # fraction of the cube's mass
RANGE_TOLERANCE_M = 0.02
DRIVE_MM = 200
DRIVE_TOLERANCE_MM = 40
FT_TARE_TOLERANCE_N = 1.0
FT_LOADED_MIN_N = 0.5  # the cup weighs 1.84 N on the sensor; a dead sensor reads zeros
FT_TARE_DROP = 0.2  # after the tare the force is at most this fraction of what it was
PICK_ABOVE_M = 0.005  # the cup tip hovers this far over the cube's top face
CARRY_CLEARANCE_M = 0.17  # tip height over the platform when carrying
DROP_CLEARANCE_M = 0.12  # the cube's underside, over the platform, when it is let go


class CheckFailed(Exception):
    """A check's expectation was not met; the message carries the numbers."""


class Skipped(Exception):
    """A check did not run, and the message says why."""


DEBUG = False  # --debug: also print tracebacks to stderr, which carry raw messages


def safe_error(exc: BaseException) -> str:
    """The exception's type, plus the gRPC status name when it has one. Never
    its message, which can carry the machine address or a credential."""
    status = getattr(getattr(exc, "status", None), "name", None)
    return f"{type(exc).__name__} {status}" if status else type(exc).__name__


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


# ---------------------------------------------------------------------------
# The cell, as smoke.json describes it (millimetres in frames, metres here)
# ---------------------------------------------------------------------------


@dataclass
class Cell:
    initial_joints_deg: list[float]
    cube_mass_kg: float
    cube_size_m: float
    scale_xy_m: tuple[float, float]
    scale_top_m: float
    wall_face_x_m: float
    base_x_m: float
    range_dx_m: float

    @property
    def expected_range_m(self) -> float:
        """The range sensor's distance to the wall face, straight ahead."""
        return self.wall_face_x_m - (self.base_x_m + self.range_dx_m)

    @property
    def cube_top_m(self) -> float:
        return self.scale_top_m + self.cube_size_m

    @classmethod
    def load(cls, path: Path = CONFIG) -> "Cell":
        config = json.loads(path.read_text())
        by_name = {c["name"]: c for c in config["components"]}
        cube = next(p for p in by_name[WORLD]["attributes"]["props"] if p["name"] == PAYLOAD)
        scale = by_name[SCALE]["frame"]["translation"]
        wall = by_name["wall"]["frame"]
        wall_centre = wall["translation"]["x"] + wall["geometry"].get("translation", {}).get("x", 0)
        return cls(
            initial_joints_deg=list(by_name[ARM]["attributes"]["initial_joint_positions_deg"]),
            cube_mass_kg=float(cube["mass"]),
            cube_size_m=float(cube["size"]),
            scale_xy_m=(scale["x"] / 1000.0, scale["y"] / 1000.0),
            scale_top_m=scale["z"] / 1000.0,
            wall_face_x_m=(wall_centre - wall["geometry"]["x"] / 2) / 1000.0,
            base_x_m=by_name[BASE]["frame"]["translation"]["x"] / 1000.0,
            range_dx_m=by_name[RANGE]["frame"]["translation"]["x"] / 1000.0,
        )


@dataclass
class Rig:
    """Connected clients, the cell geometry, and what earlier checks learned."""

    machine: RobotClient
    cell: Cell
    world: Generic = field(init=False)
    arm: Arm = field(init=False)
    cup: Gripper = field(init=False)
    ft: Sensor = field(init=False)
    scale: Sensor = field(init=False)
    eye: Sensor = field(init=False)
    base: Base = field(init=False)
    ranger: Sensor = field(init=False)
    feed: Sensor = field(init=False)
    camera: Camera = field(init=False)
    odo: MovementSensor = field(init=False)
    motion: MotionClient = field(init=False)
    holding: bool = False  # suction-picks-cube left the cube on the cup
    attempted: set[str] = field(default_factory=set)  # ids of the checks that ran so far
    reconfigure: "ReconfigureOptions | None" = None

    def __post_init__(self) -> None:
        m = self.machine
        self.world = Generic.from_robot(m, WORLD)
        self.arm = Arm.from_robot(m, ARM)
        self.cup = Gripper.from_robot(m, CUP)
        self.ft = Sensor.from_robot(m, FT)
        self.scale = Sensor.from_robot(m, SCALE)
        self.eye = Sensor.from_robot(m, EYE)
        self.base = Base.from_robot(m, BASE)
        self.ranger = Sensor.from_robot(m, RANGE)
        self.feed = Sensor.from_robot(m, FEED)
        self.camera = Camera.from_robot(m, CAMERA)
        self.odo = MovementSensor.from_robot(m, ODO)
        self.motion = MotionClient.from_robot(m, MOTION)


async def wait_until(
    probe: Callable[[], Awaitable[Any]], what: str, timeout_s: float = 30.0, interval_s: float = 0.25
) -> Any:
    """Poll `probe` until it returns something truthy; fail with `what` after
    `timeout_s` of wall time. A probe that raises is retried: a reading can
    error for a moment while the sim steps or resets."""
    deadline = time.monotonic() + timeout_s
    last: Exception | None = None
    while time.monotonic() < deadline:
        try:
            remaining = deadline - time.monotonic()
            value = await asyncio.wait_for(probe(), min(max(remaining, 0.05), PROBE_TIMEOUT_S))
            if value:
                return value
        except Exception as exc:
            last = exc
        await asyncio.sleep(interval_s)
    raise CheckFailed(f"timed out after {timeout_s:.0f} s waiting for {what}" + (f" ({safe_error(last)})" if last else ""))


async def settled_weight(rig: Rig, timeout_s: float = 30.0) -> float:
    """The scale's weight once it reports stable."""

    async def stable() -> dict[str, Any] | None:
        reading = await rig.scale.get_readings()
        return reading if reading["stable"] else None

    reading = await wait_until(stable, "the scale to report stable", timeout_s)
    return float(reading["weight_kg"])


def tip_pose(x_m: float, y_m: float, z_m: float) -> PoseInFrame:
    """The cup tip at (x, y, z) in the world frame, its tool axis pointing down."""
    return PoseInFrame(
        reference_frame="world",
        pose=Pose(x=x_m * 1000.0, y=y_m * 1000.0, z=z_m * 1000.0, o_x=0.0, o_y=0.0, o_z=-1.0, theta=0.0),
    )


async def move_tip(rig: Rig, x_m: float, y_m: float, z_m: float) -> None:
    ok = await rig.motion.move(CUP, tip_pose(x_m, y_m, z_m))
    require(ok, f"motion service could not move the cup tip to ({x_m:.3f}, {y_m:.3f}, {z_m:.3f}) m")


def joint_error_deg(actual: list[float], expected: list[float]) -> float:
    return max(abs(a - e) for a, e in zip(actual, expected, strict=True))


# ---------------------------------------------------------------------------
# The checks. Each returns the values it measured, or raises CheckFailed.
# ---------------------------------------------------------------------------


async def check_initial_pose(rig: Rig) -> str:
    """The arm spawns at initial_joint_positions_deg. A broken build would read joints more than 1 degree from the configured pose."""
    joints = list((await rig.arm.get_joint_positions()).values)
    error = joint_error_deg(joints, rig.cell.initial_joints_deg)
    shown = ", ".join(f"{j:.1f}" for j in joints)
    require(error <= JOINT_TOLERANCE_DEG, f"joints [{shown}] are {error:.2f} deg from the initial pose")
    return f"joints [{shown}] deg, worst error {error:.2f} deg"


async def check_force_torque_and_tare(rig: Rig) -> str:
    """force_torque reads a finite wrench that carries the cup's weight, and tare takes it out. A broken build would read all zeros (a dead sensor) or ignore the tare."""
    await rig.ft.do_command({"command": "untare"})  # a tare outlives a run, and a world reset
    reading = await rig.ft.get_readings()
    values = [float(reading[group][axis]) for group in ("force", "torque") for axis in "xyz"]
    require(all(math.isfinite(v) for v in values), f"non-finite wrench {values}")
    require(reading["tared"] is False, "untare did not clear the tare")
    before_n = math.sqrt(sum(f * f for f in values[:3]))
    require(
        before_n >= FT_LOADED_MIN_N,
        f"force {before_n:.3f} N before the tare: a sensor carrying the cup should read at least {FT_LOADED_MIN_N} N, so it may be dead (all zeros)",
    )
    reply = await rig.ft.do_command({"command": "tare"})
    require(reply.get("tared") is True, f"tare replied {dict(reply)}")
    after = await rig.ft.get_readings()
    force = [float(after["force"][axis]) for axis in "xyz"]
    after_n = math.sqrt(sum(f * f for f in force))
    require(after["tared"] is True, "readings do not say tared")
    require(max(abs(f) for f in force) <= FT_TARE_TOLERANCE_N, f"force after tare {force} N is not near 0")
    require(after_n <= FT_TARE_DROP * before_n, f"force went {before_n:.3f} -> {after_n:.3f} N: the tare did not take out the load")
    return f"force {before_n:.3f} N before the tare {[round(f, 3) for f in values[:3]]}; {after_n:.3f} N after {[round(f, 3) for f in force]}"


async def check_scale_weighs_the_cube(rig: Rig) -> str:
    """The scale weighs the cube resting on it (scale model). A broken build would read zero or the wrong mass."""
    weight = await settled_weight(rig)
    mass = rig.cell.cube_mass_kg
    require(abs(weight - mass) <= WEIGHT_TOLERANCE * mass, f"weighs {weight:.4f} kg, expected {mass} kg +/- 10%")
    return f"{weight:.4f} kg for a {mass} kg cube"


async def check_range_reads_the_wall(rig: Rig) -> str:
    """range_sensor reads the distance to the wall from the Jetbot's chassis link (odo gives where the link is). A broken build would read a distance off by more than 2 cm."""
    # The sensor rides the jetbot's chassis link, which is not where the base
    # spawns: the Jetbot's link sits about 42 mm behind its root prim and the
    # robot settles onto the floor. Measure the link with the odometry sensor.
    odo = await rig.odo.get_readings()
    chassis_x = float(odo["sim_position_m"]["x"])
    distance = float((await rig.ranger.get_readings())["distance"])
    expected = rig.cell.wall_face_x_m - (chassis_x + rig.cell.range_dx_m)
    require(
        abs(distance - expected) <= RANGE_TOLERANCE_M,
        f"reads {distance:.3f} m, expected {expected:.3f} m +/- {RANGE_TOLERANCE_M} m "
        f"(chassis link at x {chassis_x:.3f} m)",
    )
    return f"{distance:.3f} m (expected {expected:.3f} m, chassis link at x {chassis_x:.3f} m)"


async def check_jetbot_drives_toward_the_wall(rig: Rig) -> str:
    """A closed-loop move_straight of 200 mm shortens the range reading by about 200 mm. A broken build would drive the wrong distance or not at all."""
    before = float((await rig.ranger.get_readings())["distance"])
    await rig.base.move_straight(DRIVE_MM, 100)
    await wait_until(lambda: _not_moving(rig.base), "the jetbot to stop", 30.0)
    after = float((await rig.ranger.get_readings())["distance"])
    moved_mm = (before - after) * 1000.0
    require(
        abs(moved_mm - DRIVE_MM) <= DRIVE_TOLERANCE_MM,
        f"range went {before:.3f} -> {after:.3f} m, a change of {moved_mm:.0f} mm for a {DRIVE_MM} mm move",
    )
    return f"range {before:.3f} -> {after:.3f} m ({moved_mm:.0f} mm for {DRIVE_MM} mm)"


async def _not_moving(base: Base) -> bool:
    return not await base.is_moving()


async def check_suction_picks_the_cube(rig: Rig) -> str:
    """Native suction picks the cube through motion.move, and the scale unloads. A broken build would fail to plan, grab nothing, or drop the cube while lifting."""
    x, y = rig.cell.scale_xy_m
    carry_z = rig.cell.scale_top_m + CARRY_CLEARANCE_M + rig.cell.cube_size_m
    await move_tip(rig, x, y, carry_z)  # over the scale, clear of the cube
    await move_tip(rig, x, y, rig.cell.cube_top_m + PICK_ABOVE_M)
    grabbed = await rig.cup.grab()
    require(grabbed, "grab() returned False: nothing within reach of the cup")
    status = await rig.cup.is_holding_something()
    held = (status.meta or {}).get("held_prop", "")
    require(status.is_holding_something, "is_holding_something is False after a successful grab")
    require(held == PAYLOAD, f"holding {held!r}, expected {PAYLOAD!r}")
    rig.holding = True
    await move_tip(rig, x, y, carry_z)
    # the cube really left the platform: the scale reads (almost) nothing
    limit_kg = 0.1 * rig.cell.cube_mass_kg

    async def unloaded() -> dict[str, float] | None:
        weight = float((await rig.scale.get_readings())["weight_kg"])
        return {"weight_kg": weight} if weight < limit_kg else None

    lifted = await wait_until(unloaded, "the scale to unload", 15.0)
    still = (await rig.cup.is_holding_something()).is_holding_something
    require(still, "the cube fell off the cup while lifting")
    return f"grab() True, held_prop {held!r}; scale reads {lifted['weight_kg']:.4f} kg once lifted"


async def check_dropped_cube_trips_the_photo_eye(rig: Rig) -> str:
    """Releasing the cube over the scale raises the photo_eye count and the cube settles on the scale. A broken build would leave the count unchanged."""
    if PICK_CHECK not in rig.attempted:
        raise Skipped(f"needs {PICK_CHECK} to run first")
    require(rig.holding, f"no cube on the cup ({PICK_CHECK} did not pick it)")
    before = (await rig.eye.get_readings())["count"]
    x, y = rig.cell.scale_xy_m
    await move_tip(rig, x, y, rig.cell.scale_top_m + DROP_CLEARANCE_M + rig.cell.cube_size_m)
    await rig.cup.open()
    rig.holding = False

    async def counted() -> int | None:
        count = (await rig.eye.get_readings())["count"]
        return count if count > before else None

    count = await wait_until(counted, "the photo_eye count to rise", 15.0)
    weight = await settled_weight(rig)
    mass = rig.cell.cube_mass_kg
    require(abs(weight - mass) <= WEIGHT_TOLERANCE * mass, f"after the drop the scale weighs {weight:.4f} kg, expected {mass} kg: the cube did not settle on it")
    return f"count {before} -> {count}; the cube settles on the scale at {weight:.4f} kg"


async def check_spawner(rig: Rig) -> str:
    """The spawner spawns a parcel, its readings change by one, and clear removes it. A broken build would leave the counts unchanged."""
    await rig.feed.do_command({"command": "clear"})  # a rerun may find parcels from the last one
    before = await rig.feed.get_readings()
    require(before["active"] == 0, f"clear left parcels live: {dict(before)}")
    reply = await rig.feed.do_command({"command": "spawn"})
    require(reply.get("spawned"), f"spawn replied {dict(reply)}")
    after = await rig.feed.get_readings()
    require(
        after["spawned"] == before["spawned"] + 1 and after["active"] == 1,
        f"readings did not change by one parcel: {dict(before)} -> {dict(after)}",
    )
    parcels = (await rig.feed.do_command({"command": "get_parcels"}))["parcels"]
    require(len(parcels) >= 1, "get_parcels listed nothing")
    cleared = (await rig.feed.do_command({"command": "clear"}))["cleared"]
    last = await rig.feed.get_readings()
    require(cleared >= 1 and last["active"] == 0, f"clear removed {cleared}; readings {dict(last)}")
    return f"spawned {reply['spawned']}; readings spawned {before['spawned']} -> {after['spawned']}, active {before['active']} -> {after['active']}; cleared {int(cleared)}"


async def check_world_reset(rig: Rig) -> str:
    """A world reset returns the arm to its initial pose and the cube to the scale, and zeroes the photo_eye count. A broken build would leave the arm or cube where they were."""
    # leave the arm somewhere else, so a return to the initial pose means something
    joints = list((await rig.arm.get_joint_positions()).values)
    if joint_error_deg(joints, rig.cell.initial_joints_deg) <= 2 * JOINT_TOLERANCE_DEG:
        joints[0] += 20.0  # nothing earlier moved it: turn the base, so the return means something
        await rig.arm.move_to_joint_positions(JointPositions(values=joints))
    await rig.world.do_command({"command": "reset"})

    async def home() -> list[float] | None:
        now = list((await rig.arm.get_joint_positions()).values)
        return now if joint_error_deg(now, rig.cell.initial_joints_deg) <= JOINT_TOLERANCE_DEG else None

    now = await wait_until(home, "the arm to return to its initial pose", 20.0)
    weight = await settled_weight(rig)
    mass = rig.cell.cube_mass_kg
    require(abs(weight - mass) <= WEIGHT_TOLERANCE * mass, f"after the reset the scale weighs {weight:.4f} kg, expected {mass} kg")
    eye = await rig.eye.get_readings()
    require(eye["blocked"] is True, f"the photo_eye does not see the cube back on the scale: {dict(eye)}")
    require(eye["count"] <= 1, f"a user reset should zero the count, got {eye['count']}")
    return (
        f"joints back within {joint_error_deg(now, rig.cell.initial_joints_deg):.2f} deg; "
        f"scale {weight:.4f} kg; photo_eye blocked, count {eye['count']}"
    )


async def check_camera(rig: Rig) -> str:
    """GetImages returns image bytes, and the response metadata carries a non-zero captured_at that advances between two reads (#51). A broken build would return no image or an unset timestamp. The timestamp is compared between reads, never against this machine's clock."""
    images, meta = await rig.camera.get_images()
    require(len(images) >= 1 and len(images[0].data) > 0, "the camera returned no image data")
    first = meta.captured_at.ToNanoseconds()
    require(first > 0, "the response carries no captured_at")
    await asyncio.sleep(0.2)
    _, meta2 = await rig.camera.get_images()
    second = meta2.captured_at.ToNanoseconds()
    require(second > first, f"captured_at did not advance between two reads ({first} -> {second} ns)")
    return f"{len(images)} image(s), {len(images[0].data)} bytes in the first; captured_at advanced {(second - first) / 1e6:.0f} ms"


# ---------------------------------------------------------------------------
# Live reconfigure (opt-in): edit the part's cloud config, check it applies
# without restarting Kit, put the config back
# ---------------------------------------------------------------------------


@dataclass
class ReconfigureOptions:
    """What the live-reconfigure check needs. The key never appears in a repr."""

    part_id: str
    api_key_id: str = field(repr=False)
    api_key: str = field(repr=False)


def add_probe_prop(config: dict[str, Any], name: str = PROBE) -> dict[str, Any]:
    """The part config with one small cube prop added to the world component.
    Pure: `config` is not modified, and nothing else in the result differs."""
    out = copy.deepcopy(config)
    world = next((c for c in out.get("components", []) if c.get("name") == WORLD), None)
    if world is None:
        raise ValueError(f"the part config has no component named {WORLD!r}; is this the smoke cell's part?")
    props = world.setdefault("attributes", {}).setdefault("props", [])
    if any(p.get("name") == name for p in props):
        raise ValueError(f"the world already has a prop named {name!r}; a previous run did not restore the config")
    props.append(
        {"name": name, "type": "cube", "position": [-1.0, 1.0, 0.025], "size": 0.05, "mass": 0.1, "color": [0.1, 0.1, 0.9]}
    )
    return out


class ConfigUnavailable(Exception):
    """The part's config text could not be read, so it cannot be edited and restored."""


class RestoreError(Exception):
    """The part's cloud config could not be confirmed back, and may still hold
    the probe prop: it needs fixing by hand."""


class ForeignEdit(Exception):
    """The part's config changed in a way this check did not make, so the
    restore did not push over it. `probe_present`: the probe is still in it."""

    def __init__(self, probe_present: bool) -> None:
        super().__init__("foreign edit")
        self.probe_present = probe_present


class ConfigNormalised(Exception):
    """The config was restored (the probe is gone), but the stored text differs
    from what was read, as if the app normalised it. Nothing needs fixing by hand."""


async def app_call(coro: Awaitable[Any]) -> Any:
    """One app (cloud) call, bounded in time so a hung call cannot hang the run."""
    return await asyncio.wait_for(coro, APP_TIMEOUT_S)


def has_probe(config_text: str) -> bool:
    try:
        world = next(c for c in json.loads(config_text).get("components", []) if c.get("name") == WORLD)
        return any(p.get("name") == PROBE for p in world.get("attributes", {}).get("props", []))
    except Exception:
        return True  # unreadable text: assume the worst


def strip_probe(config: dict[str, Any]) -> dict[str, Any]:
    """The part config without the probe prop. Pure. A world that had no `props`
    key comes back with an empty list, so compare against configs that have one."""
    out = copy.deepcopy(config)
    world = next((c for c in out.get("components", []) if c.get("name") == WORLD), None)
    if world is not None and "props" in world.get("attributes", {}):
        world["attributes"]["props"] = [p for p in world["attributes"]["props"] if p.get("name") != PROBE]
    return out


def without_empty_props(config: dict[str, Any]) -> dict[str, Any]:
    """`config` with an empty `props` list dropped from the world, so a world with no
    `props` key and one with `props: []` compare equal. Pure."""
    out = copy.deepcopy(config)
    world = next((c for c in out.get("components", []) if c.get("name") == WORLD), None)
    if world is not None and world.get("attributes", {}).get("props") == []:
        del world["attributes"]["props"]
    return out


async def guard_against_foreign_edit(app: Any, part_id: str, original: str, after: Any, attempts: int, backoff_s: float) -> None:
    """Read the part again before the restore pushes, and raise ForeignEdit if
    it holds something this check did not put there: it is ours if its
    last_updated is the one our edit push returned, or if it is the original
    config, with or without the probe. An edit saved between this read and the
    push is still overwritten. If the part cannot be read, raise RestoreError
    rather than push blind."""
    problem = "no attempt made"
    for attempt in range(attempts):
        if attempt:
            await asyncio.sleep(backoff_s * attempt)
        try:
            current = await app_call(app.get_robot_part(part_id))
        except Exception as exc:
            problem = f"the re-read before the restore failed ({safe_error(exc)})"
            continue
        if after is not None and current.last_updated == after:
            return
        try:
            if without_empty_props(strip_probe(json.loads(current.robot_config_json))) == without_empty_props(json.loads(original)):
                return
        except Exception:
            pass
        raise ForeignEdit(has_probe(current.robot_config_json or ""))
    raise RestoreError(f"{problem}; not pushing over a config that could not be read")


async def restore_config(
    app: Any, part_id: str, name: str, original: str, attempts: int, backoff_s: float, after: Any = None
) -> None:
    """Re-read the part (guard_against_foreign_edit), then push `original` (the exact text that was read) back, with no
    last_known_update since our own push moved it, then read the config back and
    compare it with the original. A push that raises is still followed by the
    read-back, since it may have applied, and an unchanged config counts as
    restored (so an edit that was refused surfaces as its own error). Retries
    with a growing pause. Raises RestoreError if the probe may remain, and
    ConfigNormalised if the read-back differs but holds no probe. Raises
    ForeignEdit, pushing nothing, if someone else changed the part meanwhile."""
    await guard_against_foreign_edit(app, part_id, original, after, attempts, backoff_s)
    problem = "no attempt made"
    readback: str | None = None
    for attempt in range(attempts):
        if attempt:
            await asyncio.sleep(backoff_s * attempt)
        try:
            await app_call(app.update_robot_part(part_id, name, robot_config_json=original))
            problem = "the push returned"
        except Exception as exc:
            problem = f"the restore push failed ({safe_error(exc)})"
        try:
            readback = (await app_call(app.get_robot_part(part_id))).robot_config_json
        except Exception as exc:
            problem = f"{problem}; the read-back failed ({safe_error(exc)})"
            continue
        if readback and json.loads(readback) == json.loads(original):
            return
        problem = f"{problem}; the config read back differs from the original"
    if readback and not has_probe(readback):
        raise ConfigNormalised(problem)
    raise RestoreError(problem)


async def restore_shielded(bound_s: float, *args: Any) -> None:
    """restore_config, run so that a cancel (the check's time limit, SIGTERM) cannot
    cut it short: the restore is its own task and is awaited to completion, within
    `bound_s`; a cancel that arrived meanwhile is re-raised after it. If the bound
    runs out the restore is stopped and RestoreError raised, so the caller prints the
    hand-fix line. If the restore itself fails, its error wins over the cancel."""
    task = asyncio.ensure_future(restore_config(*args))
    cancelled: asyncio.CancelledError | None = None
    deadline = time.monotonic() + bound_s
    while not task.done():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            await asyncio.wait({task}, timeout=remaining)
        except asyncio.CancelledError as exc:
            cancelled = exc
    if not task.done():
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        raise RestoreError(f"the restore did not finish within {bound_s:.0f} s")
    task.result()  # its own error, if any
    if cancelled is not None:
        raise cancelled


async def with_edited_config(
    app: Any,
    part_id: str,
    edit: Callable[[dict[str, Any]], dict[str, Any]],
    body: Callable[[], Awaitable[Any]],
    attempts: int | None = None,
    backoff_s: float | None = None,
) -> Any:
    """Read the part's config from the cloud, push `edit(config)`, await `body()`,
    and put the config back as it was read, whatever happens, including a push
    that raised after the server applied it. Raises ConfigUnavailable (nothing
    pushed) if the config text is not available, and RestoreError if the
    original is not confirmed back by a read-back. `app` is a viam AppClient
    (or a fake with get_robot_part and update_robot_part)."""
    part = await app_call(app.get_robot_part(part_id))
    original = part.robot_config_json
    if not original:
        raise ConfigUnavailable("the part's robot_config_json is empty, so the original config text cannot be restored exactly")
    edited = edit(json.loads(original))
    after = None  # the part's last_updated once our edit landed; None if the push raised
    try:
        pushed = await app_call(
            app.update_robot_part(part_id, part.name, robot_config_json=json.dumps(edited), last_known_update=part.last_updated)
        )
        after = getattr(pushed, "last_updated", None)
        return await body()
    finally:
        await restore_shielded(
            RESTORE_BOUND_S, app, part_id, part.name, original, RESTORE_ATTEMPTS if attempts is None else attempts,
            RESTORE_BACKOFF_S if backoff_s is None else backoff_s, after,
        )


async def world_loops(rig: Rig) -> float:
    return float((await rig.world.do_command({"command": "status"}))["perf_totals"]["loops"])


async def prop_exists(rig: Rig, name: str) -> bool:
    try:
        await rig.world.do_command({"command": "get_prop_pose", "prop": name})
        return True
    except Exception as exc:
        if "unknown prop" in str(exc):
            return False
        raise  # any other error (a reconfigure in progress, no connection) is not proof the prop is gone


async def unanswered(rig: Rig) -> list[str]:
    """Names of the components that do not answer a read right now."""
    probes: dict[str, Callable[[], Awaitable[Any]]] = {
        WORLD: lambda: rig.world.do_command({"command": "status"}),
        ARM: rig.arm.get_joint_positions,
        FT: rig.ft.get_readings,
        SCALE: rig.scale.get_readings,
        EYE: rig.eye.get_readings,
        RANGE: rig.ranger.get_readings,
        FEED: rig.feed.get_readings,
        ODO: rig.odo.get_readings,
        BASE: rig.base.is_moving,
        CUP: rig.cup.is_moving,
        CAMERA: rig.camera.get_images,
    }
    dead = []
    for name, probe in probes.items():
        try:
            await probe()
        except Exception:
            dead.append(name)
    return dead


async def open_app_client(options: ReconfigureOptions) -> Any:
    from viam.app.viam_client import ViamClient

    return await ViamClient.create_from_dial_options(DialOptions.with_api_key(options.api_key, options.api_key_id))


async def check_live_reconfigure(rig: Rig) -> str:
    """Opt-in with --with-config-edits: a cloud config edit applies without restarting Kit (#76, #91). Add a cube prop to the
    world through the part config, and the prop appears, every component still answers, and the world's loop counter keeps
    rising. A broken build would restart Kit (the counter would fall), leave the prop out, or leave a dependent dead.
    The original config is pushed back and read back afterwards."""
    if rig.reconfigure is None:
        raise Skipped("opt-in: pass --with-config-edits and --part-id")
    require(not await prop_exists(rig, PROBE), f"a prop named {PROBE!r} is already in the world; delete it from sim-world's props in the part config")
    client = await open_app_client(rig.reconfigure)
    loops: list[float] = []
    try:

        async def sample() -> None:
            loops.append(await world_loops(rig))

        async def applied() -> bool | None:
            await sample()  # a restarted Kit shows as a fall in the counter between samples
            if not await prop_exists(rig, PROBE):
                return None
            return not await unanswered(rig) or None

        async def body() -> None:
            await sample()
            await wait_until(applied, f"the {PROBE!r} prop to appear and every component to answer", RECONFIGURE_TIMEOUT_S, 2.0)

        body_error: Exception | None = None
        try:
            await with_edited_config(client.app_client, rig.reconfigure.part_id, add_probe_prop, body)
        except ConfigUnavailable as exc:
            raise Skipped(str(exc)) from None
        except ConfigNormalised as exc:
            raise CheckFailed(
                f"the part config was restored (the probe is gone) but the stored text differs from what was read, as if the app "
                f"normalised it; nothing needs fixing by hand ({exc}){cause_text(exc)}"
            ) from None
        except ForeignEdit as exc:
            if exc.probe_present:
                advice = f"it still contains {PROBE!r}: delete that prop from sim-world, and keep the other changes"
            else:
                advice = f"the probe is no longer in it, so nothing needs fixing by hand for {PROBE!r}"
            message = f"the part config changed in a way this check did not make, so it was not overwritten; {advice}{cause_text(exc)}"
            print(f"WARNING live-reconfigure: {message}", file=sys.stderr, flush=True)
            raise CheckFailed(message) from None
        except RestoreError as exc:
            message = f"the part's cloud config may still contain {PROBE!r} ({exc}); fix it by hand: delete that prop from sim-world{cause_text(exc)}"
            print(f"WARNING live-reconfigure: {message}", file=sys.stderr, flush=True)
            raise CheckFailed(message) from None
        except Exception as exc:
            body_error = exc
        # the config is confirmed back: now the world
        restore_from = len(loops)
        problem = await restore_world(rig, loops)
        failures = [problem] if problem else []
        if restore_from >= 1:  # the body sampled the counter at least once
            failures += counter_failures(loops, restore_from)
        if problem:
            print(f"WARNING live-reconfigure: {problem}", file=sys.stderr, flush=True)
        if failures and body_error is not None:
            body_text = str(body_error) if isinstance(body_error, CheckFailed) else safe_error(body_error)
            raise CheckFailed("; ".join([body_text, "also " + failures[0], *failures[1:]])) from body_error
        if body_error is not None:
            raise body_error
        require(not failures, "; ".join(failures))
    finally:
        client.close()
    return f"prop {PROBE!r} appeared and was removed and the part config read back as it was; every component answered; loop counter {loops[0]:.0f} -> {loops[-1]:.0f} over {len(loops)} samples"


def cause_text(exc: BaseException) -> str:
    """When `exc` was raised by the restore while the reconfigure was failing,
    why that failed: our own CheckFailed text, or only the type of anything else."""
    cause = exc.__context__
    if cause is None:
        return ""
    if isinstance(cause, asyncio.CancelledError):
        return "; the check was cut off first"
    return f"; the reconfigure itself failed first: {str(cause) if isinstance(cause, CheckFailed) else safe_error(cause)}"


def counter_failures(loops: list[float], restore_from: int) -> list[str]:
    """What the loop-counter samples say. `loops[:restore_from]` were taken
    while the edit applied, the rest while the restore waited and after the reset.
    The counter never resets while Kit lives, so a fall means a restart."""
    falls = [(i, a, b) for i, (a, b) in enumerate(itertools.pairwise(loops)) if b < a]
    if falls:
        i, a, b = falls[0]
        phase = " (during the restore)" if i + 1 >= restore_from else ""
        return [f"the loop counter fell {a:.0f} -> {b:.0f}{phase}: Kit restarted"]
    out = []
    if restore_from >= 2 and not loops[restore_from - 1] > loops[0]:  # the body samples alone
        out.append(f"the loop counter did not rise ({loops[0]:.0f} -> {loops[restore_from - 1]:.0f})")
    if len(loops) > restore_from and not loops[-1] > loops[restore_from - 1]:
        out.append("the loop counter did not rise during the restore")
    return out


async def restore_world(rig: Rig, loops: list[float]) -> str | None:
    """After the config is confirmed back: wait for the probe prop to go, then
    reset the world. The loop counter is sampled into `loops` on every poll and
    once after the reset. Returns a problem description, or None."""

    async def gone() -> bool | None:
        exists = await prop_exists(rig, PROBE)
        loops.append(await world_loops(rig))
        return None if exists else True

    try:
        await wait_until(gone, f"the {PROBE!r} prop to go after the restore", RECONFIGURE_TIMEOUT_S, 2.0)
        await rig.world.do_command({"command": "reset"})
        loops.append(await world_loops(rig))
    except Exception as exc:
        return f"the part config was confirmed restored but the world did not settle ({safe_error(exc)})"
    return None


# check id -> coroutine. Ids are stable: run logs are compared across release
# candidates, so never renumber or rename one. Run order is table order, and
# live-reconfigure stays last because it rebuilds the world.
CHECKS: list[tuple[str, Callable[[Rig], Awaitable[str]]]] = [
    ("initial-pose", check_initial_pose),
    ("force-torque-tare", check_force_torque_and_tare),
    ("scale-weighs-cube", check_scale_weighs_the_cube),
    ("range-reads-wall", check_range_reads_the_wall),
    ("jetbot-drives", check_jetbot_drives_toward_the_wall),
    ("suction-picks-cube", check_suction_picks_the_cube),
    ("photo-eye-counts-drop", check_dropped_cube_trips_the_photo_eye),
    ("spawner", check_spawner),
    ("world-reset", check_world_reset),
    ("camera-captured-at", check_camera),
    ("live-reconfigure", check_live_reconfigure),
]


def summary_line(check: Callable[..., Any]) -> str:
    return (check.__doc__ or "").strip().split(". ")[0].rstrip(".")


class RunResult(NamedTuple):
    passed: int
    failed: int
    skipped: int


def check_timeout(cid: str) -> float:
    return CHECK_TIMEOUTS_S.get(cid, CHECK_TIMEOUT_S)


async def run_checks(rig: Rig, selected: list[str] | None = None, required: frozenset[str] | set[str] = frozenset()) -> RunResult:
    """Run the checks (all, or the ids in `selected`) in table order and print
    one line each. A check that does not return within its time limit is a FAIL
    and the run goes on. A check in `required` that would SKIP is a FAIL."""
    # Start every run from the spawn poses: an idle Jetbot creeps (about
    # 0.5 mm/s and 0.2 deg/s at real time), so a cell left running drifts
    # away from where the checks expect it.
    try:
        await asyncio.wait_for(rig.world.do_command({"command": "reset"}), RESET_TIMEOUT_S)
    except TimeoutError:
        raise CheckFailed(f"the world reset that opens the run did not return within {RESET_TIMEOUT_S:.0f} s") from None
    await asyncio.sleep(1.0)
    counts = {"PASS": 0, "FAIL": 0, "SKIP": 0}
    ran = [(cid, check) for cid, check in CHECKS if selected is None or cid in selected]
    for cid, check in ran:
        started = time.monotonic()
        limit = check_timeout(cid)
        rig.attempted.add(cid)
        try:
            # asyncio.timeout, not wait_for: wait_for runs the check in its own task, and a
            # SIGTERM that cancels the run would lose the check's hand-fix FAIL line
            async with asyncio.timeout(limit):
                detail = await check(rig)
            verdict = "PASS"
        except Skipped as exc:
            detail, verdict = str(exc), "SKIP"
            if cid in required:
                detail, verdict = f"requested but did not run: {detail}", "FAIL"
        except CheckFailed as exc:
            detail, verdict = str(exc), "FAIL"
        except Exception as exc:  # a gRPC error, a missing key: the check failed, the run goes on
            if isinstance(exc, TimeoutError) and time.monotonic() - started >= limit - 0.05:
                # only a timeout at the check's own limit is a hang; one the check raised sooner is an ordinary failure
                detail = f"hung: no result after {limit:.0f} s (a call did not return)"
                if cid == "live-reconfigure":
                    detail += "; the config was restored if it had been edited, and the world was not reset"
                verdict = "FAIL"
            else:
                detail, verdict = f"{safe_error(exc)} (the message is withheld; --debug prints it)", "FAIL"
                if DEBUG:
                    traceback.print_exc(file=sys.stderr)
        counts[verdict] += 1
        print(f"{verdict} {cid} - {detail} [{time.monotonic() - started:.1f} s]", flush=True)
    print(f"\n{counts['PASS']} passed, {counts['FAIL']} failed, {counts['SKIP']} skipped of {len(ran)} checks", flush=True)
    return RunResult(counts["PASS"], counts["FAIL"], counts["SKIP"])


# ---------------------------------------------------------------------------
# Config rendering
# ---------------------------------------------------------------------------


def validate_version(version: str) -> str:
    if version in LATEST or SEMVER.fullmatch(version):
        return version
    raise ValueError(f"{version!r} is not a semver version (such as 0.0.8-rc2) or one of {', '.join(LATEST)}")


def render_config(version: str | None = None, path: Path = CONFIG) -> str:
    """smoke.json as JSON text with the module's version set to `version` (kept
    as committed when None). The file on disk is never changed."""
    config = json.loads(path.read_text())
    if version is not None:
        (module,) = [m for m in config["modules"] if m.get("module_id") == "viam-labs:isaac-sim"]
        module["version"] = validate_version(version)
    return json.dumps(config, indent=2) + "\n"


# ---------------------------------------------------------------------------
# Connecting
# ---------------------------------------------------------------------------


async def wait_for_boot(machine: RobotClient, timeout_s: float) -> None:
    """Wait for the world's status to say the sim booted and plays, and for
    every component the checks use to appear in the machine's resources."""
    needed = set(COMPONENTS_USED)

    async def ready() -> str | None:
        # the client does not refresh itself, and the world may not exist yet at connect
        await machine.refresh()
        status = await Generic.from_robot(machine, WORLD).do_command({"command": "status"})
        if status.get("error"):
            return f"error: {status['error']}"
        if not status.get("booted") or status.get("playing") is False:
            return None
        return "ok" if needed <= {r.name for r in machine.resource_names} else None

    outcome = await wait_until(ready, "the world to boot and every component to appear", timeout_s, interval_s=2.0)
    require(outcome == "ok", f"the world failed to boot: {outcome}")


async def connect_when_online(address: str, options: RobotClient.Options, timeout_s: float) -> RobotClient:
    """A simulation that was just started is offline for a minute or two:
    retry the connection until it comes up or the boot timeout passes."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while True:
        try:
            return await RobotClient.at_address(address, options)
        except ConnectionError:
            if loop.time() > deadline:
                raise
            print("waiting for the machine to come online", flush=True)
            await asyncio.sleep(15)


def cancel_on_sigterm() -> None:
    """Make SIGTERM (a `timeout`, a `kill`) cancel the running task like Ctrl-C
    does, so the live-reconfigure check's `finally` restores the cloud config."""
    task = asyncio.current_task()
    assert task is not None
    try:
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    except NotImplementedError:  # Windows: Ctrl-C still cancels
        pass


async def main_async(args: argparse.Namespace, selected: list[str] | None, reconfigure: ReconfigureOptions | None) -> RunResult:
    cancel_on_sigterm()
    options = RobotClient.Options.with_api_key(api_key=args.api_key, api_key_id=args.api_key_id)
    if args.disable_webrtc:
        assert options.dial_options is not None
        options.dial_options.disable_webrtc = True
    machine = await connect_when_online(args.address, options, args.boot_timeout)
    async with machine:
        await wait_for_boot(machine, args.boot_timeout)
        print("connected; the world is up", flush=True)
        rig = Rig(machine, Cell.load())
        rig.reconfigure = reconfigure
        required = set(selected or []) | ({"live-reconfigure"} if reconfigure else set())
        return await run_checks(rig, selected, required)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("address", nargs="?", help="machine address from the Viam CONNECT tab")
    parser.add_argument("--list", action="store_true", help="list the check ids and exit; needs no machine")
    parser.add_argument("--print-config", action="store_true", help="print smoke.json (with --version applied) and exit; never edits the file")
    parser.add_argument("--version", help="with --print-config: module version to write, such as 0.0.8-rc2, or latest / latest-with-prerelease")
    parser.add_argument("--only", help="comma-separated check ids to run (see --list)")
    parser.add_argument("--label", default="unlabelled", help="text for the run's header line, such as the version under test")
    parser.add_argument("--api-key-id", default=os.environ.get("VIAM_API_KEY_ID"), help="default: $VIAM_API_KEY_ID")
    parser.add_argument("--api-key", default=os.environ.get("VIAM_API_KEY"), help="default: $VIAM_API_KEY")
    parser.add_argument("--with-config-edits", action="store_true", help="also run live-reconfigure, which edits and restores the part's cloud config; needs --part-id")
    parser.add_argument("--part-id", help="the machine part's id, for --with-config-edits")
    parser.add_argument("--debug", action="store_true", help="print tracebacks to stderr; they carry raw exception messages, which can include the machine address")
    parser.add_argument("--boot-timeout", type=float, default=600.0, help="seconds to wait for the world (default 600)")
    parser.add_argument("--disable-webrtc", action="store_true", help="dial directly, for an authenticated localhost viam-server")
    return parser


def main(argv: list[str] | None = None) -> int:
    global DEBUG
    parser = build_parser()
    args = parser.parse_args(argv)
    DEBUG = args.debug
    if args.list:
        for cid, check in CHECKS:
            print(f"{cid}: {summary_line(check)}")
        return 0
    if args.print_config:
        try:
            sys.stdout.write(render_config(args.version))
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0
    if args.version is not None:
        print("error: --version only applies to --print-config", file=sys.stderr)
        return 2
    selected = None
    if args.only is not None:
        selected = [s.strip() for s in args.only.split(",") if s.strip()]
        unknown = [s for s in selected if s not in {cid for cid, _ in CHECKS}]
        if unknown:
            print(f"error: unknown check id(s) {', '.join(unknown)}; see --list", file=sys.stderr)
            return 2
        if not selected:
            print("error: --only names no check id; see --list", file=sys.stderr)
            return 2
    if not args.address:
        print("error: the machine address is required (or use --list / --print-config)", file=sys.stderr)
        return 2
    if not (args.api_key and args.api_key_id):
        print("error: set VIAM_API_KEY_ID and VIAM_API_KEY (or pass --api-key-id and --api-key)", file=sys.stderr)
        return 2
    try:
        uuid.UUID(args.api_key_id)
    except ValueError:  # never echo the value: the likeliest cause is the key and key id swapped
        print("error: the API key id is not a UUID; are VIAM_API_KEY_ID and VIAM_API_KEY swapped?", file=sys.stderr)
        return 2
    reconfigure = None
    if args.with_config_edits:
        if not args.part_id:
            print("error: --with-config-edits needs --part-id", file=sys.stderr)
            return 2
        if selected is not None and "live-reconfigure" not in selected:
            print("error: --with-config-edits needs live-reconfigure in --only", file=sys.stderr)
            return 2
        reconfigure = ReconfigureOptions(args.part_id, args.api_key_id, args.api_key)
    print(f"smoke cell run: {args.label}", flush=True)
    try:
        result = asyncio.run(main_async(args, selected, reconfigure))
    except CheckFailed as exc:
        print(f"FAIL setup - {exc}", flush=True)
        return 2
    except (asyncio.CancelledError, KeyboardInterrupt):
        print("FAIL setup - interrupted", flush=True)
        return 2
    except Exception as exc:
        # only the type: the message can carry the address or a credential
        print(f"FAIL setup - {safe_error(exc)} (the message is withheld; --debug prints it)", flush=True)
        if DEBUG:
            traceback.print_exc(file=sys.stderr)
        return 2
    if result.failed:
        return 1
    if result.passed == 0:
        print("FAIL run - no check passed", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
