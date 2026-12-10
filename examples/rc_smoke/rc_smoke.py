"""Live smoke test for the RC6 stack, run by hand against a sandbox machine.

    python examples/rc_smoke/rc_smoke.py <machine address> <api key id> <api key>

The machine must run examples/rc_smoke/rc_smoke.json (see the README next to
this file). The script connects, waits for the world to boot, then runs
numbered checks against the cell and prints PASS or FAIL for each one with the
values it measured. It exits 1 if any check failed. A failed check does not
stop the run; the checks that depend on it fail too, with a message saying so.

The geometry the checks compare against (the wall, the scale, the cube, the
initial pose) is read from rc_smoke.json, so the two cannot drift apart.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from viam.components.arm import Arm, JointPositions
from viam.components.base import Base
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.components.movement_sensor import MovementSensor
from viam.components.sensor import Sensor
from viam.proto.common import Pose, PoseInFrame
from viam.robot.client import RobotClient
from viam.services.motion import MotionClient

CONFIG = Path(__file__).with_name("rc_smoke.json")

# component names in rc_smoke.json
WORLD, ARM, CUP, FT = "sim-world", "arm", "cup", "wrist-ft"
SCALE, EYE, BASE, RANGE = "scale", "eye", "jetbot", "range"
FEED, CAMERA, MOTION, ODO = "feed", "overview-cam", "builtin", "odo"
PAYLOAD = "payload"  # the cube prop

JOINT_TOLERANCE_DEG = 1.0
WEIGHT_TOLERANCE = 0.10  # fraction of the cube's mass
RANGE_TOLERANCE_M = 0.02
DRIVE_MM = 200
DRIVE_TOLERANCE_MM = 40
FT_TARE_TOLERANCE_N = 1.0
PICK_ABOVE_M = 0.005  # the cup tip hovers this far over the cube's top face
CARRY_CLEARANCE_M = 0.17  # tip height over the platform when carrying
DROP_CLEARANCE_M = 0.12  # the cube's underside, over the platform, when it is let go


class CheckFailed(Exception):
    """A check's expectation was not met; the message carries the numbers."""


def require(condition: bool, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


# ---------------------------------------------------------------------------
# The cell, as rc_smoke.json describes it (millimetres in frames, metres here)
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
    holding: bool = False  # check 6 left the cube on the cup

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
            value = await probe()
            if value:
                return value
        except Exception as exc:
            last = exc
        await asyncio.sleep(interval_s)
    raise CheckFailed(f"timed out after {timeout_s:.0f} s waiting for {what}" + (f" ({last})" if last else ""))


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
    joints = list((await rig.arm.get_joint_positions()).values)
    error = joint_error_deg(joints, rig.cell.initial_joints_deg)
    shown = ", ".join(f"{j:.1f}" for j in joints)
    require(error <= JOINT_TOLERANCE_DEG, f"joints [{shown}] are {error:.2f} deg from the initial pose")
    return f"joints [{shown}] deg, worst error {error:.2f} deg"


async def check_force_torque_and_tare(rig: Rig) -> str:
    await rig.ft.do_command({"command": "untare"})  # a tare outlives a run, and a world reset
    reading = await rig.ft.get_readings()
    values = [float(reading[group][axis]) for group in ("force", "torque") for axis in "xyz"]
    require(all(math.isfinite(v) for v in values), f"non-finite wrench {values}")
    require(reading["tared"] is False, "untare did not clear the tare")
    reply = await rig.ft.do_command({"command": "tare"})
    require(reply.get("tared") is True, f"tare replied {dict(reply)}")
    after = await rig.ft.get_readings()
    force = [float(after["force"][axis]) for axis in "xyz"]
    require(after["tared"] is True, "readings do not say tared")
    require(max(abs(f) for f in force) <= FT_TARE_TOLERANCE_N, f"force after tare {force} N is not near 0")
    return f"force before {values[:3]} N; after tare {[round(f, 3) for f in force]} N"


async def check_scale_weighs_the_cube(rig: Rig) -> str:
    weight = await settled_weight(rig)
    mass = rig.cell.cube_mass_kg
    require(abs(weight - mass) <= WEIGHT_TOLERANCE * mass, f"weighs {weight:.4f} kg, expected {mass} kg +/- 10%")
    return f"{weight:.4f} kg for a {mass} kg cube"


async def check_range_reads_the_wall(rig: Rig) -> str:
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
    x, y = rig.cell.scale_xy_m
    carry_z = rig.cell.scale_top_m + CARRY_CLEARANCE_M + rig.cell.cube_size_m
    await move_tip(rig, x, y, carry_z)  # over the scale, clear of the cube
    await move_tip(rig, x, y, rig.cell.cube_top_m + PICK_ABOVE_M)
    grabbed = await rig.cup.grab()
    status = await rig.cup.is_holding_something()
    held = status.meta.get("held_prop", "")
    require(grabbed, "grab() returned False: nothing within reach of the cup")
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
    require(rig.holding, "no cube on the cup (check 6 did not pick it)")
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
    return f"count {before} -> {count}; the cube settles on the scale at {weight:.4f} kg"


async def check_spawner(rig: Rig) -> str:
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
    return f"spawned {reply['spawned']}; readings spawned 0 -> {after['spawned']}, active 0 -> {after['active']}; cleared {int(cleared)}"


async def check_world_reset(rig: Rig) -> str:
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
    images, _ = await rig.camera.get_images()
    require(len(images) >= 1 and len(images[0].data) > 0, "the camera returned no image data")
    return f"{len(images)} image(s), {len(images[0].data)} bytes in the first"


CHECKS: list[tuple[str, Callable[[Rig], Awaitable[str]]]] = [
    ("arm joints read the initial pose", check_initial_pose),
    ("force_torque reads finite values and tares", check_force_torque_and_tare),
    ("scale weighs the cube", check_scale_weighs_the_cube),
    ("range_sensor reads the wall distance", check_range_reads_the_wall),
    ("jetbot move_straight changes the range by the distance driven", check_jetbot_drives_toward_the_wall),
    ("suction picks the cube with motion.move", check_suction_picks_the_cube),
    ("a dropped cube trips the photo_eye", check_dropped_cube_trips_the_photo_eye),
    ("spawner spawns, readings change, clear works", check_spawner),
    ("world reset restores the arm; scale and photo_eye keep working", check_world_reset),
    ("camera serves an image", check_camera),
]


async def run_checks(rig: Rig) -> int:
    # Start every run from the spawn poses: an idle Jetbot creeps (about
    # 0.5 mm/s and 0.2 deg/s at real time, the same on 0.0.7-rc5), so a cell
    # left running drifts away from where the checks expect it.
    await rig.world.do_command({"command": "reset"})
    await asyncio.sleep(1.0)
    failures = 0
    for number, (name, check) in enumerate(CHECKS, start=1):
        started = time.monotonic()
        try:
            detail = await check(rig)
            verdict = "PASS"
        except CheckFailed as exc:
            detail, verdict = str(exc), "FAIL"
        except Exception as exc:  # a gRPC error, a missing key: the check failed, the run goes on
            detail, verdict = f"{type(exc).__name__}: {exc}", "FAIL"
            traceback.print_exc(file=sys.stderr)
        failures += verdict == "FAIL"
        print(f"{verdict} {number:02d} {name} - {detail} [{time.monotonic() - started:.1f} s]", flush=True)
    print(f"\n{len(CHECKS) - failures} of {len(CHECKS)} checks passed", flush=True)
    return failures


# ---------------------------------------------------------------------------
# Connecting
# ---------------------------------------------------------------------------


async def wait_for_boot(machine: RobotClient, timeout_s: float) -> None:
    """Wait for the world's status to say the sim booted and plays, and for
    every component the checks use to appear in the machine's resources."""
    needed = {WORLD, ARM, CUP, FT, SCALE, EYE, BASE, RANGE, FEED, CAMERA, ODO}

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


async def main_async(args: argparse.Namespace) -> int:
    options = RobotClient.Options.with_api_key(api_key=args.api_key, api_key_id=args.api_key_id)
    if args.disable_webrtc:
        assert options.dial_options is not None
        options.dial_options.disable_webrtc = True
    machine = await connect_when_online(args.address, options, args.boot_timeout)
    async with machine:
        await wait_for_boot(machine, args.boot_timeout)
        print(f"connected to {args.address}; the world is up", flush=True)
        return await run_checks(Rig(machine, Cell.load()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("address", help="machine address from the Viam CONNECT tab")
    parser.add_argument("api_key_id")
    parser.add_argument("api_key")
    parser.add_argument("--boot-timeout", type=float, default=600.0, help="seconds to wait for the world (default 600)")
    parser.add_argument("--disable-webrtc", action="store_true", help="dial directly, for an authenticated localhost viam-server")
    args = parser.parse_args()
    try:
        failures = asyncio.run(main_async(args))
    except CheckFailed as exc:
        print(f"FAIL 00 setup - {exc}", flush=True)
        return 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
