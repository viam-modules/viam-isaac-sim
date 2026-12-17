"""The floating-body force model and the motor / movement_sensor models,
exercised against the mock backend (the same force model Isaac uses, minus
PhysX) and against a fake RigidPrim view for the Isaac body handle."""

import asyncio
import math
import threading
import time
from types import SimpleNamespace

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.bodies import (
    GRAVITY_MPS2,
    BuoyancySpec,
    GeoOrigin,
    MockBodyHandle,
    MovementSensorSpec,
    ThrusterState,
    compass_heading_deg,
    net_wrench,
    quat_from_yaw,
    quat_to_rpy,
)
from isaac_module import bodies as bodies_module
from isaac_module.models.motor import IsaacMotor
from isaac_module.models.movement_sensor import IsaacMovementSensor
from isaac_module.models.world import IsaacWorld
from isaac_module.spatial import quat_conj, quat_from_axis_angle, quat_rotate
from isaac_module.sim_manager import IsaacBodyHandle, SimConfig, SimManager

IDENTITY = (1.0, 0.0, 0.0, 0.0)
STILL = (0.0, 0.0, 0.0)
# a 1.0 x 0.6 x 0.3 m, 20 kg box boat
BOAT = {"name": "boat", "type": "cube", "size": 1.0, "scale": [1.0, 0.6, 0.3], "mass": 20}


def _config(name: str, attrs: dict) -> ComponentConfig:
    return ComponentConfig(name=name, attributes=dict_to_struct(attrs))


def _spec(**overrides) -> BuoyancySpec:
    prop = dict(BOAT, buoyancy=overrides or True)
    return BuoyancySpec.from_prop(prop, water_level_m=0.0)


# ----------------------------------------------------------------------
# BuoyancySpec
# ----------------------------------------------------------------------


def test_buoyancy_spec_from_a_cube_prop():
    spec = _spec()
    assert spec.size_m == (1.0, 0.6, 0.3)
    assert spec.mass_kg == 20.0
    assert spec.waterplane_area_m2 == pytest.approx(0.6)
    assert spec.draft_m == pytest.approx(20.0 / (1000.0 * 0.6))
    assert spec.rest_z_m == pytest.approx(0.15 - spec.draft_m)
    assert spec.bottom_z_m == pytest.approx(-0.15)
    assert len(spec.points) == 4


def test_buoyancy_spec_is_none_without_the_block():
    assert BuoyancySpec.from_prop(dict(BOAT), 0.0) is None
    assert BuoyancySpec.from_prop(dict(BOAT, buoyancy=False), 0.0) is None


def test_buoyancy_spec_accepts_a_catamaran_style_block():
    spec = _spec(
        waterplane_area_m2=0.3,
        points=[[-0.33, 0.23], [0, 0.23], [0.33, 0.23], [-0.33, -0.23], [0, -0.23], [0.33, -0.23]],
        linear_damping=[1, 10, 100],
    )
    assert spec.waterplane_area_m2 == 0.3
    assert len(spec.points) == 6
    assert spec.linear_damping == (1.0, 10.0, 100.0)


def test_buoyancy_spec_for_a_usd_prop_needs_size():
    usd = {"name": "boat", "type": "usd", "usd_path": "x.usd", "mass": 5, "buoyancy": True}
    with pytest.raises(ValueError, match="size_m"):
        BuoyancySpec.from_prop(usd, 0.0)
    spec = BuoyancySpec.from_prop(dict(usd, buoyancy={"size_m": [0.5, 0.2, 0.1]}), 0.0)
    assert spec is not None and spec.size_m == (0.5, 0.2, 0.1)


@pytest.mark.parametrize(
    ("prop", "match"),
    (
        (dict(BOAT, buoyancy=True, fixed=True), "fixed"),
        ({k: v for k, v in dict(BOAT, buoyancy=True).items() if k != "mass"}, "mass"),
        (dict(BOAT, buoyancy=True, mass=10_000), "sink"),
        (dict(BOAT, buoyancy={"linear_damping": [-1, 0, 0]}), "linear_damping"),
        (dict(BOAT, buoyancy={"points": []}), "points"),
        (dict(BOAT, buoyancy="yes"), "buoyancy"),
    ),
)
def test_buoyancy_spec_rejects_bad_config(prop, match):
    with pytest.raises(ValueError, match=match):
        BuoyancySpec.from_prop(prop, 0.0)


# ----------------------------------------------------------------------
# net_wrench
# ----------------------------------------------------------------------


def test_buoyancy_balances_weight_at_rest_draft():
    spec = _spec()
    force, torque = net_wrench(spec, (0.0, 0.0, spec.rest_z_m), IDENTITY, STILL, STILL, [])
    assert force[2] == pytest.approx(spec.mass_kg * GRAVITY_MPS2, rel=1e-6)
    assert force[0] == force[1] == 0.0
    assert torque == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)


def test_buoyancy_restores_heave():
    spec = _spec()
    weight = spec.mass_kg * GRAVITY_MPS2
    low, _ = net_wrench(spec, (0.0, 0.0, spec.rest_z_m - 0.02), IDENTITY, STILL, STILL, [])
    high, _ = net_wrench(spec, (0.0, 0.0, spec.rest_z_m + 0.02), IDENTITY, STILL, STILL, [])
    assert low[2] > weight > high[2]
    # a body lifted clear of the water gets no lift at all
    dry, _ = net_wrench(spec, (0.0, 0.0, 5.0), IDENTITY, STILL, STILL, [])
    assert dry[2] == 0.0


def test_buoyancy_rights_a_rolled_body():
    spec = _spec()
    roll = math.radians(10.0)
    rolled = (math.cos(roll / 2), math.sin(roll / 2), 0.0, 0.0)  # +roll: left side down
    _, torque = net_wrench(spec, (0.0, 0.0, spec.rest_z_m), rolled, STILL, STILL, [])
    # the deeper (+Y) side gets more lift, which torques the body back
    assert torque[0] < 0.0
    assert abs(torque[1]) < 1e-9


def test_damping_opposes_motion_more_in_sway_than_surge():
    spec = _spec()
    pose = (0.0, 0.0, spec.rest_z_m)
    surge, _ = net_wrench(spec, pose, IDENTITY, (1.0, 0.0, 0.0), STILL, [])
    sway, _ = net_wrench(spec, pose, IDENTITY, (0.0, 1.0, 0.0), STILL, [])
    assert surge[0] < 0.0 and sway[1] < 0.0
    assert abs(sway[1]) > abs(surge[0])
    _, spin = net_wrench(spec, pose, IDENTITY, STILL, (0.0, 0.0, 1.0), [])
    assert spin[2] < 0.0


def test_thrusters_push_forward_and_differential_thrust_yaws():
    spec = _spec()
    left = ThrusterState("left", (-0.45, 0.25, -0.1), (1.0, 0.0, 0.0), force_n=10.0)
    right = ThrusterState("right", (-0.45, -0.25, -0.1), (1.0, 0.0, 0.0), force_n=10.0)
    pose = (0.0, 0.0, spec.rest_z_m)
    both, torque_both = net_wrench(spec, pose, IDENTITY, STILL, STILL, [left, right])
    assert both[0] == pytest.approx(20.0)
    assert torque_both[2] == pytest.approx(0.0, abs=1e-9)
    # left thruster alone: nose swings right, i.e. negative yaw torque
    _, torque_left = net_wrench(spec, pose, IDENTITY, STILL, STILL, [left])
    assert torque_left[2] == pytest.approx(-0.25 * 10.0)
    # the push follows the body's heading
    yawed = quat_from_yaw(math.pi / 2)
    turned, _ = net_wrench(spec, pose, yawed, STILL, STILL, [left, right])
    assert turned[0] == pytest.approx(0.0, abs=1e-9)
    assert turned[1] == pytest.approx(20.0)


def test_body_without_buoyancy_only_feels_its_thrusters():
    thruster = ThrusterState("t", (0.0, 0.0, 0.0), (0.0, 1.0, 0.0), force_n=3.0)
    force, torque = net_wrench(None, (0.0, 0.0, 1.0), IDENTITY, (5.0, 5.0, 5.0), STILL, [thruster])
    assert force == pytest.approx((0.0, 3.0, 0.0))
    assert torque == pytest.approx((0.0, 0.0, 0.0))


def test_compass_heading_is_clockwise_from_north():
    assert compass_heading_deg(IDENTITY) == pytest.approx(90.0)  # +X = east
    assert compass_heading_deg(quat_from_yaw(math.pi / 2)) == pytest.approx(0.0)  # north
    assert compass_heading_deg(quat_from_yaw(-math.pi / 2)) == pytest.approx(180.0)
    assert compass_heading_deg(quat_from_yaw(math.pi)) == pytest.approx(270.0)


def test_geo_origin_offsets():
    origin = GeoOrigin(40.7858, -73.9846, 2.0)
    lat, lon, alt = origin.to_geo(0.0, 0.0, 0.5)
    assert (lat, lon, alt) == pytest.approx((40.7858, -73.9846, 2.5))
    lat, lon, _ = origin.to_geo(0.0, 111_195.0, 0.0)  # one degree north
    assert lat == pytest.approx(41.7858, abs=1e-3)
    assert lon == pytest.approx(-73.9846)
    lat, lon, _ = origin.to_geo(100.0, 0.0, 0.0)  # east, scaled by cos(lat)
    assert lon > -73.9846
    assert lat == pytest.approx(40.7858)
    with pytest.raises(ValueError, match="origin"):
        GeoOrigin.from_attrs({"latitude": 95})


def test_movement_sensor_spec_rejects_negative_noise():
    with pytest.raises(ValueError, match="position_noise_m"):
        MovementSensorSpec.from_attrs({"position_noise_m": -1})


def test_movement_sensor_base_velocity_frame():
    """Wheel-odometry consumers (e.g. nav-stack SLAM) need body-frame twist."""
    from isaac_module.bodies import BodyState, MovementSensorHandle

    heading_north = BodyState(
        position=(0.0, 0.0, 0.0),
        orientation_wxyz=quat_from_yaw(math.pi / 2),
        linear_velocity=(0.0, 0.5, 0.0),  # driving forward (+X body) = north
        angular_velocity=(0.0, 0.0, 0.0),
        linear_acceleration=(0.0, 0.0, 0.0),
        sim_time_s=0.0,
    )
    body = SimpleNamespace(get_state=lambda: heading_north)
    world = MovementSensorHandle(body, MovementSensorSpec.from_attrs({})).readings()
    assert world["linear_velocity"]["y"] == pytest.approx(0.5)
    base = MovementSensorHandle(
        body, MovementSensorSpec.from_attrs({"velocity_frame": "base"})
    ).readings()
    # Viam base axes: +Y forward, +X right
    assert base["linear_velocity"]["y"] == pytest.approx(0.5)
    assert base["linear_velocity"]["x"] == pytest.approx(0.0, abs=1e-9)
    with pytest.raises(ValueError, match="velocity_frame"):
        MovementSensorSpec.from_attrs({"velocity_frame": "body"})


# ----------------------------------------------------------------------
# Mock end-to-end: world with a floating prop -> thrusters -> movement sensor
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def sim():
    previous = SimManager._instance
    manager = SimManager()
    SimManager._instance = manager
    thread = threading.Thread(target=manager.main_loop, daemon=True)
    thread.start()
    yield manager
    manager.request_stop()
    thread.join(timeout=5)
    SimManager._instance = previous


@pytest.fixture(scope="module")
def world(sim):
    return IsaacWorld.new(
        _config(
            "sim-world",
            {
                "mock": True,
                "water": {"level_m": 0.0, "size_m": 200},
                "props": [
                    dict(BOAT, position=[0.0, 0.0, 0.1], buoyancy=True),
                    {
                        "name": "piling",
                        "type": "cube",
                        "fixed": True,
                        "position": [5.0, 5.0, 0.5],
                        "scale": [0.3, 0.3, 2.0],
                    },
                ],
            },
        ),
        {},
    )


@pytest.fixture(scope="module")
def boat(world):
    left = IsaacMotor.new(
        _config(
            "left-thruster",
            {
                "world": "sim-world",
                "prop": "boat",
                "position": [-0.45, 0.23, -0.1],
                "max_thrust_n": 49,
                "max_rpm": 3000,
            },
        ),
        {},
    )
    right = IsaacMotor.new(
        _config(
            "right-thruster",
            {
                "world": "sim-world",
                "prop": "boat",
                "position": [-0.45, -0.23, -0.1],
                "max_thrust_n": 49,
                "max_rpm": 3000,
            },
        ),
        {},
    )
    sensor = IsaacMovementSensor.new(
        _config(
            "nav",
            {
                "world": "sim-world",
                "prop": "boat",
                "origin": {"latitude": 40.7858, "longitude": -73.9846, "altitude_m": 0},
            },
        ),
        {},
    )
    return SimpleNamespace(world=world, left=left, right=right, sensor=sensor)


def _run(coro):
    return asyncio.run(coro)


def _park(boat) -> None:
    _run(boat.left.stop())
    _run(boat.right.stop())
    _run(boat.world.do_command({"command": "park_props", "props": ["boat"]}))
    time.sleep(0.05)


def test_world_water_is_recorded_in_config(sim, world):
    assert sim.cfg.water == {"level_m": 0.0, "size_m": 200}
    assert sim.cfg.water_level_m() == 0.0
    assert SimConfig().water_level_m() == 0.0


def test_floating_prop_sits_at_its_rest_draft(boat):
    _park(boat)
    readings = _run(boat.sensor.get_readings())
    spec = BuoyancySpec.from_prop(dict(BOAT, buoyancy=True), 0.0)
    assert readings["sim_position_m"]["z"] == pytest.approx(spec.rest_z_m)
    assert readings["speed_mps"] == pytest.approx(0.0, abs=1e-3)


def test_two_thrusters_move_the_boat_forward(boat):
    _park(boat)
    before = _run(boat.sensor.get_readings())

    _run(boat.left.set_power(1.0))
    _run(boat.right.set_power(1.0))
    powered, power = _run(boat.left.is_powered())
    assert powered and power == 1.0
    assert _run(boat.left.is_moving())
    time.sleep(1.0)
    after = _run(boat.sensor.get_readings())

    assert after["sim_position_m"]["x"] > before["sim_position_m"]["x"] + 0.5
    assert abs(after["sim_position_m"]["y"] - before["sim_position_m"]["y"]) < 0.05
    assert after["speed_mps"] > 1.0
    # heading stays east while both thrusters push equally
    assert after["compass_heading"] == pytest.approx(90.0, abs=2.0)
    # GPS moved east of the origin, not north
    assert after["position"]["longitude"] > -73.9846
    assert after["position"]["latitude"] == pytest.approx(40.7858, abs=1e-5)

    _run(boat.left.stop())
    _run(boat.right.stop())
    assert not _run(boat.left.is_moving())
    time.sleep(0.3)
    coasting = _run(boat.sensor.get_readings())
    assert coasting["speed_mps"] < after["speed_mps"]


def test_differential_thrust_turns_the_boat(boat):
    _park(boat)
    _run(boat.left.set_power(1.0))
    _run(boat.right.set_power(-1.0))
    time.sleep(0.8)
    readings = _run(boat.sensor.get_readings())
    _run(boat.left.stop())
    _run(boat.right.stop())
    # left forward + right reverse spins the nose right (clockwise), so the
    # compass heading increases from east
    assert 95.0 < readings["compass_heading"] < 270.0
    assert readings["angular_velocity"]["z"] < 0.0
    assert math.hypot(readings["sim_position_m"]["x"], readings["sim_position_m"]["y"]) < 0.5


def test_world_set_prop_pose_moves_the_floating_prop(boat):
    yaw = math.pi / 2
    _run(
        boat.world.do_command(
            {
                "command": "set_prop_pose",
                "prop": "boat",
                "position": [5.0, -3.0, 0.0],
                "orientation_wxyz": [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)],
            }
        )
    )
    readings = _run(boat.sensor.get_readings())
    assert readings["sim_position_m"]["x"] == pytest.approx(5.0, abs=0.05)
    assert readings["sim_position_m"]["y"] == pytest.approx(-3.0, abs=0.05)
    assert readings["compass_heading"] == pytest.approx(0.0, abs=1.0)
    assert readings["speed_mps"] == pytest.approx(0.0, abs=1e-6)
    _park(boat)
    readings = _run(boat.sensor.get_readings())
    assert readings["sim_position_m"]["x"] == pytest.approx(0.0, abs=0.05)
    assert readings["compass_heading"] == pytest.approx(90.0, abs=1.0)


def test_movement_sensor_api_surface(boat):
    _park(boat)
    point, altitude = _run(boat.sensor.get_position())
    assert point.latitude == pytest.approx(40.7858, abs=1e-6)
    assert point.longitude == pytest.approx(-73.9846, abs=1e-6)
    assert altitude == pytest.approx(_spec().rest_z_m)
    heading = _run(boat.sensor.get_compass_heading())
    assert heading == pytest.approx(90.0, abs=1.0)
    orientation = _run(boat.sensor.get_orientation())
    assert orientation.o_z == pytest.approx(1.0)
    accel = _run(boat.sensor.get_linear_acceleration())
    assert accel.z == pytest.approx(GRAVITY_MPS2, abs=0.5)
    props = _run(boat.sensor.get_properties())
    assert props.position_supported and props.compass_heading_supported
    accuracy = _run(boat.sensor.get_accuracy())
    assert accuracy.position_nmea_gga_fix == 4
    velocity = _run(boat.sensor.get_linear_velocity())
    assert abs(velocity.x) < 0.05


def test_motor_go_for_integrates_revolutions_and_stops(boat):
    _park(boat)
    _run(boat.left.reset_zero_position(0.0))
    start = _run(boat.left.get_position())
    _run(boat.left.go_for(rpm=3000, revolutions=25))  # 0.5 s at max rpm
    assert not _run(boat.left.is_moving())
    revs = _run(boat.left.get_position())
    assert revs - start == pytest.approx(25.0, abs=4.0)
    props = _run(boat.left.get_properties())
    assert props.position_reporting is True
    status = _run(boat.left.do_command({"command": "status"}))
    assert status["body"] == "boat" and status["max_thrust_n"] == 49.0
    with pytest.raises(ValueError, match="rpm"):
        _run(boat.left.go_for(rpm=0, revolutions=1))


def test_go_for_target_is_enforced_on_the_physics_step():
    # the stop lands on the step that reaches the target, with the odometry
    # clamped to it, not whenever an RPC handler next polls
    state = ThrusterState("t", (0.0, 0.0, 0.0), (1.0, 0.0, 0.0))
    body = SimpleNamespace(_lock=threading.Lock())
    from isaac_module.bodies import MotorHandle

    handle = MotorHandle(body, state, max_thrust_n=10.0, reverse_thrust_n=5.0, max_rpm=600.0)
    assert handle.go_for(rpm=600.0, revolutions=3.0) == pytest.approx(3.0)
    assert state.force_n == 10.0 and state.rpm == 600.0
    for _ in range(29):  # 10 rev/s: 29 steps of 0.01 s is 2.9 revolutions
        state.tick(0.01)
    assert state.force_n == 10.0 and handle.is_powered()
    state.tick(0.01)
    assert state.revolutions == pytest.approx(3.0)
    assert state.force_n == 0.0 and state.rpm == 0.0 and not handle.is_powered()
    assert state.target_revolutions is None
    # a stopped thruster's odometry holds
    state.tick(0.01)
    assert state.revolutions == pytest.approx(3.0)
    # reverse: negative rpm with positive revolutions runs backwards
    handle.go_for(rpm=-600.0, revolutions=1.0)
    assert state.force_n == -5.0
    for _ in range(10):
        state.tick(0.01)
    assert state.revolutions == pytest.approx(2.0) and state.rpm == 0.0
    # a new command drops the pending target
    handle.go_for(rpm=600.0, revolutions=100.0)
    handle.set_power(0.5)
    assert state.target_revolutions is None and state.rpm == 300.0
    # re-zeroing mid-run keeps the distance left to run
    handle.go_for(rpm=600.0, revolutions=2.0)
    handle.reset_revolutions(0.0)
    assert state.target_revolutions == pytest.approx(2.0)
    handle.update_limits(max_thrust_n=20.0, reverse_thrust_n=5.0, max_rpm=1200.0)
    assert state.rpm == 1200.0 and state.force_n == 20.0
    assert state.target_revolutions == pytest.approx(2.0)
    # power is rpm / max_rpm, so the handle refuses a limit it cannot divide by
    for bad in (0.0, -600.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_rpm"):
            handle.update_limits(max_thrust_n=20.0, reverse_thrust_n=5.0, max_rpm=bad)
        with pytest.raises(ValueError, match="max_rpm"):
            MotorHandle(body, state, max_thrust_n=10.0, reverse_thrust_n=5.0, max_rpm=bad)
    assert handle.max_rpm == 1200.0 and state.rpm == 1200.0


def test_paired_thrusters_commanded_together_stop_together(boat):
    _park(boat)
    _run(boat.left.reset_zero_position(0.0))
    _run(boat.right.reset_zero_position(0.0))
    left, right = boat.left._h(), boat.right._h()
    left.go_for(3000.0, 25.0)
    right.go_for(3000.0, 25.0)
    deadline = time.monotonic() + 5.0
    while (left.is_powered() or right.is_powered()) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not left.is_powered() and not right.is_powered()
    assert left.revolutions() == pytest.approx(25.0) and right.revolutions() == pytest.approx(25.0)
    readings = _run(boat.sensor.get_readings())
    # both stopped on the same physics step, so the run stayed straight
    assert readings["compass_heading"] == pytest.approx(90.0, abs=1.0)
    assert readings["sim_position_m"]["x"] > 0.5


def test_motor_reconfigure_keeps_live_limits_and_odometry(boat):
    before = boat.left._h()
    boat.left.reconfigure(
        _config(
            "left-thruster",
            {"world": "sim-world", "prop": "boat", "position": [-0.45, 0.23, -0.1], "max_thrust_n": 30},
        ),
        {},
    )
    assert boat.left._h() is before
    assert before.max_thrust_n == 30.0
    # a moved thruster is re-registered on the body, keeping its odometry
    before.reset_revolutions(-7.0)
    boat.left.reconfigure(
        _config(
            "left-thruster",
            {"world": "sim-world", "prop": "boat", "position": [-0.5, 0.23, -0.1], "max_thrust_n": 49},
        ),
        {},
    )
    assert boat.left._h() is not before
    assert boat.left._h().revolutions() == pytest.approx(7.0)
    assert {t.name for t in boat.left._h().body.thrusters()} == {"left-thruster", "right-thruster"}


# ----------------------------------------------------------------------
# validation
# ----------------------------------------------------------------------


def test_validation_requires_world_and_a_body():
    deps, _ = IsaacMotor.validate_config(_config("m", {"world": "sim-world", "prop": "boat"}))
    assert list(deps) == ["sim-world"]
    deps, _ = IsaacMovementSensor.validate_config(
        _config("s", {"world": "sim-world", "prim_path": "/World/thing"})
    )
    assert list(deps) == ["sim-world"]
    with pytest.raises(ValueError, match="prop"):
        IsaacMotor.validate_config(_config("m", {"world": "sim-world"}))
    with pytest.raises(ValueError, match="world"):
        IsaacMovementSensor.validate_config(_config("s", {"prop": "boat"}))


def test_motor_on_a_missing_or_fixed_prop_fails_clearly(world):
    with pytest.raises(ValueError, match="unknown prop"):
        IsaacMotor.new(_config("lonely", {"world": "sim-world", "prop": "ghost"}), {})
    with pytest.raises(ValueError, match="fixed"):
        IsaacMotor.new(_config("stuck", {"world": "sim-world", "prop": "piling"}), {})
    with pytest.raises(ValueError, match="mock mode"):
        IsaacMotor.new(_config("prim", {"world": "sim-world", "prim_path": "/World/x"}), {})


# ----------------------------------------------------------------------
# Isaac body handle against a fake RigidPrim view
# ----------------------------------------------------------------------


class FakeView:
    def __init__(self, position, orientation):
        import numpy as np

        self.position = np.array([position], dtype=np.float32)
        self.orientation = np.array([orientation], dtype=np.float32)
        self.velocity = np.zeros((1, 6), dtype=np.float32)
        self.applied = []

    def get_world_poses(self):
        return self.position.copy(), self.orientation.copy()

    def get_velocities(self):
        return self.velocity.copy()

    def apply_forces_and_torques_at_pos(self, forces=None, torques=None, positions=None, is_global=True):
        self.applied.append((forces.copy(), torques.copy(), is_global))


def test_isaac_body_handle_applies_one_wrench_per_step():
    spec = _spec()
    sim = SimpleNamespace(world=SimpleNamespace(current_time=3.0))
    view = FakeView((0.0, 0.0, spec.rest_z_m - 0.05), IDENTITY)
    handle = IsaacBodyHandle(sim, "boat", spec, (0.0, 0.0, spec.rest_z_m), IDENTITY, view)
    thruster = handle.register_thruster("t", (-0.4, 0.0, 0.0), (1.0, 0.0, 0.0))
    thruster.force_n = 10.0
    thruster.rpm = 600.0

    handle._on_physics_step(1.0 / 60.0)

    assert len(view.applied) == 1
    forces, torques, is_global = view.applied[0]
    assert is_global is True
    assert forces[0][0] == pytest.approx(10.0)
    assert forces[0][2] > spec.mass_kg * GRAVITY_MPS2  # sitting low: extra lift
    state = handle.get_state()
    assert state.sim_time_s == 3.0
    assert thruster.revolutions == pytest.approx(600.0 / 60.0 / 60.0)
    assert quat_to_rpy(state.orientation_wxyz) == pytest.approx((0.0, 0.0, 0.0))


def test_isaac_body_handle_skips_the_apply_when_nothing_acts():
    sim = SimpleNamespace(world=SimpleNamespace(current_time=0.0))
    view = FakeView((0.0, 0.0, 1.0), IDENTITY)
    handle = IsaacBodyHandle(sim, "crate", None, (0.0, 0.0, 1.0), IDENTITY, view)
    handle._on_physics_step(0.01)
    assert view.applied == []
    assert handle.get_state().position == pytest.approx((0.0, 0.0, 1.0))


def test_isaac_body_handle_survives_a_physics_error_once():
    sim = SimpleNamespace(world=SimpleNamespace(current_time=0.0))

    class BrokenView(FakeView):
        def get_velocities(self):
            raise RuntimeError("physics view not ready")

    view = BrokenView((0.0, 0.0, 0.0), IDENTITY)
    handle = IsaacBodyHandle(sim, "boat", _spec(), (0.0, 0.0, 0.0), IDENTITY, view)
    handle._on_physics_step(0.01)
    handle._on_physics_step(0.01)
    assert view.applied == []
    assert handle._warned is True


# ----------------------------------------------------------------------
# damping stays stable for light bodies and large steps
# ----------------------------------------------------------------------


class IntegratingView(FakeView):
    """A RigidPrim stand-in that, like PhysX, holds the applied wrench for
    one step and integrates it with gravity (semi-implicit Euler, full 6 DOF,
    box inertia). Call `advance(dt)` after each `_on_physics_step`."""

    def __init__(self, position, orientation, mass_kg, size_m):
        super().__init__(position, orientation)
        length, width, height = size_m
        self.mass = mass_kg
        self.inertia = (
            mass_kg * (width * width + height * height) / 12.0,
            mass_kg * (length * length + height * height) / 12.0,
            mass_kg * (length * length + width * width) / 12.0,
        )
        self.pending = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))

    def apply_forces_and_torques_at_pos(self, forces=None, torques=None, positions=None, is_global=True):
        super().apply_forces_and_torques_at_pos(forces, torques, positions, is_global)
        self.pending = (tuple(float(v) for v in forces[0]), tuple(float(v) for v in torques[0]))

    def advance(self, dt: float) -> None:
        import numpy as np

        from isaac_module.spatial import quat_conj, quat_mul, quat_rotate

        force, torque = self.pending
        self.pending = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
        q = tuple(float(v) for v in self.orientation[0])
        v = [float(x) for x in self.velocity[0, :3]]
        w = [float(x) for x in self.velocity[0, 3:]]
        acc = [force[0] / self.mass, force[1] / self.mass, force[2] / self.mass - GRAVITY_MPS2]
        v = [v[i] + acc[i] * dt for i in range(3)]
        t_body = quat_rotate(quat_conj(q), torque)
        w_body = quat_rotate(quat_conj(q), tuple(w))
        w_body = tuple(w_body[i] + t_body[i] / self.inertia[i] * dt for i in range(3))
        w = list(quat_rotate(q, w_body))
        self.position[0] += np.array(v, dtype=np.float32) * dt
        speed = math.sqrt(sum(x * x for x in w))
        if speed > 0.0:
            half = speed * dt / 2.0
            dq = (math.cos(half), *(math.sin(half) * x / speed for x in w))
            q = quat_mul(dq, q)
            norm = math.sqrt(sum(x * x for x in q))
            q = tuple(x / norm for x in q)
        self.orientation[0] = np.array(q, dtype=np.float32)
        self.velocity[0, :3] = v
        self.velocity[0, 3:] = w


def _floater_prop(side: float, mass: float) -> dict:
    return {"name": "floater", "type": "cube", "size": side, "mass": mass, "buoyancy": True}


def _simulate(prop, z0, seconds, dt, *, orientation=IDENTITY, angular=(0.0, 0.0, 0.0), water=0.3):
    """Float `prop` through IsaacBodyHandle._on_physics_step at step `dt`.
    Returns the view and the largest |z| and |v| seen."""
    spec = BuoyancySpec.from_prop(prop, water_level_m=water)
    sim = SimpleNamespace(world=SimpleNamespace(current_time=0.0))
    view = IntegratingView((0.0, 0.0, z0), orientation, spec.mass_kg, spec.size_m)
    view.velocity[0, 3:] = angular
    handle = IsaacBodyHandle(sim, "floater", spec, (0.0, 0.0, z0), orientation, view)
    worst_z = worst_v = 0.0
    for _ in range(round(seconds / dt)):
        handle._on_physics_step(dt)
        view.advance(dt)
        worst_z = max(worst_z, abs(float(view.position[0, 2])))
        worst_v = max(worst_v, float(abs(view.velocity[0]).max()))
    assert handle._warned is False
    return spec, view, worst_z, worst_v


def _assert_settled(spec, view, worst_z):
    import numpy as np

    assert np.isfinite(view.position).all() and np.isfinite(view.velocity).all()
    assert worst_z < 5.0
    assert float(view.position[0, 2]) == pytest.approx(spec.rest_z_m, abs=0.005)
    assert float(abs(view.velocity[0, :3]).max()) < 1e-3
    assert float(abs(view.velocity[0, 3:]).max()) < 1e-3


def test_light_cube_settles_at_its_rest_draft_at_60hz():
    # the 0.1 m, 0.3 kg cube: c*dt/m = 8 in heave, so explicit damping diverged
    spec, view, worst_z, _ = _simulate(_floater_prop(0.1, 0.3), 0.5, 15.0, 1.0 / 60.0)
    assert spec.rest_z_m == pytest.approx(0.32)
    _assert_settled(spec, view, worst_z)


# A 0.3 x 0.3 x 0.05 m, 0.3 kg plate: its waterplane is wide enough to be
# stable upright (the 0.1 m cube above has a metacentric height below zero, as
# a real cube of that density does, so it only stays level by symmetry), and
# c*dt/I is about 2000 in roll at 60 Hz.
PLATE = {
    "name": "plate", "type": "cube", "size": 0.1, "scale": [3.0, 3.0, 0.5],
    "mass": 0.3, "buoyancy": True,
}


def test_light_plate_with_an_initial_spin_settles():
    spec, view, worst_z, _ = _simulate(PLATE, 0.4, 15.0, 1.0 / 60.0, angular=(0.5, 0.3, 0.2))
    _assert_settled(spec, view, worst_z)
    roll, pitch, _yaw = quat_to_rpy(tuple(float(v) for v in view.orientation[0]))
    assert abs(roll) < math.radians(1.0) and abs(pitch) < math.radians(1.0)


def test_tilted_light_plate_rights_itself_without_diverging():
    tilt = quat_from_axis_angle((1.0, 0.0, 0.0), math.radians(25.0))
    spec, view, worst_z, worst_v = _simulate(
        PLATE, 0.33, 15.0, 1.0 / 60.0, orientation=tilt, angular=(0.0, 0.3, 0.0)
    )
    _assert_settled(spec, view, worst_z)
    assert worst_v < 50.0
    roll, pitch, _yaw = quat_to_rpy(tuple(float(v) for v in view.orientation[0]))
    assert abs(roll) < math.radians(1.0) and abs(pitch) < math.radians(1.0)


def test_boat_dropped_from_height_still_settles_at_rest_z():
    spec, view, worst_z, _ = _simulate(BOAT | {"buoyancy": True}, 1.0, 15.0, 1.0 / 60.0, water=0.0)
    _assert_settled(spec, view, worst_z)


@pytest.mark.parametrize(
    "side, mass, dt",
    [
        (0.1, 0.3, 1.0 / 30.0),  # large step
        (0.1, 0.3, 1.0 / 20.0),  # very large step
        (0.1, 0.3, 1.0 / 240.0),  # small step
        (0.1, 0.05, 1.0 / 60.0),  # very light
        (0.3, 3.0, 1.0 / 60.0),  # marginal in roll before the fix
        (0.3, 3.0, 1.0 / 30.0),
        (0.5, 100.0, 1.0 / 60.0),  # heavy
        (0.5, 100.0, 1.0 / 20.0),
    ],
)
def test_floaters_settle_across_mass_and_step_size(side, mass, dt):
    spec, view, worst_z, _ = _simulate(_floater_prop(side, mass), 0.6, 20.0, dt)
    _assert_settled(spec, view, worst_z)


def _wrench_drag(spec, linear, angular, dt, orientation=IDENTITY):
    # the body hangs high in the air, so buoyancy is zero and only drag acts
    return net_wrench(spec, (0.0, 0.0, 50.0), orientation, linear, angular, [], dt=dt)


@pytest.mark.parametrize("dt", [1.0 / 240.0, 1.0 / 60.0, 1.0 / 20.0, 0.1])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 10.0, 1e3])
def test_one_step_of_drag_can_stop_a_body_but_never_reverse_it(dt, scale):
    spec = BuoyancySpec.from_prop(_floater_prop(0.1, 0.3), water_level_m=0.3)
    linear = (1.0 * scale, -2.0 * scale, 3.0 * scale)
    angular = (4.0 * scale, -5.0 * scale, 6.0 * scale)
    force, torque = _wrench_drag(spec, linear, angular, dt)
    for f, v in zip(force, linear):
        assert f * v <= 0.0
        assert abs(f) * dt / spec.mass_kg <= abs(v) * (1.0 + 1e-9)
    inertia = (
        spec.mass_kg * (0.01 + 0.01) / 12.0,
        spec.mass_kg * (0.01 + 0.01) / 12.0,
        spec.mass_kg * (0.01 + 0.01) / 12.0,
    )
    for t, w, i in zip(torque, angular, inertia):
        assert t * w <= 0.0
        assert abs(t) * dt / i <= abs(w) * (1.0 + 1e-9)


def test_boat_drag_is_unchanged_by_the_cap():
    spec = _spec()
    pose = (0.0, 0.0, spec.rest_z_m - 0.02)
    linear, angular = (2.0, -0.5, 0.3), (0.2, -0.1, 0.5)
    uncapped = net_wrench(spec, pose, IDENTITY, linear, angular, [])
    for dt in (1.0 / 240.0, 1.0 / 60.0, 1.0 / 30.0):
        assert net_wrench(spec, pose, IDENTITY, linear, angular, [], dt=dt) == uncapped


def test_net_wrench_without_a_step_applies_the_damping_as_configured():
    spec = BuoyancySpec.from_prop(_floater_prop(0.1, 0.3), water_level_m=0.3)
    force, _ = net_wrench(spec, (0.0, 0.0, 50.0), IDENTITY, (0.0, 0.0, 1.0), STILL, [])
    assert force[2] == pytest.approx(-(150.0 + 80.0))


@pytest.mark.parametrize("velocity, yaw_rate", [((1.0, -1.0, 0.0), 0.0), ((0.0, 0.0, 0.0), 5.0)])
def test_mock_body_with_a_light_hull_decays_without_reversing(velocity, yaw_rate):
    # separate cases: with both, the turning hull rotates its own velocity
    # into other body axes, which is kinematics and not damping
    spec = BuoyancySpec.from_prop(_floater_prop(0.1, 0.3), water_level_m=0.3)
    sim = SimpleNamespace(_step_callbacks={})
    handle = MockBodyHandle(sim, "floater", spec, 0.3, (0.0, 0.0, 0.0), IDENTITY)
    handle._velocity = velocity
    handle._yaw_rate = yaw_rate
    previous = (abs(velocity[0]), abs(velocity[1]), abs(yaw_rate))
    for _ in range(200):
        handle._on_step(1.0 / 60.0)
        now = (handle._velocity[0], -handle._velocity[1], handle._yaw_rate)
        assert all(-1e-12 <= n <= p + 1e-12 for n, p in zip(now, previous))
        previous = now


# ----------------------------------------------------------------------
# the cap on a non-cubic, tilted body, and the step that reaches it
# ----------------------------------------------------------------------

# 0.4 x 0.2 x 0.1 m, 0.3 kg. Solid-box inertia by hand, m (a^2 + b^2) / 12:
#   roll  0.3 * (0.2^2 + 0.1^2) / 12 = 0.00125
#   pitch 0.3 * (0.4^2 + 0.1^2) / 12 = 0.00425
#   yaw   0.3 * (0.4^2 + 0.2^2) / 12 = 0.005
BRICK = {"name": "brick", "type": "cube", "size": 0.1, "scale": [4.0, 2.0, 1.0], "mass": 0.3, "buoyancy": True}
BRICK_INERTIA = (0.00125, 0.00425, 0.005)


def _brick() -> BuoyancySpec:
    return BuoyancySpec.from_prop(BRICK, water_level_m=0.3)


def test_box_inertia_matches_the_hand_calculation():
    assert _brick().inertia == pytest.approx(BRICK_INERTIA)


@pytest.mark.parametrize("dt", [1.0 / 120.0, 1.0 / 60.0, 1.0 / 20.0])
def test_angular_cap_is_half_the_axis_inertia_over_the_step(dt):
    # fast enough that every axis is capped, with a different spin on each
    spec = _brick()
    angular = (300.0, -200.0, 100.0)
    _force, torque = _wrench_drag(spec, STILL, angular, dt)
    for t, w, inertia in zip(torque, angular, BRICK_INERTIA):
        assert t == pytest.approx(-0.5 * inertia / dt * w)
        # one step keeps at least half of the spin, whatever the axis
        assert abs(t) * dt / inertia <= 0.5 * abs(w) * (1.0 + 1e-9)


@pytest.mark.parametrize("dt", [1.0 / 120.0, 1.0 / 60.0, 1.0 / 20.0])
@pytest.mark.parametrize("scale", [1e-3, 1.0, 100.0])
def test_capped_drag_of_a_tilted_body_is_right_in_the_body_frame(dt, scale):
    spec = _brick()
    q = quat_from_axis_angle((1.0, 2.0, 3.0), math.radians(70.0))
    linear = (3.0 * scale, -4.0 * scale, 5.0 * scale)
    angular = (6.0 * scale, -7.0 * scale, 8.0 * scale)
    force, torque = _wrench_drag(spec, linear, angular, dt, orientation=q)
    v_body = quat_rotate(quat_conj(q), linear)
    w_body = quat_rotate(quat_conj(q), angular)
    expected_f = tuple(
        -min(spec.linear_damping[i] + spec.quadratic_damping[i] * abs(v_body[i]), spec.mass_kg / dt) * v_body[i]
        for i in range(3)
    )
    expected_t = tuple(
        -min(
            spec.angular_damping[i] + spec.angular_quadratic_damping[i] * abs(w_body[i]),
            0.5 * BRICK_INERTIA[i] / dt,
        )
        * w_body[i]
        for i in range(3)
    )
    assert force == pytest.approx(quat_rotate(q, expected_f))
    assert torque == pytest.approx(quat_rotate(q, expected_t))


def test_uncapped_drag_of_a_tilted_body_is_rotated_back_to_the_world():
    spec = _brick()
    q = quat_from_axis_angle((0.0, 0.0, 1.0), math.pi / 2.0)  # body x along world y
    force, _torque = net_wrench(spec, (0.0, 0.0, 50.0), q, (0.0, 1.0, 0.0), STILL, [])
    # world +y is body surge: coefficient 2 + 4.5 * 1, and the force opposes it
    assert force == pytest.approx((0.0, -6.5, 0.0), abs=1e-9)


def test_isaac_handle_gives_the_physics_step_to_the_cap(monkeypatch):
    seen = []
    real = bodies_module.net_wrench

    def spy(*args, **kwargs):
        seen.append(kwargs.get("dt"))
        return real(*args, **kwargs)

    monkeypatch.setattr(bodies_module, "net_wrench", spy)
    spec = _brick()
    sim = SimpleNamespace(world=SimpleNamespace(current_time=0.0))
    view = FakeView((0.0, 0.0, 50.0), IDENTITY)
    view.velocity[0, 2] = 10.0
    handle = IsaacBodyHandle(sim, "brick", spec, (0.0, 0.0, 50.0), IDENTITY, view)
    step = 1.0 / 25.0
    handle._on_physics_step(step)
    assert seen == [pytest.approx(step)]
    # heave is capped, so the force is exactly mass / step times the speed
    assert float(view.applied[0][0][0][2]) == pytest.approx(-spec.mass_kg / step * 10.0, rel=1e-5)


def test_mock_body_gives_the_cap_its_substep_not_the_frame_step():
    spec = _brick()
    sim = SimpleNamespace(_step_callbacks={})
    handle = MockBodyHandle(sim, "brick", spec, 0.3, (0.0, 0.0, 0.0), IDENTITY)
    steps = []
    real = handle._wrench

    def spy(position, orientation, linear, angular, dt):
        steps.append(dt)
        return real(position, orientation, linear, angular, dt)

    handle._wrench = spy
    handle._velocity = (5.0, 0.0, 0.0)
    handle._on_step(0.05)
    assert len(steps) == math.ceil(0.05 / bodies_module.MOCK_MAX_SUBSTEP_S)
    assert all(h <= bodies_module.MOCK_MAX_SUBSTEP_S + 1e-12 for h in steps)
    assert sum(steps) == pytest.approx(0.05)


# ----------------------------------------------------------------------
# review follow-ups
# ----------------------------------------------------------------------


def test_mock_get_prop_pose_follows_the_moving_body(boat):
    """get_prop_pose reports where the body is now, not where it spawned."""
    _park(boat)
    start = _run(boat.world.do_command({"command": "get_prop_pose", "prop": "boat"}))
    _run(boat.left.set_power(1.0))
    _run(boat.right.set_power(1.0))
    time.sleep(0.6)
    moved = _run(boat.world.do_command({"command": "get_prop_pose", "prop": "boat"}))
    _run(boat.left.stop())
    _run(boat.right.stop())
    assert moved["pose"]["position"][0] > start["pose"]["position"][0] + 0.2
    readings = _run(boat.sensor.get_readings())
    assert moved["pose"]["position"][0] == pytest.approx(readings["sim_position_m"]["x"], abs=0.1)


def test_mock_set_prop_pose_returns_the_floated_z(boat):
    """A body snaps to its rest draft; the reported pose says so."""
    result = _run(
        boat.world.do_command(
            {
                "command": "set_prop_pose",
                "prop": "boat",
                "position": [1.0, 1.0, 5.0],
                "orientation_wxyz": [1.0, 0.0, 0.0, 0.0],
            }
        )
    )
    assert result["position"][2] == pytest.approx(_spec().rest_z_m)
    queried = _run(boat.world.do_command({"command": "get_prop_pose", "prop": "boat"}))
    assert queried["pose"]["position"][2] == pytest.approx(_spec().rest_z_m)
    _park(boat)


def test_teleport_does_not_spike_the_imu(boat):
    _park(boat)
    _run(boat.left.set_power(1.0))
    _run(boat.right.set_power(1.0))
    time.sleep(0.5)
    _run(boat.left.stop())
    _run(boat.right.stop())
    # teleport while still moving fast, then read the very next samples
    _run(boat.world.do_command({"command": "park_props", "props": ["boat"]}))
    worst = 0.0
    for _ in range(5):
        accel = _run(boat.sensor.get_linear_acceleration())
        worst = max(worst, abs(accel.x), abs(accel.y))
        time.sleep(0.02)
    assert worst < 5.0  # a 1.5 m/s jump over one 10 ms step would read 150+


def test_removed_motor_detaches_from_the_body(world):
    extra = IsaacMotor.new(
        _config("extra-thruster", {"world": "sim-world", "prop": "boat", "position": [0, 0, 0]}),
        {},
    )
    body = extra._h().body
    _run(extra.set_power(0.5))
    assert "extra-thruster" in {t.name for t in body.thrusters()}
    _run(extra.close())
    assert "extra-thruster" not in {t.name for t in body.thrusters()}
    assert "extra-thruster" not in SimManager.get()._handles
    with pytest.raises(RuntimeError, match="not attached"):
        _run(extra.set_power(0.5))


def test_go_for_waits_on_sim_time_odometry(boat, monkeypatch):
    _park(boat)
    _run(boat.left.reset_zero_position(0.0))
    handle = boat.left._h()
    # freeze the clock the odometry integrates against: a wall-clock sleep
    # would return long before the revolutions arrive
    original_tick = handle._state.tick
    ticks = []

    def slow_tick(dt):
        ticks.append(dt)
        original_tick(dt * 0.25)

    monkeypatch.setattr(handle._state, "tick", slow_tick)
    started = time.monotonic()
    _run(boat.left.go_for(rpm=3000, revolutions=5))  # 0.1 s of sim time at max rpm
    elapsed = time.monotonic() - started
    assert elapsed > 0.3  # four times slower than the wall clock
    assert _run(boat.left.get_position()) == pytest.approx(5.0, abs=1.0)
    assert not _run(boat.left.is_moving())


def test_go_for_times_out_when_the_sim_is_paused(boat, monkeypatch):
    import isaac_module.models.motor as motor_module

    _park(boat)
    handle = boat.left._h()
    monkeypatch.setattr(handle._state, "tick", lambda dt: None)  # odometry frozen
    monkeypatch.setattr(SimManager.get(), "sim_time_s", lambda: 1.0)  # clock frozen
    monkeypatch.setattr(motor_module, "GO_FOR_STALL_TIMEOUT_S", 0.1)
    with pytest.raises(TimeoutError, match="stopped advancing"):
        _run(boat.left.go_for(rpm=3000, revolutions=5))
    assert not _run(boat.left.is_moving())


def test_prim_path_bodies_are_keyed_by_full_path():
    from isaac_module.sim_manager import _body_key

    assert _body_key("/World/A/hull") == "World_A_hull"
    assert _body_key("/World/B/hull") == "World_B_hull"
    assert _body_key("/World/A/hull") != _body_key("/World/B/hull")
