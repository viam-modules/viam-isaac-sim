"""Wheeled bases: wheels per side, the ackermann limit, the jackal preset and
the chassis footprint box."""

import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Vector3
from viam.utils import dict_to_struct

from isaac_module import sim_manager
from isaac_module.models.base import IsaacBase
from isaac_module.sim_manager import (
    KNOWN_ASSETS,
    IsaacBaseHandle,
    MockBaseHandle,
    SimManager,
    wheeled_defaults,
)
from isaac_module.wheeled import (
    ackermann_clamp,
    agreed_radius,
    footprint_box,
    parse_wheel_sides,
    parse_wheeled_attrs,
    radius_from_points,
    track_from_joints,
    wants_closed_loop,
)

JACKAL_WHEELS = KNOWN_ASSETS["jackal"]["wheels"]


# --- attributes ---


def test_wheels_dict_and_wheel_joints_parse_to_sides():
    assert parse_wheel_sides({"wheel_joints": ["l", "r"]}) == (["l"], ["r"])
    assert parse_wheel_sides({"wheels": {"left": ["a", "b"], "right": ["c", "d"]}}) == (
        ["a", "b"],
        ["c", "d"],
    )
    assert parse_wheel_sides({}) is None
    # an asset's wheels fill in when none are set; the attribute wins
    assert parse_wheel_sides({}, KNOWN_ASSETS["jackal"]) == (
        JACKAL_WHEELS["left"],
        JACKAL_WHEELS["right"],
    )
    assert parse_wheel_sides({"wheel_joints": ["l", "r"]}, KNOWN_ASSETS["jackal"]) == (["l"], ["r"])
    assert parse_wheel_sides({}, KNOWN_ASSETS["jetbot"]) == (
        ["left_wheel_joint"],
        ["right_wheel_joint"],
    )


@pytest.mark.parametrize(
    "attrs, match",
    [
        ({"wheels": {"left": ["a"], "right": ["b"]}, "wheel_joints": ["a", "b"]}, "not both"),
        ({"wheels": {"left": ["a"]}}, "left"),
        ({"wheels": {"left": ["a"], "right": ["b"], "middle": ["c"]}}, "left"),
        ({"wheels": ["a", "b"]}, "left"),
        ({"wheels": {"left": [], "right": ["b"]}}, "wheels.left"),
        ({"wheels": {"left": "a", "right": ["b"]}}, "wheels.left"),
        ({"wheels": {"left": ["a", "a"], "right": ["b"]}}, "twice"),
        ({"wheels": {"left": ["a", "b"], "right": ["b"]}}, "both sides"),
        ({"wheel_joints": ["a"]}, "wheel_joints"),
        ({"wheel_joints": ["a", ""]}, "wheel_joints"),
    ],
)
def test_bad_wheel_sides_are_rejected(attrs, match):
    with pytest.raises(ValueError, match=match):
        parse_wheel_sides(attrs)


def test_wheeled_attrs_defaults_and_checks():
    assert parse_wheeled_attrs({}) == {
        "kinematics": "differential",
        "min_turning_radius_m": None,
        "planning_geometry": "box",
        "forward_axis": "+x",
        "closed_loop": None,
    }
    cfg = parse_wheeled_attrs(
        {"kinematics": "ackermann", "min_turning_radius_m": 1.5, "forward_axis": "-y"}
    )
    assert (cfg["kinematics"], cfg["min_turning_radius_m"], cfg["forward_axis"]) == (
        "ackermann", 1.5, "-y",
    )
    for attrs, match in [
        ({"kinematics": "ackermann"}, "min_turning_radius_m"),
        ({"kinematics": "ackermann", "min_turning_radius_m": 0}, "positive"),
        ({"kinematics": "ackermann", "min_turning_radius_m": "x"}, "min_turning_radius_m"),
        ({"min_turning_radius_m": 1.0}, "ackermann"),
        ({"kinematics": "swerve"}, "swerve_modules"),
        ({"kinematics": "tank"}, "kinematics"),
        ({"planning_geometry": "mesh"}, "not implemented"),
        ({"planning_geometry": "sphere"}, "planning_geometry"),
        ({"forward_axis": "up"}, "forward_axis"),
    ]:
        with pytest.raises(ValueError, match=match):
            parse_wheeled_attrs(attrs)


def test_validate_config_checks_wheeled_attrs_but_not_swerve_or_planar():
    def config(attrs):
        return ComponentConfig(
            name="b",
            attributes=dict_to_struct({"world": "w", "asset": "jackal", **attrs}),
        )

    IsaacBase.validate_config(config({}))
    with pytest.raises(ValueError, match="both"):
        IsaacBase.validate_config(
            config({"wheels": {"left": ["a"], "right": ["b"]}, "wheel_joints": ["a", "b"]})
        )
    with pytest.raises(ValueError, match="min_turning_radius_m"):
        IsaacBase.validate_config(config({"kinematics": "ackermann"}))
    IsaacBase.validate_config(config({"planar_joints": ["x", "y", "z"], "kinematics": "tank"}))


# --- N joints per side ---


class FakeController:
    def forward(self, command):
        lin, ang = command
        half = 0.4 / 2  # track 0.4 m, radius 0.1 m
        action = SimpleNamespace(
            joint_velocities=np.array([(lin - ang * half) / 0.1, (lin + ang * half) / 0.1])
        )
        return action


def _handle(sides):
    applied = []
    robot = SimpleNamespace(apply_wheel_actions=applied.append)
    return IsaacBaseHandle(None, robot, FakeController(), 0.1, 0.4, sides), applied


def test_every_joint_on_a_side_gets_that_sides_speed():
    handle, applied = _handle((2, 2))
    handle.set_velocity(0.5, 1.0)
    handle._on_physics_step(1 / 60)
    # wheel_dof_names are left, left, right, right
    assert list(applied[-1].joint_velocities) == pytest.approx([3.0, 3.0, 7.0, 7.0])
    handle2, applied2 = _handle((3, 1))
    handle2.set_velocity(0.5, 0.0)
    handle2._on_physics_step(1 / 60)
    assert list(applied2[-1].joint_velocities) == pytest.approx([5.0] * 4)


def test_one_joint_per_side_keeps_the_controllers_action():
    handle, applied = _handle((1, 1))
    handle.set_velocity(0.5, 0.0)
    handle._on_physics_step(1 / 60)
    assert list(applied[-1].joint_velocities) == pytest.approx([5.0, 5.0])
    assert handle.is_moving()
    handle.stop()
    assert not handle.is_moving()


# --- ackermann ---


def test_ackermann_clamp():
    assert ackermann_clamp(1.0, 0.5, 2.0) == pytest.approx(0.5)  # exactly the limit
    assert ackermann_clamp(1.0, 2.0, 2.0) == pytest.approx(0.5)
    assert ackermann_clamp(-1.0, 2.0, 2.0) == pytest.approx(0.5)  # reversing: speed's magnitude
    assert ackermann_clamp(1.0, -2.0, 2.0) == pytest.approx(-0.5)
    assert ackermann_clamp(1.0, 0.2, 2.0) == 0.2
    assert ackermann_clamp(0.0, 1.0, 2.0) == 0.0  # no speed, no turn


class RecordingHandle:
    wheel_radius = 0.1
    wheel_base = 0.4
    footprint = None

    def __init__(self):
        self.commands = []
        self.stopped = False

    def set_velocity(self, lin, ang, left=0.0):
        self.commands.append((lin, ang, left))

    def stop(self):
        self.stopped = True

    def is_moving(self):
        return bool(self.commands and self.commands[-1] != (0.0, 0.0, 0.0))


def _base(monkeypatch, attrs, handle=None):
    handle = handle or RecordingHandle()
    monkeypatch.setattr(
        SimManager, "get", classmethod(lambda cls: SimpleNamespace(create_base=lambda n, a: handle))
    )
    base = IsaacBase("b")
    base.reconfigure(
        ComponentConfig(name="b", attributes=dict_to_struct({"world": "w", **attrs})), {}
    )
    return base, handle


def test_ackermann_base_clamps_velocity_and_power(monkeypatch):
    base, handle = _base(
        monkeypatch,
        {"kinematics": "ackermann", "min_turning_radius_m": 2.0, "max_linear_mps": 1.0, "max_angular_rps": 3.0},
    )

    async def scenario():
        # 1 m/s with 90 deg/s (1.57 rad/s): limited to 0.5 rad/s
        await base.set_velocity(Vector3(x=0, y=1000, z=0), Vector3(x=0, y=0, z=90))
        lin, ang, left = handle.commands[-1]
        assert (lin, ang, left) == (1.0, pytest.approx(0.5), 0.0)
        # reversing turns the same way
        await base.set_velocity(Vector3(x=0, y=-1000, z=0), Vector3(x=0, y=0, z=-90))
        assert handle.commands[-1][1] == pytest.approx(-0.5)
        # a turn with no linear speed does nothing
        await base.set_velocity(Vector3(x=0, y=0, z=0), Vector3(x=0, y=0, z=90))
        assert handle.commands[-1] == (0.0, 0.0, 0.0)
        # power: full angular at half speed -> limit 0.25 rad/s
        await base.set_power(Vector3(x=0, y=0.5, z=0), Vector3(x=0, y=0, z=1.0))
        lin, ang, _ = handle.commands[-1]
        assert (lin, ang) == (pytest.approx(0.5), pytest.approx(0.25))
        await base.set_power(Vector3(x=0, y=0, z=0), Vector3(x=0, y=0, z=1.0))
        assert handle.commands[-1][:2] == (0.0, 0.0)
        # sideways motion is rejected, and nothing is sent
        n = len(handle.commands)
        with pytest.raises(ValueError, match="sideways"):
            await base.set_velocity(Vector3(x=100, y=1000, z=0), Vector3())
        with pytest.raises(ValueError, match="sideways"):
            await base.set_power(Vector3(x=0.5, y=0.5, z=0), Vector3())
        assert len(handle.commands) == n
        # Spin fails, MoveStraight still works
        with pytest.raises(ValueError, match="spin"):
            await base.spin(90, 45)
        props = await base.get_properties()
        assert props.turning_radius_meters == 2.0
        assert props.width_meters == 0.4

    asyncio.run(scenario())


def test_differential_base_does_not_clamp_and_reports_no_turning_radius(monkeypatch):
    base, handle = _base(monkeypatch, {"max_angular_rps": 3.0})

    async def scenario():
        await base.set_velocity(Vector3(x=0, y=0, z=0), Vector3(x=0, y=0, z=90))
        assert handle.commands[-1][1] == pytest.approx(math.radians(90))
        assert (await base.get_properties()).turning_radius_meters == 0.0

    asyncio.run(scenario())


def test_ackermann_timed_set_velocity_command_is_clamped_too(monkeypatch):
    base, handle = _base(monkeypatch, {"kinematics": "ackermann", "min_turning_radius_m": 1.0})

    async def scenario():
        await base.set_velocity(Vector3(y=500), Vector3(z=180))
        assert handle.commands[-1][1] == pytest.approx(0.5)

    asyncio.run(scenario())


# --- the jackal preset ---


def test_jackal_preset_metadata():
    jackal = KNOWN_ASSETS["jackal"]
    assert jackal["usd"] == ["/Isaac/Robots/Clearpath/Jackal/jackal.usd"]
    assert jackal["wheels"] == {
        "left": ["front_left_wheel_joint", "rear_left_wheel_joint"],
        "right": ["front_right_wheel_joint", "rear_right_wheel_joint"],
    }
    assert jackal["chassis_link"] == "base_link"
    assert wheeled_defaults({}, jackal) == (0.098, 0.375)
    assert wheeled_defaults({"wheel_radius": 0.1}, jackal) == (0.1, 0.375)
    assert wheeled_defaults({}, {}) == (0.05, 0.3)


def test_jackal_mock_base_reports_the_presets_wheels():
    handle = MockBaseHandle("j", {"asset": "jackal"})
    assert (handle.wheel_radius, handle.wheel_base) == (0.098, 0.375)
    assert handle.footprint is None


# --- creation on the sim thread (no Isaac) ---


def _fake_sim(prims, joints):
    """A SimManager whose Isaac pieces are fakes that record the wheel names."""
    manager = object.__new__(SimManager)
    made = {}

    class Robot:
        def __init__(self, **kw):
            self.dof_names = list(joints)
            made["robot"] = kw

    manager._isaac = SimpleNamespace(
        WheeledRobot=Robot,
        DifferentialController=lambda **kw: made.setdefault("controller", kw),
        get_prim_at_path=lambda path: prims.get(path),
        SingleXFormPrim=lambda path: SimpleNamespace(path=path),
    )
    manager.world = SimpleNamespace(
        scene=SimpleNamespace(add=lambda r: None), add_physics_callback=lambda n, f: None
    )
    manager._arm_articulations = {}
    manager._shared_bases = []
    manager._reset_world = lambda: None
    manager._restore_shared_base_gains = lambda: None
    manager._resolve_usd = lambda attrs: (None, KNOWN_ASSETS.get(attrs.get("asset"), {}))
    manager._require_prim = lambda path: None
    return manager, made


def test_creation_passes_every_wheel_joint_and_the_side_counts(monkeypatch):
    names = [*JACKAL_WHEELS["left"], *JACKAL_WHEELS["right"], "extra"]
    manager, made = _fake_sim({"/World/j": object()}, names)
    monkeypatch.setattr(
        sim_manager, "stage_wheels", lambda *a: (0.4, 0.1)
    )
    monkeypatch.setattr(
        sim_manager, "stage_footprint", lambda root, chassis, fwd: ((0.5, 0.6, 0.2), (0.0, 0.0, 0.1))
    )
    handle = manager._create_base_isaac("j", {"asset": "jackal"})
    assert made["robot"]["wheel_dof_names"] == [
        "front_left_wheel_joint", "rear_left_wheel_joint",
        "front_right_wheel_joint", "rear_right_wheel_joint",
    ]
    assert (made["controller"]["wheel_radius"], made["controller"]["wheel_base"]) == (0.1, 0.4)
    assert handle._sides == (2, 2)
    assert handle.footprint == ((0.5, 0.6, 0.2), (0.0, 0.0, 0.1))
    assert manager._shared_bases[0][2] == ("extra",)
    assert handle.closed_loop and handle._chassis.path == "/World/j/base_link"
    jetbot, _made = _fake_sim({"/World/b": object()}, ["left_wheel_joint", "right_wheel_joint"])
    assert jetbot._create_base_isaac("b", {"asset": "jetbot"}).closed_loop is False


def test_stage_failures_fall_back_to_the_presets_numbers(monkeypatch):
    manager, made = _fake_sim({"/World/j": object()}, [*JACKAL_WHEELS["left"], *JACKAL_WHEELS["right"]])

    def boom(*a):
        raise ValueError("no such joint")

    monkeypatch.setattr(sim_manager, "stage_wheels", boom)
    monkeypatch.setattr(sim_manager, "stage_footprint", boom)
    handle = manager._create_base_isaac("j", {"asset": "jackal"})
    assert (made["controller"]["wheel_radius"], made["controller"]["wheel_base"]) == (0.098, 0.375)
    assert handle.footprint is None


def test_set_wheel_attributes_win_over_the_stage(monkeypatch):
    manager, made = _fake_sim({"/World/j": object()}, [*JACKAL_WHEELS["left"], *JACKAL_WHEELS["right"]])
    monkeypatch.setattr(sim_manager, "stage_wheels", lambda *a: (0.4, 0.1))
    monkeypatch.setattr(sim_manager, "stage_footprint", lambda *a: None)
    manager._create_base_isaac("j", {"asset": "jackal", "wheel_radius": 0.12})
    assert (made["controller"]["wheel_radius"], made["controller"]["wheel_base"]) == (0.12, 0.4)


def test_a_base_with_no_wheels_says_how_to_name_them():
    manager, _ = _fake_sim({}, [])
    with pytest.raises(ValueError, match="wheels"):
        manager._create_base_isaac("b", {"usd_path": "x.usd"})


# --- geometry ---


def test_footprint_box_in_the_base_frame():
    # a ROS base (+x forward): 0.6 long in x, 0.4 wide in y, 0.2 to 0.5 high
    points = [(x, y, z) for x in (-0.2, 0.4) for y in (-0.2, 0.2) for z in (0.2, 0.5)]
    dims, center = footprint_box(points, "+x")
    assert dims == pytest.approx((0.4, 0.6, 0.3))  # x right (width), y forward (length), z
    assert center == pytest.approx((0.0, 0.1, 0.35))  # 0.1 ahead of the origin
    # a Viam-axes base keeps its x and y
    dims, center = footprint_box(points, "+y")
    assert dims == pytest.approx((0.6, 0.4, 0.3))
    assert center == pytest.approx((0.1, 0.0, 0.35))
    # facing -x: ahead is toward -x
    _, center = footprint_box(points, "-x")
    assert center == pytest.approx((0.0, -0.1, 0.35))
    assert footprint_box([], "+x") is None


def test_wheel_numbers_from_joint_positions_and_points():
    left = [(0.2, 0.19, 0.0), (-0.2, 0.19, 0.0)]
    right = [(0.2, -0.19, 0.0), (-0.2, -0.19, 0.0)]
    assert track_from_joints(left, right, "+x") == pytest.approx(0.38)
    # a +y-forward file has its sides along x
    assert track_from_joints([(-0.2, 0.0, 0.0)], [(0.2, 0.0, 0.0)], "+y") == pytest.approx(0.4)
    with pytest.raises(ValueError, match="apart"):
        track_from_joints(left, left, "+x")
    ring = [(0.098 * math.cos(t), 0.0, 0.098 * math.sin(t)) for t in np.linspace(0, 6.28, 12)]
    ring += [(x, y, z) for x, y, z in [(0.0, 0.05, 0.098)]]
    assert radius_from_points(ring, (0, 0, 0), (0, 1, 0)) == pytest.approx(0.098, abs=1e-3)
    # an offset anchor
    assert radius_from_points([(1.0, 0.5, 0.0)], (0.9, 0.0, 0.0), (0, 1, 0)) == pytest.approx(0.1)
    assert agreed_radius([0.098, 0.1]) == pytest.approx(0.099)
    with pytest.raises(ValueError, match="disagree"):
        agreed_radius([0.098, 0.12])
    with pytest.raises(ValueError, match="no collision"):
        agreed_radius([0.098, 0.0])


def test_get_geometries_serves_the_box_in_mm_or_nothing(monkeypatch):
    handle = RecordingHandle()
    handle.footprint = ((0.4, 0.6, 0.3), (0.0, 0.1, 0.35))
    base, _ = _base(monkeypatch, {}, handle)

    async def scenario():
        (geometry,) = await base.get_geometries()
        assert geometry.label == "b"
        assert geometry.WhichOneof("geometry_type") == "box"
        dims = geometry.box.dims_mm
        assert (dims.x, dims.y, dims.z) == pytest.approx((400.0, 600.0, 300.0))
        c = geometry.center
        assert (c.x, c.y, c.z) == pytest.approx((0.0, 100.0, 350.0))
        handle.footprint = None
        assert await base.get_geometries() == []

    asyncio.run(scenario())


# --- reading a stage ---


def _jackal_stage():
    """A jackal-like robot: base_link with a collision box, a collision box on
    a movable arm link (left out), and four wheels on revolute joints whose
    body0 is base_link."""
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.Xform.Define(stage, "/r")
    UsdGeom.Xform.Define(stage, "/r/base_link")
    body = UsdGeom.Cube.Define(stage, "/r/base_link/body")
    body.GetSizeAttr().Set(1.0)
    UsdGeom.Xformable(body).AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 0.2))
    UsdGeom.Xformable(body).AddScaleOp().Set(Gf.Vec3f(0.5, 0.4, 0.2))  # x 0.5 long, y 0.4 wide
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    # the chassis link rotated in the world must not matter
    UsdGeom.Xformable(stage.GetPrimAtPath("/r/base_link")).AddRotateZOp().Set(30.0)
    for name, x, y in [
        ("front_left", 0.2, 0.19), ("rear_left", -0.2, 0.19),
        ("front_right", 0.2, -0.19), ("rear_right", -0.2, -0.19),
    ]:
        link = UsdGeom.Xform.Define(stage, f"/r/{name}_wheel_link")
        UsdPhysics.RigidBodyAPI.Apply(link.GetPrim())
        wheel = UsdGeom.Cylinder.Define(stage, f"/r/{name}_wheel_link/collision")
        wheel.GetRadiusAttr().Set(0.098)
        wheel.GetHeightAttr().Set(0.1)
        wheel.GetAxisAttr().Set("Y")
        UsdPhysics.CollisionAPI.Apply(wheel.GetPrim())
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/r/joints/{name}_wheel_joint")
        joint.CreateBody0Rel().SetTargets(["/r/base_link"])
        joint.CreateBody1Rel().SetTargets([f"/r/{name}_wheel_link"])
        joint.CreateAxisAttr("Y")
        joint.CreateLocalPos0Attr(Gf.Vec3f(x, y, 0.0))
        joint.CreateLocalRot0Attr(Gf.Quatf(1, 0, 0, 0))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    UsdGeom.Xform.Define(stage, "/r/arm_link")
    arm = UsdGeom.Cube.Define(stage, "/r/arm_link/collision")
    arm.GetSizeAttr().Set(2.0)  # far bigger than the chassis: must be left out
    UsdPhysics.CollisionAPI.Apply(arm.GetPrim())
    swing = UsdPhysics.RevoluteJoint.Define(stage, "/r/joints/arm_joint")
    swing.CreateBody0Rel().SetTargets(["/r/base_link"])
    swing.CreateBody1Rel().SetTargets(["/r/arm_link"])
    swing.CreateAxisAttr("Z")
    return stage


def test_stage_footprint_is_the_chassis_boxes_without_wheels_or_movable_links():
    pytest.importorskip("pxr")
    from isaac_module.wheeled import stage_footprint

    stage = _jackal_stage()
    dims, center = stage_footprint(stage.GetPrimAtPath("/r"), "/r/base_link", "+x")
    assert dims == pytest.approx((0.4, 0.5, 0.2))  # width across, length ahead
    assert center == pytest.approx((0.0, 0.0, 0.2))


def test_stage_wheels_read_track_and_radius():
    pytest.importorskip("pxr")
    from isaac_module.wheeled import stage_wheels

    stage = _jackal_stage()
    track, radius = stage_wheels(
        stage.GetPrimAtPath("/r"),
        "/r/base_link",
        ["front_left_wheel_joint", "rear_left_wheel_joint"],
        ["front_right_wheel_joint", "rear_right_wheel_joint"],
        "+x",
    )
    assert track == pytest.approx(0.38)
    assert radius == pytest.approx(0.098, abs=1e-3)
    with pytest.raises(ValueError, match="nope"):
        stage_wheels(stage.GetPrimAtPath("/r"), "/r/base_link", ["nope"], ["front_right_wheel_joint"], "+x")


# --- closed-loop MoveStraight / Spin ---


class SlipChassis:
    """A chassis whose pose follows the commanded velocities, with slip: only
    `turn` of the commanded yaw rate and `drive` of the linear speed arrive."""

    def __init__(self, handle_ref, drive=0.86, turn=0.3, dt=1 / 60):
        self.x = self.y = self.yaw = 0.0
        self.handle_ref, self.drive, self.turn, self.dt = handle_ref, drive, turn, dt

    def get_world_pose(self):
        h = self.yaw / 2
        return np.array([self.x, self.y, 0.0]), np.array([math.cos(h), 0.0, 0.0, math.sin(h)])

    def advance(self):
        lin, ang = self.handle_ref().__dict__["_cmd"]
        self.x += self.drive * lin * math.cos(self.yaw) * self.dt
        self.y += self.drive * lin * math.sin(self.yaw) * self.dt
        self.yaw += self.turn * ang * self.dt


def _closed(sides=(2, 2), closed_loop=True, **slip):
    holder = []
    chassis = SlipChassis(lambda: holder[0], **slip)
    robot = SimpleNamespace(apply_wheel_actions=lambda a: None)
    handle = IsaacBaseHandle(
        None, robot, FakeController(), 0.1, 0.4, sides,
        chassis=chassis, closed_loop=closed_loop,
    )
    holder.append(handle)
    return handle, chassis


def _run(handle, chassis, kind, target, rate, steps=60 * 120):
    errors = []

    def go():
        try:
            handle.run_goal(kind, target, rate)
        except Exception as exc:
            errors.append(exc)

    import threading

    thread = threading.Thread(target=go)
    thread.start()
    for _ in range(steps):
        if not thread.is_alive():
            break
        handle._on_physics_step(chassis.dt)
        chassis.advance()
        if handle._goal is None and thread.is_alive():
            thread.join(0.05)
    thread.join(5)
    assert not thread.is_alive()
    return errors


@pytest.mark.parametrize("target", [0.4, -0.4])
def test_closed_loop_straight_lands_on_target_despite_slip(target):
    handle, chassis = _closed()
    assert _run(handle, chassis, "straight", target, 0.2) == []
    assert chassis.x == pytest.approx(target, abs=0.01)
    assert not handle.is_moving()


@pytest.mark.parametrize("degrees", [90.0, -90.0, 270.0])
def test_closed_loop_spin_lands_on_target_despite_slip(degrees):
    handle, chassis = _closed()
    assert _run(handle, chassis, "spin", math.radians(degrees), math.radians(45)) == []
    assert math.degrees(chassis.yaw) == pytest.approx(degrees, abs=2.0)
    assert not handle.is_moving()


def test_closed_loop_spin_unwraps_yaw_past_pi():
    handle, chassis = _closed(turn=1.0)
    chassis.yaw = math.radians(170)
    assert _run(handle, chassis, "spin", math.radians(40), math.radians(45)) == []
    assert math.degrees(chassis.yaw) == pytest.approx(210, abs=2.0)


def test_closed_loop_stall_raises_a_clear_error():
    handle, chassis = _closed(drive=0.0)
    errors = _run(handle, chassis, "straight", 0.4, 0.2)
    assert len(errors) == 1 and "stalled" in str(errors[0])
    assert not handle.is_moving()


def test_closed_loop_timeout_raises(monkeypatch):
    monkeypatch.setattr(sim_manager, "SWERVE_GOAL_MIN_WAIT_S", 0.05)
    monkeypatch.setattr(sim_manager, "SWERVE_GOAL_WAIT_FACTOR", 0.0)
    handle, _ = _closed()
    with pytest.raises(TimeoutError, match="didn't finish"):
        handle.run_goal("straight", 0.4, 0.2)  # no physics steps: a paused sim
    assert not handle.is_moving()


def test_closed_loop_move_is_superseded_by_a_new_command():
    handle, chassis = _closed()
    import threading

    errors = []
    thread = threading.Thread(
        target=lambda: errors.append(_try(handle.run_goal, "straight", 0.4, 0.2))
    )
    thread.start()
    while handle._goal is None:
        thread.join(0.01)
    handle.set_velocity(0.1, 0.0)
    thread.join(5)
    assert "superseded" in str(errors[0])


def _try(fn, *args):
    try:
        fn(*args)
    except Exception as exc:
        return exc


def test_closed_loop_dispatch_follows_wheels_and_attribute():
    def base_for(handle):
        base = IsaacBase("b")
        base._handle = handle
        return base

    skid, _ = _closed(sides=(2, 2), closed_loop=wants_closed_loop(None, (2, 2)))
    jetbot, _ = _closed(sides=(1, 1), closed_loop=wants_closed_loop(None, (1, 1)))
    assert base_for(skid)._closed_loop() is True
    assert base_for(jetbot)._closed_loop() is False
    assert wants_closed_loop(True, (1, 1)) is True
    assert wants_closed_loop(False, (2, 2)) is False
    assert base_for(_closed(sides=(2, 2), closed_loop=False)[0])._closed_loop() is False
    assert base_for(_closed(sides=(1, 1), closed_loop=True)[0])._closed_loop() is True
    # no run_goal at all (the mock base): open loop
    assert base_for(MockBaseHandle("m", {}))._closed_loop() is False


def test_closed_loop_attr_must_be_boolean():
    with pytest.raises(ValueError, match="closed_loop"):
        parse_wheeled_attrs({"closed_loop": "yes"})
    assert parse_wheeled_attrs({})["closed_loop"] is None
    assert parse_wheeled_attrs({"closed_loop": False})["closed_loop"] is False


def test_goal_finishes_within_tolerance_when_the_last_bit_cannot_move():
    """A Jackal in Isaac stopped 0.3 deg short of a 90 deg spin and then stalled."""
    import math

    from isaac_module.wheeled import DiffGoal

    goal = DiffGoal("spin", math.radians(90), math.radians(45))
    goal.command(0.0, 0.0, 0.0, 0.0)
    goal.command(0.0, 0.0, math.radians(89.7), 1.0)
    assert goal.done.is_set() and goal.error is None
