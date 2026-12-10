import asyncio
import math
import threading
from types import SimpleNamespace
from typing import ClassVar

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.range_sensor import IsaacRangeSensor
from isaac_module.range_sensor import (
    MockRangeSensorHandle,
    RangeSpec,
    measure,
    IsaacRangeSensorHandle,
    is_own,
    own_link_paths,
    ray_directions,
    under,
)
from isaac_module.models.utils import apply_range_sensor_frame_to_attrs
from isaac_module.sim_manager import MockBaseHandle, SimManager

BASE = {"world": "w", "parent_prim": "/World/bot/chassis"}


def spec(**kw):
    return RangeSpec.from_attrs({**BASE, **kw})


def config(**attrs):
    return ComponentConfig(
        name="bumper", attributes=dict_to_struct({**BASE, **attrs})
    )


@pytest.fixture
def manager(monkeypatch):
    m = SimManager()
    m.mock = True
    m._booted.set()
    m._sim_thread_id = threading.get_ident()
    monkeypatch.setattr(SimManager, "_instance", m)
    return m


@pytest.mark.parametrize(
    "bad",
    [
        {"cone_deg": -1},
        {"cone_deg": 180},
        {"rings": 0},
        {"rays_per_ring": 0},
        {"rings": 1.5},
        {"range_min_m": -0.1},
        {"range_min_m": float("nan")},
        {"range_max_m": float("inf")},
        {"cone_deg": float("nan")},
        {"local_position": 0.5},
        {"local_position": [0, float("inf"), 0]},
        {"local_orientation_rpy_deg": [0, float("nan"), 0]},
        {"mock_distance_m": float("nan")},
        {"range_max_m": -1},
        {"range_min_m": 2, "range_max_m": 1},
        {"range_min_m": 1, "range_max_m": 1},
        {"local_position": [0, 0]},
    ],
)
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        IsaacRangeSensor.validate_config(config(**bad))


def test_parent_prim_and_world_required():
    with pytest.raises(ValueError, match="parent_prim"):
        IsaacRangeSensor.validate_config(
            ComponentConfig(name="s", attributes=dict_to_struct({"world": "w"}))
        )
    with pytest.raises(ValueError, match="world"):
        IsaacRangeSensor.validate_config(
            ComponentConfig(name="s", attributes=dict_to_struct({"parent_prim": "/World/a"}))
        )


def test_valid_config_and_defaults():
    assert IsaacRangeSensor.validate_config(config()) == (["w"], [])
    IsaacRangeSensor.validate_config(config(cone_deg=0))
    IsaacRangeSensor.validate_config(config(cone_deg=179.9))
    s = spec()
    assert (s.cone_deg, s.rings, s.rays_per_ring) == (20.0, 2, 8)
    assert (s.range_min_m, s.range_max_m) == (0.02, 4.0)


def test_ray_count():
    assert len(ray_directions(spec())) == 1 + 2 * 8
    assert len(ray_directions(spec(rings=3, rays_per_ring=5))) == 1 + 3 * 5


def test_cone_zero_single_ray():
    assert ray_directions(spec(cone_deg=0)) == ((1.0, 0.0, 0.0),)


def test_ring_angles_and_unit_length():
    rays = ray_directions(spec(cone_deg=40, rings=2, rays_per_ring=4))
    assert rays[0] == (1.0, 0.0, 0.0)
    for idx, expected in [(1, 10.0), (5, 20.0)]:  # first ray of ring 1, ring 2
        off = math.degrees(math.acos(rays[idx][0]))
        assert off == pytest.approx(expected)
    for r in rays:
        assert math.sqrt(sum(c * c for c in r)) == pytest.approx(1.0)


def test_first_ray_toward_plus_y_then_plus_z():
    rays = ray_directions(spec(cone_deg=40, rings=1, rays_per_ring=4))
    first, second = rays[1], rays[2]
    assert first[1] > 0 and first[2] == pytest.approx(0.0)
    assert second[1] == pytest.approx(0.0, abs=1e-12) and second[2] > 0


def test_measure_nearest_across_rays():
    s = spec(cone_deg=40, rings=1, rays_per_ring=4)
    rays = ray_directions(s)
    hits = {rays[0]: 2.0, rays[3]: 0.7, rays[2]: 1.1}
    assert measure(s, lambda d: hits.get(d)) == 0.7


def test_measure_no_hit_is_max():
    assert measure(spec(range_max_m=1.5), lambda d: None) == 1.5


def test_measure_too_near_is_min():
    s = spec(range_min_m=0.05)
    assert measure(s, lambda d: 0.01) == 0.05


def test_measure_hit_beyond_max_ignored():
    s = spec(range_max_m=1.0)
    assert measure(s, lambda d: 3.0) == 1.0


def test_under():
    assert under("/World/bot/wheel", "/World/bot")
    assert under("/World/bot", "/World/bot")
    assert not under("/World/bot2/wheel", "/World/bot")
    assert not under("", "/World/bot")


def test_mock_default_and_override():
    assert MockRangeSensorHandle(spec(range_max_m=2.5)).readings() == {"distance": 2.5}
    assert MockRangeSensorHandle(spec(mock_distance_m=0.8)).readings() == {"distance": 0.8}
    assert MockRangeSensorHandle(spec(mock_distance_m=0.001)).readings() == {"distance": 0.02}


def test_resource_get_readings_and_do_command(manager):
    cfg = config(mock_distance_m=1.25)
    sensor = IsaacRangeSensor.new(cfg, {})
    assert asyncio.run(sensor.get_readings()) == {"distance": 1.25}
    assert asyncio.run(sensor.do_command({"x": 1})) == {}
    cfg2 = config(range_max_m=3)
    sensor.reconfigure(cfg2, {})
    assert asyncio.run(sensor.get_readings()) == {"distance": 3.0}
    asyncio.run(sensor.close())


# ---- config validation ----


def test_range_min_zero_allowed():
    IsaacRangeSensor.validate_config(config(range_min_m=0))
    assert spec(range_min_m=0).range_min_m == 0.0
    assert measure(spec(range_min_m=0), lambda d: 0.0) == 0.0


def test_scalar_local_position_names_component():
    with pytest.raises(ValueError, match="bumper.*local_position"):
        IsaacRangeSensor.validate_config(config(local_position=0.5))


# ---- frame folding ----

# MuJoCo examples/mobile-nav/rover-avoid.json bumper-left, in MuJoCo base axes
# (+X right, +Y forward)
MUJOCO_BUMPER_TRANSLATION = (-60, 155, 80)
MUJOCO_BUMPER_QUAT = {"w": 0.67189, "x": 0.07707, "y": -0.07062, "z": 0.73324}
# the same bumper in the chassis link's axes (+X forward, +Y left): turned -90 about z
BUMPER_TRANSLATION = (155, 60, 80)
BUMPER_QUAT = {"w": 0.99358, "x": 0.00456, "y": -0.10443, "z": 0.04338}


def frame_config(parent="rover", translation=BUMPER_TRANSLATION, quat=BUMPER_QUAT, **attrs):
    cfg = ComponentConfig(
        name="bumper-left", attributes=dict_to_struct({"world": "w", **attrs})
    )
    cfg.frame.parent = parent
    cfg.frame.translation.x, cfg.frame.translation.y, cfg.frame.translation.z = translation
    if quat is not None:
        q = cfg.frame.orientation.quaternion
        q.w, q.x, q.y, q.z = quat["w"], quat["x"], quat["y"], quat["z"]
    return cfg


def lookup(name):
    return {"rover": "/World/rover/chassis"}.get(name)


def test_frame_only_config_folds_into_prim_axes():
    from isaac_module.spatial import quat_rotate

    cfg = frame_config()
    IsaacRangeSensor.validate_config(cfg)  # no parent_prim needed
    attrs = apply_range_sensor_frame_to_attrs(cfg, {"world": "w"}, lookup)
    assert attrs["parent_prim"] == "/World/rover/chassis"
    # a base's frame is in its chassis link's axes (x forward, y left): no rotation
    assert attrs["local_position"] == pytest.approx([0.155, 0.06, 0.08])
    s = RangeSpec.from_attrs(attrs)
    axis = quat_rotate(s.local_orientation_wxyz, (1.0, 0.0, 0.0))
    # the bumper's cone points out the front of the rover (prim +X), within ~13 degrees of it
    assert axis[0] > 0.95 and abs(axis[1]) < 0.1 and 0.15 < axis[2] < 0.25  # tilted up ~12 deg


def test_frame_without_orientation_points_forward():
    from isaac_module.spatial import quat_rotate

    cfg = frame_config(translation=(100, 0, 0), quat=None)
    attrs = apply_range_sensor_frame_to_attrs(cfg, {"world": "w"}, lookup)
    assert attrs["local_position"] == pytest.approx([0.1, 0.0, 0.0])
    axis = quat_rotate(RangeSpec.from_attrs(attrs).local_orientation_wxyz, (1.0, 0.0, 0.0))
    assert axis == pytest.approx((1.0, 0.0, 0.0))  # the base's +X, forward


def test_mujoco_frame_ports_with_parent_prim_rpy():
    from isaac_module.spatial import quat_rotate

    cfg = frame_config(
        translation=MUJOCO_BUMPER_TRANSLATION,
        quat=MUJOCO_BUMPER_QUAT,
    )
    attrs = apply_range_sensor_frame_to_attrs(
        cfg, {"world": "w", "parent_prim_rpy_deg": [0, 0, -90]}, lookup
    )
    native = apply_range_sensor_frame_to_attrs(frame_config(), {"world": "w"}, lookup)
    assert attrs["local_position"] == pytest.approx(native["local_position"])
    a = quat_rotate(attrs["local_orientation_wxyz"], (1.0, 0.0, 0.0))
    b = quat_rotate(native["local_orientation_wxyz"], (1.0, 0.0, 0.0))
    assert a == pytest.approx(b, abs=1e-4)


def test_explicit_attrs_win_over_frame():
    cfg = frame_config()
    attrs = apply_range_sensor_frame_to_attrs(
        cfg,
        {
            "world": "w",
            "parent_prim": "/World/rover/body",
            "local_position": [0.08, 0, 0.05],
            "local_orientation_rpy_deg": [0, 0, 0],
        },
        lookup,
    )
    assert attrs["parent_prim"] == "/World/rover/body"
    assert attrs["local_position"] == [0.08, 0, 0.05]
    assert "local_orientation_wxyz" not in attrs


def test_parent_prim_rpy_override_and_non_base_parent():
    cfg = frame_config(parent="arm", translation=(10, 20, 30))
    with pytest.raises(ValueError, match="bumper-left.*not a configured base"):
        apply_range_sensor_frame_to_attrs(cfg, {"world": "w"}, lookup)
    attrs = apply_range_sensor_frame_to_attrs(
        cfg, {"world": "w", "parent_prim": "/World/arm/flange"}, lookup
    )
    assert attrs["local_position"] == pytest.approx([0.01, 0.02, 0.03])  # no base rotation
    attrs = apply_range_sensor_frame_to_attrs(
        frame_config(translation=(10, 20, 30)),
        {"world": "w", "parent_prim_rpy_deg": [0, 0, 0]},
        lookup,
    )
    assert attrs["local_position"] == pytest.approx([0.01, 0.02, 0.03])


def test_world_frame_is_the_world_pose():
    cfg = frame_config(parent="world", translation=(1000, 2000, 300), quat=None)
    attrs = apply_range_sensor_frame_to_attrs(cfg, {"world": "w"}, lookup)
    assert attrs["parent_prim"] == "/World"
    assert attrs["local_position"] == pytest.approx([1.0, 2.0, 0.3])  # no base rotation
    assert attrs["local_orientation_wxyz"] == pytest.approx([1, 0, 0, 0])
    IsaacRangeSensor.validate_config(cfg)  # no parent_prim needed
    attrs = apply_range_sensor_frame_to_attrs(
        cfg, {"world": "w", "parent_prim": "/World/a", "local_position": [0, 0, 1]}, lookup
    )
    assert attrs["parent_prim"] == "/World/a"
    assert attrs["local_position"] == [0, 0, 1]


def test_world_frame_with_explicit_parent_prim_is_ignored(monkeypatch):
    from isaac_module.models import utils

    warnings = []
    monkeypatch.setattr(utils.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    cfg = frame_config(parent="world", translation=(1000, 2000, 300), quat=None)
    attrs = apply_range_sensor_frame_to_attrs(
        cfg, {"world": "w", "parent_prim": "/World/a"}, lookup
    )
    assert attrs["parent_prim"] == "/World/a"
    assert "local_position" not in attrs  # the world pose is not an offset in /World/a
    assert "local_orientation_wxyz" not in attrs
    assert len(warnings) == 1


def test_world_frame_with_explicit_world_parent_prim_is_the_world_pose(monkeypatch):
    from isaac_module.models import utils

    warnings = []
    monkeypatch.setattr(utils.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    cfg = frame_config(parent="world", translation=(1000, 2000, 300), quat=None)
    for prim in ("/World", "/World/"):
        attrs = apply_range_sensor_frame_to_attrs(cfg, {"world": "w", "parent_prim": prim}, lookup)
        assert attrs["parent_prim"] == "/World"
        assert attrs["local_position"] == pytest.approx([1.0, 2.0, 0.3])
    assert warnings == []


def test_base_without_a_moving_body_needs_chassis_link_or_parent_prim(manager):
    manager._handles["rover"] = ({"prim_path": "/World/rover"}, MockBaseHandle("rover", {}))
    with pytest.raises(ValueError, match="chassis_link"):
        manager.base_mount_prim("rover")
    with pytest.raises(ValueError, match="bumper-left.*chassis_link"):
        IsaacRangeSensor.new(frame_config(), {})
    attrs = apply_range_sensor_frame_to_attrs(
        frame_config(), {"world": "w", "parent_prim": "/World/rover/body"}, manager.base_mount_prim
    )
    assert attrs["parent_prim"] == "/World/rover/body"
    assert attrs["local_position"] == pytest.approx([0.155, 0.06, 0.08])
    manager._handles["rover"] = (
        {"prim_path": "/World/rover", "chassis_link": "body"},
        MockBaseHandle("rover", {}),
    )
    assert manager.base_mount_prim("rover") == "/World/rover/body"
    manager._handles["rover"] = ({"asset": "jetbot"}, MockBaseHandle("rover", {}))
    assert manager.base_mount_prim("rover").endswith("/chassis")


def test_bad_parent_prim_rpy_fails_validate():
    with pytest.raises(ValueError, match="parent_prim_rpy_deg"):
        IsaacRangeSensor.validate_config(frame_config(parent_prim_rpy_deg=[0, 0]))
    with pytest.raises(ValueError, match="parent_prim_rpy_deg"):
        IsaacRangeSensor.validate_config(frame_config(parent_prim_rpy_deg=["a", 0, 0]))


def test_frame_parent_is_a_dependency():
    assert IsaacRangeSensor.validate_config(frame_config()) == (["w", "rover"], [])
    assert IsaacRangeSensor.validate_config(frame_config(parent="world")) == (["w"], [])
    with pytest.raises(ValueError, match="parent_prim"):
        IsaacRangeSensor.validate_config(
            ComponentConfig(name="b", attributes=dict_to_struct({"world": "w"}))
        )  # no frame, no parent_prim


def test_reconfigure_resolves_base_prim(manager):
    manager._handles["rover"] = (
        {"prim_path": "/World/rover", "chassis_link": "chassis"},
        MockBaseHandle("rover", {}),
    )
    assert manager.base_mount_prim("rover") == "/World/rover/chassis"
    assert manager.base_mount_prim("nope") is None
    sensor = IsaacRangeSensor.new(frame_config(), {})
    assert sensor._handle.spec.parent_prim == "/World/rover/chassis"
    assert sensor._handle.spec.local_position == pytest.approx((0.155, 0.06, 0.08))


# ---- own-robot link set ----


def test_own_link_paths_articulation_and_joints():
    bodies = {"/World/bot": ["/World/bot/chassis", "/World/bot/wheel_l"]}
    links = own_link_paths(
        "/World/bot/chassis",
        "/World/bot",
        lambda r: bodies[r],
        [("/World/bot/chassis", "/World/bot/wheel_r"), ("", "/World/bot/chassis")],
        "/World/bot/chassis",
    )
    assert links == {
        "/World/bot/chassis",
        "/World/bot/wheel_l",
        "/World/bot/wheel_r",
    }
    assert is_own("/World/bot/wheel_r/collision", links)
    assert not is_own("/World/bot2/wall", links)
    assert not is_own("/World/bot", links)  # a parent Xform is not a link


def test_own_link_paths_no_articulation_is_mount_only():
    links = own_link_paths("/World/fixture/", None, lambda r: [], [], None)
    assert links == {"/World/fixture"}


def test_own_link_paths_world_mount_owns_nothing():
    bodies = {"/World": ["/World/bot/chassis"]}
    assert own_link_paths("/World", None, lambda r: bodies[r], [], None) == frozenset()
    assert own_link_paths("/World/", "/World", lambda r: bodies[r], [], None) == frozenset()


# ---- IsaacRangeSensorHandle._read ----


class FakeXform:
    created: ClassVar[list] = []

    def __init__(self, path, reset_xform_properties=True):
        self.path = path
        self.reset = reset_xform_properties
        self.pose = ((1.0, 2.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        FakeXform.created.append(self)

    def get_world_pose(self):
        return self.pose


class FakeQuery:
    def __init__(self, hits):
        self.hits = hits  # fn(origin, direction) -> list of hit objects
        self.calls = []

    def raycast_all(self, origin, direction, max_d, report):
        self.calls.append((list(origin), list(direction), max_d))
        for h in self.hits(origin, direction):
            report(h)


def hit(distance, body="", collision=""):
    return SimpleNamespace(distance=distance, rigid_body=body, collision=collision)


def make_handle(hits, playing=True, links=frozenset({"/World/bot/chassis", "/World/bot/wheel"}), **kw):
    FakeXform.created = []
    sim = SimpleNamespace(
        _isaac=SimpleNamespace(SingleXFormPrim=FakeXform),
        world=SimpleNamespace(is_playing=lambda: playing),
        _reset_epoch=0,
        run=lambda fn: fn(),
    )
    h = IsaacRangeSensorHandle(sim, spec(cone_deg=0, **kw), "bumper")
    query = FakeQuery(hits)
    h._scene_query = lambda: query
    h.computed = 0

    def compute():
        h.computed += 1
        return links

    h._compute_links = compute
    return h, sim, query


def test_read_composes_pose_and_skips_own_robot(monkeypatch):
    # parent at (1,2,0) yawed +90deg: local +X points world +Y
    s = math.sqrt(0.5)
    monkeypatch.setattr(
        FakeXform, "get_world_pose", lambda self: ((1.0, 2.0, 0.0), (s, 0.0, 0.0, s))
    )
    h, sim, query = make_handle(
        lambda o, d: [
            hit(0.1, body="/World/bot/chassis"),
            hit(0.2, collision="/World/bot/wheel/collision"),
            hit(1.4, body="/World/wall"),
            hit(3.0, body="/World/far"),
        ],
        local_position=[0.5, 0.0, 0.25],
    )
    assert h.readings() == {"distance": 1.4}
    origin, direction, max_d = query.calls[0]
    # local (0.5, 0, 0.25) rotated 90deg about z -> (0, 0.5, 0.25)
    assert origin == pytest.approx([1.0, 2.5, 0.25])
    assert direction == pytest.approx([0.0, 1.0, 0.0])
    assert max_d == 4.0


def test_read_wraps_pose_without_resetting_xform_properties():
    # the default rewrites xform ops on a physics body while playing, which
    # invalidates PhysX tensor views (see PR #74)
    h, sim, query = make_handle(lambda o, d: [])
    h.readings()
    assert FakeXform.created
    assert all(x.reset is False for x in FakeXform.created)


def test_read_nothing_hit_is_max_and_all_own_is_max():
    h, _, _ = make_handle(lambda o, d: [hit(0.3, body="/World/bot/chassis")])
    assert h.readings() == {"distance": 4.0}


def test_read_rereads_pose_and_caches_links_until_reset():
    h, sim, query = make_handle(lambda o, d: [])
    before = len(FakeXform.created)
    h.readings()
    h.readings()
    # the mount's pose is read fresh each time (a cached wrapper went stale in Isaac)
    assert len(FakeXform.created) - before == 2
    assert h.computed == 1
    sim._reset_epoch += 1
    h.readings()
    assert h.computed == 2


def test_read_raises_when_not_playing():
    h, _, query = make_handle(lambda o, d: [], playing=False)
    with pytest.raises(RuntimeError, match="bumper.*not playing"):
        h.readings()
    assert query.calls == []


def test_world_mounted_sensor_reports_hits_under_world():
    # the real link computation for a world mount: nothing is "own"
    h, _, _ = make_handle(
        lambda o, d: [hit(0.7, body="/World/box"), hit(1.5, collision="/World/wall/c")],
        parent_prim="/World",
    )
    h._compute_links = lambda: own_link_paths("/World", None, lambda r: [], [], None)
    assert h.readings() == {"distance": 0.7}


# ---- review fixes ----


def test_ray_count_is_capped():
    assert spec(rings=100, rays_per_ring=100)  # 10000: allowed
    with pytest.raises(ValueError, match="at most 10000"):
        spec(rings=100, rays_per_ring=101)
    with pytest.raises(ValueError, match="at most 10000"):
        IsaacRangeSensor.validate_config(config(rings=10000, rays_per_ring=10000))


@pytest.mark.parametrize(
    "bad",
    [
        {"local_position": "123"},
        {"local_position": [True, False, True]},
        {"local_orientation_rpy_deg": "090"},
        {"local_orientation_wxyz": "1000"},
        {"local_position": {"x": 1, "y": 2, "z": 3}},
    ],
)
def test_vectors_reject_strings_bools_and_mappings(bad):
    with pytest.raises(ValueError):
        spec(**bad)


@pytest.mark.parametrize("bad", ["090", [True, False, True], ["0", "0", "0"], 5])
def test_parent_prim_rpy_rejects_strings_and_bools(bad):
    with pytest.raises(ValueError, match="parent_prim_rpy_deg"):
        IsaacRangeSensor.validate_config(frame_config(parent_prim_rpy_deg=bad))


def test_reset_world_bumps_reset_epoch():
    mgr = SimManager()
    mgr.world = SimpleNamespace(reset=lambda: None)
    before = mgr._reset_epoch
    mgr._reset_world()
    assert mgr._reset_epoch == before + 1


def test_base_mount_prim_through_create_base(manager):
    manager.create_base("rover", {"asset": "jetbot"})
    assert manager.base_mount_prim("rover").endswith("/rover/chassis")
    manager.create_base("tank", {"prim_path": "/World/tank", "chassis_link": "body"})
    assert manager.base_mount_prim("tank") == "/World/tank/body"
    manager.create_base("bare", {"prim_path": "/World/bare"})
    with pytest.raises(ValueError, match="chassis_link"):
        manager.base_mount_prim("bare")


def test_compute_links_on_an_in_memory_stage():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = Usd.Stage.CreateInMemory()
    for path in ("/World", "/World/bot", "/World/bot/chassis", "/World/bot/wheel_l",
                 "/World/bot/wheel_r", "/World/wall", "/World/other"):
        UsdGeom.Xform.Define(stage, path)
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath("/World/bot/chassis"))
    for path in ("/World/bot/chassis", "/World/bot/wheel_l", "/World/bot/wheel_r",
                 "/World/wall", "/World/other"):
        UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(path))
    for name, wheel in (("jl", "/World/bot/wheel_l"), ("jr", "/World/bot/wheel_r")):
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/World/bot/{name}")
        joint.GetBody0Rel().SetTargets(["/World/bot/chassis"])
        joint.GetBody1Rel().SetTargets([wheel])
    far = UsdPhysics.FixedJoint.Define(stage, "/World/fix")  # between two other bodies
    far.GetBody0Rel().SetTargets(["/World/wall"])
    far.GetBody1Rel().SetTargets(["/World/other"])
    sim = SimpleNamespace(world=SimpleNamespace(stage=stage), _reset_epoch=0)
    handle = IsaacRangeSensorHandle(sim, spec(parent_prim="/World/bot/chassis"), "bumper")
    assert handle._compute_links() == {
        "/World/bot/chassis",
        "/World/bot/wheel_l",
        "/World/bot/wheel_r",
    }


def test_ray_directions_are_computed_once_per_cone_shape():
    a = ray_directions(spec(cone_deg=30, rings=2, rays_per_ring=6))
    b = ray_directions(spec(cone_deg=30, rings=2, rays_per_ring=6, range_max_m=2.0))
    assert a is b
    assert ray_directions(spec(cone_deg=30, rings=3, rays_per_ring=6)) is not a
