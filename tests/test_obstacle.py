import asyncio
import math
import threading

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.obstacle import IsaacObstacle, parse_obstacle
from isaac_module.models.world import IsaacWorld
from isaac_module.sim_manager import SimManager


def _config(name="table", attrs=None, parent="world"):
    cfg = ComponentConfig(
        name=name,
        attributes=dict_to_struct({"world": "sim-world", **(attrs or {})}),
    )
    cfg.frame.parent = parent
    return cfg


def _box(cfg, x=600, y=800, z=20):
    dims = cfg.frame.geometry.box.dims_mm
    dims.x, dims.y, dims.z = x, y, z
    return cfg


def test_box_in_meters_at_the_frame():
    cfg = _box(_config())
    cfg.frame.translation.x = 400
    spec = parse_obstacle(cfg)
    assert spec.kind == "box"
    assert spec.size == pytest.approx((0.6, 0.8, 0.02))
    assert spec.position == pytest.approx((0.4, 0.0, 0.0))
    assert spec.orientation_wxyz == pytest.approx((1.0, 0.0, 0.0, 0.0))
    assert spec.color == (0.7, 0.7, 0.7)
    assert spec.static_friction == spec.dynamic_friction == 1.0
    assert spec.visual_material is None


def test_geometry_offset_turns_with_the_frame():
    cfg = _box(_config())
    cfg.frame.translation.x = 1000
    cfg.frame.orientation.euler_angles.yaw = math.pi / 2
    center = cfg.frame.geometry.center
    center.x, center.z = 100, -10
    spec = parse_obstacle(cfg)
    # the frame's +X is the world's +Y, so the 100 mm offset lands on +Y
    assert spec.position == pytest.approx((1.0, 0.1, -0.01), abs=1e-9)
    w, _, _, z = spec.orientation_wxyz
    assert 2 * math.atan2(z, w) == pytest.approx(math.pi / 2)


def test_geometry_orientation_composes_with_the_frame():
    cfg = _box(_config())
    cfg.frame.orientation.euler_angles.yaw = math.pi / 2
    center = cfg.frame.geometry.center
    center.o_z, center.theta = 1, 90  # another 90 degrees about Z
    w, x, y, z = parse_obstacle(cfg).orientation_wxyz
    assert (x, y) == pytest.approx((0.0, 0.0), abs=1e-9)
    assert abs(2 * math.atan2(z, w)) == pytest.approx(math.pi)


def test_sphere_and_capsule():
    cfg = _config()
    cfg.frame.geometry.sphere.radius_mm = 50
    spec = parse_obstacle(cfg)
    assert (spec.kind, spec.size) == ("sphere", pytest.approx((0.05,)))

    cfg = _config()
    cfg.frame.geometry.capsule.radius_mm = 40
    cfg.frame.geometry.capsule.length_mm = 500
    spec = parse_obstacle(cfg)
    assert spec.kind == "capsule"
    assert spec.size == pytest.approx((0.04, 0.5))

    # a capsule no longer than its diameter is a sphere
    cfg.frame.geometry.capsule.length_mm = 80
    assert parse_obstacle(cfg).kind == "sphere"


def test_attributes():
    cfg = _box(
        _config(
            attrs={
                "color": [0.2, 0.4, 0.6],
                "static_friction": 0.5,
                "dynamic_friction": 0.3,
                "visual_material": "wood",
            }
        )
    )
    spec = parse_obstacle(cfg)
    assert spec.color == (0.2, 0.4, 0.6)
    assert (spec.static_friction, spec.dynamic_friction) == (0.5, 0.3)
    assert spec.visual_material == "wood"


@pytest.mark.parametrize(
    "build, message",
    [
        (lambda: ComponentConfig(name="table"), "set a frame"),
        (lambda: _box(_config(parent="arm")), 'parent must be "world"'),
        (lambda: _config(), "set frame.geometry"),
        (lambda: _box(_config(), z=0), "dims_mm must be positive"),
        (lambda: _box(_config(attrs={"color": [1, 2, 3]})), "color must be"),
        (lambda: _box(_config(attrs={"color": "red"})), "color must be"),
        (lambda: _box(_config(attrs={"static_friction": -1})), "non-negative"),
        (lambda: _box(_config(attrs={"visual_material": "marble"})), "visual_material"),
    ],
)
def test_invalid_configs(build, message):
    with pytest.raises(ValueError, match=message):
        IsaacObstacle.validate_config(build())


def test_capsule_shorter_than_its_diameter_is_refused():
    cfg = _config()
    cfg.frame.geometry.capsule.radius_mm = 40
    cfg.frame.geometry.capsule.length_mm = 50
    with pytest.raises(ValueError, match="at least twice"):
        parse_obstacle(cfg)


def test_world_is_required_and_returned_as_a_dependency():
    cfg = _box(_config())
    assert IsaacObstacle.validate_config(cfg) == (["sim-world"], [])
    cfg.attributes.Clear()
    with pytest.raises(ValueError, match='"world" attribute'):
        IsaacObstacle.validate_config(cfg)


@pytest.fixture(scope="module")
def sim():
    previous = SimManager._instance
    manager = SimManager()
    SimManager._instance = manager
    thread = threading.Thread(target=manager.main_loop, daemon=True)
    thread.start()
    IsaacWorld.new(
        ComponentConfig(name="sim-world", attributes=dict_to_struct({"mock": True})), {}
    )
    yield manager
    manager.request_stop()
    thread.join(timeout=5)
    SimManager._instance = previous


def test_lifecycle_in_mock_mode(sim):
    cfg = _box(_config())
    cfg.frame.translation.x = 400
    obstacle = IsaacObstacle.new(cfg, {})
    assert sim.obstacle_specs()["table"].position == pytest.approx((0.4, 0.0, 0.0))

    geometries = asyncio.run(obstacle.get_geometries())
    assert len(geometries) == 1
    assert geometries[0].label == "table"
    assert geometries[0].box.dims_mm.x == 600

    asyncio.run(obstacle.close())
    assert "table" not in sim.obstacle_specs()
    assert asyncio.run(obstacle.get_geometries()) == []


def test_closing_a_replaced_instance_keeps_the_replacement(sim):
    old = IsaacObstacle.new(_box(_config("fence")), {})
    moved = _box(_config("fence"))
    moved.frame.translation.y = 500
    new = IsaacObstacle.new(moved, {})
    asyncio.run(old.close())
    assert sim.obstacle_specs()["fence"].position == pytest.approx((0.0, 0.5, 0.0))
    asyncio.run(new.close())
    assert "fence" not in sim.obstacle_specs()


@pytest.fixture
def stage_manager(monkeypatch):
    """A SimManager whose world is an in-memory usd-core stage. usd-core has
    no PhysxSchema, so the PhysX collision offsets are recorded instead."""
    import sys
    from types import SimpleNamespace

    pytest.importorskip("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    offsets = {}

    class FakePhysxCollisionAPI:
        def __init__(self, prim):
            self.path = str(prim.GetPath())

        @classmethod
        def Apply(cls, prim):
            return cls(prim)

        def CreateRestOffsetAttr(self, value):
            offsets[(self.path, "rest")] = value

        def CreateContactOffsetAttr(self, value):
            offsets[(self.path, "contact")] = value

    monkeypatch.setitem(
        sys.modules,
        "pxr",
        SimpleNamespace(
            Gf=Gf,
            Sdf=Sdf,
            Usd=Usd,
            UsdGeom=UsdGeom,
            UsdPhysics=UsdPhysics,
            UsdShade=UsdShade,
            PhysxSchema=SimpleNamespace(PhysxCollisionAPI=FakePhysxCollisionAPI),
        ),
    )
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    manager = SimManager()
    manager.world = SimpleNamespace(stage=stage)
    manager._isaac = SimpleNamespace(get_prim_at_path=stage.GetPrimAtPath)
    return manager, stage, offsets


def _world_box(stage, path):
    from pxr import Usd, UsdGeom

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    box = cache.ComputeWorldBound(stage.GetPrimAtPath(path)).ComputeAlignedRange()
    return tuple(box.GetMin()), tuple(box.GetMax())


def test_a_box_obstacle_is_a_static_collider_in_the_stage(stage_manager):
    from pxr import UsdPhysics, UsdShade

    manager, stage, offsets = stage_manager
    cfg = _box(_config("table-1", {"static_friction": 0.4, "dynamic_friction": 0.3}))
    cfg.frame.translation.x = 400
    cfg.frame.orientation.euler_angles.yaw = math.pi / 2  # 600 mm x now runs along y
    cfg.frame.geometry.center.z = -10
    manager._author_obstacle(parse_obstacle(cfg))

    path = "/World/Obstacles/table_1"
    prim = stage.GetPrimAtPath(path)
    assert prim.GetTypeName() == "Cube"
    lo, hi = _world_box(stage, path)
    assert lo == pytest.approx((0.0, -0.3, -0.02), abs=1e-6)
    assert hi == pytest.approx((0.8, 0.3, 0.0), abs=1e-6)

    assert prim.HasAPI(UsdPhysics.CollisionAPI)
    assert not prim.HasAPI(UsdPhysics.RigidBodyAPI)  # fixed: no body, never moves
    assert offsets == {(path, "rest"): 0.0, (path, "contact"): 0.001}

    bound = UsdShade.MaterialBindingAPI(prim).GetDirectBinding("physics").GetMaterial()
    physics = UsdPhysics.MaterialAPI(bound.GetPrim())
    assert physics.GetStaticFrictionAttr().Get() == pytest.approx(0.4)
    assert physics.GetDynamicFrictionAttr().Get() == pytest.approx(0.3)
    look = UsdShade.MaterialBindingAPI(prim).GetDirectBinding().GetMaterial()
    assert str(look.GetPath()) == "/World/Looks/table_1_obstacle"


def test_sphere_and_capsule_obstacles_in_the_stage(stage_manager):
    manager, stage, _ = stage_manager
    cfg = _config("ball")
    cfg.frame.translation.z = 100
    cfg.frame.geometry.sphere.radius_mm = 50
    manager._author_obstacle(parse_obstacle(cfg))
    lo, hi = _world_box(stage, "/World/Obstacles/ball")
    assert lo == pytest.approx((-0.05, -0.05, 0.05), abs=1e-6)
    assert hi == pytest.approx((0.05, 0.05, 0.15), abs=1e-6)

    cfg = _config("post")
    cfg.frame.geometry.capsule.radius_mm = 40
    cfg.frame.geometry.capsule.length_mm = 500
    cfg.frame.geometry.center.z = 250
    manager._author_obstacle(parse_obstacle(cfg))
    prim = stage.GetPrimAtPath("/World/Obstacles/post")
    assert prim.GetTypeName() == "Capsule"
    lo, hi = _world_box(stage, "/World/Obstacles/post")
    assert lo == pytest.approx((-0.04, -0.04, 0.0), abs=1e-6)  # tip to tip, 500 mm
    assert hi == pytest.approx((0.04, 0.04, 0.5), abs=1e-6)


def test_removing_an_obstacle_clears_its_prims(stage_manager):
    manager, stage, _ = stage_manager
    manager._booted.set()
    manager.mock = False
    manager.run = lambda fn, timeout=30.0: fn()  # no sim thread here
    token = manager.add_obstacle(parse_obstacle(_box(_config())))
    # rebuilt in place with a new shape, as a config edit does
    cfg = _config()
    cfg.frame.geometry.sphere.radius_mm = 100
    new_token = manager.add_obstacle(parse_obstacle(cfg))
    assert stage.GetPrimAtPath("/World/Obstacles/table").GetTypeName() == "Sphere"

    manager.remove_obstacle("table", token)  # stale: the prim is the new instance's
    assert stage.GetPrimAtPath("/World/Obstacles/table").IsValid()
    manager.remove_obstacle("table", new_token)
    for path in (
        "/World/Obstacles/table",
        "/World/Obstacles/table_physics_material",
        "/World/Looks/table_obstacle",
    ):
        assert not stage.GetPrimAtPath(path).IsValid()
