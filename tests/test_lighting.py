import math
import threading

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module import lighting
from isaac_module.lighting import (
    DIRECTIONAL_INTENSITY,
    orientation_for,
    parse_lighting,
)
from isaac_module.models.world import IsaacWorld
from isaac_module.sim_manager import SimManager
from isaac_module.spatial import quat_rotate

# the config from a MuJoCo world: a light 6.8 m back, shining along +Y
MUJOCO_LIGHTING = {
    "lights": [
        {"type": "directional", "direction": [0, 1, 0], "position": [0, -6.8, 1.25]}
    ]
}


def test_unset_changes_nothing():
    spec = parse_lighting(None)
    assert spec.lights is None
    assert not spec.replaces_default_lights


def test_a_mujoco_lighting_config_parses_unchanged():
    spec = parse_lighting(MUJOCO_LIGHTING)
    (light,) = spec.lights
    assert light.type == "directional"
    assert light.direction == (0.0, 1.0, 0.0)
    assert light.position == (0.0, -6.8, 1.25)
    assert light.color == (0.7, 0.7, 0.7)
    assert light.shadows is True
    assert spec.replaces_default_lights


def test_defaults_match_mujoco():
    (down, sideways, point) = parse_lighting(
        {
            "lights": [
                {"direction": [1, 0, -1]},
                {"direction": [1, 0, 0]},
                {"type": "point"},
            ]
        }
    ).lights
    assert down.type == "directional"
    # 3 m up along its ray through the origin
    assert down.position == pytest.approx((-3.0, 0.0, 3.0))
    assert down.direction == pytest.approx((math.sqrt(0.5), 0.0, -math.sqrt(0.5)))
    assert sideways.position == (0.0, 0.0, 3.0)
    assert point.position == (0.0, 0.0, 3.0)
    assert point.direction == (0.0, 0.0, -1.0)


def test_empty_lights_still_replace_the_defaults():
    spec = parse_lighting({"lights": []})
    assert spec.lights == ()
    assert spec.replaces_default_lights
    assert not parse_lighting({"lights": [], "keep_default_light": True}).replaces_default_lights


def test_mujoco_only_keys_are_accepted_and_reported():
    spec = parse_lighting({"headlight": 0.5, "skybox": [[1, 1, 1], [0, 0, 0]]})
    assert spec.ignored == ("headlight", "skybox")
    assert spec.lights is None


@pytest.mark.parametrize(
    "raw, message",
    [
        ("bright", "must be an object"),
        ({"lamps": []}, "unknown keys"),
        ({"lights": {}}, "must be a list"),
        ({"lights": [{"type": "area"}]}, "type must be one of"),
        ({"lights": [{"direction": [0, 0, 0]}]}, "must not be zero"),
        ({"lights": [{"direction": [0, 1]}]}, "list of 3 numbers"),
        ({"lights": [{"color": [2, 0, 0]}]}, "from 0 to 1"),
        ({"lights": [{"shadows": "yes"}]}, "true or false"),
        ({"lights": [{"type": "spot", "cutoff_deg": 120}]}, "at most 90"),
        ({"lights": [{"cutoff_deg": 30}]}, "only applies to a spot"),
        ({"lights": [{"brightness": 2}]}, "unknown keys"),
        ({"keep_default_light": 1}, "true or false"),
    ],
)
def test_invalid(raw, message):
    with pytest.raises(ValueError, match=message):
        parse_lighting(raw)


@pytest.mark.parametrize(
    "direction",
    [(0, 0, -1), (0, 0, 1), (0, 1, 0), (1, 0, 0), (0.6, -0.8, 0), (0.3, 0.2, -0.93)],
)
def test_orientation_turns_the_lights_axis_onto_its_direction(direction):
    length = math.sqrt(sum(v * v for v in direction))
    unit = tuple(v / length for v in direction)
    assert quat_rotate(orientation_for(unit), (0.0, 0.0, -1.0)) == pytest.approx(unit, abs=1e-9)


@pytest.fixture
def stage():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdLux

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")
    # stand-ins for Isaac's default environment and a usd_stage's own light
    UsdGeom.Xform.Define(stage, "/World/defaultGroundPlane")
    UsdLux.DistantLight.Define(stage, "/World/defaultGroundPlane/DistantLight")
    UsdLux.SphereLight.Define(stage, "/World/defaultGroundPlane/Env/SphereLight")
    UsdLux.DomeLight.Define(stage, "/World/SceneDome")
    return stage


def _visibility(stage, path):
    from pxr import UsdGeom

    return UsdGeom.Imageable(stage.GetPrimAtPath(path)).ComputeVisibility()


def test_author_the_mujoco_light(stage):
    from pxr import UsdGeom, UsdLux

    lighting.author(stage, parse_lighting(MUJOCO_LIGHTING))
    prim = stage.GetPrimAtPath("/World/Lights/light_0")
    light = UsdLux.DistantLight(prim)
    assert light
    assert light.GetIntensityAttr().Get() == pytest.approx(DIRECTIONAL_INTENSITY)
    assert tuple(light.GetColorAttr().Get()) == pytest.approx((0.7, 0.7, 0.7))
    transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0)
    assert tuple(transform.ExtractTranslation()) == pytest.approx((0.0, -6.8, 1.25))
    emits = transform.TransformDir((0.0, 0.0, -1.0))
    assert tuple(emits) == pytest.approx((0.0, 1.0, 0.0), abs=1e-9)

    # the default environment's lights are off; a usd_stage's light is not
    for path in (
        "/World/defaultGroundPlane/DistantLight",
        "/World/defaultGroundPlane/Env/SphereLight",
    ):
        assert _visibility(stage, path) == UsdGeom.Tokens.invisible
    assert _visibility(stage, "/World/SceneDome") == UsdGeom.Tokens.inherited


def test_spot_and_point_lights(stage):
    from pxr import UsdLux

    lighting.author(
        stage,
        parse_lighting(
            {
                "lights": [
                    {"type": "spot", "position": [0.5, 0, 1.5], "cutoff_deg": 40, "shadows": False},
                    {"type": "point", "color": [1, 0.5, 0.25]},
                ]
            }
        ),
    )
    spot = stage.GetPrimAtPath("/World/Lights/light_0")
    assert UsdLux.SphereLight(spot).GetNormalizeAttr().Get() is True
    assert UsdLux.ShapingAPI(spot).GetShapingConeAngleAttr().Get() == pytest.approx(40)
    assert UsdLux.ShadowAPI(spot).GetShadowEnableAttr().Get() is False
    point = stage.GetPrimAtPath("/World/Lights/light_1")
    assert not point.HasAPI(UsdLux.ShapingAPI)
    assert tuple(UsdLux.SphereLight(point).GetColorAttr().Get()) == pytest.approx((1, 0.5, 0.25))


def test_reapplying_rebuilds_the_lights_and_restores_the_defaults(stage):
    from pxr import UsdGeom

    lighting.author(stage, parse_lighting({"lights": [{}, {}]}))
    lighting.author(stage, parse_lighting({"lights": [{}], "keep_default_light": True}))
    assert stage.GetPrimAtPath("/World/Lights/light_0").IsValid()
    assert not stage.GetPrimAtPath("/World/Lights/light_1").IsValid()
    path = "/World/defaultGroundPlane/DistantLight"
    assert _visibility(stage, path) == UsdGeom.Tokens.inherited

    lighting.author(stage, parse_lighting(None))
    assert not stage.GetPrimAtPath("/World/Lights").IsValid()
    assert _visibility(stage, path) == UsdGeom.Tokens.inherited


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


def _world(attrs):
    return ComponentConfig(
        name="sim-world", attributes=dict_to_struct({"mock": True, **attrs})
    )


def test_the_world_validates_and_applies_lighting_live(sim):
    with pytest.raises(ValueError, match="type must be one of"):
        IsaacWorld.validate_config(_world({"lighting": {"lights": [{"type": "area"}]}}))

    world = IsaacWorld.new(_world({"lighting": MUJOCO_LIGHTING}), {})
    assert sim._lighting.lights[0].position == (0.0, -6.8, 1.25)
    # a reconfigure changes the lights without restarting the sim
    world.reconfigure(_world({"lighting": {"lights": []}}), {})
    assert sim._lighting.lights == ()
