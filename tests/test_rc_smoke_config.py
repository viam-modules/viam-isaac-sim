"""examples/rc_smoke/rc_smoke.json: the live smoke cell's config. Every
component must validate against the model it names, the frames must agree with
each other and with what the smoke script measures, and the whole cell must
build in mock mode. Nothing here needs Isaac."""

import asyncio
import importlib.util
import json
import math
import sys
import threading
from pathlib import Path

import pytest
from google.protobuf.json_format import ParseDict
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Geometry
from viam.utils import dict_to_struct

from isaac_module import models
from isaac_module.sim_manager import SimManager

SMOKE = Path(__file__).resolve().parent.parent / "examples" / "rc_smoke"
CONFIG = json.loads((SMOKE / "rc_smoke.json").read_text())
WORLD = "sim-world"
COMPONENTS = {c["name"]: c for c in CONFIG["components"]}
SERVICES = {s["name"]: s for s in CONFIG["services"]}


def model_classes():
    """{model triple: class} for every model the package registers."""
    out = {}
    for module in vars(models).values():
        for obj in vars(module).values() if hasattr(module, "__dict__") else ():
            if isinstance(obj, type) and getattr(obj, "__module__", "") == module.__name__ and hasattr(obj, "MODEL"):
                out[str(obj.MODEL)] = obj
    return out


def frame_proto(frame):
    """A config-JSON frame (millimetres, geometry as {"type": "box", "x", ...})
    as the ComponentConfig proto viam-server hands to validate_config."""
    out = {"parent": frame["parent"]}
    if "translation" in frame:
        out["translation"] = frame["translation"]
    if "orientation" in frame:
        raise NotImplementedError("the smoke cell places everything by translation alone")
    if "geometry" in frame:
        geometry = frame["geometry"]
        if geometry["type"] != "box":
            raise NotImplementedError(geometry["type"])
        center = geometry.get("translation", {})
        out["geometry"] = {
            "center": {"x": center.get("x", 0), "y": center.get("y", 0), "z": center.get("z", 0)},
            "box": {"dimsMm": {"x": geometry["x"], "y": geometry["y"], "z": geometry["z"]}},
        }
    return out


def component_proto(component):
    config = ComponentConfig(
        name=component["name"],
        api=component["api"],
        model=component["model"],
        attributes=dict_to_struct(component.get("attributes", {})),
        depends_on=component.get("depends_on", []),
    )
    if "frame" in component:
        ParseDict(frame_proto(component["frame"]), config.frame)
    return config


def smoke_script():
    spec = importlib.util.spec_from_file_location("rc_smoke", SMOKE / "rc_smoke.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["rc_smoke"] = module  # dataclasses resolves string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_the_module_is_pinned_to_the_registry_release_candidate():
    assert CONFIG["modules"] == [
        {
            "type": "registry",
            "name": "viam-labs_isaac-sim",
            "module_id": "viam-labs:isaac-sim",
            "version": "0.0.7-rc6",
        }
    ]


def test_every_component_names_a_registered_model_with_the_right_api():
    classes = model_classes()
    for name, component in COMPONENTS.items():
        assert component["model"] in classes, f"{name}: {component['model']} is not a registered model"
        assert str(classes[component["model"]].API) == component["api"], name


def test_the_cell_uses_each_new_feature_once():
    used = {c["model"].rsplit(":", 1)[1] for c in COMPONENTS.values()}
    assert used >= {"world", "arm", "gripper", "force_torque", "obstacle", "scale", "photo_eye",
                    "base", "range_sensor", "spawner", "camera"}
    arm = COMPONENTS["arm"]["attributes"]
    assert arm["asset"] == "ur5e" and "initial_joint_positions_deg" in arm and "drive_damping" in arm
    cup = COMPONENTS["cup"]["attributes"]
    assert cup["asset"] == "suction" and cup["suction_backend"] == "native"
    assert {c["model"] for c in COMPONENTS.values() if c["api"] == "rdk:component:generic"} >= {
        "viam-labs:isaac-sim:obstacle"
    }
    assert SERVICES["world_state_store"]["api"] == "rdk:service:world_state_store"
    assert SERVICES["world_state_store"]["model"] == "rdk:builtin:builtin"


@pytest.mark.parametrize("name", sorted(COMPONENTS))
def test_each_component_validates_and_only_depends_on_the_config(name):
    component = COMPONENTS[name]
    required, optional = model_classes()[component["model"]].validate_config(component_proto(component))
    known = set(COMPONENTS) | set(SERVICES)
    assert set(required) <= known, f"{name} requires {sorted(set(required) - known)}, which the config lacks"
    assert set(optional) <= known | {"world"}
    if name != WORLD:
        assert WORLD in required, f"{name} must depend on the world so viam-server starts it first"
        assert component["attributes"]["world"] == WORLD
    frame = component.get("frame")
    if frame and frame["parent"] != "world":
        assert frame["parent"] in required, f"{name} is framed on {frame['parent']} but does not depend on it"


def test_frames_form_a_tree_rooted_at_the_world():
    for name, component in COMPONENTS.items():
        parent = component.get("frame", {}).get("parent")
        assert parent is None or parent == "world" or parent in COMPONENTS, name
    for name in ("scale", "eye", "table", "wall", "jetbot", "overview-cam"):
        assert COMPONENTS[name]["frame"]["parent"] == "world", name
    assert COMPONENTS["range"]["frame"]["parent"] == "jetbot"
    assert COMPONENTS["wrist-ft"]["frame"] == {"parent": "arm"}  # no offset: the sensor frame is the flange
    assert COMPONENTS["scale"]["depends_on"] == ["feed"]  # it weighs the props that exist when it is built


def mm(component, axis):
    return component["frame"]["translation"][axis] / 1000.0


def test_the_cube_rests_on_the_scale_and_the_beam_crosses_it():
    cube = next(p for p in COMPONENTS[WORLD]["attributes"]["props"] if p["name"] == "payload")
    scale = COMPONENTS["scale"]
    eye = COMPONENTS["eye"]
    size = scale["attributes"]["size_m"]
    top = mm(scale, "z")
    # the platform box under the frame is the same box the planner sees
    geometry = scale["frame"]["geometry"]
    assert [geometry["x"], geometry["y"], geometry["z"]] == [v * 1000 for v in size]
    assert geometry["translation"]["z"] == -geometry["z"] / 2
    # the cube sits on the top face, inside the footprint, a hair above it
    x, y, z = cube["position"]
    assert abs(x - mm(scale, "x")) < size[0] / 2 and abs(y - mm(scale, "y")) < size[1] / 2
    assert 0.0 < z - cube["size"] / 2 - top < 0.005
    # the beam runs along +X across the platform at the cube's height, clear of the platform
    assert mm(eye, "y") == mm(scale, "y")
    assert top + 0.01 < mm(eye, "z") < top + cube["size"]
    reach = eye["attributes"]["range_m"]
    assert mm(eye, "x") < x - size[0] / 2 and mm(eye, "x") + reach > x + size[0] / 2
    assert cube["mass"] > 0


def test_the_suction_frame_is_the_cup_tip():
    cup = COMPONENTS["cup"]
    attrs = cup["attributes"]
    tip_mm = (attrs["local_position"][2] + attrs["cup_height_m"]) * 1000
    assert cup["frame"]["translation"] == {"x": 0, "y": 0, "z": pytest.approx(tip_mm)}
    assert "parent_prim" not in attrs  # the default follows the arm's real prim path


def test_the_jetbot_faces_the_wall_with_room_to_drive_and_the_arm_reaches_the_scale():
    script = smoke_script()
    cell = script.Cell.load()
    assert cell.expected_range_m > 0.5, "the wall must be well beyond the 200 mm drive plus the sensor's range floor"
    assert cell.expected_range_m - script.DRIVE_MM / 1000 > 0.2
    assert cell.expected_range_m < COMPONENTS["range"]["attributes"]["range_max_m"]
    wall = COMPONENTS["wall"]
    jetbot = COMPONENTS["jetbot"]
    half = wall["frame"]["geometry"]["y"] / 2000.0
    assert abs(mm(jetbot, "y") - mm(wall, "y")) < half  # the base is in the wall's footprint
    assert jetbot["attributes"]["closed_loop"] is True  # a 200 mm move is only accurate closed loop
    reach = math.hypot(*cell.scale_xy_m)
    assert reach + 0.1 < 0.85  # UR5e reach, with a margin
    # nothing else stands where the base or the spawner's parcels appear
    feed = COMPONENTS["feed"]["attributes"]["spawn_pose"]["position"]
    for other in ("scale", "jetbot", "table"):
        gap = math.hypot(feed[0] - mm(COMPONENTS[other], "x"), feed[1] - mm(COMPONENTS[other], "y"))
        assert gap > 0.5, other
    assert COMPONENTS["feed"]["attributes"]["start_paused"] is True


def test_the_smoke_script_names_components_the_config_has():
    script = smoke_script()
    for constant in ("WORLD", "ARM", "CUP", "FT", "SCALE", "EYE", "BASE", "RANGE", "FEED", "CAMERA"):
        assert getattr(script, constant) in COMPONENTS, constant
    assert script.PAYLOAD in {p["name"] for p in COMPONENTS[WORLD]["attributes"]["props"]}
    assert script.CHECKS and len(script.CHECKS) == len({name for name, _ in script.CHECKS})
    cell = script.Cell.load()
    assert cell.initial_joints_deg == COMPONENTS["arm"]["attributes"]["initial_joint_positions_deg"]
    assert cell.scale_top_m == pytest.approx(0.3) and cell.cube_mass_kg == 0.2


def test_the_obstacles_have_the_shape_the_frame_describes():
    for name in ("table", "wall"):
        proto = component_proto(COMPONENTS[name])
        assert proto.frame.geometry.WhichOneof("geometry_type") == "box", name
        assert isinstance(proto.frame.geometry, Geometry)


# ---- the whole cell builds in mock mode ---------------------------------------


@pytest.fixture(scope="module")
def mock_sim():
    previous = SimManager._instance
    manager = SimManager()
    SimManager._instance = manager
    thread = threading.Thread(target=manager.main_loop, daemon=True)
    thread.start()
    yield manager
    manager.request_stop()
    thread.join(timeout=5)
    SimManager._instance = previous


def test_the_cell_builds_in_mock_mode_in_dependency_order(mock_sim):
    classes = model_classes()
    built = {}
    # odo reads the jetbot's chassis link by prim path, which mock mode cannot
    # resolve (it only knows props); it is validated by the other tests
    mockable = {name: c for name, c in COMPONENTS.items() if name != "odo"}
    pending = dict(mockable)
    while pending:
        progressed = False
        for name, component in list(pending.items()):
            config = component_proto(component)
            if name == WORLD:
                config.attributes.CopyFrom(dict_to_struct({**component["attributes"], "mock": True}))
            cls = classes[component["model"]]
            required, _ = cls.validate_config(config)
            if not all(dep in built or dep == name for dep in required if dep in COMPONENTS and dep != name):
                continue
            built[name] = cls.new(config, {})
            del pending[name]
            progressed = True
        assert progressed, f"a dependency cycle or a missing component among {sorted(pending)}"
    assert set(built) == set(mockable)

    async def probe():
        status = await built[WORLD].do_command({"command": "status"})
        assert status["booted"] is True and status["mock"] is True
        assert (await built["scale"].get_readings())["weight_kg"] == 0.0
        assert (await built["range"].get_readings())["distance"] > 0
        assert (await built["eye"].get_readings())["count"] == 0
        assert (await built["feed"].do_command({"command": "spawn"}))["spawned"]
        assert (await built["wrist-ft"].get_readings())["tared"] is False
        assert await built["cup"].grab() is False  # nothing in reach of the mock cup
        await built["jetbot"].move_straight(10, 100)

    asyncio.run(probe())
    for component in reversed(list(built.values())):
        asyncio.run(component.close())


def test_odo_reads_the_chassis_link_the_range_sensor_rides():
    """Check 4 trusts odo for where the range sensor's mount is: it must read
    the jetbot's chassis link, the prim the range sensor is mounted on."""
    odo = COMPONENTS["odo"]
    assert odo["model"] == "viam-labs:isaac-sim:movement_sensor"
    assert COMPONENTS["range"]["frame"]["parent"] == "jetbot"
    assert COMPONENTS["jetbot"]["attributes"]["asset"] == "jetbot"
    # a base without prim_path spawns at /World/<name>; the jetbot asset's chassis link is "chassis"
    assert odo["attributes"]["prim_path"] == "/World/jetbot/chassis"
