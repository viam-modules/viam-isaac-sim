"""examples/smoke/smoke.json: the live smoke cell's config. Every
component must validate against the model it names, the frames must agree with
each other and with what the smoke script measures, and the whole cell must
build in mock mode. Nothing here needs Isaac."""

import asyncio
import copy
import importlib.util
import inspect
import json
import math
import os
import re
import signal
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.protobuf.json_format import ParseDict
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Geometry
from viam.utils import dict_to_struct

from isaac_module import models
from isaac_module.sim_manager import SimManager

SMOKE = Path(__file__).resolve().parent.parent / "examples" / "smoke"
META = json.loads((SMOKE.parent.parent / "meta.json").read_text())
CONFIG = json.loads((SMOKE / "smoke.json").read_text())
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
    spec = importlib.util.spec_from_file_location("smoke", SMOKE / "smoke.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["smoke"] = module  # dataclasses resolves string annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_the_module_entry_is_unpinned_by_default():
    assert CONFIG["modules"] == [
        {
            "type": "registry",
            "name": "viam-labs_isaac-sim",
            "module_id": "viam-labs:isaac-sim",
            "version": "latest-with-prerelease",
        }
    ]


# Models in meta.json that the cell does not configure, each with the reason.
# A new model must be added to the cell or to this table, with a reason.
NOT_IN_CELL = {
    "viam-labs:isaac-sim:lidar": "needs an RTX lidar sensor asset and a second scan scene; covered offline",
    "viam-labs:isaac-sim:motor": "drives thruster and floating props, which the cell has none of; covered offline",
}


def test_every_model_is_in_the_cell_or_listed_with_a_reason():
    in_meta = {m["model"] for m in META["models"]}
    in_cell = {c["model"] for c in COMPONENTS.values() if c["model"].startswith("viam-labs:isaac-sim:")}
    assert in_cell <= in_meta, f"the cell uses models meta.json lacks: {sorted(in_cell - in_meta)}"
    assert not in_cell & set(NOT_IN_CELL), "a model is both in the cell and in NOT_IN_CELL"
    assert in_cell | set(NOT_IN_CELL) == in_meta, (
        f"decide for {sorted(in_meta - in_cell - set(NOT_IN_CELL))}: add it to the cell or to NOT_IN_CELL; "
        f"stale NOT_IN_CELL entries: {sorted(set(NOT_IN_CELL) - in_meta)}"
    )
    assert all(isinstance(r, str) and r.strip() for r in NOT_IN_CELL.values())


def test_every_component_names_a_registered_model_with_the_right_api():
    classes = model_classes()
    for name, component in COMPONENTS.items():
        assert component["model"] in classes, f"{name}: {component['model']} is not a registered model"
        assert str(classes[component["model"]].API) == component["api"], name


def test_the_cell_assets_are_the_ones_the_checks_rely_on():
    arm = COMPONENTS["arm"]["attributes"]
    assert arm["asset"] == "ur5e" and "initial_joint_positions_deg" in arm and "drive_damping" in arm
    cup = COMPONENTS["cup"]["attributes"]
    assert cup["asset"] == "suction" and cup["suction_backend"] == "native"
    assert COMPONENTS["jetbot"]["attributes"]["asset"] == "jetbot"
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
    assert script.COMPONENTS_USED <= set(COMPONENTS), sorted(script.COMPONENTS_USED - set(COMPONENTS))
    assert script.PAYLOAD in {p["name"] for p in COMPONENTS[WORLD]["attributes"]["props"]}
    assert script.PROBE not in {p["name"] for p in COMPONENTS[WORLD]["attributes"]["props"]}
    cell = script.Cell.load()
    assert cell.initial_joints_deg == COMPONENTS["arm"]["attributes"]["initial_joint_positions_deg"]
    assert cell.scale_top_m == pytest.approx(0.3) and cell.cube_mass_kg == 0.2


def test_every_check_function_is_in_the_table_once_with_a_stable_id():
    script = smoke_script()
    functions = {
        name: fn for name, fn in vars(script).items()
        if name.startswith("check_") and inspect.iscoroutinefunction(fn) and fn.__module__ == script.__name__
    }
    in_table = [fn for _, fn in script.CHECKS]
    assert sorted(f.__name__ for f in in_table) == sorted(functions), "a check_* function is missing from CHECKS or listed twice"
    ids = [cid for cid, _ in script.CHECKS]
    assert len(ids) == len(set(ids)), "duplicate check ids"
    assert all(isinstance(i, str) and re.fullmatch(r"[a-z][a-z0-9-]*", i) for i in ids), ids
    for cid, fn in script.CHECKS:
        assert (fn.__doc__ or "").strip(), f"{cid} has no docstring"
        assert "broken build" in fn.__doc__, f"{cid}: say what a broken build would measure"
    assert ids[-1] == "live-reconfigure", "the opt-in reconfigure check rebuilds the world and must run last"


def test_list_and_print_config_need_no_machine_and_do_not_touch_the_file(capsys):
    script = smoke_script()
    before = (SMOKE / "smoke.json").read_text()
    assert script.main(["--list"]) == 0
    listed = [line.split(":")[0] for line in capsys.readouterr().out.splitlines()]
    assert listed == [cid for cid, _ in script.CHECKS]
    assert script.main(["--print-config", "--version", "0.0.8-rc2"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["modules"][0]["version"] == "0.0.8-rc2"
    assert printed["components"] == CONFIG["components"]
    assert script.main(["--print-config"]) == 0
    assert json.loads(capsys.readouterr().out) == CONFIG
    assert (SMOKE / "smoke.json").read_text() == before


@pytest.mark.parametrize("version", ["0.0.8-rc2", "1.2.3", "0.0.8-rc1+build.5", "latest", "latest-with-prerelease"])
def test_print_config_accepts_semver_and_the_latest_strings(version):
    assert json.loads(smoke_script().render_config(version))["modules"][0]["version"] == version


@pytest.mark.parametrize("version", ["", "rc2", "0.0", "v0.0.8", "0.0.8 rc1", "latest-prerelease", "0.0.8\n"])
def test_print_config_rejects_anything_else(version, capsys):
    script = smoke_script()
    with pytest.raises(ValueError):
        script.render_config(version)
    assert script.main(["--print-config", "--version", version]) == 2


def test_only_rejects_unknown_ids_and_a_run_needs_credentials(capsys, monkeypatch):
    script = smoke_script()
    assert script.main(["somewhere", "--only", "nope"]) == 2
    assert "nope" in capsys.readouterr().err
    monkeypatch.delenv("VIAM_API_KEY", raising=False)
    monkeypatch.delenv("VIAM_API_KEY_ID", raising=False)
    assert script.main(["somewhere"]) == 2  # no credentials: nothing is dialled
    assert script.main(["somewhere", "--api-key-id", KEY_ID, "--api-key", "k", "--with-config-edits"]) == 2  # no --part-id


# ---- the live-reconfigure check's pure parts ------------------------------------


KEY_ID = "123e4567-e89b-12d3-a456-426614174000"


class FakeAppClient:
    """Stands in for viam's AppClient: stores a part config and records pushes."""

    def __init__(self, config_text):
        self.part = SimpleNamespace(name="smoke-main", robot_config_json=config_text, robot_config={}, last_updated="t0")
        self.pushes = []

    async def get_robot_part(self, part_id):
        return self.part

    async def update_robot_part(self, part_id, name, **kwargs):
        self.pushes.append({"part_id": part_id, "name": name, **kwargs})
        self.part.robot_config_json = kwargs["robot_config_json"]


def test_add_probe_prop_changes_only_the_world_props():
    script = smoke_script()
    config = json.loads(script.render_config())
    snapshot = copy.deepcopy(config)
    edited = script.add_probe_prop(config)
    assert config == snapshot, "the input must not be modified"
    world = next(c for c in edited["components"] if c["name"] == WORLD)
    names = [p["name"] for p in world["attributes"]["props"]]
    assert names == ["payload", script.PROBE]
    edited["components"][0]["attributes"]["props"].pop()
    assert edited == config
    probe = world["attributes"]["props"][-1]
    assert probe["size"] and probe["mass"] > 0  # never a null or zero size
    # the world model accepts the edited component
    model_classes()[world["model"]].validate_config(component_proto(world))


def test_add_probe_prop_refuses_a_leftover_probe_and_a_foreign_config():
    script = smoke_script()
    config = json.loads(script.render_config())
    with pytest.raises(ValueError, match="did not restore"):
        script.add_probe_prop(script.add_probe_prop(config))
    with pytest.raises(ValueError, match="no component named"):
        script.add_probe_prop({"components": []})


def test_with_edited_config_pushes_the_edit_then_the_original_text_verbatim():
    script = smoke_script()
    original = '{ "components": [ {"name": "sim-world", "attributes": {}} ],\n "modules": [] }'
    app = FakeAppClient(original)
    seen = []

    async def body():
        seen.append(json.loads(app.part.robot_config_json))
        return "done"

    assert asyncio.run(script.with_edited_config(app, "part-1", script.add_probe_prop, body, backoff_s=0)) == "done"
    assert [p["part_id"] for p in app.pushes] == ["part-1", "part-1"]  # the edit, then the restore
    assert app.pushes[0]["last_known_update"] == "t0"
    assert seen[0]["components"][0]["attributes"]["props"][0]["name"] == script.PROBE
    assert app.pushes[1]["robot_config_json"] == original and "last_known_update" not in app.pushes[1]
    assert app.part.robot_config_json == original


def test_with_edited_config_restores_when_the_body_fails():
    script = smoke_script()
    original = json.dumps({"components": [{"name": "sim-world"}]})
    app = FakeAppClient(original)

    async def body():
        raise script.CheckFailed("boom")

    with pytest.raises(script.CheckFailed):
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, body, backoff_s=0))
    assert app.part.robot_config_json == original and len(app.pushes) == 2


def test_with_edited_config_pushes_nothing_when_the_edit_is_refused():
    script = smoke_script()
    app = FakeAppClient(json.dumps({"components": []}))

    async def body():
        raise AssertionError("must not run")

    with pytest.raises(ValueError):
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, body, backoff_s=0))
    assert app.pushes == []


def test_the_reconfigure_credentials_never_show_in_a_repr_or_the_output(capsys):
    script = smoke_script()
    options = script.ReconfigureOptions("part-1", "key-id-secret-1", "key-secret-2")
    assert "secret" not in repr(options)
    script.main(["--list"])
    assert "secret" not in capsys.readouterr().out


def test_the_reconfigure_check_skips_without_the_opt_in():
    script = smoke_script()
    rig = SimpleNamespace(reconfigure=None)
    with pytest.raises(script.Skipped):
        asyncio.run(script.check_live_reconfigure(rig))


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
    """The range-reads-wall check trusts odo for where the range sensor's mount is: it must read
    the jetbot's chassis link, the prim the range sensor is mounted on."""
    odo = COMPONENTS["odo"]
    assert odo["model"] == "viam-labs:isaac-sim:movement_sensor"
    assert COMPONENTS["range"]["frame"]["parent"] == "jetbot"
    assert COMPONENTS["jetbot"]["attributes"]["asset"] == "jetbot"
    # a base without prim_path spawns at /World/<name>; the jetbot asset's chassis link is "chassis"
    assert odo["attributes"]["prim_path"] == "/World/jetbot/chassis"


# ---- config restore: failures on the way, and what is reported -------------------


class FlakyAppClient(FakeAppClient):
    """Fails pushes on cue. `raise_after_apply` makes a push store the config and
    then raise, like a timeout after the server accepted it."""

    def __init__(self, config_text, fail_pushes=(), raise_after_apply=(), ignore_pushes=()):
        super().__init__(config_text)
        self.fail_pushes, self.raise_after_apply, self.ignore_pushes = set(fail_pushes), set(raise_after_apply), set(ignore_pushes)

    async def update_robot_part(self, part_id, name, **kwargs):
        n = len(self.pushes)  # index of this push
        self.pushes.append({"part_id": part_id, "name": name, **kwargs})
        if n in self.fail_pushes:
            raise ConnectionError("push failed")
        if n not in self.ignore_pushes:
            self.part.robot_config_json = kwargs["robot_config_json"]
        if n in self.raise_after_apply:
            raise TimeoutError("timed out after the server applied it")


ORIGINAL = json.dumps({"components": [{"name": "sim-world", "attributes": {"props": []}}]}, indent=1)


async def _async(value):
    return value


async def _noop():
    return None


def test_a_push_that_raises_after_it_applied_is_still_restored():
    script = smoke_script()
    app = FlakyAppClient(ORIGINAL, raise_after_apply={0})
    with pytest.raises(TimeoutError):
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop, backoff_s=0))
    assert app.part.robot_config_json == ORIGINAL
    assert len(app.pushes) == 2


def test_a_failed_restore_push_is_retried_until_it_lands():
    script = smoke_script()
    app = FlakyAppClient(ORIGINAL, fail_pushes={1, 2})
    asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop, attempts=4, backoff_s=0))
    assert app.part.robot_config_json == ORIGINAL
    assert len(app.pushes) == 4


def test_a_restore_that_never_lands_raises_restore_error():
    script = smoke_script()
    app = FlakyAppClient(ORIGINAL, fail_pushes={1, 2, 3})
    with pytest.raises(script.RestoreError):
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop, attempts=3, backoff_s=0))
    assert json.loads(app.part.robot_config_json)["components"][0]["attributes"]["props"], "the probe is still in the config"


def test_a_read_back_that_differs_is_a_restore_error_even_if_the_push_returned():
    script = smoke_script()
    app = FlakyAppClient(ORIGINAL, ignore_pushes={1, 2, 3})  # the restore pushes return normally and change nothing
    with pytest.raises(script.RestoreError, match="differs"):
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop, attempts=3, backoff_s=0))


@pytest.mark.parametrize("empty", ["", None])
def test_an_empty_config_text_is_refused_before_any_push(empty):
    script = smoke_script()
    app = FakeAppClient(empty)
    app.part.robot_config = {"components": []}  # the old fallback would have used this
    with pytest.raises(script.ConfigUnavailable):
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop))
    assert app.pushes == []


def _reconfigure_rig(script, app, monkeypatch, prop_exists=False):
    async def fake_prop_exists(rig, name):
        return prop_exists

    async def fake_open(options):
        return SimpleNamespace(app_client=app, close=lambda: None)

    monkeypatch.setattr(script, "prop_exists", fake_prop_exists)
    monkeypatch.setattr(script, "open_app_client", fake_open)
    return SimpleNamespace(reconfigure=script.ReconfigureOptions("p", KEY_ID, "k"))


def test_the_check_skips_when_the_config_text_is_unavailable(monkeypatch):
    script = smoke_script()
    rig = _reconfigure_rig(script, FakeAppClient(""), monkeypatch)
    with pytest.raises(script.Skipped, match="robot_config_json"):
        asyncio.run(script.check_live_reconfigure(rig))


def test_the_check_fails_loudly_when_the_restore_is_not_confirmed(monkeypatch, capsys):
    script = smoke_script()
    monkeypatch.setattr(script, "RESTORE_BACKOFF_S", 0)

    async def loops(rig):
        return 1.0

    async def nothing_dead(rig):
        return []

    monkeypatch.setattr(script, "world_loops", loops)
    monkeypatch.setattr(script, "unanswered", nothing_dead)
    app = FlakyAppClient(ORIGINAL, fail_pushes={1, 2, 3, 4})  # the edit lands; no restore push does
    rig = _reconfigure_rig(script, app, monkeypatch)
    seen = []

    async def prop_exists(rig_, name):  # absent for the pre-check, present once the edit is pushed
        seen.append(name)
        return len(seen) > 1

    monkeypatch.setattr(script, "prop_exists", prop_exists)
    with pytest.raises(script.CheckFailed, match="may still contain"):
        asyncio.run(script.check_live_reconfigure(rig))
    assert "fix it by hand" in capsys.readouterr().err
    assert "was pushed back" not in capsys.readouterr().err


def test_prop_exists_tells_not_found_from_other_errors():
    script = smoke_script()

    class World:
        def __init__(self, exc):
            self.exc = exc

        async def do_command(self, command):
            if self.exc:
                raise self.exc
            return {}

    assert asyncio.run(script.prop_exists(SimpleNamespace(world=World(None)), "x")) is True
    assert asyncio.run(script.prop_exists(SimpleNamespace(world=World(ValueError("unknown prop 'x'; have []"))), "x")) is False
    with pytest.raises(ConnectionError):
        asyncio.run(script.prop_exists(SimpleNamespace(world=World(ConnectionError("reset by peer"))), "x"))


def test_unanswered_probes_the_gripper_too():
    script = smoke_script()

    async def ok(*a, **k):
        return {}

    async def dead(*a, **k):
        raise RuntimeError("down")

    def comp(read=ok):
        return SimpleNamespace(
            do_command=ok, get_joint_positions=read, get_readings=read, is_moving=read, get_images=read, is_holding_something=read
        )

    rig = SimpleNamespace(**{n: comp() for n in ("world", "arm", "ft", "scale", "eye", "ranger", "feed", "odo", "base", "camera")})
    rig.cup = comp(dead)
    assert asyncio.run(script.unanswered(rig)) == [script.CUP]


def test_sigterm_cancels_the_task_so_finally_blocks_run():
    script = smoke_script()
    ran = []

    async def main():
        script.cancel_on_sigterm()
        try:
            os.kill(os.getpid(), signal.SIGTERM)
            await asyncio.sleep(5)
        finally:
            ran.append("finally")

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(main())
    assert ran == ["finally"]


# ---- exit codes and credentials ---------------------------------------------------


def test_a_setup_failure_exits_2_and_prints_nothing_from_the_exception(monkeypatch, capsys):
    script = smoke_script()
    secret = "SECRET-KEY-VALUE"

    async def boom(*a, **k):
        raise ConnectionRefusedError(f"cannot reach somewhere.example:8080 with {secret}")

    monkeypatch.setattr(script, "main_async", boom)
    assert script.main(["somewhere.example:8080", "--api-key-id", KEY_ID, "--api-key", secret]) == 2
    out = capsys.readouterr()
    assert "ConnectionRefusedError" in out.out
    for text in (out.out, out.err):
        assert secret not in text and "somewhere.example" not in text


def test_a_swapped_key_and_key_id_is_never_printed(monkeypatch, capsys):
    script = smoke_script()
    secret = "SWAPPED-SECRET-VALUE"

    async def must_not_run(*a, **k):
        raise AssertionError("the SDK must not be reached")

    monkeypatch.setattr(script, "main_async", must_not_run)
    assert script.main(["somewhere", "--api-key-id", secret, "--api-key", KEY_ID]) == 2
    out = capsys.readouterr()
    assert secret not in out.out + out.err
    assert "swapped" in out.err


def test_the_sdk_raising_with_the_key_in_its_message_prints_nothing_of_it(monkeypatch, capsys):
    script = smoke_script()
    secret = "SECRET-KEY-VALUE"

    async def sdk_raises(args, selected, reconfigure):
        raise ValueError(f"{args.api_key} is not a valid UUID")

    monkeypatch.setattr(script, "main_async", sdk_raises)
    assert script.main(["somewhere", "--api-key-id", KEY_ID, "--api-key", secret]) == 2
    out = capsys.readouterr()
    assert secret not in out.out + out.err


def test_the_drop_check_builds_on_a_check_that_exists_and_runs_first():
    script = smoke_script()
    ids = [cid for cid, _ in script.CHECKS]
    assert script.PICK_CHECK in ids
    assert ids.index(script.PICK_CHECK) < ids.index("photo-eye-counts-drop")


def _happy_rig(script, monkeypatch, loop_values):
    app = FlakyAppClient(ORIGINAL)
    rig = _reconfigure_rig(script, app, monkeypatch)
    resets = []

    async def do_command(command):
        resets.append(command)

    rig.world = SimpleNamespace(do_command=do_command)
    values = iter(loop_values)
    exists = iter([False, True, False])  # pre-check, after the edit, after the restore

    async def loops(rig_):
        return next(values)

    async def prop_exists(rig_, name):
        return next(exists)

    async def nothing_dead(rig_):
        return []

    monkeypatch.setattr(script, "world_loops", loops)
    monkeypatch.setattr(script, "prop_exists", prop_exists)
    monkeypatch.setattr(script, "unanswered", nothing_dead)
    return rig, app, resets


def test_the_check_passes_when_the_counter_rises_and_the_config_is_restored(monkeypatch):
    script = smoke_script()
    rig, app, resets = _happy_rig(script, monkeypatch, [10, 14])
    detail = asyncio.run(script.check_live_reconfigure(rig))
    assert "10 -> 14" in detail and app.part.robot_config_json == ORIGINAL
    assert resets == [{"command": "reset"}]


def test_the_check_fails_when_the_counter_falls_but_still_restores(monkeypatch):
    script = smoke_script()
    rig, app, _ = _happy_rig(script, monkeypatch, [10, 3])
    with pytest.raises(script.CheckFailed, match="Kit restarted"):
        asyncio.run(script.check_live_reconfigure(rig))
    assert app.part.robot_config_json == ORIGINAL


# ---- round 3: refused edits, normalised read-backs, safe errors, timeouts -------


def test_a_refused_edit_surfaces_its_own_error_not_a_restore_error():
    script = smoke_script()
    app = FlakyAppClient(ORIGINAL, fail_pushes=set(range(20)))  # every push is refused; nothing is ever stored
    with pytest.raises(ConnectionError):
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop, attempts=3, backoff_s=0))
    assert app.part.robot_config_json == ORIGINAL


def test_the_check_reports_the_refused_edit_and_makes_no_hand_fix_claim(monkeypatch, capsys):
    script = smoke_script()
    monkeypatch.setattr(script, "RESTORE_BACKOFF_S", 0)
    app = FlakyAppClient(ORIGINAL, fail_pushes=set(range(20)))
    rig = _reconfigure_rig(script, app, monkeypatch)
    rig.world = SimpleNamespace(do_command=lambda c: _async({}))
    with pytest.raises(ConnectionError):
        asyncio.run(script.check_live_reconfigure(rig))
    assert "fix it by hand" not in capsys.readouterr().err


class NormalisingAppClient(FlakyAppClient):
    """Stores a restore push with a field added, as if the app normalised it."""

    async def update_robot_part(self, part_id, name, **kwargs):
        await super().update_robot_part(part_id, name, **kwargs)
        if len(self.pushes) > 1:
            config = json.loads(self.part.robot_config_json)
            config["added_by_app"] = True
            self.part.robot_config_json = json.dumps(config)


def test_a_normalised_read_back_without_the_probe_is_not_a_restore_error():
    script = smoke_script()
    app = NormalisingAppClient(ORIGINAL)
    with pytest.raises(script.ConfigNormalised):
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop, attempts=2, backoff_s=0))


def test_the_check_says_normalised_and_asks_for_no_hand_fix(monkeypatch, capsys):
    script = smoke_script()
    monkeypatch.setattr(script, "RESTORE_BACKOFF_S", 0)
    rig, app, _ = _happy_rig(script, monkeypatch, [10, 14])
    app = NormalisingAppClient(ORIGINAL)
    monkeypatch.setattr(script, "open_app_client", lambda options: _async(SimpleNamespace(app_client=app, close=lambda: None)))
    with pytest.raises(script.CheckFailed, match="normalised") as caught:
        asyncio.run(script.check_live_reconfigure(rig))
    assert "nothing needs fixing by hand" in str(caught.value)


def test_a_differing_read_back_with_the_probe_stays_a_restore_error():
    script = smoke_script()
    app = FlakyAppClient(ORIGINAL, ignore_pushes={1, 2})
    with pytest.raises(script.RestoreError):
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop, attempts=2, backoff_s=0))


def test_a_hung_app_call_times_out(monkeypatch):
    script = smoke_script()
    monkeypatch.setattr(script, "APP_TIMEOUT_S", 0.05)

    class Hung(FakeAppClient):
        async def get_robot_part(self, part_id):
            await asyncio.sleep(5)

    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(script.with_edited_config(Hung(ORIGINAL), "p", script.add_probe_prop, _noop))


def test_safe_error_names_the_grpc_status_and_never_the_message():
    from grpclib.const import Status
    from grpclib.exceptions import GRPCError

    script = smoke_script()
    text = script.safe_error(GRPCError(Status.PERMISSION_DENIED, "host.example:443 key SECRET"))
    assert text == "GRPCError PERMISSION_DENIED"
    assert script.safe_error(ValueError("host.example")) == "ValueError"


def test_setup_and_check_failures_print_the_status_not_the_message(monkeypatch, capsys):
    from grpclib.const import Status
    from grpclib.exceptions import GRPCError

    script = smoke_script()
    err = GRPCError(Status.UNAVAILABLE, "host.example:443 key SECRET")

    async def boom(*a, **k):
        raise err

    monkeypatch.setattr(script, "main_async", boom)
    assert script.main(["host.example", "--api-key-id", KEY_ID, "--api-key", "SECRET"]) == 2
    out = capsys.readouterr()
    assert "UNAVAILABLE" in out.out and "host.example" not in out.out + out.err and "SECRET" not in out.out + out.err

    async def failing_check(rig):
        raise err

    async def noop(*a, **k):
        return {}

    monkeypatch.setattr(script, "CHECKS", [("x", failing_check)])
    monkeypatch.setattr(script.asyncio, "sleep", noop)
    rig = SimpleNamespace(world=SimpleNamespace(do_command=noop), attempted=set())
    assert asyncio.run(script.run_checks(rig)) == 1
    out = capsys.readouterr()
    assert "UNAVAILABLE" in out.out and "host.example" not in out.out + out.err and "SECRET" not in out.out + out.err


def test_a_missing_sigterm_handler_api_does_not_stop_the_run(monkeypatch):
    script = smoke_script()

    async def main():
        loop = asyncio.get_running_loop()

        def unsupported(*a, **k):
            raise NotImplementedError

        monkeypatch.setattr(loop, "add_signal_handler", unsupported)
        script.cancel_on_sigterm()

    asyncio.run(main())
