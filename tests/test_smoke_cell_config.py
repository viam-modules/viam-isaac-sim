"""examples/smoke/smoke.json: the live smoke cell's config. Every
component must validate against the model it names, the frames must agree with
each other and with what the smoke script measures, and the whole cell must
build in mock mode. Nothing here needs Isaac."""

import asyncio
import contextlib
import copy
import importlib.util
import inspect
import itertools
import json
import math
import os
import re
import signal
import sys
import threading
import time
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
        self.part.last_updated = f"t{len(self.pushes)}"  # every push moves it
        return self.part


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
            self.part.last_updated = f"t{len(self.pushes)}"
        if n in self.raise_after_apply:
            raise TimeoutError("timed out after the server applied it")
        return self.part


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
    values = iter(loop_values)  # body start, one poll, the restore's poll, after the reset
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
    rig, app, resets = _happy_rig(script, monkeypatch, [10, 14, 18, 22])
    detail = asyncio.run(script.check_live_reconfigure(rig))
    assert "10 -> 22" in detail and app.part.robot_config_json == ORIGINAL
    assert resets == [{"command": "reset"}]


def test_the_check_fails_when_the_counter_falls_but_still_restores(monkeypatch):
    script = smoke_script()
    rig, app, _ = _happy_rig(script, monkeypatch, [10, 3, 5, 6])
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
    monkeypatch.setattr(script, "world_loops", lambda rig_: _async(1.0))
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
    rig, app, _ = _happy_rig(script, monkeypatch, [10, 14, 18, 22])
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
    assert asyncio.run(script.run_checks(rig)).failed == 1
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


# ---- round 4: hangs, exit codes, the restore phase, concurrent edits -------------


def quick_sleep(monkeypatch, cap=0.01):
    """asyncio.sleep that cuts the script's own pauses (up to 2 s) to `cap`
    and leaves longer ones, which the tests use as hangs, alone."""
    orig = asyncio.sleep

    async def sleep(delay, *args, **kwargs):
        await orig(min(delay, cap) if delay <= 2.0 else delay, *args, **kwargs)

    monkeypatch.setattr(asyncio, "sleep", sleep)


def run_rig():
    async def noop(*a, **k):
        return {}

    return SimpleNamespace(world=SimpleNamespace(do_command=noop), attempted=set())


def test_wait_until_cuts_off_a_hung_probe():
    script = smoke_script()

    async def hung():
        await asyncio.sleep(3)

    started = time.monotonic()
    with pytest.raises(script.CheckFailed, match="TimeoutError"):
        asyncio.run(script.wait_until(hung, "nothing", timeout_s=0.5))
    assert time.monotonic() - started < 1.5


def test_a_hung_check_fails_and_the_run_goes_on(monkeypatch, capsys):
    script = smoke_script()
    quick_sleep(monkeypatch)

    async def hang(rig):
        await asyncio.sleep(5)

    async def fine(rig):
        return "ok"

    monkeypatch.setattr(script, "CHECKS", [("hang", hang), ("fine", fine)])
    monkeypatch.setattr(script, "CHECK_TIMEOUTS_S", {"hang": 0.05})
    result = asyncio.run(script.run_checks(run_rig()))
    out = capsys.readouterr().out
    assert "FAIL hang - hung" in out and "PASS fine" in out
    assert (result.passed, result.failed) == (1, 1)


def test_a_timeout_the_check_raised_itself_is_not_called_a_hang(monkeypatch, capsys):
    script = smoke_script()
    quick_sleep(monkeypatch)

    async def inner_timeout(rig):
        raise TimeoutError("a cloud call")

    monkeypatch.setattr(script, "CHECKS", [("inner", inner_timeout)])
    assert asyncio.run(script.run_checks(run_rig())).failed == 1
    out = capsys.readouterr().out
    assert "FAIL inner - TimeoutError" in out and "hung" not in out and "a cloud call" not in out


def test_a_hung_live_reconfigure_restores_the_config_and_says_hung(monkeypatch, capsys):
    script = smoke_script()
    quick_sleep(monkeypatch)
    monkeypatch.setattr(script, "RESTORE_BACKOFF_S", 0)
    rig, app, _ = _happy_rig(script, monkeypatch, [10, 14, 18, 22])

    async def hung(rig_):
        await asyncio.sleep(5)

    monkeypatch.setattr(script, "unanswered", hung)
    monkeypatch.setattr(script, "CHECKS", [("live-reconfigure", script.check_live_reconfigure)])
    monkeypatch.setattr(script, "CHECK_TIMEOUTS_S", {"live-reconfigure": 0.2})
    rig.attempted = set()
    assert asyncio.run(script.run_checks(rig)).failed == 1
    assert "FAIL live-reconfigure - hung" in capsys.readouterr().out
    assert app.part.robot_config_json == ORIGINAL and len(app.pushes) == 2


def test_the_first_world_reset_is_bounded(monkeypatch):
    script = smoke_script()
    monkeypatch.setattr(script, "RESET_TIMEOUT_S", 0.05)

    async def hung(*a, **k):
        await asyncio.sleep(5)

    rig = SimpleNamespace(world=SimpleNamespace(do_command=hung), attempted=set())
    with pytest.raises(script.CheckFailed, match="did not return"):
        asyncio.run(script.run_checks(rig))


def test_a_requested_check_that_skips_is_a_fail(monkeypatch, capsys):
    script = smoke_script()
    quick_sleep(monkeypatch)

    async def skips(rig):
        raise script.Skipped("not today")

    monkeypatch.setattr(script, "CHECKS", [("x", skips)])
    assert asyncio.run(script.run_checks(run_rig())).skipped == 1
    assert "SKIP x - not today" in capsys.readouterr().out
    result = asyncio.run(script.run_checks(run_rig(), ["x"], {"x"}))
    assert (result.failed, result.skipped) == (1, 0)
    assert "FAIL x - requested but did not run: not today" in capsys.readouterr().out


def test_only_the_drop_check_alone_fails(monkeypatch, capsys):
    script = smoke_script()
    quick_sleep(monkeypatch)
    result = asyncio.run(script.run_checks(run_rig(), ["photo-eye-counts-drop"], {"photo-eye-counts-drop"}))
    assert result.failed == 1 and "needs suction-picks-cube" in capsys.readouterr().out


def test_main_exits_1_when_nothing_passed(monkeypatch, capsys):
    script = smoke_script()

    async def nothing_ran(*a, **k):
        return script.RunResult(0, 0, 3)

    monkeypatch.setattr(script, "main_async", nothing_ran)
    assert script.main(["host", "--api-key-id", KEY_ID, "--api-key", "k"]) == 1
    assert "no check passed" in capsys.readouterr().out


def test_with_config_edits_needs_live_reconfigure_in_only(capsys):
    script = smoke_script()
    args = ["host", "--api-key-id", KEY_ID, "--api-key", "k", "--with-config-edits", "--part-id", "p"]
    assert script.main([*args, "--only", "spawner"]) == 2
    assert "live-reconfigure" in capsys.readouterr().err


def test_an_empty_only_list_exits_2(capsys):
    script = smoke_script()
    assert script.main(["host", "--api-key-id", KEY_ID, "--api-key", "k", "--only", ","]) == 2
    assert "names no check id" in capsys.readouterr().err


def _restore_rig(script, monkeypatch, loop_values, fail_pushes=()):
    """_happy_rig with the polls that follow a body failure free to repeat."""
    quick_sleep(monkeypatch)
    monkeypatch.setattr(script, "RESTORE_BACKOFF_S", 0)
    app = FlakyAppClient(ORIGINAL, fail_pushes=fail_pushes)
    rig = _reconfigure_rig(script, app, monkeypatch)
    rig.world = SimpleNamespace(do_command=lambda c: _async({}))
    values = iter(loop_values)
    seen = []

    async def loops(rig_):
        return next(values)

    async def prop_exists(rig_, name):  # absent for the pre-check, there until the restore push lands
        seen.append(name)
        return len(seen) > 1 and len(app.pushes) < 2

    async def nothing_dead(rig_):
        return []

    monkeypatch.setattr(script, "world_loops", loops)
    monkeypatch.setattr(script, "prop_exists", prop_exists)
    monkeypatch.setattr(script, "unanswered", nothing_dead)
    return rig, app


def test_counter_fall_during_the_restore_fails(monkeypatch):
    script = smoke_script()
    rig, app = _restore_rig(script, monkeypatch, [10, 14, 16, 2])
    with pytest.raises(script.CheckFailed, match=r"fell 16 -> 2 \(during the restore\)"):
        asyncio.run(script.check_live_reconfigure(rig))
    assert app.part.robot_config_json == ORIGINAL


def test_counter_stall_during_the_restore_fails(monkeypatch):
    script = smoke_script()
    rig, _ = _restore_rig(script, monkeypatch, [10, 14, 14, 14])
    with pytest.raises(script.CheckFailed, match="did not rise during the restore"):
        asyncio.run(script.check_live_reconfigure(rig))


def test_a_counter_fall_in_the_body_is_not_blamed_on_the_restore(monkeypatch):
    script = smoke_script()
    rig, _ = _restore_rig(script, monkeypatch, [10, 3, 5, 6])
    with pytest.raises(script.CheckFailed, match="Kit restarted") as caught:
        asyncio.run(script.check_live_reconfigure(rig))
    assert "during the restore" not in str(caught.value)


def _failing_body_rig(script, monkeypatch, **kwargs):
    """A rig whose body times out at once because a component never answers."""
    rig, app = _restore_rig(script, monkeypatch, itertools.count(10), **kwargs)

    async def one_dead(rig_):
        return ["arm"]

    monkeypatch.setattr(script, "unanswered", one_dead)
    monkeypatch.setattr(script, "RECONFIGURE_TIMEOUT_S", 0.05)
    return rig, app


def test_body_failure_and_restore_failure_are_both_reported(monkeypatch, capsys):
    script = smoke_script()
    rig, app = _failing_body_rig(script, monkeypatch, fail_pushes={1, 2, 3, 4})
    with pytest.raises(script.CheckFailed) as caught:
        asyncio.run(script.check_live_reconfigure(rig))
    message = str(caught.value)
    assert "may still contain" in message and "the reconfigure itself failed first: timed out" in message
    assert "timed out" in capsys.readouterr().err


def test_a_non_check_body_error_is_named_by_type_only(monkeypatch, capsys):
    script = smoke_script()
    rig, _ = _restore_rig(script, monkeypatch, [], fail_pushes={1, 2, 3, 4})

    async def broken(rig_):
        raise ConnectionError("SECRET")

    monkeypatch.setattr(script, "world_loops", broken)
    with pytest.raises(script.CheckFailed) as caught:
        asyncio.run(script.check_live_reconfigure(rig))
    shown = str(caught.value) + capsys.readouterr().err
    assert "failed first: ConnectionError" in shown and "SECRET" not in shown


def test_cause_text_names_a_cancel_and_our_own_text():
    script = smoke_script()
    error = script.RestoreError("x")
    assert script.cause_text(error) == ""
    error.__context__ = asyncio.CancelledError()
    assert "cut off" in script.cause_text(error) and "CancelledError" not in script.cause_text(error)
    error.__context__ = script.CheckFailed("our words")
    assert script.cause_text(error).endswith(": our words")


def test_body_failure_and_world_problem_are_both_reported(monkeypatch):
    script = smoke_script()
    rig, _ = _failing_body_rig(script, monkeypatch)

    async def reset_fails(command):
        raise ConnectionError("SECRET")

    rig.world = SimpleNamespace(do_command=reset_fails)
    with pytest.raises(script.CheckFailed) as caught:
        asyncio.run(script.check_live_reconfigure(rig))
    assert "timed out" in str(caught.value) and "did not settle" in str(caught.value) and "SECRET" not in str(caught.value)


def test_a_body_failure_alone_keeps_its_own_exception(monkeypatch):
    script = smoke_script()
    rig, _ = _failing_body_rig(script, monkeypatch)
    with pytest.raises(script.CheckFailed, match="timed out") as caught:
        asyncio.run(script.check_live_reconfigure(rig))
    assert "also" not in str(caught.value)


def _foreign(app, remove_probe=False):
    """Someone else edits the part while the body runs."""
    config = json.loads(app.part.robot_config_json)
    config["components"].append({"name": "someone-elses-component"})
    if remove_probe:
        config["components"][0]["attributes"]["props"] = []
    app.part.robot_config_json = json.dumps(config)
    app.part.last_updated = "theirs"


def test_restore_refuses_to_overwrite_a_concurrent_edit():
    script = smoke_script()
    app = FlakyAppClient(ORIGINAL)

    async def body():
        _foreign(app)

    with pytest.raises(script.ForeignEdit) as caught:
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, body, backoff_s=0))
    assert caught.value.probe_present and len(app.pushes) == 1
    assert "someone-elses-component" in app.part.robot_config_json


def test_restore_proceeds_when_the_app_normalised_our_edit():
    script = smoke_script()

    class NormalisesTheEdit(FlakyAppClient):
        async def update_robot_part(self, part_id, name, **kwargs):
            result = await super().update_robot_part(part_id, name, **kwargs)
            if len(self.pushes) == 1:
                self.part.robot_config_json = json.dumps({**json.loads(self.part.robot_config_json), "added_by_app": True})
            return result

    app = NormalisesTheEdit(ORIGINAL)
    asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop, backoff_s=0))
    assert app.part.robot_config_json == ORIGINAL and len(app.pushes) == 2


def test_restore_proceeds_when_only_our_probe_changed_the_part_and_the_edit_push_raised():
    script = smoke_script()
    app = FlakyAppClient(ORIGINAL, raise_after_apply={0})  # no last_updated from the push: the config decides
    with pytest.raises(TimeoutError):
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop, backoff_s=0))
    assert app.part.robot_config_json == ORIGINAL


def test_restore_does_not_push_blind_when_the_part_cannot_be_re_read():
    script = smoke_script()

    class Unreadable(FlakyAppClient):
        async def get_robot_part(self, part_id):
            if self.pushes:
                raise ConnectionError("SECRET")
            return await super().get_robot_part(part_id)

    app = Unreadable(ORIGINAL)
    with pytest.raises(script.RestoreError, match="re-read") as caught:
        asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, _noop, attempts=2, backoff_s=0))
    assert len(app.pushes) == 1 and "SECRET" not in str(caught.value)


@pytest.mark.parametrize("remove_probe, advice", [(False, "still contains 'smoke-probe'"), (True, "no longer in it")])
def test_the_check_reports_a_foreign_edit_and_does_not_overwrite_it(monkeypatch, capsys, remove_probe, advice):
    script = smoke_script()
    rig, app = _restore_rig(script, monkeypatch, [])
    calls = []

    async def loops(rig_):
        calls.append(1)
        if len(calls) == 2:
            _foreign(app, remove_probe)
        return float(len(calls))

    monkeypatch.setattr(script, "world_loops", loops)
    with pytest.raises(script.CheckFailed, match="did not make") as caught:
        asyncio.run(script.check_live_reconfigure(rig))
    assert advice in str(caught.value) and "WARNING" in capsys.readouterr().err
    assert len(app.pushes) == 1 and "someone-elses-component" in app.part.robot_config_json


def test_strip_probe_removes_only_the_probe():
    script = smoke_script()
    config = json.loads(ORIGINAL)
    assert script.strip_probe(script.add_probe_prop(config)) == config


# ---- hardware checks against fakes: a good rig passes, one broken reading fails ---


def acall(value):
    async def call(*args, **kwargs):
        return value

    return call


def fast_waits(script, monkeypatch):
    """Every wait_until gets a 0.2 s budget and a 10 ms poll."""
    original = script.wait_until

    async def quick(probe, what, timeout_s=30.0, interval_s=0.25):
        return await original(probe, what, 0.2, 0.01)

    monkeypatch.setattr(script, "wait_until", quick)


def new_rig(script, **parts):
    return SimpleNamespace(cell=script.Cell.load(), attempted=set(), holding=False, **parts)


def fake_arm(joints):
    async def move(jp):
        joints[:] = list(jp.values)

    return SimpleNamespace(
        get_joint_positions=lambda: _async(SimpleNamespace(values=list(joints))),
        move_to_joint_positions=move,
    )


def rig_initial_pose(script, broken):
    joints = list(script.Cell.load().initial_joints_deg)
    if broken:
        joints[2] += 5.0
    return new_rig(script, arm=fake_arm(joints))


def rig_force_torque(script, broken):
    state = {"tared": False}
    load = {"zeros": 0.0}.get(broken, 1.84)
    left = {"half": 0.5, "ignored": 1.0}.get(broken, 0.0)  # the share of the load a tare leaves

    async def readings():
        z = load * (left if state["tared"] else 1.0)
        return {"force": {"x": 0.0, "y": 0.0, "z": z}, "torque": {"x": 0.0, "y": 0.0, "z": 0.0}, "tared": state["tared"]}

    async def command(cmd):
        state["tared"] = cmd["command"] == "tare"
        return {"tared": state["tared"]}

    return new_rig(script, ft=SimpleNamespace(get_readings=readings, do_command=command))


def rig_scale(script, broken):
    return new_rig(script, scale=SimpleNamespace(
        get_readings=acall({"stable": broken != "unstable", "weight_kg": 0.0 if broken == "zero" else 0.2})
    ))


def rig_range(script, broken):
    cell = script.Cell.load()
    chassis_x = 1.0
    distance = cell.wall_face_x_m - (chassis_x + cell.range_dx_m) + (0.1 if broken else 0.0)
    return new_rig(
        script,
        odo=SimpleNamespace(get_readings=acall({"sim_position_m": {"x": chassis_x}})),
        ranger=SimpleNamespace(get_readings=acall({"distance": distance})),
    )


def rig_jetbot(script, broken):
    state = {"distance": 1.5}

    async def move_straight(mm, speed):
        if not broken:
            state["distance"] -= mm / 1000.0

    return new_rig(
        script,
        ranger=SimpleNamespace(get_readings=lambda: _async({"distance": state["distance"]})),
        base=SimpleNamespace(move_straight=move_straight, is_moving=acall(False)),
    )


def rig_suction(script, broken):
    moves = []

    async def move(name, pose):
        moves.append(pose)
        return True

    async def weight():
        lifted = len(moves) >= 3 and broken != "never_unloads"
        return {"weight_kg": 0.0 if lifted else 0.2}

    async def holding():
        held = not (broken == "fell_off" and len(moves) >= 3)
        prop = "other" if broken == "wrong_prop" else script.PAYLOAD
        return SimpleNamespace(is_holding_something=held, meta={"held_prop": prop})

    return new_rig(
        script,
        motion=SimpleNamespace(move=move),
        cup=SimpleNamespace(grab=acall(broken != "no_grab"), is_holding_something=holding),
        scale=SimpleNamespace(get_readings=weight),
    )


def rig_photo_eye(script, broken):
    state = {"count": 1}

    async def counts():
        return {"count": state["count"]}

    async def release():
        if broken != "count_stuck":
            state["count"] += 1

    rig = new_rig(
        script,
        motion=SimpleNamespace(move=acall(True)),
        cup=SimpleNamespace(open=release),
        eye=SimpleNamespace(get_readings=counts),
        scale=SimpleNamespace(get_readings=acall({"stable": True, "weight_kg": 0.0 if broken == "off_scale" else 0.2})),
    )
    rig.attempted, rig.holding = {script.PICK_CHECK}, True
    return rig


def rig_spawner(script, broken):
    state = {"spawned": 3, "active": 0}

    async def command(cmd):
        name = cmd["command"]
        if name == "clear":
            cleared, state["active"] = state["active"], 0
            return {"cleared": cleared}
        if name == "spawn":
            if broken != "no_change":
                state["spawned"] += 1
                state["active"] += 1
            return {"spawned": state["spawned"]}
        return {"parcels": [{"id": 1}]}

    return new_rig(script, feed=SimpleNamespace(do_command=command, get_readings=lambda: _async(dict(state))))


def rig_world_reset(script, broken):
    initial = list(script.Cell.load().initial_joints_deg)
    joints = list(initial)

    async def reset(cmd):
        if broken != "arm_stays":
            joints[:] = initial

    eye = {"blocked": broken != "eye_clear", "count": 5 if broken == "count_kept" else 1}
    return new_rig(
        script,
        arm=fake_arm(joints),
        world=SimpleNamespace(do_command=reset),
        scale=SimpleNamespace(get_readings=acall({"stable": True, "weight_kg": 0.2})),
        eye=SimpleNamespace(get_readings=acall(eye)),
    )


def rig_camera(script, broken):
    state = {"ns": 1_000_000_000}

    async def get_images():
        if broken != "frozen":
            state["ns"] += 50_000_000
        ns = 0 if broken == "zero" else state["ns"]
        return [SimpleNamespace(data=b"jpeg")], SimpleNamespace(captured_at=SimpleNamespace(ToNanoseconds=lambda: ns))

    return new_rig(script, camera=SimpleNamespace(get_images=get_images))


HARDWARE_CASES = [
    ("initial-pose", rig_initial_pose, None, None),
    ("initial-pose", rig_initial_pose, "off", "from the initial pose"),
    ("force-torque-tare", rig_force_torque, None, None),
    ("force-torque-tare", rig_force_torque, "zeros", "before the tare"),
    ("force-torque-tare", rig_force_torque, "ignored", "not near 0"),
    ("force-torque-tare", rig_force_torque, "half", "did not take out"),
    ("scale-weighs-cube", rig_scale, None, None),
    ("scale-weighs-cube", rig_scale, "zero", "weighs 0.0000 kg"),
    ("scale-weighs-cube", rig_scale, "unstable", "the scale to report stable"),
    ("range-reads-wall", rig_range, None, None),
    ("range-reads-wall", rig_range, "off", "expected"),
    ("jetbot-drives", rig_jetbot, None, None),
    ("jetbot-drives", rig_jetbot, "static", "a change of 0 mm"),
    ("suction-picks-cube", rig_suction, None, None),
    ("suction-picks-cube", rig_suction, "no_grab", "grab.. returned False"),
    ("suction-picks-cube", rig_suction, "wrong_prop", "holding 'other'"),
    ("suction-picks-cube", rig_suction, "never_unloads", "the scale to unload"),
    ("suction-picks-cube", rig_suction, "fell_off", "fell off the cup"),
    ("photo-eye-counts-drop", rig_photo_eye, None, None),
    ("photo-eye-counts-drop", rig_photo_eye, "count_stuck", "the photo_eye count to rise"),
    ("photo-eye-counts-drop", rig_photo_eye, "off_scale", "did not settle"),
    ("spawner", rig_spawner, None, None),
    ("spawner", rig_spawner, "no_change", "did not change by one"),
    ("world-reset", rig_world_reset, None, None),
    ("world-reset", rig_world_reset, "arm_stays", "the arm to return to its initial pose"),
    ("world-reset", rig_world_reset, "eye_clear", "does not see the cube"),
    ("world-reset", rig_world_reset, "count_kept", "should zero the count"),
    ("camera-captured-at", rig_camera, None, None),
    ("camera-captured-at", rig_camera, "zero", "no captured_at"),
    ("camera-captured-at", rig_camera, "frozen", "did not advance"),
]


@pytest.mark.parametrize("check_id, make_rig, broken, match", HARDWARE_CASES, ids=[f"{c[0]}-{c[2] or 'good'}" for c in HARDWARE_CASES])
def test_each_hardware_check_passes_a_good_rig_and_fails_a_broken_one(monkeypatch, check_id, make_rig, broken, match):
    script = smoke_script()
    fast_waits(script, monkeypatch)
    check = dict(script.CHECKS)[check_id]
    rig = make_rig(script, broken)
    if broken is None:
        assert asyncio.run(check(rig))
    else:
        with pytest.raises(script.CheckFailed, match=match):
            asyncio.run(check(rig))


def test_every_hardware_check_has_a_good_and_a_broken_case():
    script = smoke_script()
    hardware = {cid for cid, _ in script.CHECKS} - {"live-reconfigure"}
    assert {c[0] for c in HARDWARE_CASES if c[2] is None} == hardware
    assert {c[0] for c in HARDWARE_CASES if c[2] is not None} == hardware


# ---- round 5: SIGTERM with a failed restore, and the required set ----------------


def test_a_cancel_with_a_failed_restore_still_prints_the_hand_fix_line(monkeypatch, capsys):
    script = smoke_script()
    rig, app = _restore_rig(script, monkeypatch, itertools.count(10), fail_pushes={1, 2, 3, 4})

    async def hung(rig_):
        await asyncio.sleep(5)

    monkeypatch.setattr(script, "unanswered", hung)
    monkeypatch.setattr(script, "CHECKS", [("live-reconfigure", script.check_live_reconfigure)])
    rig.attempted = set()

    async def run():
        task = asyncio.ensure_future(script.run_checks(rig))
        while not app.pushes:  # the edit landed, so the check is inside its body
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)
        task.cancel()  # what SIGTERM does
        return await task

    result = asyncio.run(run())
    out = capsys.readouterr().out
    assert "FAIL live-reconfigure" in out and "may still contain" in out and "the check was cut off first" in out
    assert result.failed == 1


@pytest.mark.parametrize(
    "extra",
    [["--only", "ran,skips"], ["--with-config-edits", "--part-id", "p"]],
    ids=["only", "with-config-edits"],
)
def test_main_exits_1_when_a_requested_check_cannot_run(monkeypatch, extra):
    script = smoke_script()
    quick_sleep(monkeypatch)

    async def ran(rig):
        return "ok"

    async def skips(rig):
        raise script.Skipped("not today")

    monkeypatch.setattr(script, "CHECKS", [("ran", ran), ("skips" if "--only" in extra else "live-reconfigure", skips)])

    class Machine:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

    monkeypatch.setattr(script, "connect_when_online", lambda *a: _async(Machine()))
    monkeypatch.setattr(script, "wait_for_boot", lambda *a: _async(None))
    monkeypatch.setattr(script, "Rig", lambda machine, cell: run_rig())
    assert script.main(["host", "--api-key-id", KEY_ID, "--api-key", "k", *extra]) == 1


# ---- round 6: a cancel inside the restore, a stalled body, a world with no props --


class SlowRestoreApp(FakeAppClient):
    """The restore push (the second) takes `delay` s and then lands."""

    def __init__(self, config_text, delay):
        super().__init__(config_text)
        self.delay = delay

    async def update_robot_part(self, part_id, name, **kwargs):
        if self.pushes:  # not asyncio.sleep: quick_sleep shortens that
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.Event().wait(), self.delay)
        return await super().update_robot_part(part_id, name, **kwargs)


def test_a_cancel_inside_the_restore_does_not_abandon_it():
    script = smoke_script()
    app = SlowRestoreApp(ORIGINAL, 0.2)

    async def body():
        await asyncio.sleep(0.01)

    async def run():
        task = asyncio.ensure_future(script.with_edited_config(app, "p", script.add_probe_prop, body, backoff_s=0))
        while not app.pushes:
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.05)  # the restore push is now in flight
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert len(app.pushes) == 2 and app.part.robot_config_json == ORIGINAL


def test_a_time_limit_inside_the_restore_leaves_the_config_restored(monkeypatch, capsys):
    script = smoke_script()
    quick_sleep(monkeypatch)
    monkeypatch.setattr(script, "RESTORE_BACKOFF_S", 0)
    monkeypatch.setitem(script.CHECK_TIMEOUTS_S, "live-reconfigure", 0.3)
    app = SlowRestoreApp(ORIGINAL, 0.5)
    rig = _reconfigure_rig(script, app, monkeypatch)
    rig.world = SimpleNamespace(do_command=lambda c: _async({}))
    rig.attempted = set()

    async def loops(rig_):
        return 1.0

    async def prop_exists(rig_, name):  # absent for the pre-check, there once the edit landed
        return bool(app.pushes)

    async def nothing_dead(rig_):
        return []

    monkeypatch.setattr(script, "world_loops", loops)
    monkeypatch.setattr(script, "prop_exists", prop_exists)
    monkeypatch.setattr(script, "unanswered", nothing_dead)
    monkeypatch.setattr(script, "CHECKS", [("live-reconfigure", script.check_live_reconfigure)])
    asyncio.run(script.run_checks(rig))
    out = capsys.readouterr().out
    assert "FAIL live-reconfigure - hung" in out
    assert app.part.robot_config_json == ORIGINAL  # the line says restored, and it was


def test_a_restore_that_outlasts_its_bound_prints_the_hand_fix_line(monkeypatch, capsys):
    script = smoke_script()
    monkeypatch.setattr(script, "RESTORE_BACKOFF_S", 0)
    monkeypatch.setattr(script, "RESTORE_BOUND_S", 0.1)
    app = SlowRestoreApp(ORIGINAL, 5)
    rig = _reconfigure_rig(script, app, monkeypatch)
    rig.world = SimpleNamespace(do_command=lambda c: _async({}))
    rig.attempted = set()

    async def loops(rig_):
        return 1.0

    async def prop_exists(rig_, name):
        return bool(app.pushes)

    async def nothing_dead(rig_):
        return []

    monkeypatch.setattr(script, "world_loops", loops)
    monkeypatch.setattr(script, "prop_exists", prop_exists)
    monkeypatch.setattr(script, "unanswered", nothing_dead)
    monkeypatch.setattr(script, "CHECKS", [("live-reconfigure", script.check_live_reconfigure)])
    asyncio.run(script.run_checks(rig))
    out = capsys.readouterr().out
    assert "may still contain" in out and "fix it by hand" in out and "did not finish within" in out


def test_counter_stall_through_the_body_fails():
    script = smoke_script()
    assert script.counter_failures([10, 10, 10, 14, 18], 3) == ["the loop counter did not rise (10 -> 10)"]
    assert script.counter_failures([10, 12, 14, 14, 18], 3) == []
    assert script.counter_failures([10, 14], 1) == []  # one body sample: no body rule, and no IndexError


def test_a_world_with_no_props_key_is_restored_without_a_foreign_edit_report():
    script = smoke_script()
    original = json.dumps({"components": [{"name": "sim-world", "attributes": {}}]})
    app = FakeAppClient(original)

    # the push response carries a stamp other than the stored one, so the guard needs its config tier
    async def body():
        return None

    real_update = app.update_robot_part

    async def update(part_id, name, **kwargs):
        await real_update(part_id, name, **kwargs)
        return SimpleNamespace(last_updated="other")

    app.update_robot_part = update
    asyncio.run(script.with_edited_config(app, "p", script.add_probe_prop, body, backoff_s=0))
    assert app.part.robot_config_json == original
