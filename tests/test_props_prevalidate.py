"""A save with a bad prop fails before anything is removed or spawned (no
rollback, no world reset, no dirty mark), the prop settings spawn would refuse
are refused as early as the props are parsed, and `ccd` is opt-in."""

import sys
import threading
from types import SimpleNamespace

import pytest

from isaac_module.bodies import BuoyancySpec
from isaac_module.world_state import parse_collider
from isaac_module.sim_manager import (
    SimConfig,
    SimManager,
    normalised_prop,
    _visual_material_properties,
    check_prop_spec,
)

TRAY = {"name": "tray", "fixed": True, "position": [0.3, 0.0, 0.0]}
PEG = {"name": "peg", "mass": 0.03, "position": [0.1, 0.2, 0.02]}
OK = {"name": "ok", "mass": 0.03, "position": [0.2, 0.2, 0.02]}
BAD = {"name": "bad", "type": "usd", "usd_path": "/nonexistent/bad.usd"}


@pytest.fixture
def sim(monkeypatch):
    manager = SimManager()
    monkeypatch.setattr(SimManager, "_instance", manager)
    thread = threading.Thread(target=manager.main_loop, daemon=True)
    thread.start()
    manager.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG]))
    manager._usd_exists = lambda path: "nonexistent" not in path
    yield manager
    manager.mock = True
    manager.request_stop()
    thread.join(timeout=5)


def _spies(sim, monkeypatch):
    calls = {"remove": [], "spawn": [], "body": [], "reset": []}
    real_remove, real_body = sim._remove_prop, sim._mock_body_for_prop
    monkeypatch.setattr(sim, "_remove_prop", lambda n: (calls["remove"].append(n), real_remove(n)))
    monkeypatch.setattr(
        sim, "_mock_body_for_prop", lambda s: (calls["body"].append(s["name"]), real_body(s))
    )
    monkeypatch.setattr(sim, "_spawn_prop", lambda s: calls["spawn"].append(s["name"]))
    monkeypatch.setattr(sim, "_reset_world", lambda: calls["reset"].append(1))
    return calls


# --- check_prop_spec ---


@pytest.mark.parametrize(
    "prop, message",
    [
        ({"type": "mesh"}, "unknown type"),
        ({"type": "usd"}, "needs usd_path"),
        ({"type": "usd", "usd_path": ""}, "needs usd_path"),
        ({"size": "big"}, "size must be a number"),
        ({"size": "nan"}, "finite, non-zero"),
        ({"size": float("inf")}, "finite, non-zero"),
        ({"size": 0}, "finite, non-zero"),
        ({"scale": 2}, "scale must be a list of numbers"),
        ({"scale": [2, 2]}, "scale needs 1 or 3"),
        ({"scale": []}, "scale needs 1 or 3"),
        ({"scale": [1, 1, 1, 1]}, "scale needs 1 or 3"),
        ({"scale": ["a", 1, 1]}, "scale must be a list of numbers"),
        ({"scale": [0, 1, 1]}, "scale must be finite and positive"),
        ({"scale": [-1, 1, 1]}, "scale must be finite and positive"),
        ({"scale": ["nan", 1, 1]}, "scale must be finite and positive"),
        ({"scale": [float("inf")]}, "scale must be finite and positive"),
        ({"color": "red"}, "color must be a list of numbers"),
        ({"color": [1, 2]}, "color needs 1 or 3"),
        ({"color": [1, 0, 0, 1]}, "color needs 1 or 3"),
        ({"color": []}, "color needs 1 or 3"),
        ({"static_friction": "nan"}, "static_friction must not be NaN"),
        ({"dynamic_friction": float("nan")}, "dynamic_friction must not be NaN"),
        ({"static_friction": -1}, "friction must be non-negative"),
        ({"dynamic_friction": -0.1}, "friction must be non-negative"),
        ({"dynamic_friction": "x"}, "dynamic_friction must be a number"),
        ({"ccd": "fast"}, "ccd must be"),
        ({"ccd": 1}, "ccd must be"),
        ({"type": "usd", "usd_path": 5}, "usd_path"),
        ({"type": "usd", "usd_path": ["a.usd"]}, "usd_path"),
        ({"type": "usd", "usd_path": {"x": 1}}, "usd_path"),
        ({"type": "usd", "usd_path": "  "}, "usd_path"),
        ({"mass": "heavy"}, "mass must be a number"),
        ({"position": None}, "position"),
        ({"orientation_wxyz": [1, 0, 0]}, "orientation_wxyz"),
        ({"visual_material": "gold-plated"}, "visual_material"),
    ],
)
def test_check_prop_spec_refuses_what_spawn_refuses(prop, message):
    with pytest.raises(ValueError, match=message):
        check_prop_spec({"name": "p", **prop}, "p")


@pytest.mark.parametrize(
    "prop",
    [
        {},
        {"size": None, "scale": None, "color": None},
        {"static_friction": None, "dynamic_friction": None, "mass": None},
        {"type": "usd", "usd_path": "a.usd"},
        {"mass": "heavy", "fixed": True},  # spawn ignores mass on a fixed prop
        {"scale": [2], "color": [1]},  # Vec3d and Vec3f take 1 or 3 numbers
        {"static_friction": float("inf"), "dynamic_friction": "inf"},  # measured: loads
        {"scale": [1, 2, 3]},
        {"size": "0.05", "static_friction": 0},
        {"size": -1},  # Isaac builds a 1 m cube from this; measured, so not refused
        {"ccd": True},
        {"ccd": False},
        {"ccd": "swept"},
        {"ccd": "speculative"},
        # a usd prop never reads these, so junk there loads today and must keep loading
        {"type": "usd", "usd_path": "a.usd", "size": "big", "scale": 3, "color": "x", "static_friction": -1},
        {"type": "usd", "usd_path": "a.usd", "rigid_body": True, "kinematic": True, "from_toggler": True},
    ],
)
def test_check_prop_spec_accepts_what_spawn_accepts(prop):
    check_prop_spec({"name": "p", **prop}, "p")


def test_parse_props_runs_the_check(sim):
    with pytest.raises(ValueError, match="unknown type"):
        sim._parse_props([{"name": "x", "type": "sphere"}])


# --- the gate in update_props ---


def test_a_missing_usd_with_a_valid_companion_touches_nothing(sim, monkeypatch):
    calls = _spies(sim, monkeypatch)
    before = dict(sim._prop_specs)
    sim.mock = False  # the isaac path: a rollback would reset the world
    try:
        with pytest.raises(ValueError, match="usd not found: /nonexistent/bad.usd"):
            sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, OK, BAD]))
    finally:
        sim.mock = True
    assert calls == {"remove": [], "spawn": [], "body": [], "reset": []}
    assert sim._prop_specs == before
    assert not sim._props_dirty
    assert "ok" not in sim._prop_specs


def test_a_held_bad_save_never_resets(sim, monkeypatch):
    calls = _spies(sim, monkeypatch)
    for _ in range(12):  # viam-server retries every ~5.5 s
        with pytest.raises(ValueError, match="usd not found"):
            sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, OK, BAD]))
    assert calls == {"remove": [], "spawn": [], "body": [], "reset": []}


def test_a_changed_prop_with_a_missing_usd_keeps_the_live_prop(sim, monkeypatch):
    calls = _spies(sim, monkeypatch)
    changed_to_bad = {**BAD, "name": "peg"}
    with pytest.raises(ValueError, match="usd not found"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, changed_to_bad]))
    assert calls["remove"] == [] and calls["reset"] == []
    assert sim._prop_specs["peg"]["mass"] == 0.03  # the old spec, not the bad one
    assert "peg" in sim._bodies


@pytest.mark.parametrize("dirty", [False, True])
def test_the_gate_leaves_the_dirty_mark_as_it_found_it(sim, monkeypatch, dirty):
    _spies(sim, monkeypatch)
    sim._props_dirty = dirty
    with pytest.raises(ValueError, match="usd not found"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, BAD]))
    assert sim._props_dirty is dirty


def test_a_residual_spawn_failure_still_rolls_back_and_resets(sim, monkeypatch):
    # the file exists, the spawn still fails: the #94 path is unchanged
    calls = {"reset": [], "remove": []}
    real_body, real_remove = sim._mock_body_for_prop, sim._remove_prop

    def body(spec):
        if spec["name"] == "zzz":
            raise ValueError("prop zzz: no RigidBodyAPI")
        return real_body(spec)

    def remove(name):
        sim.mock = True
        try:
            calls["remove"].append(name)
            real_remove(name)
        finally:
            sim.mock = False

    monkeypatch.setattr(sim, "_mock_body_for_prop", body)
    monkeypatch.setattr(sim, "_spawn_prop", lambda s: body(s))
    monkeypatch.setattr(sim, "_remove_prop", remove)
    monkeypatch.setattr(sim, "_reset_world", lambda: calls["reset"].append(1))
    zzz = {"name": "zzz", "mass": 0.03, "position": [0.3, 0.2, 0.02]}
    sim.mock = False
    try:
        with pytest.raises(ValueError, match="RigidBodyAPI"):
            sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, OK, zzz]))
    finally:
        sim.mock = True
    assert calls["reset"] == [1]  # ok spawned, zzz failed: one reset
    assert sim._props_dirty


def test_a_corrected_save_after_a_gate_failure_applies(sim, monkeypatch):
    _spies(sim, monkeypatch)
    with pytest.raises(ValueError, match="usd not found"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, OK, BAD]))
    monkeypatch.undo()
    sim._usd_exists = lambda path: True
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, OK]))
    assert "ok" in sim._bodies


def test_a_file_check_that_cannot_tell_passes(sim):
    sim._usd_exists = lambda path: None  # omni.client unavailable: spawn passes too
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, BAD]))
    assert "bad" in sim._prop_specs


def test_mock_mode_never_resets_on_the_gate_path(sim, monkeypatch):
    calls = _spies(sim, monkeypatch)
    with pytest.raises(ValueError, match="usd not found"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, OK, BAD]))
    assert calls["reset"] == []


# --- the rebuild path ---


def test_a_missing_usd_with_a_rebuild_key_does_not_tear_down_the_stage(sim, monkeypatch):
    replaced = []
    monkeypatch.setattr(sim, "_replace_stage", lambda cfg: replaced.append(cfg))
    attached = {"x": object()}
    sim._attached = dict(attached)
    config = SimConfig(mock=True, props=[TRAY, PEG, BAD], isaac_default_environment=False)
    with pytest.raises(ValueError, match="usd not found"):
        sim.ensure_booted(config)
    assert replaced == []
    assert not sim._rebuild_failed
    assert sim._attached == attached



@pytest.mark.parametrize(
    "bad",
    [
        {"name": "bad", "type": "cube", "size": "big"},
        {"name": "bad", "type": "cube", "color": [1, 0]},
        {"name": "bad", "type": "cube", "static_friction": "nan"},
    ],
)
def test_a_structurally_bad_prop_with_a_rebuild_key_does_not_tear_down_the_stage(sim, monkeypatch, bad):
    replaced = []
    monkeypatch.setattr(sim, "_replace_stage", lambda cfg: replaced.append(cfg))
    attached = {"x": object()}
    sim._attached = dict(attached)
    config = SimConfig(mock=True, props=[TRAY, PEG, bad], isaac_default_environment=False)
    with pytest.raises(ValueError, match="prop bad"):
        sim.ensure_booted(config)
    assert replaced == []
    assert not sim._rebuild_failed
    assert sim._attached == attached

# --- ccd on the spawn path ---


@pytest.fixture
def ccd_manager(monkeypatch):
    pytest.importorskip("pxr")
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    applied: dict[str, set] = {}

    class FakePhysxRigidBodyAPI:
        def __init__(self, prim):
            self.path = str(prim.GetPath())

        @classmethod
        def Apply(cls, prim):
            return cls(prim)

        def CreateEnableCCDAttr(self, value):
            applied.setdefault(self.path, set()).add(("swept", value))

        def CreateEnableSpeculativeCCDAttr(self, value):
            applied.setdefault(self.path, set()).add(("speculative", value))

    monkeypatch.setitem(
        sys.modules,
        "pxr",
        SimpleNamespace(
            Gf=Gf, Sdf=Sdf, Usd=Usd, UsdGeom=UsdGeom, UsdPhysics=UsdPhysics,
            PhysxSchema=SimpleNamespace(PhysxRigidBodyAPI=FakePhysxRigidBodyAPI),
        ),
    )  # fmt: skip
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(stage, "/World")

    def cuboid(rigid):
        def make(**kwargs):
            for key in ("scale", "color"):  # Gf.Vec3d / Gf.Vec3f(*value)
                if key in kwargs and len(kwargs[key]) not in (1, 3):
                    raise ValueError(f"{key}: Vec3 takes 1 or 3 numbers")
            prim = UsdGeom.Cube.Define(stage, kwargs["prim_path"]).GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            if rigid:
                UsdPhysics.RigidBodyAPI.Apply(prim)
            return SimpleNamespace(
                set_rest_offset=lambda v: None, set_contact_offset=lambda v: None
            )

        return make

    def reference(usd_path, prim_path, kinematic=False):
        # the body is a child of the referenced root, as in a robot-like asset
        UsdGeom.Xform.Define(stage, prim_path)
        body = UsdGeom.Xform.Define(stage, f"{prim_path}/link").GetPrim()
        api = UsdPhysics.RigidBodyAPI.Apply(body)
        if kinematic:
            api.CreateKinematicEnabledAttr(True)

    scene_ccd = {"on": False, "enabled": [], "gpu": False}
    context = SimpleNamespace(
        is_ccd_enabled=lambda: scene_ccd["on"],
        is_gpu_dynamics_enabled=lambda: scene_ccd["gpu"],
        enable_ccd=lambda flag: scene_ccd["enabled"].append(flag),
    )
    manager = SimManager()
    manager.world = SimpleNamespace(
        stage=stage,
        scene=SimpleNamespace(add=lambda obj: None),
        get_physics_context=lambda: context,
    )
    manager._isaac = SimpleNamespace(
        DynamicCuboid=cuboid(True),
        FixedCuboid=cuboid(False),
        PhysicsMaterial=lambda **kw: None,
        add_reference_to_stage=reference,
        SingleXFormPrim=lambda path: SimpleNamespace(set_world_pose=lambda **kw: None),
        get_prim_at_path=stage.GetPrimAtPath,
    )
    manager._usd_exists = lambda path: True
    manager._reference_kinematic = lambda value: setattr(
        manager._isaac,
        "add_reference_to_stage",
        lambda usd_path, prim_path: reference(usd_path, prim_path, kinematic=value),
    )
    return manager, applied, scene_ccd


def test_a_prop_gets_no_ccd_unless_asked(ccd_manager):
    manager, applied, _ = ccd_manager
    manager._spawn_prop({"name": "a"})
    manager._spawn_prop({"name": "b", "ccd": False})
    assert applied == {}


def test_ccd_true_is_speculative(ccd_manager):
    manager, applied, scene = ccd_manager
    manager._spawn_prop({"name": "a", "ccd": True})
    assert applied == {"/World/a": {("speculative", True)}}
    assert scene["enabled"] == []


def test_ccd_swept_sets_the_body_flag_and_the_scene_flag_if_missing(ccd_manager):
    manager, applied, scene = ccd_manager
    manager._spawn_prop({"name": "a", "ccd": "swept"})
    assert applied == {"/World/a": {("swept", True)}}
    assert scene["enabled"] == [True]
    scene["on"] = True
    scene["enabled"].clear()
    manager._spawn_prop({"name": "b", "ccd": "swept"})
    assert scene["enabled"] == []  # Isaac already set it


def _warnings(caplog):
    return [
        r for r in caplog.records
        if r.levelname == "WARNING" and "no dynamic rigid body" in r.getMessage()
    ]  # fmt: skip


def _gpu_warnings(caplog):
    return [
        r for r in caplog.records
        if r.levelname == "WARNING" and "GPU" in r.getMessage()
    ]  # fmt: skip


def test_swept_with_gpu_dynamics_warns(ccd_manager, caplog):
    manager, _, scene = ccd_manager
    scene["gpu"] = True
    with caplog.at_level("INFO"):
        manager._spawn_prop({"name": "a", "ccd": "swept"})
    (record,) = _gpu_warnings(caplog)
    assert "'a'" in record.getMessage() and "swept" in record.getMessage()


def test_swept_with_gpu_dynamics_warns_even_if_the_scene_flag_is_already_on(ccd_manager, caplog):
    manager, _, scene = ccd_manager
    scene["gpu"] = True
    scene["on"] = True
    with caplog.at_level("INFO"):
        manager._spawn_prop({"name": "a", "ccd": "swept"})
    assert len(_gpu_warnings(caplog)) == 1


def test_swept_on_cpu_dynamics_does_not_warn(ccd_manager, caplog):
    manager, _, _ = ccd_manager
    with caplog.at_level("INFO"):
        manager._spawn_prop({"name": "a", "ccd": "swept"})
    assert _gpu_warnings(caplog) == []


def test_speculative_ccd_with_gpu_dynamics_does_not_warn(ccd_manager, caplog):
    manager, _, scene = ccd_manager
    scene["gpu"] = True
    with caplog.at_level("INFO"):
        manager._spawn_prop({"name": "a", "ccd": True})
    assert _gpu_warnings(caplog) == []


@pytest.mark.parametrize("kind", ["cube", "usd"])
def test_a_prop_whose_buoyancy_block_was_all_null_still_gets_its_isaac_body(
    ccd_manager, monkeypatch, kind
):
    manager, _, _ = ccd_manager
    bodies = []
    monkeypatch.setattr(manager, "_isaac_body_for_prop", lambda prop, path: bodies.append(path))
    extra = {"type": "usd", "usd_path": "x.usd"} if kind == "usd" else {}
    # the all-null block is {} once normalised, and {} floats, like `true`
    manager._spawn_prop(normalised_prop({"name": "f", "buoyancy": {"water_level_m": None}, **extra}))
    manager._spawn_prop(normalised_prop({"name": "t", "buoyancy": True, **extra}))
    manager._spawn_prop(normalised_prop({"name": "n", "buoyancy": False, **extra}))
    manager._spawn_prop(normalised_prop({"name": "x", **extra}))
    assert bodies == ["/World/f", "/World/t"]


def test_a_fixed_cube_with_ccd_warns_because_it_has_no_body(ccd_manager, caplog):
    manager, applied, _ = ccd_manager
    with caplog.at_level("INFO"):
        manager._spawn_prop({"name": "a", "fixed": True, "ccd": True})
    assert applied == {}
    assert len(_warnings(caplog)) == 1


def test_a_cube_with_the_kinematic_flag_still_falls_and_gets_ccd(ccd_manager):
    manager, applied, _ = ccd_manager  # spawn never reads `kinematic` for a cube
    manager._spawn_prop({"name": "a", "kinematic": True, "ccd": True})
    assert applied == {"/World/a": {("speculative", True)}}


def test_a_usd_props_rigid_body_below_its_root_gets_ccd(ccd_manager):
    manager, applied, _ = ccd_manager
    manager._spawn_prop({"name": "u", "type": "usd", "usd_path": "x.usd", "ccd": True})
    assert applied == {"/World/u/link": {("speculative", True)}}


def test_ccd_follows_the_authored_body_not_the_kinematic_flag(ccd_manager, caplog):
    manager, applied, _ = ccd_manager
    manager._reference_kinematic(True)  # an authored kinematic body is skipped, with a warning
    with caplog.at_level("INFO"):
        manager._spawn_prop({"name": "u", "type": "usd", "usd_path": "x.usd", "ccd": True})
    assert applied == {}
    assert len(_warnings(caplog)) == 1
    manager._reference_kinematic(False)  # the flag alone does not change a dynamic body
    manager._spawn_prop(
        {"name": "v", "type": "usd", "usd_path": "x.usd", "ccd": True, "kinematic": True}
    )
    assert applied == {"/World/v/link": {("speculative", True)}}


def test_ccd_follows_the_authored_body_not_the_fixed_flag(ccd_manager):
    manager, applied, _ = ccd_manager  # the fake asset has a dynamic body below the root
    manager._spawn_prop(
        {"name": "u", "type": "usd", "usd_path": "x.usd", "fixed": True, "ccd": True}
    )
    assert applied == {"/World/u/link": {("speculative", True)}}


def test_ccd_on_a_prop_without_a_body_warns(ccd_manager, caplog):
    manager, applied, _ = ccd_manager
    manager._isaac.add_reference_to_stage = lambda usd_path, prim_path: __import__(
        "pxr"
    ).UsdGeom.Xform.Define(manager.world.stage, prim_path)
    with caplog.at_level("INFO"):
        manager._spawn_prop({"name": "u", "type": "usd", "usd_path": "x.usd", "ccd": True})
    assert applied == {}
    warnings = [r for r in caplog.records if r.levelname == "WARNING" and "no dynamic rigid body" in r.getMessage()]
    assert len(warnings) == 1


def test_ccd_on_a_body_logs_at_info_not_warning(ccd_manager, caplog):
    manager, _, _ = ccd_manager
    with caplog.at_level("INFO"):
        manager._spawn_prop({"name": "a", "ccd": True})
    assert not [r for r in caplog.records if r.levelname == "WARNING"]
    assert "speculative ccd on 1 rigid body" in caplog.text


# --- stale and boot-time files ---


def test_a_cube_with_a_stale_usd_path_still_loads(sim):
    # the type decides what is checked: a cube never reads usd_path
    stale = {"name": "stale", "type": "cube", "usd_path": "/nonexistent/old.usd", "mass": 0.03}
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, stale]))
    assert "stale" in sim._prop_specs


def test_spawn_refuses_a_missing_usd_as_boot_does(ccd_manager):
    manager, _, _ = ccd_manager  # _build_stage spawns every prop through _spawn_prop
    manager._usd_exists = lambda path: False
    with pytest.raises(ValueError, match="usd not found: x.usd"):
        manager._spawn_prop({"name": "u", "type": "usd", "usd_path": "x.usd"})


def test_a_failed_update_logs_what_it_rolls_back(sim, monkeypatch, caplog):
    real_body, real_remove = sim._mock_body_for_prop, sim._remove_prop

    def body(spec):
        if spec["name"] == "zzz":
            raise ValueError("prop zzz: no RigidBodyAPI")
        return real_body(spec)

    def remove(name):
        sim.mock = True
        try:
            real_remove(name)
        finally:
            sim.mock = False

    monkeypatch.setattr(sim, "_mock_body_for_prop", body)
    monkeypatch.setattr(sim, "_spawn_prop", body)
    monkeypatch.setattr(sim, "_remove_prop", remove)
    monkeypatch.setattr(sim, "_reset_world", lambda: True)
    zzz = {"name": "zzz", "mass": 0.03, "position": [0.3, 0.2, 0.02]}
    sim.mock = False
    try:
        with pytest.raises(ValueError, match="RigidBodyAPI"):
            sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, OK, zzz]))
    finally:
        sim.mock = True
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("rolling back" in m and "'ok'" in m and "'zzz'" in m for m in warnings), warnings


# --- check and spawn agree ---

AGREEMENT_CASES = [
    {},
    {"size": None, "static_friction": None, "dynamic_friction": None},
    {"size": "big"},
    {"size": "nan"},
    {"size": 0},
    {"size": -1},
    {"size": "0.05", "static_friction": 0},
    {"scale": None, "color": None},
    {"scale": [2], "color": [1]},
    {"color": [1, 2]},
    {"color": [1, 2, 3, 4]},
    {"color": [1, 2, 3]},
    {"color": []},
    {"static_friction": "nan"},
    {"dynamic_friction": float("nan")},
    {"static_friction": float("inf")},
    {"scale": [2, 2]},
    {"scale": [0, 1, 1]},
    {"scale": [-1, 1, 1]},
    {"scale": ["nan", 1, 1]},
    {"scale": [1, 2, 3]},
    {"scale": [1, 2, 3, 4]},
    {"scale": 2},
    {"color": "red"},
    {"static_friction": -1},
    {"dynamic_friction": "x"},
    {"mass": "heavy"},
    {"mass": "heavy", "fixed": True},
    {"mass": None},
    {"position": None},
    {"position": [1, 2]},
    {"position": [1, 2, 3]},
    {"orientation_wxyz": [1, 0, 0]},
    {"orientation_wxyz": None},
    {"orientation_wxyz": [1, 0, 0, 0]},
    {"visual_material": "gold-plated"},
    {"visual_material": None},
    {"ccd": "fast"},
    {"ccd": True},
    {"type": "mesh"},
    {"type": "usd"},
    {"type": "usd", "usd_path": ""},
    {"type": "usd", "usd_path": "  "},
    {"type": "usd", "usd_path": 5},
    {"type": "usd", "usd_path": ["a.usd"]},
    {"type": "usd", "usd_path": {"x": 1}},
    {"type": "usd", "usd_path": "a.usd"},
    {"type": "usd", "usd_path": "a.usd", "size": "big", "scale": 3, "static_friction": -1},
    {"type": "usd", "usd_path": "a.usd", "position": None},
    {"type": "usd", "usd_path": "a.usd", "mass": "heavy", "fixed": True},
    {"type": "usd", "usd_path": "a.usd", "orientation_wxyz": [1, 2]},
]


def _raises(call) -> bool:
    try:
        call()
    except (ValueError, TypeError):  # spawn's own float()/iteration errors count
        return True
    return False


@pytest.mark.parametrize("extra", AGREEMENT_CASES, ids=[str(c) for c in AGREEMENT_CASES])
def test_check_prop_spec_and_spawn_agree(ccd_manager, extra):
    manager, _, _ = ccd_manager
    manager._apply_visual_material = lambda path, preset: _visual_material_properties(preset)
    prop = {"name": "p", **extra}
    checked = _raises(lambda: check_prop_spec(prop, "p"))
    spawned = _raises(lambda: manager._spawn_prop(prop))
    assert checked == spawned


def test_a_null_size_and_friction_spawn_with_the_defaults(ccd_manager):
    manager, _, _ = ccd_manager
    seen = {}
    manager._isaac.DynamicCuboid = lambda **kw: (
        seen.update(kw), SimpleNamespace(set_rest_offset=lambda v: None, set_contact_offset=lambda v: None)
    )[1]  # fmt: skip
    manager._isaac.PhysicsMaterial = lambda **kw: seen.update(material=kw)
    manager._spawn_prop(
        {"name": "n", "size": None, "static_friction": None, "dynamic_friction": None}
    )
    assert seen["size"] == 0.05
    assert seen["material"]["static_friction"] == 1.0
    assert seen["material"]["dynamic_friction"] == 1.0


def test_a_json_null_in_a_prop_reaches_the_module_as_none(monkeypatch):
    # struct_to_dict turns a null into 0, which made `"size": null` a zero-size
    # cube with no collision shape (it fell forever on a live machine)
    from google.protobuf import json_format
    from viam.proto.app.robot import ComponentConfig
    from viam.utils import struct_to_dict

    from isaac_module.models.world import IsaacWorld

    config = ComponentConfig(name="w")
    json_format.ParseDict(
        {"props": [{"name": "n", "size": None, "mass": 0.03, "color": [1, 0, 0], "ccd": None}]},
        config.attributes,
    )
    assert struct_to_dict(config.attributes)["props"][0]["size"] == 0  # the trap

    seen = []
    fake = SimpleNamespace(
        ensure_booted=seen.append, apply_lighting=lambda lighting: None
    )
    monkeypatch.setattr(SimManager, "get", classmethod(lambda cls: fake))
    world = object.__new__(IsaacWorld)
    world._sync_world_state = lambda *args: None
    world.reconfigure(config, {})
    (prop,) = seen[0].props
    # nulls survive the decode only to be dropped as absent
    assert prop == {"name": "n", "mass": 0.03, "color": [1.0, 0.0, 0.0]}
    check_prop_spec(prop, "n")


# --- a null key is an absent key ---

NULLABLE_KEYS = [
    "size", "mass", "static_friction", "dynamic_friction", "orientation_wxyz",
    "scale", "color", "ccd", "visual_material", "position", "collider",
    "world_state", "fixed", "type",
]  # fmt: skip


def _has_none(spec):
    return any(v is None for v in spec.values())


def test_normalised_prop_drops_every_null_key_and_keeps_the_rest():
    prop = {"name": "n", "size": None, "mass": 0.5, "scale": [1, None, 1], "fixed": False}
    assert normalised_prop(prop) == {"name": "n", "mass": 0.5, "scale": [1, None, 1], "fixed": False}
    assert prop["size"] is None  # the caller's dict is untouched


@pytest.mark.parametrize("key", NULLABLE_KEYS)
def test_a_null_key_means_absent_at_boot(sim, key):
    sim.ensure_booted(SimConfig(mock=True, props=[{"name": "n", key: None}, {"name": "other"}]))
    assert not _has_none(sim._prop_specs["n"])
    assert not _has_none(sim._prop_specs["other"])
    assert sim._prop_specs["n"] == sim._prop_specs["other"] | {"name": "n"}


def test_a_size_null_cube_is_in_the_world_state_store(sim):
    sim.ensure_booted(SimConfig(mock=True, props=[{"name": "n", "size": None}]))
    (obstacle,) = [o for o in sim.world_state_obstacles() if o.name == "n"]
    assert obstacle.collider.dims_m == (0.05, 0.05, 0.05)


def test_a_size_null_cube_added_by_a_live_save_is_in_the_world_state_store(sim):
    base = [TRAY, PEG]
    sim.update_props(base + [{"name": "n", "size": None, "scale": None, "mass": None}])
    assert not _has_none(sim._prop_specs["n"])
    assert "n" in [o.name for o in sim.world_state_obstacles()]


def test_a_mass_null_cube_spawns_in_the_mock(sim):
    sim.update_props([TRAY, PEG, {"name": "n", "mass": None, "static_friction": None}])
    assert sim._bodies["n"]._mass == 1.0


def test_an_unchanged_save_with_a_null_key_is_not_a_change(sim, monkeypatch):
    props = [TRAY, PEG, {"name": "n", "size": None, "mass": None}]
    sim.ensure_booted(SimConfig(mock=True, props=props))
    calls = _spies(sim, monkeypatch)
    sim.update_props(props)
    sim.update_props([dict(p) for p in props])
    assert calls == {"remove": [], "spawn": [], "body": [], "reset": []}


def test_a_null_key_added_to_a_prop_is_not_a_change(sim, monkeypatch):
    sim.update_props([TRAY, PEG, {"name": "n"}])
    calls = _spies(sim, monkeypatch)
    sim.update_props([TRAY, PEG, {"name": "n", "size": None, "ccd": None}])
    assert calls == {"remove": [], "spawn": [], "body": [], "reset": []}


def test_no_stored_prop_holds_a_null_after_boot_or_an_update(sim):
    nulls = {"size": None, "mass": None, "color": None, "world_state": None, "type": None}
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, {"name": "a", **nulls}]))
    assert not any(_has_none(s) for s in sim._prop_specs.values())
    sim.update_props([TRAY, {"name": "a", **nulls}, {"name": "b", **nulls}])
    assert not any(_has_none(s) for s in sim._prop_specs.values())


def test_a_null_in_a_vector_is_still_refused(sim):
    with pytest.raises((ValueError, TypeError)):
        sim.update_props([TRAY, {"name": "n", "position": [None, 0, 0]}])


def test_normalised_prop_drops_nulls_inside_buoyancy_and_collider():
    prop = {
        "name": "n",
        "buoyancy": {"water_level_m": None, "points": [[0.1, None]]},
        "collider": {"type": "box", "size": [1, 1, 1], "center": None},
    }
    out = normalised_prop(prop)
    assert out["buoyancy"] == {"points": [[0.1, None]]}  # a null in a list is not a key
    assert out["collider"] == {"type": "box", "size": [1, 1, 1]}
    assert prop["buoyancy"]["water_level_m"] is None  # the caller's dict is untouched
    assert normalised_prop({"buoyancy": True})["buoyancy"] is True
    assert normalised_prop({"buoyancy": False})["buoyancy"] is False


@pytest.mark.parametrize("key", ["water_level_m", "bottom_z_m", "water_density", "points"])
def test_a_null_buoyancy_key_means_the_default(sim, key):
    f = {"name": "f", "mass": 0.2, "size": 0.1, "buoyancy": {key: None}}
    g = {"name": "g", "mass": 0.2, "size": 0.1, "buoyancy": True}
    sim.ensure_booted(SimConfig(mock=True, props=[f, g], water={"level_m": 0.3}))
    assert sim._prop_specs["f"]["buoyancy"] == {}  # no None left in the stored block
    assert BuoyancySpec.from_prop(sim._prop_specs["f"], 0.3) == BuoyancySpec.from_prop(
        sim._prop_specs["g"], 0.3
    )
    assert BuoyancySpec.from_prop(sim._prop_specs["f"], 0.3).water_level_m == 0.3


def test_a_null_collider_center_means_the_origin(sim):
    block = {"type": "box", "size": [0.1, 0.1, 0.1], "center": None}
    sim.ensure_booted(SimConfig(mock=True, props=[{"name": "c", "collider": block}]))
    assert parse_collider(sim._prop_specs["c"]["collider"], "c").center_m == (0, 0, 0)


def test_a_null_required_collider_key_is_refused_by_name(sim):
    with pytest.raises(ValueError, match=r"collider\.radius"):
        sim.update_props([TRAY, {"name": "c", "collider": {"type": "sphere", "radius": None}}])


def test_an_unchanged_save_with_a_buoyancy_null_is_not_a_change(sim, monkeypatch):
    def prop(**extra):
        return {"name": "f", "mass": 0.2, "size": 0.1, "buoyancy": {"water_density": 1000.0, **extra}}

    sim.update_props([TRAY, PEG, prop()])
    calls = _spies(sim, monkeypatch)
    sim.update_props([TRAY, PEG, prop(points=None)])
    assert calls == {"remove": [], "spawn": [], "body": [], "reset": []}


def test_a_one_element_scale_and_color_are_spelled_out_as_three():
    prop = normalised_prop({"name": "n", "scale": [2], "color": (0.5,)})
    assert prop["scale"] == [2, 2, 2] and prop["color"] == [0.5, 0.5, 0.5]
    assert normalised_prop({"scale": [1, 2]})["scale"] == [1, 2]  # refused later, not here
    assert normalised_prop({"scale": 2})["scale"] == 2


def test_a_one_element_scale_cube_is_in_the_world_state_store(sim):
    sim.update_props([TRAY, PEG, {"name": "n", "scale": [2], "color": [0.5], "size": 0.1}])
    (obstacle,) = [o for o in sim.world_state_obstacles() if o.name == "n"]
    assert obstacle.collider.dims_m == pytest.approx((0.2, 0.2, 0.2))
    assert obstacle.color == (0.5, 0.5, 0.5)


@pytest.mark.parametrize(
    "bad",
    [{"color": [1, 2]}, {"static_friction": "nan"}, {"scale": [2, 2]}],
)
def test_a_save_that_spawn_would_refuse_resets_nothing(sim, monkeypatch, bad):
    calls = _spies(sim, monkeypatch)
    with pytest.raises(ValueError):
        sim.update_props([TRAY, PEG, {"name": "n", **bad}])
    assert calls == {"remove": [], "spawn": [], "body": [], "reset": []}


@pytest.mark.parametrize(
    "bad,message",
    [
        ({"color": [1, 2]}, "color needs 1 or 3"),
        ({"scale": [2, 2]}, "scale needs 1 or 3"),
        ({"static_friction": "nan"}, "must not be NaN"),
    ],
)
def test_spawn_refuses_before_isaac_sees_it(ccd_manager, bad, message):
    manager, _, _ = ccd_manager
    with pytest.raises(ValueError, match=message):  # not the fake Isaac's own error
        manager._spawn_prop({"name": "p", **bad})
