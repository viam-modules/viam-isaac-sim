"""A save with a bad prop fails before anything is removed or spawned (no
rollback, no world reset, no dirty mark), the prop settings spawn would refuse
are refused as early as the props are parsed, and `ccd` is opt-in."""

import sys
import threading
from types import SimpleNamespace

import pytest

from isaac_module.sim_manager import SimConfig, SimManager, check_prop_spec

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
        ({"scale": 2}, "scale must be a list of numbers"),
        ({"scale": ["a", 1, 1]}, "scale must be a list of numbers"),
        ({"color": "red"}, "color must be a list of numbers"),
        ({"static_friction": -1}, "friction must be non-negative"),
        ({"dynamic_friction": -0.1}, "friction must be non-negative"),
        ({"dynamic_friction": "x"}, "dynamic_friction must be a number"),
        ({"ccd": "fast"}, "ccd must be"),
        ({"ccd": 1}, "ccd must be"),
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
        {"scale": [2], "color": [1, 2]},  # no length rule: spawn takes what it is given
        {"size": "0.05", "static_friction": 0},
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

    scene_ccd = {"on": False, "enabled": []}
    context = SimpleNamespace(
        is_ccd_enabled=lambda: scene_ccd["on"],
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


def test_a_fixed_prop_never_gets_ccd(ccd_manager):
    manager, applied, _ = ccd_manager
    manager._spawn_prop({"name": "a", "fixed": True, "ccd": True})
    assert applied == {}


def test_a_usd_props_rigid_body_below_its_root_gets_ccd(ccd_manager):
    manager, applied, _ = ccd_manager
    manager._spawn_prop({"name": "u", "type": "usd", "usd_path": "x.usd", "ccd": True})
    assert applied == {"/World/u/link": {("speculative", True)}}


def test_a_kinematic_usd_prop_never_gets_ccd(ccd_manager):
    manager, applied, _ = ccd_manager
    manager._reference_kinematic(True)  # a kinematic body
    manager._spawn_prop({"name": "u", "type": "usd", "usd_path": "x.usd", "ccd": True})
    assert applied == {}
    manager._reference_kinematic(False)  # the prop says so itself
    manager._spawn_prop(
        {"name": "v", "type": "usd", "usd_path": "x.usd", "ccd": True, "kinematic": True}
    )
    assert applied == {}


def test_a_fixed_usd_prop_never_gets_ccd(ccd_manager):
    manager, applied, _ = ccd_manager  # the fake asset has a dynamic body below the root
    manager._spawn_prop(
        {"name": "u", "type": "usd", "usd_path": "x.usd", "fixed": True, "ccd": True}
    )
    assert applied == {}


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
