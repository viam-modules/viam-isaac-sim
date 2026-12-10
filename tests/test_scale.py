import asyncio
import logging
import threading
from types import SimpleNamespace

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.scale import IsaacScale
from isaac_module.scale import (
    GRAVITY,
    MockScaleHandle,
    ScaleFilter,
    ScaleHandle,
    ScaleSpec,
)
from isaac_module.sim_manager import SimManager

DT = 1.0 / 60.0


@pytest.fixture
def manager(monkeypatch):
    m = SimManager()
    m.mock = True
    m._booted.set()
    m._sim_thread_id = threading.get_ident()
    monkeypatch.setattr(SimManager, "_instance", m)
    # close() hops to a worker thread; there is no sim thread to hop onto here
    monkeypatch.setattr(m, "run", lambda fn, timeout=30.0: fn())
    return m


def config(attrs, parent="world", frame=True, geometry=False):
    from google.protobuf.json_format import ParseDict

    cfg = ComponentConfig(name="scale", attributes=dict_to_struct(attrs))
    if frame:
        cfg.frame.parent = parent
        cfg.frame.translation.x = 0
        cfg.frame.translation.y = 550
        cfg.frame.translation.z = 450
        if geometry:
            ParseDict(
                {"box": {"dimsMm": {"x": 1, "y": 1, "z": 1}}}, cfg.frame.geometry
            )
    return cfg


ATTRS = {"world": "sim-world", "size_m": [0.35, 0.35, 0.45]}


def run_steps(handle, load, seconds, dt=DT):
    for _ in range(round(seconds / dt)):
        handle.on_step(dt)


def make(load_box, **kw):
    spec = ScaleSpec.from_attrs(ATTRS)
    return ScaleHandle("scale", spec, lambda: load_box[0], **kw)


# --- config -----------------------------------------------------------------


def test_validate_ok_returns_world_dependency():
    assert IsaacScale.validate_config(config(ATTRS)) == (["sim-world"], [])


@pytest.mark.parametrize(
    "attrs",
    [
        {"world": "w"},
        {"world": "w", "size_m": [0.1, 0.1]},
        {"world": "w", "size_m": [0.1, 0.1, 0]},
        {"world": "w", "size_m": [0.1, 0.1, "x"]},
        {"world": "w", "size_m": [0.1, 0.1, 0.1], "color": [1, 1]},
        {"world": "w", "size_m": [0.1, 0.1, 0.1], "color": [2, 0, 0]},
        {"world": "w", "size_m": [0.1, 0.1, 0.1], "mock_weight_kg": -1},
        {"size_m": [0.1, 0.1, 0.1]},
    ],
)
def test_validate_rejects(attrs):
    with pytest.raises(ValueError):
        IsaacScale.validate_config(config(attrs))


def test_validate_needs_world_frame():
    with pytest.raises(ValueError, match="frame"):
        IsaacScale.validate_config(config(ATTRS, frame=False))
    with pytest.raises(ValueError, match="world"):
        IsaacScale.validate_config(config(ATTRS, parent="belt"))


def test_spec_defaults():
    spec = ScaleSpec.from_attrs(ATTRS)
    assert spec.color == (0.6, 0.6, 0.62)
    assert spec.mock_weight_kg == 0.0


# --- filter -----------------------------------------------------------------


def test_filter_step_response_time_constant():
    f = ScaleFilter()
    for _ in range(6):  # 0.1 s = one time constant
        f.step(2.0, 0.1 / 6)
    assert f.weight_kg == pytest.approx(2.0 * (1 - 1 / 2.718281828), rel=1e-6)
    for _ in range(600):
        f.step(2.0, DT)
    assert f.weight_kg == pytest.approx(2.0, abs=1e-6)


def test_filter_is_step_size_independent():
    a, b = ScaleFilter(), ScaleFilter()
    a.step(1.0, 0.1)
    for _ in range(10):
        b.step(1.0, 0.01)
    assert a.weight_kg == pytest.approx(b.weight_kg)


def test_stable_window():
    f = ScaleFilter()
    f.step(0.0, DT)
    assert not f.stable  # window not yet 0.3 s long
    for _ in range(round(0.3 / DT) + 1):
        f.step(0.0, DT)
    assert f.stable
    f.step(1.0, DT)  # a parcel lands
    assert not f.stable
    t = 0.0
    while not f.stable and t < 10:
        f.step(1.0, DT)
        t += DT
    assert 0.5 < t < 3.0  # settles to within 5 g about a second later
    assert f.weight_kg == pytest.approx(1.0, abs=0.01)


# --- handle -----------------------------------------------------------------


def test_readings_keys_and_values():
    load = [0.0]
    h = make(load)
    assert set(h.readings()) == {"weight_kg", "stable"}
    load[0] = 1.5
    run_steps(h, load, 3.0)
    r = h.readings()
    assert r["weight_kg"] == pytest.approx(1.5, abs=1e-3)
    assert r["stable"] is True


def test_empty_platform_reads_clean_zero():
    h = make([0.0])
    run_steps(h, None, 1.0)
    assert str(h.readings()["weight_kg"]) == "0.0"


def test_none_load_skips_step():
    h = make([None])
    h.on_step(DT)
    assert h.readings() == {"weight_kg": 0.0, "stable": False}


def test_tare_semantics():
    load = [2.0]
    h = make(load)
    run_steps(h, load, 3.0)
    tare = h.tare()
    assert tare == pytest.approx(2.0, abs=1e-3)
    assert h.readings()["weight_kg"] == pytest.approx(0.0, abs=1e-9)
    load[0] = 0.0
    run_steps(h, load, 3.0)
    assert h.readings()["weight_kg"] == pytest.approx(-2.0, abs=1e-3)


def test_reset_restarts_filter_keeps_tare():
    load = [2.0]
    h = make(load)
    run_steps(h, load, 3.0)
    h.tare()
    load[0] = 3.0
    run_steps(h, load, 3.0)
    h.on_world_reset()
    assert h.tare_kg == pytest.approx(2.0, abs=1e-3)
    r = h.readings()
    assert r == {"weight_kg": pytest.approx(-h.tare_kg, abs=1e-4), "stable": False}


def test_close_detaches_once():
    calls = []
    h = make([0.0], detach=lambda: calls.append(1))
    h.close()
    h.close()
    assert calls == [1]


def test_world_reset_reinitializes_view_via_hook(manager):
    class View:
        inits = 0

        def initialize(self):
            View.inits += 1

    view = View()
    load = [1.0]
    h = make(load, reinitialize=view.initialize)
    run_steps(h, load, 1.0)
    manager._handles["scale"] = ({}, h)
    manager.world = SimpleNamespace(reset=lambda: None)
    manager._reset_world()
    assert View.inits == 1
    assert h.readings()["weight_kg"] == 0.0  # filter restarted


def test_reset_hook_failure_does_not_break_reset(manager):
    def boom():
        raise RuntimeError("stale")

    h = make([0.0], reinitialize=boom)
    manager._handles["scale"] = ({}, h)
    manager.world = SimpleNamespace(reset=lambda: None)
    manager._reset_world()


# --- component (mock mode) --------------------------------------------------


def test_mock_scale_component(manager):
    attrs = dict(ATTRS, mock_weight_kg=1.25)
    scale = IsaacScale.new(config(attrs), {})
    assert asyncio.run(scale.get_readings()) == {"weight_kg": 1.25, "stable": True}
    assert asyncio.run(scale.do_command({"command": "tare"})) == {"tare_kg": 1.25}
    assert asyncio.run(scale.get_readings())["weight_kg"] == 0.0
    with pytest.raises(ValueError):
        asyncio.run(scale.do_command({"command": "nope"}))
    assert isinstance(scale._handle, MockScaleHandle)


def test_geometry_is_platform_below_frame(manager):
    scale = IsaacScale.new(config(ATTRS), {})
    (geom,) = asyncio.run(scale.get_geometries())
    assert geom.box.dims_mm.x == pytest.approx(350)
    assert geom.box.dims_mm.z == pytest.approx(450)
    assert geom.center.z == pytest.approx(-225)
    assert geom.label == "scale-platform"


def test_publishes_platform_to_world_state(manager):
    manager._prop_specs = {}
    IsaacScale.new(config(ATTRS), {})
    (obstacle,) = manager.world_state_obstacles()
    assert obstacle.collider.dims_m == (0.35, 0.35, 0.45)
    assert obstacle.color == (0.6, 0.6, 0.62)
    # frame z = 450 mm is the top face; the centre sits 225 mm lower
    assert obstacle.position == pytest.approx((0.0, 0.55, 0.225))


def test_centre_follows_frame_orientation():
    # frame tilted 180 deg about x: "down" in the frame is world up
    spec = ScaleSpec.from_attrs(
        dict(ATTRS, position=[0, 0, 1.0], orientation_wxyz=[0, 1, 0, 0])
    )
    assert SimManager._scale_centre(spec) == pytest.approx((0.0, 0.0, 1.225))


def test_logs_frame_geometry_when_missing(manager, monkeypatch):
    logged = []
    monkeypatch.setattr(
        "isaac_module.models.scale.LOGGER",
        SimpleNamespace(info=lambda *a, **k: logged.append(a)),
    )
    IsaacScale.new(config(ATTRS), {})
    assert len(logged) == 1 and '"z": 450.0' in logged[0][-1]
    logged.clear()
    IsaacScale.new(config(ATTRS, geometry=True), {})
    assert logged == []


def test_close_removes_handle(manager):
    scale = IsaacScale.new(config(ATTRS), {})
    assert "scale" in manager._handles
    asyncio.run(scale.close())
    assert "scale" not in manager._handles
    assert scale._handle is None


def test_gravity_constant():
    assert GRAVITY == 9.81


def test_stable_with_an_uneven_step_size():
    """Isaac's physics dt is float32 1/60 s (0.016666668): never stable before."""
    import numpy as np

    from isaac_module.scale import ScaleFilter

    f = ScaleFilter()
    dt = float(np.float32(1.0 / 60.0))
    for _ in range(240):  # 4 s of a constant 0.03 kg load
        f.step(0.03, dt)
    assert f.stable
    assert abs(f.weight_kg - 0.03) < 1e-4


# --- review fixes -----------------------------------------------------------


def test_stale_view_counts_misses_then_readings_raise():
    state = {"mode": "ok"}

    def load():
        if state["mode"] == "raise":
            raise RuntimeError("stale view")
        if state["mode"] == "none":
            return None
        return 0.03

    h = ScaleHandle("scale", ScaleSpec.from_attrs(ATTRS), load)
    for _ in range(120):
        h.on_step(DT)
    assert h.readings()["stable"] is True
    state["mode"] = "raise"
    h.on_step(DT)  # does not propagate
    assert h.readings()["stable"] is False
    for _ in range(28):
        h.on_step(DT)
    h.readings()  # 29 misses: still fine
    h.on_step(DT)
    with pytest.raises(RuntimeError, match="stale view"):
        h.readings()
    state["mode"] = "none"
    with pytest.raises(RuntimeError, match="no contact reading"):
        h.readings()
    state["mode"] = "ok"
    h.on_step(DT)  # a good step recovers
    assert h.readings()["weight_kg"] > 0


def test_invalidate_calls_the_hook_and_never_raises():
    seen = []
    h = make([0.0], invalidate=lambda: seen.append(1))
    h.invalidate()
    assert seen == [1]

    def boom():
        raise RuntimeError("no")

    make([0.0], invalidate=boom).invalidate()


class FakeView:
    def __init__(self, fail_init=False, world=None):
        self.inits = 0
        self.fail_init = fail_init
        self.world = world
        self.created_at = world.resets if world else 0
        self.init_after_reset = []  # per initialize(): had the world reset since creation?
        self.ready = False  # data only after a successful initialize(), as in Isaac

    def go_stale(self):
        self.ready = False

    def initialize(self):
        self.inits += 1
        if self.world is not None:
            self.init_after_reset.append(self.world.resets > self.created_at)
        if self.fail_init:
            raise RuntimeError("stale")
        self.ready = True

    def get_contact_force_matrix(self, dt):
        import numpy as np

        if not self.ready:
            raise RuntimeError("view not initialized")

        return np.array([[[0.0, 0.0, 0.03 * GRAVITY]]])


class FakeWorld:
    """Refuses duplicate physics callback names, as Isaac does."""

    def __init__(self):
        self.callbacks = {}
        self.resets = 0

    def add_physics_callback(self, name, fn):
        if name in self.callbacks:
            raise ValueError(f"callback {name} already exists")
        self.callbacks[name] = fn

    def remove_physics_callback(self, name):
        del self.callbacks[name]

    def get_physics_dt(self):
        return DT

    def reset(self):
        self.resets += 1


@pytest.fixture
def isaac(manager, monkeypatch):
    manager.mock = False
    manager.world = FakeWorld()
    manager._prop_specs = {"block": {"name": "block", "type": "cube"}}
    authored = []
    views = []
    monkeypatch.setattr(
        manager, "_author_scale_platform", lambda spec, path: authored.append(path)
    )

    manager.fail_new_views = False

    def new_view(**kw):
        views.append(FakeView(fail_init=manager.fail_new_views, world=manager.world))
        return views[-1]

    manager._isaac = SimpleNamespace(RigidContactView=new_view)
    manager.authored, manager.views = authored, views
    return manager


def test_reconfigure_replaces_the_physics_callback(isaac):
    first = isaac.create_scale("scale", ATTRS)
    assert list(isaac.world.callbacks) == ["scale:scale"]
    second = isaac.create_scale("scale", dict(ATTRS, size_m=[0.4, 0.35, 0.45]))
    assert second is not first
    assert list(isaac.world.callbacks) == ["scale:scale"]
    assert isaac.world.callbacks["scale:scale"] == second.on_step
    assert len(isaac.authored) == 2  # a new size re-authors the platform prim
    for _ in range(120):
        second.on_step(DT)
    assert second.readings()["weight_kg"] == pytest.approx(0.03, abs=1e-3)


def test_reconfigure_with_the_same_shape_reuses_the_platform_and_zeroes_the_tare(isaac):
    first = isaac.create_scale("scale", ATTRS)
    for _ in range(120):
        first.on_step(DT)
    first.tare()
    second = isaac.create_scale("scale", ATTRS)
    assert len(isaac.authored) == 1  # the platform prim was reused
    assert second.tare_kg == 0.0


def test_authoring_the_platform_resets_even_with_no_props_to_weigh(isaac):
    isaac._prop_specs = {}
    isaac.create_scale("scale", ATTRS)
    assert len(isaac.authored) == 1 and isaac.views == []
    assert isaac.world.resets == 1  # collider added while playing: views rebuilt


def test_close_then_readd_initializes_the_cached_view(isaac):
    isaac.create_scale("scale", ATTRS)
    view = isaac.views[0]
    assert view.inits == 1
    isaac.remove_scale("scale")
    assert isaac.world.callbacks == {}
    isaac.create_scale("scale", ATTRS)
    assert len(isaac.views) == 1 and view.inits == 2


def test_stale_cached_view_is_rebuilt(isaac):
    isaac.create_scale("scale", ATTRS)
    isaac.views[0].fail_init = True
    isaac.remove_scale("scale")
    isaac.create_scale("scale", ATTRS)
    assert len(isaac.views) == 2


def test_internal_reset_reinitializes_the_view(isaac):
    handle = isaac.create_scale("scale", ATTRS)
    isaac._handles["scale"] = ({}, handle)
    isaac._reset_world()
    assert len(isaac.views) == 1 and isaac.views[0].inits == 2


def test_weighed_bodies_are_kept_awake_before_the_view_is_built(isaac, monkeypatch):
    seen = []
    monkeypatch.setattr(
        isaac,
        "_keep_bodies_awake",
        lambda owner, paths: seen.append((list(paths), len(isaac.views))),
    )
    isaac.create_scale("scale", ATTRS)
    assert seen == [(["/World/block"], 0)]


def test_a_sleep_guard_failure_does_not_stop_the_scale(isaac, monkeypatch):
    def boom(owner, paths):
        raise RuntimeError("no PhysxSchema")

    monkeypatch.setattr(isaac, "_keep_bodies_awake", boom)
    assert isaac.create_scale("scale", ATTRS) is not None


def test_filter_paths_only_list_rigid_bodies(isaac, monkeypatch):
    bodies = {"/World/crate": ["/World/crate/body"], "/World/scenery": []}
    monkeypatch.setattr(isaac, "_rigid_bodies_under", lambda path: bodies[path])
    isaac._prop_specs = {
        "block": {"name": "block", "type": "cube"},
        "wall": {"name": "wall", "type": "cube", "fixed": True},
        "crate": {"name": "crate", "type": "usd"},
        "scenery": {"name": "scenery", "type": "usd"},
    }
    assert isaac._scale_filter_paths() == ["/World/block", "/World/crate/body"]


def test_rigid_bodies_under_resolves_root_descendants_and_kinematic():
    pytest.importorskip("pxr.Usd")
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    for path in ("/World/root", "/World/nested/a", "/World/nested/b", "/World/kin", "/World/none"):
        UsdGeom.Xform.Define(stage, Sdf.Path(path))
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/World/root"))
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/World/nested/a"))
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/World/nested/b"))
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath("/World/kin")).CreateKinematicEnabledAttr(True)
    m = SimManager()
    m.world = SimpleNamespace(stage=stage)
    assert m._rigid_bodies_under("/World/root") == ["/World/root"]
    assert m._rigid_bodies_under("/World/nested") == ["/World/nested/a", "/World/nested/b"]
    assert m._rigid_bodies_under("/World/kin") == []
    assert m._rigid_bodies_under("/World/none") == []
    assert m._rigid_bodies_under("/World/missing") == []


def _obstacle_manager(isaac, monkeypatch):
    monkeypatch.setattr(isaac, "_author_obstacle", lambda spec: None)
    monkeypatch.setattr(isaac, "_remove_obstacle_prim", lambda name: None)
    return SimpleNamespace(name="table")


def test_obstacle_edits_reinitialize_the_scale_view_without_a_reset(isaac, monkeypatch):
    spec = _obstacle_manager(isaac, monkeypatch)
    token = isaac.add_obstacle(spec)
    assert isaac.world.resets == 0  # no scale: nothing changes for other configs
    handle = isaac.create_scale("scale", ATTRS)
    isaac._handles["scale"] = ({}, handle)
    resets, view = isaac.world.resets, isaac.views[0]
    assert view.inits == 1
    token = isaac.add_obstacle(spec)
    assert view.inits == 1  # marked stale, rebuilt lazily on the next read
    handle.on_step(DT)
    assert view.inits == 2
    handle.on_step(DT)
    assert view.inits == 2  # once per edit
    isaac.remove_obstacle("table", token)
    handle.on_step(DT)
    assert view.inits == 3
    assert isaac.world.resets == resets  # no world reset on any obstacle edit


def test_a_failing_view_reinitialize_does_not_fail_the_obstacle_edit(isaac, monkeypatch):
    spec = _obstacle_manager(isaac, monkeypatch)
    handle = isaac.create_scale("scale", ATTRS)
    isaac._handles["scale"] = ({}, handle)
    view = isaac.views[0]
    view.fail_init = True
    token = isaac.add_obstacle(spec)  # does not raise
    handle.on_step(DT)  # the read fails: a missed step, not an exception
    assert handle.missed_steps == 1
    view.fail_init = False
    handle.on_step(DT)  # backing off: this step is skipped
    handle.on_step(DT)  # the stale flag stayed set, so it retries and recovers
    assert handle.missed_steps == 0
    isaac.remove_obstacle("table", token)


def test_marking_the_view_stale_failing_does_not_fail_the_obstacle_edit(isaac, monkeypatch):
    spec = _obstacle_manager(isaac, monkeypatch)

    def boom():
        raise RuntimeError("no")

    isaac._handles["scale"] = ({}, make([0.0], invalidate=boom))
    token = isaac.add_obstacle(spec)
    isaac.remove_obstacle("table", token)
    assert "table" not in isaac._obstacles


class FakeAttr:
    def __init__(self, value=None):
        self.value = value

    def IsValid(self):
        return True

    def HasAuthoredValue(self):
        return self.value is not None

    def Get(self):
        return 0.005 if self.value is None else self.value

    def Set(self, v):
        self.value = v

    def Clear(self):
        self.value = None


def _sleep_stage(authored):
    attrs = {path: FakeAttr(v) for path, v in authored.items()}
    prims = {
        path: SimpleNamespace(IsValid=lambda: True, attr=attrs[path]) for path in attrs
    }
    stage = SimpleNamespace(GetPrimAtPath=lambda p: prims.get(p))

    def apply_api(prim):
        return SimpleNamespace(
            GetSleepThresholdAttr=lambda: prim.attr, CreateSleepThresholdAttr=lambda: prim.attr
        )

    return stage, attrs, apply_api


def test_sleep_threshold_is_zeroed_on_weighed_bodies_and_restored(isaac):
    stage, attrs, api = _sleep_stage({"/World/a": None, "/World/b": 0.5, "/World/other": 0.5})
    isaac.world.stage = stage
    isaac._keep_bodies_awake("s1", ["/World/a", "/World/b"], api)
    assert attrs["/World/a"].value == 0.0 and attrs["/World/b"].value == 0.0
    assert attrs["/World/other"].value == 0.5  # not weighed: untouched
    isaac._release_bodies("s1", api)
    assert attrs["/World/a"].value is None  # nothing authored before: cleared
    assert attrs["/World/b"].value == 0.5  # the user's value is back
    assert isaac._sleep_saved == {}


def test_sleep_threshold_is_restored_after_the_last_scale_only(isaac):
    stage, attrs, api = _sleep_stage({"/World/a": 0.5})
    isaac.world.stage = stage
    isaac._keep_bodies_awake("s1", ["/World/a"], api)
    isaac._keep_bodies_awake("s2", ["/World/a"], api)  # saves the user's value once
    isaac._release_bodies("s1", api)
    assert attrs["/World/a"].value == 0.0  # s2 still weighs it
    isaac._release_bodies("s2", api)
    assert attrs["/World/a"].value == 0.5


def test_remove_scale_restores_the_sleep_thresholds(isaac, monkeypatch):
    released = []
    monkeypatch.setattr(isaac, "_release_bodies", lambda owner: released.append(owner))
    isaac.create_scale("scale", ATTRS)
    isaac.remove_scale("scale")
    assert released == ["scale"]


def test_platform_pose_is_kept_and_refused(manager):
    IsaacScale.new(config(ATTRS), {})
    spec = manager._prop_specs["scale"]
    assert spec["position"] == pytest.approx((0.0, 0.55, 0.225))
    assert spec["orientation_wxyz"] == (1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError, match="scale's platform"):
        manager.set_prop_pose("scale", [0, 0, 0], [1, 0, 0, 0])
    with pytest.raises(ValueError, match="scale's platform"):
        manager.park_props(["scale"])


def test_remove_scale_drops_the_world_state_entry(manager):
    manager._prop_specs = {}
    scale = IsaacScale.new(config(ATTRS), {})
    assert len(manager.world_state_obstacles()) == 1
    asyncio.run(scale.close())
    assert manager.world_state_obstacles() == []


def test_a_stale_close_does_not_remove_a_newer_scale(isaac):
    old = isaac.create_scale("scale", ATTRS)
    new = isaac.create_scale("scale", ATTRS)
    isaac.remove_scale("scale", old)  # the old instance closing late
    assert isaac._handles["scale"][1] is new
    assert "scale" in isaac._prop_specs
    assert list(isaac.world.callbacks) == ["scale:scale"]
    isaac.remove_scale("scale", new)
    assert "scale" not in isaac._handles and "scale" not in isaac._prop_specs


def _real_sleep_guard(isaac, monkeypatch, authored):
    stage, attrs, api = _sleep_stage(authored)
    isaac.world.stage = stage
    keep, release = isaac._keep_bodies_awake, isaac._release_bodies
    monkeypatch.setattr(isaac, "_keep_bodies_awake", lambda o, p: keep(o, p, api))
    monkeypatch.setattr(isaac, "_release_bodies", lambda o: release(o, api))
    return attrs


def test_a_failed_create_releases_the_bodies(isaac, monkeypatch):
    attrs = _real_sleep_guard(isaac, monkeypatch, {"/World/block": 0.5})
    isaac.fail_new_views = True
    with pytest.raises(RuntimeError, match="stale"):
        isaac.create_scale("scale", ATTRS)
    assert attrs["/World/block"].value == 0.5  # the authored threshold is back
    assert isaac._sleep_saved == {}


def test_a_failed_reconfigure_releases_the_bodies(isaac, monkeypatch):
    attrs = _real_sleep_guard(isaac, monkeypatch, {"/World/block": None})
    isaac.create_scale("scale", ATTRS)
    assert attrs["/World/block"].value == 0.0
    isaac.fail_new_views = True
    with pytest.raises(RuntimeError, match="stale"):
        isaac.create_scale("scale", dict(ATTRS, size_m=[0.4, 0.35, 0.45]))
    assert attrs["/World/block"].value is None
    assert isaac._sleep_saved == {}
    isaac.remove_scale("scale", None)  # the model's later close is harmless
    assert isaac._sleep_saved == {}


def _stale_scale(isaac):
    handle = isaac.create_scale("scale", ATTRS)
    isaac._handles["scale"] = ({}, handle)
    view = isaac.views[0]
    handle.on_step(DT)
    assert handle.missed_steps == 0 and view.inits == 1
    view.go_stale()  # a collider edit leaves the physics view unusable
    handle.invalidate()
    return handle, view


def test_a_failed_reinitialize_is_retried_until_it_recovers(isaac):
    handle, view = _stale_scale(isaac)
    view.fail_init = True
    for _ in range(20):
        handle.on_step(DT)
    assert handle.missed_steps == 20
    view.fail_init = False
    for _ in range(70):  # the backoff is capped at about 1 s
        handle.on_step(DT)
        if handle.missed_steps == 0:
            break
    assert handle.missed_steps == 0 and view.ready


def test_a_reinitialize_that_keeps_failing_backs_off_and_logs_once(isaac, caplog):
    handle, view = _stale_scale(isaac)
    view.fail_init = True
    inits = view.inits
    with caplog.at_level(logging.INFO, logger="viam-isaac-sim"):
        for _ in range(600):  # 10 s of sim time
            handle.on_step(DT)
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1 and "scale" in warnings[0].getMessage()
        assert view.inits - inits < 30  # not one attempt per step
        assert view.inits - inits > 5  # still retrying
        view.fail_init = False
        for _ in range(70):
            handle.on_step(DT)
    assert handle.missed_steps == 0
    infos = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(infos) == 1 and "re-initialized" in infos[0].getMessage()
    assert len([r for r in caplog.records if r.levelno == logging.WARNING]) == 1


def test_a_world_reset_clears_the_backoff(isaac):
    handle, view = _stale_scale(isaac)
    view.fail_init = True
    for _ in range(5):
        handle.on_step(DT)
    view.fail_init = False
    handle.on_world_reset()  # reinitializes now, whatever the backoff says
    handle.on_step(DT)
    assert handle.missed_steps == 0


def test_a_world_reset_clears_the_stale_flag(isaac):
    handle, view = _stale_scale(isaac)
    inits = view.inits
    handle.on_world_reset()
    assert view.inits == inits + 1
    handle.on_step(DT)
    assert view.inits == inits + 1  # not re-initialized a second time


def test_add_usd_marks_the_scale_view_stale(isaac):
    isaac._isaac.add_reference_to_stage = lambda **kw: None
    isaac._isaac.SingleXFormPrim = lambda path: SimpleNamespace(set_world_pose=lambda **kw: None)
    handle, view = _stale_scale(isaac)
    handle.on_step(DT)  # recovers from the edit above
    inits = view.inits
    isaac.add_usd_reference("/x.usd", "/World/thing")
    assert view.inits == inits  # marked stale, rebuilt on the next read
    handle.on_step(DT)
    assert view.inits == inits + 1


def test_a_failed_world_reset_leaves_the_view_to_be_rebuilt_on_the_next_read(isaac):
    """world.reset() raising skips on_world_reset (#63); the before hook has
    already marked the view stale, so the next physics step rebuilds it."""
    handle, view = _stale_scale(isaac)
    handle.on_step(DT)  # recover from the stale start
    inits = view.inits

    def boom():
        raise RuntimeError("reset failed")

    isaac.world.reset = boom
    with pytest.raises(RuntimeError):
        isaac._reset_world(user=True)
    assert view.inits == inits  # the after hook did not run
    handle.on_step(DT)
    assert view.inits == inits + 1
    assert handle.missed_steps == 0
