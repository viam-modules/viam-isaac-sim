import asyncio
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
    h = make(load, reinitialize=lambda user: view.initialize())
    run_steps(h, load, 1.0)
    manager._handles["scale"] = ({}, h)
    manager.world = SimpleNamespace(reset=lambda: None)
    manager._reset_world()
    assert View.inits == 1
    assert h.readings()["weight_kg"] == 0.0  # filter restarted


def test_reset_hook_failure_does_not_break_reset(manager):
    def boom(user):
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


def test_reset_hook_gets_user_flag():
    seen = []
    h = make([0.0], reinitialize=seen.append)
    h.on_world_reset()
    h.on_world_reset(user=True)
    assert seen == [False, True]


class FakeView:
    def __init__(self, fail_init=False, world=None):
        self.inits = 0
        self.fail_init = fail_init
        self.world = world
        self.created_at = world.resets if world else 0
        self.init_after_reset = []  # per initialize(): had the world reset since creation?

    def initialize(self):
        self.inits += 1
        if self.world is not None:
            self.init_after_reset.append(self.world.resets > self.created_at)
        if self.fail_init:
            raise RuntimeError("stale")

    def get_contact_force_matrix(self, dt):
        import numpy as np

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

    def new_view(**kw):
        views.append(FakeView(world=manager.world))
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


def test_user_reset_rebuilds_the_filter_list(isaac):
    handle = isaac.create_scale("scale", ATTRS)
    isaac._handles["scale"] = ({}, handle)
    isaac._prop_specs["parcel"] = {"name": "parcel", "type": "cube"}
    resets = isaac.world.resets
    isaac._reset_world()  # internal: re-initialize only
    assert len(isaac.views) == 1
    isaac._reset_world(user=True)
    assert len(isaac.views) == 2
    assert isaac.world.resets == resets + 2
    # the new view is initialized after a world reset that followed its
    # creation (a nested, skipped reset would leave it on a stale physics view)
    assert isaac.views[1].init_after_reset == [True]
    assert isaac.views[0].inits == 2  # create + the internal reset; not the user reset


def test_a_view_constructor_failure_in_prepare_leaves_the_old_view_in_place(isaac):
    handle = isaac.create_scale("scale", ATTRS)
    isaac._handles["scale"] = ({}, handle)
    isaac._prop_specs["parcel"] = {"name": "parcel", "type": "cube"}
    original = isaac._isaac.RigidContactView
    broken = True

    def flaky(**kw):
        if broken:
            raise RuntimeError("view build failed")
        return original(**kw)

    isaac._isaac.RigidContactView = flaky
    isaac._reset_world(user=True)  # the failing hook is isolated; the reset runs
    assert len(isaac.views) == 1  # nothing new was built
    # the old view was re-initialized on its own, with no half-applied update
    assert isaac.views[0].inits == 2
    assert isaac._scale_platforms["scale"][1] is isaac.views[0]
    broken = False
    isaac._reset_world(user=True)  # the next user reset retries and succeeds
    assert len(isaac.views) == 2
    assert isaac._scale_platforms["scale"][1] is isaac.views[1]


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
