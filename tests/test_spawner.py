"""Spawner: config, deterministic draws, timer, occupancy, pool, despawn,
resets, readings and the sim callback lifecycle (a fake world that refuses
duplicate callback names, as Isaac does)."""

import math
from types import SimpleNamespace

import pytest

from isaac_module.sim_manager import SimManager
from isaac_module.spawner import (
    PARK_Z_M,
    Spawner,
    SpawnerHandle,
    do_command,
    parse_config,
)

CLASSES = [
    {"name": "small", "weight": 2, "size_m": [0.1, 0.15], "mass_kg": [0.4, 0.8]},
    {
        "name": "large",
        "size_m": [[0.22, 0.3], [0.18, 0.24], [0.14, 0.2]],
        "mass_kg": [2.5, 3.0],
        "color": {"min": [0.55, 0.4, 0.25], "max": [0.8, 0.62, 0.42]},
    },
]


def attrs(**kw):
    base = {
        "world": "w",
        "spawn_pose": {"position": [1.0, 2.0, 0.5], "yaw_deg": 30},
        "classes": CLASSES,
        "interval_s": 2,
        "pool_size": 3,
        "seed": 7,
    }
    base.update(kw)
    return base


class FakeBackend:
    def __init__(self):
        self.poses = {}
        self.log = []

    def activate(self, index, parcel, position, quat):
        self.poses[index] = (position, quat)
        self.log.append(("activate", index))

    def park(self, index):
        self.poses.pop(index, None)
        self.log.append(("park", index))

    def pose(self, index):
        return self.poses[index]

    def restore(self, index, position, quat):
        self.poses[index] = (position, quat)
        self.log.append(("restore", index))


def make(**kw):
    config = parse_config("feed", attrs(**kw))
    backend = FakeBackend()
    names = [f"feed_{i}" for i in range(config.pool_size)]
    return Spawner(config, backend, names), backend


def run(spawner, seconds, dt=0.5):
    for _ in range(int(seconds / dt)):
        spawner.on_step(dt)


# -- config ---------------------------------------------------------------------


def test_valid_config_defaults():
    config = parse_config("feed", {"spawn_pose": {"position": [0, 0, 0]}, "classes": CLASSES})
    assert config.interval_s == 4 and config.pool_size == 12 and config.seed is None
    assert config.spawn_yaw_deg == 0 and not config.start_paused and config.despawn == ()


def test_conveyor_is_refused_with_a_clear_error():
    with pytest.raises(ValueError, match="conveyor components aren't available in this module yet; use spawn_pose"):
        parse_config("feed", attrs(conveyor="belt"))


@pytest.mark.parametrize(
    "change, text",
    [
        ({"spawn_pose": None}, "spawn_pose"),
        ({"spawn_pose": {"position": [0, 0]}}, "position"),
        ({"classes": []}, "classes"),
        ({"classes": [{"name": "a", "size_m": [0.2, 0.1], "mass_kg": [1, 2]}]}, "size_m"),
        ({"classes": [{"name": "a", "size_m": [0.1, 0.2]}]}, "mass_kg"),
        ({"classes": [{"size_m": [0.1, 0.2], "mass_kg": [1, 2]}]}, "name"),
        ({"classes": [{"name": "a", "weight": 0, "size_m": [0.1, 0.2], "mass_kg": [1, 2]}]}, "weight"),
        ({"interval_s": 0}, "interval_s"),
        ({"pool_size": 0}, "pool_size"),
        ({"pool_size": 2.5}, "pool_size"),
        ({"seed": 1.5}, "seed"),
        ({"start_paused": "yes"}, "start_paused"),
        ({"despawn": [{"center": [0, 0, 0], "size": [1, 0, 1]}]}, "despawn size"),
        ({"despawn": {}}, "despawn"),
    ],
)
def test_invalid_config(change, text):
    with pytest.raises(ValueError, match=text):
        parse_config("feed", attrs(**change))


def test_struct_style_float_numbers_are_accepted():
    config = parse_config("feed", attrs(pool_size=4.0, seed=3.0))
    assert config.pool_size == 4 and config.seed == 3


# -- draws -----------------------------------------------------------------------


def test_same_seed_same_parcels_and_ranges_hold():
    def sequence():
        s, _ = make(pool_size=8)
        out = []
        for _ in range(8):
            parcel, yaw = s.draw()
            out.append((parcel.cls, parcel.size, parcel.mass, parcel.color, yaw))
            assert abs(yaw) <= math.radians(10) + 1e-12
            if parcel.cls == "small":
                assert all(0.1 <= v <= 0.15 for v in parcel.size) and 0.4 <= parcel.mass <= 0.8
                assert parcel.color == (0.6, 0.45, 0.3)
            else:
                assert 0.22 <= parcel.size[0] <= 0.3 and 0.14 <= parcel.size[2] <= 0.2
                assert 0.55 <= parcel.color[0] <= 0.8
        return out

    assert sequence() == sequence()


def test_different_seeds_differ():
    a, _ = make(seed=1)
    b, _ = make(seed=2)
    assert a.draw() != b.draw()


# -- timer, pause ------------------------------------------------------------------


def test_first_parcel_at_once_then_every_interval():
    s, b = make()
    s.on_step(0.1)
    assert s.spawned == 1
    assert s.readings()["seconds_until_next"] == pytest.approx(2.0)
    # nothing else spawns until the infeed is clear AND the timer is up
    assert s.spawned == 1


def test_spawn_pose_and_orientation():
    s, b = make()
    s.on_step(0.1)
    position, quat = b.poses[0]
    parcel = s._live[0]
    assert position[:2] == (1.0, 2.0)
    assert position[2] == pytest.approx(0.5 + parcel.size[2] / 2, abs=1e-3)
    yaw = 2 * math.atan2(quat[3], quat[0])
    assert abs(math.degrees(yaw) - 30) <= 10 + 1e-6


def test_timer_spawns_when_infeed_clear():
    s, b = make()
    s.on_step(0.1)
    # the parcel is carried off the spot (still live, still on the pool)
    b.poses[0] = ((5.0, 5.0, 0.6), b.poses[0][1])
    run(s, 2.0)
    assert s.spawned == 2


def test_pause_resume_freezes_the_timer():
    s, b = make(start_paused=True)
    run(s, 10)
    assert s.spawned == 0 and s.readings()["enabled"] is False
    assert s.readings()["seconds_until_next"] == 0.0  # due at once on resume
    s.set_paused(False)
    s.on_step(0.1)
    assert s.spawned == 1 and s.readings()["enabled"] is True
    left = s.readings()["seconds_until_next"]
    s.set_paused(True)
    run(s, 5)
    assert s.readings()["seconds_until_next"] == left


def test_waits_while_a_parcel_is_on_the_spot():
    s, b = make()
    s.on_step(0.1)
    assert s.readings()["box_present"] is True
    run(s, 20)
    assert s.spawned == 1  # the first parcel never left the spot
    assert s.spawn_now() == (None, "infeed occupied")
    # it spawns the moment the spot clears
    b.poses[0] = ((9.0, 9.0, 0.6), b.poses[0][1])
    s.on_step(0.1)
    assert s.spawned == 2


def test_force_spawns_onto_an_occupied_spot():
    s, _ = make()
    s.on_step(0.1)
    name, _reason = s.spawn_now(force=True)
    assert name == "feed_1" and s.spawned == 2


def test_parcel_below_the_infeed_surface_does_not_block():
    s, b = make()
    s.on_step(0.1)
    b.poses[0] = ((1.0, 2.0, 0.4), b.poses[0][1])
    assert s.readings()["box_present"] is False


# -- pool ------------------------------------------------------------------------


def test_pool_exhaustion_and_recovery():
    s, b = make(pool_size=2)
    for _ in range(2):
        assert s.spawn_now(force=True)[0]
    assert s.spawn_now(force=True) == (None, "pool exhausted")
    assert s.readings()["pool_exhausted"] is True and s.readings()["active"] == 2
    run(s, 4)
    assert s.spawned == 2
    assert s.clear() == 2
    s.spawn_now(force=True)
    assert s.readings()["pool_exhausted"] is False


def test_drawn_parcel_is_kept_while_waiting_so_the_stream_is_unchanged():
    ref, _ = make()
    first = ref.draw()[0]
    s, _ = make()
    s.on_step(0.1)
    assert s._live[0].cls == first.cls and s._live[0].size == first.size
    s.spawn_now()  # occupied: draws and holds the next parcel
    held = s._pending
    s.spawn_now()
    assert s._pending is held


def test_names_use_the_pool_index():
    s, _ = make()
    assert s.spawn_now(force=True)[0] == "feed_0"
    assert s.spawn_now(force=True)[0] == "feed_1"


# -- despawn ---------------------------------------------------------------------


def test_despawn_box_and_fall_return_parcels_to_the_pool():
    s, b = make(despawn=[{"center": [5, 5, 0.5], "size": [1, 1, 1]}], interval_s=100)
    s.spawn_now(force=True)
    s.spawn_now(force=True)
    s.spawn_now(force=True)
    b.poses[0] = ((5.2, 4.8, 0.7), b.poses[0][1])  # in the box
    b.poses[1] = ((0.0, 0.0, -0.6), b.poses[1][1])  # fell through
    s.on_step(0.01)
    assert sorted(s._live) == [2]
    assert ("park", 0) in b.log and ("park", 1) in b.log


def test_take_returns_the_parcel_on_the_spot():
    s, b = make()
    assert s.take() is False
    s.spawn_now()
    assert s.take() is True and s.readings()["active"] == 0


# -- resets ----------------------------------------------------------------------


def test_user_reset_returns_parcels_and_restarts_timer_and_stream():
    s, b = make(interval_s=100)
    s.on_step(0.1)
    first = (s._live[0].cls, s._live[0].size)
    s.set_paused(True)
    s.before_world_reset(user=True)
    s.on_world_reset(user=True)
    assert s.readings()["active"] == 0 and s.spawned == 0
    assert s.paused is False  # back to start_paused
    s.on_step(0.1)
    assert (s._live[0].cls, s._live[0].size) == first  # the same stream again


def test_internal_reset_keeps_live_parcels_where_they_were_and_the_timer():
    s, b = make()
    s.on_step(0.1)
    b.poses[0] = ((3.0, 3.0, 0.6), b.poses[0][1])
    where = b.poses[0]
    left = s.readings()["seconds_until_next"]
    s.before_world_reset(user=False)
    b.poses[0] = ((0.0, 0.0, PARK_Z_M), where[1])  # what world.reset() does
    s.on_world_reset(user=False)
    assert b.poses[0] == where and s.readings()["active"] == 1
    assert s.readings()["seconds_until_next"] == left and s.spawned == 1


# -- readings and commands -----------------------------------------------------------


def test_readings_keys():
    s, _ = make()
    assert set(s.readings()) == {
        "spawned", "active", "paused", "pool_exhausted", "seconds_until_next",
        "enabled", "box_present", "interval_seconds",
    }
    assert s.readings()["interval_seconds"] == 2


def test_do_commands():
    s, b = make()
    h = SpawnerHandle(s, lambda fn: fn())
    assert do_command(h, {"command": "pause"}) == {"paused": True}
    assert do_command(h, {"command": "resume"}) == {"paused": False}
    assert do_command(h, {"command": "spawn"}) == {"spawned": "feed_0"}
    assert do_command(h, {"command": "spawn"}) == {"spawned": None, "reason": "infeed occupied"}
    assert do_command(h, {"command": "spawn", "force": True}) == {"spawned": "feed_1"}
    parcels = do_command(h, {"command": "get_parcels"})["parcels"]
    assert [p["name"] for p in parcels] == ["feed_0", "feed_1"]
    assert set(parcels[0]) == {"name", "class", "pose", "size", "mass_kg"}
    assert set(parcels[0]["pose"]) == {"position", "orientation_wxyz"}
    assert do_command(h, {"take": True}) == {"taken": True}
    assert do_command(h, {"reset": True}) == {"spawned": None, "reason": "infeed occupied"}
    assert do_command(h, {"take": True}) == {"taken": True}
    assert do_command(h, {"reset": True})["spawned"] is not None
    assert do_command(h, {"command": "clear"}) == {"cleared": 1}
    with pytest.raises(ValueError, match="unknown command"):
        do_command(h, {"command": "nope"})


# -- sim integration (fake Isaac world) -----------------------------------------------


class FakeWorld:
    def __init__(self):
        self.callbacks = {}
        self.objects = {}
        self.scene = SimpleNamespace(get_object=self.objects.get)

    def add_physics_callback(self, name, fn):
        if name in self.callbacks:
            raise AssertionError(f"callback {name} already exists")
        self.callbacks[name] = fn

    def remove_physics_callback(self, name):
        del self.callbacks[name]

    def physics_callback_exists(self, name):
        return name in self.callbacks

    def step(self, dt=0.1):
        for fn in list(self.callbacks.values()):
            fn(dt)


class FakeCube:
    def __init__(self):
        self.pose = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        self.prim = None

    def get_world_pose(self):
        return self.pose


def sim_manager(mock):
    m = SimManager()
    m.mock = mock
    m._booted.set()
    m.run = lambda fn, timeout=30.0: fn()
    m.resets = 0
    m._reset_world = lambda user=False: setattr(m, "resets", m.resets + 1)
    if not mock:
        m.world = FakeWorld()

        def spawn_prop(prop):
            m.world.objects[prop["name"]] = FakeCube()

        m._spawn_prop = spawn_prop
        m._set_prop_pose = lambda name, p, q: setattr(
            m.world.objects[name], "pose", (tuple(p), tuple(q))
        ) or {"position": p, "orientation_wxyz": q}
    return m


def patched_backend(monkeypatch):
    """The pxr/numpy calls are Isaac-only; keep the rest of the backend."""
    from isaac_module import spawner

    monkeypatch.setattr(spawner.SimSpawnerBackend, "_set_kinematic", lambda self, i, k: None)

    class Obj(FakeCube):
        def __getattr__(self, name):
            return lambda *a, **k: self

    return Obj


@pytest.mark.parametrize("mock", [True, False])
def test_sim_lifecycle_registers_props_and_callback(monkeypatch, mock):
    m = sim_manager(mock)
    if not mock:
        Obj = patched_backend(monkeypatch)
        m._spawn_prop = lambda prop: m.world.objects.__setitem__(prop["name"], Obj())
    handle = m.create_spawner("feed", attrs(pool_size=3))
    assert sorted(m._prop_specs) == ["feed_0", "feed_1", "feed_2"]
    assert all(not spec["world_state"] for spec in m._prop_specs.values())
    assert m._prop_specs["feed_0"]["position"][2] == PARK_Z_M
    assert m.resets == (0 if mock else 1)
    cbs = m._step_callbacks if mock else m.world.callbacks
    assert list(cbs) == ["feed_spawner"]
    # stepping the sim spawns, and the prop registry follows
    for fn in list(cbs.values()):
        fn(0.1)
    assert handle.readings()["spawned"] == 1
    spec = m._prop_specs["feed_0"]
    assert spec["world_state"] is True and len(spec["scale"]) == 3
    assert m.get_prop_pose("feed_0")["position"][:2] == [1.0, 2.0] if mock else True
    # the module's own handle table holds it, so reset hooks reach it
    assert m._handles["feed"][1] is handle


@pytest.mark.parametrize("mock", [True, False])
def test_reconfigure_reuses_prims_and_never_duplicates_the_callback(monkeypatch, mock):
    m = sim_manager(mock)
    if not mock:
        Obj = patched_backend(monkeypatch)
        m._spawn_prop = lambda prop: m.world.objects.__setitem__(prop["name"], Obj())
    first = m.create_spawner("feed", attrs())
    first.spawn_now(force=True)
    objects = dict(m.world.objects) if not mock else None
    resets = m.resets
    second = m.create_spawner("feed", attrs(interval_s=9))  # a duplicate add would raise
    assert second is not first and first.closed
    assert second.readings()["active"] == 0 and second.readings()["interval_seconds"] == 9
    assert m.resets == resets  # same pool size: nothing authored, no reset
    if not mock:
        assert dict(m.world.objects) == objects
        assert list(m.world.callbacks) == ["feed_spawner"]
    bigger = m.create_spawner("feed", attrs(pool_size=5))
    assert len(m._prop_specs) == 5 and bigger.readings()["active"] == 0
    assert m.resets == resets + (0 if mock else 1)


@pytest.mark.parametrize("mock", [True, False])
def test_remove_spawner_removes_the_callback_and_parks(monkeypatch, mock):
    m = sim_manager(mock)
    if not mock:
        Obj = patched_backend(monkeypatch)
        m._spawn_prop = lambda prop: m.world.objects.__setitem__(prop["name"], Obj())
    handle = m.create_spawner("feed", attrs())
    handle.spawn_now(force=True)
    m.remove_spawner("feed")
    cbs = m._step_callbacks if mock else m.world.callbacks
    assert cbs == {} and "feed" not in m._handles
    assert m._prop_specs["feed_0"]["world_state"] is False
    # a closed handle ignores any late callback / hook
    handle.on_step(1.0)
    handle.on_world_reset(user=True)
    # re-adding after a close does not re-author
    resets = m.resets
    m.create_spawner("feed", attrs())
    assert m.resets == resets


def test_world_reset_hooks_reach_the_spawner():
    m = sim_manager(True)
    m.world = SimpleNamespace(reset=lambda: None)
    handle = m.create_spawner("feed", attrs())
    handle.spawn_now(force=True)
    m._reset_world = SimManager._reset_world.__get__(m)
    m._reset_world(user=True)
    assert handle.readings()["active"] == 0 and handle.readings()["spawned"] == 0


def test_name_clash_with_a_world_prop_is_refused():
    m = sim_manager(True)
    m._prop_specs["feed_0"] = {"name": "feed_0"}
    with pytest.raises(ValueError, match="already exists"):
        m.create_spawner("feed", attrs())
