"""Spawner: config, deterministic draws, timer, occupancy, pool, despawn,
resets, readings and the sim callback lifecycle (a fake world that refuses
duplicate callback names, as Isaac does)."""

import math
from types import SimpleNamespace

import pytest

from isaac_module.sim_manager import SimManager
from isaac_module.spawner import (
    MAX_CONSECUTIVE_FAILURES,
    PARK_X_M,
    PARK_Z_M,
    ParkLayout,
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
        self.authored = []
        self.shelves = []
        self.orphans = []
        self.fail_pose = False

    def author_shelf(self, center, size):
        self.shelves.append((center, size))

    def author_orphan(self, index, position_xy, floor):
        self.orphans.append((index, position_xy, floor))

    def author(self, index, parcel, position):
        self.authored.append((index, parcel, position))

    def activate(self, index, parcel, position, quat):
        self.poses[index] = (position, quat)
        self.log.append(("activate", index))

    def park(self, index):
        self.poses.pop(index, None)
        self.log.append(("park", index))

    def pose(self, index):
        if self.fail_pose:
            raise RuntimeError("Failed to get rigid body transforms")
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
        for parcel in s.slots:
            out.append((parcel.cls, parcel.size, parcel.mass, parcel.color))
            if parcel.cls == "small":
                assert all(0.1 <= v <= 0.15 for v in parcel.size) and 0.4 <= parcel.mass <= 0.8
                assert parcel.color == (0.6, 0.45, 0.3)
            else:
                assert 0.22 <= parcel.size[0] <= 0.3 and 0.14 <= parcel.size[2] <= 0.2
                assert 0.55 <= parcel.color[0] <= 0.8
        for _ in range(8):
            s.spawn_now(force=True)
        order = list(s._order)
        yaws = [s.draw_yaw() for _ in range(3)]
        assert all(abs(y) <= math.radians(10) + 1e-12 for y in yaws)
        return out, order, yaws

    assert sequence() == sequence()


def test_slots_are_drawn_once_and_a_spawn_takes_the_next_free_slot_in_seeded_order():
    s, b = make(pool_size=4, interval_s=100)
    assert len(s.slots) == 4 and sorted(s._order) == [0, 1, 2, 3]
    assert [a[0] for a in b.authored] == [0, 1, 2, 3] and b.shelves
    sizes = [p.size for p in s.slots]
    names = [s.spawn_now(force=True)[0] for _ in range(4)]
    assert names == [f"feed_{i}" for i in s._order]
    assert [p.size for p in s.slots] == sizes  # sizes are fixed between user resets
    assert len(b.authored) == 4  # no authoring while spawning
    # a freed slot is reused in order, with its own fixed parcel
    s.take()
    s.clear()
    assert s.spawn_now(force=True)[0] == f"feed_{s._order[0]}"
    assert len(b.authored) == 4


def test_parked_grid_never_touches_and_sits_on_the_shelf():
    s, b = make(pool_size=7)
    spots = [(a[2], a[1]) for a in b.authored]
    for (p, parcel) in spots:
        assert p[2] == pytest.approx(PARK_Z_M + parcel.size[2] / 2, abs=1e-3)
        assert p[0] >= PARK_X_M
    biggest = max(hi for c in s.config.classes for _, hi in c.size)
    for i, (p, _) in enumerate(spots):
        for q, _ in spots[i + 1:]:
            assert max(abs(p[0] - q[0]), abs(p[1] - q[1])) >= biggest + 0.05
    (center, size), = b.shelves
    assert center[2] + size[2] / 2 == pytest.approx(PARK_Z_M)
    for (p, parcel) in spots:
        assert abs(p[0] - center[0]) + parcel.size[0] / 2 <= size[0] / 2
        assert abs(p[1] - center[1]) + parcel.size[1] / 2 <= size[1] / 2


def test_ground_parking_rests_on_the_ground_without_a_shelf():
    config = parse_config("feed", attrs(pool_size=5))
    b = FakeBackend()
    Spawner(config, b, [f"feed_{i}" for i in range(5)], ground=True)
    assert b.shelves == []
    for _, parcel, p in b.authored:
        assert p[2] == pytest.approx(parcel.size[2] / 2, abs=1e-3) and p[0] >= PARK_X_M


def test_lanes_keep_two_spawners_apart_and_orphans_get_their_own_cells():
    config = parse_config("feed", attrs(pool_size=2))
    a, b = FakeBackend(), FakeBackend()
    names = ["feed_0", "feed_1"]
    Spawner(config, a, names, lane=0)
    Spawner(config, b, names, lane=1)
    assert {p[1] for _, _, p in a.authored}.isdisjoint({p[1] for _, _, p in b.authored})
    c = FakeBackend()
    s = Spawner(config, c, names, shelf_slots=6)
    cells = [pos[:2] for _, _, pos in c.authored] + [xy for _, xy, _ in c.orphans]
    assert [i for i, _, _ in c.orphans] == [2, 3, 4, 5] and len(set(cells)) == 6
    assert s.layout.floor == PARK_Z_M


def test_cursor_cycles_through_every_slot_for_one_at_a_time_flows():
    s, b = make(pool_size=3, interval_s=100)
    names = []
    for _ in range(6):
        names.append(s.spawn_now(force=True)[0])
        s.clear()
    assert names == [f"feed_{i}" for i in s._order] * 2


def test_pose_read_failure_in_a_reset_keeps_the_parcel():
    s, b = make(interval_s=100)
    s.on_step(0.1)
    s.on_step(0.1)
    where = b.poses[0]
    b.fail_pose = True  # another component's authoring invalidated the views
    s.before_world_reset(user=False)
    b.poses[0] = ((50.0, 0.0, 0.1), where[1])  # world.reset() parks it
    b.fail_pose = False
    s.on_world_reset(user=False)
    assert b.poses[0] == where
    b.poses[0] = ((50.0, 0.0, -60.0), where[1])  # stale default pose right after
    s.on_step(0.1)  # grace: not despawned
    assert s.readings()["active"] == 1 and s.spawned == 1


def test_step_pose_failure_skips_the_step_and_logs_once():
    s, b = make(interval_s=1)
    s.on_step(0.1)
    s.on_step(0.1)
    b.fail_pose = True
    left = s.readings()["seconds_until_next"]
    for _ in range(5):
        s.on_step(1.0)
    assert s.readings()["seconds_until_next"] == left and s.readings()["active"] == 1
    assert s.parcels()  # readings fall back to the cached pose


def test_step_during_an_internal_reset_does_not_despawn_or_forget_poses():
    s, b = make(interval_s=100)
    s.on_step(0.1)
    s._grace = 0
    where = ((3.0, 3.0, 0.6), b.poses[0][1])
    b.poses[0] = where
    s.on_step(0.1)
    s.before_world_reset(user=False)
    b.poses[0] = ((50.0, 0.0, PARK_Z_M), where[1])  # world.reset() parks it, then a step runs
    s.on_step(0.1)
    assert list(s._live) == [0] and s._last[0] == where  # not despawned, pose kept
    s.on_world_reset(user=False)
    assert b.poses[0] == where and s._last[0] == where


def test_restore_updates_the_last_pose():
    s, b = make(interval_s=100)
    s.on_step(0.1)
    where = ((3.0, 3.0, 0.6), b.poses[0][1])
    b.poses[0] = where
    s.on_step(0.1)
    s.before_world_reset(user=False)
    b.poses[0] = ((50.0, 0.0, PARK_Z_M), where[1])  # world.reset() parks it
    s.parcels()  # a read mid-reset caches the parked pose
    assert s._last[0] != where
    s.on_world_reset(user=False)
    assert b.poses[0] == where and s._last[0] == where  # a later failed read falls back to it


def test_persistent_pose_failure_raises_in_readings_and_recovers():
    s, b = make(interval_s=100)
    s.on_step(0.1)
    b.fail_pose = True
    for _ in range(MAX_CONSECUTIVE_FAILURES - 1):
        s.on_step(0.1)
    s.readings()  # still tolerated
    s.on_step(0.1)
    with pytest.raises(RuntimeError, match="pose read failed"):
        s.readings()
    b.fail_pose = False
    s.on_step(0.1)
    assert s.readings()["active"] == 1
    assert s._warned is False and s._failures == 0


def test_pose_failure_warns_again_after_recovering(caplog):
    s, b = make(interval_s=100)
    s.on_step(0.1)
    with caplog.at_level("WARNING"):
        for fail in (True, True, False, True):
            b.fail_pose = fail
            s.on_step(0.1)
    assert caplog.text.count("pose read failed") == 2


def test_different_seeds_differ():
    a, _ = make(seed=1)
    b, _ = make(seed=2)
    assert a.slots != b.slots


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
    assert name == f"feed_{s._order[1]}" and s.spawned == 2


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
    s, _ = make()
    s.on_step(0.1)
    s.spawn_now()  # occupied: chooses and holds the next slot
    held = s._pending
    s.spawn_now()
    assert s._pending is held


def test_names_use_the_pool_index():
    s, _ = make()
    assert s.spawn_now(force=True)[0] == f"feed_{s._order[0]}"
    assert s.spawn_now(force=True)[0] == f"feed_{s._order[1]}"


# -- despawn ---------------------------------------------------------------------


def test_despawn_box_and_fall_return_parcels_to_the_pool():
    s, b = make(despawn=[{"center": [5, 5, 0.5], "size": [1, 1, 1]}], interval_s=100)
    s._grace = 0  # the steps after a reset skip the despawn check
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
    first, second = (f"feed_{i}" for i in s._order[:2])
    assert do_command(h, {"command": "spawn"}) == {"spawned": first}
    assert do_command(h, {"command": "spawn"}) == {"spawned": None, "reason": "infeed occupied"}
    assert do_command(h, {"command": "spawn", "force": True}) == {"spawned": second}
    parcels = do_command(h, {"command": "get_parcels"})["parcels"]
    assert [p["name"] for p in parcels] == sorted([first, second])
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
    """A scene object that records every USD edit (the physics-relevant
    ones invalidate Isaac's live tensor views)."""

    EDITS = frozenset({
        "set_local_scale", "set_mass", "set_default_state", "set_collision_enabled",
        "get_applied_visual_material", "get_applied_physics_material",
    })

    def __init__(self, edits):
        self.pose = ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))
        self.prim = None
        self.edits = edits

    def get_world_pose(self):
        return self.pose

    def __getattr__(self, name):
        if name not in self.EDITS:
            raise AttributeError(name)  # e.g. a kinematic toggle is not on the object at all

        def call(*a, **k):
            self.edits.append(name)
            return self

        return call

    def set_color(self, *a):  # the visual material's setter
        self.edits.append("set_color")

    def set_static_friction(self, *a):
        self.edits.append("set_static_friction")

    set_dynamic_friction = set_static_friction


def sim_manager(mock):
    m = SimManager()
    m.mock = mock
    m._booted.set()
    m.run = lambda fn, timeout=30.0: fn()
    m.resets = 0
    m.edits = []  # physics-relevant USD edits, in order
    m.spawned_specs = []
    m.edit_marks = []  # len(edits) at each world reset

    def reset(user=False):
        m.resets += 1
        m.edit_marks.append(len(m.edits))

    m._reset_world = reset
    if not mock:
        m.world = FakeWorld()

        def spawn_prop(prop):
            m.spawned_specs.append(prop)
            m.world.objects[prop["name"]] = FakeCube(m.edits)

        m._spawn_prop = spawn_prop
        m._set_prop_pose = lambda name, p, q: setattr(
            m.world.objects[name], "pose", (tuple(p), tuple(q))
        ) or {"position": p, "orientation_wxyz": q}
    return m


@pytest.mark.parametrize("mock", [True, False])
def test_sim_lifecycle_registers_props_and_callback(monkeypatch, mock):
    m = sim_manager(mock)
    handle = m.create_spawner("feed", attrs(pool_size=3))
    assert sorted(m._prop_specs) == ["feed_0", "feed_1", "feed_2", "feed_shelf"]
    assert all(not spec["world_state"] for spec in m._prop_specs.values())
    assert m._prop_specs["feed_shelf"]["fixed"] is True
    assert all(m._prop_specs[f"feed_{i}"]["position"][2] < PARK_Z_M + 0.2 for i in range(3))
    if not mock:  # each slot authored with its own drawn size, mass, friction
        pool = [p for p in m.spawned_specs if p["name"] != "feed_shelf"]
        assert [p["scale"] for p in pool] == [list(x.size) for x in handle.core.slots]
        assert [p["mass"] for p in pool] == [x.mass for x in handle.core.slots]
        assert all("static_friction" in p for p in pool)
    assert m.resets == (0 if mock else 1)
    cbs = m._step_callbacks if mock else m.world.callbacks
    assert list(cbs) == ["feed_spawner"]
    # stepping the sim spawns, and the prop registry follows
    for fn in list(cbs.values()):
        fn(0.1)
    assert handle.readings()["spawned"] == 1
    spec = m._prop_specs["feed_0"]
    assert spec["world_state"] is True and len(spec["scale"]) == 3
    assert m.edits == []  # spawning is a teleport, no USD edit
    assert m.get_prop_pose("feed_0")["position"][:2] == [1.0, 2.0] if mock else True
    # the module's own handle table holds it, so reset hooks reach it
    assert m._handles["feed"][1] is handle


@pytest.mark.parametrize("mock", [True, False])
def test_reconfigure_reuses_prims_and_never_duplicates_the_callback(monkeypatch, mock):
    m = sim_manager(mock)
    first = m.create_spawner("feed", attrs())
    first.spawn_now(force=True)
    objects = dict(m.world.objects) if not mock else None
    resets = m.resets
    second = m.create_spawner("feed", attrs(interval_s=9))  # a duplicate add would raise
    assert second is not first and first.closed
    assert second.readings()["active"] == 0 and second.readings()["interval_seconds"] == 9
    assert m.resets == resets  # same draws: nothing re-authored, no reset
    assert m.edits == []
    if not mock:
        assert dict(m.world.objects) == objects
        assert list(m.world.callbacks) == ["feed_spawner"]
    bigger = m.create_spawner("feed", attrs(pool_size=5))
    assert len(m._prop_specs) == 6 and bigger.readings()["active"] == 0
    assert m.resets == resets + (0 if mock else 1)


@pytest.mark.parametrize("mock", [True, False])
def test_remove_spawner_removes_the_callback_and_parks(monkeypatch, mock):
    m = sim_manager(mock)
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
    assert m.resets == resets and m.edits == []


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


@pytest.mark.parametrize("mock", [True, False])
def test_no_physics_usd_edits_outside_a_world_reset(mock):
    """Edits (scale, mass, friction, colour, default state) happen at creation
    and in before_world_reset(user=True); spawn, despawn, take, clear, pause
    and an internal reset only teleport."""
    m = sim_manager(mock)
    m.world = m.world if not mock else SimpleNamespace(reset=lambda: None)
    handle = m.create_spawner("feed", attrs(interval_s=1, despawn=[{"center": [5, 5, 0.5], "size": [1, 1, 1]}]))
    creation = len(m.edits)
    cbs = m._step_callbacks if mock else m.world.callbacks
    for _ in range(40):
        for fn in list(cbs.values()):
            fn(0.25)
        for i in list(handle.core._live):
            if not mock:
                m.world.objects[f"feed_{i}"].pose = ((5.0, 5.0, 0.5), (1.0, 0, 0, 0))
            else:
                m._mock_prop_poses[f"feed_{i}"]["position"] = (5.0, 5.0, 0.5)
    assert handle.readings()["spawned"] > 3
    handle.spawn_now(force=True)
    handle.take()
    handle.set_paused(True)
    handle.clear()
    handle.core.before_world_reset(user=False)
    handle.core.on_world_reset(user=False)
    assert len(m.edits) == creation  # nothing edited since creation
    if not mock:
        # a user reset re-authors the slots inside before_world_reset, ahead of
        # the world.reset() that rebuilds the physics views
        handle.core._seed += 1
        seen = []
        m._guarded_reset(True, lambda: seen.append(len(m.edits)))
        assert seen[0] > creation and len(m.edits) == seen[0]
        assert {"set_local_scale", "set_mass", "set_default_state"} <= set(m.edits)


def test_user_reset_redraws_nothing_new_for_the_same_seed_and_is_deterministic():
    s, b = make()
    first = [(p.cls, p.size) for p in s.slots]
    order = list(s._order)
    s.spawn_now(force=True)
    s.before_world_reset(user=True)
    s.on_world_reset(user=True)
    assert [(p.cls, p.size) for p in s.slots] == first and s._order == order
    assert len(b.authored) == 6  # authored again, inside the reset
    assert s.readings()["active"] == 0


def test_grace_steps_skip_despawn_then_it_applies():
    s, b = make(interval_s=100)
    s.on_step(0.1)
    (i,) = s._live
    b.poses[i] = ((0.0, 0.0, -1.0), b.poses[i][1])
    s.on_step(0.1)
    assert s.readings()["active"] == 1
    s.on_step(0.1)
    assert s.readings()["active"] == 0 and s.spawned == 1


def test_pool_exhausted_is_recomputed_each_step():
    s, b = make(pool_size=1, interval_s=1)
    s._grace = 0
    s.on_step(0.1)
    s.on_step(0.1)
    assert s.pool_exhausted is True
    s.take()
    s.on_step(0.1)
    assert s.pool_exhausted is False


def test_unseeded_spawner_keeps_its_stream_across_reconfigures_and_colour_is_visual():
    m = sim_manager(False)
    a = attrs(seed=None)
    del a["seed"]
    first = m.create_spawner("feed", a)
    sizes = [p.size for p in first.core.slots]
    resets = m.resets
    second = m.create_spawner("feed", dict(a, interval_s=9))
    assert [p.size for p in second.core.slots] == sizes and m.resets == resets
    c = [dict(CLASSES[0], color=[0.1, 0.2, 0.3]), CLASSES[1]]
    third = m.create_spawner("feed", dict(a, classes=c))
    assert [p.size for p in third.core.slots] == sizes
    assert m.resets == resets  # colour only: applied without a world reset
    assert m._prop_specs["feed_0"]["color"] != list(CLASSES[0].get("color", []))


def test_two_spawners_get_separate_lanes_and_a_shrunk_pool_parks_orphans():
    m = sim_manager(True)
    m.create_spawner("a", attrs(pool_size=4))
    m.create_spawner("b", attrs(pool_size=2))
    ya = {m._prop_specs[f"a_{i}"]["position"][1] for i in range(4)}
    yb = {m._prop_specs[f"b_{i}"]["position"][1] for i in range(2)}
    assert ya.isdisjoint(yb)
    m.create_spawner("a", attrs(pool_size=2))
    cells = [tuple(m._prop_specs[f"a_{i}"]["position"][:2]) for i in range(4)]
    assert len(set(cells)) == 4 and all(not m._prop_specs[f"a_{i}"]["world_state"] for i in range(4))


# -- review fixes: reconfigure failure, user-reset gating, despawn box ---------------


def test_failed_reconfigure_keeps_the_running_spawner():
    m = sim_manager(True)
    old = m.create_spawner("feed", attrs(pool_size=3))
    old.spawn_now(force=True)
    m._prop_specs["feed_4"] = {"name": "feed_4"}  # a world prop in the way of a bigger pool
    with pytest.raises(ValueError, match="feed_4"):
        m.create_spawner("feed", attrs(pool_size=5))
    assert m._handles["feed"][1] is old and not old.closed
    assert list(m._step_callbacks) == ["feed_spawner"]
    assert old.readings()["active"] == 1  # still live, not parked
    old.on_step(0.1)  # and still stepping


def test_create_spawner_refuses_a_foreign_handle_of_the_same_name():
    m = sim_manager(True)
    closed = []
    foreign = SimpleNamespace(close=lambda: closed.append(True))
    m._handles["feed"] = ({}, foreign)
    with pytest.raises(TypeError, match="not a spawner"):
        m.create_spawner("feed", attrs())
    assert closed == [] and m._handles["feed"][1] is foreign and m._step_callbacks == {}


def _record_pose(handle, name):
    """What the last physics step would have remembered for a parcel."""
    (i,) = [i for i in handle.core._live if f"{handle.core.config.name}_{i}" == name]
    handle.core._last[i] = (handle.core.backend.pose(i)[0], (1.0, 0.0, 0.0, 0.0))


@pytest.mark.parametrize("user", [True, False])
def test_failed_world_reset_does_not_stop_the_spawner(user, caplog):
    m = sim_manager(True)

    def boom():
        raise RuntimeError("physics view invalid")

    m.world = SimpleNamespace(reset=boom)
    handle = m.create_spawner("feed", attrs(interval_s=1))
    name, _ = handle.spawn_now(force=True)
    m._mock_prop_poses[name]["position"] = (3.0, 3.0, 0.5)  # off the infeed
    _record_pose(handle, name)
    m._reset_world = SimManager._reset_world.__get__(m)
    with pytest.raises(RuntimeError, match="physics view invalid"):
        m._reset_world(user=user)
    assert not m._in_reset
    cb = m._step_callbacks["feed_spawner"]
    before = handle.readings()["spawned"]
    for _ in range(20):
        cb(0.5)
    assert handle.readings()["spawned"] > before
    assert caplog.text.count("the world reset failed") == 1
    # and a live parcel carried into the floor is despawned again
    for i in list(handle.core._live):
        m._mock_prop_poses[f"feed_{i}"]["position"] = (0.0, 0.0, -5.0)
    for _ in range(4):
        cb(0.1)
    assert all(handle.core.backend.pose(i)[0][2] > -5.0 for i in handle.core._live)


def test_failed_internal_reset_that_parked_the_bodies_restores_the_live_parcels():
    m = sim_manager(True)
    handle = m.create_spawner("feed", attrs(interval_s=1, pool_size=1))
    name, _ = handle.spawn_now(force=True)
    m._mock_prop_poses[name]["position"] = (3.0, 3.0, 0.5)  # off the infeed
    _record_pose(handle, name)
    live_at = m._mock_prop_poses[name]["position"]

    def park_then_raise():
        # world.reset() put every body at its default (parked) pose, then raised
        m._mock_prop_poses[name]["position"] = tuple(m._prop_specs[name]["position"])
        raise RuntimeError("physics view invalid")

    m.world = SimpleNamespace(reset=park_then_raise)
    m._reset_world = SimManager._reset_world.__get__(m)
    with pytest.raises(RuntimeError, match="physics view invalid"):
        m._reset_world(user=False)
    cb = m._step_callbacks["feed_spawner"]
    for _ in range(2):
        cb(0.1)
    assert tuple(m._mock_prop_poses[name]["position"]) == pytest.approx(tuple(live_at))
    assert handle.readings()["active"] == 1
    # a live parcel in a one-slot pool: when it falls it is despawned and a new one spawns
    m._mock_prop_poses[name]["position"] = (3.0, 3.0, -5.0)
    spawned = handle.readings()["spawned"]
    for _ in range(20):
        cb(0.5)
    assert handle.readings()["spawned"] > spawned


def _failed_reset(m, name):
    """world.reset() parks the body, then raises; returns the step callback."""

    def park_then_raise():
        m._mock_prop_poses[name]["position"] = tuple(m._prop_specs[name]["position"])
        raise RuntimeError("physics view invalid")

    m.world = SimpleNamespace(reset=park_then_raise)
    m._reset_world = SimManager._reset_world.__get__(m)
    with pytest.raises(RuntimeError, match="physics view invalid"):
        m._reset_world(user=False)
    return m._step_callbacks["feed_spawner"]


def _live_parcel(m, handle, at=(3.0, 3.0, 0.5)):
    name, _ = handle.spawn_now(force=True)
    m._mock_prop_poses[name]["position"] = at
    _record_pose(handle, name)
    return name


def test_recovery_after_a_failed_reset_does_not_move_a_respawned_parcel():
    m = sim_manager(True)
    handle = m.create_spawner("feed", attrs(interval_s=100, pool_size=1, start_paused=True))
    name = _live_parcel(m, handle)
    cb = _failed_reset(m, name)
    handle.clear()
    handle.spawn_now(force=True)  # the new parcel is on the infeed
    fresh = tuple(m._mock_prop_poses[name]["position"])
    cb(0.1)
    cb(0.1)
    assert tuple(m._mock_prop_poses[name]["position"]) == pytest.approx(fresh)


def test_recovery_after_a_failed_reset_does_not_move_a_parcel_moved_since():
    m = sim_manager(True)
    handle = m.create_spawner("feed", attrs(interval_s=100, pool_size=1, start_paused=True))
    name = _live_parcel(m, handle)
    cb = _failed_reset(m, name)
    m._set_prop_pose(name, (1.0, 1.0, 0.7), (1.0, 0.0, 0.0, 0.0))  # a set_prop_pose command
    cb(0.1)
    cb(0.1)
    assert tuple(m._mock_prop_poses[name]["position"]) == pytest.approx((1.0, 1.0, 0.7))


def test_recovery_restore_that_raises_is_logged_retried_and_never_escapes(caplog):
    m = sim_manager(True)
    handle = m.create_spawner("feed", attrs(interval_s=100, pool_size=2, start_paused=True))
    a = _live_parcel(m, handle, (3.0, 3.0, 0.5))
    b = _live_parcel(m, handle, (4.0, 3.0, 0.5))
    live = {a: (3.0, 3.0, 0.5), b: (4.0, 3.0, 0.5)}
    m.world = SimpleNamespace(reset=lambda: None)
    m._reset_world = SimManager._reset_world.__get__(m)

    def park_then_raise():
        for n in live:
            m._mock_prop_poses[n]["position"] = tuple(m._prop_specs[n]["position"])
        raise RuntimeError("physics view invalid")

    m.world = SimpleNamespace(reset=park_then_raise)
    with pytest.raises(RuntimeError):
        m._reset_world(user=False)
    cb = m._step_callbacks["feed_spawner"]
    real = m._set_prop_pose
    calls = {"n": 0}

    def flaky(prop, position, quat):
        if prop == a and calls["n"] < 1:
            calls["n"] += 1
            raise RuntimeError("views invalid")
        return real(prop, position, quat)

    m._set_prop_pose = flaky
    with caplog.at_level("WARNING"):
        for _ in range(5):
            cb(0.1)  # must not raise
    texts = [r.getMessage() for r in caplog.records if r.name.endswith("spawner")]
    assert texts[0].endswith("the world reset failed; spawning resumes")
    assert sum("failed; spawning" in t for t in texts) == 1
    assert sum("raised" in t for t in texts) == 1
    assert tuple(m._mock_prop_poses[b]["position"]) == pytest.approx(live[b])
    assert tuple(m._mock_prop_poses[a]["position"]) == pytest.approx(live[a])  # retried


def test_recovery_gives_up_after_a_few_steps_when_restore_keeps_raising(caplog):
    m = sim_manager(True)
    handle = m.create_spawner("feed", attrs(interval_s=100, pool_size=1, start_paused=True))
    name = _live_parcel(m, handle)
    cb = _failed_reset(m, name)

    def always(prop, position, quat):
        raise RuntimeError("views invalid")

    m._set_prop_pose = always
    with caplog.at_level("WARNING"):
        for _ in range(4):  # three recovery steps, then a grace step
            cb(0.1)
    assert not handle.core._resetting and handle.core._saved is None
    assert any("gave up" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("user", [True, False])
def test_successful_reset_through_create_spawner_gates_steps_and_does_not_warn(user, caplog):
    m = sim_manager(True)
    handle = m.create_spawner("feed", attrs(interval_s=1, pool_size=3))
    name, _ = handle.spawn_now(force=True)
    m._mock_prop_poses[name]["position"] = (3.0, 3.0, 0.5)  # off the infeed
    cb = m._step_callbacks["feed_spawner"]
    seen = []
    _record_pose(handle, name)

    def reset():
        before = handle.readings()["spawned"]
        for _ in range(6):  # physics steps inside world.reset()
            cb(0.5)
        seen.append(handle.readings()["spawned"] - before)

    m.world = SimpleNamespace(reset=reset)
    m._reset_world = SimManager._reset_world.__get__(m)
    m._reset_world(user=user)
    assert seen == [0] and not m._in_reset
    assert handle.core._in_reset is not None and not handle.core._resetting
    spawned = handle.readings()["spawned"]
    for _ in range(6):
        cb(0.5)
    assert handle.readings()["spawned"] > spawned
    assert "the world reset failed" not in caplog.text


def test_step_during_a_user_reset_does_not_spawn_a_parcel_that_is_then_parked():
    s, b = make(interval_s=1)
    s.on_step(0.1)  # one live
    s.before_world_reset(user=True)
    assert s._next_s == 0.0  # restart() armed the timer
    spawned = s.spawned
    log = len(b.log)
    for _ in range(3):  # a physics step inside world.reset()
        s.on_step(0.1)
    assert s.spawned == spawned and len(b.log) == log and not s._live
    s.on_world_reset(user=True)
    s.on_step(0.1)  # the timer runs again afterwards
    assert s.readings()["active"] == 1


def test_despawn_box_containing_spawn_pose_is_refused():
    # spawn_pose is (1, 2, 0.5); parcels are 0.1 to 0.3 tall
    inside = {"center": [1.0, 2.0, 0.6], "size": [1.0, 1.0, 0.4]}
    with pytest.raises(ValueError, match="despawn box contains spawn_pose"):
        parse_config("feed", attrs(despawn=[inside]))
    below = {"center": [1.0, 2.0, 0.0], "size": [1.0, 1.0, 0.4]}  # tops out under the surface
    beside = {"center": [5.0, 2.0, 0.6], "size": [1.0, 1.0, 0.4]}
    assert len(parse_config("feed", attrs(despawn=[below, beside])).despawn) == 2


def test_despawn_box_check_includes_the_spawn_clearance():
    # the tallest class is 0.2 high: its centre is 0.5 + 0.1 + clearance
    just_above = {"center": [1.0, 2.0, 0.7], "size": [1.0, 1.0, 0.2 - 0.0002]}  # bottom 0.6001
    with pytest.raises(ValueError, match="despawn box contains spawn_pose"):
        parse_config("feed", attrs(despawn=[just_above]))
    clear = {"center": [1.0, 2.0, 0.7], "size": [1.0, 1.0, 0.2 - 0.002]}  # bottom 0.601
    assert len(parse_config("feed", attrs(despawn=[clear])).despawn) == 1


def test_despawn_box_check_has_no_clearance_at_the_low_end():
    # one 0.1 high class: the parcel spawns at 0.55 + clearance and settles to 0.55
    flat = [{"name": "flat", "size_m": [[0.2, 0.2], [0.2, 0.2], [0.1, 0.1]], "mass_kg": [1, 1]}]
    holds_settled = {"center": [1.0, 2.0, 0.5], "size": [1.0, 1.0, 0.1004]}  # top 0.5502
    with pytest.raises(ValueError, match="despawn box contains spawn_pose"):
        parse_config("feed", attrs(classes=flat, despawn=[holds_settled]))
    below = {"center": [1.0, 2.0, 0.5], "size": [1.0, 1.0, 0.0998]}  # top 0.5499
    assert len(parse_config("feed", attrs(classes=flat, despawn=[below])).despawn) == 1


def test_despawn_box_between_two_classes_centre_heights_is_accepted():
    classes = [
        {"name": "flat", "size_m": [[0.2, 0.2], [0.2, 0.2], [0.1, 0.1]], "mass_kg": [1, 1]},
        {"name": "tall", "size_m": [[0.2, 0.2], [0.2, 0.2], [0.5, 0.5]], "mass_kg": [1, 1]},
    ]
    # centres sit at 0.55 and 0.75: a thin box at 0.65 holds neither
    gap = {"center": [1.0, 2.0, 0.65], "size": [1.0, 1.0, 0.05]}
    config = parse_config("feed", attrs(classes=classes, despawn=[gap]))
    s = Spawner(config, FakeBackend(), [f"feed_{i}" for i in range(3)])
    for _ in range(12):
        s.on_step(1.0)
    assert s.readings()["active"] == s.readings()["spawned"] > 0
    on_flat = {"center": [1.0, 2.0, 0.55], "size": [1.0, 1.0, 0.05]}
    with pytest.raises(ValueError, match="despawn box contains spawn_pose"):
        parse_config("feed", attrs(classes=classes, despawn=[on_flat]))


def test_world_state_obstacles_show_live_parcels_only_at_their_drawn_size():
    m = sim_manager(True)
    handle = m.create_spawner("feed", attrs(pool_size=3))
    assert m.world_state_obstacles() == []  # parked parcels and the shelf stay out
    name, _ = handle.spawn_now()
    obstacles = m.world_state_obstacles()
    assert [o.name for o in obstacles] == [name]
    live = next(iter(handle.core._live.values()))
    assert tuple(obstacles[0].position[:2]) == pytest.approx((1.0, 2.0))
    assert obstacles[0].collider.kind == "box"
    assert tuple(obstacles[0].collider.dims_m) == pytest.approx(tuple(live.size))
    assert m._prop_specs[name]["scale"] == pytest.approx(list(live.size))
    handle.clear()
    assert m.world_state_obstacles() == []


def test_despawning_a_parcel_held_by_a_suction_gripper_releases_it_first():
    from isaac_module.sim_manager import SuctionGripperHandle

    m = sim_manager(True)
    handle = m.create_spawner("feed", attrs())
    name, _ = handle.spawn_now()
    order = []
    suction = object.__new__(SuctionGripperHandle)
    suction.name = "cup"
    suction._held = name
    suction._release = lambda: order.append("release")
    m._handles["cup"] = ({}, suction)
    handle.clear()
    assert order == ["release"]
    assert m._mock_prop_poses[name]["position"][0] >= 50.0  # and it was parked
    assert m._prop_specs[name]["world_state"] is False
    # a parcel the cup does not hold is left alone
    other, _ = handle.spawn_now(force=True)
    order.clear()
    handle.clear()
    assert "release" not in order


# -- the viam model ---------------------------------------------------------------------


def _model_config(**kw):
    from viam.proto.app.robot import ComponentConfig
    from viam.utils import dict_to_struct

    return ComponentConfig(name="feed", attributes=dict_to_struct(attrs(**kw)))


def test_spawner_model_validate_config_readings_commands_and_close(monkeypatch):
    import asyncio

    from isaac_module.models.spawner import IsaacSpawner

    m = sim_manager(True)
    monkeypatch.setattr(SimManager, "get", staticmethod(lambda: m))
    assert IsaacSpawner.validate_config(_model_config()) == (["w"], [])
    with pytest.raises(ValueError, match="pool_size"):
        IsaacSpawner.validate_config(_model_config(pool_size=0))
    with pytest.raises(ValueError, match="world"):
        IsaacSpawner.validate_config(_model_config(world=""))

    sensor = IsaacSpawner.new(_model_config(), {})
    readings = asyncio.run(sensor.get_readings())
    assert readings["spawned"] == 0 and readings["enabled"] is True
    spawned = asyncio.run(sensor.do_command({"command": "spawn"}))
    assert spawned == {"spawned": "feed_0"}
    assert asyncio.run(sensor.do_command({"take": True})) == {"taken": True}
    assert asyncio.run(sensor.do_command({"command": "pause"})) == {"paused": True}
    assert len(asyncio.run(sensor.do_command({"command": "get_parcels"}))["parcels"]) == 0
    with pytest.raises(ValueError, match="unknown command"):
        asyncio.run(sensor.do_command({"command": "nope"}))

    sensor.reconfigure(_model_config(interval_s=9), {})  # rebuilds the handle
    assert asyncio.run(sensor.get_readings())["interval_seconds"] == 9
    asyncio.run(sensor.close())
    assert "feed" not in m._handles and m._step_callbacks == {}
    with pytest.raises(RuntimeError, match="not attached"):
        asyncio.run(sensor.get_readings())
