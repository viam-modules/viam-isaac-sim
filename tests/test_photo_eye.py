import asyncio
import math
import threading
from types import SimpleNamespace
from typing import ClassVar

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.photo_eye import IsaacPhotoEye
from isaac_module.photo_eye import (
    BeamState,
    IsaacPhotoEyeHandle,
    MockPhotoEyeHandle,
    PhotoEyeSpec,
)
from isaac_module.sim_manager import SimManager

ATTRS = {"world": "w"}


def config(parent=None, **attrs):
    cfg = ComponentConfig(name="eye", attributes=dict_to_struct({**ATTRS, **attrs}))
    if parent:
        cfg.frame.parent = parent
        cfg.frame.translation.x = -250
        cfg.frame.translation.z = 30
    return cfg


@pytest.fixture
def manager(monkeypatch):
    m = SimManager()
    m.mock = True
    m._booted.set()
    m._sim_thread_id = threading.get_ident()
    monkeypatch.setattr(SimManager, "_instance", m)
    return m


def eye(manager, **attrs):
    e = IsaacPhotoEye("eye")
    e.reconfigure(config(**attrs), {})
    return e


def readings(e):
    return asyncio.run(e.get_readings())


@pytest.mark.parametrize(
    "bad",
    [{"range_m": 0}, {"range_m": -1}, {"range_m": float("nan")}, {"range_m": "far"}, {"mock_blocked": 1}],
)
def test_config_validation_rejects(bad):
    with pytest.raises(ValueError, match="eye"):
        IsaacPhotoEye.validate_config(config(**bad))


def test_config_requires_world_and_adds_frame_parent():
    with pytest.raises(ValueError, match="world"):
        IsaacPhotoEye.validate_config(ComponentConfig(name="eye"))
    required, _ = IsaacPhotoEye.validate_config(config(parent="belt"))
    assert list(required) == ["w", "belt"]
    required, _ = IsaacPhotoEye.validate_config(config(parent="world"))
    assert list(required) == ["w"]


def test_spec_defaults():
    spec = PhotoEyeSpec.from_attrs({"parent_prim": "/World"})
    assert spec.range_m == 2.0 and spec.beam.cone_deg == 0 and spec.beam.range_min_m == 0


def test_mock_readings_keys_and_defaults(manager):
    e = eye(manager)
    assert readings(e) == {"blocked": False, "distance_m": 2.0, "count": 0}
    e = eye(manager, mock_blocked=True, range_m=0.5)
    r = readings(e)
    assert r["blocked"] is True and r["count"] == 0 and r["distance_m"] <= 0.5


def test_beam_counts_edges_not_levels():
    s = BeamState(2.0)
    for hit in [None, 0.5, 0.5, 0.4, None, None, 0.7]:
        s.update(hit)
    assert s.readings() == {"blocked": True, "distance_m": 0.7, "count": 2}
    s.update(None)
    assert s.readings() == {"blocked": False, "distance_m": 2.0, "count": 2}


def test_staying_blocked_counts_once():
    s = BeamState(2.0)
    for _ in range(100):
        s.update(0.3)
    assert s.readings()["count"] == 1


def test_reset_command_and_world_reset_zero_count(manager):
    e = eye(manager)
    h = e._handle
    h.set_blocked(True)
    h.set_blocked(False)
    h.set_blocked(True)
    assert readings(e)["count"] == 2
    assert asyncio.run(e.do_command({"command": "reset"})) == {"count": 0}
    r = readings(e)
    assert r["count"] == 0 and r["blocked"] is True  # the beam is still broken
    h.set_blocked(False)
    h.set_blocked(True)
    assert readings(e)["count"] == 1
    manager.reset()  # world reset reaches the handle through the generic hook
    assert readings(e) == {"blocked": False, "distance_m": 2.0, "count": 0}
    with pytest.raises(ValueError):
        asyncio.run(e.do_command({"command": "nope"}))


# ---- Isaac handle ----


def hit(distance, body="", collision=""):
    return SimpleNamespace(distance=distance, rigid_body=body, collision=collision)


class FakeWorld:
    def __init__(self):
        self.callbacks = {}

    def add_physics_callback(self, name, fn):
        self.callbacks[name] = fn

    def remove_physics_callback(self, name):
        del self.callbacks[name]

    def is_playing(self):
        return True

    def step(self):
        for fn in list(self.callbacks.values()):
            fn(1 / 60)


class FakeXform:
    made: ClassVar[list] = []

    def __init__(self, path, reset_xform_properties=True):
        FakeXform.made.append((path, reset_xform_properties))

    def get_world_pose(self):
        return (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)


class FakeQuery:
    def __init__(self):
        self.hits = []
        self.calls = []

    def raycast_all(self, origin, direction, max_d, report):
        self.calls.append((list(origin), list(direction), max_d))
        for h in self.hits:
            report(h)


def isaac_manager(monkeypatch, links, **attrs):
    m = SimManager()
    m._booted.set()
    m._sim_thread_id = threading.get_ident()
    m.world = FakeWorld()
    m._isaac = SimpleNamespace(SingleXFormPrim=FakeXform)
    monkeypatch.setattr(SimManager, "_require_prim", lambda self, p: None)
    monkeypatch.setattr(SimManager, "_instance", m)
    query = FakeQuery()
    from isaac_module.range_sensor import IsaacRangeSensorHandle

    monkeypatch.setattr(IsaacRangeSensorHandle, "_scene_query", lambda self: query)
    monkeypatch.setattr(
        IsaacRangeSensorHandle, "_compute_links", lambda self: frozenset(links)
    )
    return m, query


def isaac_attrs(**kw):
    return {
        "world": "w",
        "parent_prim": "/World/belt",
        "local_position": [-0.25, 0.0, 0.03],
        "range_m": 0.5,
        **kw,
    }


def test_isaac_samples_each_step_so_a_short_parcel_is_counted(manager, monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    h = m.create_photo_eye("eye", isaac_attrs())
    assert isinstance(h, IsaacPhotoEyeHandle)
    assert h.callback_name in m.world.callbacks
    for blocked in [False, True, False, True, True, False]:
        query.hits = [hit(0.2, body="/World/parcel")] if blocked else []
        m.world.step()
    assert h.readings()["count"] == 2  # no read happened between the steps
    origin, direction, max_d = query.calls[0]
    assert origin == pytest.approx([-0.25, 0.0, 0.03])
    assert direction == pytest.approx([1.0, 0.0, 0.0])
    assert max_d == 0.5


def test_isaac_ignores_own_links_and_reads_distance(monkeypatch):
    m, query = isaac_manager(monkeypatch, ["/World/belt"])
    h = m.create_photo_eye("eye", isaac_attrs())
    query.hits = [hit(0.05, body="/World/belt/rail"), hit(0.3, collision="/World/box/c")]
    m.world.step()
    assert h.readings() == {"blocked": True, "distance_m": 0.3, "count": 1}
    query.hits = [hit(0.05, body="/World/belt/rail")]
    m.world.step()
    assert h.readings() == {"blocked": False, "distance_m": 0.5, "count": 1}


def test_world_framed_eye_excludes_nothing(monkeypatch):
    # the real link computation runs: with exclude_mount False it is empty
    m = SimManager()
    m._booted.set()
    m._sim_thread_id = threading.get_ident()
    m.world = FakeWorld()
    m._isaac = SimpleNamespace(SingleXFormPrim=FakeXform)
    monkeypatch.setattr(SimManager, "_require_prim", lambda self, p: None)
    monkeypatch.setattr(SimManager, "_instance", m)
    query = FakeQuery()
    from isaac_module.range_sensor import IsaacRangeSensorHandle

    monkeypatch.setattr(IsaacRangeSensorHandle, "_scene_query", lambda self: query)
    cfg = config()
    attrs = IsaacPhotoEye.beam_attrs(cfg, m)
    assert attrs["parent_prim"] == "/World" and attrs["exclude_mount"] is False
    h = m.create_photo_eye("eye", attrs)
    assert h.own_links() == frozenset()
    query.hits = [hit(0.1, body="/World/belt/rail")]
    m.world.step()
    assert h.readings()["blocked"] is True


def test_belt_parent_mounts_on_its_prim_and_excludes_subtree(monkeypatch):
    m, _ = isaac_manager(monkeypatch, [])
    m._prop_specs["belt"] = {"name": "belt"}
    cfg = config(parent="belt")
    attrs = IsaacPhotoEye.beam_attrs(cfg, m)
    assert attrs["parent_prim"] == "/World/belt"
    assert attrs["local_position"] == pytest.approx([-0.25, 0.0, 0.03])
    assert attrs.get("exclude_mount", True) is True
    with pytest.raises(ValueError, match="mystery"):
        IsaacPhotoEye.beam_attrs(config(parent="mystery"), m)


def test_component_prim_resolution(monkeypatch):
    m, _ = isaac_manager(monkeypatch, [])
    m._handles["feeder"] = ({"prop": "belt-1"}, object())
    m._handles["arm"] = ({"prim_path": "/World/ur"}, object())
    m._added_usd["table"] = {"prim_path": "/World/Table"}
    assert m.component_prim("feeder") == "/World/belt_1"
    assert m.component_prim("arm") == "/World/ur"
    assert m.component_prim("table") == "/World/Table"
    assert m.component_prim("nope") is None


def test_close_removes_callback(monkeypatch):
    m, _ = isaac_manager(monkeypatch, [])
    e = IsaacPhotoEye("eye")
    e._handle = m.create_photo_eye("eye", isaac_attrs())
    m.run = lambda fn, timeout=30.0: fn()  # close() runs off the test thread; no sim loop here
    assert e._handle.callback_name in m.world.callbacks
    asyncio.run(e.close())
    assert m.world.callbacks == {} and "eye" not in m._handles


def test_reconfigure_replaces_callback(monkeypatch):
    m, _ = isaac_manager(monkeypatch, [])
    first = m.create_photo_eye("eye", isaac_attrs())
    second = m.create_photo_eye("eye", isaac_attrs(range_m=1.0))
    assert first is not second
    assert list(m.world.callbacks) == [second.callback_name]
    assert m.world.callbacks[second.callback_name] == second.on_physics_step
    assert first._closed and not second._closed


def test_world_reset_hook_zeroes_isaac_handle(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    h = m.create_photo_eye("eye", isaac_attrs())
    query.hits = [hit(0.2)]
    m.world.step()
    assert h.readings()["count"] == 1
    m._notify_world_reset(user=True)
    assert h.readings() == {"blocked": False, "distance_m": 0.5, "count": 0}


def test_internal_reset_keeps_count_and_beam_and_clears_links(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    h = m.create_photo_eye("eye", isaac_attrs())
    query.hits = [hit(0.2)]
    m.world.step()
    h.own_links()
    assert h._links is not None
    m._notify_world_reset(user=False)  # e.g. another component spawning
    assert h.readings() == {"blocked": True, "distance_m": 0.2, "count": 1}
    assert h._links is None
    m._notify_world_reset(user=True)
    assert h.readings() == {"blocked": False, "distance_m": 0.5, "count": 0}


def test_internal_reset_with_a_parcel_in_the_beam_does_not_count_again(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    h = m.create_photo_eye("eye", isaac_attrs())
    query.hits = [hit(0.2)]
    m.world.step()
    m._notify_world_reset(user=False)
    m.world.step()  # the parcel is still in the beam: no new rising edge
    assert h.readings()["count"] == 1
    m._notify_world_reset(user=True)
    m.world.step()  # after a user reset the same parcel counts once
    assert h.readings()["count"] == 1


def test_user_reset_vs_internal_reset_through_manager(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    m.world.reset = lambda: None
    h = m.create_photo_eye("eye", isaac_attrs())
    query.hits = [hit(0.2)]
    m.world.step()
    m._reset_world()
    assert h.readings()["count"] == 1
    m._reset_world(user=True)
    assert h.readings()["count"] == 0


def test_reset_bumps_epoch_so_a_plain_range_sensor_recomputes_links(monkeypatch):
    m, _ = isaac_manager(monkeypatch, [])
    m.world.reset = lambda: None
    before = m._reset_epoch
    m._reset_world()
    assert m._reset_epoch == before + 1
    m._reset_world(user=True)
    assert m._reset_epoch == before + 2


def test_steps_during_a_reset_cannot_produce_edges(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    h = m.create_photo_eye("eye", isaac_attrs())

    def reset():
        # world.reset() warm-up steps: a body sits in the beam at its default pose
        query.hits = [hit(0.2)]
        m.world.step()

    m.world.reset = reset
    m._reset_world()
    assert h.state.readings() == {"blocked": False, "distance_m": 0.5, "count": 0}
    assert query.calls == []
    m.world.step()  # after the reset the eye samples again
    assert h.readings()["count"] == 1


def test_resetting_flag_clears_when_the_reset_body_raises(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    h = m.create_photo_eye("eye", isaac_attrs())

    def reset():
        raise RuntimeError("boom")

    m.world.reset = reset
    with pytest.raises(RuntimeError):
        m._reset_world()
    query.hits = [hit(0.2)]
    m.world.step()
    assert h.readings()["count"] == 1


def test_world_framed_eye_reads_no_prim_per_step(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    attrs = IsaacPhotoEye.beam_attrs(config(), m)
    attrs["local_position"] = [1.0, 2.0, 3.0]
    m.create_photo_eye("eye", attrs)
    FakeXform.made.clear()
    for _ in range(5):
        m.world.step()
    assert FakeXform.made == []
    assert query.calls[0][0] == pytest.approx([1.0, 2.0, 3.0])


def test_component_framed_eye_reads_pose_without_rewriting_xform(monkeypatch):
    m, _ = isaac_manager(monkeypatch, [])
    m.create_photo_eye("eye", isaac_attrs())
    FakeXform.made.clear()
    m.world.step()
    m.world.step()
    assert FakeXform.made == [("/World/belt", False)] * 2


def test_failed_casts_are_counted_and_raise_after_the_limit(monkeypatch):
    from isaac_module.photo_eye import MAX_CONSECUTIVE_FAILURES

    m, query = isaac_manager(monkeypatch, [])
    h = m.create_photo_eye("eye", isaac_attrs())

    real = query.raycast_all
    m.world.step()  # one good sample first

    def boom(*a):
        raise RuntimeError("no scene")

    query.raycast_all = boom
    for _ in range(MAX_CONSECUTIVE_FAILURES - 1):
        m.world.step()
    h.readings()  # still under the limit
    m.world.step()
    with pytest.raises(RuntimeError, match="no scene"):
        h.readings()
    query.raycast_all = real
    query.hits = []
    m.world.step()  # recovers on the first success
    assert h.readings()["blocked"] is False


def test_arm_frame_parent_rejected(monkeypatch):
    from isaac_module.sim_manager import MockArmHandle

    m, _ = isaac_manager(monkeypatch, [])
    m._handles["arm"] = ({"prim_path": "/World/ur"}, MockArmHandle.__new__(MockArmHandle))
    with pytest.raises(ValueError, match="is an arm"):
        IsaacPhotoEye.beam_attrs(config(parent="arm"), m)


def test_unresolvable_parent_error_does_not_mention_parent_prim(monkeypatch):
    m, _ = isaac_manager(monkeypatch, [])
    with pytest.raises(ValueError) as e:
        IsaacPhotoEye.beam_attrs(config(parent="mystery"), m)
    assert "parent_prim" not in str(e.value) and "world" in str(e.value)


def test_closed_handle_ignores_a_stale_subscription(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    h = m.create_photo_eye("eye", isaac_attrs())
    m.run = lambda fn, timeout=30.0: fn()
    h.close()
    query.hits = [hit(0.2)]
    h.on_physics_step()  # Isaac re-subscribed the stale function on play
    assert h.state.readings()["count"] == 0 and query.calls == []
    with pytest.raises(RuntimeError, match="closed"):
        h.readings()


def test_failed_reconfigure_keeps_the_old_eye_running(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    first = m.create_photo_eye("eye", isaac_attrs())
    query.hits = [hit(0.2)]
    m.world.step()

    def missing(self, path):
        raise ValueError(f"no prim {path}")

    monkeypatch.setattr(SimManager, "_require_prim", missing)
    with pytest.raises(ValueError, match="no prim"):
        m.create_photo_eye("eye", isaac_attrs(parent_prim="/World/gone"))
    assert m._handles["eye"][1] is first and not first._closed
    assert list(m.world.callbacks) == [first.callback_name]
    query.hits = []
    m.world.step()  # still sampling
    query.hits = [hit(0.2)]
    m.world.step()
    assert first.readings()["count"] == 2


def test_readings_raise_when_physics_is_not_stepping(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    h = m.create_photo_eye("eye", isaac_attrs())
    with pytest.raises(RuntimeError, match="no physics step"):
        h.readings()  # never stepped: "clear" would be a guess
    m.world.step()
    assert h.readings()["blocked"] is False
    m.world.is_playing = lambda: False
    with pytest.raises(RuntimeError, match="not playing"):
        h.readings()
    m.world.is_playing = lambda: True
    assert h.readings()["count"] == 0


def rotated_config(parent=None, yaw_deg=0.0, **attrs):
    cfg = config(parent=parent, **attrs)
    cfg.frame.translation.x = 1000
    cfg.frame.translation.y = 500
    cfg.frame.translation.z = 30
    half = math.radians(yaw_deg) / 2
    q = cfg.frame.orientation.quaternion
    q.w, q.x, q.y, q.z = math.cos(half), 0.0, 0.0, math.sin(half)
    return cfg


def test_rotated_world_frame_sets_origin_and_direction(monkeypatch):
    m, query = isaac_manager(monkeypatch, [])
    attrs = IsaacPhotoEye.beam_attrs(rotated_config(yaw_deg=90), m)
    m.create_photo_eye("eye", attrs)
    m.world.step()
    origin, direction, _ = query.calls[0]
    assert origin == pytest.approx([1.0, 0.5, 0.03])
    assert direction == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)  # +X yawed 90 degrees


def test_base_parent_mounts_on_the_chassis_link_with_a_yawed_beam(monkeypatch):
    from isaac_module.sim_manager import BaseHandle

    m, query = isaac_manager(monkeypatch, [])
    m._handles["robot"] = ({"chassis_link": "chassis"}, BaseHandle.__new__(BaseHandle))
    attrs = IsaacPhotoEye.beam_attrs(rotated_config(parent="robot", yaw_deg=90), m)
    assert attrs["parent_prim"] == "/World/robot/chassis"
    assert attrs.get("exclude_mount", True) is True
    m.create_photo_eye("eye", attrs)
    m.world.step()
    origin, direction, _ = query.calls[0]  # the fake mount is the identity
    assert origin == pytest.approx([1.0, 0.5, 0.03])
    assert direction == pytest.approx([0.0, 1.0, 0.0], abs=1e-6)


def test_base_without_chassis_link_error_does_not_suggest_parent_prim(monkeypatch):
    from isaac_module.sim_manager import BaseHandle

    m, _ = isaac_manager(monkeypatch, [])
    m._handles["robot"] = ({}, BaseHandle.__new__(BaseHandle))
    with pytest.raises(ValueError, match="chassis_link") as e:
        IsaacPhotoEye.beam_attrs(config(parent="robot"), m)
    assert "parent_prim" not in str(e.value)


def test_obstacle_component_is_not_a_frame_parent(monkeypatch):
    m, _ = isaac_manager(monkeypatch, [])
    m._handles["table"] = ({"world": "w"}, object())  # an obstacle has no prop / prim_path
    with pytest.raises(ValueError, match="prop component") as e:
        IsaacPhotoEye.beam_attrs(config(parent="table"), m)
    assert "obstacle" not in str(e.value)


def test_local_pose_attributes_cannot_override_the_frame(monkeypatch):
    m, _ = isaac_manager(monkeypatch, [])
    m._prop_specs["belt"] = {"name": "belt"}
    attrs = IsaacPhotoEye.beam_attrs(
        config(parent="belt", local_position=[9, 9, 9], local_orientation_rpy_deg=[0, 0, 45]), m
    )
    assert attrs["local_position"] == pytest.approx([-0.25, 0.0, 0.03])
    assert "local_orientation_rpy_deg" not in attrs
    world = IsaacPhotoEye.beam_attrs(config(local_position=[9, 9, 9]), m)
    assert "local_position" not in world


def test_get_readings_runs_off_the_event_loop_thread(manager):
    """readings() waits on the sim thread, so GetReadings must not block the module's event loop."""
    e = eye(manager)
    loop_thread = threading.get_ident()
    seen = {}

    def readings_on_other_thread():
        seen["thread"] = threading.get_ident()
        return {"blocked": False}

    e._handle = SimpleNamespace(readings=readings_on_other_thread)
    assert asyncio.run(e.get_readings()) == {"blocked": False}
    assert seen["thread"] != loop_thread
