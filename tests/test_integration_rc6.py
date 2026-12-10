"""Cross-feature tests for the RC6 stack: behaviour no single feature PR could
hold because it spans several of them (the shared world-reset dispatch, the
model registry, mounted sensors, a suction cup beside a force_torque sensor).

Everything runs offline: the mock manager, or the Isaac handles over fakes of
the world, the physics views and the PhysX scene query, as the per-feature
tests do. Each handle here is the real class; only Isaac is faked.
"""

import ast
import asyncio
import importlib
import json
import math
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import MagicMock

import numpy as np
import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module import sim_manager
from isaac_module.force_torque import ForceTorqueHandle, ForceTorqueSpec
from isaac_module.models.arm import IsaacArm
from isaac_module.models.force_torque import IsaacForceTorque
from isaac_module.models.gripper import IsaacGripper
from isaac_module.models.photo_eye import IsaacPhotoEye
from isaac_module.models.range_sensor import IsaacRangeSensor
from isaac_module.range_sensor import IsaacRangeSensorHandle
from isaac_module.scale import MAX_MISSED_STEPS
from isaac_module.sim_manager import (
    IsaacArmHandle,
    IsaacBaseHandle,
    IsaacNativeSuctionGripperHandle,
    IsaacSuctionGripperHandle,
    SimManager,
    SwerveBaseHandle,
)
from isaac_module.spatial import quat_rotate
from isaac_module.spawner import Spawner, SpawnerHandle, parse_config
from isaac_module.swerve import SwerveDrive, SwerveModule
from isaac_module.wheeled import DiffGoal

ROOT = Path(__file__).resolve().parent.parent
DT = 1.0 / 60.0
G = 9.81
UR = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
      "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
SCALE_ATTRS = {"world": "w", "size_m": [0.35, 0.35, 0.45]}
EYE_ATTRS = {
    "world": "w",
    "parent_prim": "/World/belt",
    "local_position": [-0.25, 0.0, 0.03],
    "range_m": 0.5,
}


# ---------------------------------------------------------------------------
# Fakes of Isaac: just the calls the handles make
# ---------------------------------------------------------------------------


class FakeWorld:
    """Refuses duplicate callback names, as Isaac does. `on_reset` runs inside
    reset(), which is where a test makes world.reset() do damage or raise."""

    def __init__(self):
        self.callbacks = {}
        self.resets = 0
        self.current_time = 0.0
        self.on_reset = None

    def add_physics_callback(self, name, fn):
        if name in self.callbacks:
            raise ValueError(f"callback {name} already exists")
        self.callbacks[name] = fn

    def remove_physics_callback(self, name):
        del self.callbacks[name]

    def physics_callback_exists(self, name):
        return name in self.callbacks

    def is_playing(self):
        return True

    def get_physics_dt(self):
        return DT

    def step(self):
        for fn in list(self.callbacks.values()):
            fn(DT)

    def reset(self):
        self.resets += 1
        if self.on_reset is not None:
            self.on_reset()


class FakeXform:
    def __init__(self, path, reset_xform_properties=True):
        pass

    def get_world_pose(self):
        return (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)


class FakeQuery:
    def __init__(self):
        self.hits = []

    def raycast_all(self, origin, direction, max_d, report):
        for h in self.hits:
            report(h)


class FakeContactView:
    """The scale's RigidContactView: reads only after initialize(), and a
    stale one (physics views invalid) raises, as Isaac's does."""

    def __init__(self):
        self.inits = 0
        self.ready = False

    def go_stale(self):
        self.ready = False

    def initialize(self):
        self.inits += 1
        self.ready = True

    def get_contact_force_matrix(self, dt):
        if not self.ready:
            raise RuntimeError("view not initialized")
        return np.array([[[0.0, 0.0, 0.03 * G]]])


class FakeBackend:
    """The spawner's backend: parcel poses by pool slot."""

    def __init__(self):
        self.poses = {}

    def author_shelf(self, center, size):
        pass

    def author_orphan(self, index, position_xy, floor):
        pass

    def author(self, index, parcel, position):
        pass

    def activate(self, index, parcel, position, quat):
        self.poses[index] = (position, quat)

    def park(self, index):
        self.poses.pop(index, None)

    def pose(self, index):
        return self.poses[index]

    def restore(self, index, position, quat):
        self.poses[index] = (position, quat)


class Controller:
    def __init__(self, n):
        self.kps, self.kds = np.full((1, n), 7.0), np.full((1, n), 1.0)

    def get_gains(self):
        return self.kps, self.kds

    def set_gains(self, kps, kds):
        self.kps, self.kds = np.array(kps), np.array(kds)


class FakeArticulation:
    def __init__(self):
        self.dof_names = list(UR)
        self.controller = Controller(len(UR))

    def get_articulation_controller(self):
        return self.controller


def hit(distance, body="/World/parcel"):
    return SimpleNamespace(distance=distance, rigid_body=body, collision="")


class HookLog:
    """Records the world-reset hooks a handle receives, and only the outermost
    call: force_torque's before hook runs its after hook, and the wheeled
    base's after hook runs its before hook, which is one dispatch, not two."""

    def __init__(self):
        self.events = []  # ("before" | "after", label, user), plus ("world", "reset")
        self._active = set()

    def watch(self, label, handle):
        for phase, name in (("before", "before_world_reset"), ("after", "on_world_reset")):
            original = getattr(handle, name, None)
            if original is not None:
                setattr(handle, name, self._wrap(label, phase, original))

    def _wrap(self, label, phase, original):
        def hook(user=False):  # takes `user`, so the dispatcher passes it
            if label in self._active:
                return original(user)
            self._active.add(label)
            try:
                self.events.append((phase, label, user))
                return original(user)
            finally:
                self._active.discard(label)

        return hook

    def calls(self, label, phase):
        return [user for p, name, user in self.events if p == phase and name == label]


class Rig:
    """One Isaac-mode SimManager holding a real handle of each kind that has a
    world-reset behaviour, over fakes. Built by the `rig` fixture."""


@pytest.fixture
def rig(monkeypatch):
    r = Rig()
    m = SimManager()
    m.mock = False
    m._booted.set()
    m._sim_thread_id = threading.get_ident()
    m.run = lambda fn, timeout=30.0: fn()
    m.world = FakeWorld()
    m._isaac = SimpleNamespace(SingleXFormPrim=FakeXform, RigidContactView=lambda **kw: r.view)
    m._prop_specs = {"block": {"name": "block", "type": "cube"}}
    monkeypatch.setattr(SimManager, "_instance", m)
    monkeypatch.setattr(SimManager, "_require_prim", lambda self, path: None)
    monkeypatch.setattr(SimManager, "_author_scale_platform", lambda self, spec, path: None)
    monkeypatch.setattr(SimManager, "_keep_bodies_awake", lambda self, name, paths: None)
    monkeypatch.setattr(SimManager, "_release_bodies", lambda self, name: None)
    r.query = FakeQuery()
    r.links_computed = []

    def compute_links(handle):
        r.links_computed.append(handle.name)
        return frozenset()

    monkeypatch.setattr(IsaacRangeSensorHandle, "_scene_query", lambda handle: r.query)
    monkeypatch.setattr(IsaacRangeSensorHandle, "_compute_links", compute_links)
    r.view = FakeContactView()
    r.m, r.world, r.log = m, m.world, HookLog()
    m.world.on_reset = lambda: r.log.events.append(("world", "reset", None))
    return r


def add_scale(r):
    handle = r.m.create_scale("scale", SCALE_ATTRS)
    return handle, r.view


def add_photo_eye(r):
    return r.m.create_photo_eye("eye", dict(EYE_ATTRS))


def add_spawner(r, **overrides):
    """A real Spawner under a SpawnerHandle, wired as create_spawner wires it
    (its in_reset reads the manager's flag)."""
    attrs = {
        "world": "w",
        "spawn_pose": {"position": [1.0, 2.0, 0.0], "yaw_deg": 0},
        "classes": [{"name": "small", "size_m": [0.1, 0.15], "mass_kg": [0.4, 0.8]}],
        "interval_s": 1,
        "pool_size": 3,
        "seed": 7,
        "start_paused": True,
        **overrides,
    }
    config = parse_config("feed", attrs)
    backend = FakeBackend()
    core = Spawner(config, backend, [f"feed_{i}" for i in range(config.pool_size)],
                   in_reset=lambda: r.m._in_reset)
    handle = SpawnerHandle(core, r.m.run)
    r.m.world.add_physics_callback("feed_spawner", handle.on_step)
    r.m._handles["feed"] = (attrs, handle)
    return handle, backend


def add_force_torque(r):
    reset_cache = []
    source = lambda: ((0.0,) * 6, 0.0)
    source.reset_cache = lambda: reset_cache.append(1)
    handle = ForceTorqueHandle(r.m, ForceTorqueSpec.from_attrs({"arm": "arm"}), source)
    handle._filtered = [1.0] * 6
    r.m._handles["wrist-ft"] = ({}, handle)
    return handle, reset_cache


def add_arm(r):
    art = FakeArticulation()
    arm = IsaacArmHandle(r.m, art, None, "/World/arm", UR, drive_stiffness=20000.0, drive_damping=300.0)
    arm._target = arm._commanded = [0.1] * 6
    r.m._handles["arm"] = ({}, arm)
    return arm, art


def add_swerve(r):
    modules = [
        SwerveModule("fl_steer", "fl_drive", (-0.2, 0.2), np.pi / 2, 1.0),
        SwerveModule("fr_steer", "fr_drive", (0.2, 0.2), np.pi / 2, 1.0),
    ]
    drive = SwerveDrive(modules, max_linear_mps=0.5, max_angular_rps=1.0)
    handle = SwerveBaseHandle(r.m, SimpleNamespace(), SimpleNamespace(), drive, [0, 2], [1, 3], 0.05, "+x")
    handle._brake = [1.0, 1.0]
    goal = drive.start_goal("straight", 1.0, 0.3)
    r.m._handles["swerve"] = ({}, handle)
    return handle, goal


def add_wheeled(r):
    handle = IsaacBaseHandle(r.m, None, None, 0.1, 0.4)
    handle._yaw = 0.3
    goal = DiffGoal("straight", 0.4, 0.2)
    handle._goal = goal
    r.m._handles["jetbot"] = ({}, handle)
    return handle, goal


def add_suctions(r, monkeypatch):
    attrs = {"asset": "suction"}
    weld = IsaacSuctionGripperHandle(r.m, "weld-cup", attrs, object.__new__(IsaacArmHandle),
                                     "/World/arm/wrist_3_link", "/World/arm/wrist_3_link/weld_cup")
    unwelded = []
    monkeypatch.setattr(weld, "_unweld", lambda: unwelded.append(1))
    weld._held = "block"
    view = MagicMock()
    view.get_surface_gripper_status.return_value = ["Closed"]
    view.get_gripped_objects.return_value = [["/World/block"]]
    native = IsaacNativeSuctionGripperHandle(r.m, "native-cup", attrs, object.__new__(IsaacArmHandle),
                                             "/World/arm/wrist_3_link", "/World/arm/wrist_3_link/native_cup", view)
    native._body_mass = lambda body, spec: spec.get("mass")
    native._target_body = lambda prop, spec: f"/World/{prop}"
    native._held = "block"
    r.m._handles["weld-cup"] = (attrs, weld)
    r.m._handles["native-cup"] = (attrs, native)
    return weld, unwelded, native, view


# ---------------------------------------------------------------------------
# 1. Reset dispatch
# ---------------------------------------------------------------------------

# which phases each handle type defines: the dispatcher must call exactly those
BEFORE_AND_AFTER = ("force_torque", "spawner", "photo_eye", "wheeled", "swerve")
AFTER_ONLY = ("scale",)
BEFORE_ONLY = ("suction_weld", "suction_native")
NO_HOOKS = ("range_sensor", "arm")


def build_everything(r, monkeypatch):
    """One of each handle type with a reset behaviour, hooks watched."""
    scale, _ = add_scale(r)
    eye = add_photo_eye(r)
    spawner, backend = add_spawner(r)
    ft, ft_cache = add_force_torque(r)
    swerve, swerve_goal = add_swerve(r)
    wheeled, wheeled_goal = add_wheeled(r)
    weld, unwelded, native, native_view = add_suctions(r, monkeypatch)
    arm, art = add_arm(r)
    bumper = r.m.create_range_sensor("bumper", {"parent_prim": "/World/bot/chassis", "cone_deg": 0})
    handles = {
        "force_torque": ft, "scale": scale, "spawner": spawner, "photo_eye": eye,
        "suction_weld": weld, "suction_native": native, "wheeled": wheeled, "swerve": swerve,
        "arm": arm, "range_sensor": bumper,
    }
    for label, handle in handles.items():
        r.log.watch(label, handle)
    # the arm's gains are re-applied by the dispatcher itself, not by a hook
    for name in ("refresh_dofs", "apply_drive_gains"):
        original = getattr(arm, name)
        setattr(arm, name, lambda original=original, name=name: (
            r.log.events.append(("arm", name, None)), original())[1])
    r.m.world.resets = 0
    r.log.events.clear()
    return SimpleNamespace(
        handles=handles, arm=arm, art=art, ft=ft, ft_cache=ft_cache, scale=scale,
        spawner=spawner, backend=backend, eye=eye, swerve=swerve, swerve_goal=swerve_goal,
        wheeled=wheeled, wheeled_goal=wheeled_goal, weld=weld, unwelded=unwelded,
        native=native, native_view=native_view, bumper=bumper,
    )


def test_each_handle_type_defines_the_hooks_the_dispatch_relies_on(rig, monkeypatch):
    s = build_everything(rig, monkeypatch)
    for label in BEFORE_AND_AFTER:
        h = s.handles[label]
        assert hasattr(h, "before_world_reset") and hasattr(h, "on_world_reset"), label
    for label in AFTER_ONLY:
        h = s.handles[label]
        assert hasattr(h, "on_world_reset") and not hasattr(h, "before_world_reset"), label
    for label in BEFORE_ONLY:
        h = s.handles[label]
        assert hasattr(h, "before_world_reset") and not hasattr(h, "on_world_reset"), label
    for label in NO_HOOKS:
        h = s.handles[label]
        assert not hasattr(h, "before_world_reset") and not hasattr(h, "on_world_reset"), label


@pytest.mark.parametrize("user", [False, True])
def test_reset_world_calls_every_hook_once_with_the_right_user(rig, monkeypatch, user):
    build_everything(rig, monkeypatch)
    epoch = rig.m._reset_epoch
    rig.m._reset_world(user=user)

    for label in BEFORE_AND_AFTER:
        assert rig.log.calls(label, "before") == [user], label
        assert rig.log.calls(label, "after") == [user], label
    for label in AFTER_ONLY:
        assert rig.log.calls(label, "before") == [] and rig.log.calls(label, "after") == [user], label
    for label in BEFORE_ONLY:
        assert rig.log.calls(label, "before") == [user] and rig.log.calls(label, "after") == [], label
    for label in NO_HOOKS:
        assert rig.log.calls(label, "before") == [] and rig.log.calls(label, "after") == [], label

    # before-hooks, then world.reset() exactly once, then after-hooks
    events = rig.log.events
    reset_at = events.index(("world", "reset", None))
    assert events.count(("world", "reset", None)) == 1
    assert all(e[0] == "before" for e in events[:reset_at] if e[0] in ("before", "after"))
    assert all(e[0] != "before" for e in events[reset_at + 1:])
    assert {e[1] for e in events[:reset_at] if e[0] == "before"} == set(BEFORE_AND_AFTER + BEFORE_ONLY)
    assert {e[1] for e in events[reset_at + 1:] if e[0] == "after"} == set(BEFORE_AND_AFTER + AFTER_ONLY)

    # the arm's gains: each arm re-looks-up its DOFs, then (a separate pass) re-applies gains
    arm_events = [e[1] for e in events if e[0] == "arm"]
    assert arm_events == ["refresh_dofs", "apply_drive_gains"]
    assert events.index(("arm", "refresh_dofs", None)) > reset_at
    # the range sensor: no hook, the epoch bump is what makes it recompute its own links
    assert rig.m._reset_epoch == epoch + 1
    assert not rig.m._in_reset


def test_user_reset_command_dispatches_user_true_and_internal_dispatches_false(rig, monkeypatch):
    build_everything(rig, monkeypatch)
    rig.m.reset()  # the world's reset DoCommand
    assert rig.log.calls("force_torque", "after") == [True]
    assert rig.log.calls("suction_native", "before") == [True]
    rig.log.events.clear()
    rig.m._reset_world()  # what a component spawn does
    assert rig.log.calls("force_torque", "after") == [False]
    assert rig.log.calls("scale", "after") == [False]


@pytest.mark.parametrize("user", [False, True])
def test_reset_world_undoes_what_each_handle_holds(rig, monkeypatch, user):
    s = build_everything(rig, monkeypatch)
    # preconditions: the state each reset behaviour acts on is actually set
    for _ in range(3):
        rig.query.hits = [hit(0.2)]
        rig.world.step()
    assert s.eye.readings()["count"] == 1
    parcel, _ = s.spawner.spawn_now(force=True)
    assert parcel and s.spawner.readings()["spawned"] == 1
    assert s.ft._filtered is not None
    tare = s.scale.tare()
    assert tare > 0
    inits_before = rig.view.inits
    assert s.weld.is_holding() and s.native.holding_meta()["held_prop"] == "block"
    assert s.swerve._brake is not None and not s.swerve_goal.done.is_set()
    assert s.wheeled._yaw is not None and not s.wheeled_goal.done.is_set()
    rig.world.on_reset = lambda: setattr(s.art, "controller", Controller(len(UR)))  # reset re-zeroes gains
    rig.links_computed.clear()
    s.bumper.readings()
    assert rig.links_computed == ["bumper"]
    s.bumper.readings()
    assert rig.links_computed == ["bumper"]  # cached until a reset

    rig.m._reset_world(user=user)

    assert s.ft._filtered is None and s.ft_cache == [1, 1]  # before and after both drop the cache
    assert s.ft._error is None
    assert rig.view.inits == inits_before + 1  # the scale re-initializes its view once
    assert s.scale.tare_kg == tare  # a reset keeps the tare...
    assert s.scale.readings()["weight_kg"] == pytest.approx(-tare, abs=1e-4)  # ...and restarts the filter at 0
    assert s.unwelded == [1] and not s.weld.is_holding()
    assert s.native_view.apply_gripper_action.call_args_list[-1].args == ([-1.0],)
    assert s.swerve._brake is None
    assert s.swerve_goal.done.is_set() and "reset" in str(s.swerve_goal.error)
    assert s.wheeled._yaw is None
    assert s.wheeled_goal.done.is_set() and "world was reset" in str(s.wheeled_goal.error)
    assert s.arm._target is None and s.arm._commanded is None
    assert s.art.controller.kps.reshape(-1).tolist()[:6] == [20000.0] * 6
    assert s.art.controller.kds.reshape(-1).tolist()[:6] == [300.0] * 6
    # photo_eye and spawner tell a user reset from an internal one
    readings = s.spawner.readings()
    if user:
        assert s.eye.readings()["count"] == 0 and readings["spawned"] == 0 and readings["active"] == 0
    else:
        assert s.eye.readings()["count"] == 1 and readings["spawned"] == 1 and readings["active"] == 1
    # the range sensor sees the new epoch and recomputes its own links
    s.bumper.readings()
    assert rig.links_computed == ["bumper", "bumper"]


def test_the_scale_keeps_its_tare_across_a_reset(rig):
    scale, _ = add_scale(rig)
    for _ in range(120):
        rig.world.step()
    assert scale.readings()["weight_kg"] == pytest.approx(0.03, abs=1e-3)
    scale.tare()
    rig.m._reset_world(user=True)
    assert scale.tare_kg == pytest.approx(0.03, abs=1e-3)
    assert scale.readings()["weight_kg"] == pytest.approx(-scale.tare_kg, abs=1e-3)  # filter restarted at 0


def test_a_failing_hook_does_not_starve_the_others_across_features(rig, monkeypatch):
    s = build_everything(rig, monkeypatch)
    s.ft.on_world_reset = lambda user=False: (_ for _ in ()).throw(RuntimeError("boom"))
    rig.m._reset_world(user=True)
    assert rig.log.calls("scale", "after") == [True]
    assert rig.log.calls("photo_eye", "after") == [True]
    assert s.unwelded == [1]


def test_mock_reset_dispatches_through_the_sim_loop(monkeypatch):
    """Mock mode has no world to reset, but still runs every hook, user=True."""
    m = SimManager()
    m.mock = True
    m._booted.set()
    ran = []
    m.run = lambda fn, timeout=30.0: (ran.append(1), fn())[1]
    monkeypatch.setattr(SimManager, "_instance", m)
    log = HookLog()
    ft = ForceTorqueHandle(m, ForceTorqueSpec.from_attrs({"arm": "a"}), lambda: ((0.0,) * 6, 0.0))
    eye = m.create_photo_eye("eye", {"mock_blocked": False, "parent_prim": "/World"})
    scale = m.create_scale("scale", SCALE_ATTRS)
    for label, handle in (("ft", ft), ("eye", eye), ("scale", scale)):
        log.watch(label, handle)
    m._handles["ft"] = ({}, ft)
    m.reset()
    assert ran
    assert log.calls("ft", "before") == [True] and log.calls("ft", "after") == [True]
    assert log.calls("eye", "after") == [True] and log.calls("scale", "after") == [True]


# ---------------------------------------------------------------------------
# 2. A failed world.reset()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("user", [False, True])
def test_failed_reset_clears_the_flag_skips_after_hooks_and_the_features_recover(rig, user):
    scale, view = add_scale(rig)
    eye = add_photo_eye(rig)
    spawner, backend = add_spawner(rig, interval_s=1000, start_paused=False)
    plain = SimpleNamespace(before=[], after=[])
    plain.before_world_reset = lambda user=False: plain.before.append(user)
    plain.on_world_reset = lambda user=False: plain.after.append(user)
    rig.m._handles["plain"] = ({}, plain)
    for label, h in (("scale", scale), ("eye", eye), ("spawner", spawner)):
        rig.log.watch(label, h)

    # preconditions: a live, weighing, blocked cell
    rig.query.hits = [hit(0.2)]
    for _ in range(120):
        rig.world.step()
    assert eye.readings()["count"] == 1 and eye.readings()["blocked"] is True
    assert scale.readings()["weight_kg"] == pytest.approx(0.03, abs=1e-3)
    assert scale.missed_steps == 0
    assert spawner.readings()["spawned"] >= 1
    live = sorted(spawner.core._live)
    assert live
    # move the parcel off the infeed, so the timer is free to spawn the next one
    live_pose = ((3.0, 3.0, 0.5), (1.0, 0.0, 0.0, 0.0))
    backend.poses[live[0]] = live_pose
    rig.world.step()
    # a user reset returns every parcel to the pool and restarts the counters
    # in its before hook; an internal one keeps them
    spawned = 0 if user else spawner.readings()["spawned"]
    until = spawner.readings()["seconds_until_next"]
    assert 990 < until < 1000  # the first parcel is out, the next is ~1000 s away

    def damaged_reset():
        # world.reset() steps physics with bodies at their defaults, then dies
        rig.query.hits = []
        view.go_stale()
        for i in live:
            backend.poses[i] = ((50.0 + i, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0))  # parked
        for _ in range(5):
            rig.world.step()
        raise RuntimeError("physx died")

    rig.world.on_reset = damaged_reset
    rig.log.events.clear()
    with pytest.raises(RuntimeError, match="physx died"):
        rig.m._reset_world(user=user)

    assert rig.m._in_reset is False
    assert rig.m._world_reset_ran is False
    assert plain.before == [user] and plain.after == []  # the after hooks never ran
    assert rig.log.calls("eye", "after") == [] and rig.log.calls("scale", "after") == []
    assert rig.log.calls("spawner", "after") == []
    # damage done inside the failed reset did not leak into the counters
    assert eye.readings()["count"] == 1 and spawner.readings()["spawned"] == spawned
    if not user:
        assert spawner.readings()["seconds_until_next"] == pytest.approx(until)  # frozen during the reset
    assert spawner.core._resetting  # still waiting for an after hook that is not coming
    assert scale.missed_steps == 5  # the stale view cost it five steps, nothing worse

    # later steps: the beam samples again and the spawner resumes and restores its parcel
    rig.query.hits = []
    rig.world.step()
    assert eye.readings()["blocked"] is False  # it was silenced while "resetting"; now sampling
    rig.query.hits = [hit(0.2)]
    rig.world.step()
    assert eye.readings()["count"] == 2  # a real new edge, counted
    # The scale does NOT heal by itself: with no after hook, nothing
    # re-initializes its stale view. Its callback survives, misses accumulate
    # and readings() starts to raise rather than serve the old weight...
    for _ in range(120):
        rig.world.step()
    assert scale.missed_steps >= MAX_MISSED_STEPS
    with pytest.raises(RuntimeError, match="no contact reading"):
        scale.readings()
    if user:  # the restart armed the timer at 0: the first parcel comes at once
        assert spawner.readings()["spawned"] > spawned
    else:  # the timer was frozen during the reset and ticks again
        assert spawner.readings()["seconds_until_next"] < until - 1.5
    assert not spawner.core._resetting
    if not user:
        assert backend.poses[live[0]] == live_pose  # the parked parcel went back where it was

    # ...until a reset completes: its after hook re-initializes the view
    rig.world.on_reset = None
    inits = view.inits
    assert rig.m._reset_world(user=user) is True
    assert view.inits == inits + 1
    for _ in range(120):
        rig.world.step()
    assert scale.missed_steps == 0
    assert scale.readings()["weight_kg"] == pytest.approx(0.03, abs=1e-3)


def test_a_retry_after_a_failed_reset_runs_the_hooks_normally(rig):
    scale, view = add_scale(rig)
    eye = add_photo_eye(rig)
    rig.log.watch("scale", scale)
    rig.log.watch("eye", eye)
    rig.world.on_reset = lambda: (_ for _ in ()).throw(RuntimeError("physx died"))
    with pytest.raises(RuntimeError):
        rig.m._reset_world(user=True)
    rig.world.on_reset = lambda: view.go_stale()
    inits = view.inits
    assert rig.m._reset_world(user=True) is True
    assert rig.log.calls("scale", "after") == [True] and rig.log.calls("eye", "after") == [True]
    assert view.inits == inits + 1 and view.ready


# ---------------------------------------------------------------------------
# 3. An obstacle edit with a scale present
# ---------------------------------------------------------------------------


def test_an_obstacle_edit_marks_the_scale_stale_and_does_not_reset_the_world(rig, monkeypatch):
    s = build_everything(rig, monkeypatch)
    monkeypatch.setattr(rig.m, "_author_obstacle", lambda spec: None)
    monkeypatch.setattr(rig.m, "_remove_obstacle_prim", lambda name: None)
    table = SimpleNamespace(name="table")
    rig.world.step()
    assert s.scale.missed_steps == 0
    inits, resets, epoch = rig.view.inits, rig.world.resets, rig.m._reset_epoch

    token = rig.m.add_obstacle(table)
    assert rig.view.inits == inits  # marked stale, rebuilt lazily on the next read
    rig.view.go_stale()  # the collider edit really does invalidate the view
    rig.world.step()
    assert rig.view.inits == inits + 1 and s.scale.missed_steps == 0
    rig.world.step()
    assert rig.view.inits == inits + 1  # once per edit
    rig.m.remove_obstacle("table", token)
    rig.view.go_stale()
    rig.world.step()
    assert rig.view.inits == inits + 2

    assert rig.world.resets == resets  # no world reset on either edit
    assert rig.m._reset_epoch == epoch
    assert rig.log.events == [] or all(e[0] not in ("before", "after") for e in rig.log.events)
    assert s.weld.is_holding() and s.unwelded == []  # suction, arm and the rest are untouched
    assert s.arm._target == [0.1] * 6


# ---------------------------------------------------------------------------
# 4. Model registry consistency: models/__init__.py, meta.json, README
# ---------------------------------------------------------------------------


def registered_models():
    """{model triple: api} for every model the package registers, read from the
    import list in models/__init__.py (another test importing a submodule
    directly does not make it a registered model)."""
    tree = ast.parse((ROOT / "src/isaac_module/models/__init__.py").read_text())
    names = [a.name for node in tree.body if isinstance(node, ast.ImportFrom) and node.level == 1
             for a in node.names]
    out = {}
    for name in names:
        module = importlib.import_module(f"isaac_module.models.{name}")
        for obj in vars(module).values():
            if isinstance(obj, type) and obj.__module__ == module.__name__ and hasattr(obj, "MODEL"):
                out[str(obj.MODEL)] = str(obj.API)
    return out


def meta_models():
    meta = json.loads((ROOT / "meta.json").read_text())
    return meta["models"]


def readme_models():
    """{model: api} from the `## Models` table (other README tables name MuJoCo models)."""
    text = (ROOT / "README.md").read_text()
    section = text.split("\n## Models", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `(viam-labs:isaac-sim:[^`]+)` \| `([^`]+)` \|", section, re.MULTILINE)
    assert len({model for model, _ in rows}) == len(rows), "a model is listed twice in the README table"
    return dict(rows)


def test_registered_models_are_found():
    registered = registered_models()
    assert len(registered) >= 14
    assert "viam-labs:isaac-sim:photo_eye" in registered
    assert registered["viam-labs:isaac-sim:photo_eye"] == "rdk:component:sensor"


def test_every_registered_model_is_in_meta_json_and_vice_versa():
    registered = registered_models()
    meta = {m["model"]: m for m in meta_models()}
    assert len(meta) == len(meta_models()), "a model is listed twice in meta.json"
    assert set(meta) == set(registered), (
        f"only registered: {sorted(set(registered) - set(meta))}; only in meta.json: {sorted(set(meta) - set(registered))}"
    )
    for model, entry in meta.items():
        assert entry["api"] == registered[model], model
        description = entry.get("short_description", "")
        assert description.strip(), f"{model} has no short_description"
        assert len(description) <= 100, f"{model}: short_description is {len(description)} characters (limit 100)"


def test_every_registered_model_is_in_the_readme_table_and_vice_versa():
    registered = registered_models()
    table = readme_models()
    assert set(table) == set(registered), (
        f"only registered: {sorted(set(registered) - set(table))}; only in README: {sorted(set(table) - set(registered))}"
    )
    for model, api in table.items():
        assert api == registered[model].split(":")[-1], model  # the README names the API's subtype


# ---------------------------------------------------------------------------
# 5. Sensors mounted on a wheeled base
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_manager(monkeypatch):
    m = SimManager()
    m.mock = True
    m._booted.set()
    m._sim_thread_id = threading.get_ident()
    m.run = lambda fn, timeout=30.0: fn()
    monkeypatch.setattr(SimManager, "_instance", m)
    return m


def frame_config(name, parent, translation=(60, 0, 20), yaw_deg=None, **attrs):
    cfg = ComponentConfig(name=name, attributes=dict_to_struct({"world": "w", **attrs}))
    cfg.frame.parent = parent
    cfg.frame.translation.x, cfg.frame.translation.y, cfg.frame.translation.z = translation
    if yaw_deg is not None:
        half = math.radians(yaw_deg) / 2
        q = cfg.frame.orientation.quaternion
        q.w, q.x, q.y, q.z = math.cos(half), 0.0, 0.0, math.sin(half)
    return cfg


def axis_of(quat):
    return quat_rotate(quat, (1.0, 0.0, 0.0))


@pytest.mark.parametrize(
    "base_attrs, link",
    [
        ({"asset": "jetbot"}, "chassis"),
        ({"asset": "jackal"}, "base_link"),
        ({"prim_path": "/World/tank", "chassis_link": "body"}, "body"),
    ],
)
def test_range_sensor_and_photo_eye_on_a_wheeled_base_mount_on_the_chassis_link(mock_manager, base_attrs, link):
    mock_manager.create_base("rover", base_attrs)
    root = base_attrs.get("prim_path", "/World/rover")
    chassis = f"{root}/{link}"
    assert mock_manager.base_mount_prim("rover") == chassis

    ranger = IsaacRangeSensor.new(frame_config("front-range", "rover", cone_deg=0), {})
    assert ranger._handle.spec.parent_prim == chassis
    assert ranger._handle.spec.local_position == pytest.approx((0.06, 0.0, 0.02))
    assert axis_of(ranger._handle.spec.local_orientation_wxyz) == pytest.approx((1.0, 0.0, 0.0))  # +X forward

    eye = IsaacPhotoEye.new(frame_config("side-eye", "rover", translation=(0, 100, 30), range_m=0.4), {})
    beam = eye._handle.spec.beam
    assert beam.parent_prim == chassis
    assert eye._handle.spec.exclude_mount is True  # the eye never sees its own base
    assert beam.local_position == pytest.approx((0.0, 0.1, 0.03))
    assert axis_of(beam.local_orientation_wxyz) == pytest.approx((1.0, 0.0, 0.0))


def test_a_yawed_frame_turns_both_sensors_in_the_chassis_axes(mock_manager):
    mock_manager.create_base("rover", {"asset": "jetbot"})
    ranger = IsaacRangeSensor.new(frame_config("left-range", "rover", yaw_deg=90, cone_deg=0), {})
    eye = IsaacPhotoEye.new(frame_config("left-eye", "rover", yaw_deg=90), {})
    for quat in (ranger._handle.spec.local_orientation_wxyz, eye._handle.spec.beam.local_orientation_wxyz):
        assert axis_of(quat) == pytest.approx((0.0, 1.0, 0.0), abs=1e-6)  # +Y is the chassis' left


def test_both_sensors_depend_on_the_base_and_the_world():
    for model, name in ((IsaacRangeSensor, "r"), (IsaacPhotoEye, "e")):
        required, _ = model.validate_config(frame_config(name, "rover"))
        assert list(required) == ["w", "rover"]


def test_a_base_with_no_moving_body_is_an_error_for_both_sensors(mock_manager):
    mock_manager.create_base("bare", {"prim_path": "/World/bare"})
    with pytest.raises(ValueError, match="chassis_link"):
        IsaacRangeSensor.new(frame_config("r", "bare"), {})
    with pytest.raises(ValueError, match="chassis_link"):
        IsaacPhotoEye.new(frame_config("e", "bare"), {})


# ---------------------------------------------------------------------------
# 6. Suction gripper and force_torque on one arm (mock)
# ---------------------------------------------------------------------------


def _config(name, attrs, parent=None):
    cfg = ComponentConfig(name=name, attributes=dict_to_struct(attrs))
    if parent:
        cfg.frame.parent = parent
    return cfg


def test_suction_and_force_torque_share_an_arm_and_a_reset_releases_and_refilters(mock_manager):
    mock_manager._register_props([{"name": "box", "size": 0.1, "position": [0.3, 0.0, 0.23], "mass": 0.5}])
    arm = IsaacArm.new(_config("pick-arm", {"world": "sim-world", "asset": "ur5e", "mock_dof": 6}), {})
    cup = IsaacGripper.new(
        _config("pick-cup", {"world": "sim-world", "arm": "pick-arm", "asset": "suction",
                             "local_orientation_rpy_deg": [180, 0, 0]}), {})
    sensor = IsaacForceTorque.new(
        _config("wrist-ft", {"world": "sim-world", "arm": "pick-arm", "mock_mass_kg": 0.9}, "pick-arm"), {})
    assert arm is not None
    assert set(mock_manager._handles) >= {"pick-arm", "pick-cup", "wrist-ft"}

    async def scenario():
        before = await sensor.get_readings()
        assert before["force"]["z"] == pytest.approx(0.9 * G) and before["tared"] is False
        assert await sensor.do_command({"command": "tare"}) == {"tared": True}
        assert (await sensor.get_readings())["force"]["z"] == pytest.approx(0.0)
        assert await cup.grab() is True
        status = await cup.is_holding_something()
        assert status.is_holding_something is True and status.meta["held_prop"] == "box"
        return sensor._handle

    handle = asyncio.run(scenario())
    assert handle._filtered is not None  # the read above left filter state behind

    mock_manager.reset()  # the world's reset command
    assert handle._filtered is None
    assert (asyncio.run(cup.is_holding_something())).is_holding_something is False
    reading = asyncio.run(sensor.get_readings())
    assert reading["tared"] is True  # a reset restarts the filter and keeps the tare
    assert reading["force"]["z"] == pytest.approx(0.0)
    assert asyncio.run(cup.grab()) is True  # the cup is usable again afterwards


def test_world_reset_clears_the_force_torque_filter_state_with_a_held_part(mock_manager):
    mock_manager._register_props([{"name": "box", "size": 0.1, "position": [0.3, 0.0, 0.23], "mass": 0.5}])
    IsaacArm.new(_config("pick-arm", {"world": "sim-world", "asset": "ur5e", "mock_dof": 6}), {})
    cup = IsaacGripper.new(
        _config("pick-cup", {"world": "sim-world", "arm": "pick-arm", "asset": "suction",
                             "local_orientation_rpy_deg": [180, 0, 0]}), {})
    sensor = IsaacForceTorque.new(_config("wrist-ft", {"world": "sim-world", "arm": "pick-arm"}, "pick-arm"), {})
    assert asyncio.run(cup.grab()) is True
    asyncio.run(sensor.get_readings())
    handle = sensor._handle
    assert handle._filtered is not None
    mock_manager.reset()
    assert handle._filtered is None  # dropped by the hook; nothing has read since
    assert asyncio.run(cup.is_holding_something()).is_holding_something is False
