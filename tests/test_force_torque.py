import asyncio
import math
from types import SimpleNamespace

import numpy as np
import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module import force_torque as ft
from isaac_module.force_torque import (
    ForceTorqueHandle,
    ForceTorqueSpec,
    JointFrame,
    frame_between,
    isaac_source,
    wrench_in_ee_frame,
)
from isaac_module.models.arm import IsaacArm
from isaac_module.models.force_torque import IsaacForceTorque
from isaac_module.sim_manager import IsaacArmHandle, SimManager
from isaac_module.spatial import quat_from_axis_angle

G = ft.GRAVITY_M_S2


def _config(name: str, attrs: dict, parent: str | None = None) -> ComponentConfig:
    config = ComponentConfig(name=name, attributes=dict_to_struct(attrs))
    if parent:
        config.frame.parent = parent
    return config


@pytest.fixture
def manager(monkeypatch):
    value = SimManager()
    value.mock = True
    value._booted.set()
    monkeypatch.setattr(SimManager, "_instance", value)
    return value


def _arm():
    return IsaacArm.new(
        _config("pick-arm", {"world": "sim-world", "asset": "ur5e", "mock_dof": 6}), {}
    )


def _sensor(extra=None, parent="pick-arm"):
    attrs = {"world": "sim-world", "arm": "pick-arm"}
    attrs.update(extra or {})
    return IsaacForceTorque.new(_config("wrist-ft", attrs, parent), {})


def _read(sensor):
    return asyncio.run(sensor.get_readings())


# --- config -----------------------------------------------------------------


def test_validate_returns_dependencies():
    config = _config("ft", {"world": "w", "arm": "a"}, parent="a")
    assert IsaacForceTorque.validate_config(config) == (["w", "a"], [])


def test_arm_defaults_to_frame_parent():
    config = _config("ft", {"world": "w"}, parent="a")
    assert IsaacForceTorque.validate_config(config) == (["w", "a"], [])


@pytest.mark.parametrize(
    "attrs, parent, match",
    [
        ({"arm": "a"}, "a", "world"),
        ({"world": "w"}, None, "arm"),
        ({"world": "w"}, "world", "arm"),
        ({"world": "w", "arm": "a"}, "other", "frame.parent"),
        ({"world": "w", "arm": "a"}, "remote:other", "frame.parent"),
        ({"world": "w", "arm": "a", "filter_s": -1}, "a", "filter_s"),
        ({"world": "w", "arm": "a", "filter_s": "x"}, "a", "filter_s"),
        ({"world": "w", "arm": "a", "force_noise_n": -0.1}, "a", "force_noise_n"),
        ({"world": "w", "arm": "a", "torque_noise_nm": -1}, "a", "torque_noise_nm"),
        ({"world": "w", "arm": "a", "seed": -1}, "a", "seed"),
        ({"world": "w", "arm": "a", "seed": 1.5}, "a", "seed"),
        ({"world": "w", "arm": "a", "joint": 3}, "a", "joint"),
        ({"world": "w", "arm": "a", "mock_mass_kg": -2}, "a", "mock_mass_kg"),
    ],
)
def test_validate_rejects(attrs, parent, match):
    with pytest.raises(ValueError, match=match):
        IsaacForceTorque.validate_config(_config("ft", attrs, parent))


def test_spec_defaults():
    spec = ForceTorqueSpec.from_attrs({"arm": "a"})
    assert (spec.filter_s, spec.force_noise_n, spec.torque_noise_nm, spec.seed) == (
        0.02,
        0.0,
        0.0,
        0,
    )


# --- frame transform and sign ------------------------------------------------


def test_hanging_mass_reads_weight_along_plus_z():
    # Flange facing down: ee z = world -z. The arm holds the mass up, so the
    # incoming joint force in world is (0, 0, +m g); in the ee frame -m g on z.
    m = 1.5
    wrench = wrench_in_ee_frame((0, 0, -m * G, 0, 0, 0), (1, 0, 0, 0), (0, 0, 0))
    assert wrench[:3] == pytest.approx((0, 0, m * G))
    assert wrench[3:] == pytest.approx((0, 0, 0))


def test_joint_frame_rotation_is_applied():
    # joint frame x is the ee frame's z: a force along joint -x is ee -z
    rotation = quat_from_axis_angle((0, 1, 0), -math.pi / 2)  # x -> z
    wrench = wrench_in_ee_frame((-10, 0, 0, 0, 0, 0), rotation, (0, 0, 0))
    assert wrench[:3] == pytest.approx((0, 0, 10))


def test_torque_is_moved_to_the_ee_origin():
    # a mass m at r in the ee frame, weight W = (0, 0, m g) pushes the flange;
    # the joint sits 5 cm behind the ee origin. Statics at the joint frame:
    # incoming force balances W and incoming torque balances (r - d) x W.
    m, r, d = 2.0, (0.1, 0.02, 0.0), (0.0, 0.0, -0.05)
    weight = (0.0, 0.0, m * G)
    arm = tuple(r[i] - d[i] for i in range(3))
    moment = ft._cross(arm, weight)
    incoming = (*(-w for w in weight), *(-v for v in moment))
    wrench = wrench_in_ee_frame(incoming, (1, 0, 0, 0), d)
    assert wrench[:3] == pytest.approx(weight)
    assert wrench[3:] == pytest.approx(ft._cross(r, weight))


def test_frame_between_places_the_ee_in_the_joint_frame():
    turn = quat_from_axis_angle((0, 0, 1), math.pi / 2)
    frame = frame_between(
        (1.0, 0.0, 0.0), (1, 0, 0, 0), (1.0, 0.0, -0.1), turn, "wrist_3_link"
    )
    assert frame.link == "wrist_3_link"
    # the ee is turned 90 deg about z, so world +x is ee -y
    assert frame.origin == pytest.approx((0.0, 0.0, 0.1))
    x_in_ee = ft.quat_rotate(frame.rotation, (1.0, 0.0, 0.0))
    assert x_in_ee == pytest.approx((0.0, -1.0, 0.0))


# --- filter, noise, tare -----------------------------------------------------


class _Sim:
    """Stands in for the sim: run() calls through, with a settable clock."""

    def __init__(self):
        self.t = 0.0
        self.wrench = (0.0,) * 6

    def run(self, fn, timeout=None):
        return fn()

    def source(self):
        return self.wrench, self.t


def _handle(sim, **attrs):
    spec = ForceTorqueSpec.from_attrs({"arm": "a", **attrs})
    return ForceTorqueHandle(sim, spec, sim.source)


def test_filter_step_response():
    sim = _Sim()
    handle = _handle(sim, filter_s=0.1)
    assert handle.readings()["force"]["z"] == 0.0
    sim.wrench, sim.t = (0, 0, 10.0, 0, 0, 0), 0.1
    z = handle.readings()["force"]["z"]
    assert z == pytest.approx(10.0 * (1 - math.exp(-1.0)))
    sim.t = 0.2
    z2 = handle.readings()["force"]["z"]
    assert z2 == pytest.approx(10.0 - (10.0 - z) * math.exp(-1.0))
    sim.t = 100.0
    assert handle.readings()["force"]["z"] == pytest.approx(10.0)


def test_no_time_passing_does_not_move_the_filter():
    sim = _Sim()
    handle = _handle(sim, filter_s=0.1)
    handle.readings()
    sim.wrench = (0, 0, 10.0, 0, 0, 0)
    assert handle.readings()["force"]["z"] == 0.0


def test_filter_zero_is_raw():
    sim = _Sim()
    handle = _handle(sim, filter_s=0)
    handle.readings()
    sim.wrench, sim.t = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0), 0.001
    reading = handle.readings()
    assert reading["force"] == {"x": 1.0, "y": 2.0, "z": 3.0}
    assert reading["torque"] == {"x": 4.0, "y": 5.0, "z": 6.0}


def test_noise_is_reproducible_with_seed_and_scaled():
    def samples(seed):
        handle = _handle(
            _Sim(), filter_s=0, force_noise_n=0.5, torque_noise_nm=0.01, seed=seed
        )
        return [handle.readings() for _ in range(2000)]

    a, b, c = samples(7), samples(7), samples(8)
    assert a == b
    assert a != c
    force = np.array([[r["force"][k] for k in "xyz"] for r in a])
    torque = np.array([[r["torque"][k] for k in "xyz"] for r in a])
    assert force.std() == pytest.approx(0.5, rel=0.1)
    assert torque.std() == pytest.approx(0.01, rel=0.1)
    assert abs(force.mean()) < 0.05


def test_tare_and_untare():
    sim = _Sim()
    sim.wrench = (1.0, 0.0, 12.0, 0.0, 0.5, 0.0)
    handle = _handle(sim, filter_s=0)
    assert handle.readings()["tared"] is False
    handle.tare()
    zeroed = handle.readings()
    assert zeroed["tared"] is True
    assert zeroed["force"] == {"x": 0.0, "y": 0.0, "z": 0.0}
    assert zeroed["torque"]["y"] == 0.0
    sim.wrench = (1.0, 0.0, 15.0, 0.0, 0.5, 0.0)
    assert handle.readings()["force"]["z"] == pytest.approx(3.0)
    handle.untare()
    back = handle.readings()
    assert back["tared"] is False
    assert back["force"]["z"] == 15.0


def test_tare_excludes_noise():
    handle = _handle(_Sim(), filter_s=0, force_noise_n=1.0, seed=3)
    handle.tare()
    assert handle._tare == (0.0,) * 6


# --- the resource, in mock mode ----------------------------------------------


def test_readings_keys_and_mock_weight(manager):
    _arm()
    sensor = _sensor({"mock_mass_kg": 0.9})
    reading = _read(sensor)
    assert set(reading) == {"force", "torque", "tared"}
    assert set(reading["force"]) == set(reading["torque"]) == {"x", "y", "z"}
    assert reading["force"]["z"] == pytest.approx(0.9 * G)
    assert reading["force"]["x"] == reading["torque"]["z"] == 0.0


def test_mock_default_is_zero_wrench(manager):
    _arm()
    reading = _read(_sensor())
    assert reading["force"] == {"x": 0.0, "y": 0.0, "z": 0.0}
    assert reading["tared"] is False


def test_arm_taken_from_frame_parent(manager):
    _arm()
    config = _config("wrist-ft", {"world": "sim-world"}, parent="pick-arm")
    assert _read(IsaacForceTorque.new(config, {}))["tared"] is False


def test_error_before_the_arm_exists(manager):
    with pytest.raises(ValueError, match="not attached"):
        _sensor()


def test_do_command_tare_untare(manager):
    _arm()
    sensor = _sensor({"mock_mass_kg": 1.0, "filter_s": 0})
    assert asyncio.run(sensor.do_command({"command": "tare"})) == {"tared": True}
    reading = _read(sensor)
    assert reading["tared"] is True
    assert reading["force"]["z"] == pytest.approx(0.0)
    assert asyncio.run(sensor.do_command({"command": "untare"})) == {"tared": False}
    assert _read(sensor)["force"]["z"] == pytest.approx(G)
    with pytest.raises(ValueError, match="unknown"):
        asyncio.run(sensor.do_command({"command": "nope"}))


def test_reconfigure_restarts_the_sensor(manager):
    _arm()
    sensor = _sensor({"mock_mass_kg": 1.0})
    asyncio.run(sensor.do_command({"command": "tare"}))
    sensor.reconfigure(
        _config("wrist-ft", {"world": "sim-world", "arm": "pick-arm"}, "pick-arm"), {}
    )
    assert _read(sensor)["tared"] is False


def test_close_forgets_the_handle(manager):
    _arm()
    sensor = _sensor()
    asyncio.run(sensor.close())
    assert "wrist-ft" not in manager._handles
    with pytest.raises(RuntimeError, match="not attached"):
        _read(sensor)


# --- the Isaac source, with a fake articulation --------------------------------


WRIST = "/World/arm/wrist_3_link"
PATHS = ["/World/arm/base_link"] + [f"/World/arm/link{i}" for i in range(1, 6)] + [WRIST]


class _FakeArticulation:
    """Six links (row 0 is the base link's incoming joint), the last one
    named wrist_3_link, carrying a wrench in its joint frame."""

    def __init__(self, wrench):
        self.dof_names = [f"j{i}" for i in range(6)]
        self.rows = np.zeros((7, 6))
        self.rows[6] = wrench
        self.forces_available = True
        self._articulation_view = SimpleNamespace(link_paths=list(PATHS))

    def get_measured_joint_forces(self):
        return self.rows if self.forces_available else None


def _isaac_sim(art, current_time=0.0):
    arm = IsaacArmHandle(SimpleNamespace(run=lambda fn, timeout=None: fn()), art, None, "/World/arm")
    sim = SimpleNamespace(
        _handles={"pick-arm": ({}, arm)},
        world=SimpleNamespace(
            current_time=current_time, is_playing=lambda: art.forces_available
        ),
        run=lambda fn, timeout=None: fn(),
    )
    return sim


def test_isaac_source_hanging_gripper_reads_weight_plus_z():
    m = 2.0
    # tool pointing down: ee z is world down. The joint frame is the link's
    # body frame with its z up (the opposite of ee z); the arm holds the mass up.
    flip = quat_from_axis_angle((1, 0, 0), math.pi)
    art = _FakeArticulation((0, 0, m * G, 0, 0, 0))
    sim = _isaac_sim(art, current_time=1.5)
    frames = []

    def resolve(arm, joint, paths):
        frames.append(joint)
        return JointFrame(WRIST, flip)

    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm", "filter_s": 0})
    handle = ForceTorqueHandle(sim, spec, isaac_source(sim, spec, resolve))
    reading = handle.readings()
    assert reading["force"]["z"] == pytest.approx(m * G)
    assert reading["force"]["x"] == pytest.approx(0.0, abs=1e-9)
    assert frames == [None]
    # the frame is resolved once, the wrench read afresh each time
    art.rows[6] = (0, 0, 2 * m * G, 0, 0, 0)
    assert handle.readings()["force"]["z"] == pytest.approx(2 * m * G)
    assert frames == [None]
    assert handle._filtered_t == 1.5


def test_isaac_source_errors_when_the_arm_is_gone():
    art = _FakeArticulation((0,) * 6)
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm"})
    handle = ForceTorqueHandle(
        sim, spec, isaac_source(sim, spec, lambda arm, joint, paths: JointFrame(WRIST))
    )
    del sim._handles["pick-arm"]
    with pytest.raises(RuntimeError, match="not attached"):
        handle.readings()


def test_create_force_torque_names_a_missing_arm_in_isaac_mode(manager):
    manager.mock = False
    with pytest.raises(ValueError, match="not attached"):
        manager.create_force_torque("ft", {"arm": "nope", "world": "w"})


# --- review fixes -------------------------------------------------------------


def test_remote_frame_parent_uses_the_resource_name():
    config = _config("ft", {"world": "w"}, parent="remote:a")
    assert IsaacForceTorque.validate_config(config) == (["w", "a"], [])
    config = _config("ft", {"world": "w", "arm": "a"}, parent="rem:ote:a")
    assert IsaacForceTorque.validate_config(config) == (["w", "a"], [])


def test_unnormalised_frame_quaternion_is_not_identity():
    config = _config("ft", {"world": "w", "arm": "a"}, "a")
    q = config.frame.orientation.quaternion
    q.w, q.x, q.y, q.z = 1.0, 0.5, 0.0, 0.0
    with pytest.raises(ValueError, match="no translation or orientation"):
        IsaacForceTorque.validate_config(config)


def test_frame_with_translation_or_orientation_is_rejected():
    config = _config("ft", {"world": "w", "arm": "a"}, "a")
    config.frame.translation.z = 50
    with pytest.raises(ValueError, match="no translation or orientation"):
        IsaacForceTorque.validate_config(config)
    config = _config("ft", {"world": "w", "arm": "a"}, "a")
    config.frame.orientation.vector_degrees.z = 1
    config.frame.orientation.vector_degrees.theta = 90
    with pytest.raises(ValueError, match="no translation or orientation"):
        IsaacForceTorque.validate_config(config)
    # the identity viam-server fills in is fine
    config = _config("ft", {"world": "w", "arm": "a"}, "a")
    config.frame.orientation.vector_degrees.z = 1
    assert IsaacForceTorque.validate_config(config) == (["w", "a"], [])


def test_rewinding_clock_restarts_the_filter():
    sim = _Sim()
    sim.wrench, sim.t = (0, 0, 10.0, 0, 0, 0), 5.0
    handle = _handle(sim, filter_s=0.1)
    assert handle.readings()["force"]["z"] == 10.0
    # world.reset(): time goes back to ~0 and the wrench is different
    sim.wrench, sim.t = (0, 0, 2.0, 0, 0, 0), 0.0
    assert handle.readings()["force"]["z"] == 2.0
    handle.tare()
    assert handle._tare[2] == 2.0
    sim.t = 0.05
    sim.wrench = (0, 0, 4.0, 0, 0, 0)
    assert handle.readings()["force"]["z"] == pytest.approx(
        4.0 - 2.0 - (4.0 - 2.0) * math.exp(-0.5)
    )


def test_on_world_reset_clears_the_filter_not_the_tare():
    sim = _Sim()
    sim.wrench = (0, 0, 10.0, 0, 0, 0)
    handle = _handle(sim, filter_s=0.1)
    handle.tare()
    handle.on_world_reset()
    assert handle._filtered is None
    sim.wrench = (0, 0, 13.0, 0, 0, 0)
    assert handle.readings()["force"]["z"] == pytest.approx(3.0)


class _Stepper:
    """A fake sim whose physics steps call the registered callbacks."""

    mock = False

    def __init__(self):
        self.t = 0.0
        self.wrench = (0.0,) * 6
        self.callbacks = {}
        self.world = SimpleNamespace(
            add_physics_callback=self.callbacks.__setitem__,
            remove_physics_callback=self.callbacks.pop,
        )
        self.runs = 0

    def run(self, fn, timeout=None):
        self.runs += 1
        return fn()

    def source(self):
        return self.wrench, self.t

    def step(self, dt=0.01):
        self.t += dt
        for callback in list(self.callbacks.values()):
            callback(dt)


def test_filter_runs_per_physics_step_and_reads_do_not_sample():
    sim = _Stepper()
    spec = ForceTorqueSpec.from_attrs({"arm": "a", "filter_s": 0.05})
    handle = ForceTorqueHandle(sim, spec, sim.source, "ft_cb")
    handle.attach()
    sim.step()  # first sample seeds the filter at zero
    sim.wrench = (0, 0, 10.0, 0, 0, 0)
    for _ in range(10):
        sim.step(0.01)
    expected = 10.0 * (1 - math.exp(-0.1 / 0.05))
    runs = sim.runs
    assert handle.readings()["force"]["z"] == pytest.approx(expected)
    assert handle.readings()["force"]["z"] == pytest.approx(expected)
    assert sim.runs == runs  # reads never hop to the sim thread
    handle.close()
    assert "ft_cb" not in sim.callbacks
    handle.close()


def test_filter_zero_is_the_latest_raw_step_value():
    sim = _Stepper()
    spec = ForceTorqueSpec.from_attrs({"arm": "a", "filter_s": 0})
    handle = ForceTorqueHandle(sim, spec, sim.source, "ft_cb")
    handle.attach()
    sim.wrench = (0, 0, 3.0, 0, 0, 0)
    sim.step()
    sim.wrench = (0, 0, 7.0, 0, 0, 0)
    sim.step()
    assert handle.readings()["force"]["z"] == 7.0


def test_first_read_samples_when_no_step_has_run_and_after_reset():
    sim = _Stepper()
    sim.wrench = (0, 0, 5.0, 0, 0, 0)
    spec = ForceTorqueSpec.from_attrs({"arm": "a", "filter_s": 0.05})
    handle = ForceTorqueHandle(sim, spec, sim.source, "ft_cb")
    handle.attach()
    assert handle.readings()["force"]["z"] == 5.0
    sim.step()
    sim.wrench, sim.t = (0, 0, 1.0, 0, 0, 0), 0.0  # reset, paused: no step yet
    handle.on_world_reset()
    assert handle.readings()["force"]["z"] == 1.0


def test_step_errors_surface_on_read_and_clear_on_recovery():
    sim = _Stepper()
    spec = ForceTorqueSpec.from_attrs({"arm": "a", "filter_s": 0})
    calls = {"fail": False}

    def source():
        if calls["fail"]:
            raise RuntimeError("no physics view")
        return sim.source()

    handle = ForceTorqueHandle(sim, spec, source, "ft_cb")
    handle.attach()
    sim.step()
    calls["fail"] = True
    sim.step()  # must not raise into the physics step
    with pytest.raises(RuntimeError, match="no physics view"):
        handle.readings()
    calls["fail"] = False
    sim.step()
    handle.readings()


def test_reset_world_clears_force_torque_filters(manager):
    manager.mock = False
    handle = ForceTorqueHandle(manager, ForceTorqueSpec.from_attrs({"arm": "a"}), lambda: ((0.0,) * 6, 0.0))
    handle._filtered = [1.0] * 6
    manager._handles["ft"] = ({}, handle)
    manager.world = SimpleNamespace(reset=lambda: None)
    manager._restore_shared_base_gains = lambda: None
    manager._reset_world()
    assert handle._filtered is None


def test_stopped_sim_raises_a_clear_error():
    art = _FakeArticulation((0,) * 6)
    art.forces_available = False
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm"})
    handle = ForceTorqueHandle(
        sim, spec, isaac_source(sim, spec, lambda arm, joint, paths: JointFrame(WRIST))
    )
    with pytest.raises(RuntimeError, match="not running"):
        handle.readings()


def test_stopped_sim_error_comes_before_the_link_paths_lookup():
    art = _FakeArticulation((0,) * 6)
    art.forces_available = False
    art._articulation_view = SimpleNamespace()  # a stopped sim has no link paths yet
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm"})
    handle = ForceTorqueHandle(
        sim, spec, isaac_source(sim, spec, lambda arm, joint, paths: JointFrame(WRIST))
    )
    with pytest.raises(RuntimeError, match="not running"):
        handle.readings()


def test_isaac_construction_requires_an_end_effector_prim(manager):
    manager.mock = False
    arm = IsaacArmHandle(SimpleNamespace(), _FakeArticulation((0,) * 6), None, "/World/arm")
    manager._handles["pick-arm"] = ({}, arm)
    with pytest.raises(ValueError, match="end_effector_prim"):
        manager.create_force_torque("ft", {"arm": "pick-arm", "world": "w"})


def test_link_row_is_by_path_with_duplicate_leaf_names():
    paths = ["/World/arm/base_link", "/World/arm/wrist_3_link", "/World/gripper/base_link"]
    assert ft.link_row(paths, "/World/gripper/base_link") == 2
    assert ft.link_row(paths, "/World/arm/base_link") == 0
    with pytest.raises(ValueError, match="not in the arm's articulation"):
        ft.link_row(paths, "/World/other/base_link")
    # and the source reads that row
    art = _FakeArticulation((0,) * 6)
    art._articulation_view.link_paths = paths
    art.rows = np.zeros((3, 6))
    art.rows[2] = (0, 0, -3.0, 0, 0, 0)
    art.rows[0] = (0, 0, -99.0, 0, 0, 0)
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm", "filter_s": 0})
    handle = ForceTorqueHandle(
        sim,
        spec,
        isaac_source(
            sim, spec, lambda arm, joint, p: JointFrame("/World/gripper/base_link")
        ),
    )
    assert handle.readings()["force"]["z"] == pytest.approx(3.0)


def test_isaac_source_re_resolves_when_the_links_change():
    art = _FakeArticulation((0,) * 6)
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm", "filter_s": 0})
    seen = []

    def resolve(arm, joint, paths):
        seen.append(len(paths))
        return JointFrame(paths[-1])

    handle = ForceTorqueHandle(sim, spec, isaac_source(sim, spec, resolve))
    handle.readings()
    handle.readings()
    assert seen == [7]
    art._articulation_view.link_paths = PATHS + ["/World/gripper/base_link"]
    art.rows = np.zeros((8, 6))
    handle.readings()
    assert seen == [7, 8]


# --- usd_joint_frame, against a stand-in for pxr ----------------------------


class _Attr:
    def __init__(self, value):
        self.value = value

    def Get(self):
        return self.value


class _Rel:
    def __init__(self, target):
        self.target = target

    def GetTargets(self):
        return [self.target] if self.target else []


class _Prim:
    def __init__(self, path, kinds=(), body0=None, body1=None, rot=(1, 0, 0, 0), pos=(0, 0, 0)):
        self.path, self.kinds = path, set(kinds)
        self.body0, self.body1, self.rot, self.pos = body0, body1, rot, pos
        self.children = []

    def GetName(self):
        return self.path.rsplit("/", 1)[-1]

    def IsA(self, kind):
        return kind in self.kinds

    def GetStage(self):
        return self.stage


class _Quat:
    def __init__(self, q):
        self.q = q

    def GetReal(self):
        return self.q[0]

    def GetImaginary(self):
        return self.q[1:]


@pytest.fixture
def fake_pxr(monkeypatch):
    import sys
    import types

    class Joint:
        def __init__(self, prim):
            self.prim = prim

        def GetBody0Rel(self):
            return _Rel(self.prim.body0)

        def GetBody1Rel(self):
            return _Rel(self.prim.body1)

        def GetLocalRot1Attr(self):
            return _Attr(_Quat(self.prim.rot))

        def GetLocalPos1Attr(self):
            return _Attr(self.prim.pos)

    class FixedJoint(Joint):
        pass

    class PrimRange:
        def __init__(self, root):
            self.items = list(root.stage.prims)

        def __iter__(self):
            return iter(self.items)

    pxr = types.ModuleType("pxr")
    usd = types.SimpleNamespace(PrimRange=PrimRange)
    physics = types.SimpleNamespace(Joint=Joint, FixedJoint=FixedJoint)
    pxr.Usd, pxr.UsdPhysics = usd, physics
    monkeypatch.setitem(sys.modules, "pxr", pxr)
    return physics


def _fake_stage(prims, poses, ee_pose, joint_names=("wrist_3_joint",)):
    stage = SimpleNamespace(prims=prims, GetPseudoRoot=lambda: SimpleNamespace(stage=stage))
    for prim in prims:
        prim.stage = stage
    root = SimpleNamespace(GetStage=lambda: stage, stage=stage)
    xform_kwargs = []

    def xform(path, **kwargs):
        xform_kwargs.append(kwargs)
        return SimpleNamespace(get_world_pose=lambda: poses[path])

    isaac = SimpleNamespace(
        get_prim_at_path=lambda path: root,
        SingleXFormPrim=xform,
        xform_kwargs=xform_kwargs,
    )
    arm = SimpleNamespace(
        _sim=SimpleNamespace(_isaac=isaac),
        _prim_path="/World/arm",
        _ee=SimpleNamespace(get_world_pose=lambda: ee_pose),
        joint_names=lambda: joint_names,
    )
    return arm


def test_usd_joint_frame_applies_local_rot1_and_pos1(fake_pxr):
    turn = quat_from_axis_angle((0, 0, 1), math.pi / 2)
    joint = _Prim(
        "/World/arm/wrist_3_joint",
        {fake_pxr.Joint},
        body0="/World/arm/wrist_2_link",
        body1=WRIST,
        rot=turn,
        pos=(0.0, 0.0, 0.1),
    )
    arm = _fake_stage(
        [joint],
        {WRIST: ((1.0, 0.0, 0.0), (1, 0, 0, 0))},
        ((1.0, 0.0, 0.3), (1, 0, 0, 0)),
    )
    frame = ft.usd_joint_frame(arm, None, PATHS)
    assert frame.link == WRIST
    # joint frame at (1, 0, 0.1) turned 90 deg about z; it sits 0.2 below the ee
    assert frame.origin == pytest.approx((0.0, 0.0, -0.2))
    assert frame.rotation == pytest.approx(turn)


def test_usd_joint_frame_defaults_to_the_gripper_mount(fake_pxr):
    gripper = "/World/robotiq/base_link"
    wrist = _Prim(
        "/World/arm/wrist_3_joint", {fake_pxr.Joint}, body0="/World/arm/wrist_2_link", body1=WRIST
    )
    mount = _Prim(
        "/World/robotiq/WristFixedJoint",
        {fake_pxr.Joint, fake_pxr.FixedJoint},
        body0=WRIST,
        body1=gripper,
        pos=(0.0, 0.0, 0.0),
    )
    other = _Prim(
        "/World/camera/MountJoint",
        {fake_pxr.Joint, fake_pxr.FixedJoint},
        body0=WRIST,
        body1="/World/camera/base_link",
    )
    poses = {
        WRIST: ((0, 0, 1.0), (1, 0, 0, 0)),
        gripper: ((0, 0, 1.1), (1, 0, 0, 0)),
    }
    arm = _fake_stage([wrist, other, mount], poses, ((0, 0, 1.1), (1, 0, 0, 0)))
    paths = [*PATHS, gripper]
    assert ft.usd_joint_frame(arm, None, paths).link == gripper
    # an explicit joint wins; no mount in the articulation falls back to the wrist
    assert ft.usd_joint_frame(arm, "wrist_3_joint", paths).link == WRIST
    assert ft.usd_joint_frame(arm, None, PATHS).link == WRIST
    with pytest.raises(ValueError, match="not found"):
        ft.usd_joint_frame(arm, "nope", paths)


def test_joint_body_pose_read_does_not_reset_xform_properties(fake_pxr):
    # the default rewrites xform ops on a physics body while playing, which
    # invalidates PhysX tensor views (see PR #74)
    wrist = _Prim(
        "/World/arm/wrist_3_joint", {fake_pxr.Joint}, body0="/World/arm/wrist_2_link", body1=WRIST
    )
    poses = {WRIST: ((0, 0, 1.0), (1, 0, 0, 0))}
    arm = _fake_stage([wrist], poses, ((0, 0, 1.0), (1, 0, 0, 0)))
    ft.usd_joint_frame(arm, "wrist_3_joint", PATHS)
    kwargs = arm._sim._isaac.xform_kwargs
    assert kwargs
    assert all(k == {"reset_xform_properties": False} for k in kwargs)


def _mount_world(fake_pxr, mounts):
    """mounts: [(joint name, body0, body1)] fixed joints beside the wrist joint."""
    wrist = _Prim(
        "/World/arm/wrist_3_joint", {fake_pxr.Joint}, body0="/World/arm/wrist_2_link", body1=WRIST
    )
    prims = [wrist] + [
        _Prim(f"/World/x/{n}", {fake_pxr.Joint, fake_pxr.FixedJoint}, body0=b0, body1=b1)
        for n, b0, b1 in mounts
    ]
    poses = {b: ((0, 0, 1.0), (1, 0, 0, 0)) for b in {WRIST, *(m[2] for m in mounts)}}
    return _fake_stage(prims, poses, ((0, 0, 1.0), (1, 0, 0, 0)))


def test_mount_is_found_through_an_adapter_plate(fake_pxr):
    plate, gripper = "/World/x/plate", "/World/x/gripper"
    arm = _mount_world(
        fake_pxr, [("AdapterJoint", WRIST, plate), ("GripperJoint", plate, gripper)]
    )
    # nearest fixed joint in the articulation wins
    assert ft.usd_joint_frame(arm, None, [*PATHS, plate, gripper]).link == plate
    # only the far link is in the articulation: still found, transitively
    assert ft.usd_joint_frame(arm, None, [*PATHS, gripper]).link == gripper


def test_ambiguous_mounts_warn_and_name_the_joint_attribute(fake_pxr, monkeypatch):
    a, b = "/World/x/a", "/World/x/b"
    arm = _mount_world(fake_pxr, [("CamMount", WRIST, a), ("ToolMount", WRIST, b)])
    warnings, infos = [], []
    monkeypatch.setattr(ft.LOGGER, "warning", lambda msg, *args: warnings.append(msg % args))
    monkeypatch.setattr(ft.LOGGER, "info", lambda msg, *args: infos.append(msg % args))
    assert ft.usd_joint_frame(arm, None, [*PATHS, a, b]).link == a
    assert len(warnings) == 1 and "`joint`" in warnings[0] and "CamMount" in warnings[0]
    assert infos and "measuring joint" in infos[-1]


def test_falling_back_to_the_last_joint_is_logged(fake_pxr, monkeypatch):
    arm = _mount_world(fake_pxr, [("ToolMount", "/World/x/elsewhere", "/World/x/b")])
    infos = []
    monkeypatch.setattr(ft.LOGGER, "info", lambda msg, *args: infos.append(msg % args))
    assert ft.usd_joint_frame(arm, None, [*PATHS, "/World/x/b"]).link == WRIST
    assert any("last arm joint" in m for m in infos)


# --- review fixes ------------------------------------------------------------


@pytest.mark.parametrize("user", [True, False])
def test_on_world_reset_accepts_the_user_keyword(user):
    sim = _Sim()
    sim.wrench = (0, 0, 10.0, 0, 0, 0)
    handle = _handle(sim, filter_s=0.1)
    handle.readings()
    handle.on_world_reset(user=user)
    assert handle._filtered is None
    handle.on_world_reset()


def test_reset_between_the_ready_check_and_the_copy_does_not_empty_the_read():
    sim = _Sim()
    sim.wrench = (0, 0, 10.0, 0, 0, 0)
    handle = _handle(sim, filter_s=0.1)
    handle.readings()
    handle._attached = True
    real_lock = handle._lock

    class RacingLock:
        """Fires a world reset right after the first lock release."""

        fired = False

        def __enter__(self):
            real_lock.acquire()

        def __exit__(self, *exc):
            real_lock.release()
            if not RacingLock.fired:
                RacingLock.fired = True
                handle.on_world_reset()

    handle._lock = RacingLock()
    assert handle.readings()["force"]["z"] == pytest.approx(10.0)
    handle._lock = real_lock
    handle.tare()
    assert handle._tare is not None and len(handle._tare) == 6


def test_a_failed_joint_lookup_is_resolved_once_until_the_links_change():
    art = _FakeArticulation((0,) * 6)
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm", "filter_s": 0})
    calls = []

    def resolve(arm, joint, paths):
        calls.append(len(paths))
        raise ft.JointLookupError("joint 'nope' not found")

    read = isaac_source(sim, spec, resolve)
    for _ in range(5):
        with pytest.raises(ValueError, match="not found"):
            read()
    assert calls == [7]
    art._articulation_view.link_paths = PATHS + ["/World/gripper/base_link"]
    with pytest.raises(ValueError, match="not found"):
        read()
    assert calls == [7, 8]


def _tb_depth(exc):
    depth, tb = 0, exc.__traceback__
    while tb is not None:
        depth, tb = depth + 1, tb.tb_next
    return depth


def test_cached_lookup_failure_does_not_grow_the_traceback():
    art = _FakeArticulation((0,) * 6)
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm", "filter_s": 0})

    def resolve(arm, joint, paths):
        raise ft.JointLookupError("joint 'nope' not found")

    read = isaac_source(sim, spec, resolve)
    caught = []
    for _ in range(300):
        with pytest.raises(ValueError, match="not found") as info:
            read()
        caught.append(_tb_depth(info.value))
    # a re-raised stored exception would reach depth ~600 here
    assert max(caught) <= caught[0] + 1


def _failing_resolver(state, calls):
    def resolve(arm, joint, paths):
        calls.append(1)
        if state["broken"]:
            raise RuntimeError("pose read failed")
        return JointFrame(paths[-1])

    return resolve


def test_other_lookup_errors_are_retried_with_a_backoff():
    art = _FakeArticulation((0,) * 6)
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm", "filter_s": 0})
    state, calls = {"broken": True}, []
    read = isaac_source(sim, spec, _failing_resolver(state, calls))
    errors = []
    for _ in range(1000):
        with pytest.raises(RuntimeError, match="pose read") as info:
            read()
        errors.append(info.value)
    # tries at reads 1, 3, 7, ... then every 61st: O(log N) until the cap
    assert len(calls) < 30
    # reads during a backoff raise a fresh, shallow exception
    assert len({id(e) for e in errors}) == 1000
    assert max(_tb_depth(e) for e in errors) <= 3


def test_lookup_recovers_within_the_backoff_cap():
    art = _FakeArticulation((0,) * 6)
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm", "filter_s": 0})
    state, calls = {"broken": True}, []
    read = isaac_source(sim, spec, _failing_resolver(state, calls))
    for _ in range(500):
        with pytest.raises(RuntimeError):
            read()
    state["broken"] = False
    failed = 0
    while True:
        try:
            read()
            break
        except RuntimeError:
            failed += 1
    assert failed <= ft._MAX_BACKOFF
    # success resets the backoff: a later failure starts again at one read
    read.reset_cache()
    state["broken"] = True
    with pytest.raises(RuntimeError):
        read()
    state["broken"] = False
    with pytest.raises(RuntimeError):
        read()
    read()


def test_world_reset_clears_the_backoff():
    art = _FakeArticulation((0,) * 6)
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm", "filter_s": 0})
    state, calls = {"broken": True}, []
    handle = ForceTorqueHandle(sim, spec, isaac_source(sim, spec, _failing_resolver(state, calls)))
    for _ in range(200):
        with pytest.raises(RuntimeError):
            handle.readings()
    state["broken"] = False
    handle.on_world_reset()
    handle.readings()


def test_a_failed_lookup_names_the_chosen_joint(fake_pxr):
    a, b = "/World/x/a", "/World/x/b"
    arm = _mount_world(fake_pxr, [("CamMount", WRIST, a), ("ToolMount", WRIST, b)])

    def broken():
        raise RuntimeError("pose not ready")

    arm._ee = SimpleNamespace(get_world_pose=broken)
    with pytest.raises(RuntimeError, match=r"measuring joint CamMount: pose not ready"):
        ft.usd_joint_frame(arm, None, [*PATHS, a, b])


def test_re_resolving_the_same_joint_logs_at_debug(fake_pxr, monkeypatch):
    a, b = "/World/x/a", "/World/x/b"
    arm = _mount_world(fake_pxr, [("CamMount", WRIST, a), ("ToolMount", WRIST, b)])
    lines = []
    for level in ("warning", "info"):
        monkeypatch.setattr(ft.LOGGER, level, lambda m, *x, l=level: lines.append((l, m % x)))
    monkeypatch.setattr(ft.LOGGER, "debug", lambda m, *x: lines.append(("debug", m % x)))
    announced = set()
    for _ in range(3):
        ft.usd_joint_frame(arm, None, [*PATHS, a, b], announced=announced)
    levels = [l for l, _ in lines]
    assert levels == ["warning", "info", "debug", "debug", "debug", "debug"]


def test_world_reset_clears_the_cached_lookup_failure():
    art = _FakeArticulation((0,) * 6)
    sim = _isaac_sim(art)
    spec = ForceTorqueSpec.from_attrs({"arm": "pick-arm", "filter_s": 0})
    state = {"missing": True}
    calls = []

    def resolve(arm, joint, paths):
        calls.append(1)
        if state["missing"]:
            raise ft.JointLookupError("joint 'late' not found")
        return JointFrame(paths[-1])

    handle = ForceTorqueHandle(sim, spec, isaac_source(sim, spec, resolve))
    for _ in range(3):
        with pytest.raises(ValueError, match="not found"):
            handle.readings()
    assert len(calls) == 1
    state["missing"] = False
    handle.on_world_reset()
    handle.readings()
    assert len(calls) == 2


def test_get_geometries_is_empty(manager):
    _arm()
    sensor = _sensor()
    assert asyncio.run(sensor.get_geometries()) == []


def test_a_lookup_that_keeps_failing_does_not_log_every_retry(fake_pxr, monkeypatch):
    """A non-cached error (here the ee pose read) is retried every physics
    step; the mount and "measuring joint" lines must not be logged each time."""
    a, b = "/World/x/a", "/World/x/b"
    arm = _mount_world(fake_pxr, [("CamMount", WRIST, a), ("ToolMount", WRIST, b)])

    def broken():
        raise RuntimeError("pose not ready")

    arm._ee = SimpleNamespace(get_world_pose=broken)
    lines = []
    monkeypatch.setattr(ft.LOGGER, "warning", lambda msg, *args: lines.append(msg % args))
    monkeypatch.setattr(ft.LOGGER, "info", lambda msg, *args: lines.append(msg % args))
    for _ in range(50):
        with pytest.raises(RuntimeError):
            ft.usd_joint_frame(arm, None, [*PATHS, a, b])
    assert lines == []
