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


class _FakeArticulation:
    """Six links (row 0 is the base link's incoming joint), the last one
    named wrist_3_link, carrying a wrench in its joint frame."""

    def __init__(self, wrench):
        self.dof_names = [f"j{i}" for i in range(6)]
        self.rows = np.zeros((7, 6))
        self.rows[6] = wrench
        names = ["base_link"] + [f"link{i}" for i in range(1, 6)] + ["wrist_3_link"]
        self._articulation_view = SimpleNamespace(
            get_link_index=lambda name: names.index(name)
        )

    def get_measured_joint_forces(self):
        return self.rows


def _isaac_sim(art, current_time=0.0):
    arm = IsaacArmHandle(SimpleNamespace(run=lambda fn, timeout=None: fn()), art, None, "/World/arm")
    sim = SimpleNamespace(
        _handles={"pick-arm": ({}, arm)},
        world=SimpleNamespace(current_time=current_time),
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

    def resolve(arm, joint):
        frames.append(joint)
        return JointFrame("wrist_3_link", flip)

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
        sim, spec, isaac_source(sim, spec, lambda arm, joint: JointFrame("wrist_3_link"))
    )
    del sim._handles["pick-arm"]
    with pytest.raises(RuntimeError, match="not attached"):
        handle.readings()


def test_create_force_torque_names_a_missing_arm_in_isaac_mode(manager):
    manager.mock = False
    with pytest.raises(ValueError, match="not attached"):
        manager.create_force_torque("ft", {"arm": "nope", "world": "w"})
