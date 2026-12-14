"""Attributes documented as live apply on a reconfigure without a restart
error, in every order the app can save them; a failed props update leaves
nothing behind; a stage rebuild forgets obstacles that did not re-attach."""

import math
import threading

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models import arm as arm_module
from isaac_module.models.arm import IsaacArm
from isaac_module.models.base import IsaacBase
from isaac_module.models.camera import IsaacCamera
from isaac_module.models.gripper import IsaacGripper
from isaac_module.models.obstacle import IsaacObstacle
from isaac_module.sim_manager import SimConfig, SimManager

TRAY = {"name": "tray", "fixed": True, "position": [0.3, 0.0, 0.0]}
PEG = {"name": "peg", "mass": 0.03, "position": [0.1, 0.2, 0.02]}
NUT = {"name": "nut", "mass": 0.03, "position": [0.2, 0.2, 0.02]}
ZZZ = {"name": "zzz", "mass": 0.03, "position": [0.3, 0.2, 0.02]}


@pytest.fixture
def sim(monkeypatch):
    manager = SimManager()
    monkeypatch.setattr(SimManager, "_instance", manager)
    thread = threading.Thread(target=manager.main_loop, daemon=True)
    thread.start()
    manager.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG]))
    yield manager
    manager.request_stop()
    thread.join(timeout=5)


def _cfg(name, attrs):
    return ComponentConfig(name=name, attributes=dict_to_struct(attrs))


def _make(cls, name, attrs):
    model = cls(name)
    model.reconfigure(_cfg(name, attrs), {})
    return model


ARM = {"asset": "ur5e"}


# --- arm ---


def test_arm_gain_edit_then_speed_edit(sim):
    arm = _make(IsaacArm, "arm", ARM)
    arm.reconfigure(_cfg("arm", {**ARM, "drive_stiffness": 500}), {})
    assert sim._handles["arm"][0]["drive_stiffness"] == 500  # cache follows
    arm.reconfigure(
        _cfg("arm", {**ARM, "drive_stiffness": 500, "max_joint_deg_s": 30}), {}
    )
    assert arm._handle._max_joint_rad_s == pytest.approx(0.5235987755982988)


def test_arm_gains_and_speed_in_one_save(sim):
    arm = _make(IsaacArm, "arm", ARM)
    arm.reconfigure(
        _cfg(
            "arm",
            {**ARM, "drive_stiffness": 500, "drive_damping": 20, "max_joint_deg_s": 30},
        ),
        {},
    )
    assert arm._handle._max_joint_rad_s == pytest.approx(0.5235987755982988)
    stiffness, damping = arm._handle.drive_gains()
    assert set(stiffness) == {500.0} and set(damping) == {20.0}


def _handle_limit(arm):
    return getattr(arm._handle, "_max_joint_rad_s", None)


@pytest.mark.parametrize(
    "key,value,read,expected",
    [
        ("move_timeout_sec", 5, lambda a: a._move_timeout, 5),
        ("max_joint_deg_s", 30, _handle_limit, math.radians(30)),
        (
            "max_joint_deg_s2",
            60,
            lambda a: a._handle._max_joint_acceleration_rad_s2,
            math.radians(60),
        ),
        (
            "is_moving_velocity_threshold_rad_s",
            0.02,
            lambda a: a._handle._is_moving_velocity_threshold_rad_s,
            0.02,
        ),
        ("drive_stiffness", 500, lambda a: set(a._handle.drive_gains()[0]), {500.0}),
        ("drive_damping", 20, lambda a: set(a._handle.drive_gains()[1]), {20.0}),
        (
            "path_tolerance_delta_deg",
            0.5,
            lambda a: a._tolerance_rad,
            math.radians(0.5),
        ),
        ("path_max_step_deg", 2, lambda a: a._max_step_rad, math.radians(2)),
        ("robot_control_freq_hz", 50, lambda a: a._control_period, 0.02),
        ("planning_geometry", "shapes", lambda a: a._attrs["planning_geometry"], "shapes"),
    ],
)
def test_arm_live_attribute(sim, key, value, read, expected):
    arm = _make(IsaacArm, "arm", ARM)
    handle = arm._handle
    arm.reconfigure(_cfg("arm", {**ARM, key: value}), {})
    assert arm._handle is handle
    assert read(arm) == pytest.approx(expected) if not isinstance(expected, (set, str)) else read(arm) == expected
    assert sim._handles["arm"][0][key] == value


def test_arm_speed_with_every_runtime_key_at_once(sim):
    arm = _make(IsaacArm, "arm", ARM)
    arm.reconfigure(
        _cfg(
            "arm",
            {
                **ARM,
                "move_timeout_sec": 5,
                "max_joint_deg_s": 30,
                "max_joint_deg_s2": 60,
                "drive_damping": 20,
            },
        ),
        {},
    )
    assert arm._move_timeout == 5
    handle = arm._handle
    assert handle._max_joint_rad_s == pytest.approx(math.radians(30))
    assert handle._max_joint_acceleration_rad_s2 == pytest.approx(math.radians(60))
    assert set(handle.drive_gains()[1]) == {20.0}


def test_arm_gain_failure_leaves_the_speed_alone(sim, monkeypatch):
    arm = _make(IsaacArm, "arm", ARM)
    handle = arm._handle
    # a negative stiffness is what parse_drive_gain rejects (zero is only
    # allowed for damping), so the failure is the gain's, not something else
    with pytest.raises(ValueError, match="arm 'arm': drive_stiffness must be finite and positive"):
        arm.reconfigure(
            _cfg("arm", {**ARM, "max_joint_deg_s": 30, "drive_stiffness": -1}), {}
        )
    assert getattr(handle, "_max_joint_rad_s", None) is None
    assert "max_joint_deg_s" not in sim._handles["arm"][0]
    arm.reconfigure(_cfg("arm", {**ARM, "max_joint_deg_s": 30}), {})
    assert handle._max_joint_rad_s == pytest.approx(math.radians(30))


def test_arm_speed_limit_removed_live(sim):
    arm = _make(IsaacArm, "arm", {**ARM, "max_joint_deg_s": 30})
    arm.reconfigure(_cfg("arm", ARM), {})
    assert _handle_limit(arm) is None


def test_arm_model_label_edit_applies_live(sim):
    arm = _make(IsaacArm, "arm", {**ARM, "arm_model": "a"})
    handle = arm._handle
    arm.reconfigure(_cfg("arm", {**ARM, "arm_model": "b"}), {})
    assert arm._handle is handle
    assert arm._attrs["arm_model"] == "b"


def test_arm_gain_null_is_accepted(sim, caplog):
    arm = _make(IsaacArm, "arm", ARM)
    arm.reconfigure(_cfg("arm", {**ARM, "drive_stiffness": 500}), {})
    # a JSON null is unset (README), not the 0 that struct_to_dict turns it into
    arm.reconfigure(_cfg("arm", {**ARM, "drive_stiffness": None}), {})
    assert arm._attrs["drive_stiffness"] is None
    assert "drive_stiffness changed to null" in caplog.text


@pytest.mark.parametrize("key", ["drive_stiffness", "drive_damping"])
def test_validate_config_treats_a_null_gain_as_unset(key, monkeypatch):
    # a real proto Struct: struct_to_dict would turn the null into 0
    config = _cfg("arm", {**ARM, "world": "sim-world", key: None})
    assert config.attributes.fields[key].WhichOneof("kind") == "null_value"
    seen = {}
    real = arm_module.parse_drive_gain

    def spy(raw, name, *args, **kwargs):
        seen[name] = raw
        return real(raw, name, *args, **kwargs)

    monkeypatch.setattr(arm_module, "parse_drive_gain", spy)
    IsaacArm.validate_config(config)
    assert seen[key] is None  # unset, not the 0 struct_to_dict makes


def test_validate_config_still_rejects_a_zero_stiffness():
    with pytest.raises(ValueError, match="drive_stiffness must be finite and positive"):
        IsaacArm.validate_config(_cfg("arm", {**ARM, "world": "sim-world", "drive_stiffness": 0}))


def test_a_rejected_save_leaves_the_path_step_alone(sim):
    arm = _make(IsaacArm, "arm", ARM)
    step = arm._max_step_rad
    with pytest.raises(ValueError, match="drive_stiffness"):
        arm.reconfigure(
            _cfg("arm", {**ARM, "max_joint_deg_s": 1, "drive_stiffness": -1}), {}
        )
    assert arm._max_step_rad == step
    arm.reconfigure(_cfg("arm", {**ARM, "max_joint_deg_s": 1}), {})
    assert arm._max_step_rad < step


# --- gripper ---


def test_gripper_grab_timeout_applies_live(sim):
    _make(IsaacArm, "arm", ARM)
    gripper = _make(IsaacGripper, "g", {"arm": "arm"})
    handle = gripper._handle
    gripper.reconfigure(_cfg("g", {"arm": "arm", "grab_timeout_sec": 9.0}), {})
    assert gripper._timeout == 9.0
    assert gripper._handle is handle


def test_gripper_model_label_edit_applies_live(sim):
    _make(IsaacArm, "arm", ARM)
    config = {"asset": "robotiq_2f_85", "arm": "arm", "gripper_model": "a"}
    gripper = _make(IsaacGripper, "g", config)
    handle = gripper._handle
    gripper.reconfigure(_cfg("g", {**config, "gripper_model": "b"}), {})
    assert gripper._handle is handle


def test_gripper_sensorless_applies_live(sim):
    _make(IsaacArm, "arm", ARM)
    gripper = _make(IsaacGripper, "g", {"arm": "arm"})
    gripper.reconfigure(_cfg("g", {"arm": "arm", "sensorless": True}), {})
    assert gripper._sensorless


def test_suction_pick_limits_apply_live(sim):
    _make(IsaacArm, "arm", ARM)
    gripper = _make(IsaacGripper, "g", {"arm": "arm", "asset": "suction"})
    gripper.reconfigure(
        _cfg(
            "g",
            {
                "arm": "arm",
                "asset": "suction",
                "reach_m": 0.05,
                "max_payload_kg": 2.0,
                "grab_timeout_sec": 3.0,
            },
        ),
        {},
    )
    assert gripper._timeout == 3.0


# --- base ---


def test_base_live_attributes(sim):
    attrs = {"asset": "jackal"}
    base = _make(IsaacBase, "base", attrs)
    handle = base._handle
    for edit in [
        {"move_timeout_sec": 5},
        {"max_linear_mps": 0.3},
        {"max_angular_rps": 1.0},
        {"closed_loop": False},
        {"kinematics": "ackermann", "min_turning_radius_m": 1.5},
        {"kinematics": "ackermann", "min_turning_radius_m": 2.5},
    ]:
        attrs = {"asset": "jackal", **edit}
        base.reconfigure(_cfg("base", attrs), {})
        assert base._handle is handle
        assert base._attrs.get("closed_loop") == edit.get("closed_loop")
    assert base._turning_radius == 2.5
    assert base._attrs["kinematics"] == "ackermann"


def test_base_speed_limits_take_the_new_values(sim):
    base = _make(IsaacBase, "base", {"asset": "jetbot"})
    base.reconfigure(
        _cfg("base", {"asset": "jetbot", "max_linear_mps": 0.3, "max_angular_rps": 1.0}),
        {},
    )
    assert base._max_linear == 0.3 and base._max_angular == 1.0


# --- camera ---


@pytest.mark.parametrize(
    "key,value",
    [
        ("fov_deg", 60),
        ("near_clip_m", 0.05),
        ("position", [1, 1, 1]),
        ("target", [0, 0, 0]),
        ("max_depth_m", 2.0),
        ("depth_first", True),
    ],
)
def test_camera_live_attribute(sim, key, value):
    base_attrs = {"position": [0, 0, 1], "depth": True}
    camera = _make(IsaacCamera, "cam", base_attrs)
    handle = camera._handle
    camera.reconfigure(_cfg("cam", {**base_attrs, key: value}), {})
    assert camera._handle is handle
    if key == "max_depth_m":
        assert camera._max_depth_m == 2.0
    elif key == "depth_first":
        assert camera._depth_first
    else:
        assert sim._handles["cam"][0][key] == value


# --- props ---


def _fail_nut(sim, monkeypatch):
    real = sim._mock_body_for_prop

    def boom(spec):
        if spec["name"] == "nut":
            raise RuntimeError("bad usd")
        return real(spec)

    monkeypatch.setattr(sim, "_mock_body_for_prop", boom)
    return real


def test_a_failed_prop_spawn_can_be_retried(sim, monkeypatch):
    real = _fail_nut(sim, monkeypatch)
    config = SimConfig(mock=True, props=[TRAY, PEG, NUT])
    with pytest.raises(RuntimeError, match="bad usd"):
        sim.ensure_booted(config)
    assert "nut" not in sim._prop_specs
    monkeypatch.setattr(sim, "_mock_body_for_prop", real)
    sim.ensure_booted(config)
    assert "nut" in sim._bodies and "nut" in sim._prop_specs


def test_a_failed_prop_spawn_takes_a_corrected_config(sim, monkeypatch):
    real = _fail_nut(sim, monkeypatch)
    with pytest.raises(RuntimeError, match="bad usd"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT]))
    monkeypatch.setattr(sim, "_mock_body_for_prop", real)
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, {**NUT, "mass": 0.05}]))
    assert sim._prop_specs["nut"]["mass"] == 0.05
    assert "nut" in sim._bodies


def test_a_failed_respawn_of_a_changed_prop_can_be_retried(sim, monkeypatch):
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT]))
    real = _fail_nut(sim, monkeypatch)
    moved = {**NUT, "position": [0.5, 0.5, 0.02]}
    with pytest.raises(RuntimeError, match="bad usd"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, moved]))
    monkeypatch.setattr(sim, "_mock_body_for_prop", real)
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, moved]))
    assert sim._prop_specs["nut"]["position"] == [0.5, 0.5, 0.02]
    assert "nut" in sim._bodies


def test_a_failed_update_rolls_back_a_prop_spawned_before_the_failure(sim, monkeypatch):
    _fail_nut(sim, monkeypatch)
    bolt = {"name": "bolt", "mass": 0.03, "position": [0.2, 0.3, 0.02]}
    with pytest.raises(RuntimeError, match="bad usd"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, bolt, NUT]))
    assert "bolt" not in sim._bodies and "bolt" not in sim._prop_specs


def test_reverting_after_a_failed_update_restores_a_changed_prop(sim, monkeypatch):
    real = _fail_nut(sim, monkeypatch)
    moved_peg = {**PEG, "position": [0.4, 0.4, 0.02]}
    with pytest.raises(RuntimeError, match="bad usd"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, moved_peg, NUT]))
    monkeypatch.setattr(sim, "_mock_body_for_prop", real)
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG]))  # the old config
    assert "peg" in sim._bodies
    assert sim._prop_specs["peg"]["position"] == [0.1, 0.2, 0.02]
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG]))  # settled again
    assert not sim._props_dirty


def test_a_failed_update_then_a_matching_config_clears_the_dirty_mark(sim, monkeypatch):
    real = _fail_nut(sim, monkeypatch)
    with pytest.raises(RuntimeError, match="bad usd"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT]))
    assert sim._props_dirty
    monkeypatch.setattr(sim, "_mock_body_for_prop", real)
    # back to the recorded props: nothing to apply, so nothing left to retry
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG]))
    assert not sim._props_dirty
    calls = []
    original = sim._reconfigure_world
    monkeypatch.setattr(
        sim, "_reconfigure_world", lambda old, new: (calls.append(1), original(old, new))
    )
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG]))
    assert calls == []  # an unrelated reconfigure does not re-apply props


def test_reverting_after_a_failed_update_restores_a_removed_prop(sim, monkeypatch):
    real = _fail_nut(sim, monkeypatch)
    with pytest.raises(RuntimeError, match="bad usd"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, NUT]))  # peg removed
    monkeypatch.setattr(sim, "_mock_body_for_prop", real)
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG]))
    assert "peg" in sim._bodies and "peg" in sim._prop_specs


def test_a_failed_removal_leaves_the_update_retryable(sim, monkeypatch):
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT]))
    real = sim._remove_prop
    calls = []

    def boom(name):
        calls.append(name)
        if len(calls) == 2:
            raise RuntimeError("stage busy")
        return real(name)

    monkeypatch.setattr(sim, "_remove_prop", boom)
    with pytest.raises(RuntimeError, match="stage busy"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY]))
    assert sim._props_dirty
    monkeypatch.setattr(sim, "_remove_prop", real)
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT]))  # revert
    assert {"peg", "nut"} <= set(sim._bodies)


def test_a_failed_world_reset_after_the_spawns_can_be_retried(sim, monkeypatch):
    real = sim._mock_body_for_prop

    def body(spec):
        result = real(spec)
        sim.mock = False  # the isaac path resets the world after the spawns
        return result

    def reset():
        sim.mock = True
        raise RuntimeError("physics init failed")

    monkeypatch.setattr(sim, "_mock_body_for_prop", body)
    monkeypatch.setattr(sim, "_reset_world", reset)
    config = SimConfig(mock=True, props=[TRAY, PEG, NUT])
    with pytest.raises(RuntimeError, match="physics init"):
        sim.ensure_booted(config)
    assert "nut" not in sim._prop_specs and sim._props_dirty
    monkeypatch.setattr(sim, "_mock_body_for_prop", real)
    sim.ensure_booted(config)
    assert "nut" in sim._bodies


def _isaac_path_with_mock_removal(sim, monkeypatch):
    """Make the isaac path (not mock) run in the mock: the real _remove_prop
    still has to take the mock branch, as there is no stage to edit."""
    real_remove = sim._remove_prop

    def remove(name):
        sim.mock = True
        try:
            real_remove(name)
        finally:
            sim.mock = False

    monkeypatch.setattr(sim, "_remove_prop", remove)


def test_a_failed_props_update_resets_the_world_after_rolling_back(sim, monkeypatch):
    # a valid companion spawns, then a later prop fails: its rigid body was
    # already parsed into PhysX, so the rollback must rebuild the physics views
    real = sim._mock_body_for_prop
    events = []

    def body(spec):
        if spec["name"] == "zzz":
            raise ValueError("prop zzz: usd not found")
        result = real(spec)
        sim.mock = False  # the isaac path resets the world
        return result

    def reset():
        sim.mock = True
        events.append(("reset", "nut" in sim._prop_specs, "nut" in sim._bodies))

    monkeypatch.setattr(sim, "_mock_body_for_prop", body)
    monkeypatch.setattr(sim, "_spawn_prop", body)  # the isaac path after the flip
    monkeypatch.setattr(sim, "_reset_world", reset)
    _isaac_path_with_mock_removal(sim, monkeypatch)
    config = SimConfig(mock=True, props=[TRAY, PEG, NUT, ZZZ])
    with pytest.raises(ValueError, match="usd not found"):
        sim.ensure_booted(config)
    sim.mock = True
    # one reset, after the spawned prop is gone (not before)
    assert events == [("reset", False, False)]
    assert sim._props_dirty


def test_a_lone_bad_prop_rolls_back_without_a_reset(sim, monkeypatch):
    real = sim._mock_body_for_prop

    def body(spec):
        if spec["name"] == "zzz":
            raise ValueError("prop zzz: usd not found")
        return real(spec)

    resets = []
    monkeypatch.setattr(sim, "_mock_body_for_prop", body)
    monkeypatch.setattr(sim, "_spawn_prop", body)
    monkeypatch.setattr(sim, "_reset_world", lambda: resets.append(1))
    _isaac_path_with_mock_removal(sim, monkeypatch)
    sim.mock = False  # nothing spawns before zzz fails
    try:
        with pytest.raises(ValueError, match="usd not found"):
            sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, ZZZ]))
    finally:
        sim.mock = True
    assert resets == []
    assert sim._props_dirty


def test_mock_rollback_never_resets_the_world(sim, monkeypatch):
    real = sim._mock_body_for_prop

    def body(spec):
        if spec["name"] == "zzz":
            raise ValueError("prop zzz: usd not found")
        return real(spec)

    resets = []
    monkeypatch.setattr(sim, "_mock_body_for_prop", body)
    monkeypatch.setattr(sim, "_reset_world", lambda: resets.append(1))
    with pytest.raises(ValueError, match="usd not found"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT, ZZZ]))
    assert "nut" not in sim._prop_specs  # the rollback ran
    assert resets == []


def test_a_skipped_rollback_reset_is_logged(sim, monkeypatch, caplog):
    real = sim._mock_body_for_prop

    def body(spec):
        if spec["name"] == "zzz":
            raise ValueError("prop zzz: usd not found")
        result = real(spec)
        sim.mock = False
        return result

    def reset():
        sim.mock = True
        return False

    monkeypatch.setattr(sim, "_mock_body_for_prop", body)
    monkeypatch.setattr(sim, "_spawn_prop", body)
    monkeypatch.setattr(sim, "_reset_world", reset)
    _isaac_path_with_mock_removal(sim, monkeypatch)
    with pytest.raises(ValueError, match="usd not found"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT, ZZZ]))
    sim.mock = True
    assert "world reset was skipped" in caplog.text


def test_a_failing_rollback_reset_does_not_mask_the_error(sim, monkeypatch):
    real = sim._mock_body_for_prop

    def body(spec):
        if spec["name"] == "zzz":
            raise ValueError("prop zzz: usd not found")
        result = real(spec)
        sim.mock = False
        return result

    def reset():
        sim.mock = True
        raise RuntimeError("physics init failed")

    monkeypatch.setattr(sim, "_mock_body_for_prop", body)
    monkeypatch.setattr(sim, "_spawn_prop", body)  # the isaac path after the flip
    monkeypatch.setattr(sim, "_reset_world", reset)
    _isaac_path_with_mock_removal(sim, monkeypatch)
    with pytest.raises(ValueError, match="usd not found"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT, ZZZ]))
    sim.mock = True
    assert "nut" not in sim._prop_specs


def test_props_applied_before_a_later_step_fails_can_be_retried(sim):
    new = SimConfig(mock=True, props=[TRAY, PEG, NUT])
    # what _reconfigure_world does before _apply_world_settings raises
    sim.update_props(new.props)
    sim.ensure_booted(new)
    assert "nut" in sim._prop_specs


# --- obstacles ---


def _obstacle(name):
    config = _cfg(name, {"world": "sim-world"})
    config.frame.parent = "world"
    config.frame.geometry.box.dims_mm.x = 600
    config.frame.geometry.box.dims_mm.y = 800
    config.frame.geometry.box.dims_mm.z = 20
    return IsaacObstacle.new(config, {})


def test_a_rebuild_forgets_an_obstacle_that_did_not_reattach(sim):
    kept = _obstacle("kept")
    gone = _obstacle("gone")
    assert set(sim._obstacles) == {"kept", "gone"}
    sim.detached(gone)  # viam-server removed it without closing it

    sim.ensure_booted(SimConfig(mock=True, usd_stage="/room.usda", props=[TRAY, PEG]))

    assert set(sim._obstacles) == {"kept"}
    assert kept._token is sim._obstacles["kept"][0]
