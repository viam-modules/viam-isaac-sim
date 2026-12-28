"""A range_sensor and a photo_eye mounted on a wheeled base: both resolve their
mount to the base's chassis link, apply the config frame in the chassis axes,
depend on the base and the world, and refuse a base that has no moving body.

Runs offline in the mock manager.
"""

import math
import threading

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.photo_eye import IsaacPhotoEye
from isaac_module.models.range_sensor import IsaacRangeSensor
from isaac_module.sim_manager import SimManager
from isaac_module.spatial import quat_rotate


@pytest.fixture
def mock_manager(monkeypatch):
    m = SimManager()
    m.mock = True
    m._booted.set()
    m._sim_thread_id = threading.get_ident()
    m.run = lambda fn, timeout=30.0: fn()
    monkeypatch.setattr(SimManager, "_instance", m)
    return m


def sensor_frame_config(name, parent, translation=(60, 0, 20), yaw_deg=None, **attrs):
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
        ({"swerve_modules": [{"steer_joint": "s1", "drive_joint": "d1"}, {"steer_joint": "s2", "drive_joint": "d2"}]}, "base_link"),
        ({"prim_path": "/World/tank", "chassis_link": "body"}, "body"),
    ],
)
def test_range_sensor_and_photo_eye_on_a_wheeled_base_mount_on_the_chassis_link(mock_manager, base_attrs, link):
    mock_manager.create_base("rover", base_attrs)
    root = base_attrs.get("prim_path", "/World/rover")
    chassis = f"{root}/{link}"
    assert mock_manager.base_mount_prim("rover") == chassis

    ranger = IsaacRangeSensor.new(sensor_frame_config("front-range", "rover", cone_deg=0), {})
    assert ranger._handle.spec.parent_prim == chassis
    assert ranger._handle.spec.local_position == pytest.approx((0.06, 0.0, 0.02))
    assert axis_of(ranger._handle.spec.local_orientation_wxyz) == pytest.approx((1.0, 0.0, 0.0))  # +X forward

    eye = IsaacPhotoEye.new(sensor_frame_config("side-eye", "rover", translation=(0, 100, 30), range_m=0.4), {})
    beam = eye._handle.spec.beam
    assert beam.parent_prim == chassis
    assert eye._handle.spec.exclude_mount is True  # the eye never sees its own base
    assert beam.local_position == pytest.approx((0.0, 0.1, 0.03))
    assert axis_of(beam.local_orientation_wxyz) == pytest.approx((1.0, 0.0, 0.0))


def test_a_yawed_frame_turns_both_sensors_in_the_chassis_axes(mock_manager):
    mock_manager.create_base("rover", {"asset": "jetbot"})
    ranger = IsaacRangeSensor.new(sensor_frame_config("left-range", "rover", yaw_deg=90, cone_deg=0), {})
    eye = IsaacPhotoEye.new(sensor_frame_config("left-eye", "rover", yaw_deg=90), {})
    for quat in (ranger._handle.spec.local_orientation_wxyz, eye._handle.spec.beam.local_orientation_wxyz):
        assert axis_of(quat) == pytest.approx((0.0, 1.0, 0.0), abs=1e-6)  # +Y is the chassis' left


def test_both_sensors_depend_on_the_base_and_the_world():
    for model, name in ((IsaacRangeSensor, "r"), (IsaacPhotoEye, "e")):
        required, _ = model.validate_config(sensor_frame_config(name, "rover"))
        assert list(required) == ["w", "rover"]


def test_a_base_with_no_moving_body_is_an_error_for_both_sensors(mock_manager):
    mock_manager.create_base("bare", {"prim_path": "/World/bare"})
    with pytest.raises(ValueError, match="chassis_link"):
        IsaacRangeSensor.new(sensor_frame_config("r", "bare"), {})
    with pytest.raises(ValueError, match="chassis_link"):
        IsaacPhotoEye.new(sensor_frame_config("e", "bare"), {})
