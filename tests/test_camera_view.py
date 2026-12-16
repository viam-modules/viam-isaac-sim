import asyncio
import math
import threading
import time

import pytest
from viam.proto.app.robot import ComponentConfig, Frame
from viam.utils import dict_to_struct

from isaac_module.models.camera import IsaacCamera
from isaac_module.models.utils import (
    apply_camera_frame_to_attrs,
    frame_from_json,
    frame_pose,
    frame_to_json,
    get_attrs,
)
from isaac_module.sim_manager import IsaacCameraHandle, SimManager
from test_camera_reconfigure import _FakeIsaacCamera
from test_pointcloud import parse_pcd


@pytest.fixture
def manager(monkeypatch):
    """A mock sim manager whose tasks run on a thread of their own, standing
    in for Kit's main loop, since the commands run off the event loop."""
    m = SimManager()
    m.mock = True
    m._booted.set()
    stop = threading.Event()

    def loop():
        m._sim_thread_id = threading.get_ident()
        while not stop.is_set():
            m._loop_index += 1
            m._drain_tasks()
            m._flush_after_step()
            time.sleep(0.001)

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    while m._sim_thread_id is None:
        time.sleep(0.001)
    monkeypatch.setattr(SimManager, "_instance", m)
    yield m
    stop.set()
    thread.join(timeout=5)


def _config(name, attrs, frame=None):
    config = ComponentConfig(name=name, attributes=dict_to_struct(attrs))
    if frame is not None:
        config.frame.CopyFrom(frame_from_json(frame))
    return config


def _cmd(cam, command, **fields):
    return asyncio.run(cam.do_command({"command": command, **fields}))


def _ov(x, y, z, th):
    return {"type": "ov_degrees", "value": {"x": x, "y": y, "z": z, "th": th}}


LOOKING_DOWN = {
    "parent": "world",
    "translation": {"x": 0, "y": 0, "z": 2000},
    "orientation": _ov(0, 0, -1, 0),
}
NUDGED = {
    "parent": "world",
    "translation": {"x": 150, "y": -40, "z": 1900},
    "orientation": _ov(0.1, 0, -1, 15),
}


def _sim_attrs(manager, name):
    return manager._handles[name][0]


def _attrs_for(name, attrs, frame):
    return apply_camera_frame_to_attrs(_config(name, attrs, frame), dict(attrs))


def test_set_view_world_frame_moves_camera(manager):
    attrs = {"world": "sim-world"}
    cam = IsaacCamera.new(_config("cam", attrs, LOOKING_DOWN), {})

    view = _cmd(cam, "set_view", frame=NUDGED)

    expected = _attrs_for("cam", attrs, NUDGED)
    assert expected["camera_axes"] == "ros"
    assert _sim_attrs(manager, "cam") == expected
    assert cam._handle._attrs == expected
    assert view["frame"] == NUDGED
    assert view["differs_from_config"] is True


def test_set_view_target_and_fov_on_target_camera(manager):
    attrs = {"world": "sim-world", "position": [2.0, 0.0, 1.5], "target": [0, 0, 0]}
    cam = IsaacCamera.new(_config("cam", attrs), {})

    view = _cmd(cam, "set_view", target=[0.5, 0.2, 0.1], fov_deg=50)

    sim = _sim_attrs(manager, "cam")
    assert sim["target"] == [0.5, 0.2, 0.1]
    assert sim["fov_deg"] == 50.0
    assert sim["position"] == [2.0, 0.0, 1.5]
    assert (view["target"], view["fov_deg"], view["frame"]) == ([0.5, 0.2, 0.1], 50.0, None)


def test_set_view_keeps_fields_it_leaves_out(manager):
    cam = IsaacCamera.new(_config("cam", {"world": "sim-world"}, LOOKING_DOWN), {})
    _cmd(cam, "set_view", frame=NUDGED)

    view = _cmd(cam, "set_view", near_clip_m=0.2)

    assert view["frame"] == NUDGED
    assert _sim_attrs(manager, "cam")["near_clip_m"] == 0.2


def test_set_view_target_conflicts_with_configured_orientation(manager):
    cam = IsaacCamera.new(_config("cam", {"world": "sim-world"}, LOOKING_DOWN), {})
    before = dict(_sim_attrs(manager, "cam"))

    with pytest.raises(ValueError, match="conflicts with frame.orientation"):
        _cmd(cam, "set_view", target=[0, 0, 0])

    assert _sim_attrs(manager, "cam") == before
    assert _cmd(cam, "get_view")["differs_from_config"] is False


def test_set_view_aims_with_target_when_frame_drops_orientation(manager):
    cam = IsaacCamera.new(_config("cam", {"world": "sim-world"}, LOOKING_DOWN), {})
    frame = {"parent": "world", "translation": {"x": 1000, "y": 0, "z": 1000}}

    _cmd(cam, "set_view", frame=frame, target=[0, 0, 0])

    sim = _sim_attrs(manager, "cam")
    assert sim["position"] == [1.0, 0.0, 1.0] and sim["target"] == [0.0, 0.0, 0.0]


PARENTED = {
    "world": "sim-world",
    "parent_prim": "/World/arm/flange",
    "parent_prim_rpy_deg": [0, 0, 90],
}
WRIST = {
    "parent": "pick-arm",
    "translation": {"x": 0, "y": 60, "z": 40},
    "orientation": _ov(0, 0, 1, 0),
}


def test_set_view_on_parented_camera_matches_config_with_that_frame(manager):
    cam = IsaacCamera.new(_config("wrist-cam", PARENTED, WRIST), {})
    nudged = {
        "parent": "pick-arm",
        "translation": {"x": 10, "y": 55, "z": 45},
        "orientation": _ov(0, 0.2, 1, 30),
    }

    _cmd(cam, "set_view", frame=nudged)

    expected = _attrs_for("wrist-cam", PARENTED, nudged)
    sim = _sim_attrs(manager, "wrist-cam")
    assert sim["local_position"] == pytest.approx(expected["local_position"])
    assert sim["local_orientation_wxyz"] == pytest.approx(expected["local_orientation_wxyz"])
    assert "parent_prim_rpy_deg" not in sim


def test_set_view_frame_without_parent_keeps_configured_parent(manager):
    cam = IsaacCamera.new(_config("wrist-cam", PARENTED, WRIST), {})
    nudged = {"translation": {"x": 0, "y": 70, "z": 40}, "orientation": _ov(0, 0, 1, 0)}

    view = _cmd(cam, "set_view", frame=nudged)

    assert view["frame"]["parent"] == "pick-arm"


def test_set_view_refuses_another_parent(manager):
    cam = IsaacCamera.new(_config("wrist-cam", PARENTED, WRIST), {})

    with pytest.raises(ValueError, match="frame.parent"):
        _cmd(cam, "set_view", frame={**WRIST, "parent": "world"})


def test_set_view_refused_during_episode_capture(manager):
    cam = IsaacCamera.new(_config("cam", {"world": "sim-world"}, LOOKING_DOWN), {})
    manager._episode_id = "000001"

    with pytest.raises(RuntimeError, match="during episode capture"):
        _cmd(cam, "set_view", frame=NUDGED)

    view = _cmd(cam, "get_view")
    assert view["frame"] == LOOKING_DOWN and view["differs_from_config"] is False
    manager._episode_id = None
    assert _cmd(cam, "set_view", near_clip_m=0.05)["frame"] == LOOKING_DOWN


def test_set_view_rejects_unknown_fields_and_bad_values(manager):
    cam = IsaacCamera.new(_config("cam", {"world": "sim-world"}, LOOKING_DOWN), {})
    with pytest.raises(ValueError, match="unknown fields"):
        _cmd(cam, "set_view", fov=40)
    with pytest.raises(ValueError, match="fov_deg"):
        _cmd(cam, "set_view", fov_deg=180)
    with pytest.raises(ValueError, match="near_clip_m"):
        _cmd(cam, "set_view", near_clip_m=0)
    with pytest.raises(ValueError, match="orientation.type"):
        _cmd(cam, "set_view", frame={"orientation": {"type": "rpy", "value": {}}})
    with pytest.raises(ValueError, match="unknown command"):
        _cmd(cam, "move")


@pytest.mark.parametrize("restore", ["reconfigure", "reset_view"])
def test_config_view_replaces_live_view(manager, restore):
    attrs = {"world": "sim-world", "near_clip_m": 0.05}
    config = _config("cam", attrs, LOOKING_DOWN)
    cam = IsaacCamera.new(config, {})
    configured = dict(_sim_attrs(manager, "cam"))
    _cmd(cam, "set_view", frame=NUDGED, fov_deg=40)

    if restore == "reconfigure":
        cam.reconfigure(_config("cam", attrs, LOOKING_DOWN), {})
    else:
        _cmd(cam, "reset_view")

    assert _sim_attrs(manager, "cam") == configured
    assert cam._handle._attrs == configured
    view = _cmd(cam, "get_view")
    assert view["frame"] == LOOKING_DOWN
    assert view["fov_deg"] is None and view["near_clip_m"] == 0.05
    assert view["differs_from_config"] is False


def test_set_view_back_to_config_values_differs_no_more(manager):
    cam = IsaacCamera.new(_config("cam", {"world": "sim-world"}, LOOKING_DOWN), {})
    _cmd(cam, "set_view", frame=NUDGED)

    assert _cmd(cam, "set_view", frame=LOOKING_DOWN)["differs_from_config"] is False


def test_point_cloud_follows_live_view_axes(manager):
    attrs = {"world": "sim-world", "depth": True, "width": 64, "height": 48}
    cam = IsaacCamera.new(_config("dcam", attrs), {})  # no frame: X forward
    _, before = parse_pcd(asyncio.run(cam.get_point_cloud())[0])
    assert before["x"].min() >= 1.0 - 1e-5

    _cmd(cam, "set_view", frame=LOOKING_DOWN)  # frame orientation: Z forward

    _, after = parse_pcd(asyncio.run(cam.get_point_cloud())[0])
    assert after["z"].min() >= 1.0 - 1e-5 and after["z"].max() <= 2.0 + 1e-5


def test_status_reports_camera_that_differs_from_config(manager):
    cam = IsaacCamera.new(_config("cam", {"world": "sim-world"}, LOOKING_DOWN), {})
    # an Isaac handle over a fake prim, so status lists the camera and the
    # live view goes through the real apply path
    manager._handles["cam"] = (
        manager._handles["cam"][0],
        IsaacCameraHandle(manager, _FakeIsaacCamera()),
    )

    _cmd(cam, "set_view", frame=NUDGED)
    assert manager.status()["cameras"]["cam"]["differs_from_config"] is True

    _cmd(cam, "reset_view")
    assert manager.status()["cameras"]["cam"]["differs_from_config"] is False


def test_views_queued_behind_a_slow_apply_collapse_into_the_newest(manager, monkeypatch):
    cam = IsaacCamera.new(_config("cam", {"world": "sim-world"}, LOOKING_DOWN), {})
    # every caller runs its sim work inline, as if the sim thread were free
    monkeypatch.setattr(manager, "run", lambda fn, timeout=30.0: fn())
    handle = cam._handle
    release = threading.Event()
    applied = []
    plain_reconfigure = handle.reconfigure

    def slow_reconfigure(attrs):
        applied.append(dict(attrs))
        release.wait(timeout=5)
        plain_reconfigure(attrs)

    handle.reconfigure = slow_reconfigure
    results = {}

    def send(key, **fields):
        results[key] = _cmd(cam, "set_view", **fields)

    first = threading.Thread(target=send, args=("first",), kwargs={"near_clip_m": 0.02})
    first.start()
    while not applied:
        time.sleep(0.001)
    queued = [
        threading.Thread(target=send, args=("a",), kwargs={"frame": NUDGED}),
        threading.Thread(target=send, args=("b",), kwargs={"fov_deg": 50}),
        threading.Thread(target=send, args=("c",), kwargs={"fov_deg": 60}),
    ]
    for thread in queued:
        thread.start()
        thread.join(timeout=0.05)  # each request is numbered before the next
    while cam._requested_seq < 4:
        time.sleep(0.001)
    release.set()
    for thread in [first, *queued]:
        thread.join(timeout=5)

    assert len(applied) == 2
    newest = {**_attrs_for("cam", {"world": "sim-world"}, NUDGED), "near_clip_m": 0.02, "fov_deg": 60.0}
    assert _sim_attrs(manager, "cam") == newest
    for key in ("a", "b", "c"):
        assert results[key]["fov_deg"] == 60.0 and results[key]["frame"] == NUDGED


@pytest.mark.parametrize(
    "orientation, proto",
    [
        (_ov(0.2, 0.3, 0.9, 40), {"vector_degrees": dict(x=0.2, y=0.3, z=0.9, theta=40)}),
        (
            {"type": "ov_radians", "value": {"x": 0.2, "y": 0.3, "z": 0.9, "th": 0.7}},
            {"vector_radians": dict(x=0.2, y=0.3, z=0.9, theta=0.7)},
        ),
        (
            {"type": "quaternion", "value": {"W": 0.5, "X": 0.5, "Y": -0.5, "Z": -0.5}},
            {"quaternion": dict(w=0.5, x=0.5, y=-0.5, z=-0.5)},
        ),
        (
            {"type": "euler_angles", "value": {"roll": 0.1, "pitch": 0.2, "yaw": 0.3}},
            {"euler_angles": dict(roll=0.1, pitch=0.2, yaw=0.3)},
        ),
        (
            {"type": "axis_angles", "value": {"x": 0, "y": 1, "z": 0, "th": 1.2}},
            {"axis_angles": dict(x=0, y=1, z=0, theta=1.2)},
        ),
    ],
)
def test_frame_parser_matches_frame_pose(orientation, proto):
    frame = {"parent": "world", "translation": {"x": 100, "y": -20, "z": 300}, "orientation": orientation}

    parsed = ComponentConfig(name="c", frame=frame_from_json(frame))
    (field, values), = proto.items()
    direct = ComponentConfig(name="c")
    direct.frame.parent = "world"
    direct.frame.translation.x, direct.frame.translation.y, direct.frame.translation.z = 100, -20, 300
    for key, value in values.items():
        setattr(getattr(direct.frame.orientation, field), key, value)

    position, quat = frame_pose(parsed)
    assert position == pytest.approx(frame_pose(direct)[0])
    assert quat == pytest.approx(frame_pose(direct)[1])
    assert math.isclose(sum(q * q for q in quat), 1.0, abs_tol=1e-9)
    assert frame_to_json(parsed.frame) == frame


def test_frame_parser_reads_keys_case_insensitively():
    lower = frame_from_json({"orientation": {"type": "quaternion", "value": {"w": 1}}})
    assert lower.orientation.quaternion.w == 1.0
    assert frame_from_json({}).parent == "world"
    assert frame_from_json({}).orientation.WhichOneof("type") is None
    assert isinstance(lower, Frame)
