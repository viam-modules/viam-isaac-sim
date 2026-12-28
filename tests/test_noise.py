"""isaac_module/noise.py: the RealSense-like noise against its own stereo model (axial sigma
within 15 % at three ranges), its edges, holes and range limits, and the pose error."""
import asyncio
import math
import struct
import threading

import numpy as np
import pytest

from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.camera import IsaacCamera
from isaac_module.models.utils import camera_frame_orientation
from isaac_module.sim_manager import SimManager
from isaac_module.noise import NoiseConfig, apply, depth_noise, pose_error, rgb_noise
from isaac_module.spatial import look_at_quat, quat_from_axis_angle, quat_from_euler_deg, quat_rotate

W, H = 480, 768


def cfg(**kw):
    base = dict(enabled=True, seed=1, baseline_mm=95.0, depth_hfov_deg=87.0, baseline_axis="y",
                hole_p=0.0, dark_p=0.0, flying_px=1, min_range_mm=520.0)
    base.update(kw)
    return NoiseConfig.from_attrs(base)


@pytest.mark.parametrize("z", [1.6, 2.33, 2.65])
def test_axial_sigma_matches_the_stereo_model(z):
    c = cfg()
    plane = np.full((H, W), z, np.float32)
    errs = []
    for n in range(6):
        out = depth_noise(plane, c, c.rng("cam", n))
        errs.append(out[out > 0] - z)
    got = float(np.std(np.concatenate(errs)))
    model = z * z * c.subpixel / (c.focal(W, H) * c.baseline_mm / 1000.0)
    assert got == pytest.approx(model, rel=0.15), (got, model)


def test_noise_is_correlated_over_the_matching_window():
    c = cfg(grid_px=4)
    out = depth_noise(np.full((H, W), 2.0, np.float32), c, c.rng("cam", 0)) - 2.0
    a, b = out[:, :-1].ravel(), out[:, 1:].ravel()
    assert np.corrcoef(a, b)[0, 1] > 0.5          # neighbours share their error


def test_step_edge_flying_pixels_and_the_shadow():
    c = cfg(subpixel=1e-6, flying_px=1)
    z = np.full((H, W), 2.5, np.float32)
    z[300:, :] = 1.5                                   # near below row 300 (baseline along y)
    out = depth_noise(z, c, c.rng("cam", 0))
    col = out[:, 100]
    # shadow: on the far side, toward -y (shadow_sign -1), width f*B*(1/zn - 1/zf) px
    n = round(c.focal(W, H) * 0.095 * (1 / 1.5 - 1 / 2.5))
    assert n > 5
    assert np.all(col[299 - c.flying_px - n + 1:299 - c.flying_px + 1] == 0)
    assert 1.5 <= col[299] <= 2.5                      # the flying pixel, between the surfaces
    assert np.all(col[300:] > 1.49) and col[200] > 2.49


def test_holes_dark_pixels_and_range():
    c = cfg(hole_p=0.01, dark_p=1.0, dark_level=25, min_range_mm=520.0)
    z = np.full((H, W), 2.0, np.float32)
    z[:10, :] = 0.4                                    # too near
    rgb = np.full((H, W, 3), 128, np.uint8)
    rgb[100:110, :] = 5                                # very dark
    out = depth_noise(z, c, c.rng("cam", 0), rgb)
    assert np.all(out[:10] == 0) and np.all(out[100:110] == 0)
    frac = float(np.mean(out[200:600] == 0))
    assert 0.005 < frac < 0.02


def test_rgb_noise_level_and_off_passes_through():
    c = cfg(read=2.0, shot=0.02, blur_px=0.0)
    img = np.full((H, W, 3), 100, np.uint8)
    out = rgb_noise(img, c, c.rng("cam", 0)).astype(float)
    assert np.std(out - 100) == pytest.approx(math.sqrt(0.02 * 100 + 4.0), rel=0.1)
    off = NoiseConfig()
    z = np.full((4, 4), 2.0, np.float32)
    r, d = apply(img, z, off, off.rng("cam", 0))
    assert r is img and d is z


def test_reproducible_per_seed_and_frame():
    c = cfg()
    z = np.full((64, 64), 2.0, np.float32)
    a = depth_noise(z, c, c.rng("cam", 3))
    b = depth_noise(z, c, c.rng("cam", 3))
    d = depth_noise(z, c, c.rng("cam", 4))
    assert np.array_equal(a, b) and not np.array_equal(a, d)


def _angle_deg(q1, q2):
    d = abs(sum(a * b for a, b in zip(q1, q2)))
    return math.degrees(2 * math.acos(min(1.0, d)))


def test_pose_error_deterministic_and_bounded():
    c = cfg(pose_mm=8.0, pose_deg=0.4)
    pos, q = [-1.3, 0.0, 2.2], list(look_at_quat([-1.3, 0.0, 2.2], [0.6, 0.0, 1.15]))
    shifts, comps = [], []
    for k in range(400):
        p2, q2, d = pose_error(pos, q, c, f"cam{k}")
        assert set(d) == {"dx_mm", "dy_mm", "dz_mm", "rx_deg", "ry_deg", "rz_deg", "angle_deg"}
        shifts += [d["dx_mm"], d["dy_mm"], d["dz_mm"]]
        comps += [d["rx_deg"], d["ry_deg"], d["rz_deg"]]
        assert max(abs(v) for v in shifts[-3:]) <= 3 * 8.0 + 1e-9
        assert d["angle_deg"] <= 3 * 0.4 * math.sqrt(3) + 1e-9
        assert math.sqrt(sum(v * v for v in q2)) == pytest.approx(1.0)
        assert _angle_deg(q, q2) == pytest.approx(d["angle_deg"], abs=1e-6)
        assert p2[0] - pos[0] == pytest.approx(d["dx_mm"] / 1000.0)
    assert np.std(shifts) == pytest.approx(8.0, rel=0.15)
    assert np.std(comps) == pytest.approx(0.4, rel=0.15)
    assert all(isinstance(v, float) for v in pose_error(pos, q, c, "cam1")[0] + pose_error(pos, q, c, "cam1")[1])
    assert pose_error(pos, q, c, "cam1") == pose_error(pos, q, c, "cam1")
    assert pose_error(pos, q, c, "cam1") != pose_error(pos, q, c, "cam2")
    other = cfg(pose_mm=8.0, pose_deg=0.4, seed=2)
    assert pose_error(pos, q, c, "cam1") != pose_error(pos, q, other, "cam1")
    p0, q0, d0 = pose_error(pos, q, cfg(), "cam1")
    assert (p0, q0, d0) == (pos, q, {})
    # a position-only error leaves the orientation alone
    _, qm, dm = pose_error(pos, q, cfg(pose_mm=5.0), "cam1")
    assert dm["angle_deg"] == 0.0 and _angle_deg(q, qm) < 1e-6


def test_pose_error_is_a_small_rotation_no_flip_at_nadir(manager):
    """Straight down, a rewritten target rolls the camera by up to 180 degrees; a composed
    rotation never does (checked on what the sim receives)."""
    eye, tgt = [0.0, 0.0, 2.0], [0.001, 0.0, 0.0]
    up0 = quat_rotate(look_at_quat(eye, tgt), (0, 0, 1))
    noise = {"enabled": True, "seed": 1, "pose_mm": 5.0, "pose_deg": 1.0}
    worst = 0.0
    for k in range(200):
        cam = IsaacCamera.new(_cam(f"nadir{k}", position=eye, target=tgt, noise=noise), {})
        a = cam._attrs
        q = look_at_quat(a["position"], a["target"]) if "target" in a else a["orientation_wxyz"]
        up = quat_rotate(q, (0, 0, 1))
        worst = max(worst, math.degrees(math.acos(max(-1.0, min(1.0, sum(x * y for x, y in zip(up, up0)))))))
    assert worst < 10.0, worst


def test_unknown_keys_and_bad_values_are_rejected():
    with pytest.raises(ValueError, match="unknown keys"):
        NoiseConfig.from_attrs({"enabled": True, "baseline": 95})
    with pytest.raises(ValueError, match="baseline_axis"):
        NoiseConfig.from_attrs({"baseline_axis": "z"})


def test_whole_number_fields_accept_floats():
    # protobuf Structs deliver every number as a float
    c = NoiseConfig.from_attrs({"enabled": True, "seed": 2.0, "grid_px": 4.0, "flying_px": 2.0,
                                "dark_level": 25.0, "shadow_sign": -1.0})
    for key in ("seed", "grid_px", "flying_px", "dark_level", "shadow_sign"):
        assert type(getattr(c, key)) is int, key
    assert (c.seed, c.flying_px, c.shadow_sign) == (2, 2, -1)
    z = np.full((4, 40), 3.0)
    z[:, 20:] = 0.8
    depth_noise(z, c, c.rng("cam", 0))                       # reaches range(flying_px)
    n = NoiseConfig.from_attrs({"seed": np.int64(3), "flying_px": np.float64(2.0)})
    assert n.seed == 3 and n.flying_px == 2


@pytest.mark.parametrize("bad", [
    {"seed": 2.5}, {"seed": True}, {"seed": "3"}, {"seed": None}, {"seed": -1},
    {"grid_px": 0}, {"grid_px": 2.5}, {"flying_px": 2.5}, {"flying_px": -1}, {"flying_px": 101},
    {"dark_level": 300}, {"dark_level": -1},
    {"shadow_sign": 0}, {"shadow_sign": 2}, {"shadow_sign": 1.5},
    {"baseline_axis": "z"}, {"baseline_axis": 3},
    {"subpixel": -0.1}, {"subpixel": float("nan")}, {"subpixel": "0.1"},
    {"hole_p": 1.5}, {"hole_p": -0.1}, {"dark_p": 2},
    {"min_range_mm": 7000}, {"min_range_mm": -1}, {"min_range_mm": 600, "max_range_mm": 600},
    {"max_range_mm": 400},
    {"baseline_mm": 0}, {"depth_hfov_deg": 0}, {"depth_hfov_deg": 180}, {"depth_f_px": 0},
    {"depth_f_px": -3}, {"edge_jump_mm": -1}, {"shot": -1}, {"read": -1},
    {"blur_px": -1}, {"blur_px": 21},
    {"pose_mm": -1}, {"pose_deg": -1}, {"pose_deg": 91},
    {"enabled": "false"}, {"enabled": 1},
])
def test_bad_noise_values_are_rejected(bad):
    with pytest.raises(ValueError):
        NoiseConfig.from_attrs(bad)


def test_noise_block_must_be_an_object_and_none_is_defaults():
    with pytest.raises(ValueError, match="object"):
        NoiseConfig.from_attrs([1, 2])
    assert NoiseConfig.from_attrs(None) == NoiseConfig()
    assert NoiseConfig.from_attrs({}) == NoiseConfig()
    assert NoiseConfig.from_attrs({"depth_f_px": None}).depth_f_px is None


def _row(n, fill):
    z = np.full((2, n), fill, np.float64)
    return z


def _clean_cfg(**kw):
    return cfg(subpixel=1e-6, baseline_axis="x", min_range_mm=100.0, **kw)


def test_shadow_stops_at_a_nearer_object():
    c = _clean_cfg(shadow_sign=-1)
    z = _row(1280, 3.0)
    z[:, 640:] = 0.6                                  # the occluder; its shadow falls left
    z[:, 600:620] = 0.55                              # a nearer object inside that shadow
    out = depth_noise(z, c, c.rng("cam", 0))[0]
    assert np.all(np.abs(out[600:620] - 0.55) < 0.01)          # not wiped out
    assert np.all(out[620:639] == 0)                           # the shadow itself is still there
    assert 0.6 <= out[639] <= 3.0                              # the flying pixel


def test_flying_pixels_stay_on_the_far_surface():
    c = _clean_cfg(shadow_sign=1, flying_px=5)
    z = _row(200, 0.8)
    z[:, :97] = 1.5
    z[:, 97:100] = 3.0
    out = depth_noise(z, c, c.rng("cam", 0))[0]
    assert np.all(np.abs(out[:97] - 1.5) < 0.01)               # the 1.5 m surface is untouched
    assert np.all(np.abs(out[100:] - 0.8) < 0.01)              # so is the 0.8 m one
    assert np.all((out[97:100] >= 0.8) & (out[97:100] <= 3.0))


def test_flying_pixels_stay_reproducible_per_seed():
    c = _clean_cfg(shadow_sign=-1, flying_px=3)
    z = _row(300, 2.5)
    z[:, 150:] = 1.0
    a = depth_noise(z, c, c.rng("cam", 7))
    assert np.array_equal(a, depth_noise(z, c, c.rng("cam", 7)))


# --- the camera model, on the mock sim ---


@pytest.fixture
def manager(monkeypatch):
    m = SimManager()
    m.mock = True
    m._booted.set()
    m._sim_thread_id = threading.get_ident()
    monkeypatch.setattr(SimManager, "_instance", m)
    return m

def _cam(name, **attrs):
    base = {"world": "sim-world", "depth": True, "width": 64, "height": 48}
    return ComponentConfig(name=name, attributes=dict_to_struct({**base, **attrs}))


def _depth_mm(images):
    dep = next(i for i in images if i.name == "depth").data
    w, h = struct.unpack(">qq", dep[8:24])
    return np.frombuffer(dep[24:], dtype=">u2").reshape(h, w).astype(float)


def test_camera_noise_off_is_the_clean_render(manager):
    cam = IsaacCamera.new(_cam("clean"), {})
    a = _depth_mm(asyncio.run(cam.get_images())[0])
    b = _depth_mm(asyncio.run(cam.get_images())[0])
    assert np.array_equal(a, b)


def test_camera_noise_changes_each_frame_and_reports_its_pose_error(manager):
    noise = {"enabled": True, "seed": 3, "hole_p": 0.0, "dark_p": 0.0, "min_range_mm": 100.0,
             "pose_mm": 8.0, "pose_deg": 0.4}
    cfg = _cam("noisy", position=[0.0, 0.0, 2.0], target=[1.0, 0.0, 0.0], noise=noise)
    IsaacCamera.validate_config(cfg)
    cam = IsaacCamera.new(cfg, {})
    a = _depth_mm(asyncio.run(cam.get_images())[0])
    b = _depth_mm(asyncio.run(cam.get_images())[0])
    assert not np.array_equal(a, b)
    rep = asyncio.run(cam.do_command({"command": "noise"}))
    assert rep["enabled"] and set(rep["pose_error"]) == {
        "dx_mm", "dy_mm", "dz_mm", "rx_deg", "ry_deg", "rz_deg", "angle_deg"}
    assert cam._attrs["position"] != [0.0, 0.0, 2.0]          # the sim got the true (moved) pose
    assert "orientation_wxyz" in cam._attrs and "target" not in cam._attrs


def test_camera_noise_config_is_validated(manager):
    with pytest.raises(ValueError, match="unknown keys"):
        IsaacCamera.validate_config(_cam("bad", noise={"enabled": True, "sigma": 1}))
    with pytest.raises(ValueError, match="position.*target"):
        IsaacCamera.validate_config(_cam("nopose", noise={"enabled": True, "pose_mm": 5.0}))


def test_camera_validate_rejects_bad_noise_before_frames(manager):
    with pytest.raises(ValueError, match="bad"):
        IsaacCamera.validate_config(_cam("bad", noise={"enabled": True, "seed": -1}))
    with pytest.raises(ValueError, match="bad"):
        IsaacCamera.validate_config(_cam("bad", noise={"enabled": True, "min_range_mm": 7000}))


def _frame_cam(name, noise, **attrs):
    c = _cam(name, noise=noise, **attrs)
    c.frame.parent = "world"
    c.frame.translation.x = 1000
    c.frame.translation.z = 2000
    c.frame.orientation.vector_degrees.x = 1.0
    c.frame.orientation.vector_degrees.theta = 90
    return c


def test_frame_oriented_camera_supports_pose_error(manager):
    noise = {"enabled": True, "seed": 4, "pose_mm": 5.0, "pose_deg": 0.5}
    config = _frame_cam("framed", noise)
    before = config.SerializeToString()
    IsaacCamera.validate_config(config)
    cam = IsaacCamera.new(config, {})
    q_cfg = camera_frame_orientation(config)
    q2 = cam._attrs["orientation_wxyz"]
    assert tuple(q2) != tuple(q_cfg) and 0 < _angle_deg(q_cfg, q2) < 4.0
    assert cam._attrs["camera_axes"] == "ros"
    assert cam._attrs["position"] != [1.0, 0.0, 2.0]
    assert math.dist(cam._attrs["position"], [1.0, 0.0, 2.0]) < 5 * 5.0 / 1000 * math.sqrt(3)
    assert config.SerializeToString() == before                # the frame system keeps the configured pose
    rep = asyncio.run(cam.do_command({"command": "noise"}))
    assert len(rep["pose_error"]) == 7
    assert _angle_deg(q_cfg, q2) == pytest.approx(rep["pose_error"]["angle_deg"], abs=1e-6)


def test_target_camera_gets_an_orientation_not_a_rewritten_target(manager):
    from isaac_module.sim_manager import camera_axes

    eye, tgt = [-1.3, 0.0, 2.2], [0.6, 0.0, 1.15]
    noise = {"enabled": True, "seed": 4, "pose_mm": 5.0, "pose_deg": 0.5}
    cam = IsaacCamera.new(_cam("tgt", position=eye, target=tgt, noise=noise), {})
    assert "target" not in cam._attrs and camera_axes(cam._attrs) == "world"
    assert 0 < _angle_deg(look_at_quat(eye, tgt), cam._attrs["orientation_wxyz"]) < 4.0
    assert all(type(v) is float for v in cam._attrs["position"] + cam._attrs["orientation_wxyz"])


def test_toggling_noise_is_live_and_reconfigure_is_idempotent(manager):
    eye, tgt = [-1.3, 0.0, 2.2], [0.6, 0.0, 1.15]
    on = {"enabled": True, "seed": 4, "pose_mm": 5.0, "pose_deg": 0.5}
    cam = IsaacCamera.new(_cam("tog", position=eye, target=tgt), {})
    assert cam._handle._attrs["target"] == tgt and "orientation_wxyz" not in cam._handle._attrs
    cam.reconfigure(_cam("tog", position=eye, target=tgt, noise=on), {})
    assert "orientation_wxyz" in cam._handle._attrs and "target" not in cam._handle._attrs
    cam.reconfigure(_cam("tog", position=eye, target=tgt, noise=on), {})     # unchanged: no ndarray compare error
    cam.reconfigure(_cam("tog", position=eye, target=tgt), {})
    assert cam._handle._attrs["target"] == tgt and "orientation_wxyz" not in cam._handle._attrs


def test_pose_error_placement_rules(manager):
    on = {"enabled": True, "pose_deg": 0.5}
    with pytest.raises(ValueError, match="parent_prim"):
        IsaacCamera.validate_config(_cam("p", position=[0, 0, 1], target=[1, 0, 0], parent_prim="/World/x", noise=on))
    nof = _cam("nof", noise=on)
    nof.frame.parent = "world"
    nof.frame.translation.x = 1000                              # position only, no orientation or target
    with pytest.raises(ValueError, match="orientation"):
        IsaacCamera.validate_config(nof)
    IsaacCamera.validate_config(_cam("legacy", position=[0, 0, 1], orientation_wxyz=[0.7071068, 0.7071068, 0, 0], noise=on))
    IsaacCamera.validate_config(_cam("off", noise={"enabled": False, "pose_deg": 0.5}))
    IsaacCamera.validate_config(_frame_cam("framed", on))


# --- follow-up: pin the pose maths, rpy cameras, placement and validation edges ---

Q_CFG = look_at_quat([-1.3, 0.4, 2.2], [0.6, -0.3, 1.15])   # a non-trivial configured orientation
VECS = [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.3, -0.5, 0.8)]


def _assert_world_left_rotation(q_cfg, q2, d):
    """q2 is the configured orientation turned by the reported rotation vector about the WORLD
    axes (on the left): rotating any vector by q2 equals rotating it by q_cfg, then by the
    reported rotation. A camera-frame composition or the opposite sign both fail this."""
    rv = (d["rx_deg"], d["ry_deg"], d["rz_deg"])
    dq = quat_from_axis_angle(rv, math.radians(d["angle_deg"]))
    for v in VECS:
        want = quat_rotate(dq, quat_rotate(tuple(q_cfg), v))
        assert quat_rotate(tuple(q2), v) == pytest.approx(want, abs=1e-9)


def test_pose_error_rotates_about_the_world_axes_with_the_reported_sign():
    c = cfg(pose_deg=3.0)
    for k in range(20):
        _, q2, d = pose_error([0.0, 0.0, 1.0], list(Q_CFG), c, f"cam{k}")
        assert d["angle_deg"] > 0.1
        _assert_world_left_rotation(Q_CFG, q2, d)


def test_cameras_get_the_reported_rotation_for_target_quat_rpy_and_frame(manager):
    on = {"enabled": True, "seed": 5, "pose_mm": 4.0, "pose_deg": 3.0}
    eye = [-1.3, 0.4, 2.2]
    q_leg = tuple(look_at_quat(eye, [0.6, -0.3, 1.15]))
    framed = _frame_cam("rot_frame", on)
    cases = {
        "rot_target": (_cam("rot_target", position=eye, target=[0.6, -0.3, 1.15], noise=on), q_leg),
        "rot_quat": (_cam("rot_quat", position=eye, orientation_wxyz=list(q_leg), noise=on), q_leg),
        "rot_rpy": (_cam("rot_rpy", position=eye, orientation_rpy_deg=[10, 20, 30], noise=on),
                    tuple(quat_from_euler_deg(10, 20, 30))),
        "rot_frame": (framed, tuple(camera_frame_orientation(framed))),
    }
    for name, (config, q_cfg) in cases.items():
        IsaacCamera.validate_config(config)
        cam = IsaacCamera.new(config, {})
        d = cam._pose_drawn
        assert d["angle_deg"] > 0.1, name
        _assert_world_left_rotation(q_cfg, cam._attrs["orientation_wxyz"], d)


def test_rpy_oriented_camera_supports_pose_error(manager):
    on = {"enabled": True, "seed": 6, "pose_mm": 5.0, "pose_deg": 0.5}
    eye = [0.5, -0.2, 1.5]
    config = _cam("rpy", position=eye, orientation_rpy_deg=[10, 20, 30], noise=on)
    IsaacCamera.validate_config(config)
    cam = IsaacCamera.new(config, {})
    q_cfg = quat_from_euler_deg(10, 20, 30)
    assert "orientation_rpy_deg" not in cam._attrs and "target" not in cam._attrs
    assert _angle_deg(q_cfg, cam._attrs["orientation_wxyz"]) == pytest.approx(cam._pose_drawn["angle_deg"], abs=1e-6)
    assert cam._attrs["position"] != eye
    # off again: the handle gets the rpy it was configured with, nothing else
    cam.reconfigure(_cam("rpy", position=eye, orientation_rpy_deg=[10, 20, 30]), {})
    assert cam._handle._attrs["orientation_rpy_deg"] == [10, 20, 30]
    assert "orientation_wxyz" not in cam._handle._attrs


def test_parent_prim_with_pose_error_is_refused_for_that_reason(manager):
    on = {"enabled": True, "pose_deg": 0.5}
    config = _cam("pp", position=[0, 0, 1], orientation_wxyz=[1, 0, 0, 0], parent_prim="/World/x", noise=on)
    with pytest.raises(ValueError, match=r"pp: noise\.pose_mm/pose_deg need a fixed camera"):
        IsaacCamera.validate_config(config)
    IsaacCamera.validate_config(_cam("pp", position=[0, 0, 1], orientation_wxyz=[1, 0, 0, 0],
                                     parent_prim="/World/x", noise={"enabled": True}))


def test_rotation_draws_are_clipped_at_three_sigma():
    sd = 1.0
    c = cfg(pose_deg=sd)
    biggest = 0.0
    for k in range(5000):
        _, _, d = pose_error([0.0, 0.0, 1.0], list(Q_CFG), c, f"cam{k}")
        biggest = max(biggest, abs(d["rx_deg"]), abs(d["ry_deg"]), abs(d["rz_deg"]))
    assert biggest <= 3 * sd + 1e-9
    assert biggest == pytest.approx(3 * sd, abs=1e-9)           # the clip is reached, not just unreached


def test_pose_deg_is_capped_so_the_reported_angle_is_the_real_one():
    NoiseConfig.from_attrs({"enabled": True, "pose_deg": 30})
    with pytest.raises(ValueError, match="pose_deg"):
        NoiseConfig.from_attrs({"enabled": True, "pose_deg": 31})
    c = cfg(pose_deg=30.0)
    for k in range(300):
        _, q2, d = pose_error([0.0, 0.0, 1.0], list(Q_CFG), c, f"cam{k}")
        assert d["angle_deg"] < 180.0
        assert _angle_deg(Q_CFG, q2) == pytest.approx(d["angle_deg"], abs=1e-6)


def test_zero_pose_error_leaves_the_configured_attrs_alone(manager):
    eye, tgt = [-1.3, 0.0, 2.2], [0.6, 0.0, 1.15]
    for noise in ({"enabled": True, "seed": 4},
                  {"enabled": True, "seed": 4, "pose_mm": 0, "pose_deg": 0}):
        cam = IsaacCamera.new(_cam("zero", position=eye, target=tgt, noise=noise), {})
        assert cam._handle._attrs["target"] == tgt and cam._handle._attrs["position"] == eye
        assert "orientation_wxyz" not in cam._handle._attrs
        assert cam._pose_drawn == {}


@pytest.mark.parametrize("attrs", [
    {"position": [0, 0], "target": [1, 0, 0]},
    {"position": [0, 0, 1, 2], "target": [1, 0, 0]},
    {"position": 5, "target": [1, 0, 0]},
    {"position": [0, 0, 1], "target": [1, 0]},
    {"position": [0, 0, 1], "orientation_wxyz": [0, 0, 0, 0]},
    {"position": [0, 0, 1], "orientation_wxyz": [1, 0, 0]},
    {"position": [0, 0, 1], "orientation_wxyz": [1, 0, 0, 0, 0]},
    {"position": [0, 0, 1], "orientation_rpy_deg": [0, 0]},
    {"position": [0, 0, 1], "orientation_rpy_deg": 3},
])
def test_malformed_pose_attrs_with_pose_noise_name_the_camera(manager, attrs):
    with pytest.raises(ValueError, match="badpose: noise.pose_mm/pose_deg"):
        IsaacCamera.validate_config(_cam("badpose", noise={"enabled": True, "pose_deg": 0.5}, **attrs))
