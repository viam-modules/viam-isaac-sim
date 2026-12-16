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
from isaac_module.sim_manager import SimManager
from isaac_module.noise import NoiseConfig, apply, depth_noise, pose_error, rgb_noise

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


def test_pose_error_magnitude_and_once_per_camera():
    c = cfg(pose_mm=8.0, pose_deg=0.4)
    eye, tgt = [-1.3, 0.0, 2.2], [0.6, 0.0, 1.15]
    shifts, angs = [], []
    for k in range(400):
        e2, t2, d = pose_error(eye, tgt, c, f"cam{k}")
        shifts += [d["dx_mm"], d["dy_mm"], d["dz_mm"]]
        angs += [d["dyaw_deg"], d["dpitch_deg"]]
        assert math.dist(e2, t2) == pytest.approx(math.dist(eye, tgt), rel=1e-6)
    assert np.std(shifts) == pytest.approx(8.0, rel=0.15)
    assert np.std(angs) == pytest.approx(0.4, rel=0.15)
    assert pose_error(eye, tgt, c, "cam1") == pose_error(eye, tgt, c, "cam1")


def test_unknown_keys_and_bad_values_are_rejected():
    with pytest.raises(ValueError, match="unknown keys"):
        NoiseConfig.from_attrs({"enabled": True, "baseline": 95})
    with pytest.raises(ValueError, match="baseline_axis"):
        NoiseConfig.from_attrs({"baseline_axis": "z"})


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
    assert rep["enabled"] and set(rep["pose_error"]) == {"dx_mm", "dy_mm", "dz_mm", "dyaw_deg", "dpitch_deg"}
    assert cam._attrs["position"] != [0.0, 0.0, 2.0]          # the sim got the true (moved) pose


def test_camera_noise_config_is_validated(manager):
    with pytest.raises(ValueError, match="unknown keys"):
        IsaacCamera.validate_config(_cam("bad", noise={"enabled": True, "sigma": 1}))
    with pytest.raises(ValueError, match="position.*target"):
        IsaacCamera.validate_config(_cam("nopose", noise={"enabled": True, "pose_mm": 5.0}))
