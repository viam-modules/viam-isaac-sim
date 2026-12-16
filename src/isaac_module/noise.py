"""Sensor noise for simulated RGB-D cameras: what a RealSense D4xx does to a perfect render.

Pure numpy, no Isaac: unit-tested off-sim, and importable offline so recorded clean frames
can be noised the same way per seed. Configured per camera with a `noise` attribute block
(models/camera.py); off unless `enabled`. Defaults are a D455 at 1280 x 720.

Depth (metres, 0 = no return), in this order:
  1. axial noise in disparity, correlated over a `grid_px` window (stereo matching is): a
     disparity error field N(0, subpixel) on a coarse grid, bilinearly upsampled, so
     sigma_z = z^2 * subpixel / (f_depth * baseline);
  2. flying pixels: within `flying_px` of a depth jump over `edge_jump_mm`, on the far side,
     a value between the near and far surfaces (they stop where the far surface does);
  3. the IR shadow: past a near-to-far edge, in the baseline's direction, the disparity
     difference's worth of pixels have no return (it stops at a nearer surface);
  4. holes: `hole_p` of pixels at random, and `dark_p` of the very dark ones (RGB < `dark_level`);
  5. range: nothing nearer than `min_range_mm` or further than `max_range_mm`.
Colour: shot + read noise (sigma^2 = shot * I + read^2) after a `blur_px` Gaussian.

Pose: `pose_error(position, orientation, cfg, name)` places a fixed camera off its configured
pose, drawn once: an offset N(0, `pose_mm`) per axis and a small rotation whose components
about the three world axes (roll included) are N(0, `pose_deg`), composed on the left of the
configured orientation (a rotation, so no flip near straight down). Draws are clipped at 3 sigma.
"""
from __future__ import annotations

import math
import numbers
import zlib
from dataclasses import dataclass, fields
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .spatial import quat_from_axis_angle, quat_mul


def _number(key: str, v: Any) -> Any:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (numbers.Integral, numbers.Real)):
        raise ValueError(f"noise.{key} must be a number, got {v!r}")
    if not math.isfinite(v):
        raise ValueError(f"noise.{key} must be finite, got {v!r}")
    return v


def _check_range(key: str, v: Any, lo, hi, open_lo: bool = False, open_hi: bool = False) -> None:
    if lo is not None and (v <= lo if open_lo else v < lo):
        raise ValueError(f"noise.{key} must be {'>' if open_lo else '>='} {lo}, got {v!r}")
    if hi is not None and (v >= hi if open_hi else v > hi):
        raise ValueError(f"noise.{key} must be {'<' if open_hi else '<='} {hi}, got {v!r}")


def _whole(key: str, v: Any, lo=None, hi=None) -> int:
    v = _number(key, v)
    if v != int(v):
        raise ValueError(f"noise.{key} must be a whole number, got {v!r}")
    v = int(v)
    _check_range(key, v, lo, hi)
    return v


def _real(key: str, v: Any, lo=None, hi=None, open_lo: bool = False, open_hi: bool = False) -> float:
    v = float(_number(key, v))
    _check_range(key, v, lo, hi, open_lo, open_hi)
    return v


@dataclass
class NoiseConfig:
    enabled: bool = False
    seed: int = 0
    baseline_mm: float = 95.0          # D455; D435 is 50
    depth_hfov_deg: float = 87.0       # the depth imager's FOV across the image's baseline-free axis
    depth_f_px: Optional[float] = None  # overrides depth_hfov_deg
    subpixel: float = 0.08             # RMS disparity error, px
    grid_px: int = 4
    baseline_axis: str = "x"           # image axis the stereo baseline runs along ("y": portrait)
    shadow_sign: int = -1              # the shadow falls toward -axis of near edges (left on a D4xx)
    edge_jump_mm: float = 40.0
    flying_px: int = 1
    hole_p: float = 0.003
    dark_level: int = 25
    dark_p: float = 0.3
    min_range_mm: float = 520.0        # D455 at 1280 x 720 (D435: ~280)
    max_range_mm: float = 6000.0
    shot: float = 0.02                 # colour: variance per DN of signal
    read: float = 2.0                  # colour: read noise DN
    blur_px: float = 0.6
    pose_mm: float = 0.0               # fixed-camera pose error (true vs configured), per axis
    pose_deg: float = 0.0

    @classmethod
    def from_attrs(cls, d: Optional[Mapping[str, Any]]) -> "NoiseConfig":
        """From a camera's `noise` attribute block; unknown keys and bad values are an error.
        Struct numbers arrive as floats, so whole-number fields accept 2.0 (not 2.5)."""
        if d is None:
            d = {}
        if not isinstance(d, Mapping):
            raise ValueError("noise must be an object")
        d = dict(d)
        names = {f.name for f in fields(cls)}
        unknown = sorted(set(d) - names)
        if unknown:
            raise ValueError(f"noise: unknown keys {unknown}; known: {sorted(names)}")
        cfg = cls(**d)
        if not isinstance(cfg.enabled, (bool, np.bool_)):
            raise ValueError("noise.enabled must be true or false")
        cfg.enabled = bool(cfg.enabled)
        cfg.seed = _whole("seed", cfg.seed, 0)
        cfg.grid_px = _whole("grid_px", cfg.grid_px, 1)
        cfg.flying_px = _whole("flying_px", cfg.flying_px, 0, 100)
        cfg.dark_level = _whole("dark_level", cfg.dark_level, 0, 255)
        cfg.shadow_sign = _whole("shadow_sign", cfg.shadow_sign)
        if cfg.shadow_sign not in (-1, 1):
            raise ValueError("noise.shadow_sign must be -1 or 1")
        if cfg.baseline_axis not in ("x", "y"):
            raise ValueError('noise.baseline_axis must be "x" or "y"')
        cfg.baseline_mm = _real("baseline_mm", cfg.baseline_mm, 0, open_lo=True)
        cfg.depth_hfov_deg = _real("depth_hfov_deg", cfg.depth_hfov_deg, 0, 180, open_lo=True, open_hi=True)
        if cfg.depth_f_px is not None:
            cfg.depth_f_px = _real("depth_f_px", cfg.depth_f_px, 0, open_lo=True)
        cfg.subpixel = _real("subpixel", cfg.subpixel, 0)
        cfg.edge_jump_mm = _real("edge_jump_mm", cfg.edge_jump_mm, 0)
        cfg.hole_p = _real("hole_p", cfg.hole_p, 0, 1)
        cfg.dark_p = _real("dark_p", cfg.dark_p, 0, 1)
        cfg.min_range_mm = _real("min_range_mm", cfg.min_range_mm, 0)
        cfg.max_range_mm = _real("max_range_mm", cfg.max_range_mm, 0)
        if cfg.max_range_mm <= cfg.min_range_mm:
            raise ValueError(
                f"noise.max_range_mm ({cfg.max_range_mm}) must exceed min_range_mm ({cfg.min_range_mm})"
            )
        cfg.shot = _real("shot", cfg.shot, 0)
        cfg.read = _real("read", cfg.read, 0)
        cfg.blur_px = _real("blur_px", cfg.blur_px, 0, 20)
        cfg.pose_mm = _real("pose_mm", cfg.pose_mm, 0)
        cfg.pose_deg = _real("pose_deg", cfg.pose_deg, 0, 30)
        return cfg

    def rng(self, name: str, n: int) -> np.random.Generator:
        """Per camera and per frame, reproducible from the seed."""
        return np.random.default_rng([int(self.seed), zlib.crc32(name.encode()), int(n)])

    def focal(self, width: int, height: int) -> float:
        if self.depth_f_px:
            return float(self.depth_f_px)
        across = height if self.baseline_axis == "y" else width
        return (across / 2) / math.tan(math.radians(self.depth_hfov_deg) / 2)


def _upsample(g: np.ndarray, h: int, w: int) -> np.ndarray:
    """Bilinear, grid to (h, w)."""
    gh, gw = g.shape
    ys = np.linspace(0, gh - 1, h)
    xs = np.linspace(0, gw - 1, w)
    y0 = np.floor(ys).astype(int)
    y1 = np.minimum(y0 + 1, gh - 1)
    fy = (ys - y0)[:, None]
    x0 = np.floor(xs).astype(int)
    x1 = np.minimum(x0 + 1, gw - 1)
    fx = (xs - x0)[None, :]
    a = g[y0][:, x0] * (1 - fx) + g[y0][:, x1] * fx
    b = g[y1][:, x0] * (1 - fx) + g[y1][:, x1] * fx
    return a * (1 - fy) + b * fy


def _blur(img: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return img
    r = max(1, math.ceil(2.5 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = img.astype(np.float32)
    for ax in (0, 1):
        pad = [(0, 0)] * out.ndim
        pad[ax] = (r, r)
        p = np.pad(out, pad, mode="edge")
        acc = np.zeros_like(out)
        for i, kv in enumerate(k):
            sl = [slice(None)] * out.ndim
            sl[ax] = slice(i, i + out.shape[ax])
            acc += kv * p[tuple(sl)]
        out = acc
    return out


def depth_noise(depth_m: np.ndarray, cfg: NoiseConfig, rng: np.random.Generator,
                rgb: Optional[np.ndarray] = None) -> np.ndarray:
    z = np.asarray(depth_m, dtype=np.float64).copy()
    h, w = z.shape
    valid = np.isfinite(z) & (z > 0)
    z[~valid] = 0.0
    f = cfg.focal(w, h)
    fb = f * cfg.baseline_mm / 1000.0                     # px * m
    # 1. axial, through disparity, correlated over the matching window
    g = max(1, int(cfg.grid_px))
    field_ = _upsample(rng.normal(0.0, cfg.subpixel, (h // g + 2, w // g + 2)), h, w)
    # the coarse field alone undershoots the per-pixel RMS after interpolation; scale it back
    field_ *= cfg.subpixel / max(1e-9, float(field_.std()))
    with np.errstate(divide="ignore", invalid="ignore"):
        disp = np.where(valid, fb / np.where(valid, z, 1.0), 0.0)
        zn = np.where(valid & (disp + field_ > 1e-6), fb / (disp + field_), 0.0)
    out = zn
    # 2. flying pixels, and 3. the IR shadow, along the baseline axis
    axis = 0 if cfg.baseline_axis == "y" else 1
    a = np.moveaxis(z, axis, 1)                          # baseline along columns
    o = np.moveaxis(out, axis, 1)
    jump = cfg.edge_jump_mm / 1000.0
    d = np.diff(a, axis=1)                               # a[:, i+1] - a[:, i]
    edge = (np.abs(d) > jump) & (a[:, :-1] > 0) & (a[:, 1:] > 0)
    rows, cols = np.nonzero(edge)
    for r, c in zip(rows.tolist(), cols.tolist()):
        near_i, far_i = (c, c + 1) if a[r, c] < a[r, c + 1] else (c + 1, c)
        zn_, zf_ = a[r, near_i], a[r, far_i]
        step = 1 if far_i > near_i else -1
        us = rng.uniform(0.0, 1.0, cfg.flying_px)
        kf = 0
        for k in range(cfg.flying_px):                   # 2. only onto the far surface
            j = far_i + k * step
            if not 0 <= j < a.shape[1] or a[r, j] <= 0:
                break
            if k > 0 and abs(a[r, j] - a[r, j - step]) > jump:
                break                                     # another surface starts here
            o[r, j] = zf_ + us[k] * (zn_ - zf_)
            kf += 1
        if step == cfg.shadow_sign:                       # 3. far side lies the shadow's way
            n = round(fb * (1.0 / zn_ - 1.0 / zf_))
            j0 = far_i + kf * step
            for k in range(n):
                j = j0 + k * step
                if not 0 <= j < a.shape[1] or 0 < a[r, j] <= zn_ + jump:
                    break                                 # a surface as near as the occluder
                o[r, j] = 0.0
    out = np.moveaxis(o, 1, axis)
    # 4. holes
    out[rng.random((h, w)) < cfg.hole_p] = 0.0
    if rgb is not None and cfg.dark_p > 0:
        lum = np.asarray(rgb, dtype=np.float32)[..., :3].mean(axis=-1)
        out[(lum < cfg.dark_level) & (rng.random((h, w)) < cfg.dark_p)] = 0.0
    # 5. range
    out[(out < cfg.min_range_mm / 1000.0) | (out > cfg.max_range_mm / 1000.0)] = 0.0
    out[~valid] = 0.0
    return out.astype(np.float32)


def rgb_noise(rgb: np.ndarray, cfg: NoiseConfig, rng: np.random.Generator) -> np.ndarray:
    img = _blur(np.asarray(rgb)[..., :3], cfg.blur_px)
    sigma = np.sqrt(np.maximum(cfg.shot * img, 0.0) + cfg.read ** 2)
    img = img + rng.normal(0.0, 1.0, img.shape) * sigma
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def apply(rgb: Optional[np.ndarray], depth_m: Optional[np.ndarray], cfg: NoiseConfig,
          rng: np.random.Generator) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """(rgb, depth) with this camera's noise; unchanged when the config is off."""
    if not cfg.enabled:
        return rgb, depth_m
    d = depth_noise(depth_m, cfg, rng, rgb) if depth_m is not None else None
    c = rgb_noise(rgb, cfg, rng) if rgb is not None else None
    return c, d


def pose_error(position: Sequence[float], orientation_wxyz: Sequence[float], cfg: NoiseConfig,
               name: str) -> Tuple[list, list, Dict[str, float]]:
    """The camera's true pose: the configured one (position in metres, (w,x,y,z)) moved by the
    pose error, drawn once from the seed and the camera's name. The rotation is a rotation
    vector with independent N(0, pose_deg) components about the world axes (degrees), applied
    on the left of the configured orientation. Returns position, orientation and what was drawn."""
    if not cfg.enabled or (cfg.pose_mm <= 0 and cfg.pose_deg <= 0):
        return [float(v) for v in position], [float(v) for v in orientation_wxyz], {}
    rng = cfg.rng(name, 2**31)                 # its own stream, apart from any frame number
    sm = cfg.pose_mm / 1000.0                  # metres (camera attrs are metres)
    shift = np.clip(rng.normal(0.0, sm, 3), -3 * sm, 3 * sm)
    sd = cfg.pose_deg
    rv = np.clip(rng.normal(0.0, sd, 3), -3 * sd, 3 * sd)    # degrees about world x, y, z
    angle = float(np.linalg.norm(rv))
    dq = quat_from_axis_angle(tuple(float(v) for v in rv), math.radians(angle))
    q = quat_mul(dq, tuple(float(v) for v in orientation_wxyz))
    n = math.sqrt(sum(v * v for v in q))
    q2 = [float(v / n) for v in q]
    p2 = [float(p + d) for p, d in zip(position, shift)]
    drawn = {"dx_mm": float(shift[0] * 1000), "dy_mm": float(shift[1] * 1000), "dz_mm": float(shift[2] * 1000),
             "rx_deg": float(rv[0]), "ry_deg": float(rv[1]), "rz_deg": float(rv[2]), "angle_deg": angle}
    return p2, q2, drawn
