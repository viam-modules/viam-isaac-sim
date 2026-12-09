"""The world's `lighting` attribute: lights configured the same way as in
viam-labs:mujoco-sim, so a MuJoCo world's lights work here unchanged.

  "lighting": {
    "lights": [
      {"type": "directional", "direction": [0.3, 0.2, -1], "color": [1, 0.95, 0.9]},
      {"type": "spot", "position": [0.5, 0, 1.5], "direction": [0, 0, -1],
       "cutoff_deg": 40, "shadows": false}
    ],
    "keep_default_light": false
  }

Setting `lights` replaces the module's default lights (those of Isaac's
default environment, or the fallback lights added without it); [] leaves the
world unlit apart from `dome_light` and any lights in a `usd_stage`.
keep_default_light keeps the default lights alongside. A light's color is also
its brightness, scaling linearly; the default [0.7, 0.7, 0.7] was tuned to
look right as a scene's only light.

MuJoCo's other lighting keys (headlight, skybox, shadows, shadow_size,
reflections, antialias) have no Isaac equivalent here; they are accepted so a
MuJoCo config still loads, and logged as ignored.

Nothing here imports Isaac at module level; author() takes the stage.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .spatial import Quat, Vec3, quat_from_axis_angle

LIGHT_TYPES = ("directional", "spot", "point")
DEFAULT_COLOR = (0.7, 0.7, 0.7)
DEFAULT_CUTOFF_DEG = 45.0
DEFAULT_HEIGHT_M = 3.0
# Tuned by eye in a camera image: Isaac's fallback sun (3000) was far too
# bright as the only light, and color [0.15]*3 at that scale looked right. The
# default color (0.7 grey) gives that brightness
DEFAULT_LIGHT_INTENSITY = 3000.0 * 0.15
DIRECTIONAL_INTENSITY = DEFAULT_LIGHT_INTENSITY / 0.7
# Spot and point lights are normalized sphere lights, whose illuminance at
# distance d is about intensity / (4 d^2): this matches the directional light
# at 2 m
SPHERE_INTENSITY = DIRECTIONAL_INTENSITY * 4 * 2.0**2
SPHERE_RADIUS_M = 0.05
# where the module's own default lights live; a usd_stage's lights are left alone
DEFAULT_LIGHT_ROOTS = (
    "/World/defaultGroundPlane",
    "/World/DefaultDistantLight",
    "/World/DefaultDomeLight",
)
LIGHTS_ROOT = "/World/Lights"
# MuJoCo lighting keys that have no Isaac counterpart here
IGNORED_KEYS = ("headlight", "skybox", "shadows", "shadow_size", "reflections", "antialias")
LIGHT_KEYS = {"type", "position", "direction", "color", "shadows", "cutoff_deg"}


@dataclass(frozen=True)
class LightSpec:
    type: str
    position: Vec3
    direction: Vec3  # unit length
    color: tuple[float, float, float]
    shadows: bool
    cutoff_deg: float


@dataclass(frozen=True)
class LightingSpec:
    """lights is None when the config sets none: the default lights stay."""

    lights: tuple[LightSpec, ...] | None
    keep_default_light: bool
    ignored: tuple[str, ...]

    @property
    def replaces_default_lights(self) -> bool:
        return self.lights is not None and not self.keep_default_light


def _vector(value: Any, label: str) -> tuple[float, float, float]:
    if not (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
            for v in value
        )
    ):
        raise ValueError(f"{label} must be a list of 3 numbers")
    return (float(value[0]), float(value[1]), float(value[2]))


def _default_position(kind: str, direction: Vec3) -> Vec3:
    """As in MuJoCo: a directional light pointing down sits 3 m up along its
    ray through the world origin; anything else at [0, 0, 3]."""
    if kind == "directional" and direction[2] < 0:
        scale = DEFAULT_HEIGHT_M / -direction[2]
        return (-direction[0] * scale, -direction[1] * scale, DEFAULT_HEIGHT_M)
    return (0.0, 0.0, DEFAULT_HEIGHT_M)


def parse_light(raw: Any, label: str) -> LightSpec:
    if not isinstance(raw, Mapping):
        raise ValueError(f"{label} must be an object")
    unknown = sorted(set(raw) - LIGHT_KEYS)
    if unknown:
        raise ValueError(f"{label}: unknown keys {unknown}; known: {sorted(LIGHT_KEYS)}")
    kind = raw.get("type", "directional")
    if kind not in LIGHT_TYPES:
        raise ValueError(f"{label}.type must be one of {list(LIGHT_TYPES)}, got {kind!r}")
    direction = _vector(raw.get("direction", [0, 0, -1]), f"{label}.direction")
    length = math.sqrt(sum(v * v for v in direction))
    if length == 0:
        raise ValueError(f"{label}.direction must not be zero")
    direction = (direction[0] / length, direction[1] / length, direction[2] / length)
    position = (
        _vector(raw["position"], f"{label}.position")
        if "position" in raw
        else _default_position(kind, direction)
    )
    color = _vector(raw.get("color", list(DEFAULT_COLOR)), f"{label}.color")
    if not all(0.0 <= c <= 1.0 for c in color):
        raise ValueError(f"{label}.color values must be from 0 to 1")
    shadows = raw.get("shadows", True)
    if not isinstance(shadows, bool):
        raise ValueError(f"{label}.shadows must be true or false")
    cutoff = raw.get("cutoff_deg", DEFAULT_CUTOFF_DEG)
    if "cutoff_deg" in raw and kind != "spot":
        raise ValueError(f"{label}.cutoff_deg only applies to a spot light")
    if isinstance(cutoff, bool) or not isinstance(cutoff, (int, float)):
        raise ValueError(f"{label}.cutoff_deg must be a number")
    if not 0.0 < float(cutoff) <= 90.0:
        raise ValueError(f"{label}.cutoff_deg must be more than 0 and at most 90")
    return LightSpec(kind, position, direction, color, shadows, float(cutoff))


def parse_lighting(raw: Any) -> LightingSpec:
    """The world's `lighting` attribute; None (unset) changes nothing."""
    if raw is None:
        return LightingSpec(None, False, ())
    if not isinstance(raw, Mapping):
        raise ValueError("lighting must be an object, e.g. {\"lights\": [...]}")
    known = {"lights", "keep_default_light", *IGNORED_KEYS}
    unknown = sorted(set(raw) - known)
    if unknown:
        raise ValueError(f"lighting: unknown keys {unknown}; known: {sorted(known)}")
    keep = raw.get("keep_default_light", False)
    if not isinstance(keep, bool):
        raise ValueError("lighting.keep_default_light must be true or false")
    lights = None
    if "lights" in raw:
        if not isinstance(raw["lights"], (list, tuple)):
            raise ValueError("lighting.lights must be a list")
        lights = tuple(
            parse_light(light, f"lighting.lights[{index}]")
            for index, light in enumerate(raw["lights"])
        )
    ignored = tuple(key for key in IGNORED_KEYS if key in raw)
    return LightingSpec(lights, keep, ignored)


def orientation_for(direction: Vec3) -> Quat:
    """(w, x, y, z) turning a USD light's emission axis (-Z) onto direction."""
    fx, fy, fz = 0.0, 0.0, -1.0
    dx, dy, dz = direction
    dot = fx * dx + fy * dy + fz * dz
    if dot > 1.0 - 1e-12:
        return (1.0, 0.0, 0.0, 0.0)
    if dot < -1.0 + 1e-12:
        return (0.0, 1.0, 0.0, 0.0)  # half a turn about X: -Z to +Z
    axis = (fy * dz - fz * dy, fz * dx - fx * dz, fx * dy - fy * dx)
    return quat_from_axis_angle(axis, math.acos(max(-1.0, min(1.0, dot))))


def _is_light(prim: Any) -> bool:
    from pxr import UsdLux

    light_api = getattr(UsdLux, "LightAPI", None)
    if light_api is not None and prim.HasAPI(light_api):
        return True
    bases = tuple(
        cls
        for cls in (
            getattr(UsdLux, "BoundableLightBase", None),
            getattr(UsdLux, "NonboundableLightBase", None),
            getattr(UsdLux, "Light", None),
        )
        if cls is not None
    )
    return any(cls(prim) for cls in bases)


def default_light_paths(stage: Any) -> list[str]:
    """The module's own default lights in the stage."""
    from pxr import Usd

    paths = []
    for root in DEFAULT_LIGHT_ROOTS:
        prim = stage.GetPrimAtPath(root)
        if not prim.IsValid():
            continue
        for candidate in Usd.PrimRange(prim):
            if _is_light(candidate):
                paths.append(str(candidate.GetPath()))
    return paths


def author(stage: Any, spec: LightingSpec) -> None:
    """Make the stage's lights match spec: rebuild /World/Lights and switch
    the default lights on or off. Safe to call again on every reconfigure."""
    from pxr import Gf, Sdf, UsdGeom, UsdLux

    for path in default_light_paths(stage):
        # hidden rather than deactivated: an inactive prim drops out of
        # default_light_paths, so it could never be switched back on
        prim = stage.GetPrimAtPath(path)
        visibility = UsdGeom.Imageable(prim).GetVisibilityAttr()
        visibility.Set(
            UsdGeom.Tokens.invisible if spec.replaces_default_lights else UsdGeom.Tokens.inherited
        )
    if stage.GetPrimAtPath(LIGHTS_ROOT).IsValid():
        stage.RemovePrim(LIGHTS_ROOT)
    if not spec.lights:
        return
    UsdGeom.Xform.Define(stage, Sdf.Path(LIGHTS_ROOT))
    for index, light in enumerate(spec.lights):
        path = Sdf.Path(f"{LIGHTS_ROOT}/light_{index}")
        if light.type == "directional":
            usd_light = UsdLux.DistantLight.Define(stage, path)
            usd_light.CreateAngleAttr(0.53)  # the sun's, as Isaac's default
            usd_light.CreateIntensityAttr(DIRECTIONAL_INTENSITY)
        else:
            usd_light = UsdLux.SphereLight.Define(stage, path)
            usd_light.CreateRadiusAttr(SPHERE_RADIUS_M)
            usd_light.CreateNormalizeAttr(True)
            usd_light.CreateIntensityAttr(SPHERE_INTENSITY)
            if light.type == "spot":
                shaping = UsdLux.ShapingAPI.Apply(usd_light.GetPrim())
                shaping.CreateShapingConeAngleAttr(light.cutoff_deg)
                shaping.CreateShapingConeSoftnessAttr(0.0)
        usd_light.CreateColorAttr(Gf.Vec3f(*light.color))
        if not light.shadows:
            UsdLux.ShadowAPI.Apply(usd_light.GetPrim()).CreateShadowEnableAttr(False)
        xform = UsdGeom.Xformable(usd_light.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(*light.position))
        w, x, y, z = orientation_for(light.direction)
        xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))


def describe(spec: LightingSpec) -> Sequence[str]:
    """One line per light, for the log."""
    if spec.lights is None:
        return []
    return [
        f"{light.type} light at {list(light.position)} pointing {[round(v, 3) for v in light.direction]}"
        for light in spec.lights
    ]
