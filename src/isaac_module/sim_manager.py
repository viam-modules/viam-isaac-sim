"""The singleton that owns Isaac Sim.

Isaac Sim (Omniverse Kit) wants to be created and stepped from a single
thread, so the module runs it on the process main thread (see main.py) and
everything else - the Viam module server, component handlers - submits work
to that thread through a queue. Handles returned by create_arm/create_camera/
create_base wrap that queue so component models can stay simple.

A "mock" backend (world attribute: {"mock": true}) implements the same
handle interfaces with plain python so the module can run and be tested on
machines without Isaac Sim installed.
"""

import dataclasses
import weakref
import hashlib
import logging
import math
import os
import queue
import random
import re
import shutil
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

import viam.logging
from viam.logging import getLogger

from .bodies import (
    BodyHandle,
    BuoyancySpec,
    MockBodyHandle,
    MotorHandle,
    MovementSensorHandle,
    MovementSensorSpec,
)
from .wheeled import (
    DiffGoal,
    ackermann_clamp,
    parse_wheel_sides,
    parse_wheeled_attrs,
    stage_footprint,
    stage_wheels,
    wants_closed_loop,
)
from .scale import GRAVITY, MockScaleHandle, ScaleHandle, ScaleSpec
from .spatial import quat_rotate
from .force_torque import ForceTorqueHandle
from .world_state import (
    MAX_MESH_BYTES,
    Collider,
    Obstacle,
    parse_collider,
    ply_bytes,
)

if TYPE_CHECKING:
    from .lidar import LidarHandle
    from .spawner import SpawnerHandle
    from .photo_eye import PhotoEyeHandle
    from .range_sensor import RangeSensorHandle
    from .swerve import SwerveDrive

LOGGER = getLogger("viam-isaac-sim")

# Assets shipped on the Isaac Sim nucleus/content server, addressable by a
# short name in component config. Paths are relative to the assets root;
# where isaac 5.0 moved an asset, the 5.0 path is listed first with the 4.x
# path as a fallback - the first candidate that exists is used.
_UR_KINEMATICS = "https://raw.githubusercontent.com/viam-modules/universal-robots/main/src/kinematics"
UR_JOINT_NAMES = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
LITE6_JOINT_NAMES = tuple(f"joint{index}" for index in range(1, 7))
LITE6_JAW_LAYOUTS: dict[str, tuple[float, float]] = {
    "narrow": (-1.0, 1.0),
    "middle_positive_y": (1.0, 1.0),
    "middle_negative_y": (-1.0, -1.0),
    "wide": (1.0, -1.0),
}
# Reversing a bracket swaps which edge carries its vertical tip while its
# 15.6 mm base remains in the same carriage footprint.
LITE6_JAW_BASE_WIDTH_M = 0.015600001
LITE6_MIMIC_NATURAL_FREQUENCY = 1000.0
LITE6_MIMIC_DAMPING_RATIO = 1.0
GRASP_CONTACT_OFFSET_M = 0.001
GRASP_REST_OFFSET_M = 0.0
GRIPPER_CONTACT_FORCE_N = 0.15
GRIPPER_HOLD_FORCE_N = 2.0
# Pinned to a commit: viam-ufactory-xarm #147 (2026-12-14) moved these files to
# arm/kinematics/ in a new schema, so the old paths 404 on main. The cache key
# is the URL, so a new pin downloads a fresh copy.
_UFACTORY_KINEMATICS_COMMIT = "eae18663e08a9b8efd1ac88b7c627d7a83497cd7"
_UFACTORY_KINEMATICS = (
    "https://raw.githubusercontent.com/viam-modules/viam-ufactory-xarm/"
    f"{_UFACTORY_KINEMATICS_COMMIT}/arm"
)
# USDs this module ships itself, for robots the Isaac content server lacks.
MODULE_ASSETS_DIR = Path(__file__).resolve().parent / "assets"

VISUAL_MATERIAL_PRESETS: dict[str, dict[str, Any]] = {
    "wood": {
        "diffuse_color": (0.36, 0.16, 0.06),
        "roughness": 0.72,
        "metallic": 0.0,
    },
    "brushed_metal": {
        "diffuse_color": (0.48, 0.5, 0.53),
        "roughness": 0.3,
        "metallic": 1.0,
    },
}


def _visual_material_properties(name: Any) -> dict[str, Any]:
    if not isinstance(name, str) or name not in VISUAL_MATERIAL_PRESETS:
        raise ValueError(
            f"visual_material must be one of {sorted(VISUAL_MATERIAL_PRESETS)}, got {name!r}"
        )
    return VISUAL_MATERIAL_PRESETS[name]


# The UR5e defaults to the damping below and keeps its authored stiffness; arm
# attributes drive_stiffness/drive_damping override it ("drive_damping": null
# drops the default).
# Isaac's UR5e asset authors stiff drives (~5e5) with damping [21.7, 23.6, 234.5,
# 90.4, 3.5, 0.25]: far underdamped, so joints ring and a move "fails to converge"
# (seen in the sandbox on every rail-tending run). Measured on a UR5e + Robotiq
# 2F-85: the authored stiffness with this damping passed rail-tending 4/4 and
# depalletize 12/12. A softer stiffness (2e4) sagged 0.9 deg on the wrist.
# Keyed by joint name, so a joint_names subset or reorder still gets the right
# value per joint; joints absent from the map keep their authored damping.
_UR5E_DRIVE_DAMPING: dict[str, float] = {
    "shoulder_pan_joint": 2000.0,
    "shoulder_lift_joint": 2000.0,
    "elbow_joint": 2000.0,
    "wrist_1_joint": 800.0,
    "wrist_2_joint": 800.0,
    "wrist_3_joint": 200.0,
}

# Isaac's UR USDs reach +X at zero joints; ur5e.json and ur20.json reach -X,
# so those assets spawn turned to match (ur3e.json already matches its USD).
KNOWN_ASSETS: dict[str, dict[str, Any]] = {
    "ur3e": {
        "usd": ["/Isaac/Robots/UniversalRobots/ur3e/ur3e.usd"],
        "kinematics": f"{_UR_KINEMATICS}/ur3e.json",
        "joint_names": UR_JOINT_NAMES,
        "end_effector_link": "wrist_3_link",
    },
    "ur5e": {
        "drive_damping": _UR5E_DRIVE_DAMPING,
        "usd": ["/Isaac/Robots/UniversalRobots/ur5e/ur5e.usd"],
        "kinematics": f"{_UR_KINEMATICS}/ur5e.json",
        "joint_names": UR_JOINT_NAMES,
        "end_effector_link": "wrist_3_link",
        "base_yaw_offset_deg": 180.0,
    },
    "ur10": {
        "usd": ["/Isaac/Robots/UniversalRobots/ur10/ur10.usd"],
        "joint_names": UR_JOINT_NAMES,
        "end_effector_link": "wrist_3_link",
    },
    "ur10e": {
        "usd": ["/Isaac/Robots/UniversalRobots/ur10e/ur10e.usd"],
        "joint_names": UR_JOINT_NAMES,
        "end_effector_link": "wrist_3_link",
    },
    "ur16e": {
        "usd": ["/Isaac/Robots/UniversalRobots/ur16e/ur16e.usd"],
        "joint_names": UR_JOINT_NAMES,
        "end_effector_link": "wrist_3_link",
    },
    "ur20": {
        "usd": ["/Isaac/Robots/UniversalRobots/ur20/ur20.usd"],
        "kinematics": f"{_UR_KINEMATICS}/ur20.json",
        "joint_names": UR_JOINT_NAMES,
        "end_effector_link": "wrist_3_link",
        "base_yaw_offset_deg": 180.0,
    },
    "lite6": {
        "usd": ["/Isaac/Robots/Ufactory/lite6/lite6.usd"],
        "kinematics": f"{_UFACTORY_KINEMATICS}/lite6_kinematics.json",
        "joint_names": LITE6_JOINT_NAMES,
        "end_effector_link": "gripper/uflite_gripper_link",
        "variants": {"Variant_Set": "lite_gripper"},
    },
    # UFACTORY 850 with its Gripper G2 in one articulation, shipped in
    # assets/uf850_g2 (see its NOTICE.md). The G2's five follower joints are
    # PhysX mimics of drive_joint, so only drive_joint is driven.
    "uf850_g2": {
        "module_usd": "uf850_g2/uf850_g2.usd",
        "kinematics": f"{_UFACTORY_KINEMATICS}/xarm850_kinematics.json",
        "joint_names": LITE6_JOINT_NAMES,  # UFACTORY arms share joint1..joint6
        "end_effector_link": "link6",
    },
    "franka": {
        "usd": [
            "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd",
            "/Isaac/Robots/Franka/franka.usd",
        ]
    },
    "robotiq_2f_85": {
        "kind": "gripper",
        "usd": ["/Isaac/Robots/Robotiq/2F-85/Robotiq_2F_85_edit.usd"],
        "drive_joint": "finger_joint",
        "open_deg": 0.0,
        "closed_deg": 45.0,
        "tcp_offset_m": 0.134,
        "jaw_box_mm": (36.0, 146.0, 153.0),
        "gripper_mode": "position",
    },
    "suction": {
        # no USD: a cup prim is authored under the arm's parent_prim link
        "kind": "gripper",
        "suction": True,
        "tcp_offset_m": 0.0,
        "jaw_box_mm": (40.0, 40.0, 20.0),
        "gripper_mode": "binary",
    },
    "lite6_gripper": {
        "kind": "gripper",
        "usd": ["/Isaac/Robots/Ufactory/lite6_gripper/uf_lite_gripper.usd"],
        "integrated_arm_asset": "lite6",
        "drive_joint": "finger_joint1",
        "open_limit": "upper",
        "closed_limit": "lower",
        "open_position": 0.0089,
        "closed_position": 0.0,
        "position_unit": "m",
        "holding_tolerance": 0.0005,
        "tcp_offset_m": 0.0836,
        "jaw_box_mm": (110.0, 80.0, 84.0),
        "open_width_m": 0.016,
        "minimum_grasp_closure": 0.05,
        "drive_stiffness": 300.0,
        "drive_damping": 5.0,
        "coupled_drive_joints": ("finger_joint2",),
        "gripper_mode": "binary",
    },
    # The G2 inside the uf850_g2 asset. Drive angles span the measured pad gap of
    # a real G2: 95 mm open to 0 mm closed (UFACTORY's linkage gives
    # gap = 18 mm + 110 mm * sin(40.15 deg - angle)). The drive's force and speed
    # caps are authored in the USD from the Viam driver's defaults (~40 N, ~109 mm/s).
    "g2": {
        "kind": "gripper",
        "integrated_arm_asset": "uf850_g2",
        "joints_on_arm": True,
        "drive_joint": "drive_joint",
        "coupled_drive_joints": (),
        "open_position": -0.074618,
        "closed_position": 0.865155,
        "position_unit": "rad",
        "holding_tolerance": 0.001,
        "tcp_offset_m": 0.172,
        "jaw_box_mm": (75.0, 173.0, 167.0),
        "drive_stiffness": 2000.0,
        "drive_damping": 100.0,
        "gripper_mode": "position",
    },
    "jetbot": {
        "usd": [
            "/Isaac/Robots/NVIDIA/Jetbot/jetbot.usd",
            "/Isaac/Robots/Jetbot/jetbot.usd",
        ],
        "wheel_joints": ["left_wheel_joint", "right_wheel_joint"],
        "wheel_radius": 0.03,
        "wheel_base": 0.1125,
    },
    # Clearpath Jackal: the closest skid-steer on the Isaac 5.0 asset server to
    # MuJoCo's clearpath_husky (there is no Husky there). Four wheels, two per
    # side, each side at one speed. The radius and track are read from the
    # stage when the base is built; these are Clearpath's published Jackal
    # numbers (wheel radius 0.098 m, track 0.375 m), used if that fails.
    "jackal": {
        "usd": ["/Isaac/Robots/Clearpath/Jackal/jackal.usd"],
        "wheels": {
            "left": ["front_left_wheel_joint", "rear_left_wheel_joint"],
            "right": ["front_right_wheel_joint", "rear_right_wheel_joint"],
        },
        "chassis_link": "base_link",
        "forward_axis": "+x",
        "derive_wheels": True,
        "wheel_radius": 0.098,
        "wheel_base": 0.375,
    },
}


def wheeled_defaults(attrs: dict[str, Any], meta: dict[str, Any]) -> tuple[float, float]:
    """(wheel radius, track) in metres: the attributes, else the asset's, else 0.05 and 0.3."""
    return (
        float(attrs.get("wheel_radius", meta.get("wheel_radius", 0.05))),
        float(attrs.get("wheel_base", meta.get("wheel_base", 0.3))),
    )


def _finite(attrs: dict[str, Any], key: str, default: float | None = None) -> float:
    value = attrs.get(key, default)
    if value is None:
        raise ValueError(f"gripper: {key} is required with joint_names")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"gripper: {key} must be finite")
    return value


def gripper_meta(attrs: dict[str, Any]) -> dict[str, Any]:
    """Gripper metadata: a KNOWN_ASSETS preset (``asset``), or one described by
    the finger joints already in the arm's articulation (``joint_names``), so a
    custom-USD hand needs config rather than a new preset."""
    joints = attrs.get("joint_names")
    if joints is None:
        asset = str(attrs.get("asset", "robotiq_2f_85"))
        meta = KNOWN_ASSETS.get(asset)
        if meta is None or meta.get("kind") != "gripper":
            known = sorted(n for n, v in KNOWN_ASSETS.items() if v.get("kind") == "gripper")
            raise ValueError(f"unknown gripper asset {asset!r}; known: {known}")
        return meta
    if attrs.get("asset"):
        raise ValueError("gripper: set asset or joint_names, not both")
    if (
        not isinstance(joints, (list, tuple))
        or not joints
        or not all(isinstance(j, str) and j for j in joints)
        or len(set(joints)) != len(joints)
    ):
        raise ValueError("gripper: joint_names must be a non-empty list of unique names")
    unit = str(attrs.get("position_unit", "m"))
    if unit not in ("m", "rad"):
        raise ValueError("gripper: position_unit must be 'm' or 'rad'")
    open_position = _finite(attrs, "open_position")
    closed_position = _finite(attrs, "closed_position")
    if math.isclose(open_position, closed_position):
        raise ValueError("gripper: open_position and closed_position must differ")
    return {
        "kind": "gripper",
        "joints_on_arm": True,  # fingers live in the arm's articulation: nothing to spawn
        "drive_joint": joints[0],
        "coupled_drive_joints": tuple(joints[1:]),
        "open_position": open_position,
        "closed_position": closed_position,
        "position_unit": unit,
        "holding_tolerance": _finite(attrs, "holding_tolerance", 0.001),
        "tcp_offset_m": _finite(attrs, "tcp_offset_m", 0.0),
        "jaw_box_mm": tuple(attrs.get("jaw_box_mm", (36.0, 146.0, 153.0))),
        # ponytail: USD finger drives are often far too stiff for a held object
        # (RidgebackFranka: 1e7, 1200 N); these defaults give ~50 N at 25 mm short
        # of closed for a prismatic hand. Tune per hand.
        "drive_stiffness": _finite(attrs, "drive_stiffness", 2000.0),
        "drive_damping": _finite(attrs, "drive_damping", 100.0),
        "gripper_mode": "position",
    }


SUCTION_DEFAULTS = {"cup_radius_m": 0.02, "cup_height_m": 0.02, "reach_m": 0.01}
SUCTION_BACKENDS = ("native", "weld")
# Isaac's surface gripper breaks its hold when a force passes these limits; its
# own tests use 5e5 to mean "never". The cup is rigid unless the user sets one.
SUCTION_UNBREAKABLE_N = 1.0e6
SUCTION_RETRY_INTERVAL_S = 0.25  # how long a native Close keeps looking for a part


def suction_params(attrs: dict[str, Any]) -> dict[str, Any]:
    """Validated attributes of an ``asset: "suction"`` gripper, in meters. The
    cup is a cylinder along the mount frame's +z; its tip is ``cup_height_m``
    from the mount and a part is picked when its surface is within ``reach_m``
    of the tip along +z."""
    out: dict[str, Any] = {}
    for key, default in SUCTION_DEFAULTS.items():
        value = float(attrs.get(key, default))
        if not math.isfinite(value) or value < 0.0 or (key != "reach_m" and value <= 0.0):
            raise ValueError(f"gripper: {key} must be finite and positive")
        out[key] = value
    payload = attrs.get("max_payload_kg")
    if payload is not None:
        payload = float(payload)
        if not math.isfinite(payload) or payload <= 0.0:
            raise ValueError("gripper: max_payload_kg must be finite and positive")
    out["max_payload_kg"] = payload
    backend = attrs.get("suction_backend", "native")
    if backend not in SUCTION_BACKENDS:
        raise ValueError(
            f"gripper: suction_backend must be one of {list(SUCTION_BACKENDS)}"
        )
    out["suction_backend"] = backend
    for key in ("coaxial_force_limit_n", "shear_force_limit_n"):
        limit = attrs.get(key)
        if limit is not None:
            limit = float(limit)
            if not math.isfinite(limit) or limit <= 0.0:
                raise ValueError(f"gripper: {key} must be finite and positive")
        out[key] = limit
    for key in ("local_position", "local_orientation_rpy_deg"):
        raw = attrs.get(key, (0.0, 0.0, 0.0))
        if len(raw) != 3 or not all(math.isfinite(float(v)) for v in raw):
            raise ValueError(f"gripper: {key} must be three finite numbers")
        out[key] = tuple(float(v) for v in raw)
    return out


def default_rendering_dt(physics_dt: float, capture_rate_hz: float) -> float:
    """Render once per capture sample when that is a whole number of physics
    steps, otherwise once per physics step.

    Capture samples at ``capture_rate_hz`` of simulator time and only reads
    camera buffers on those ticks, so rendering more often than that spends GPU
    time on frames nobody consumes. Isaac requires ``rendering_dt`` to be a
    positive integer multiple of ``physics_dt``."""
    if not math.isfinite(physics_dt) or physics_dt <= 0.0:
        raise ValueError("physics_dt must be finite and positive")
    if not math.isfinite(capture_rate_hz) or capture_rate_hz <= 0.0:
        raise ValueError("capture_rate_hz must be finite and positive")
    steps_per_sample = (1.0 / capture_rate_hz) / physics_dt
    rounded = round(steps_per_sample)
    if rounded >= 1 and math.isclose(steps_per_sample, rounded, abs_tol=1e-9):
        return physics_dt * rounded
    return physics_dt


def validate_rendering_dt(physics_dt: float, rendering_dt: float) -> None:
    """Raise ValueError unless rendering_dt is a positive integer multiple of
    physics_dt, which Isaac's World enforces at construction."""
    if not math.isfinite(rendering_dt) or rendering_dt <= 0.0:
        raise ValueError("rendering_dt must be finite and positive")
    ratio = rendering_dt / physics_dt
    if ratio < 1.0 - 1e-9 or not math.isclose(ratio, round(ratio), abs_tol=1e-9):
        raise ValueError(
            f"rendering_dt {rendering_dt:g} must be a positive integer multiple "
            f"of physics_dt {physics_dt:g}"
        )


KitValue = bool | int | float | str


def _kit_value(value: KitValue) -> KitValue:
    """Viam structs turn ints into floats; Kit int settings want ints back."""
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**53:
        return int(value)
    return value


def validate_kit_settings(value: Any) -> dict[str, KitValue]:
    """Raise ValueError unless value is {"/carb/path": bool|number|string}."""
    if not isinstance(value, dict):
        raise ValueError('kit_settings must be an object of {"/setting/path": value}')
    for path, v in value.items():
        if not isinstance(path, str) or not re.fullmatch(r"(/[A-Za-z0-9_.\-]+)+", path):
            raise ValueError(
                f"kit_settings key {path!r} must look like '/rtx/some-setting'"
            )
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and math.isfinite(v):
            continue
        if isinstance(v, str) and v and not any(c.isspace() or c == "=" for c in v):
            continue
        raise ValueError(
            f"kit_settings[{path!r}] must be a bool, finite number, or a string "
            "without whitespace or '='"
        )
    return dict(value)


def kit_settings_argv(settings: Mapping[str, KitValue]) -> list[str]:
    """Kit command-line overrides; some RTX settings only apply at startup."""
    out = []
    for path, value in settings.items():
        value = _kit_value(value)
        text = ("true" if value else "false") if isinstance(value, bool) else str(value)
        out.append(f"--{path}={text}")
    return out


# Isaac Lab's apps/rendering_modes/performance.kit (tag v2.2.0; removed from
# main), the seven keys we take. Opt-in: these change camera images, and
# policies are trained on those images.
RENDER_QUALITY_PRESETS: dict[str, dict[str, KitValue]] = {
    "default": {},
    "performance": {
        "/rtx/reflections/enabled": False,
        "/rtx/translucency/enabled": False,
        "/rtx/indirectDiffuse/enabled": True,
        "/rtx/ambientOcclusion/enabled": False,
        "/rtx/directLighting/sampledLighting/enabled": False,
        "/rtx/post/dlss/execMode": 0,
        "/rtx-transient/dlssg/enabled": False,
    },
}


def kit_settings_for(
    render_quality: str, kit_settings: Mapping[str, KitValue]
) -> dict[str, KitValue]:
    """The render_quality preset with the user's kit_settings on top."""
    if render_quality not in RENDER_QUALITY_PRESETS:
        raise ValueError(
            f"render_quality must be one of {sorted(RENDER_QUALITY_PRESETS)}, "
            f"not {render_quality!r}"
        )
    return {**RENDER_QUALITY_PRESETS[render_quality], **kit_settings}


def parse_markers(raw: Any) -> list[dict[str, Any]]:
    """Validate a base's ``markers``: visual-only colored squares riding on
    the base for cameras to find (fiducials). Each is
    ``{name, color: [r,g,b] 0-1, position: [x,y,z] m in the chassis link,
    size_m (default 0.03), thickness_m (default 0.002)}``."""
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        raise ValueError("markers must be a list")
    markers: list[dict[str, Any]] = []
    for entry in raw:
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("each marker needs a name")
        color = tuple(float(v) for v in entry.get("color", ()))
        if len(color) != 3 or not all(0.0 <= v <= 1.0 for v in color):
            raise ValueError(f"marker {name}: color must be [r, g, b] in 0-1")
        position = tuple(float(v) for v in entry.get("position", ()))
        if len(position) != 3 or not all(math.isfinite(v) for v in position):
            raise ValueError(f"marker {name}: position must be [x, y, z] meters")
        size = float(entry.get("size_m", 0.03))
        thickness = float(entry.get("thickness_m", 0.002))
        for key, value in (("size_m", size), ("thickness_m", thickness)):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"marker {name}: {key} must be positive")
        markers.append(
            {
                "name": name,
                "color": color,
                "position": position,
                "size_m": size,
                "thickness_m": thickness,
            }
        )
    if len({m["name"] for m in markers}) != len(markers):
        raise ValueError("marker names must be unique")
    return markers


class RealTimePacer:
    """Holds simulator time to wall time when the sim could run faster.

    After each step, sleeps off any lead sim time has over wall time. A step
    that falls behind isn't caught up later: a sim slower than real time just
    runs slow, and the next fast step is held to real time from there."""

    def __init__(
        self,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._clock = clock
        self._sleep = sleep
        self._deadline: float | None = None

    def after_step(self, sim_dt: float) -> None:
        now = self._clock()
        if self._deadline is None:
            self._deadline = now
            return
        target = self._deadline + sim_dt
        if target > now:
            self._sleep(target - now)
            self._deadline = target
        else:
            self._deadline = now


class StepStats:
    """Rolling window of sim-loop timings, reported as status()["perf"].

    record() runs on the sim thread; snapshot() runs on any thread."""

    def __init__(
        self, window_s: float = 2.0, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._window_s = window_s
        self._clock = clock
        self._lock = threading.Lock()
        # (recorded_at, step_s, loop_s, sim_dt, tasks_s)
        self._samples: deque[tuple[float, float, float, float, float]] = deque()
        # cumulative since boot; never pruned
        self._loops = 0
        self._loop_s = 0.0
        self._step_s = 0.0
        self._sim_s = 0.0
        self._playing_loop_s = 0.0
        self._playing_loops = 0
        self._playing_step_s = 0.0

    def record(
        self, step_s: float, loop_s: float, sim_dt: float, tasks_s: float = 0.0
    ) -> None:
        now = self._clock()
        with self._lock:
            self._samples.append((now, step_s, loop_s, sim_dt, tasks_s))
            self._loops += 1
            self._loop_s += loop_s
            self._step_s += step_s
            self._sim_s += sim_dt
            if sim_dt > 0:
                self._playing_loop_s += loop_s
                self._playing_loops += 1
                self._playing_step_s += step_s
            while now - self._samples[0][0] > self._window_s:
                self._samples.popleft()

    def totals(self) -> dict[str, float]:
        with self._lock:
            return {
                "loops": self._loops,
                "loop_s": self._loop_s,
                "step_s": self._step_s,
                "sim_s": self._sim_s,
                "playing_loop_s": self._playing_loop_s,
                "playing_loops": self._playing_loops,
                "playing_step_s": self._playing_step_s,
            }

    def snapshot(self) -> dict[str, float]:
        with self._lock:
            samples = list(self._samples)
        n = len(samples)
        wall = sum(s[2] for s in samples)
        if n == 0 or wall <= 0.0:
            return {
                "real_time_factor": 0.0,
                "step_ms": 0.0,
                "loop_ms": 0.0,
                "tasks_ms": 0.0,
                "render_hz": 0.0,
            }
        return {
            "real_time_factor": sum(s[3] for s in samples) / wall,
            "step_ms": 1000.0 * sum(s[1] for s in samples) / n,
            "loop_ms": 1000.0 * wall / n,
            # sim-thread work queued by viam calls (camera reads, world state)
            "tasks_ms": 1000.0 * sum(s[4] for s in samples) / n,
            "render_hz": n / wall,
        }


# SimConfig fields echoed by status() so benchmark output records the settings
# it ran under.
_STATUS_SETTINGS = (
    "headless",
    "livestream",
    "real_time",
    "render_quality",
    "kit_settings",
    "camera_idle_sec",
)


def cameras_to_pause(
    last_reads: Mapping[str, float],
    paused: set[str],
    protected: set[str],
    now: float,
    idle_sec: float,
) -> list[str]:
    """Cameras unread for idle_sec that aren't already paused or recording."""
    if idle_sec <= 0.0:
        return []
    return [
        name
        for name, last in last_reads.items()
        if name not in paused and name not in protected and now - last > idle_sec
    ]


def ramp_toward(
    current: Sequence[float], goal: Sequence[float], max_step: float
) -> list[float]:
    """Move toward goal along the straight joint-space segment, so the fastest
    joint moves at most max_step (radians) and the others scale with it.

    Within max_step of the goal, returns the goal floats exactly, so callers
    can compare for equality to know the ramp finished."""
    if len(current) != len(goal):
        raise ValueError(
            f"ramp needs matching lengths, got {len(current)} and {len(goal)}"
        )
    if max_step <= 0.0:
        return list(current)
    deltas = [g - c for c, g in zip(current, goal)]
    biggest = max((abs(d) for d in deltas), default=0.0)
    if biggest <= max_step:
        return list(goal)
    scale = max_step / biggest
    return [c + d * scale for c, d in zip(current, deltas)]


@dataclass
class SimConfig:
    mock: bool = False
    headless: bool = True
    livestream: bool = True
    usd_stage: str | None = None
    dome_light: bool = False
    physics_dt: float = 1.0 / 60.0
    # None renders once per capture sample (see default_rendering_dt).
    rendering_dt: float | None = None
    capture_rate_hz: float = 15.0
    # Sample episodes after each rendered frame instead of from a physics
    # callback, with kit told to finish each render before returning. A
    # physics callback runs before that update's render, so its camera
    # reads return an older frame than its joint state.
    capture_after_render: bool = False
    # Hold sim time to wall time (never faster) so clients that integrate
    # over the wall clock (odometry, SLAM, navigation) see consistent motion.
    real_time: bool = False
    boot_timeout: float = 1200.0
    # IP the livestream advertises to clients; auto-detected if empty
    livestream_public_ip: str = ""
    # resolution kit renders (and therefore streams) at
    livestream_width: int = 1280
    livestream_height: int = 720
    # props to spawn into the scene at boot; each entry:
    #   {"type": "cube"|"usd", "name": ..., "position": [x,y,z] (m),
    #    "size": edge_m, "scale": [sx,sy,sz], "color": [r,g,b] 0-1,
    #    "fixed": bool, "usd_path": ..., "static_friction": float,
    #    "dynamic_friction": float, "visual_material": "wood"|"brushed_metal",
    #    "mass": kg, "buoyancy": true | {...} (floats on the world's water;
    #    see bodies.BuoyancySpec)}
    props: list[dict[str, Any]] = field(default_factory=list)
    # kit console verbosity (verbose/info/warning/error). Kit prints thousands
    # of lines at info, and viam-server records the module's stderr as
    # error-level logs, so default to warning.
    kit_log_level: str = "warning"
    # carb settings applied at boot: {"/rtx/...": value}. Passed on kit's
    # command line and set again after the stage opens (see _apply_kit_settings).
    kit_settings: dict[str, Any] = field(default_factory=dict)
    # "default" | "performance"; see RENDER_QUALITY_PRESETS
    render_quality: str = "default"
    # pause a camera's rendering after this many seconds without a read;
    # 0 disables; otherwise >= 0.5 so a just-resumed camera isn't re-paused
    # before an episode's first sample. The first read after a pause waits
    # for a fresh rendered frame.
    camera_idle_sec: float = 0.0
    # add_default_ground_plane loads the Grid env USD, which bundles floor
    # collider AND the lighting rig; when false, we add fallback lights
    isaac_default_environment: bool = True
    # a flat water surface for floating props:
    #   {"level_m": 0.0, "size_m": 400, "depth_m": 10, "color": [r,g,b],
    #    "roughness": 0.6}
    # Replaces the default ground plane with a visual surface at level_m
    # (no collision) and a seabed collider depth_m below it.
    water: dict[str, Any] | None = None

    def water_level_m(self) -> float:
        if self.water is None:
            return 0.0
        return float(self.water.get("level_m", 0.0))

    def resolved_rendering_dt(self) -> float:
        """The render period Isaac's World is built with."""
        if self.rendering_dt is None:
            return default_rendering_dt(self.physics_dt, self.capture_rate_hz)
        validate_rendering_dt(self.physics_dt, self.rendering_dt)
        return self.rendering_dt


def _vector3(value: Any, label: str) -> tuple[float, float, float]:
    try:
        x, y, z = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain exactly three numbers") from exc
    return float(x), float(y), float(z)


def _quaternion(value: Any, label: str) -> tuple[float, float, float, float]:
    try:
        w, x, y, z = value
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain exactly four numbers") from exc
    return float(w), float(x), float(y), float(z)


def _dof_limit_pair(articulation: Any, index: int) -> tuple[float, float]:
    """Read one DOF's limits through SingleArticulation's public API."""
    properties = articulation.dof_properties
    return float(properties["lower"][index]), float(properties["upper"][index])


def _get_or_add_xform_op(
    xformable: Any, op_type: Any, add_op: Callable[[], Any]
) -> Any:
    for op in xformable.GetOrderedXformOps():
        if op.GetOpType() == op_type:
            return op
    return add_op()


def _merge_position_gains(
    dof_names: Sequence[str],
    kps: Any,
    kds: Any,
    position_gains: dict[str, tuple[float, float]],
) -> tuple[Any, Any]:
    """Copy of (kps, kds) with each named DOF's (stiffness, damping) put back.

    Accepts the (ndof,) or (1, ndof) arrays an articulation controller returns.
    """
    import numpy as np

    kps = np.array(kps, dtype=float).copy()
    kds = np.array(kds, dtype=float).copy()
    flat_kp, flat_kd = kps.reshape(-1), kds.reshape(-1)
    for name, (stiffness, damping) in position_gains.items():
        if name in dof_names:
            index = list(dof_names).index(name)
            flat_kp[index], flat_kd[index] = stiffness, damping
    return kps, kds


SWERVE_WHEEL_DAMPING = 10.0  # N m s/rad: a swerve wheel's velocity drive gain
# 1/s: a stopped swerve wheel's speed target per radian off where it stopped, so
# with the damping it holds like a spring (100 N m/rad) instead of creeping
SWERVE_BRAKE_GAIN = 10.0
# kg m^2 added to each swerve wheel's joint: a wheel's own ~1e-4 against the
# robot's tens of kg is a mass ratio the contact solver can't resolve
SWERVE_WHEEL_ARMATURE = 0.01
SWERVE_GOAL_MIN_WAIT_S = 120.0  # wall-clock budget of a MoveStraight/Spin: this
SWERVE_GOAL_WAIT_FACTOR = 20.0  # plus this many times its nominal duration


def _velocity_drives(
    root_prim: Any,
    art: Any,
    joints: Sequence[str],
    damping: float,
    rebuild: Callable[[], None],
) -> None:
    """Make the named revolute joints force velocity drives: stiffness 0,
    `damping` N m per rad/s. Written to USD too (where angular drive gains are
    per DEGREE), so a world reset that re-reads the stage keeps them. Force, not
    the URDF import's acceleration drives: those scale the gain by the joint's
    own inertia, a wheel's ~1e-4 kg m^2, so the wheel can't move the robot.
    PhysX reads a drive's type only when it builds the articulation, so
    `rebuild` (a world reset) runs between authoring and the gains."""
    from pxr import Sdf, Usd, UsdPhysics

    wanted = set(joints)
    for prim in Usd.PrimRange(root_prim):
        if prim.GetName() in wanted and prim.IsA(UsdPhysics.RevoluteJoint):
            drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
            drive.CreateTypeAttr().Set("force")
            drive.CreateStiffnessAttr().Set(0.0)
            drive.CreateDampingAttr().Set(damping * math.pi / 180.0)
            drive.CreateTargetPositionAttr().Set(0.0)
            prim.CreateAttribute("physxJoint:armature", Sdf.ValueTypeNames.Float).Set(SWERVE_WHEEL_ARMATURE)
    rebuild()
    controller = art.get_articulation_controller()
    kps, kds = controller.get_gains()
    kps, kds = _merge_position_gains(
        list(art.dof_names), kps, kds, {j: (0.0, damping) for j in joints}
    )
    controller.set_gains(kps=kps, kds=kds)


def parse_drive_gain(
    raw: Any, name: str, count: int | None = None, allow_zero: bool = False
) -> float | list[float] | None:
    """Validate an arm drive_stiffness/drive_damping attribute: a positive finite
    number (every joint; damping may also be 0) or a list of them (one per
    joint, `count` long when known). Returns None when unset."""
    if raw is None:
        return None

    def one(value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} must be a number or a list of numbers")
        number = float(value)
        if not math.isfinite(number) or number < 0.0 or (number == 0.0 and not allow_zero):
            raise ValueError(
                f"{name} must be finite and "
                + ("non-negative" if allow_zero else "positive")
            )
        return number

    if isinstance(raw, (list, tuple)):
        if not raw:
            raise ValueError(f"{name} must not be an empty list")
        values = [one(v) for v in raw]
        if count is not None and len(values) != count:
            raise ValueError(
                f"{name} needs one value per joint ({count}), got {len(values)}"
            )
        return values
    return one(raw)


def asset_default_gain(attrs: dict[str, Any], meta: dict[str, Any], key: str) -> Any:
    """The attribute `key` if set (even null), else the known asset's default.
    The default was tuned against that asset's own USD, so it is skipped when
    usd_path replaces the USD (a URDF or a custom file that only reuses the
    joint names), and gripper assets' gains are never an arm's default."""
    if key in attrs:
        return attrs[key]
    # a gripper asset's own gains (lite6_gripper, g2) are for the gripper
    # component, not for an arm that names the asset
    if attrs.get("usd_path") or meta.get("kind") == "gripper":
        return None
    return meta.get(key)


def _log_unrestricted_gains(arm: str, joint_names: Sequence[str]) -> None:
    LOGGER.warning(
        "arm %r: drive_stiffness/drive_damping apply to every DOF of the "
        "articulation (%s), which may include gripper joints; set joint_names "
        "to restrict them to the arm's joints",
        arm, ", ".join(joint_names),
    )


def expand_drive_gain(
    raw: Any, name: str, count: int, joint_names: Sequence[str] | None = None
) -> list[float | None] | None:
    """parse_drive_gain, with a scalar repeated to one value per joint. A
    {joint_name: value} default is expanded against `joint_names`; joints it
    does not name are None (keep their authored value)."""
    allow_zero = name == "drive_damping"
    if isinstance(raw, dict):
        names = list(joint_names or ())
        values = [raw.get(joint) for joint in names]
        if all(v is None for v in values):
            return None
        return [
            None if v is None else parse_drive_gain(v, name, None, allow_zero)
            for v in values
        ]
    value = parse_drive_gain(raw, name, count, allow_zero)
    if value is None:
        return None
    return list(value) if isinstance(value, list) else [value] * count


def _author_arm_drive_gains(
    root_prim: Any,
    joint_names: Sequence[str],
    stiffness: Sequence[float] | None,
    damping: Sequence[float] | None,
) -> None:
    """Write per-joint drive gains (per radian / metre) to the named joints'
    USD DriveAPI, so they survive a world reset. Angular gains are per DEGREE in
    USD. Only the named joints are touched; the drive type and target stay."""
    from pxr import Usd, UsdPhysics

    gains = {
        name: (
            stiffness[i] if stiffness is not None else None,
            damping[i] if damping is not None else None,
        )
        for i, name in enumerate(joint_names)
    }
    found: set[str] = set()
    seen_other: set[str] = set()
    for prim in Usd.PrimRange(root_prim):
        name = prim.GetName()
        if name not in gains:
            continue
        if prim.IsA(UsdPhysics.RevoluteJoint):
            kind, scale = "angular", math.pi / 180.0
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            kind, scale = "linear", 1.0
        else:
            seen_other.add(name)
            continue
        found.add(name)
        kp, kd = gains[name]
        if kp is None and kd is None:
            continue
        drive = UsdPhysics.DriveAPI.Apply(prim, kind)
        if kp is not None:
            drive.CreateStiffnessAttr().Set(kp * scale)
        if kd is not None:
            drive.CreateDampingAttr().Set(kd * scale)
    missing = [n for n in joint_names if n not in found]
    if missing:
        wrong_type = [n for n in missing if n in seen_other]
        absent = [n for n in missing if n not in seen_other]
        parts = []
        if wrong_type:
            parts.append(f"joints {wrong_type} are not revolute/prismatic joints")
        if absent:
            parts.append(f"joints {absent} not found")
        raise ValueError(f"drive gains: {'; '.join(parts)} under {root_prim.GetPath()}")


def _author_articulation_physics(root_prim: Any, attrs: Mapping[str, Any]) -> None:
    """Author articulation/rigid-body solver settings before PhysX builds the articulation."""
    if not hasattr(root_prim, "GetStage"):
        return
    from pxr import PhysxSchema, Usd, UsdPhysics

    disable_gravity = attrs.get("disable_gravity")
    max_depen = attrs.get("max_depenetration_velocity")
    pos_iters = attrs.get("solver_position_iteration_count")
    vel_iters = attrs.get("solver_velocity_iteration_count")

    for prim in Usd.PrimRange(root_prim):
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            physx_art = PhysxSchema.PhysxArticulationAPI.Apply(prim)
            if pos_iters is not None:
                physx_art.CreateSolverPositionIterationCountAttr().Set(int(pos_iters))
            if vel_iters is not None:
                physx_art.CreateSolverVelocityIterationCountAttr().Set(int(vel_iters))
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            if disable_gravity is not None:
                physx_rb.CreateDisableGravityAttr().Set(bool(disable_gravity))
            if max_depen is not None:
                physx_rb.CreateMaxDepenetrationVelocityAttr().Set(float(max_depen))
            if pos_iters is not None:
                physx_rb.CreateSolverPositionIterationCountAttr().Set(int(pos_iters))
            if vel_iters is not None:
                physx_rb.CreateSolverVelocityIterationCountAttr().Set(int(vel_iters))


def _set_dof_gains(
    kps: Any,
    kds: Any,
    indices: Sequence[int],
    stiffness: Sequence[float] | None,
    damping: Sequence[float] | None,
) -> tuple[Any, Any]:
    """Copy of (kps, kds), (ndof,) or (1, ndof), with only `indices` replaced."""
    import numpy as np

    kps = np.array(kps, dtype=float).copy()
    kds = np.array(kds, dtype=float).copy()
    flat_kp, flat_kd = kps.reshape(-1), kds.reshape(-1)
    for i, index in enumerate(indices):
        if stiffness is not None and stiffness[i] is not None:
            flat_kp[index] = stiffness[i]
        if damping is not None and damping[i] is not None:
            flat_kd[index] = damping[i]
    return kps, kds


def _usd_drive_gains(root_prim: Any, names: set[str]) -> dict[str, tuple[float, float]]:
    """Authored (stiffness, damping) of the named joints under `root_prim`, per radian/metre.

    USD angular drive gains are per degree; articulation controllers use per radian.
    """
    import math

    from pxr import Usd, UsdPhysics

    gains: dict[str, tuple[float, float]] = {}
    for prim in Usd.PrimRange(root_prim):
        if prim.GetName() not in names:
            continue
        if prim.IsA(UsdPhysics.RevoluteJoint):
            kind, scale = "angular", 180.0 / math.pi
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            kind, scale = "linear", 1.0
        else:
            continue
        drive = UsdPhysics.DriveAPI(prim, kind)
        stiffness = drive.GetStiffnessAttr().Get() if drive else None
        if stiffness:
            damping = drive.GetDampingAttr().Get() or 0.0
            gains[prim.GetName()] = (stiffness * scale, damping * scale)
    return gains


def _usd_drive_types(root_prim: Any, names: Sequence[str]) -> dict[str, str]:
    """USD drive type ("force" or "acceleration") of the named joints under
    `root_prim`. Acceleration drives scale their gains by the joint's inertia."""
    from pxr import Usd, UsdPhysics

    wanted = set(names)
    types: dict[str, str] = {}
    for prim in Usd.PrimRange(root_prim):
        if prim.GetName() not in wanted:
            continue
        if prim.IsA(UsdPhysics.RevoluteJoint):
            kind = "angular"
        elif prim.IsA(UsdPhysics.PrismaticJoint):
            kind = "linear"
        else:
            continue
        drive = UsdPhysics.DriveAPI(prim, kind)
        if drive:
            value = drive.GetTypeAttr().Get()
            types[prim.GetName()] = str(value) if value else "force"
    return types


def _pose_floats(pose: Any) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """((x,y,z), (w,x,y,z)) as plain floats from an Isaac get_world_pose()."""
    position, rotation = pose
    return tuple(float(v) for v in position[:3]), tuple(float(v) for v in rotation[:4])


def _resolve_dofs(dof_names: Sequence[str], joints: Sequence[str]) -> list[int]:
    """Indices of the named joints in dof_names; a missing joint is an error."""
    names = list(dof_names)
    missing = [joint for joint in joints if joint not in names]
    if missing:
        raise ValueError(f"joints {missing} not found in articulation dof_names: {names}")
    return [names.index(joint) for joint in joints]


def _joint_parent_link(root_prim: Any, joint_name: str) -> str | None:
    """Path of the link (body0) the named joint under root_prim hangs off."""
    stack = [root_prim]
    while stack:
        prim = stack.pop()
        if prim.GetName() == joint_name:
            rel = prim.GetRelationship("physics:body0")
            targets = rel.GetTargets() if rel else []
            if targets:
                return str(targets[0])
        stack.extend(prim.GetChildren())
    return None


def _walk_up_to_root_link(usd: Any, asset_prim: Any, link: str) -> str:
    """The link a mount should pin when `link` is the first configured joint's
    parent: if movable joints inside the asset lead down to `link` (a joint_names
    subset that starts mid-chain), climb to the parent of the topmost one, so the
    whole chain rides the mount. Fixed joints above the first movable one stay
    part of the root (a known asset's base_link_inertia is not climbed past)."""
    from pxr import UsdPhysics

    asset_path = str(asset_prim.GetPath())
    parents: dict[str, tuple[str, bool]] = {}  # child link -> (parent link, movable)
    for prim in _prim_range(usd, asset_prim):
        if prim.IsInstanceProxy() or not prim.IsA(UsdPhysics.Joint):
            continue
        body0 = prim.GetRelationship("physics:body0")
        body1 = prim.GetRelationship("physics:body1")
        parent = [str(t) for t in body0.GetTargets()] if body0 else []
        child = [str(t) for t in body1.GetTargets()] if body1 else []
        if not parent or not child or not parent[0].startswith(asset_path + "/"):
            continue
        parents[child[0]] = (parent[0], not prim.IsA(UsdPhysics.FixedJoint))
    root, current, seen = link, link, {link}
    while current in parents:
        above, movable = parents[current]
        if above in seen:
            break
        seen.add(above)
        if movable:
            root = above
        current = above
    return root


def _asset_dof_joint_names(usd: Any, usd_physics: Any, root_prim: Any) -> list[str]:
    """Names of the movable joints under root_prim: its articulation DOF names."""
    return [
        prim.GetName()
        for prim in _prim_range(usd, root_prim)
        if not prim.IsInstanceProxy()
        and prim.IsA(usd_physics.Joint)
        and not prim.IsA(usd_physics.FixedJoint)
    ]


def _prismatic_joint_names(root_prim: Any) -> set[str]:
    """Names of the prismatic joints under an articulation (DOF names in Isaac)."""
    from pxr import Usd, UsdPhysics

    return {
        prim.GetName()
        for prim in Usd.PrimRange(root_prim)
        if prim.IsA(UsdPhysics.PrismaticJoint)
    }


def _pin_link_to_world(
    stage: Any,
    link_path: str,
    position: Sequence[float],
    orientation_wxyz: Sequence[float] | None,
) -> None:
    """Fix a floating articulation's root link to the world at its spawn pose.

    Some mobile-manipulator USDs (e.g. Isaac's RidgebackFranka) drive the base
    through virtual x/y/yaw joints hanging off a dynamic root link. Without an
    anchor that root recoils instead of the chassis moving."""
    from pxr import Gf, Sdf, UsdPhysics

    if not stage.GetPrimAtPath(link_path).IsValid():
        raise ValueError(f"fixed_base_link: no prim at {link_path}")
    w, x, y, z = orientation_wxyz if orientation_wxyz is not None else (1.0, 0.0, 0.0, 0.0)
    joint = UsdPhysics.FixedJoint.Define(stage, f"{link_path}_viam_fixed_base")
    joint.CreateBody1Rel().SetTargets([Sdf.Path(link_path)])  # body0 unset = world
    joint.CreateLocalPos0Attr(Gf.Vec3f(*[float(v) for v in position]))
    joint.CreateLocalRot0Attr(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    joint.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))


def _reset_articulation_at_pose(
    reset: Callable[[], None],
    articulation: Any,
    position: Sequence[float],
    orientation: Sequence[float] | None,
) -> None:
    pose: dict[str, Any] = {"position": list(position)}
    if orientation is not None:
        pose["orientation"] = list(orientation)
    articulation.set_default_state(**pose)
    reset()
    articulation.set_world_pose(**pose)


# A start value this far past a joint limit (degrees, or mm for a prismatic
# joint) is clamped to the limit with a warning; further out is an error.
# URDF limits are often rounded (3.14 rad is 179.909 deg), so a configured
# 180 must keep working.
INITIAL_POSE_LIMIT_TOLERANCE_DEG = 1.0
INITIAL_POSE_LIMIT_TOLERANCE_MM = 1.0


def _validate_initial_joint_state(
    asset_prim: Any, joint_names: Sequence[str], positions_deg: Sequence[float]
) -> tuple[list[Any], list[float]]:
    """Check an initial pose against the stage without writing anything: one
    value per joint, every joint present under the prim, every joint revolute
    (degrees) or prismatic (mm, Viam's unit), and every value within the
    joint's limits (a value within the tolerance past a limit is clamped to
    it, with a warning). Returns the joint prims in joint_names order and the
    values to use, clamped where needed."""
    from pxr import Usd, UsdPhysics

    if len(positions_deg) != len(joint_names):
        raise ValueError(
            f"initial_joint_positions_deg needs {len(joint_names)} values "
            f"({', '.join(joint_names)}), got {len(positions_deg)}"
        )
    joints = {
        prim.GetName(): prim
        for prim in Usd.PrimRange(asset_prim)
        if prim.IsA(UsdPhysics.Joint)
    }
    found = []
    values = []
    warnings = []
    for name, value in zip(joint_names, positions_deg):
        joint = joints.get(name)
        if joint is None:
            raise ValueError(
                f"initial_joint_positions_deg: joint {name!r} not found under "
                f"{asset_prim.GetPath()}"
            )
        if not (joint.IsA(UsdPhysics.RevoluteJoint) or joint.IsA(UsdPhysics.PrismaticJoint)):
            raise ValueError(
                f"initial_joint_positions_deg: joint {name!r} is neither revolute "
                "nor prismatic"
            )
        clamped, warning = _check_initial_value_in_limits(joint, name, float(value))
        values.append(clamped)
        warnings.append(warning)
        found.append(joint)
    for warning in warnings:  # only once every joint passed, so a raise logs nothing
        if warning is not None:
            LOGGER.warning(*warning)
    return found, values


def _check_initial_value_in_limits(
    joint: Any, name: str, value: float
) -> tuple[float, tuple | None]:
    """Return (value, None) (degrees, or mm for a prismatic joint) if it lies
    within the joint's USD limits. A value past a limit by no more than
    INITIAL_POSE_LIMIT_TOLERANCE_* is clamped to the limit and returned with
    the LOGGER.warning arguments for the caller to log;
    anything further raises. A joint with no finite limits, or with
    lower >= upper (which USD reads as unlimited), accepts any value."""
    from pxr import UsdPhysics

    slide = joint.IsA(UsdPhysics.PrismaticJoint)
    schema = UsdPhysics.PrismaticJoint(joint) if slide else UsdPhysics.RevoluteJoint(joint)
    lower = schema.GetLowerLimitAttr().Get()
    upper = schema.GetUpperLimitAttr().Get()
    if lower is None or upper is None:
        return value, None
    lower, upper = float(lower), float(upper)
    if not (math.isfinite(lower) and math.isfinite(upper)) or lower >= upper:
        return value, None
    scale = _stage_meters_per_unit(joint) * 1000.0 if slide else 1.0  # to mm / degrees
    low, high = lower * scale, upper * scale
    margin = 1e-6 * max(1.0, abs(low), abs(high))
    if low - margin <= value <= high + margin:
        return value, None
    unit = "mm" if slide else "deg"
    tolerance = INITIAL_POSE_LIMIT_TOLERANCE_MM if slide else INITIAL_POSE_LIMIT_TOLERANCE_DEG
    if low - tolerance <= value <= high + tolerance:
        clamped = min(max(value, low), high)
        return clamped, (
            (
                "initial_joint_positions_deg: joint %r value %g %s is past its "
                "limit [%g, %g] %s; clamped to %g"
            ),
            name, value, unit, low, high, unit, clamped,
        )
    raise ValueError(
        f"initial_joint_positions_deg: joint {name!r} value {value:g} {unit} "
        f"is outside its limits [{low:g}, {high:g}] {unit} "
        "(prismatic joints take mm, revolute joints degrees)"
    )


def _author_initial_joint_state(
    asset_prim: Any, joint_names: Sequence[str], positions_deg: Sequence[float]
) -> list[float]:
    """Write each joint's start position and drive target to USD (degrees for
    a revolute joint, stage units for a prismatic one, from Viam's mm).
    PhysX starts the arm there, and Isaac derives the post-reset joint state
    from the drive targets, so world.reset() returns here too. Validates
    everything first, so a bad pose writes nothing. Returns the values written
    (degrees, or mm for a prismatic joint), clamped to the limits where they
    were within the tolerance past one."""
    from pxr import PhysxSchema, UsdPhysics

    joints, values = _validate_initial_joint_state(asset_prim, joint_names, positions_deg)
    for joint, value in zip(joints, values):
        if joint.IsA(UsdPhysics.PrismaticJoint):
            # Viam mm -> stage units (USD linear drives and joint state use them)
            kind = "linear"
            native = float(value) / 1000.0 / _stage_meters_per_unit(joint)
        else:
            kind, native = "angular", float(value)  # USD angular units are degrees
        UsdPhysics.DriveAPI.Apply(joint, kind).CreateTargetPositionAttr(native)
        state = PhysxSchema.JointStateAPI.Apply(joint, kind)
        state.CreatePositionAttr(native)
        state.CreateVelocityAttr(0.0)
    return values


def _stage_meters_per_unit(prim: Any) -> float:
    from pxr import UsdGeom

    return float(UsdGeom.GetStageMetersPerUnit(prim.GetStage()) or 1.0)


def _initial_native(
    values: Sequence[float], prismatic: Sequence[bool], meters_per_unit: float = 1.0
) -> list[float]:
    """initial_joint_positions_deg in Viam units (deg, or mm for a prismatic
    joint) as the articulation's native units (rad, or stage units for a
    prismatic joint, matching what _author_initial_joint_state writes)."""
    flags = list(prismatic) + [False] * (len(values) - len(prismatic))
    return [
        float(v) / 1000.0 / meters_per_unit if slide else math.radians(float(v))
        for v, slide in zip(values, flags)
    ]


def _arm_base_orientation(
    frame_orientation: Sequence[float] | None, yaw_offset_deg: float
) -> list[float] | None:
    """Orientation (w,x,y,z) for an arm's USD root prim: the Viam frame
    orientation followed by a yaw about the base Z that aligns the USD's
    root frame with the base frame of the served kinematics."""
    if yaw_offset_deg == 0.0:
        return list(frame_orientation) if frame_orientation is not None else None
    from .spatial import quat_from_euler_deg, quat_mul

    frame = (
        tuple(float(v) for v in frame_orientation)
        if frame_orientation is not None
        else (1.0, 0.0, 0.0, 0.0)
    )
    return list(quat_mul(frame, quat_from_euler_deg(0.0, 0.0, yaw_offset_deg)))


def camera_axes(attrs: dict[str, Any]) -> str:
    """The Isaac camera_axes a camera is posed in; point clouds are returned
    in the same axes so Viam's frame system places them correctly."""
    if attrs.get("parent_prim"):
        if attrs.get("local_orientation_wxyz") is not None:
            return str(attrs.get("local_camera_axes", "ros"))
        return "usd"
    return str(attrs.get("camera_axes", "world"))


def _parented_camera_pose(
    attrs: dict[str, Any],
) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
    from .spatial import quat_from_euler_deg

    local_position = _vector3(
        attrs.get("local_position", (0.0, 0.0, 0.05)), "local_position"
    )
    if attrs.get("local_orientation_wxyz") is not None:
        return (
            local_position,
            _quaternion(attrs["local_orientation_wxyz"], "local_orientation_wxyz"),
        )
    roll, pitch, yaw = _vector3(
        attrs.get("local_orientation_rpy_deg", (180.0, 0.0, 0.0)),
        "local_orientation_rpy_deg",
    )
    return local_position, quat_from_euler_deg(roll, pitch, yaw)


def _values_close(actual: Sequence[float], expected: Sequence[float]) -> bool:
    return len(actual) == len(expected) and all(
        math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=1e-5)
        for left, right in zip(actual, expected)
    )


def _quaternions_close(actual: Sequence[float], expected: Sequence[float]) -> bool:
    """Same rotation within 1e-3 rad, q and -q alike. Isaac keeps camera
    rotations in float32 in USD camera axes, where a frame near 180 deg in
    Viam/ROS axes is near identity; float32 quantizes such a tiny angle by up
    to ~7e-4 rad, so per-component checks reject poses that did apply."""
    if len(actual) != 4 or len(expected) != 4:
        return False
    dot = sum(float(a) * float(e) for a, e in zip(actual, expected))
    norms = math.sqrt(sum(float(a) ** 2 for a in actual)) * math.sqrt(
        sum(float(e) ** 2 for e in expected)
    )
    if not (math.isfinite(dot) and math.isfinite(norms)) or norms == 0.0:
        return False
    return 2.0 * math.acos(min(1.0, abs(dot) / norms)) <= 1e-3


def _apply_camera_configuration(camera: Any, attrs: dict[str, Any]) -> None:
    from .spatial import look_at_quat, quat_from_euler_deg

    parent = attrs.get("parent_prim")
    expected_position: Sequence[float] | None = None
    expected_orientation: Sequence[float] | None = None
    axes = camera_axes(attrs)
    if parent:
        expected_position, expected_orientation = _parented_camera_pose(attrs)
        camera.set_local_pose(
            list(expected_position),
            list(expected_orientation),
            camera_axes=axes,
        )
        actual_position, actual_orientation = camera.get_local_pose(
            camera_axes=axes
        )
    else:
        if attrs.get("target") is not None:
            expected_position = _vector3(
                attrs.get("position", (3.0, 3.0, 2.5)), "position"
            )
            expected_orientation = look_at_quat(
                expected_position, _vector3(attrs["target"], "target")
            )
        elif attrs.get("orientation_wxyz") is not None:
            expected_position = _vector3(
                attrs.get("position", (0.0, 0.0, 0.0)), "position"
            )
            expected_orientation = _quaternion(
                attrs["orientation_wxyz"], "orientation_wxyz"
            )
        elif attrs.get("orientation_rpy_deg") is not None:
            expected_position = _vector3(
                attrs.get("position", (0.0, 0.0, 0.0)), "position"
            )
            roll, pitch, yaw = _vector3(
                attrs["orientation_rpy_deg"], "orientation_rpy_deg"
            )
            expected_orientation = quat_from_euler_deg(roll, pitch, yaw)
        elif attrs.get("position") is not None:
            expected_position = _vector3(attrs["position"], "position")
        if expected_position is not None or expected_orientation is not None:
            camera.set_world_pose(
                list(expected_position) if expected_position is not None else None,
                list(expected_orientation)
                if expected_orientation is not None
                else None,
                camera_axes=axes,
            )
        actual_position, actual_orientation = camera.get_world_pose(
            camera_axes=axes
        )

    if expected_position is not None and not _values_close(
        actual_position, expected_position
    ):
        raise RuntimeError(
            f"camera position update did not apply: {tuple(actual_position)!r}"
        )
    if expected_orientation is not None and not _quaternions_close(
        actual_orientation, expected_orientation
    ):
        raise RuntimeError(
            f"camera orientation update did not apply: {tuple(actual_orientation)!r}"
            f" (wanted {tuple(expected_orientation)!r})"
        )

    near_clip_m = float(attrs.get("near_clip_m", 0.01))
    if near_clip_m <= 0.0:
        raise ValueError("camera near_clip_m must be positive")
    camera.set_clipping_range(near_distance=near_clip_m)
    actual_near, _ = camera.get_clipping_range()
    if not math.isclose(float(actual_near), near_clip_m, rel_tol=0.0, abs_tol=1e-6):
        raise RuntimeError(
            f"camera near clipping update did not apply: {actual_near!r}"
        )

    if not attrs.get("prim_path") or attrs.get("fov_deg") is not None:
        fov = float(attrs.get("fov_deg", 70.0))
        if not 0.0 < fov < 180.0:
            raise ValueError("camera fov_deg must be between 0 and 180")
        aperture = float(camera.get_horizontal_aperture())
        focal_length = aperture / (2.0 * math.tan(math.radians(fov) / 2.0))
        camera.set_focal_length(focal_length)
        if not math.isclose(
            float(camera.get_focal_length()),
            focal_length,
            rel_tol=0.0,
            abs_tol=1e-6,
        ):
            raise RuntimeError("camera field-of-view update did not apply")


def _accepts_user(hook: Callable[..., Any]) -> bool:
    """Whether a reset hook takes ``user`` (older hooks take only self)."""
    import inspect

    try:
        params = inspect.signature(hook).parameters
    except (TypeError, ValueError):
        return True
    return "user" in params or any(p.kind is p.VAR_KEYWORD for p in params.values())


class SimManager:
    """Owns the sim thread. Get the process-wide instance via SimManager.get()."""

    _instance: Optional["SimManager"] = None
    _instance_lock = threading.Lock()

    @classmethod
    def get(cls) -> "SimManager":
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = SimManager()
            return cls._instance

    def __init__(self) -> None:
        self._tasks: queue.Queue[tuple[Callable[[], Any], Future]] = queue.Queue()
        self._boot_requested = threading.Event()
        self._booted = threading.Event()
        self._boot_error: BaseException | None = None
        self._stop = threading.Event()
        self._sim_thread_id: int | None = None

        self.cfg: SimConfig | None = None
        self.mock = False
        self._sim_app: Any = None
        self.world: Any = None
        self._isaac: Any = None  # lazily-populated namespace of isaac imports
        self._step_callbacks: dict[str, Callable[[float], None]] = {}
        # run after each rendered frame (e.g. lidar scan polling); physics
        # step callbacks fire per substep, which is too often for sensors
        self._render_callbacks: dict[str, Callable[[], None]] = {}
        # [steps_remaining, fn, future]
        self._after_step: list[list[Any]] = []
        self._loop_index = 0  # main_loop iterations started
        self._mock_sim_time_s = 0.0
        self._stats = StepStats()
        # queued-task qualname -> [calls, seconds] since boot
        self._task_totals: dict[str, list] = {}
        # component name -> (spawn attrs, handle). viam-server rebuilds
        # resources on config change, but prims can't be re-spawned without
        # restarting kit, so handles are cached per component name.
        self._handles: dict[str, tuple[dict[str, Any], Any]] = {}
        self._joint_and_gripper_stream_active = False
        self._reset_epoch = 0  # bumped by every world reset
        # component name -> (model, its config, its dependencies), in attach
        # order, so a stage rebuild can re-run each one's reconfigure
        self._attached: dict[str, tuple[weakref.ref, Any, Any]] = {}
        # a stage rebuild failed part way: the next world reconfigure rebuilds
        # again, even with a config equal to the one recorded
        self._rebuild_failed = False
        # a props update failed part way: the next world reconfigure applies
        # the props again, even with a config equal to the one recorded
        self._props_dirty = False
        # prim path -> SingleArticulation, so several arm components can each
        # drive a joint subset of one articulation (e.g. a humanoid)
        self._arm_articulations: dict[str, Any] = {}
        # prim path -> name of the arm that loaded its USD; released on close so a
        # renamed or replacement arm can attach to the articulation left in the stage
        self._arm_usd_owners: dict[str, str] = {}
        self._arm_gain_attrs: dict[str, dict[str, Any]] = {}
        # prim path -> what loaded its USD, so an arm taking it over with a
        # different usd or base pose is refused instead of silently ignored
        self._arm_usd_spawns: dict[str, dict[str, Any]] = {}
        # Bases that share an articulation with arms. WheeledRobot switches its whole
        # articulation to velocity control (stiffness 0) whenever it initializes, which
        # turns every non-wheel joint into a damper; re-apply their USD gains after resets.
        # (WheeledRobot, prim path, wheel joint names): every wheeled base, since
        # an arm mounted on it later adds non-wheel DOFs the reset re-zeroes
        self._shared_bases: list[tuple[Any, str, tuple[str, ...]]] = []
        self._prop_specs: dict[str, dict[str, Any]] = {}
        # spawner name -> how many pool cube props are authored for it
        self._spawner_pools: dict[str, int] = {}
        # spawner name -> its park lane, and the seed drawn once for an
        # unseeded spawner so a reconfigure doesn't redraw its slots
        self._spawner_lanes: dict[str, int] = {}
        self._spawner_seeds: dict[str, int] = {}
        # scale platforms by prim name: ((size, position, orientation), contact view)
        self._scale_platforms: dict[str, tuple[Any, Any, list[str]]] = {}
        # path -> [sleep threshold authored before the scale (None: none), scales weighing it]
        self._sleep_saved: dict[str, list[Any]] = {}
        self._mock_prop_poses: dict[str, dict[str, Any]] = {}
        # prims added with add_usd, by obstacle name: {"prim_path", "position",
        # "world_state", "collider"}
        self._added_usd: dict[str, dict[str, Any]] = {}
        # the world's `lighting`, as last applied (lighting.LightingSpec)
        self._lighting: Any = None
        # obstacle components' fixed colliders, by component name: (token, spec).
        # The token tells a closing instance whether the prim is still its own.
        self._obstacles: dict[str, tuple[object, Any]] = {}
        # what each prop publishes to a world state store, computed on first
        # use: obstacle name -> Collider (None: none could be worked out) and
        # obstacle name -> PLY bytes (None: no usable mesh)
        self._obstacle_colliders: dict[str, Collider | None] = {}
        self._obstacle_meshes: dict[str, bytes | None] = {}
        # props whose read failed on the last snapshot, so each is logged once
        self._obstacle_errors: set[str] = set()
        # rigid bodies that motors push and movement sensors read, keyed by
        # prop name and by prim path
        self._bodies: dict[str, BodyHandle] = {}
        self._episode_writer = None
        self._episode_id: str | None = None
        self._cosmos_writer = None
        self._cosmos_output_dir: Path | None = None
        self._cosmos_elapsed_s = 0.0
        self._cosmos_scheduled_count = 0
        self._capture_elapsed_s = 0.0
        self._capture_started_sim_s = 0.0
        self._capture_frame_index = 0
        self._capture_skip_next_step = False
        self._capture_handles: tuple[Any, ...] | None = None
        self._capture_after_render_active = False
        self._capture_last_sim_s = 0.0
        self._cosmos_roles: tuple[str, ...] = ()
        self._nudge_schedule: Any = None

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    def ensure_booted(self, cfg: SimConfig) -> None:
        """Boot the simulator once. Later, apply what a running sim can take
        (props, timing, lighting, kit settings); the rest needs a restart."""
        if self._booted.is_set():
            if self.cfg is not None and (
                self.cfg != cfg or self._rebuild_failed or self._props_dirty
            ):
                self._reconfigure_world(self.cfg, cfg)
            return
        if self._boot_error is not None:
            raise RuntimeError(
                f"isaac sim failed to boot previously: {self._boot_error}"
            )

        self.cfg = cfg
        self._boot_requested.set()
        if not self._booted.wait(timeout=cfg.boot_timeout):
            raise TimeoutError(f"isaac sim did not boot within {cfg.boot_timeout}s")
        if self._boot_error is not None:
            raise RuntimeError(f"isaac sim failed to boot: {self._boot_error}")

    # world settings fixed when kit launches or the stage is built
    _WORLD_RESTART_KEYS = frozenset(
        {
            "mock",
            "headless",
            "livestream",
            "livestream_width",
            "livestream_height",
            "livestream_public_ip",
            "capture_after_render",
        }
    )
    # world settings that need a new stage: rebuilt inside the running kit
    _WORLD_REBUILD_KEYS = frozenset({"usd_stage", "water", "isaac_default_environment"})
    _WORLD_TIMING_KEYS = frozenset({"physics_dt", "rendering_dt", "capture_rate_hz"})

    def _reconfigure_world(self, old: SimConfig, new: SimConfig) -> None:
        changed = {
            f.name
            for f in dataclasses.fields(new)
            if f.name != "props" and getattr(new, f.name) != getattr(old, f.name)
        }
        restart = changed & self._WORLD_RESTART_KEYS
        old_kit = kit_settings_for(old.render_quality, old.kit_settings)
        new_kit = kit_settings_for(new.render_quality, new.kit_settings)
        if set(old_kit) - set(new_kit):
            # carb has no "unset": a dropped setting would keep its value
            restart |= changed & {"kit_settings", "render_quality"}
        if restart:
            raise ValueError(
                "the isaac sim world requires a module restart to change: "
                + ", ".join(sorted(restart))
            )
        if changed & self._WORLD_TIMING_KEYS and self._episode_id is not None:
            raise RuntimeError("world timing cannot change during episode capture")
        if changed & self._WORLD_REBUILD_KEYS or self._rebuild_failed:
            self._rebuild_world(old, new)
            return
        self.update_props(new.props)
        if changed:
            if not self.mock:
                self.run(lambda: self._apply_world_settings(old, new, new_kit))
            LOGGER.info("world settings applied live: %s", ", ".join(sorted(changed)))
        self.cfg = new

    def attached(self, model: Any, config: Any, dependencies: Any) -> None:
        """A component model attached to the sim with this config; a stage
        rebuild re-runs its reconfigure with it."""
        # ponytail: a weakref, since cameras, grippers and bases have no
        # close() to forget them by; a removed one lingers until collected.
        self._attached[model.name] = (weakref.ref(model), config, dependencies)

    def detached(self, model: Any) -> None:
        """viam-server removed this component: a rebuild must not re-attach
        it. (Most models have no close() to say so themselves.)"""
        entry = self._attached.get(model.name)
        if entry is not None and entry[0]() is model:
            del self._attached[model.name]

    def _rebuild_world(self, old: SimConfig, new: SimConfig) -> None:
        """Build a new stage in the running kit (no ~40 s kit restart), then
        re-attach every component in the order it first attached, so an arm
        is back before the gripper or camera mounted on it."""
        if self._episode_id is not None:
            raise RuntimeError("the stage cannot be rebuilt during episode capture")
        start = time.perf_counter()
        new_specs = self._parse_props(new.props)[0]  # refuse bad props before tearing down
        self.run(
            lambda: self._prevalidate_props(new_specs, sorted(new_specs)),
            timeout=60.0,
        )
        models = []
        for model_ref, config, dependencies in self._attached.values():
            model = model_ref()
            if model is not None:
                model._handle = None  # "not attached" until it is again
                models.append((model, config, dependencies))
        self._rebuild_failed = True  # until the new stage is built
        self.run(lambda: self._replace_stage(new), timeout=300.0)
        self._rebuild_failed = False
        self._props_dirty = False  # the new stage spawned its props from scratch
        self.cfg = new
        if not self.mock:
            new_kit = kit_settings_for(new.render_quality, new.kit_settings)
            self.run(lambda: self._apply_world_settings(old, new, new_kit))
        # Attach order alone can't be trusted (a re-created arm attaches after
        # its gripper), so retry what failed while each pass gets one more on.
        pending: list[tuple[Any, Any, Any]] = models
        errors: dict[str, Exception] = {}
        while pending:
            errors, retry = {}, []
            for model, config, dependencies in pending:
                try:
                    model.reconfigure(config, dependencies)
                except Exception as e:
                    errors[model.name] = e
                    retry.append((model, config, dependencies))
            if len(retry) == len(pending):
                break
            pending = retry
        LOGGER.info(
            "stage rebuilt in %.1fs with %d props and %d of %d components",
            time.perf_counter() - start,
            len(self._prop_specs),
            len(models) - len(errors),
            len(models),
        )
        if errors:
            raise RuntimeError(
                "the stage was rebuilt, but these components could not re-attach: "
                + "; ".join(f"{name}: {e}" for name, e in sorted(errors.items()))
            )

    def _replace_stage(self, cfg: SimConfig) -> None:
        """Sim thread: drop everything bound to the current stage and build
        this one."""
        if not self.mock:
            self.world.stop()
            for _, handle in self._handles.values():
                release = getattr(handle, "release", None)
                if release is not None:
                    try:
                        release()
                    except Exception:
                        LOGGER.exception("could not release a handle before the rebuild")
            self.world.clear_all_callbacks()
            self._isaac.World.clear_instance()
            if not cfg.usd_stage:
                self._isaac.create_new_stage()
        self._step_callbacks.clear()
        self._render_callbacks.clear()
        for _, _, future in self._after_step:
            if not future.done():
                future.set_exception(RuntimeError("the stage was rebuilt"))
        self._after_step.clear()
        if self._added_usd:
            LOGGER.warning(
                "add_usd prims are not in the rebuilt stage: %s",
                ", ".join(sorted(self._added_usd)),
            )
        for state in (
            self._handles,
            self._arm_articulations,
            self._arm_usd_owners,
            self._arm_usd_spawns,
            self._added_usd,
            self._obstacle_colliders,
            self._obstacle_meshes,
            self._obstacle_errors,
            self._bodies,
            # obstacle, spawner and scale components author these again as
            # they re-attach
            self._obstacles,
            self._spawner_pools,
            self._scale_platforms,
            self._sleep_saved,
        ):
            state.clear()
        self._shared_bases.clear()
        self._lighting = None  # the world's reconfigure authors it again
        self._register_props(cfg.props)
        if self.mock:
            for prop in self._prop_specs.values():
                self._mock_body_for_prop(prop)
        else:
            self._build_stage(cfg)

    def _apply_world_settings(
        self, old: SimConfig, new: SimConfig, kit_settings: Mapping[str, KitValue]
    ) -> None:
        """Sim thread: push changed world settings into the running sim."""
        rendering_dt = new.resolved_rendering_dt()
        if (new.physics_dt, rendering_dt) != (old.physics_dt, old.resolved_rendering_dt()):
            self.world.set_simulation_dt(physics_dt=new.physics_dt, rendering_dt=rendering_dt)
        if new.dome_light != old.dome_light:
            import omni.usd
            from pxr import Sdf, UsdLux

            stage = omni.usd.get_context().get_stage()
            if new.dome_light:
                light = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
                light.CreateIntensityAttr(1000.0)
            else:
                stage.RemovePrim("/World/DomeLight")
        if kit_settings != kit_settings_for(old.render_quality, old.kit_settings):
            self._apply_kit_settings(kit_settings)
        if new.kit_log_level != old.kit_log_level:
            import carb.settings

            carb.settings.get_settings().set(
                "/log/outputStreamLevel", new.kit_log_level.capitalize()
            )

    def _register_props(self, raw_props: Sequence[dict[str, Any]]) -> None:
        self._prop_specs, self._mock_prop_poses = self._parse_props(raw_props)

    def _parse_props(
        self, raw_props: Sequence[dict[str, Any]]
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
        """Validate props and return (spec, spawn pose) by prim name."""
        specs: dict[str, dict[str, Any]] = {}
        poses: dict[str, dict[str, Any]] = {}
        for raw_prop in raw_props:
            if not raw_prop.get("name"):
                raise ValueError(f"every prop needs a name: {raw_prop}")
            name = _prim_name(str(raw_prop["name"]))
            if name in specs:
                raise ValueError(f"duplicate prop name {name!r}")
            prop = normalised_prop(raw_prop)
            prop["name"] = name
            check_prop_spec(prop, name)
            if prop.get("visual_material") is not None:
                _visual_material_properties(prop["visual_material"])
            if prop.get("mass") is not None and float(prop["mass"]) <= 0.0:
                raise ValueError(f"prop {name}: mass must be positive")
            BuoyancySpec.from_prop(prop, self.cfg.water_level_m() if self.cfg else 0.0)
            # toggler props mirror geometry that is already in the frame system
            prop["world_state"] = bool(
                prop.get("world_state", not prop.get("from_toggler", False))
            )
            if prop.get("collider") is not None:
                parse_collider(prop["collider"], f"prop {name}")
            position = _vector3(prop.get("position", (0.0, 0.0, 0.0)), "position")
            orientation = _quaternion(
                prop.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0)),
                "orientation_wxyz",
            )
            specs[name] = prop
            poses[name] = {
                "position": position,
                "orientation_wxyz": orientation,
            }
        return specs, poses

    def update_props(self, raw_props: Sequence[dict[str, Any]]) -> None:
        """Apply a changed props list without restarting kit: remove, add and
        respawn props by name, then reset the world so physics takes the new
        bodies (everything returns to its spawn pose, as on a reset)."""
        self._require_booted()
        specs, poses = self._parse_props(raw_props)
        # _prop_specs also holds spawner parcels and scale platforms: only
        # the configured props are this list's to change
        configured = self._parse_props(self.cfg.props)[0] if self.cfg else {}
        old = {name: self._prop_specs[name] for name in configured if name in self._prop_specs}
        removed = set(old) - set(specs)
        added = set(specs) - set(old)
        changed = {name for name in set(old) & set(specs) if old[name] != specs[name]}
        if not (removed or added or changed):
            # the stage already matches: a failed update's leftover mark is moot
            self._props_dirty = False
            return
        taken = sorted(added & set(self._prop_specs))
        if taken:
            raise ValueError(f"props {taken} are already in use by a spawner or scale")
        if self._episode_id is not None:
            raise RuntimeError("props cannot change during episode capture")
        blocked = sorted(name for name in removed | changed if self._prop_body_in_use(name))
        if blocked:
            raise ValueError(
                f"props {blocked} drive a rigid body (a motor, movement sensor or "
                "buoyancy); changing them requires a module restart"
            )

        def apply() -> None:
            # refuse what spawn would refuse before the first removal, outside
            # the try below: a bad save then leaves the stage alone (no spawn,
            # no rollback, no world reset) and does not touch _props_dirty,
            # since the stage still matches cfg. Inside the try, the cleanup
            # would delete a live changed prop.
            self._prevalidate_props(specs, sorted(added | changed))
            # anything that fails part way (a removal, a spawn, the reset) is
            # rolled back below; the props it had already removed stay gone,
            # so the next update re-applies
            stage_touched = False  # a removal or a completed spawn to undo
            try:
                for name in removed | changed:
                    stage_touched = True
                    self._remove_prop(name)
                    self._prop_specs.pop(name, None)
                    self._mock_prop_poses.pop(name, None)
                for name in added | changed:
                    self._prop_specs[name], self._mock_prop_poses[name] = specs[name], poses[name]
                for name in sorted(added | changed):
                    if self.mock:
                        self._mock_body_for_prop(specs[name])
                    else:
                        self._spawn_prop(specs[name])
                    stage_touched = True
                if not self.mock:
                    self._reset_world()
            except BaseException as exc:
                LOGGER.warning(
                    "props update failed (%r); rolling back: removed %s stay gone, "
                    "removing %s, world reset %s",
                    exc,
                    sorted(removed | changed),
                    sorted(added | changed),
                    "follows" if stage_touched and not self.mock else "not needed",
                )
                self._props_dirty = True
                # cfg keeps the old props, so leave no spec behind for a name
                # that is not (fully) spawned: a retry or a corrected config
                # then sees it as new instead of "already in use"
                for name in added | changed:
                    try:
                        self._remove_prop(name)
                    except Exception:
                        LOGGER.exception("could not clean up prop %r", name)
                    self._prop_specs.pop(name, None)
                    self._mock_prop_poses.pop(name, None)
                if stage_touched and not self.mock:
                    # a spawned rigid body was already parsed into PhysX;
                    # deleting its prim leaves the tensor views (built at the
                    # last reset) out of step with the scene, and every later
                    # velocity read fails. Rebuild them as the success path does.
                    try:
                        if not self._reset_world():
                            LOGGER.warning(
                                "props rollback: the world reset was skipped (nested in "
                                "another reset); physics views may still be stale"
                            )
                    except Exception:
                        LOGGER.exception("world reset after props rollback failed")
                raise

        start = time.perf_counter()
        self.run(apply, timeout=120.0)
        self._props_dirty = False
        # cfg follows the stage: a later step of the save that raises must not
        # leave it on the old list, or a retry sees these props as "already in use"
        if self.cfg is not None:
            self.cfg = dataclasses.replace(self.cfg, props=list(raw_props))
        LOGGER.info(
            "props updated in %.1fs: added %s, removed %s, respawned %s",
            time.perf_counter() - start,
            sorted(added),
            sorted(removed),
            sorted(changed),
        )

    def _check_usd_file(self, name: str, usd_path: str) -> None:
        if self._usd_exists(usd_path) is False:
            raise ValueError(f"prop {name}: usd not found: {usd_path}")

    def _prevalidate_props(self, specs: dict[str, dict[str, Any]], names: Sequence[str]) -> None:
        """Sim thread, before anything is removed or spawned: the checks a
        spawn would fail on that need no stage. `_usd_exists` answers None when
        it cannot tell (and in mock), which passes, as it does at spawn."""
        for name in names:
            prop = specs[name]
            if str(prop.get("type", "cube")) == "usd" and prop.get("usd_path"):
                self._check_usd_file(name, prop["usd_path"])

    def _prop_body_in_use(self, name: str) -> bool:
        """Whether removing a prop would strand a rigid body something drives.
        Isaac only builds one for buoyancy or a motor or movement sensor; the
        mock gives every prop one, so there only a component holding it counts."""
        body = self._bodies.get(name)
        if body is None:
            return False
        if not self.mock:
            return True
        return any(
            getattr(handle, "body", None) is body for _, handle in self._handles.values()
        )

    def _remove_prop(self, name: str) -> None:
        """Sim thread: take a prop out of the scene and forget what was
        derived from it."""
        for _, handle in list(self._handles.values()):
            if isinstance(handle, SuctionGripperHandle):
                handle.release_prop(name)
        self._bodies.pop(name, None)
        self._bodies.pop(f"/World/{name}", None)
        self._obstacle_colliders.pop(name, None)
        self._obstacle_meshes.pop(name, None)
        self._obstacle_errors.discard(name)
        if self.mock:
            return
        import omni.usd

        if self.world.scene.get_object(name) is not None:
            self.world.scene.remove_object(name, registry_only=True)
        stage = omni.usd.get_context().get_stage()
        for path in (f"/World/{name}", f"/World/Physics_Materials/{name}"):
            if stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)

    def request_stop(self) -> None:
        self._stop.set()

    def main_loop(self) -> None:
        """Run forever on the owning (main) thread: wait for a boot request,
        boot, then step the sim while draining queued tasks."""
        self._sim_thread_id = threading.get_ident()

        while not self._stop.is_set() and not self._boot_requested.wait(timeout=0.1):
            self._loop_index += 1
            self._drain_tasks()

        if self._stop.is_set():
            return

        try:
            self._boot()
        except BaseException as e:  # SimulationApp failures can be SystemExit
            LOGGER.exception("failed to boot isaac sim")
            self._boot_error = e
            self._booted.set()
            return
        self._booted.set()

        last = time.monotonic()
        pacer: RealTimePacer | None = None
        while not self._stop.is_set():
            loop_start = time.perf_counter()
            # re-read each loop: real_time and the step can change live
            if self.cfg and self.cfg.real_time and not self.mock:
                pacer = pacer or RealTimePacer()
            else:
                pacer = None
            self._loop_index += 1
            tasks_start = time.perf_counter()
            self._drain_tasks()
            tasks_s = time.perf_counter() - tasks_start
            if self._rebuild_failed and not self.mock:
                # the old World is cleared and no new one was built: nothing
                # to step until a rebuild succeeds, but keep draining tasks
                time.sleep(0.01)
                last = time.monotonic()
                continue
            now = time.monotonic()
            dt = now - last
            last = now
            for cb in list(self._step_callbacks.values()):
                cb(dt)
            if self.mock:
                # The mock integrates with wall-clock dt, so its sim clock is
                # wall time elapsed since boot.
                self._mock_sim_time_s += dt
                time.sleep(0.01)
                self._flush_after_step()
                step_s, sim_dt = 0.0, dt
            else:
                # One rendered frame plus rendering_dt / physics_dt physics
                # substeps; physics callbacks fire once per substep.
                sim_before = self.world.current_time
                step_start = time.perf_counter()
                self.world.step(render=True)
                step_s = time.perf_counter() - step_start
                # defensive clamp: a time rewind must never show up as negative sim time
                sim_dt = max(0.0, self.world.current_time - sim_before)
                for render_cb in list(self._render_callbacks.values()):
                    try:
                        render_cb()
                    except Exception:
                        LOGGER.exception("render callback failed")
                self._flush_after_step()
                self._pause_idle_cameras()
                if self._capture_after_render_active:
                    self._capture_after_render()
                if pacer is not None:
                    pacer.after_step(self.cfg.resolved_rendering_dt())
            self._stats.record(step_s, time.perf_counter() - loop_start, sim_dt, tasks_s)

        if self._episode_id is not None:
            try:
                self.stop_episode("incomplete")
            except Exception:
                LOGGER.exception("error finalizing active episode during shutdown")

        if self._sim_app is not None:
            try:
                self._sim_app.close()
            except Exception:
                LOGGER.exception("error closing isaac sim")

    def _drain_tasks(self) -> None:
        while True:
            try:
                fn, fut = self._tasks.get_nowait()
            except queue.Empty:
                return
            if fut.set_running_or_notify_cancel():
                start = time.perf_counter()
                try:
                    fut.set_result(fn())
                except BaseException as e:
                    fut.set_exception(e)
                # which callers cost the loop: status()["task_totals"]
                total = self._task_totals.setdefault(
                    getattr(fn, "__qualname__", "?"), [0, 0.0]
                )
                total[0] += 1
                total[1] += time.perf_counter() - start

    def run_after_next_step(self, fn: Callable[[], Any], steps: int = 1) -> Future:
        """Sim thread only: run fn after `steps` more world.steps and resolve
        the returned future with its result. Lets a task wait for a render
        without blocking the loop that renders."""
        fut: Future = Future()
        self._after_step.append([max(1, steps), fn, fut])
        return fut

    def _flush_after_step(self) -> None:
        # Futures still queued when the loop stops are never resolved; their
        # callers fall back to their own timeout.
        if not self._after_step:
            return
        due, waiting = [], []
        for entry in self._after_step:
            entry[0] -= 1
            (due if entry[0] <= 0 else waiting).append(entry)
        self._after_step = waiting
        for _, fn, fut in due:
            if fut.set_running_or_notify_cancel():
                try:
                    fut.set_result(fn())
                except BaseException as e:
                    fut.set_exception(e)

    def _pause_idle_cameras(self) -> None:
        cfg = self.cfg
        if cfg is None or cfg.camera_idle_sec <= 0.0:
            return
        cameras = {
            name: handle
            # list(): viam threads add handles while this runs on the sim thread
            for name, (_, handle) in list(self._handles.items())
            if isinstance(handle, IsaacCameraHandle)
        }
        protected = {
            name
            for name, handle in cameras.items()
            if self._capture_handles is not None and handle in self._capture_handles
        }
        for name in cameras_to_pause(
            {name: h.last_read for name, h in cameras.items()},
            {name for name, h in cameras.items() if h.paused},
            protected,
            time.monotonic(),
            cfg.camera_idle_sec,
        ):
            try:
                cameras[name].pause()
            except Exception:
                LOGGER.exception("could not pause idle camera %s", name)

    def _resume_cameras(self, names: Sequence[str]) -> None:
        """Off the sim thread: resume any paused cameras among names and wait
        until they have rendered, so an episode's first sample is fresh."""
        def paused_handles() -> list["IsaacCameraHandle"]:
            found = []
            for name in names:
                entry = self._handles.get(name) if name else None
                handle = entry[1] if entry else None
                if isinstance(handle, IsaacCameraHandle) and handle.paused:
                    found.append(handle)
            return found

        if threading.get_ident() == self._sim_thread_id:
            # waiting here would block the loop that must render the frame
            if paused_handles():
                raise RuntimeError("cannot resume cameras from the sim thread")
            return

        def resume() -> Future | None:
            paused = paused_handles()
            if not paused:
                return None
            for handle in paused:
                handle.resume()
                handle.fresh_from = self._loop_index + IsaacCameraHandle.RESUME_STEPS
            return self.run_after_next_step(
                lambda: None, steps=IsaacCameraHandle.RESUME_STEPS
            )

        pending = self.run(resume)
        if pending is not None:
            pending.result(timeout=30.0)

    def run(self, fn: Callable[[], Any], timeout: float = 30.0) -> Any:
        """Run fn on the sim thread and return its result."""
        if threading.get_ident() == self._sim_thread_id:
            return fn()
        fut: Future = Future()
        self._tasks.put((fn, fut))
        return fut.result(timeout=timeout)

    def _start_cosmos_captures(
        self,
        output_dir: Path,
        fixed_camera: "CameraHandle",
        wrist_camera: "CameraHandle",
        fixed_camera_2: Optional["CameraHandle"] = None,
    ) -> Any:
        if self.mock:
            raise RuntimeError("CosmosWriter capture is unavailable in mock mode")
        cameras = {"fixed": fixed_camera, "wrist": wrist_camera}
        if fixed_camera_2 is not None:
            cameras["fixed_2"] = fixed_camera_2
        camera_outputs = {role: output_dir / role for role in cameras}
        for camera_output in camera_outputs.values():
            clip_dir = camera_output / "clip_0000"
            if clip_dir.exists():
                raise FileExistsError(f"CosmosWriter clip already exists: {clip_dir}")

        import carb
        import omni.replicator.core as rep

        carb.settings.get_settings().set_bool("/app/omni.graph.scriptnode/opt_in", True)

        render_products = {}
        writers = {}
        for role, camera in cameras.items():
            camera_prim_path, resolution = camera.cosmos_camera()
            render_products[role] = rep.create.render_product(
                camera_prim_path,
                resolution,
                name=f"ViamCosmos{role.title()}",
            )
            backend = rep.backends.get("DiskBackend")
            backend.initialize(output_dir=str(camera_outputs[role]))
            writers[role] = rep.WriterRegistry.get("CosmosWriter")
            writers[role].initialize(backend=backend, use_instance_id=True)

        render_product_names = {
            role: str(render_product.path).rsplit("/", 1)[-1]
            for role, render_product in render_products.items()
        }

        class DualCosmosWriter(rep.Writer):
            data_structure = "renderProduct"

            def __init__(self) -> None:
                self.annotators = writers["fixed"].annotators

            def write(self, data: dict[str, Any]) -> None:
                shared = {
                    key: value for key, value in data.items() if key != "renderProducts"
                }
                for role, writer in writers.items():
                    payload = dict(shared)
                    payload.update(data["renderProducts"][render_product_names[role]])
                    direct_image_keys = (
                        "rgb",
                        "edges",
                        "depth",
                        writer._shaded_segmentation_annotator,
                    )
                    for key in direct_image_keys:
                        value = payload[key]
                        if isinstance(value, dict) and "data" in value:
                            payload[key] = value["data"]
                    writer.write(payload)

            def on_final_frame(self) -> None:
                for writer in writers.values():
                    writer.on_final_frame()

        writer = DualCosmosWriter()
        attached = False
        self._cosmos_scheduled_count = 0
        try:
            writer.attach(list(render_products.values()), trigger=None)
            attached = True
            writer.schedule_write()
            self._cosmos_scheduled_count = 1
        except BaseException:
            self._cosmos_scheduled_count = 0
            if attached:
                writer.detach()
            for render_product in render_products.values():
                render_product.destroy()
            raise
        return writer, tuple(render_products.values())

    def _cosmos_capture_step(self, step_size: float) -> None:

        capture = self._cosmos_writer
        if capture is None:
            return
        cfg = self.cfg
        if cfg is None:
            return
        period = 1.0 / cfg.capture_rate_hz
        self._cosmos_elapsed_s += float(step_size)
        if self._cosmos_elapsed_s + 1e-9 < period:
            return
        self._cosmos_elapsed_s -= period
        capture[0].schedule_write()
        self._cosmos_scheduled_count += 1

    def _flush_cosmos_capture(self, capture: Any, scheduled_count: int) -> int:
        writer = capture[0]
        if isinstance(scheduled_count, bool) or not isinstance(scheduled_count, int):
            raise RuntimeError(
                "CosmosWriter synchronization failed: scheduled frame count "
                f"must be an integer, got {scheduled_count!r}"
            )
        if scheduled_count < 0:
            raise RuntimeError(
                "CosmosWriter synchronization failed: scheduled frame count "
                f"must be nonnegative, got {scheduled_count}"
            )

        delivered_count = writer.num_written
        if isinstance(delivered_count, bool) or not isinstance(delivered_count, int):
            raise RuntimeError(
                "CosmosWriter synchronization failed: delivered frame count "
                f"must be an integer, got {delivered_count!r}"
            )
        if delivered_count < 0:
            raise RuntimeError(
                "CosmosWriter synchronization failed: delivered frame count "
                f"must be nonnegative, got {delivered_count}"
            )

        pending_count = scheduled_count - delivered_count
        if pending_count not in (0, 1):
            raise RuntimeError(
                "CosmosWriter synchronization failed: expected zero or one pending "
                f"frame, got {pending_count} (scheduled={scheduled_count}, "
                f"delivered={delivered_count})"
            )
        if pending_count == 1:
            self.world.render()

        delivered_count = writer.num_written
        if isinstance(delivered_count, bool) or not isinstance(delivered_count, int):
            raise RuntimeError(
                "CosmosWriter synchronization failed: delivered frame count "
                f"must be an integer, got {delivered_count!r}"
            )
        if delivered_count < 0:
            raise RuntimeError(
                "CosmosWriter synchronization failed: delivered frame count "
                f"must be nonnegative, got {delivered_count}"
            )
        if delivered_count != scheduled_count:
            raise RuntimeError(
                "CosmosWriter synchronization failed after final render: "
                f"scheduled={scheduled_count}, delivered={delivered_count}"
            )
        return delivered_count

    def _finish_cosmos_captures(self, capture: Any) -> None:
        writer, render_products = capture
        first_error = None
        try:
            # CosmosWriter finalization drains its backend queue and encodes all
            # modality videos. Do not stop the global Replicator orchestrator:
            # with capture-on-play enabled, that stops Isaac's timeline and
            # resets articulation state.
            writer.on_final_frame()
        except BaseException as exc:
            first_error = exc
        try:
            writer.detach()
        except BaseException as exc:
            if first_error is None:
                first_error = exc
        for render_product in render_products:
            try:
                render_product.destroy()
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
        if first_error is not None:
            raise first_error

    def start_episode(
        self,
        output_dir: str | None,
        episode_id: str,
        seed: int,
        task: str,
        arm_name: str,
        gripper_name: str,
        fixed_camera_name: str,
        wrist_camera_name: str,
        target: Any,
        cosmos_output_dir: str | None = None,
        fixed_camera_2_name: str = "",
        nudge: Any = None,
    ) -> dict[str, Any]:
        """Start native and/or Cosmos capture on the serialized sim thread.

        With a NudgeConfig, the arm is nudged off its commanded targets while
        the episode records the clean targets plus the applied nudge.
        """

        if not output_dir and not cosmos_output_dir:
            raise ValueError("episode capture requires an output directory")
        if cosmos_output_dir and self.mock:
            raise RuntimeError("CosmosWriter capture is unavailable in mock mode")
        if nudge is not None and self.mock:
            raise RuntimeError("nudges are unavailable in mock mode")
        if nudge is not None and not output_dir:
            raise ValueError("nudges require native episode capture")

        def _start() -> dict[str, Any]:
            if self._episode_id is not None:
                raise RuntimeError("an episode is already being captured")
            cfg = self.cfg
            if cfg is None:
                raise RuntimeError("simulator is not configured")
            sample_rate_hz = cfg.capture_rate_hz
            period = 1.0 / sample_rate_hz
            if not self.mock:
                steps_per_sample = period / cfg.physics_dt
                if not math.isclose(
                    steps_per_sample, round(steps_per_sample), abs_tol=1e-9
                ):
                    raise ValueError(
                        f"physics_dt {cfg.physics_dt:g} cannot produce exact "
                        f"{sample_rate_hz:g} Hz samples"
                    )

            required = [(fixed_camera_name, CameraHandle)]
            if output_dir:
                required = [
                    (arm_name, ArmHandle),
                    (gripper_name, GripperHandle),
                    (fixed_camera_name, CameraHandle),
                    (wrist_camera_name, CameraHandle),
                ]
            elif cosmos_output_dir:
                required.append((wrist_camera_name, CameraHandle))
            if fixed_camera_2_name:
                required.append((fixed_camera_2_name, CameraHandle))
            handles = []
            for name, expected in required:
                entry = self._handles.get(name)
                if entry is None or not isinstance(entry[1], expected):
                    raise ValueError(
                        f"capture component {name!r} is not attached to the sim"
                    )
                handles.append(entry[1])

            writer = None
            cosmos_capture = None
            callback_attached = False
            nudge_callback_attached = False
            cosmos_callback_attached = False
            try:
                if output_dir:
                    from .episode_capture import EpisodeWriter
                    from .episode_schema import RobotDescriptorV2, TargetPoseV2

                    arm_attrs = self._handles[arm_name][0]
                    gripper_attrs = self._handles[gripper_name][0]
                    arm_handle = handles[0]
                    arm_model = str(
                        arm_attrs.get("arm_model")
                        or arm_attrs.get("asset")
                        or arm_attrs.get("usd_path")
                        or arm_name
                    )
                    gripper_model = str(
                        gripper_attrs.get("asset")
                        or gripper_attrs.get("usd_path")
                        or gripper_name
                    )
                    target_pose = TargetPoseV2(
                        prop_name=str(target["prop_name"]),
                        position_m=_vector3(target["position_m"], "target.position_m"),
                        rotation_wxyz=_quaternion(
                            target["rotation_wxyz"], "target.rotation_wxyz"
                        ),
                    )
                    writer = EpisodeWriter(
                        Path(output_dir),
                        episode_id,
                        seed,
                        task,
                        RobotDescriptorV2(
                            arm_component=arm_name,
                            arm_model=arm_model,
                            joint_names=arm_handle.joint_names(),
                            gripper_component=gripper_name,
                            gripper_model=gripper_model,
                            gripper_mode=str(
                                KNOWN_ASSETS.get(gripper_model, {}).get(
                                    "gripper_mode", "position"
                                )
                            ),
                        ),
                        target_pose,
                        sample_rate_hz,
                        fixed_camera_name,
                        wrist_camera_name,
                        fixed_camera_2_name,
                    )
                    self._episode_writer = writer
                    self._capture_handles = tuple(handles)
                    self._capture_elapsed_s = 0.0
                    self._capture_started_sim_s = (
                        self._mock_sim_time_s
                        if self.mock
                        else float(self.world.current_time)
                    )
                    self._capture_frame_index = 0
                    self._capture_skip_next_step = self.mock
                    self._capture_sample(self._capture_started_sim_s)
                    if self.mock:
                        self._step_callbacks["episode_capture"] = self._capture_step
                    elif cfg.capture_after_render:
                        self._capture_last_sim_s = self._capture_started_sim_s
                        self._capture_after_render_active = True
                    else:
                        self.world.add_physics_callback(
                            "episode_capture", self._capture_step
                        )
                    callback_attached = True
                    if nudge is not None:
                        from .nudge import NudgeSchedule

                        self._nudge_schedule = NudgeSchedule(
                            nudge, seed, len(arm_handle.joint_names())
                        )
                        self.world.add_physics_callback(
                            "episode_nudge", self._nudge_step
                        )
                        nudge_callback_attached = True

                if cosmos_output_dir:
                    cosmos_path = Path(cosmos_output_dir).expanduser().resolve()
                    fixed_camera_2 = (
                        self._handles[fixed_camera_2_name][1]
                        if fixed_camera_2_name
                        else None
                    )
                    cosmos_capture = self._start_cosmos_captures(
                        cosmos_path,
                        self._handles[fixed_camera_name][1],
                        self._handles[wrist_camera_name][1],
                        fixed_camera_2,
                    )
                    self._cosmos_roles = tuple(
                        ("fixed", "wrist", "fixed_2")
                        if fixed_camera_2_name
                        else ("fixed", "wrist")
                    )
                    self._cosmos_writer = cosmos_capture
                    self._cosmos_output_dir = cosmos_path
                    self._cosmos_elapsed_s = 0.0
                    self.world.add_physics_callback(
                        "cosmos_capture", self._cosmos_capture_step
                    )
                    cosmos_callback_attached = True

                self._episode_id = episode_id
            except BaseException as exc:
                if cosmos_callback_attached:
                    self.world.remove_physics_callback("cosmos_capture")
                if cosmos_capture is not None:
                    try:
                        self._finish_cosmos_captures(cosmos_capture)
                    except Exception:
                        LOGGER.exception("error cleaning up failed CosmosWriter start")
                if nudge_callback_attached:
                    self.world.remove_physics_callback("episode_nudge")
                    self._clear_nudge()
                if writer is not None:
                    if callback_attached:
                        if self.mock:
                            self._step_callbacks.pop("episode_capture", None)
                        elif self._capture_after_render_active:
                            self._capture_after_render_active = False
                        else:
                            self.world.remove_physics_callback("episode_capture")
                    self._episode_writer = None
                    self._capture_handles = None
                    writer.fail(exc)
                    try:
                        writer.close("incomplete")
                    except RuntimeError:
                        pass
                self._cosmos_writer = None
                self._cosmos_output_dir = None
                self._cosmos_roles = ()
                self._cosmos_elapsed_s = 0.0
                self._cosmos_scheduled_count = 0
                raise

            result: dict[str, Any] = {
                "episode_id": episode_id,
                "sample_rate_hz": sample_rate_hz,
            }
            if writer is not None:
                result["partial_path"] = str(writer.partial_dir)
            if cosmos_output_dir:
                cosmos_path = Path(cosmos_output_dir).expanduser().resolve()
                result["cosmos_partial_paths"] = {
                    role: str(cosmos_path / role / "clip_0000")
                    for role in self._cosmos_roles
                }
            return result

        self._resume_cameras(
            [fixed_camera_name, wrist_camera_name, fixed_camera_2_name]
        )
        return self.run(_start, timeout=120.0)

    def active_episode_stage_frame_count(self) -> int | None:
        """Return active native stage length without blocking the sim thread."""

        def _read() -> int | None:
            if self._episode_id is None:
                raise RuntimeError("no episode is being captured")
            writer = self._episode_writer
            if writer is None:
                return None
            return writer.active_stage_frame_count(self._capture_frame_index)

        return self.run(_read, timeout=120.0)

    def mark_episode_stage(self, task: str) -> dict[str, Any]:
        """Start an annotated stage at the next native capture frame.

        Only call this while the simulation is playing.
        """

        def _mark() -> dict[str, Any]:
            if not self.mock and not self.world.is_playing():
                raise RuntimeError(
                    "mark_episode_stage requires the simulation to be playing"
                )
            if self._episode_id is None:
                raise RuntimeError("no episode is being captured")
            writer = self._episode_writer
            if writer is None:
                raise RuntimeError("stage marking requires native episode capture")
            result = writer.mark_stage(task, self._capture_frame_index)
            return {"episode_id": self._episode_id, **result}

        return self.run(_mark, timeout=120.0)

    def _capture_after_render(self) -> None:
        """Advance native capture by the sim time of the update just rendered."""
        now = float(self.world.current_time)
        elapsed = now - self._capture_last_sim_s
        self._capture_last_sim_s = now
        if elapsed > 0.0:
            self._capture_step(elapsed)

    def _capture_step(self, step_size: float) -> None:

        writer = self._episode_writer
        if writer is None or writer.failed:
            return
        if self._capture_skip_next_step:
            self._capture_skip_next_step = False
            return
        cfg = self.cfg
        if cfg is None:
            writer.fail(RuntimeError("simulator is not configured"))
            return
        period = 1.0 / cfg.capture_rate_hz
        self._capture_elapsed_s += float(step_size)
        if self._capture_elapsed_s + 1e-9 < period:
            return
        if self._capture_elapsed_s >= 2.0 * period:
            writer.fail(
                RuntimeError(
                    f"simulator skipped a {cfg.capture_rate_hz:g} Hz capture boundary"
                )
            )
            return
        self._capture_elapsed_s -= period
        sim_time_s = self._capture_started_sim_s + self._capture_frame_index * period
        try:
            self._capture_sample(sim_time_s)
        except BaseException as exc:
            writer.fail(exc)

    def _nudge_step(self, step_size: float) -> None:
        schedule = self._nudge_schedule
        handles = self._capture_handles
        if schedule is None or handles is None:
            return
        try:
            handles[0].set_nudge(schedule.step(float(step_size)))
        except BaseException as exc:
            if self._episode_writer is not None:
                self._episode_writer.fail(exc)

    def _clear_nudge(self) -> None:
        handles = self._capture_handles
        if self._nudge_schedule is not None and handles is not None:
            handles[0].set_nudge([0.0] * len(handles[0].joint_names()))
        self._nudge_schedule = None

    def _capture_sample(self, sim_time_s: float) -> None:
        from .episode_schema import EpisodeSampleV2

        writer = self._episode_writer
        handles = self._capture_handles
        if writer is None or handles is None:
            return
        arm, gripper, fixed_camera, wrist_camera, *optional_cameras = handles
        positions, velocities, targets, ee_position, ee_rotation = arm.capture_state()
        nudge = arm.nudge_offsets() or [0.0] * len(targets)
        gripper_command, gripper_state = gripper.capture_state()
        fixed_rgb = fixed_camera.capture_rgb()
        wrist_rgb = wrist_camera.capture_rgb()
        fixed_2_rgb = optional_cameras[0].capture_rgb() if optional_cameras else None
        frame_index = self._capture_frame_index
        writer.submit(
            EpisodeSampleV2(
                frame_index=frame_index,
                sim_time_s=sim_time_s,
                joint_position_rad=tuple(positions),
                joint_velocity_rad_s=tuple(velocities),
                joint_target_rad=tuple(targets),
                ee_position_m=tuple(ee_position),
                ee_rotation_wxyz=tuple(ee_rotation),
                gripper_command=gripper_command,
                gripper_state=gripper_state,
                joint_target_nudge_rad=tuple(nudge),
            ),
            fixed_rgb,
            wrist_rgb,
            fixed_2_rgb,
        )
        self._capture_frame_index += 1

    def stop_episode(self, outcome: str) -> dict[str, Any]:
        def _detach():
            if self._episode_id is None:
                raise RuntimeError("no episode is being captured")
            episode_id = self._episode_id
            writer = self._episode_writer
            cosmos_capture = self._cosmos_writer
            cosmos_output_dir = self._cosmos_output_dir
            cosmos_scheduled_count = self._cosmos_scheduled_count
            cosmos_roles = self._cosmos_roles

            # Stop both physics-driven producers before the render-only update
            # that may be needed to deliver the final scheduled Cosmos frame.
            if writer is not None:
                if self.mock:
                    self._step_callbacks.pop("episode_capture", None)
                elif self._capture_after_render_active:
                    self._capture_after_render_active = False
                else:
                    self.world.remove_physics_callback("episode_capture")
            if self._nudge_schedule is not None:
                self.world.remove_physics_callback("episode_nudge")
                self._clear_nudge()
            if cosmos_capture is not None:
                self.world.remove_physics_callback("cosmos_capture")

            cosmos_delivered_count = None
            cosmos_error = None
            cosmos_synchronization_failed = False
            if cosmos_capture is not None:
                try:
                    cosmos_delivered_count = self._flush_cosmos_capture(
                        cosmos_capture, cosmos_scheduled_count
                    )
                except BaseException as exc:
                    cosmos_error = exc
                    cosmos_synchronization_failed = True
                try:
                    self._finish_cosmos_captures(cosmos_capture)
                except BaseException as exc:
                    if cosmos_error is None:
                        cosmos_error = exc

            self._episode_id = None
            self._episode_writer = None
            self._capture_handles = None
            self._capture_skip_next_step = False
            self._cosmos_writer = None
            self._cosmos_output_dir = None
            self._cosmos_roles = ()
            self._cosmos_elapsed_s = 0.0
            self._cosmos_scheduled_count = 0
            return (
                episode_id,
                writer,
                cosmos_output_dir,
                cosmos_scheduled_count,
                cosmos_roles,
                cosmos_delivered_count,
                cosmos_error,
                cosmos_synchronization_failed,
            )

        (
            episode_id,
            writer,
            cosmos_output_dir,
            cosmos_scheduled_count,
            cosmos_roles,
            cosmos_delivered_count,
            cosmos_error,
            cosmos_synchronization_failed,
        ) = self.run(_detach, timeout=120.0)
        result: dict[str, Any] = {"episode_id": episode_id, "outcome": outcome}
        native_error = None
        native_sample_count = None
        native_final_path = None
        native_stage_start_frames = (0,)
        if writer is not None:
            try:
                native_final_path = writer.close(outcome)
                native_sample_count = writer.sample_count
                native_stage_start_frames = writer.stage_start_frames() or (0,)
                if isinstance(native_sample_count, bool) or not isinstance(
                    native_sample_count, int
                ):
                    raise RuntimeError(
                        "native sample_count must be an integer, got "
                        f"{native_sample_count!r}"
                    )
                if native_sample_count < 0:
                    raise RuntimeError(
                        "native sample_count must be nonnegative, got "
                        f"{native_sample_count}"
                    )
                result.update(
                    path=str(native_final_path), sample_count=native_sample_count
                )
            except BaseException as exc:
                native_error = exc
        if cosmos_error is not None:
            if cosmos_synchronization_failed:
                detail = str(cosmos_error)
                if detail.startswith("CosmosWriter synchronization failed"):
                    raise RuntimeError(detail) from cosmos_error
                raise RuntimeError(
                    f"CosmosWriter synchronization failed: {detail}"
                ) from cosmos_error
            raise RuntimeError("CosmosWriter finalization failed") from cosmos_error
        if native_error is not None:
            raise RuntimeError("native episode finalization failed") from native_error
        if cosmos_output_dir is not None:
            if cosmos_scheduled_count <= 0:
                raise RuntimeError("CosmosWriter scheduled no frames")
            if cosmos_delivered_count != cosmos_scheduled_count:
                raise RuntimeError(
                    "CosmosWriter synchronization failed: "
                    f"scheduled={cosmos_scheduled_count}, "
                    f"delivered={cosmos_delivered_count}"
                )
            if writer is not None and (
                native_sample_count != cosmos_scheduled_count
                or native_sample_count != cosmos_delivered_count
            ):
                raise RuntimeError(
                    f"CosmosWriter scheduled frame count {cosmos_scheduled_count} "
                    f"does not match native sample_count {native_sample_count} "
                    f"and delivered frame count {cosmos_delivered_count}"
                )

            from .cosmos_capture import finalize_cosmos_videos

            try:
                cfg = self.cfg
                if cfg is None:
                    raise RuntimeError("simulator is not configured")
                finalize_cosmos_videos(
                    cosmos_output_dir,
                    cosmos_scheduled_count,
                    sample_rate_hz=cfg.capture_rate_hz,
                    roles=cosmos_roles,
                    stage_start_frames=native_stage_start_frames,
                )
            except Exception as exc:
                raise RuntimeError(
                    "CosmosWriter video finalization failed for "
                    f"{cosmos_output_dir}: {exc}"
                ) from exc
            result["cosmos_paths"] = {
                role: str(cosmos_output_dir / role / "clip_0000")
                for role in cosmos_roles
            }
            result["cosmos_output_dir"] = str(cosmos_output_dir)
        return result

    # ------------------------------------------------------------------
    # boot
    # ------------------------------------------------------------------

    def _boot(self) -> None:
        cfg = self.cfg
        assert cfg is not None
        self._register_props(cfg.props)
        if cfg.mock:
            LOGGER.info("booting in MOCK mode - no isaac sim")
            self.mock = True
            for prop in self._prop_specs.values():
                self._mock_body_for_prop(prop)
            return

        LOGGER.info("booting isaac sim (headless=%s)...", cfg.headless)
        logging_before = _logging_snapshot()
        boot_start = time.perf_counter()
        try:
            from isaacsim import SimulationApp  # isaac sim >= 4.5
        except ImportError:
            from omni.isaac.kit import SimulationApp  # older releases

        # quiet kit's console stream; unknown argv entries are forwarded to kit
        level = cfg.kit_log_level.capitalize()
        sys.argv.append(f"--/log/outputStreamLevel={level}")

        if cfg.capture_after_render:
            # Isaac Lab's settings for synchronous camera data ("Avoids frame
            # offset issue"): each update waits for its render to finish, so
            # annotators return the frame of the state just simulated.
            sys.argv.extend(
                [
                    "--/app/asyncRendering=false",
                    "--/omni/replicator/asyncRendering=false",
                    "--/app/hydraEngine/waitIdle=true",
                    "--/app/renderer/waitIdle=true",
                    "--/app/updateOrder/checkForHydraRenderComplete=1000",
                ]
            )

        kit_settings = kit_settings_for(cfg.render_quality, cfg.kit_settings)
        sys.argv.extend(kit_settings_argv(kit_settings))

        streaming = cfg.livestream and cfg.headless
        launch: dict[str, Any] = {"headless": cfg.headless}
        if streaming:
            # SimulationApp hides kit's UI whenever headless is set, which
            # leaves a connected streaming client looking at an empty frame.
            # These mirror isaacsim.exp.full.streaming and the livestream
            # standalone example: keep the UI, render it at a size worth
            # streaming, and show the default grid.
            launch.update(
                hide_ui=False,
                width=cfg.livestream_width,
                height=cfg.livestream_height,
                window_width=cfg.livestream_width,
                window_height=cfg.livestream_height,
                renderer="RaytracedLighting",
                display_options=3286,
            )

        self._sim_app = SimulationApp(launch)
        _restore_logging_safely(logging_before)
        kit_s = time.perf_counter() - boot_start

        try:
            import carb.settings

            carb.settings.get_settings().set("/log/outputStreamLevel", level)
        except Exception:
            pass

        if streaming:
            try:
                try:
                    from isaacsim.core.utils.extensions import enable_extension
                except ImportError:
                    from omni.isaac.core.utils.extensions import enable_extension

                ip = cfg.livestream_public_ip or _local_ip()
                self._sim_app.set_setting("/app/window/drawMouse", True)
                # the client asks to resize the stream as soon as it connects;
                # without this the request is refused and the view stays blank
                self._sim_app.set_setting("/app/livestream/allowResize", True)
                self._sim_app.set_setting("/app/livestream/port", 49100)
                if ip:
                    self._sim_app.set_setting(
                        "/app/livestream/publicEndpointAddress", ip
                    )
                # 5.0 ships the streaming service under omni.services; 4.5 and
                # older only have the kit extension
                for ext in (
                    "omni.services.livestream.nvcf",
                    "omni.kit.livestream.webrtc",
                ):
                    if enable_extension(ext):
                        break
                else:
                    raise RuntimeError("no livestream extension could be enabled")
                LOGGER.info(
                    "livestream enabled - connect the 'Isaac Sim WebRTC Streaming "
                    "Client' app to %s (TCP 49100 + UDP 47998 must be reachable)",
                    ip or "<this machine's IP>",
                )
            except Exception:
                LOGGER.exception("could not enable livestream; continuing without it")

        self._isaac = _import_isaac()
        streaming_s = time.perf_counter() - boot_start - kit_s

        self._build_stage(cfg)
        if cfg.headless and not cfg.livestream:
            self._disable_viewport()
        _restore_logging_safely(logging_before)
        self._log_physics_settings()
        total_s = time.perf_counter() - boot_start
        LOGGER.info(
            "isaac sim world ready in %.1fs: kit %.1fs, livestream and imports %.1fs, "
            "stage and %d props %.1fs",
            total_s,
            kit_s,
            streaming_s,
            len(self._prop_specs),
            total_s - kit_s - streaming_s,
        )

    def _build_stage(self, cfg: SimConfig) -> None:
        """Sim thread: open or fill the stage, make the World and spawn props."""
        kit_settings = kit_settings_for(cfg.render_quality, cfg.kit_settings)
        if cfg.usd_stage:
            LOGGER.info("opening stage %s", cfg.usd_stage)
            if not self._isaac.open_stage(cfg.usd_stage):
                raise RuntimeError(f"could not open usd_stage {cfg.usd_stage!r}")

        rendering_dt = cfg.resolved_rendering_dt()
        LOGGER.info(
            "simulation dt: physics %.5fs, rendering %.5fs (%d physics substeps "
            "per rendered frame), capture %.5fs",
            cfg.physics_dt,
            rendering_dt,
            round(rendering_dt / cfg.physics_dt),
            1.0 / cfg.capture_rate_hz,
        )
        self.world = self._isaac.World(
            physics_dt=cfg.physics_dt,
            rendering_dt=rendering_dt,
            stage_units_in_meters=1.0,
        )
        self._apply_kit_settings(kit_settings)
        if cfg.dome_light:
            import omni.usd
            from pxr import Sdf, UsdLux

            stage = omni.usd.get_context().get_stage()
            dome_light = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DomeLight"))
            dome_light.CreateIntensityAttr(1000.0)
        if cfg.water is not None:
            # the default ground plane sits at z=0, right where a boat floats
            self._add_fallback_lighting()
            self._spawn_water(cfg.water)
        elif not cfg.usd_stage:
            if cfg.isaac_default_environment:
                self.world.scene.add_default_ground_plane()
            else:
                self._add_fallback_lighting()
        for prop in self._prop_specs.values():
            self._spawn_prop(prop)
        self.world.reset()

    def apply_lighting(self, spec: Any) -> None:
        """Make the stage's lights match the world's `lighting` (a
        lighting.LightingSpec). Runs on every world reconfigure; an unchanged
        spec is left alone."""
        from . import lighting

        self._require_booted()
        if spec == self._lighting:
            return
        for key in spec.ignored:
            LOGGER.warning(
                "lighting.%s has no effect in isaac-sim; it is ignored", key
            )

        def _apply() -> None:
            if not self.mock:
                lighting.author(self.world.stage, spec)
            self._lighting = spec

        self.run(_apply, timeout=60.0)
        if spec.lights is not None:
            LOGGER.info(
                "lighting: %d light(s)%s%s",
                len(spec.lights),
                "" if spec.replaces_default_lights else ", default lights kept",
                "".join(f"; {line}" for line in lighting.describe(spec)),
            )

    def _spawn_water(self, water: dict[str, Any]) -> None:
        """A visual-only water surface plus a seabed collider under it."""
        import numpy as np
        from pxr import Gf, Sdf, UsdGeom

        level = float(water.get("level_m", 0.0))
        size = float(water.get("size_m", 400.0))
        depth = float(water.get("depth_m", 10.0))
        color = [float(v) for v in water.get("color", (0.03, 0.22, 0.38))]
        # a glossy surface mirrors the sun into any camera looking down at
        # it; matte by default, lower for a calm-water look up close
        roughness = float(water.get("roughness", 0.6))
        if size <= 0.0 or depth <= 0.0:
            raise ValueError("water size_m and depth_m must be positive")
        if not 0.0 <= roughness <= 1.0:
            raise ValueError("water roughness must be between 0 and 1")

        stage = self.world.stage
        UsdGeom.Xform.Define(stage, Sdf.Path("/World/Water"))
        surface = UsdGeom.Cube.Define(stage, Sdf.Path("/World/Water/Surface"))
        surface.GetSizeAttr().Set(1.0)
        xform = UsdGeom.Xformable(surface.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, level - 0.01))
        xform.AddScaleOp().Set(Gf.Vec3f(size, size, 0.02))
        self._bind_preview_surface(
            "/World/Water/Surface",
            diffuse_color=tuple(color),
            roughness=roughness,
            metallic=0.0,
            opacity=0.8,
        )
        seabed = self._isaac.FixedCuboid(
            prim_path="/World/Water/Seabed",
            name="seabed",
            position=np.array([0.0, 0.0, level - depth - 0.5]),
            size=1.0,
            scale=np.array([size, size, 1.0]),
            color=np.array([0.36, 0.3, 0.2]),
        )
        self.world.scene.add(seabed)
        LOGGER.info("water surface at z=%.2f m, seabed %.1f m below", level, depth)

    def _log_physics_settings(self) -> None:
        """Logged so a benchmark shows which physics backend it measured."""
        try:
            import carb.settings

            carb_settings = carb.settings.get_settings()
            physics = self.world.get_physics_context()
            LOGGER.info(
                "physics: device=%s gpu_dynamics=%s ccd_enabled=%s fabricEnabled=%s updateToUsd=%s",
                getattr(self.world, "device", "unknown"),
                physics.is_gpu_dynamics_enabled(),
                physics.is_ccd_enabled(),
                carb_settings.get("/physics/fabricEnabled"),
                carb_settings.get("/physics/updateToUsd"),
            )
        except Exception:
            LOGGER.exception("could not read physics settings")

    def _disable_viewport(self) -> None:
        """Headless with no livestream: nobody can see the viewport, so stop
        rendering it (Isaac Lab does the same for headless camera runs)."""
        try:
            from omni.kit.viewport.utility import get_active_viewport

            viewport = get_active_viewport()
            # hasattr: assigning to a missing property would silently create
            # a plain attribute and log a false "disabled"
            if viewport is None or not hasattr(viewport, "updates_enabled"):
                LOGGER.info("no active viewport with updates_enabled; not disabled")
                return
            viewport.updates_enabled = False
            LOGGER.info("viewport updates disabled (headless, no livestream)")
        except Exception:
            LOGGER.exception("could not disable the viewport; continuing")

    def _apply_kit_settings(self, settings: Mapping[str, KitValue]) -> None:
        """Set again after the stage opens, since stage render settings can
        override startup values, then log what carb actually holds."""
        if not settings:
            return
        try:
            import carb.settings

            carb_settings = carb.settings.get_settings()
        except Exception:
            LOGGER.exception("could not load carb settings; continuing")
            return
        report = {}
        for path, value in settings.items():
            try:
                before = carb_settings.get(path)
                carb_settings.set(path, _kit_value(value))
                after = carb_settings.get(path)
            except Exception:
                LOGGER.exception("could not apply kit setting %s", path)
                continue
            report[path] = {"before": before, "after": after}
            if before is None:
                LOGGER.warning("unknown kit setting path, Kit may ignore it: %s", path)
            elif type(before) is not type(after) and not (
                isinstance(before, (int, float)) and isinstance(after, (int, float))
            ):
                LOGGER.warning(
                    "kit setting %s changed type: %r -> %r", path, before, after
                )
        LOGGER.info("kit settings applied (read back): %s", report)

    def _add_fallback_lighting(self) -> None:
        from pxr import Sdf, UsdLux

        stage = self.world.stage
        distant = UsdLux.DistantLight.Define(
            stage, Sdf.Path("/World/DefaultDistantLight")
        )
        distant.CreateIntensityAttr(3000.0)
        distant.CreateAngleAttr(0.53)
        dome = UsdLux.DomeLight.Define(stage, Sdf.Path("/World/DefaultDomeLight"))
        dome.CreateIntensityAttr(500.0)
        LOGGER.info("added fallback DistantLight + DomeLight")

    def _spawn_prop(self, prop: dict[str, Any]) -> None:
        """Add a configured prop to the scene (runs on the sim thread,
        before the initial world.reset)."""
        import numpy as np

        if not prop.get("name"):
            raise ValueError(f"every prop needs a name: {prop}")
        name = _prim_name(str(prop["name"]))
        prim_path = f"/World/{name}"
        position = list(_vector3(prop.get("position", (0.0, 0.0, 0.0)), "position"))
        kind = str(prop.get("type", "cube"))

        if kind == "usd":
            usd_path = _prop_usd_path(prop, name)
            self._check_usd_file(name, usd_path)
            self._isaac.add_reference_to_stage(usd_path=usd_path, prim_path=prim_path)
            pose = {"position": position}
            if prop.get("orientation_wxyz") is not None:
                pose["orientation"] = list(
                    _quaternion(prop["orientation_wxyz"], "orientation_wxyz")
                )
            self._isaac.SingleXFormPrim(prim_path).set_world_pose(**pose)
            if prop.get("mass") is not None and not prop.get("fixed"):
                # the buoyancy model computes lift from this mass, so PhysX
                # has to agree with it
                self._apply_rigid_body_mass(prim_path, float(prop["mass"]), name)
            self._apply_prop_ccd(prop, prim_path, name)
            if prop.get("buoyancy") not in (None, False):
                self._isaac_body_for_prop(prop, prim_path)
            return

        if kind != "cube":
            raise ValueError(f"prop {name}: unknown type {kind!r} (cube or usd)")

        kwargs: dict[str, Any] = dict(
            prim_path=prim_path,
            name=name,
            position=np.array(position),
            size=_prop_size(prop, name),
        )
        if prop.get("orientation_wxyz") is not None:
            kwargs["orientation"] = np.array(
                _quaternion(prop["orientation_wxyz"], "orientation_wxyz")
            )
        if prop.get("scale") is not None:
            kwargs["scale"] = np.array(_prop_scale(prop, name))
        if prop.get("color") is not None:
            kwargs["color"] = np.array(_prop_color(prop, name))
        if prop.get("mass") is not None and not prop.get("fixed"):
            kwargs["mass"] = float(prop["mass"])
        static_friction = _prop_friction(prop, "static_friction", name)
        dynamic_friction = _prop_friction(prop, "dynamic_friction", name)
        kwargs["physics_material"] = self._isaac.PhysicsMaterial(
            prim_path=f"/World/Physics_Materials/{name}",
            static_friction=static_friction,
            dynamic_friction=dynamic_friction,
            restitution=0.0,
        )
        cls = (
            self._isaac.FixedCuboid if prop.get("fixed") else self._isaac.DynamicCuboid
        )
        spawned = cls(**kwargs)
        spawned.set_rest_offset(GRASP_REST_OFFSET_M)
        spawned.set_contact_offset(GRASP_CONTACT_OFFSET_M)
        self.world.scene.add(spawned)
        self._apply_prop_ccd(prop, prim_path, name)
        if prop.get("visual_material") is not None:
            self._apply_visual_material(prim_path, str(prop["visual_material"]))
        if prop.get("buoyancy") not in (None, False):
            self._isaac_body_for_prop(prop, prim_path)

    def _apply_prop_ccd(self, prop: dict[str, Any], prim_path: str, name: str) -> None:
        """Sim thread. Opt-in continuous collision detection for a falling prop
        (`ccd`): a mesh obstacle has no thickness, so a body that covers more
        than its half size plus the contact offset in one physics step passes
        through it. "speculative" (`ccd: true`) widens the body's contact
        distance with its speed; "swept" sweeps the body (and needs the scene's
        CCD flag, which Isaac sets on CPU dynamics). Fixed and kinematic props,
        and a usd prop's non-body prims, never get it. The stage decides, not
        the `fixed` and `kinematic` flags: a cube is a falling DynamicCuboid
        unless `fixed`, and a usd body is dynamic unless it authors itself
        kinematic; a prop with no dynamic body gets the warning below."""
        mode = prop_ccd_mode(prop, name)
        if mode is None:
            return
        from pxr import PhysxSchema

        stage = self.world.stage
        bodies = self._rigid_bodies_under(prim_path)
        for path in bodies:
            api = PhysxSchema.PhysxRigidBodyAPI.Apply(stage.GetPrimAtPath(path))
            if mode == "swept":
                api.CreateEnableCCDAttr(True)
            else:
                api.CreateEnableSpeculativeCCDAttr(True)
        if mode == "swept" and bodies:
            context = self.world.get_physics_context()
            if context.is_gpu_dynamics_enabled():
                LOGGER.warning(
                    'prop %r: ccd "swept" does nothing with GPU dynamics (the scene has '
                    "it on, for example from a usd_stage that authors its own physics "
                    "scene), so the prop is not protected; use ccd: true (speculative) "
                    "instead",
                    name,
                )
            if not context.is_ccd_enabled():
                context.enable_ccd(True)
        if bodies:
            LOGGER.info("prop %r: %s ccd on %d rigid body(ies)", name, mode, len(bodies))
        else:
            LOGGER.warning(
                "prop %r: ccd %s was set but no dynamic rigid body was found under %s "
                "(a usd prop needs an authored body when it is spawned), so it does nothing",
                name,
                mode,
                prim_path,
            )

    def _apply_rigid_body_mass(self, prim_path: str, mass_kg: float, name: str) -> None:
        """Set a referenced USD prop's mass. The prim has to be a rigid body
        already (a USD without RigidBodyAPI is scenery, and wrapping it in a
        RigidPrim view would fail later with a confusing tensor error)."""
        from pxr import UsdPhysics

        prim = self._isaac.get_prim_at_path(prim_path)
        if prim is None or not prim.IsValid():
            raise ValueError(f"prop {name}: prim {prim_path} was not created")
        if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(
                f"prop {name}: the usd at {prim_path} has no RigidBodyAPI on its "
                "root prim, so it cannot have a mass or float; reference a usd "
                "whose root is a rigid body, or use a cube prop"
            )
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass_kg)

    def _apply_visual_material(self, prim_path: str, preset: str) -> None:
        properties = _visual_material_properties(preset)
        self._bind_preview_surface(
            prim_path,
            diffuse_color=properties["diffuse_color"],
            roughness=properties["roughness"],
            metallic=properties["metallic"],
            material_suffix=preset,
        )

    def _bind_preview_surface(
        self,
        prim_path: str,
        *,
        diffuse_color: tuple[float, float, float],
        roughness: float,
        metallic: float,
        opacity: float | None = None,
        material_suffix: str = "material",
    ) -> None:
        """Bind a UsdPreviewSurface with the given look to a prim."""
        from pxr import Gf, Sdf, UsdShade

        prim = self._isaac.get_prim_at_path(prim_path)
        if prim is None or not prim.IsValid():
            raise ValueError(f"cannot bind visual material to missing prim {prim_path}")
        material_path = (
            f"/World/Looks/{_prim_name(prim_path.rsplit('/', 1)[-1])}_{material_suffix}"
        )
        material = UsdShade.Material.Define(prim.GetStage(), material_path)
        shader = UsdShade.Shader.Define(prim.GetStage(), f"{material_path}/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*diffuse_color)
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
        if opacity is not None:
            shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(opacity)
        material.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface"
        )
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material,
            bindingStrength=UsdShade.Tokens.strongerThanDescendants,
        )

    def _require_booted(self) -> None:
        if not self._booted.is_set():
            raise RuntimeError(
                "isaac sim world is not running - configure a "
                "viam-labs:isaac-sim:world component and depend on it"
            )
        if self._boot_error is not None:
            raise RuntimeError(f"isaac sim failed to boot: {self._boot_error}")

    # ------------------------------------------------------------------
    # world controls (used by the world component's DoCommand)
    # ------------------------------------------------------------------

    def play(self) -> None:
        self._require_booted()
        if not self.mock:
            self.run(lambda: self.world.play())

    def pause(self) -> None:
        self._require_booted()
        if not self.mock:
            self.run(lambda: self.world.pause())

    def is_playing(self) -> bool:
        """Return whether the simulation timeline is playing."""
        if self.mock:
            return True
        self._require_booted()
        return self.run(lambda: bool(self.world.is_playing()))

    _reset_epoch = 0  # bumped by every world reset (class default: tests build managers without __init__)
    _world_reset_ran = True  # False while world.reset() is running or if it raised
    _in_reset = False  # True while a world reset is running (re-entrancy guard)

    def _notify_world_reset(self, user: bool, phase: str = "after") -> None:
        """Run the world-reset hooks on every handle that defines them.

        ``phase="before"`` calls ``before_world_reset(user=...)`` ahead of
        ``world.reset()``; ``phase="after"`` calls ``on_world_reset(user=...)``
        once the reset and the shared-articulation fix-ups are done. Both take
        ``user`` (True for the user-facing ``reset`` DoCommand, False for
        internal resets). One failing hook must not abort the reset or starve
        the other hooks."""
        name = "before_world_reset" if phase == "before" else "on_world_reset"
        for _, handle in list(self._handles.values()):
            hook = getattr(handle, name, None)
            if hook is None:
                continue
            try:
                if _accepts_user(hook):
                    hook(user=user)
                else:  # an older hook, ``def on_world_reset(self)``
                    hook()
            except Exception:
                LOGGER.exception("%s hook failed for %r", name, handle)

    def _guarded_reset(self, user: bool, body: Callable[[], None]) -> bool:
        """Run before hooks, ``body`` (the reset itself), then after hooks.

        The after hooks run if the reset itself completed, even when a later
        fix-up in ``body`` raises; the error still propagates. If
        ``world.reset()`` itself raised, no reset happened and the after hooks
        are skipped (``body`` reports this through ``_world_reset_ran``), so a
        before hook is not guaranteed an after hook. A reset requested while
        one is running (a hook that spawns a component, say) is logged and skipped rather than recursed into.
        Returns True if the reset ran, False if it was skipped as nested."""
        if self._in_reset:
            LOGGER.warning("world reset requested during a world reset; skipping the nested reset")
            return False
        self._in_reset = True
        self._world_reset_ran = True
        try:
            self._notify_world_reset(user, "before")
            try:
                body()
            finally:
                if self._world_reset_ran:
                    self._notify_world_reset(user, "after")
                else:
                    LOGGER.warning("world.reset() failed; skipping the on_world_reset hooks")
        finally:
            self._in_reset = False
        return True

    def _reset_world(self, user: bool = False) -> bool:
        """world.reset() returns joints to their defaults; clear arm ramp state
        first so no ramp step drives toward a pose that no longer exists. Then
        restore what it clobbers on shared articulations: a base's re-zeroed
        arm gains, and the DOF indices of every arm, gripper and joint-driven
        base (a mounted arm or gripper can add DOFs ahead of their joints).

        Handles may define ``before_world_reset(self, user=False)`` (called
        before world.reset()) and ``on_world_reset(self, user=False)`` (called
        after the fix-ups, even if they raise). The after hook is NOT called
        when ``world.reset()`` itself raises, so a hook must not rely on
        before/after pairing: state set in ``before_world_reset`` must also be
        recoverable without ``on_world_reset``. ``self._in_reset`` is False
        again once the reset is over (including after a failure), which is
        how a hook can detect that. Hooks are isolated from each other; a nested _reset_world from a hook is skipped with a warning and
        returns False (True if the reset ran)."""

        def body() -> None:
            for _, handle in list(self._handles.values()):
                if isinstance(handle, IsaacArmHandle):
                    handle._target = None
                    handle._commanded = None
            self._world_reset_ran = False
            self.world.reset()
            self._world_reset_ran = True
            # cached per-sensor state (a range sensor's own-robot links) is stale
            self._reset_epoch = getattr(self, "_reset_epoch", 0) + 1
            self._restore_shared_base_gains()
            for _, handle in list(self._handles.values()):
                if isinstance(
                    handle,
                    (
                        IsaacArmHandle,
                        PlanarJointBaseHandle,
                        SwerveBaseHandle,
                        IsaacGripperHandle,
                    ),
                ):
                    handle.refresh_dofs()
            for _, handle in list(self._handles.values()):
                if isinstance(handle, IsaacArmHandle):
                    handle.apply_drive_gains()
            self._reinitialize_contact_views()

        return self._guarded_reset(user, body)

    def _reset_world_for_spawn(self, what: str) -> None:
        """Internal reset a spawn needs to rebuild PhysX state. If it is
        skipped because a reset is already running, say so: the component is
        about to be used without the rebuild."""
        if not self._reset_world():
            LOGGER.warning(
                "%s: the world reset it needs was skipped (nested in another reset); "
                "the component may be used without its PhysX rebuild",
                what,
            )

    def _reinitialize_contact_views(self) -> None:
        """world.reset() leaves a gripper's RigidContactView (not in
        world.scene) reading a stale physics view, and every later
        get_contact_force_matrix fails: rebuild each one."""
        rebuilt = 0
        for _, handle in list(self._handles.values()):
            view = getattr(handle, "_contact_view", None)
            if view is None:
                continue
            try:
                view.initialize()
                rebuilt += 1
            except Exception:
                LOGGER.exception("could not re-initialize a gripper contact view")
        if rebuilt:
            LOGGER.info("re-initialized %d gripper contact view(s) after reset", rebuilt)

    def reset(self) -> None:
        """The user-facing reset (world ``reset`` DoCommand). Internal resets
        (component spawns) call ``_reset_world()`` with user=False. Mock mode
        has no world to reset but runs the same hooks on the sim loop."""
        self._require_booted()
        if self.mock:
            self.run(lambda: self._guarded_reset(True, lambda: None))
        else:
            self.run(lambda: self._reset_world(user=True))

    def sim_time_s(self) -> float:
        """Simulator seconds since boot; safe to call from any thread."""
        if self.mock:
            return self._mock_sim_time_s
        self._require_booted()
        return self.run(lambda: float(self.world.current_time))

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "booted": self._booted.is_set(),
            "mock": self.mock,
            "error": str(self._boot_error) if self._boot_error else "",
            "perf": self._stats.snapshot(),
            "perf_totals": self._stats.totals(),
            "task_totals": {
                name: {"calls": calls, "s": round(seconds, 3)}
                for name, (calls, seconds) in sorted(
                    self._task_totals.items(), key=lambda kv: -kv[1][1]
                )[:10]
            },
        }
        if self.cfg is not None:
            out["settings"] = {
                key: getattr(self.cfg, key)
                for key in _STATUS_SETTINGS
            }
        if self._booted.is_set() and not self.mock:
            out["playing"] = self.is_playing()
            out["sim_time"] = self.sim_time_s()
        now = time.monotonic()
        out["cameras"] = {
            name: {
                "paused": handle.paused,
                "last_read_s_ago": round(now - handle.last_read, 1),
            }
            # list(): viam threads add handles while this runs
            for name, (_, handle) in list(self._handles.items())
            if isinstance(handle, IsaacCameraHandle)
        }
        return out

    def _prop_spec(self, name: str) -> tuple[str, dict[str, Any]]:
        prim_name = _prim_name(name)
        spec = self._prop_specs.get(prim_name)
        if spec is None:
            raise ValueError(f"unknown prop {name!r}; have {sorted(self._prop_specs)}")
        return prim_name, spec

    def _set_prop_pose(
        self,
        name: str,
        position: tuple[float, float, float],
        orientation: tuple[float, float, float, float],
    ) -> dict[str, Any]:
        # a teleport would fight a weld to the arm: let go of the prop first
        for _, handle in list(self._handles.values()):
            if isinstance(handle, SuctionGripperHandle):
                handle.release_prop(name)
        body = self._bodies.get(name)
        if self.mock:
            if body is not None:
                # the body snaps to its rest draft; record where it ended up
                body.set_pose(position, orientation)  # type: ignore[attr-defined]
                state = body.get_state()
                pose = {
                    "position": state.position,
                    "orientation_wxyz": state.orientation_wxyz,
                }
            else:
                pose = {"position": position, "orientation_wxyz": orientation}
            self._mock_prop_poses[name] = pose
            return pose

        import numpy as np

        scene_object = self.world.scene.get_object(name)
        target = (
            scene_object
            if scene_object is not None
            # _spawn_prop already normalized the ops; don't rewrite them while playing
            else self._isaac.SingleXFormPrim(f"/World/{name}", reset_xform_properties=False)
        )
        target.set_world_pose(position=list(position), orientation=list(orientation))
        for setter_name in ("set_linear_velocity", "set_angular_velocity"):
            setter = getattr(scene_object, setter_name, None)
            if setter is not None:
                setter(np.zeros(3))
        if body is not None:
            # a teleport is not an acceleration: drop the velocity history
            # the IMU differentiates, or the next step reports a spike
            body.reset_motion(position, orientation)
        return {"position": position, "orientation_wxyz": orientation}

    def get_prop_pose(self, name: str) -> dict[str, Any]:
        self._require_booted()
        prim_name, _spec = self._prop_spec(name)

        def read() -> dict[str, Any]:
            if self.mock:
                body = self._bodies.get(prim_name)
                if body is not None:
                    # a body under thrust has moved since it was spawned
                    state = body.get_state()
                    return {
                        "position": state.position,
                        "orientation_wxyz": state.orientation_wxyz,
                    }
                return dict(self._mock_prop_poses[prim_name])
            scene_object = self.world.scene.get_object(prim_name)
            target = (
                scene_object
                if scene_object is not None
                # a read: don't let the wrapper rewrite the prop's xform ops while playing
                else self._isaac.SingleXFormPrim(f"/World/{prim_name}", reset_xform_properties=False)
            )
            position, orientation = target.get_world_pose()
            return {
                "position": tuple(float(v) for v in position),
                "orientation_wxyz": tuple(float(v) for v in orientation),
            }

        pose = self.run(read)
        return {
            "position": list(pose["position"]),
            "orientation_wxyz": list(pose["orientation_wxyz"]),
        }

    @staticmethod
    def _refuse_scale_platform(name: str, spec: dict[str, Any]) -> None:
        if spec.get("scale_platform"):
            raise ValueError(
                f"{name!r} is a scale's platform: move it by changing the scale's frame"
            )

    def set_prop_pose(
        self,
        name: str,
        position: Sequence[float],
        orientation: Sequence[float],
    ) -> dict[str, Any]:
        self._require_booted()
        prim_name, spec = self._prop_spec(name)
        self._refuse_scale_platform(name, spec)
        pos = _vector3(position, "position")
        ori = _quaternion(orientation, "orientation_wxyz")

        def apply() -> dict[str, Any]:
            result = self._set_prop_pose(prim_name, pos, ori)
            return {
                "position": list(result["position"]),
                "orientation_wxyz": list(result["orientation_wxyz"]),
            }

        return self.run(apply)

    def park_props(self, names: Sequence[str]) -> dict[str, Any]:
        self._require_booted()
        registered = [self._prop_spec(str(name)) for name in names]
        for name, spec in zip(names, [r[1] for r in registered]):
            self._refuse_scale_platform(str(name), spec)

        def park() -> dict[str, Any]:
            poses: dict[str, Any] = {}
            for name, spec in registered:
                position = _vector3(spec.get("position", (0.0, 0.0, 0.0)), "position")
                orientation = _quaternion(
                    spec.get("orientation_wxyz", (1.0, 0.0, 0.0, 0.0)),
                    "orientation_wxyz",
                )
                pose = self._set_prop_pose(name, position, orientation)
                poses[name] = {
                    "position": list(pose["position"]),
                    "orientation_wxyz": list(pose["orientation_wxyz"]),
                }
            return {"poses": poses}

        return self.run(park)

    def add_usd_reference(
        self,
        usd_path: str,
        prim_path: str,
        position: tuple[float, float, float] = (0.0, 0.0, 0.0),
        world_state: bool = True,
        collider: Any = None,
    ) -> None:
        self._require_booted()
        name = _prim_name(prim_path.rstrip("/").rsplit("/", 1)[-1])
        if name in self._prop_specs or (
            name in self._added_usd and self._added_usd[name]["prim_path"] != prim_path
        ):
            name = _body_key(prim_path)
        if collider is not None:
            parse_collider(collider, f"add_usd {prim_path}")
        entry = {
            "prim_path": prim_path,
            "position": _vector3(position, "position"),
            "world_state": bool(world_state),
            "collider": collider,
        }

        def _add():
            if not self.mock:
                self._isaac.add_reference_to_stage(
                    usd_path=usd_path, prim_path=prim_path
                )
                prim = self._isaac.SingleXFormPrim(prim_path)
                prim.set_world_pose(position=list(position))
            # registered on the sim thread, which is also where it is read
            self._added_usd[name] = entry
            self._obstacle_colliders.pop(name, None)
            self._obstacle_meshes.pop(name, None)
            # a referenced asset may bring colliders: a scale's view is stale
            self._reset_for_collider_edit()

        self.run(_add, timeout=60.0)

    # ------------------------------------------------------------------
    # obstacle components: fixed colliders that are also in the frame system
    # ------------------------------------------------------------------

    def add_obstacle(self, spec: Any) -> object:
        """Add (or rebuild) an obstacle component's fixed collider and return
        a token for remove_obstacle. spec is a models.obstacle.ObstacleSpec."""
        self._require_booted()
        token = object()

        def _add() -> None:
            if not self.mock:
                if spec.name in self._obstacles:
                    self._remove_obstacle_prim(spec.name)
                self._author_obstacle(spec)
            self._obstacles[spec.name] = (token, spec)
            self._reset_for_collider_edit()

        self.run(_add, timeout=60.0)
        return token

    def remove_obstacle(self, name: str, token: object) -> None:
        """Remove an obstacle's collider, unless another instance has since
        rebuilt it under the same name."""
        if not self._booted.is_set() or self._boot_error is not None:
            return

        def _remove() -> None:
            entry = self._obstacles.get(name)
            if entry is None or entry[0] is not token:
                return
            del self._obstacles[name]
            if not self.mock:
                self._remove_obstacle_prim(name)
                self._reset_for_collider_edit()

        self.run(_remove, timeout=60.0)

    def _reset_for_collider_edit(self) -> None:
        """Sim thread. A collider added or removed while playing leaves tensor
        views stale; a scale's contact view is one. Mark each scale's view
        stale: the scale re-initializes it on its next read (the view builds
        its own simulation view, so no world reset). Arms, props and suction
        are untouched, and configs without a scale are unchanged."""
        if self.mock:
            return
        for _, handle in list(self._handles.values()):
            if isinstance(handle, ScaleHandle):
                handle.invalidate()

    def obstacle_specs(self) -> dict[str, Any]:
        """The obstacle components in the stage, by name."""
        return self.run(lambda: {name: spec for name, (_, spec) in self._obstacles.items()})

    @staticmethod
    def _obstacle_prim_path(name: str) -> str:
        return f"/World/Obstacles/{_prim_name(name)}"

    def _author_obstacle(self, spec: Any) -> None:
        """Sim thread only: one gprim with a static collider (no rigid body),
        a look and a physics material."""
        from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade

        stage = self.world.stage
        UsdGeom.Xform.Define(stage, Sdf.Path("/World/Obstacles"))
        prim_path = self._obstacle_prim_path(spec.name)
        if spec.kind == "box":
            gprim = UsdGeom.Cube.Define(stage, Sdf.Path(prim_path))
            gprim.GetSizeAttr().Set(1.0)
        elif spec.kind == "sphere":
            gprim = UsdGeom.Sphere.Define(stage, Sdf.Path(prim_path))
            gprim.GetRadiusAttr().Set(spec.size[0])
        elif spec.kind == "capsule":
            radius, length = spec.size
            gprim = UsdGeom.Capsule.Define(stage, Sdf.Path(prim_path))
            gprim.GetRadiusAttr().Set(radius)
            gprim.GetHeightAttr().Set(length - 2 * radius)  # the straight part
            gprim.GetAxisAttr().Set(UsdGeom.Tokens.z)
        elif spec.kind == "mesh":
            vertices, faces = spec.mesh.vertices, spec.mesh.faces
            gprim = UsdGeom.Mesh.Define(stage, Sdf.Path(prim_path))
            gprim.CreatePointsAttr([Gf.Vec3f(*v) for v in vertices.tolist()])
            gprim.CreateFaceVertexCountsAttr([3] * len(faces))
            gprim.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
            gprim.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            gprim.CreateDoubleSidedAttr(True)  # an inside-out file still renders
            low, high = vertices.min(axis=0).tolist(), vertices.max(axis=0).tolist()
            gprim.CreateExtentAttr([Gf.Vec3f(*low), Gf.Vec3f(*high)])
        else:
            raise ValueError(f"obstacle {spec.name}: unknown shape {spec.kind!r}")
        xform = UsdGeom.Xformable(gprim.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(*spec.position))
        w, x, y, z = spec.orientation_wxyz
        xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
            Gf.Quatd(w, Gf.Vec3d(x, y, z))
        )
        if spec.kind == "box":
            xform.AddScaleOp().Set(Gf.Vec3f(*spec.size))
        gprim.CreateDisplayColorAttr([Gf.Vec3f(*spec.color)])

        prim = gprim.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        if spec.kind == "mesh":
            # a static triangle mesh (no rigid body): concave shapes stay concave
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("none")
        # the same offsets as props, so a prop rests flush on a table obstacle;
        # a mesh has no thickness, so it sees a body from further away (the
        # rest offset, which sets the resting height, stays the same)
        physx = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        physx.CreateRestOffsetAttr(GRASP_REST_OFFSET_M)
        physx.CreateContactOffsetAttr(
            spec.contact_offset_m if spec.kind == "mesh" else GRASP_CONTACT_OFFSET_M
        )

        material_path = f"{prim_path}_physics_material"
        material = UsdShade.Material.Define(stage, Sdf.Path(material_path))
        physics = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics.CreateStaticFrictionAttr(spec.static_friction)
        physics.CreateDynamicFrictionAttr(spec.dynamic_friction)
        physics.CreateRestitutionAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
            material, UsdShade.Tokens.weakerThanDescendants, "physics"
        )

        if spec.visual_material is not None:
            properties = _visual_material_properties(spec.visual_material)
            look = {
                "diffuse_color": properties["diffuse_color"],
                "roughness": properties["roughness"],
                "metallic": properties["metallic"],
            }
        else:
            look = {"diffuse_color": spec.color, "roughness": 0.6, "metallic": 0.0}
        self._bind_preview_surface(prim_path, material_suffix="obstacle", **look)

    def _remove_obstacle_prim(self, name: str) -> None:
        """Sim thread only: the obstacle's gprim and the materials made for it."""
        stage = self.world.stage
        prim_path = self._obstacle_prim_path(name)
        for path in (
            prim_path,
            f"{prim_path}_physics_material",
            f"/World/Looks/{_prim_name(name)}_obstacle",
        ):
            if stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)

    # ------------------------------------------------------------------
    # world state store obstacles
    # ------------------------------------------------------------------

    def world_state_obstacles(self, include_meshes: bool = False) -> list[Obstacle]:
        """Every prop and add_usd prim flagged for the world state store, with
        its current pose. include_meshes returns the same props, each usd one
        carrying its mesh as well as its collider. One hop to the sim thread
        for all of them."""
        self._require_booted()

        def read() -> list[Obstacle]:
            sources: list[tuple[str, str, dict[str, Any]]] = [
                (name, f"/World/{name}", spec)
                for name, spec in self._prop_specs.items()
            ]
            sources += [
                (name, entry["prim_path"], entry)
                for name, entry in self._added_usd.items()
            ]
            obstacles: list[Obstacle] = []
            for name, prim_path, spec in sources:
                if not spec.get("world_state", True):
                    continue
                # one prim that can't be read (a failed load, a prim deleted
                # from the stage) must not take every other prop with it
                try:
                    obstacle = self._obstacle(name, prim_path, spec, include_meshes)
                except Exception:
                    if name not in self._obstacle_errors:
                        self._obstacle_errors.add(name)
                        LOGGER.exception(
                            "%s is left out of the world state store until it "
                            "can be read",
                            name,
                        )
                    continue
                self._obstacle_errors.discard(name)
                if obstacle is not None:
                    obstacles.append(obstacle)
            return obstacles

        return self.run(read)

    def _obstacle(
        self, name: str, prim_path: str, spec: dict[str, Any], include_meshes: bool
    ) -> Obstacle | None:
        """Sim thread only: one prop as an obstacle, or None when it has no
        collider to publish."""
        collider = self._obstacle_collider(name, prim_path, spec)
        if collider is None:
            return None
        position, orientation = self._obstacle_pose(name, prim_path)
        color = spec.get("color")
        return Obstacle(
            name=name,
            position=position,
            orientation_wxyz=orientation,
            collider=collider,
            color=(
                (float(color[0]), float(color[1]), float(color[2]))
                if color is not None
                else None
            ),
            mesh_ply=(
                self._obstacle_mesh(name, prim_path, spec) if include_meshes else None
            ),
        )

    def _obstacle_pose(
        self, name: str, prim_path: str
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        """Sim thread only: where a prop or add_usd prim is right now."""
        if self.mock:
            if name in self._added_usd:
                return self._added_usd[name]["position"], (1.0, 0.0, 0.0, 0.0)
            body = self._bodies.get(name)
            if body is not None:
                state = body.get_state()
                return _vector3(state.position, "position"), _quaternion(
                    state.orientation_wxyz, "orientation_wxyz"
                )
            pose = self._mock_prop_poses[name]
            return _vector3(pose["position"], "position"), _quaternion(
                pose["orientation_wxyz"], "orientation_wxyz"
            )
        spec = self._prop_specs.get(name)
        # a dynamic cube's pose comes from physics; everything else is in USD
        scene_object = (
            self.world.scene.get_object(name)
            if spec is not None and not spec.get("fixed")
            else None
        )
        if scene_object is not None:
            position, orientation = scene_object.get_world_pose()
            return _vector3(position, "position"), _quaternion(
                orientation, "orientation_wxyz"
            )
        # Read USD directly: building a SingleXFormPrim per prim per tick
        # dominated the world state sync. Same source: that wrapper and a
        # fixed cube read the prim's USD transform too.
        import omni.usd
        from pxr import Gf, Usd, UsdGeom

        prim = omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise ValueError(f"prim not found: {prim_path}")
        transform = Gf.Transform(
            UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        )
        quat = transform.GetRotation().GetQuat()
        return _vector3(transform.GetTranslation(), "position"), _quaternion(
            (quat.GetReal(), *quat.GetImaginary()), "orientation_wxyz"
        )

    def _obstacle_collider(
        self, name: str, prim_path: str, spec: dict[str, Any]
    ) -> Collider | None:
        """Sim thread only: the primitive a prop publishes. A cube prop is its
        own box; anything else uses its "collider" block, or else a box around
        the prim's bounds. Worked out once per prop."""
        if name in self._obstacle_colliders:
            return self._obstacle_colliders[name]
        collider: Collider | None = None
        try:
            if spec.get("collider") is not None:
                collider = parse_collider(spec["collider"], name)
            elif name in self._prop_specs and str(spec.get("type", "cube")) == "cube":
                size = float(spec.get("size", 0.05))
                scale = spec.get("scale") or (1.0, 1.0, 1.0)
                collider = Collider(
                    "box",
                    (
                        size * float(scale[0]),
                        size * float(scale[1]),
                        size * float(scale[2]),
                    ),
                )
            elif self.mock:
                LOGGER.warning(
                    "%s is not in the world state store: mock mode has no stage "
                    'to measure it in, so give it a "collider"',
                    name,
                )
            else:
                collider = self._bounds_collider(prim_path)
        except Exception:
            LOGGER.exception("%s is not in the world state store", name)
        self._obstacle_colliders[name] = collider
        return collider

    def _prim_frame(self, prim_path: str) -> tuple[Any, Any, Any]:
        """Sim thread only: a prim, its local-to-world matrix and its world
        scale. Poses reported for a prim carry no scale, so geometry measured
        in the prim's own space has to be scaled to match them."""
        import omni.usd
        from pxr import Gf, UsdGeom

        prim = omni.usd.get_context().get_stage().GetPrimAtPath(prim_path)
        if not prim.IsValid():
            raise ValueError(f"no prim at {prim_path}")
        to_world = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
            _usd_default_time()
        )
        return prim, to_world, Gf.Transform(to_world).GetScale()

    def _bounds_collider(self, prim_path: str) -> Collider:
        from pxr import UsdGeom

        prim, _to_world, scale = self._prim_frame(prim_path)
        cache = UsdGeom.BBoxCache(
            _usd_default_time(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
        )
        bounds = cache.ComputeUntransformedBound(prim).ComputeAlignedRange()
        if bounds.IsEmpty():
            raise ValueError(f"{prim_path} has no geometry to bound")
        low, high = bounds.GetMin(), bounds.GetMax()
        return Collider(
            "box",
            tuple(abs(float(scale[i])) * float(high[i] - low[i]) for i in range(3)),
            (
                float(scale[0]) * float(low[0] + high[0]) / 2.0,
                float(scale[1]) * float(low[1] + high[1]) / 2.0,
                float(scale[2]) * float(low[2] + high[2]) / 2.0,
            ),
        )

    def _obstacle_mesh(
        self, name: str, prim_path: str, spec: dict[str, Any]
    ) -> bytes | None:
        """Sim thread only: a prop's meshes as one PLY in the prop's frame, or
        None. Cube props have none; their box is already exact."""
        if name in self._obstacle_meshes:
            return self._obstacle_meshes[name]
        mesh: bytes | None = None
        is_cube = name in self._prop_specs and str(spec.get("type", "cube")) == "cube"
        if not self.mock and not is_cube:
            try:
                mesh = self._prim_mesh_ply(prim_path)
                if mesh is not None and len(mesh) > MAX_MESH_BYTES:
                    LOGGER.warning(
                        "%s: mesh is %d bytes, over the %d byte limit; publishing "
                        "its collider only",
                        name,
                        len(mesh),
                        MAX_MESH_BYTES,
                    )
                    mesh = None
            except Exception:
                LOGGER.exception("%s: could not read a mesh", name)
        self._obstacle_meshes[name] = mesh
        return mesh

    def _prim_mesh_ply(self, prim_path: str) -> bytes | None:
        from pxr import Gf, Usd, UsdGeom

        root, root_to_world, scale = self._prim_frame(prim_path)
        world_to_root = root_to_world.GetInverse()
        vertices: list[tuple[float, float, float]] = []
        triangles: list[tuple[int, int, int]] = []
        for prim in _prim_range(Usd, root):
            if not prim.IsA(UsdGeom.Mesh):
                continue
            mesh = UsdGeom.Mesh(prim)
            points = mesh.GetPointsAttr().Get()
            counts = mesh.GetFaceVertexCountsAttr().Get()
            indices = mesh.GetFaceVertexIndicesAttr().Get()
            if not points or not counts or not indices:
                continue
            to_root = (
                UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                    _usd_default_time()
                )
                * world_to_root
            )
            base = len(vertices)
            for point in points:
                p = to_root.Transform(Gf.Vec3d(*point))
                vertices.append(
                    (
                        float(p[0]) * float(scale[0]),
                        float(p[1]) * float(scale[1]),
                        float(p[2]) * float(scale[2]),
                    )
                )
            triangles += [
                (base + a, base + b, base + c)
                for a, b, c in fan_triangles(counts, indices)
            ]
        if not triangles:
            return None
        return ply_bytes(vertices, triangles)

    # ------------------------------------------------------------------
    # component factories
    # ------------------------------------------------------------------

    # attributes that only affect the viam-side model, not the spawned prim
    _RUNTIME_KEYS = frozenset(
        {
            "world",
            "move_timeout_sec",
            "max_linear_mps",
            "max_angular_rps",
            # a wheeled base re-reads these on reconfigure (IsaacBaseHandle.configure
            # and the model's own turning-radius limit)
            "closed_loop",
            "kinematics",
            "min_turning_radius_m",
            # a suction gripper's pick limits are re-read on reconfigure
            "reach_m",
            "max_payload_kg",
            "coaxial_force_limit_n",
            "shear_force_limit_n",
            # the gripper model re-reads these on reconfigure
            "grab_timeout_sec",
            "sensorless",
            # an arm's planning and path settings live on the viam side
            "kinematics_url",
            "planning_geometry",
            "visual_models",
            "path_tolerance_delta_deg",
            "path_max_step_deg",
            "robot_control_freq_hz",
            # manifest labels, read only by the arm and gripper models
            "arm_model",
            "gripper_model",
        }
    )

    # arm gains are applied live by create_arm (see _update_arm_gains)
    _ARM_RUNTIME_KEYS = frozenset({"drive_stiffness", "drive_damping"})

    _CAMERA_MUTABLE_KEYS = frozenset(
        {
            "position",
            "target",
            "orientation_wxyz",
            "orientation_rpy_deg",
            "local_position",
            "local_orientation_wxyz",
            "local_orientation_rpy_deg",
            "local_camera_axes",
            "camera_axes",
            "fov_deg",
            "near_clip_m",
            "width",
            "height",
        }
    )

    def _cached_handle(
        self, kind: str, name: str, attrs: dict[str, Any], factory: Callable[[], Any]
    ) -> Any:
        if name in self._handles:
            old_attrs, handle = self._handles[name]
            changed = self._spawn_changes(old_attrs, attrs)
            if kind == "arm":
                changed -= self._ARM_RUNTIME_KEYS
            if changed:
                # the prim keeps its spawn config until kit restarts: fail
                # the resource instead of running on what it replaced
                raise _restart_required(kind, name, changed)
            return handle
        start = time.perf_counter()
        handle = factory()
        LOGGER.info("%s %r spawned in %.1fs", kind, name, time.perf_counter() - start)
        self._handles[name] = (dict(attrs), handle)
        return handle

    def _spawn_changes(
        self, old: Mapping[str, Any], new: Mapping[str, Any]
    ) -> set[str]:
        """Attributes that differ between two spawn configs, runtime-only
        keys aside."""
        return {
            key
            for key in set(old) | set(new)
            if key not in self._RUNTIME_KEYS and old.get(key) != new.get(key)
        }

    def _usd_exists(self, path: str) -> bool | None:
        """True/False if we can check, None if omni.client is unavailable."""
        client = getattr(self._isaac, "client", None)
        if client is None:
            return None
        try:
            result, _ = client.stat(path)
            return result == client.Result.OK
        except Exception:
            return None

    def _resolve_usd(self, attrs: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        """Return (absolute usd path or None, known-asset metadata)."""
        meta: dict[str, Any] = {}
        usd = attrs.get("usd_path")
        asset = attrs.get("asset")
        if asset:
            if asset not in KNOWN_ASSETS:
                raise ValueError(
                    f"unknown asset {asset!r}; known: {sorted(KNOWN_ASSETS)} "
                    "(or set usd_path directly)"
                )
            meta = KNOWN_ASSETS[asset]
            if not usd and meta.get("module_usd"):
                usd = str(MODULE_ASSETS_DIR / meta["module_usd"])
            if not usd:
                root = self._isaac.get_assets_root_path()
                if root is None:
                    raise RuntimeError("could not reach the isaac sim assets server")
                candidates = meta["usd"]
                for rel in candidates:
                    if self._usd_exists(root + rel) is not False:
                        usd = root + rel
                        break
                if usd is None:
                    raise ValueError(
                        f"asset {asset!r}: none of {candidates} exist under {root}; "
                        "the asset layout may have changed in this isaac release"
                    )
        if usd and usd.lower().endswith(".urdf"):
            usd = _import_urdf(
                usd, bool(attrs.get("urdf_fix_base", False)), _urdf_drive(attrs)
            )
        # a USD reference to a missing file "succeeds" but leaves an empty
        # prim, which later fails with confusing physics-tensor errors -
        # catch it here instead
        if usd and self._usd_exists(usd) is False:
            raise ValueError(f"usd not found: {usd}")
        return usd, meta

    def _spawn(self, attrs: dict[str, Any], create: Callable[[], Any]) -> Any:
        """Run a spawn on the sim thread within 120 s. A URDF usd_path is
        imported first, under its own budget, so the spawn hits the cache."""
        if str(attrs.get("usd_path") or "").lower().endswith(".urdf"):
            self.run(lambda: self._resolve_usd(attrs), timeout=URDF_IMPORT_TIMEOUT_S)
        return self.run(create, timeout=120.0)

    # arm attributes a spawned handle takes without a restart
    _ARM_LIVE_KEYS = frozenset(
        {"max_joint_deg_s", "max_joint_deg_s2", "is_moving_velocity_threshold_rad_s"}
    )

    def create_arm(self, name: str, attrs: dict[str, Any]) -> "ArmHandle":
        self._require_booted()
        entry = self._handles.get(name)
        if entry is not None:
            old_attrs, handle = entry
            changed = self._spawn_changes(old_attrs, attrs) - self._ARM_RUNTIME_KEYS
            if changed and changed <= self._ARM_LIVE_KEYS:
                # gains first: a gain that does not resolve fails the save
                # before any limit changes (and they judge usd_path by the
                # spawn attributes, so before the cache moves on)
                self._update_arm_gains(name, attrs, handle)
                self.run(lambda: handle.apply_live_attrs(attrs))
                self._handles[name] = (dict(attrs), handle)
                return handle
        if self.mock:
            factory = lambda: MockArmHandle(self, name, attrs)
        else:
            factory = lambda: self._spawn(
                attrs, lambda: self._create_arm_isaac(name, attrs)
            )
        cached = name in self._handles
        handle = self._cached_handle("arm", name, attrs, factory)
        if cached:
            self._update_arm_gains(name, attrs, handle)
            # keep the cached attrs current so a later edit diffs against
            # this one, not the spawn config
            self._handles[name] = (dict(attrs), handle)
        return handle

    def _update_arm_gains(self, name: str, attrs: dict[str, Any], handle: Any) -> None:
        """A reconfigure of an existing arm: re-resolve drive_stiffness /
        drive_damping and, if they changed, re-author USD and apply them live.
        Removing a gain attribute does not restore the authored value until a
        module restart, except that a known asset's default (the ur5e damping)
        is applied again."""
        meta = KNOWN_ASSETS.get(str(attrs.get("asset", "")), {})
        names = handle.joint_names()
        # The asset default belongs to the USD that was loaded, and a changed
        # usd_path is not reloaded: judge it by the spawn attributes.
        spawn_attrs = getattr(self, "_handles", {}).get(name, ({},))[0]
        attrs = {k: v for k, v in attrs.items() if k != "usd_path"}
        if spawn_attrs.get("usd_path"):
            attrs["usd_path"] = spawn_attrs["usd_path"]
        try:
            stiffness, damping = self._arm_drive_gains(attrs, meta, names)
        except ValueError as exc:
            raise ValueError(f"arm {name!r}: {exc}") from exc
        # Warn when a reconfigure turns a gain to null (a null does not restore
        # the authored value), not on every reconfigure while a null persists.
        gain_keys = ("drive_stiffness", "drive_damping")
        seen = self.__dict__.setdefault("_arm_gain_attrs", {})
        before = seen.get(name)
        if before is None:
            before = getattr(self, "_handles", {}).get(name, ({},))[0]
        nulled = [
            key for key in gain_keys
            if key in attrs and attrs[key] is None and before.get(key) is not None
        ]
        seen[name] = {key: attrs[key] for key in gain_keys if key in attrs}
        restored = [
            key for key in gain_keys
            if key not in attrs and key in before
            and asset_default_gain(attrs, meta, key) is not None
        ]
        if restored:
            LOGGER.info(
                "arm %r: %s removed on reconfigure; applying the asset default",
                name, " and ".join(restored),
            )
        if nulled:
            LOGGER.warning(
                "arm %r: %s changed to null on reconfigure; the gain already in "
                "effect is kept (restart the module to restore the authored or "
                "default value)", name, " and ".join(nulled),
            )
        if (stiffness, damping) == (None, None):
            return
        if (stiffness, damping) == handle.drive_gains():
            return

        def apply() -> None:
            root = self._isaac.get_prim_at_path(handle._prim_path) if self._isaac else None
            if hasattr(root, "GetStage"):
                try:
                    _author_arm_drive_gains(root, names, stiffness, damping)
                except ValueError as exc:
                    raise ValueError(f"arm {name!r}: {exc}") from exc
            handle.set_drive_gains(stiffness, damping)

        if self.mock:
            apply()
        else:
            self.run(apply)

    def _create_arm_isaac(self, name: str, attrs: dict[str, Any]) -> "IsaacArmHandle":
        from .spatial import to_vec3

        if attrs.get("mount_prim"):
            return self._create_mounted_arm_isaac(name, attrs)
        usd, meta = self._resolve_usd(attrs)
        prim_path = attrs.get("prim_path") or f"/World/{_prim_name(name)}"
        shared = self._arm_articulations.get(prim_path)
        if shared is not None:
            # Another arm already spawned and reset this articulation. Reuse its
            # wrapper: re-posing the base or calling world.reset() here would
            # move the shared robot and reset the sibling arm's joints.
            if usd:
                owner = self._arm_usd_owners.get(prim_path)
                if owner not in (None, name):
                    raise ValueError(
                        f"arm {name!r}: {prim_path} already has an arm attached; "
                        "set usd_path/asset on only one arm per prim_path"
                    )
                # The loader was closed (e.g. renamed): its prims are still in
                # the stage, so take over the articulation instead of re-loading.
                # The robot is live and not ours to disturb: author the USD
                # and default state only, no joint writes.
                loaded = self._arm_usd_spawns.get(prim_path)
                if loaded is not None:
                    changed = self._spawn_changes(loaded, _arm_usd_spawn(usd, attrs))
                    if changed:
                        raise _restart_required("arm", name, changed)
                pose = self._check_shared_initial_pose(name, attrs, meta, prim_path)
                if pose is not None:  # seed the handle from the clamped values
                    attrs = {**attrs, "initial_joint_positions_deg": pose[1]}
                handle = self._isaac_arm_handle(
                    name, attrs, meta, shared, prim_path, link_base=True
                )
                self._apply_shared_initial_pose(
                    handle, prim_path, pose, live=False
                )
                self._arm_usd_owners[prim_path] = name
                return handle
            pose = self._check_shared_initial_pose(name, attrs, meta, prim_path)
            if pose is not None:  # seed the handle from the clamped values
                attrs = {**attrs, "initial_joint_positions_deg": pose[1]}
            handle = self._isaac_arm_handle(
                name, attrs, meta, shared, prim_path, link_base=True
            )
            self._apply_shared_initial_pose(handle, prim_path, pose, live=True)
            return handle
        if usd:
            self._isaac.add_reference_to_stage(usd_path=usd, prim_path=prim_path)
            self._require_prim(prim_path)
            asset_prim = self._isaac.get_prim_at_path(prim_path)
            for variant_set, selection in meta.get("variants", {}).items():
                variants = asset_prim.GetVariantSets().GetVariantSet(variant_set)
                if not variants.SetVariantSelection(selection):
                    raise ValueError(
                        f"asset {attrs.get('asset')!r}: could not select "
                        f"{variant_set}={selection!r}"
                    )

        initial_deg = attrs.get("initial_joint_positions_deg")
        if initial_deg is not None:
            joint_order = attrs.get("joint_names") or meta.get("joint_names")
            if not joint_order:
                raise ValueError(
                    f"arm {name!r}: initial_joint_positions_deg needs joint_names "
                    "or a known asset so the joint order is defined"
                )
            attrs = {  # the handle seeds from the values as clamped to the limits
                **attrs,
                "initial_joint_positions_deg": _author_initial_joint_state(
                    self._isaac.get_prim_at_path(prim_path),
                    joint_order,
                    [float(v) for v in initial_deg],
                ),
            }

        joint_order = attrs.get("joint_names") or meta.get("joint_names")
        if joint_order and self._arm_drive_gains(attrs, meta, joint_order) != (None, None):
            # before the first reset, so PhysX builds the articulation with them
            self._author_arm_drives(prim_path, attrs, meta, joint_order)
        if any(
            k in attrs
            for k in (
                "disable_gravity",
                "max_depenetration_velocity",
                "solver_position_iteration_count",
                "solver_velocity_iteration_count",
            )
        ):
            _author_articulation_physics(self._isaac.get_prim_at_path(prim_path), attrs)

        # Set the base pose directly on the USD prim. The `position=` /
        # `orientation=` kwargs on SingleArticulation don't persist across the
        # world.reset() below when another articulation is already in the
        # scene, so every arm silently ends up at the world origin and their
        # bodies penetrate. Writing to USD persists across resets.
        position = to_vec3(attrs.get("position"))
        orientation = _arm_base_orientation(
            attrs.get("orientation_wxyz"),
            float(meta.get("base_yaw_offset_deg", 0.0)),
        )
        pose_kwargs: dict[str, Any] = {"position": list(position)}
        if orientation is not None:
            pose_kwargs["orientation"] = orientation
        try:
            self._isaac.SingleXFormPrim(prim_path).set_world_pose(**pose_kwargs)
        except Exception:
            LOGGER.exception("failed to set base pose for %s", name)
        if attrs.get("fixed_base_link"):
            # PhysX decides fixed vs floating base when it builds the articulation
            # on play; a joint authored while playing becomes a loose constraint
            # that the root slides against. Stop first; the reset below re-plays.
            self.world.stop()
            _pin_link_to_world(
                self._isaac.get_prim_at_path(prim_path).GetStage(),
                f"{prim_path}/{attrs['fixed_base_link']}",
                position,
                orientation,
            )

        art = self._isaac.SingleArticulation(prim_path=prim_path, name=name)
        self.world.scene.add(art)
        _reset_articulation_at_pose(
            lambda: self._reset_world_for_spawn("URDF arm spawn"),
            art,
            position,
            orientation,
        )
        if attrs.get("fixed_base_link"):
            view = getattr(getattr(art, "_articulation_view", None), "_physics_view", None)
            LOGGER.info(
                "arm %s: pinned %s/%s to the world; physx fixed_base=%s",
                name,
                prim_path,
                attrs["fixed_base_link"],
                getattr(getattr(view, "shared_metatype", None), "fixed_base", "unknown"),
            )
        self._restore_shared_base_gains()
        handle = self._isaac_arm_handle(
            name,
            attrs,
            meta,
            art,
            prim_path,
            link_base=str(attrs.get("usd_path") or "").lower().endswith(".urdf"),
        )
        self._arm_articulations[prim_path] = art
        if usd:
            self._arm_usd_owners[prim_path] = name
            self._arm_usd_spawns[prim_path] = _arm_usd_spawn(usd, attrs)
        return handle

    @staticmethod
    def _arm_drive_gains(
        attrs: dict[str, Any], meta: dict[str, Any], joint_names: Sequence[str]
    ):
        """(stiffness, damping) per joint, None where unset. An explicit
        attribute (even null) wins over the asset default."""
        count = len(joint_names)
        gains = (
            expand_drive_gain(
                asset_default_gain(attrs, meta, "drive_stiffness"),
                "drive_stiffness", count, joint_names,
            ),
            expand_drive_gain(
                asset_default_gain(attrs, meta, "drive_damping"),
                "drive_damping", count, joint_names,
            ),
        )
        return gains

    def _author_arm_drives(
        self,
        prim_path: str,
        attrs: dict[str, Any],
        meta: dict[str, Any],
        joint_order: Sequence[str],
    ) -> None:
        stiffness, damping = self._arm_drive_gains(attrs, meta, joint_order)
        root = self._isaac.get_prim_at_path(prim_path)
        if hasattr(root, "GetStage"):  # a real USD prim (unit-test stand-ins lack one)
            _author_arm_drive_gains(root, joint_order, stiffness, damping)

    def _mount_robot_path(self, mount_prim: str) -> str | None:
        """Prim path of the spawned articulation that owns mount_prim: the
        longest registered articulation prim containing it."""
        owners = [
            path
            for path in self._arm_articulations
            if mount_prim == path or mount_prim.startswith(path + "/")
        ]
        return max(owners, key=len) if owners else None

    def _create_mounted_arm_isaac(
        self, name: str, attrs: dict[str, Any]
    ) -> "IsaacArmHandle":
        """Mount a known asset (or usd_path) on a link of an articulation another
        component already spawned, the way a gripper joins an arm: reference the
        asset under that robot's prim, drop its own articulation roots, and fix
        the mount link to the asset's root link. The asset's joints then appear
        in the mount robot's articulation and this arm drives them."""
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdPhysics

        from .spatial import quat_from_euler_deg, to_vec3

        mount_prim = str(attrs["mount_prim"])
        usd, meta = self._resolve_usd(attrs)
        if usd is None:
            raise ValueError(f"arm {name!r}: mount_prim needs an asset or usd_path")
        robot_path = self._mount_robot_path(mount_prim)
        if robot_path is None:
            raise ValueError(
                f"arm {name!r}: mount_prim {mount_prim} is not in an articulation "
                f"another component spawned (known: {sorted(self._arm_articulations)}); "
                "list the mount robot's component in depends_on"
            )
        if any(path == robot_path for _robot, path, _joints in self._shared_bases):
            # seen in Isaac 5.0 on a Jackal: after the mount's reset the base
            # respawned turned 90 degrees and its wheel commands moved it the
            # wrong way; until that is fixed, refuse rather than drive wrongly
            raise ValueError(
                f"arm {name!r}: mount_prim {mount_prim} is on a wheeled base; "
                "mounting an arm on a viam-labs:isaac-sim:base isn't supported yet"
            )
        self._require_prim(mount_prim)
        if not self._isaac.get_prim_at_path(mount_prim).HasAPI(UsdPhysics.RigidBodyAPI):
            raise ValueError(
                f"arm {name!r}: mount_prim {mount_prim} is not a rigid body (it has "
                "no UsdPhysics.RigidBodyAPI), so a fixed joint cannot attach the arm "
                "to it; name the link prim itself, such as the carriage link"
            )
        art = self._arm_articulations[robot_path]
        prim_path = f"{robot_path}/{_prim_name(name)}"
        owner_attrs = self._handles.get(self._arm_usd_owners.get(robot_path, ""), ({},))[0]
        if owner_attrs and not owner_attrs.get("joint_names"):
            LOGGER.warning(
                "arm %r: the mount robot %r has no joint_names; once %r is mounted "
                "its articulation also holds the mounted arm's joints, and the mount "
                "robot would drive them when it is re-created. Set joint_names on the "
                "mount robot",
                name, self._arm_usd_owners[robot_path], name,
            )

        local_position = to_vec3(attrs.get("mount_position"))
        r, p, y = to_vec3(attrs.get("mount_orientation_rpy_deg"))
        # the same yaw spawn applies to a known asset's root prim, so the asset's
        # base frame (the one its kinematics are served in) is the mount frame
        local_quat = _arm_base_orientation(
            quat_from_euler_deg(r, p, y), float(meta.get("base_yaw_offset_deg", 0.0))
        )

        if prim_path in self._arm_articulations:
            # the arm was closed and is back: its prims are already mounted
            self._warn_if_mount_differs(
                name, mount_prim, prim_path, local_position, local_quat
            )
            handle = self._mounted_arm_handle(name, attrs, meta, art, prim_path)
            self._arm_usd_owners[prim_path] = name
            return handle

        existing = self._isaac.get_prim_at_path(prim_path)
        if existing is not None and existing.IsValid():
            raise ValueError(
                f"arm {name!r}: {prim_path} already exists in the stage and is not an "
                "arm this module mounted; rename the arm so it does not replace that prim"
            )

        stale = self._stale_mount_joint(UsdPhysics, mount_prim, prim_path)
        if stale:
            raise ValueError(
                f"arm {name!r}: {mount_prim} already carries {stale} from an arm that "
                "was renamed or removed, and no live arm owns it; restart the module "
                "to mount a differently named arm there"
            )
        joint_order = attrs.get("joint_names") or meta.get("joint_names")
        initial_deg = attrs.get("initial_joint_positions_deg")
        if initial_deg is not None:  # before the stage is touched
            if not joint_order:
                raise ValueError(
                    f"arm {name!r}: initial_joint_positions_deg needs joint_names "
                    "or a known asset so the joint order is defined"
                )
            if len(initial_deg) != len(joint_order):
                raise ValueError(
                    f"arm {name!r}: initial_joint_positions_deg needs "
                    f"{len(joint_order)} values ({', '.join(joint_order)}), "
                    f"got {len(initial_deg)}"
                )

        self._isaac.add_reference_to_stage(usd_path=usd, prim_path=prim_path)
        stage = None
        try:
            self._require_prim(prim_path)
            asset_prim = self._isaac.get_prim_at_path(prim_path)
            stage = asset_prim.GetStage()
            for variant_set, selection in meta.get("variants", {}).items():
                variants = asset_prim.GetVariantSets().GetVariantSet(variant_set)
                if not variants.SetVariantSelection(selection):
                    raise ValueError(
                        f"asset {attrs.get('asset')!r}: could not select "
                        f"{variant_set}={selection!r}"
                    )
            # The articulation finds a joint by name (first match), so a name
            # the mount robot already has would drive the wrong joint.
            taken = set(art.dof_names)
            clash = sorted(
                n for n in _asset_dof_joint_names(Usd, UsdPhysics, asset_prim) if n in taken
            )
            if clash:
                raise ValueError(
                    f"arm {name!r}: asset joints {clash} already exist in {robot_path}'s "
                    "articulation (a second copy of the same asset?); joint names must "
                    "be unique per articulation, so mount an asset whose joints are "
                    "named differently"
                )
            if joint_order:
                absent = [
                    n for n in joint_order
                    if n not in _asset_dof_joint_names(Usd, UsdPhysics, asset_prim)
                ]
                if absent:
                    raise ValueError(
                        f"arm {name!r}: joint_names {absent} not found under "
                        f"{prim_path} (the asset's movable joints are "
                        f"{_asset_dof_joint_names(Usd, UsdPhysics, asset_prim)})"
                    )
            removed = _remove_articulation_roots(Usd, UsdPhysics, PhysxSchema, asset_prim)
            LOGGER.info("arm %r removed nested articulation roots: %s", name, removed)

            root_link = self._asset_root_link(Usd, asset_prim, prim_path, joint_order, meta)
            if root_link is None:
                raise ValueError(
                    f"arm {name!r}: could not find the asset's root link under "
                    f"{prim_path}; set joint_names (its first joint's parent link is "
                    "the root) or use an asset with a base_link"
                )
            pinned = _deactivate_world_joints(Usd, UsdPhysics, asset_prim)
            if pinned:
                LOGGER.info("arm %r deactivated world-anchoring joints: %s", name, pinned)

            if initial_deg is not None:
                attrs = {  # the handle seeds from the values as clamped to the limits
                    **attrs,
                    "initial_joint_positions_deg": _author_initial_joint_state(
                        asset_prim, joint_order, [float(v) for v in initial_deg]
                    ),
                }
        except BaseException:
            # leave the stage as it was so a corrected config can retry
            if stage is not None:
                stage.RemovePrim(prim_path)
            raise

        try:
            fixed_joint = UsdPhysics.FixedJoint.Define(
                stage, f"{prim_path}/MountFixedJoint"
            )
            fixed_joint.CreateBody0Rel().SetTargets([Sdf.Path(mount_prim)])
            fixed_joint.CreateBody1Rel().SetTargets([Sdf.Path(root_link)])
            fixed_joint.CreateLocalPos0Attr(Gf.Vec3f(*local_position))
            fixed_joint.CreateLocalRot0Attr(
                Gf.Quatf(local_quat[0], Gf.Vec3f(*local_quat[1:]))
            )
            fixed_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            fixed_joint.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

            # The mount robot's view was built before these DOFs existed; Isaac's
            # reset reuses its cached defaults unless the view is invalidated.
            self._invalidate_articulation_view(art)
            self._reset_world()
            handle = self._mounted_arm_handle(
                name, attrs, meta, art, prim_path, root_link
            )
        except BaseException:
            # undo the mount (the joint lives under prim_path) so a corrected
            # config can retry; the registries are written only on success
            stage.RemovePrim(prim_path)
            self._invalidate_articulation_view(art)
            try:
                self._reset_world()
            except Exception:  # keep the original error
                LOGGER.warning(
                    "arm %r: world reset after undoing the mount also failed", name
                )
            raise
        self._arm_articulations[prim_path] = art
        self._arm_usd_owners[prim_path] = name
        return handle

    @staticmethod
    def _invalidate_articulation_view(art: Any) -> None:
        view = art._articulation_view
        view._is_initialized = False
        view._physics_view = None
        view._default_joints_state = None

    def _warn_if_mount_differs(
        self,
        name: str,
        mount_prim: str,
        prim_path: str,
        local_position: Sequence[float],
        local_quat: Sequence[float],
    ) -> None:
        """A closed arm that comes back keeps its authored MountFixedJoint; warn
        when the attributes now ask for a different mount."""
        joint = self._isaac.get_prim_at_path(f"{prim_path}/MountFixedJoint")
        if joint is None or not joint.IsValid():
            return
        rel = joint.GetRelationship("physics:body0")
        target = [str(t) for t in rel.GetTargets()] if rel else []
        pos = joint.GetAttribute("physics:localPos0").Get()
        rot = joint.GetAttribute("physics:localRot0").Get()
        differs = []
        if target != [mount_prim]:
            differs.append(f"mount_prim {target[0] if target else None} (now {mount_prim})")
        if pos is not None and any(
            abs(float(a) - float(b)) > 1e-6 for a, b in zip(pos, local_position)
        ):
            differs.append(f"mount_position {list(pos)} (now {list(local_position)})")
        if rot is not None:
            authored = (rot.GetReal(), *rot.GetImaginary())
            wanted = tuple(local_quat)
            dot = sum(float(a) * float(b) for a, b in zip(authored, wanted))
            if abs(dot) < 1.0 - 1e-6:
                differs.append("mount_orientation_rpy_deg")
        if differs:
            LOGGER.warning(
                "arm %r came back with different mount attributes than the joint "
                "it was first mounted with (%s); the existing mount is kept until "
                "the module restarts",
                name,
                ", ".join(differs),
            )

    def _stale_mount_joint(
        self, usd_physics: Any, mount_prim: str, prim_path: str
    ) -> str | None:
        """Path of a MountFixedJoint that already targets mount_prim from an arm
        no live component owns (the arm was renamed or removed), else None."""
        stage = self._isaac.get_prim_at_path(mount_prim).GetStage()
        for prim in stage.Traverse():
            if prim.GetName() != "MountFixedJoint" or not prim.IsA(usd_physics.FixedJoint):
                continue
            owner = str(prim.GetPath().GetParentPath())
            if owner == prim_path or owner in self._arm_usd_owners:
                continue
            rel = prim.GetRelationship("physics:body0")
            if rel and [str(t) for t in rel.GetTargets()] == [mount_prim]:
                return str(prim.GetPath())
        return None

    def _asset_root_link(
        self,
        usd: Any,
        asset_prim: Any,
        prim_path: str,
        joint_order: Sequence[str] | None,
        meta: dict[str, Any],
    ) -> str | None:
        """The asset's root rigid link: metadata `root_link`, else the link its
        first joint hangs off, else a prim named base_link."""
        if meta.get("root_link"):
            return f"{prim_path}/{meta['root_link']}"
        if joint_order:
            parent = _joint_parent_link(asset_prim, joint_order[0])
            if parent:
                return _walk_up_to_root_link(usd, asset_prim, parent)
        base = next(
            (p for p in _prim_range(usd, asset_prim) if p.GetName() == "base_link"),
            None,
        )
        return str(base.GetPath()) if base is not None else None

    def _mounted_arm_handle(
        self,
        name: str,
        attrs: dict[str, Any],
        meta: dict[str, Any],
        art: Any,
        prim_path: str,
        root_link: str | None = None,
    ) -> "IsaacArmHandle":
        from pxr import Usd

        from .spatial import quat_from_euler_deg

        handle = self._isaac_arm_handle(
            name, attrs, meta, art, prim_path, link_base=True
        )
        if root_link is None:
            joint_order = attrs.get("joint_names") or meta.get("joint_names")
            root_link = self._asset_root_link(
                Usd,
                self._isaac.get_prim_at_path(prim_path),
                prim_path,
                joint_order,
                meta,
            )
        if root_link is not None and handle._base_prim is None:
            # GetEndPosition is reported in the arm's base frame: the mount
            # link's live pose, un-yawed by the asset's base_yaw_offset_deg.
            # A usd_path arm already has its kinematics base (the link its
            # first joint hangs off); joint_names starting mid-chain must keep
            # that one, not the asset's root link.
            handle._base_prim = self._isaac.SingleXFormPrim(root_link)
            yaw = float(meta.get("base_yaw_offset_deg", 0.0))
            handle._base_prim_offset = (
                quat_from_euler_deg(0.0, 0.0, -yaw) if yaw else None
            )
        return handle

    def _check_shared_initial_pose(
        self,
        name: str,
        attrs: dict[str, Any],
        meta: dict[str, Any],
        prim_path: str,
    ) -> tuple[list[str], list[float]] | None:
        """Validate initial_joint_positions_deg for an arm attaching to an
        existing articulation, before the arm handle (and its ramp callback)
        exists or anything is authored. Returns (joint_order, degrees), or
        None when no initial pose is configured."""
        initial_deg = attrs.get("initial_joint_positions_deg")
        if initial_deg is None:
            return None
        joint_order = attrs.get("joint_names") or meta.get("joint_names")
        if not joint_order:
            raise ValueError(
                f"arm {name!r}: initial_joint_positions_deg needs joint_names "
                "or a known asset so the joint order is defined"
            )
        degrees = [float(v) for v in initial_deg]
        _, degrees = _validate_initial_joint_state(
            self._isaac.get_prim_at_path(prim_path), joint_order, degrees
        )
        return list(joint_order), degrees

    def _apply_shared_initial_pose(
        self,
        handle: "IsaacArmHandle",
        prim_path: str,
        pose: tuple[list[str], list[float]] | None,
        live: bool,
    ) -> None:
        """Put an arm that attached to an already-playing articulation at its
        initial_joint_positions_deg (validated by _check_shared_initial_pose).
        The USD authoring and default state make a later world.reset() return
        there. With live=True the pose is also applied now, to this arm's DOFs
        only; with live=False (a takeover of a running robot) nothing is
        written to the live joints."""
        if pose is None:
            return
        import numpy as np

        joint_order, degrees = pose
        _author_initial_joint_state(
            self._isaac.get_prim_at_path(prim_path), joint_order, degrees
        )
        art = handle._art
        indices = list(handle._joint_indices)
        native = np.asarray(
            _initial_native(
                degrees,
                handle.prismatic,
                _stage_meters_per_unit(self._isaac.get_prim_at_path(prim_path)),
            ),
            dtype=float,
        )
        zeros = np.zeros(len(indices), dtype=float)
        default = art.get_joints_default_state()
        if default is not None and default.positions is not None:
            default_positions = np.array(default.positions, dtype=float)
            default_velocities = (
                np.array(default.velocities, dtype=float)
                if default.velocities is not None
                else np.zeros_like(default_positions)
            )
        else:
            default_positions = np.array(art.get_joint_positions(), dtype=float)
            default_velocities = np.zeros_like(default_positions)
        default_positions[indices] = native
        default_velocities[indices] = 0.0
        art.set_joints_default_state(
            positions=default_positions, velocities=default_velocities
        )
        if not live:
            return
        art.set_joint_positions(native, joint_indices=indices)
        art.set_joint_velocities(zeros, joint_indices=indices)
        art.apply_action(
            self._isaac.ArticulationAction(
                joint_positions=native, joint_indices=indices
            )
        )

    def _isaac_arm_handle(
        self,
        name: str,
        attrs: dict[str, Any],
        meta: dict[str, Any],
        art: Any,
        prim_path: str,
        link_base: bool = False,
    ) -> "IsaacArmHandle":
        """link_base: report GetEndPosition against the link the first joint
        hangs off (URDF robots, arms sharing an articulation) instead of the
        spawn pose. Known assets always use the spawn pose."""
        ee = None
        ee_path = attrs.get("end_effector_prim")
        if not ee_path and meta.get("end_effector_link"):
            ee_path = f"{prim_path}/{meta['end_effector_link']}"
        if ee_path:
            ee = self._isaac.SingleXFormPrim(ee_path)
        from .spatial import to_vec3

        initial_deg = attrs.get("initial_joint_positions_deg")
        joint_names = tuple(
            attrs.get("joint_names") or meta.get("joint_names") or art.dof_names
        )
        root = self._isaac.get_prim_at_path(prim_path)
        try:
            if hasattr(root, "GetStage"):
                # persist across the next world.reset(); idempotent after the
                # pre-reset authoring, and the only authoring for a shared arm.
                # Before the handle registers physics callbacks, so a missing
                # joint leaves nothing behind.
                stiffness, damping = self._arm_drive_gains(attrs, meta, joint_names)
                if stiffness is not None or damping is not None:
                    _author_arm_drive_gains(root, joint_names, stiffness, damping)
            handle = IsaacArmHandle(
                self,
                art,
                ee,
                prim_path,
                attrs.get("joint_names") or meta.get("joint_names"),
                is_moving_velocity_threshold_rad_s=float(
                    attrs.get(
                        "is_moving_velocity_threshold_rad_s",
                        DEFAULT_ARM_IS_MOVING_VELOCITY_THRESHOLD_RAD_S,
                    )
                ),
                max_joint_deg_s=(
                    float(attrs["max_joint_deg_s"])
                    if "max_joint_deg_s" in attrs
                    else None
                ),
                max_joint_deg_s2=(
                    float(attrs["max_joint_deg_s2"])
                    if "max_joint_deg_s2" in attrs
                    else None
                ),
                initial_target=(
                    [math.radians(float(v)) for v in initial_deg]
                    if initial_deg is not None
                    else None
                ),
                # the Viam frame, not the USD root pose with its base_yaw_offset_deg
                base_position=to_vec3(attrs.get("position")),
                base_orientation=attrs.get("orientation_wxyz"),
                drive_stiffness=asset_default_gain(attrs, meta, "drive_stiffness"),
                drive_damping=asset_default_gain(attrs, meta, "drive_damping"),
            )
        except ValueError as exc:
            raise ValueError(f"arm {name!r}: {exc}") from exc
        if hasattr(root, "GetStage"):  # a real USD prim (unit-test stand-ins lack one)
            sliding = _prismatic_joint_names(root)
            handle.prismatic = tuple(joint in sliding for joint in handle.joint_names())
            if initial_deg is not None and any(handle.prismatic):
                # the handle was seeded in radians before the joint kinds were known
                handle._target = _initial_native(
                    initial_deg, handle.prismatic, _stage_meters_per_unit(root)
                )
                handle._commanded = list(handle._target)
        # (stand-in roots in some unit tests have no prim API)
        if link_base and not meta and handle.joint_names() and hasattr(root, "GetChildren"):
            base_link = _joint_parent_link(root, handle.joint_names()[0])
            if base_link:  # else the spawn pose stays the base
                handle._base_prim = self._isaac.SingleXFormPrim(base_link)
        return handle

    def create_gripper(self, name: str, attrs: dict[str, Any]) -> "GripperHandle":
        """Attach a supported gripper to an already-created arm articulation."""
        self._require_booted()
        gripper_attrs = dict(attrs)
        if "joint_names" not in gripper_attrs:
            gripper_attrs.setdefault("asset", "robotiq_2f_85")
        meta = gripper_meta(gripper_attrs)
        cached = self._handles.get(name)
        if cached is not None:
            changed = self._spawn_changes(cached[0], gripper_attrs)
            # only a joint_names gripper reads its gains from attrs; a
            # preset's come from KNOWN_ASSETS
            if (
                changed
                and changed <= {"drive_stiffness", "drive_damping"}
                and "joint_names" in gripper_attrs
            ):
                handle = cached[1]
                stiffness = float(meta.get("drive_stiffness", GRIPPER_DRIVE_STIFFNESS))
                damping = float(meta.get("drive_damping", GRIPPER_DRIVE_DAMPING))
                self.run(lambda: handle.set_drive_gains(stiffness, damping))
                self._handles[name] = (dict(gripper_attrs), handle)
                return handle

        arm_name = str(gripper_attrs.get("arm", ""))
        arm_entry = self._handles.get(arm_name)
        if arm_entry is None or not isinstance(arm_entry[1], ArmHandle):
            raise ValueError(
                f"gripper {name!r}: arm {arm_name!r} is not attached to the sim"
            )
        arm_attrs, arm_handle = arm_entry
        integrated_arm_asset = meta.get("integrated_arm_asset")
        if integrated_arm_asset and arm_attrs.get("asset") != integrated_arm_asset:
            raise ValueError(
                f"gripper {gripper_attrs.get('asset')!r} requires arm asset {integrated_arm_asset!r}, "
                f"got {arm_attrs.get('asset')!r}"
            )
        if meta.get("suction"):
            suction_params(gripper_attrs)  # validate before spawning anything
            if self.mock:
                factory = lambda: MockSuctionGripperHandle(
                    self, name, gripper_attrs, arm_handle
                )
            else:
                factory = lambda: self.run(
                    lambda: self._create_suction_isaac(name, gripper_attrs, arm_handle)
                )
        elif self.mock:
            factory = lambda: MockGripperHandle(name, gripper_attrs, arm_handle)
        elif meta.get("joints_on_arm"):
            factory = lambda: self.run(
                lambda: self._create_joint_gripper_isaac(name, arm_handle, meta)
            )
        elif integrated_arm_asset:
            factory = lambda: self.run(
                lambda: self._create_integrated_gripper_isaac(
                    name, gripper_attrs, arm_handle, meta
                )
            )
        else:
            factory = lambda: self._spawn(
                gripper_attrs,
                lambda: self._create_gripper_isaac(
                    name, gripper_attrs, arm_attrs, arm_handle
                ),
            )
        handle = self._cached_handle("gripper", name, gripper_attrs, factory)
        if isinstance(handle, SuctionGripperHandle):
            handle.update_pick_limits(gripper_attrs)
        return handle

    def _create_suction_isaac(
        self, name: str, attrs: dict[str, Any], arm: "ArmHandle"
    ) -> "IsaacSuctionGripperHandle":
        """Author the cup under the parent link; the handle welds parts to it."""
        from pxr import Gf, UsdGeom, UsdPhysics

        from .spatial import quat_from_euler_deg

        if not isinstance(arm, IsaacArmHandle):
            raise ValueError(f"gripper {name!r}: configured arm is not an Isaac arm")
        params = suction_params(attrs)
        parent_prim = str(attrs.get("parent_prim") or f"{arm._prim_path}/wrist_3_link")
        self._require_prim(parent_prim)
        cup_path = f"{parent_prim}/{_prim_name(name)}_cup"
        stage = self._isaac.get_prim_at_path(parent_prim).GetStage()
        mount = UsdGeom.Xform.Define(stage, cup_path)
        quat = quat_from_euler_deg(*params["local_orientation_rpy_deg"])
        mount.AddTranslateOp().Set(Gf.Vec3d(*params["local_position"]))
        mount.AddOrientOp().Set(Gf.Quatf(quat[0], Gf.Vec3f(*quat[1:])))
        cup = UsdGeom.Cylinder.Define(stage, f"{cup_path}/cup")
        cup.CreateAxisAttr("Z")
        cup.CreateRadiusAttr(params["cup_radius_m"])
        cup.CreateHeightAttr(params["cup_height_m"])
        cup.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, params["cup_height_m"] / 2.0))
        cup.CreateDisplayColorAttr([Gf.Vec3f(0.1, 0.1, 0.1)])
        UsdPhysics.CollisionAPI.Apply(cup.GetPrim())
        if params["suction_backend"] == "native":
            try:
                return self._create_native_suction(
                    name, attrs, arm, parent_prim, cup_path, params
                )
            except Exception as error:  # an Isaac without the extension, or a changed API
                LOGGER.warning(
                    "gripper %r: Isaac's surface gripper is not usable (%s: %s); "
                    "falling back to suction_backend 'weld'",
                    name,
                    type(error).__name__,
                    error,
                )
        return IsaacSuctionGripperHandle(self, name, attrs, arm, parent_prim, cup_path)

    def _create_native_suction(
        self,
        name: str,
        attrs: dict[str, Any],
        arm: "IsaacArmHandle",
        parent_prim: str,
        cup_path: str,
        params: dict[str, Any],
    ) -> "IsaacNativeSuctionGripperHandle":
        """Author a SurfaceGripper prim and one attachment-point joint at the
        cup tip, and wrap them in a GripperView. Raises (and removes what it
        authored) when the extension, the schema or the view is unavailable."""
        GripperView, robot_schema = _load_surface_gripper()
        from pxr import Gf, Sdf, UsdPhysics

        from .spatial import quat_from_euler_deg, quat_rotate

        stage = self._isaac.get_prim_at_path(parent_prim).GetStage()
        gripper_path = f"{cup_path}/SurfaceGripper"
        joint_path = f"{cup_path}/AttachmentPoint"
        try:
            # body0 is the arm link; body1 is left empty, the gripper fills it
            # with the part it finds and clears it on open
            local = quat_from_euler_deg(*params["local_orientation_rpy_deg"])
            x, y, z = params["local_position"]
            tip = quat_rotate(local, (0.0, 0.0, params["cup_height_m"]))
            joint = UsdPhysics.Joint.Define(stage, joint_path)
            robot_schema.ApplyAttachmentPointAPI(joint.GetPrim())
            joint.GetPrim().GetAttribute(robot_schema.Attributes.FORWARD_AXIS.name).Set(
                UsdPhysics.Tokens.z
            )
            joint.GetPrim().GetAttribute(
                robot_schema.Attributes.CLEARANCE_OFFSET.name
            ).Set(0.0)
            joint.CreateBody0Rel().SetTargets([Sdf.Path(parent_prim)])
            joint.CreateLocalPos0Attr(Gf.Vec3f(x + tip[0], y + tip[1], z + tip[2]))
            joint.CreateLocalRot0Attr(Gf.Quatf(local[0], Gf.Vec3f(*local[1:])))
            joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
            joint.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
            for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
                limit = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
                limit.CreateLowAttr(1.0)  # low > high locks the axis: a rigid hold
                limit.CreateHighAttr(-1.0)
            joint.CreateExcludeFromArticulationAttr(True)
            robot_schema.CreateSurfaceGripper(stage, gripper_path)
            stage.GetPrimAtPath(gripper_path).GetRelationship(
                robot_schema.Relations.ATTACHMENT_POINTS.name
            ).SetTargets([Sdf.Path(joint_path)])
            # The extension registers SurfaceGripper prims when the simulation
            # starts; one authored while playing reads "Gripper not found"
            # (seen on Isaac 5.0) until a reset re-plays the stage.
            self._reset_world()
            view = _new_gripper_view(GripperView, gripper_path)
            handle = IsaacNativeSuctionGripperHandle(
                self, name, attrs, arm, parent_prim, cup_path, view
            )
            # the view only exists after the reset above, so its properties are
            # pushed here; a failure still removes the authored prims
            handle._push_properties()
        except Exception:
            for path in (gripper_path, joint_path):
                if stage.GetPrimAtPath(path).IsValid():
                    stage.RemovePrim(path)
            raise
        return handle

    def create_force_torque(self, name: str, attrs: dict[str, Any]) -> "ForceTorqueHandle":
        """A wrist wrench sensor on an already-created arm. Not cached: a
        reconfigure restarts the sensor, dropping its tare and filter state."""
        from .force_torque import (
            ForceTorqueSpec,
            isaac_source,
            mock_source,
        )

        self._require_booted()
        spec = ForceTorqueSpec.from_attrs(attrs)
        entry = self._handles.get(spec.arm)
        if entry is None or not isinstance(entry[1], ArmHandle):
            raise ValueError(
                f"force_torque {name!r}: arm {spec.arm!r} is not attached to the sim"
            )
        if not self.mock:
            arm = entry[1]
            if not isinstance(arm, IsaacArmHandle):
                raise ValueError(
                    f"force_torque {name!r}: arm {spec.arm!r} is not an Isaac arm"
                )
            if arm._ee is None:
                raise ValueError(
                    f"force_torque {name!r}: set end_effector_prim on arm "
                    f"{spec.arm!r}; the sensor frame is the arm's end-effector frame"
                )
        previous = self._handles.get(name)
        if previous is not None and isinstance(previous[1], ForceTorqueHandle):
            previous[1].close()  # a reconfigure: stop the old sampler first
        source = mock_source(self, spec) if self.mock else isaac_source(self, spec)
        handle = ForceTorqueHandle(self, spec, source, f"force_torque_{name}")
        if not self.mock:
            self.run(handle.attach)
        self._handles[name] = (dict(attrs), handle)
        return handle

    def _create_joint_gripper_isaac(
        self, name: str, arm: "ArmHandle", meta: dict[str, Any]
    ) -> "IsaacGripperHandle":
        """Drive finger joints that are already part of the arm's articulation."""
        if not isinstance(arm, IsaacArmHandle):
            raise ValueError(f"gripper {name!r}: configured arm is not an Isaac arm")
        names = list(arm._art.dof_names)
        joints = [meta["drive_joint"], *meta["coupled_drive_joints"]]
        missing = [joint for joint in joints if joint not in names]
        if missing:
            raise ValueError(
                f"gripper {name!r}: joints {missing} not found in articulation DOFs: {names}"
            )
        handle = IsaacGripperHandle(
            self,
            arm._art,
            meta["drive_joint"],
            meta["open_position"],
            meta["closed_position"],
            meta["holding_tolerance"],
            position_unit=meta["position_unit"],
            coupled_drive_joints=meta["coupled_drive_joints"],
            drive_coupled=True,
            drive_stiffness=meta["drive_stiffness"],
            drive_damping=meta["drive_damping"],
        )
        handle._stage_arm = arm
        return handle

    def _create_integrated_gripper_isaac(
        self,
        name: str,
        attrs: dict[str, Any],
        arm: "ArmHandle",
        meta: dict[str, Any],
    ) -> "IsaacGripperHandle":
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade

        if not isinstance(arm, IsaacArmHandle):
            raise ValueError(f"gripper {name!r}: configured arm is not an Isaac arm")
        layout_name = str(attrs.get("jaw_layout", "wide"))
        try:
            layout_signs = LITE6_JAW_LAYOUTS[layout_name]
        except KeyError:
            raise ValueError(
                f"gripper {name!r}: unknown Lite6 jaw_layout {layout_name!r}; "
                f"known: {sorted(LITE6_JAW_LAYOUTS)}"
            ) from None
        self._require_prim(f"{arm._prim_path}/gripper/uflite_gripper_link")
        gripper_root = self._isaac.get_prim_at_path(f"{arm._prim_path}/gripper")
        finger_material = self._isaac.PhysicsMaterial(
            prim_path=f"/World/Physics_Materials/{_prim_name(name)}_fingers",
            static_friction=float(attrs.get("static_friction", 2.0)),
            dynamic_friction=float(attrs.get("dynamic_friction", 2.0)),
            restitution=0.0,
        )
        stage = gripper_root.GetStage()
        collider_specs = (
            (
                "base",
                (0.0, 0.0078000005, 0.0034),
                (0.010000002, 0.0078000005, 0.0034),
            ),
            (
                "outer_tip",
                (0.0, 0.0134000005, 0.012050001),
                (0.010000002, 0.0022000005, 0.014750002),
            ),
        )
        mimic_joint = stage.GetPrimAtPath(
            f"{arm._prim_path}/gripper/joints/finger_joint2"
        )
        for attribute_name, value in (
            (
                "physxMimicJoint:rotY:naturalFrequency",
                LITE6_MIMIC_NATURAL_FREQUENCY,
            ),
            ("physxMimicJoint:rotY:dampingRatio", LITE6_MIMIC_DAMPING_RATIO),
        ):
            attribute = mimic_joint.GetAttribute(attribute_name)
            if not attribute:
                raise ValueError(
                    f"gripper {name!r}: mimic joint is missing {attribute_name!r}"
                )
            attribute.Set(value)

        for finger_index, natural_y_sign in ((1, 1.0), (2, -1.0)):
            y_sign = layout_signs[finger_index - 1]
            reversed_bracket = y_sign != natural_y_sign
            mount_offset_y = (
                -y_sign * LITE6_JAW_BASE_WIDTH_M if reversed_bracket else 0.0
            )
            finger_path = f"{arm._prim_path}/gripper/uflite_finger{finger_index}"
            visuals_path = f"{finger_path}/visuals"
            self._require_prim(visuals_path)
            visuals = UsdGeom.Xformable(self._isaac.get_prim_at_path(visuals_path))
            translate_op = _get_or_add_xform_op(
                visuals, UsdGeom.XformOp.TypeTranslate, visuals.AddTranslateOp
            )
            rotate_op = _get_or_add_xform_op(
                visuals, UsdGeom.XformOp.TypeRotateZ, visuals.AddRotateZOp
            )
            translate_op.Set(Gf.Vec3d(0.0, mount_offset_y, 0.0))
            rotate_op.Set(180.0 if reversed_bracket else 0.0)
            visuals.SetXformOpOrder([translate_op, rotate_op])
            authored_collision_path = f"{finger_path}/collisions"
            self._require_prim(authored_collision_path)
            authored_collision = self._isaac.get_prim_at_path(authored_collision_path)
            authored_collision_api = UsdPhysics.CollisionAPI(authored_collision)
            authored_collision_api.CreateCollisionEnabledAttr(False)

            for collider_name, center, half_extents in collider_specs:
                proxy = UsdGeom.Cube.Define(
                    stage, f"{finger_path}/viam_collision/{collider_name}"
                )
                proxy.CreateSizeAttr(1.0)
                _get_or_add_xform_op(
                    proxy, UsdGeom.XformOp.TypeTranslate, proxy.AddTranslateOp
                ).Set(
                    Gf.Vec3d(center[0], mount_offset_y + y_sign * center[1], center[2])
                )
                _get_or_add_xform_op(
                    proxy, UsdGeom.XformOp.TypeScale, proxy.AddScaleOp
                ).Set(Gf.Vec3d(*half_extents))
                proxy.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                collision_prim = proxy.GetPrim()
                UsdPhysics.CollisionAPI.Apply(collision_prim)
                physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(collision_prim)
                physx_collision.CreateRestOffsetAttr(GRASP_REST_OFFSET_M)
                physx_collision.CreateContactOffsetAttr(GRASP_CONTACT_OFFSET_M)
                UsdShade.MaterialBindingAPI.Apply(collision_prim).Bind(
                    finger_material.material,
                    bindingStrength=UsdShade.Tokens.strongerThanDescendants,
                    materialPurpose="physics",
                )
        dynamic_prop_paths = [
            f"/World/{prop_name}"
            for prop_name, spec in self._prop_specs.items()
            if not spec.get("fixed")
        ]
        contact_view = None
        if dynamic_prop_paths:
            contact_view = self._isaac.RigidContactView(
                prim_paths_expr=[
                    f"{arm._prim_path}/gripper/uflite_finger1/viam_collision/outer_tip",
                    f"{arm._prim_path}/gripper/uflite_finger2/viam_collision/outer_tip",
                ],
                filter_paths_expr=[dynamic_prop_paths, dynamic_prop_paths],
                name=f"{_prim_name(name)}_contacts",
            )
        # Editing collision prims invalidates Isaac's live tensor view. Rebuild
        # it before reading DOF names or limits from the articulation wrapper.
        self._reset_world_for_spawn("gripper contact-prim edit")
        if contact_view is not None:
            contact_view.initialize()
        articulation = arm._art
        drive_joint = str(meta["drive_joint"])
        names = list(articulation.dof_names)
        if drive_joint not in names:
            raise ValueError(
                f"gripper drive joint {drive_joint!r} not found in articulation DOFs: {names}"
            )
        drive_index = names.index(drive_joint)
        lower, upper = _dof_limit_pair(articulation, drive_index)
        bounds = {"lower": lower, "upper": upper}
        open_position = bounds[str(meta["open_limit"])]
        closed_position = bounds[str(meta["closed_limit"])]
        if not all(math.isfinite(value) for value in (open_position, closed_position)):
            raise ValueError(
                f"gripper {name!r}: jaw limits are not finite: {lower}..{upper}"
            )

        return IsaacGripperHandle(
            self,
            articulation,
            drive_joint,
            open_position,
            closed_position,
            float(attrs.get("holding_tolerance_m", meta["holding_tolerance"])),
            position_unit=str(meta["position_unit"]),
            minimum_grasp_closure=float(meta.get("minimum_grasp_closure", 0.0)),
            binary=True,
            coupled_drive_joints=meta.get("coupled_drive_joints", ()),
            drive_stiffness=float(meta.get("drive_stiffness", GRIPPER_DRIVE_STIFFNESS)),
            drive_damping=float(meta.get("drive_damping", GRIPPER_DRIVE_DAMPING)),
            contact_view=contact_view,
            contact_dt=float(
                self.cfg.physics_dt if self.cfg is not None else 1.0 / 60.0
            ),
        )

    def _create_gripper_isaac(
        self,
        name: str,
        attrs: dict[str, Any],
        arm_attrs: dict[str, Any],
        arm: "ArmHandle",
    ) -> "IsaacGripperHandle":
        from pxr import Gf, PhysxSchema, Sdf, Usd, UsdPhysics

        from .spatial import quat_from_euler_deg, to_vec3

        if not isinstance(arm, IsaacArmHandle):
            raise ValueError(f"gripper {name!r}: configured arm is not an Isaac arm")

        usd, meta = self._resolve_usd(attrs)
        if usd is None:
            raise ValueError(f"gripper {name!r}: no USD asset resolved")
        try:
            from pxr import UsdUtils
        except ImportError:
            UsdUtils = None
        usd, preparation = self._prepared_asset_layer(Sdf, UsdUtils, usd)
        LOGGER.info("gripper %r asset preparation: %s", name, preparation)

        gripper_prim_path = f"{arm._prim_path}/Gripper"
        existing = self._isaac.get_prim_at_path(gripper_prim_path)
        respawn = existing is not None and bool(existing.IsValid())
        self._isaac.add_reference_to_stage(usd_path=usd, prim_path=gripper_prim_path)
        gripper_root = self._isaac.get_prim_at_path(gripper_prim_path)
        if gripper_root is None or not gripper_root.IsValid():
            raise ValueError(
                f"gripper {name!r}: {usd} did not compose at {gripper_prim_path}"
            )

        composition = _describe_composition(Usd, Sdf, gripper_root, usd)
        if not composition["children"] and composition["layer_root_prims"]:
            if not composition["layer_default_prim"]:
                root_path = composition["layer_root_prims"][0]
                refs = gripper_root.GetReferences()
                refs.ClearReferences()
                refs.AddReference(Sdf.Reference(usd, Sdf.Path(root_path)))
                composition = _describe_composition(Usd, Sdf, gripper_root, usd)
        if not composition["children"]:
            raise ValueError(
                f"gripper {name!r}: asset composed no children at {gripper_prim_path}; "
                f"details: {composition}"
            )

        if not respawn:  # a respawn's fingers are already in the articulation
            taken = set(arm._art.dof_names)
            clash = sorted(
                n for n in _asset_dof_joint_names(Usd, UsdPhysics, gripper_root) if n in taken
            )
            if clash:
                gripper_root.GetStage().RemovePrim(gripper_prim_path)
                raise ValueError(
                    f"gripper {name!r}: finger joints {clash} already exist in the "
                    "arm's articulation (a second gripper of the same asset?); joint "
                    "names must be unique per articulation"
                )

        removed = _remove_articulation_roots(Usd, UsdPhysics, PhysxSchema, gripper_root)
        LOGGER.info("gripper %r removed nested articulation roots: %s", name, removed)

        base_link = next(
            (
                prim
                for prim in _prim_range(Usd, gripper_root)
                if prim.GetName() == "base_link"
            ),
            None,
        )
        if base_link is None:
            raise ValueError(f"gripper {name!r}: base_link not found in {usd}")

        parent_prim = attrs.get("parent_prim") or f"{arm._prim_path}/wrist_3_link"
        try:
            self._require_prim(str(parent_prim))
        except ValueError as exc:
            raise ValueError(
                f"gripper {name!r}: {exc} (arm prim {arm._prim_path}; "
                f"parent_prim attribute {attrs.get('parent_prim')!r})"
            ) from exc
        local_position = to_vec3(attrs.get("local_position"))
        r, p, y = to_vec3(attrs.get("local_orientation_rpy_deg"))
        local_quat = quat_from_euler_deg(r, p, y)
        fixed_joint = UsdPhysics.FixedJoint.Define(
            gripper_root.GetStage(), f"{gripper_prim_path}/WristFixedJoint"
        )
        fixed_joint.CreateBody0Rel().SetTargets([Sdf.Path(str(parent_prim))])
        fixed_joint.CreateBody1Rel().SetTargets([Sdf.Path(str(base_link.GetPath()))])
        fixed_joint.CreateLocalPos0Attr(Gf.Vec3f(*local_position))
        fixed_joint.CreateLocalRot0Attr(
            Gf.Quatf(local_quat[0], Gf.Vec3f(*local_quat[1:]))
        )
        fixed_joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        fixed_joint.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))

        pads = _pad_collision_status(Usd, UsdPhysics, gripper_root)
        if not any(in_subtree for _path, _self, in_subtree in pads):
            raise ValueError(
                f"gripper {name!r}: Robotiq fingertip collision geometry did not "
                f"compose; pads seen: {pads}; preparation: {preparation}"
            )

        # The wrapper was initialized before the gripper DOFs existed. Isaac's
        # reset reuses its cached six-DOF defaults unless the view is invalidated.
        articulation_view = arm._art._articulation_view
        articulation_view._is_initialized = False
        articulation_view._physics_view = None
        articulation_view._default_joints_state = None
        self._reset_world_for_spawn("gripper DOF attach")
        articulation = arm._art

        drive_joint = str(meta.get("drive_joint", "finger_joint"))
        names = list(articulation.dof_names)
        if drive_joint not in names:
            raise ValueError(
                f"gripper drive joint {drive_joint!r} not found in articulation DOFs: {names}"
            )
        drive_index = names.index(drive_joint)
        open_deg = float(attrs.get("open_deg", meta.get("open_deg", 0.0)))
        closed_deg = float(attrs.get("closed_deg", meta.get("closed_deg", 45.0)))
        try:
            lower, upper = _dof_limit_pair(articulation, drive_index)
            if "open_deg" not in attrs and math.isfinite(lower):
                open_deg = math.degrees(lower)
            if "closed_deg" not in attrs and math.isfinite(upper):
                closed_deg = math.degrees(upper)
        except Exception:
            LOGGER.warning("gripper %r: could not read authored jaw limits", name)
        if closed_deg <= open_deg:
            raise ValueError(
                f"gripper {name!r}: closed_deg must exceed open_deg, got "
                f"{open_deg}..{closed_deg}"
            )
        return IsaacGripperHandle(
            self,
            articulation,
            drive_joint,
            math.radians(open_deg),
            math.radians(closed_deg),
            math.radians(float(attrs.get("holding_tolerance_deg", 2.0))),
            binary=str(meta.get("gripper_mode", "position")) == "binary",
        )

    def _prepared_asset_layer(
        self, sdf: Any, usd_utils: Any, usd: str
    ) -> tuple[str, dict[str, Any]]:
        report: dict[str, Any] = {
            "source": usd,
            "applied": [],
            "missing": [],
            "anchored": [],
        }
        if usd_utils is None:
            report["reason"] = "pxr.UsdUtils unavailable"
            return usd, report
        prepared = self._prepare_layer(
            sdf, usd_utils, usd, report, {}, ASSET_PREPARE_MAX_DEPTH
        )
        report.setdefault(
            "reason",
            "unchanged" if prepared == usd else "prepared",
        )
        return prepared, report

    def _prepare_layer(
        self,
        sdf: Any,
        usd_utils: Any,
        usd: str,
        report: dict[str, Any],
        prepared_by_source: dict[str, str],
        depth_left: int,
    ) -> str:
        if usd in prepared_by_source:
            return prepared_by_source[usd]
        prepared_by_source[usd] = usd
        stem = usd.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        digest = hashlib.sha1(usd.encode()).hexdigest()[:12]
        local = asset_cache_dir() / f"{stem}-{digest}-v{ASSET_LAYER_CACHE_VERSION}.usd"
        if local.exists():
            report["reason"] = "cached"
            prepared_by_source[usd] = str(local)
            return str(local)
        layer = sdf.Layer.FindOrOpen(usd)
        if layer is None:
            report.setdefault("unopened", []).append(usd)
            return usd
        dependencies_of = (
            getattr(layer, "GetCompositionAssetDependencies", None)
            or layer.GetExternalReferences
        )
        dependencies = [str(path) for path in dependencies_of()]
        child_copies: dict[str, str] = {}
        if depth_left > 0:
            for dependency in dependencies:
                if UNRESOLVABLE_ASSET_HOST in dependency or not _is_layer_path(
                    dependency
                ):
                    continue
                absolute = _anchor_asset_path(dependency, usd)
                prepared_child = self._prepare_layer(
                    sdf,
                    usd_utils,
                    absolute,
                    report,
                    prepared_by_source,
                    depth_left - 1,
                )
                if prepared_child != absolute:
                    child_copies[dependency] = prepared_child
        if not child_copies and not any(
            UNRESOLVABLE_ASSET_HOST in dependency for dependency in dependencies
        ):
            return usd
        assets_root = self._isaac.get_assets_root_path()
        if not assets_root:
            report["reason"] = "no assets root"
            return usd
        copy = sdf.Layer.CreateAnonymous(f"{stem}-prepared.usd")
        copy.TransferContent(layer)

        def rewrite(path: Any) -> str:
            raw = str(path)
            if raw in child_copies:
                report.setdefault("relinked", []).append((raw, child_copies[raw]))
                return child_copies[raw]
            return _prepared_asset_path(raw, usd, assets_root, self._usd_exists, report)

        usd_utils.ModifyAssetPaths(copy, rewrite)
        local.parent.mkdir(parents=True, exist_ok=True)
        if not copy.Export(str(local)):
            report["reason"] = f"could not write {local}"
            return usd
        report["reason"] = "prepared"
        prepared_by_source[usd] = str(local)
        return str(local)

    def create_camera(self, name: str, attrs: dict[str, Any]) -> "CameraHandle":
        self._require_booted()
        existing = self._handles.get(name)
        if existing is not None:
            old_attrs, handle = existing
            changed = self._spawn_changes(old_attrs, attrs)
            if not changed:
                return handle
            restart_required = changed - self._CAMERA_MUTABLE_KEYS
            world_orientation_keys = {
                "target",
                "orientation_wxyz",
                "orientation_rpy_deg",
            }
            removed_orientation = {
                key
                for key in world_orientation_keys
                if key in old_attrs and key not in attrs
            }
            if (
                not attrs.get("parent_prim")
                and removed_orientation
                and not any(
                    attrs.get(key) is not None for key in world_orientation_keys
                )
            ):
                restart_required.update(removed_orientation)
            if (
                "position" in old_attrs
                and "position" not in attrs
                and not attrs.get("parent_prim")
                and not any(
                    attrs.get(key) is not None for key in world_orientation_keys
                )
            ):
                restart_required.add("position")
            if (
                attrs.get("prim_path")
                and "fov_deg" in old_attrs
                and "fov_deg" not in attrs
            ):
                restart_required.add("fov_deg")
            if restart_required:
                raise _restart_required("camera", name, restart_required)
            if not isinstance(handle, CameraHandle):
                raise TypeError(f"cached resource {name!r} is not a camera")

            def apply_update() -> None:
                if self._episode_id is not None:
                    raise RuntimeError(
                        f"camera {name!r} cannot be reconfigured during episode capture"
                    )
                handle.reconfigure(attrs)

            self.run(apply_update, timeout=120.0)
            self._handles[name] = (dict(attrs), handle)
            return handle
        if self.mock:
            factory = lambda: MockCameraHandle(name, attrs)
        else:
            factory = lambda: self.run(
                lambda: self._create_camera_isaac(name, attrs), timeout=120.0
            )
        return self._cached_handle("camera", name, attrs, factory)

    def _create_camera_isaac(
        self, name: str, attrs: dict[str, Any]
    ) -> "IsaacCameraHandle":
        from .spatial import to_vec3

        parent = attrs.get("parent_prim")
        if parent:
            self._require_prim(parent)
            prim_path = f"{parent.rstrip('/')}/{_prim_name(name)}"
        else:
            prim_path = attrs.get("prim_path") or f"/World/{_prim_name(name)}"
        width = int(attrs.get("width", 640))
        height = int(attrs.get("height", 480))

        kwargs: dict[str, Any] = dict(
            prim_path=prim_path,
            name=name,
            resolution=(width, height),
        )
        if attrs.get("position") is not None:
            kwargs["position"] = list(to_vec3(attrs.get("position")))

        cam = self._isaac.Camera(**kwargs)
        cam.initialize()
        if attrs.get("depth"):
            cam.add_distance_to_image_plane_to_frame()
        _apply_camera_configuration(cam, attrs)
        return IsaacCameraHandle(self, cam)

    _LIDAR_MUTABLE_KEYS = frozenset(
        {"position", "orientation_wxyz", "local_position", "local_orientation_wxyz", "rate_hz"}
    )

    def create_lidar(self, name: str, attrs: dict[str, Any]) -> "LidarHandle":
        from .lidar import MockLidarHandle, effective_rate

        self._require_booted()
        existing = self._handles.get(name)
        if existing is not None:
            old_attrs, handle = existing
            changed = {
                key
                for key in set(old_attrs) | set(attrs)
                if key not in self._RUNTIME_KEYS and old_attrs.get(key) != attrs.get(key)
            }
            if not changed:
                return handle
            restart_required = changed - self._LIDAR_MUTABLE_KEYS
            if restart_required:
                raise ValueError(
                    f"lidar {name!r} requires a module restart to change: "
                    + ", ".join(sorted(restart_required))
                )
            effective_rate(attrs)  # fail before touching the sim
            # no episode-capture guard (unlike cameras): lidars aren't captured
            self.run(lambda: handle.reconfigure(attrs), timeout=120.0)
            self._handles[name] = (dict(attrs), handle)
            return handle
        rate = effective_rate(attrs)
        render_hz = 1.0 / self.cfg.resolved_rendering_dt() if self.cfg else None
        if render_hz and rate > render_hz + 1e-6:
            # scans are read once per rendered frame
            LOGGER.warning(
                "lidar %s: rate_hz %g exceeds the world's render rate %g Hz "
                "(1 / rendering_dt); scans arrive at %g Hz",
                name, rate, render_hz, render_hz,
            )
        if self.mock:
            handle = MockLidarHandle(self, attrs)
        else:
            handle = self.run(lambda: self._create_lidar_isaac(name, attrs), timeout=120.0)
        self._handles[name] = (dict(attrs), handle)
        return handle

    def _create_lidar_isaac(self, name: str, attrs: dict[str, Any]) -> "LidarHandle":
        from .lidar import IsaacLidarHandle

        parent = attrs.get("parent_prim")
        if parent:
            self._require_prim(parent)
            prim_path = f"{parent.rstrip('/')}/{_prim_name(name)}"
        else:
            prim_path = f"/World/{_prim_name(name)}"
        handle = IsaacLidarHandle(self, name, prim_path, attrs)
        self._render_callbacks[f"lidar:{name}"] = lambda: handle.poll(
            float(self.world.current_time)
        )
        return handle

    def remove_lidar(self, name: str) -> None:
        """Tear down a closed lidar so a rename or re-add with new settings
        builds a fresh sensor instead of being refused."""
        entry = self._handles.pop(name, None)
        self._attached.pop(name, None)
        if entry is None or self.mock:
            return

        def _close() -> None:
            self._render_callbacks.pop(f"lidar:{name}", None)
            entry[1].close()

        self.run(_close, timeout=60.0)

    # ------------------------------------------------------------------
    # spawner
    # ------------------------------------------------------------------

    def _add_step_callback(self, key: str, fn: Callable[[float], None]) -> None:
        """A per-physics-step callback (Isaac refuses a duplicate name)."""
        if self.mock:
            self._step_callbacks[key] = fn
        else:
            self.world.add_physics_callback(key, fn)

    def _remove_step_callback(self, key: str) -> None:
        if self.mock:
            self._step_callbacks.pop(key, None)
        elif self.world.physics_callback_exists(key):
            self.world.remove_physics_callback(key)

    def stream_joint_and_gripper(
        self,
        arm_name: str,
        gripper_name: str,
        actions: Any,
        cancelled: threading.Event,
        timeout: float = 8.0,
    ) -> list[dict[str, Any]]:
        """Apply measured-relative joint deltas or absolute joint positions and jaw targets at 15 Hz."""
        if not isinstance(actions, (list, tuple)) or not 1 <= len(actions) <= 15:
            raise ValueError("expected one to fifteen actions")
        parsed = []
        for action in actions:
            if not isinstance(action, Mapping):
                raise ValueError("each action must be an object")
            delta = action.get("joint_deltas")
            positions = action.get("joint_positions")
            percent = action.get("percent_open")
            if (delta is None) == (positions is None):
                raise ValueError("each action must specify exactly one of joint_deltas or joint_positions")
            values = positions if positions is not None else delta
            label = "joint_positions" if positions is not None else "joint_deltas"
            if not isinstance(values, (list, tuple)) or not values or not all(
                type(v) in (int, float) and math.isfinite(v) for v in values
            ):
                raise ValueError(f"{label} must contain finite numbers")
            if type(percent) not in (int, float) or not 0 <= percent <= 1:
                raise ValueError("percent_open must be in [0, 1]")
            parsed.append((positions is not None, tuple(values), float(percent)))

        self._require_booted()
        key = "joint_and_gripper_stream"
        finished: Future[list[dict[str, Any]]] = Future()
        installed = False
        deadline = time.monotonic() + timeout

        def start() -> None:
            nonlocal installed
            if cancelled.is_set() or time.monotonic() >= deadline:
                raise TimeoutError("joint and gripper stream expired before startup")
            if self._joint_and_gripper_stream_active:
                raise RuntimeError("a joint and gripper stream is already active")
            if not self.is_playing():
                raise RuntimeError("the simulator must be playing")
            arm = self._handles.get(arm_name, ({}, None))[1]
            jaw = self._handles.get(gripper_name, ({}, None))[1]
            if not isinstance(arm, ArmHandle) or not isinstance(jaw, (IsaacGripperHandle, MockGripperHandle)):
                raise ValueError("expected a simulated arm and position gripper")
            if any(len(values) != len(arm.joint_names()) for _, values, _ in parsed):
                raise ValueError("joint action length must match the arm joint count")
            opened, closed = jaw.jaw_limits()
            if opened == closed:
                raise ValueError("gripper has no position range")
            epoch = self._reset_epoch
            ticks: list[dict[str, Any]] = []
            first_step = None
            due = 0.0

            def tick(_dt: float) -> None:
                nonlocal first_step, due
                if cancelled.is_set() or finished.done() or time.monotonic() >= deadline:
                    return
                try:
                    if (self._reset_epoch != epoch
                            or self._handles.get(arm_name, ({}, None))[1] is not arm
                            or self._handles.get(gripper_name, ({}, None))[1] is not jaw):
                        raise RuntimeError("simulation reset or stream resources changed")
                    trajectory = getattr(arm, "_trajectory_future", None)
                    if trajectory is not None and not trajectory.done():
                        raise RuntimeError("arm is executing a separate trajectory")
                    now = self.sim_time_s()
                    if first_step is None:
                        first_step = now
                    elapsed = now - first_step
                    if elapsed + 1e-7 < due:
                        return
                    measured = arm.get_joint_positions()
                    if ticks:
                        ticks[-1].update(
                            measured_joint_positions=measured,
                            measured_percent_open=min(1.0, max(0.0, (jaw.get_jaw() - closed) / (opened - closed))),
                        )
                    if len(ticks) == len(parsed):
                        finished.set_result(ticks)
                        return
                    is_abs, values, percent = parsed[len(ticks)]
                    target = list(values) if is_abs else [q + dq for q, dq in zip(measured, values, strict=True)]
                    arm.set_joint_targets(target)
                    jaw.set_jaw(closed + percent * (opened - closed))
                    ticks.append(dict(
                        sim_time_s=now, wall_time_s=time.monotonic(),
                        joint_targets=target, target_percent_open=percent,
                    ))
                    due = max(due + 1 / 15, elapsed)
                except Exception as exc:
                    finished.set_exception(exc)

            self._add_step_callback(key, tick)
            installed = True
            self._joint_and_gripper_stream_active = True

        def cleanup() -> None:
            if installed:
                try:
                    self._remove_step_callback(key)
                finally:
                    self._joint_and_gripper_stream_active = False

        try:
            self.run(start, timeout)
            return finished.result(timeout=max(0.0, deadline - time.monotonic()))
        finally:
            cancelled.set()
            self.run(cleanup, 2.0)

    def create_spawner(self, name: str, attrs: dict[str, Any]) -> "SpawnerHandle":
        """Build (or rebuild) a parcel spawner. A rebuild returns the old
        spawner's parcels to the pool and reuses its authored prims."""
        from .spawner import SimSpawnerBackend, Spawner, SpawnerHandle, parse_config, pool_names

        self._require_booted()
        config = parse_config(name, attrs)
        names = pool_names(name, config.pool_size, _prim_name)

        def build() -> SpawnerHandle:
            clash = self._handles.get(name)
            if clash is not None and not hasattr(clash[1], "core"):
                raise TypeError(f"cached resource {name!r} is not a spawner")
            have = self._spawner_pools.get(name, 0)
            shelf = _prim_name(f"{name}_shelf")
            fresh = names[have:] + ([shelf] if have == 0 else [])
            taken = [n for n in fresh if n in self._prop_specs]
            if taken:
                raise ValueError(f"spawner {name}: prop {taken[0]!r} already exists")
            # only now is the rebuild certain to go ahead: a failed one above
            # leaves the old spawner running. A handle of another kind under
            # this name was refused above.
            entry = self._handles.get(name)
            if entry is not None and hasattr(entry[1], "core"):
                self._handles.pop(name, None)
                entry[1].close()
            slots = max(have, config.pool_size)
            all_names = pool_names(name, slots, _prim_name)
            lane = self._spawner_lanes.setdefault(name, len(self._spawner_lanes))
            seed = self._spawner_seeds.setdefault(name, random.SystemRandom().randrange(2**32))
            cfg = self.cfg
            # the default ground plane is a collision half-space to park on;
            # any other world gets a shelf
            ground = bool(
                cfg is not None and cfg.isaac_default_environment
                and cfg.water is None and not cfg.usd_stage
            )
            widest = 0.0  # leftover prims of a larger pool keep their old size
            for orphan in all_names[config.pool_size:]:
                scale = self._prop_specs.get(orphan, {}).get("scale")
                if isinstance(scale, (list, tuple)):
                    widest = max(widest, *scale)
            backend = SimSpawnerBackend(self, all_names, shelf)
            # authoring (creation, or edits to reused prims) is the only time a
            # spawner touches physics-relevant USD; the reset after it rebuilds
            # Isaac's physics views, which any such edit invalidates
            core = Spawner(
                config, backend, names, shelf_slots=slots, lane=lane, ground=ground,
                seed=seed, min_edge=widest, in_reset=lambda: self._in_reset,
            )
            self._spawner_pools[name] = max(have, config.pool_size)
            if backend.dirty and not self.mock:
                # live parcels of other spawners ride it out through their
                # world-reset hooks
                self._reset_world()
            key = f"{name}_spawner"
            handle = SpawnerHandle(
                core, self.run, on_close=lambda: self._remove_step_callback(key)
            )
            self._add_step_callback(key, handle.on_step)
            self._handles[name] = (dict(attrs), handle)
            return handle

        return self.run(build, timeout=120.0)

    def remove_spawner(self, name: str) -> None:
        """Forget a closed spawner and return its parcels to the pool (its
        prims stay authored for the next spawner of this name)."""
        entry = self._handles.get(name)
        if entry is not None and hasattr(entry[1], "core"):
            self._handles.pop(name, None)
            entry[1].close()

    def _require_prim(self, prim_path: str) -> None:
        """Raise a helpful error if prim_path doesn't exist in the stage."""
        get_prim = getattr(self._isaac, "get_prim_at_path", None)
        if get_prim is None:
            return
        prim = get_prim(prim_path)
        if prim is None or not prim.IsValid():
            parent_path = prim_path.rsplit("/", 1)[0] or "/"
            hint = ""
            parent = get_prim(parent_path)
            if parent is not None and parent.IsValid():
                children = [c.GetName() for c in parent.GetChildren()]
                hint = f"; children of {parent_path}: {children}"
            raise ValueError(f"prim not found: {prim_path}{hint}")

    def create_base(self, name: str, attrs: dict[str, Any]) -> "BaseHandle":
        self._require_booted()
        if self.mock:
            factory = lambda: MockBaseHandle(name, attrs)
        else:
            factory = lambda: self._spawn(
                attrs, lambda: self._create_base_isaac(name, attrs)
            )
        return self._cached_handle("base", name, attrs, factory)

    def _restore_shared_base_gains(self) -> None:
        """Give non-wheel joints of base-shared articulations their position gains back."""
        for robot, prim_path, wheels in self._shared_bases:
            # live: a mounted arm adds DOFs after the base spawned
            non_wheel = {n for n in robot.dof_names if n not in wheels}
            gains = _usd_drive_gains(self._isaac.get_prim_at_path(prim_path), non_wheel)
            if not gains:
                continue
            controller = robot.get_articulation_controller()
            kps, kds = controller.get_gains()
            kps, kds = _merge_position_gains(list(robot.dof_names), kps, kds, gains)
            controller.set_gains(kps=kps, kds=kds)

    def _create_base_isaac(self, name: str, attrs: dict[str, Any]) -> "IsaacBaseHandle":
        from .spatial import to_vec3

        if attrs.get("planar_joints"):
            return self._create_planar_base_isaac(name, attrs)
        if "swerve_modules" in attrs:
            return self._create_swerve_base_isaac(name, attrs)
        usd, meta = self._resolve_usd(attrs)
        prim_path = attrs.get("prim_path") or f"/World/{_prim_name(name)}"
        sides = parse_wheel_sides(attrs, meta)
        if sides is None:
            raise ValueError(
                "base needs wheel_joints: [left_joint_name, right_joint_name] or "
                'wheels: {"left": [...], "right": [...]} '
                "(known assets like 'jetbot' and 'jackal' provide defaults)"
            )
        left, right = sides
        wheel_joints = [*left, *right]
        wheeled = parse_wheeled_attrs({**attrs, "forward_axis": attrs.get("forward_axis") or meta.get("forward_axis")})
        wheel_radius, wheel_base = wheeled_defaults(attrs, meta)
        position = to_vec3(attrs.get("position"))

        base_kwargs: dict[str, Any] = dict(
            prim_path=prim_path,
            name=name,
            wheel_dof_names=wheel_joints,
            create_robot=usd is not None,
            usd_path=usd,
            position=list(position),
        )
        if attrs.get("orientation_wxyz") is not None:
            base_kwargs["orientation"] = [float(v) for v in attrs["orientation_wxyz"]]
        robot = self._isaac.WheeledRobot(**base_kwargs)
        self.world.scene.add(robot)
        # an arm attaching later reuses this wrapper instead of re-spawning
        # (which would move the base to the arm's position)
        self._arm_articulations.setdefault(prim_path, robot)
        self._reset_world_for_spawn("wheeled base spawn")
        self._shared_bases.append((robot, prim_path, tuple(wheel_joints)))
        self._restore_shared_base_gains()

        # the chassis link: the attribute (which must exist), else the asset's
        explicit = attrs.get("chassis_link")
        chassis_link = explicit or meta.get("chassis_link", "chassis")
        chassis_path = f"{prim_path}/{chassis_link}"
        have_chassis = False
        try:
            self._require_prim(chassis_path)
            have_chassis = True
        except ValueError:
            if explicit or attrs.get("markers"):
                raise
            LOGGER.info(
                "base %s: no link %s to read the wheels and footprint from; set chassis_link",
                name, chassis_path,
            )
        root = self._isaac.get_prim_at_path(prim_path)
        derived = ""
        if (
            have_chassis
            and (meta.get("derive_wheels") or not meta)
            and not ("wheel_radius" in attrs and "wheel_base" in attrs)
        ):
            # a preset's numbers are the published ones; the stage is what's simulated
            try:
                track, radius = stage_wheels(
                    root, chassis_path, left, right, wheeled["forward_axis"]
                )
                wheel_base = float(attrs.get("wheel_base", track))
                wheel_radius = float(attrs.get("wheel_radius", radius))
                derived = " (read from the stage)"
            except Exception as exc:
                LOGGER.warning(
                    "base %s: wheel radius and track from the stage failed (%s); using %.3f m "
                    "and %.3f m", name, exc, wheel_radius, wheel_base,
                )
        footprint = None
        if have_chassis and wheeled["planning_geometry"] == "box":
            try:
                footprint = stage_footprint(root, chassis_path)
            except Exception as exc:
                LOGGER.warning("base %s: no footprint box from the stage: %s", name, exc)
        LOGGER.info(
            "base %s: wheels left %s right %s, radius %.3f m, track %.3f m%s, footprint %s",
            name, left, right, wheel_radius, wheel_base, derived, footprint,
        )

        controller = self._isaac.DifferentialController(
            name=f"{name}_controller",
            wheel_radius=wheel_radius,
            wheel_base=wheel_base,
        )
        sides = (len(left), len(right))
        closed_loop = wants_closed_loop(wheeled["closed_loop"], sides)
        if closed_loop and not have_chassis:
            if wheeled["closed_loop"]:
                raise ValueError(
                    f"base {name}: closed_loop needs the chassis link's pose; set chassis_link"
                )
            LOGGER.warning(
                "base %s: no chassis link, so MoveStraight and Spin run open loop", name
            )
            closed_loop = False
        handle = IsaacBaseHandle(
            self, robot, controller, wheel_radius, wheel_base, sides,
            # built whenever the link exists, so closed_loop can be turned on live; the
            # chassis is a physics link, and the default reset_xform_properties would
            # rewrite its xform ops while the sim plays
            chassis=(
                self._isaac.SingleXFormPrim(chassis_path, reset_xform_properties=False)
                if have_chassis
                else None
            ),
            forward_axis=wheeled["forward_axis"],
            closed_loop=closed_loop,
        )
        handle.footprint = footprint
        self.world.add_physics_callback(f"{name}_drive", handle._on_physics_step)
        markers = parse_markers(attrs.get("markers"))
        if markers:
            self._add_markers(chassis_path, markers)
        return handle

    def _add_markers(self, parent_path: str, markers: list[dict[str, Any]]) -> None:
        """Visual-only squares (no collision) under a moving link, so they
        ride along with it."""
        from pxr import Gf, Sdf, UsdGeom

        stage = self.world.stage
        for marker in markers:
            path = f"{parent_path}/viam_marker_{_prim_name(marker['name'])}"
            cube = UsdGeom.Cube.Define(stage, Sdf.Path(path))
            cube.GetSizeAttr().Set(1.0)
            xform = UsdGeom.Xformable(cube.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3d(*marker["position"]))
            xform.AddScaleOp().Set(
                Gf.Vec3f(marker["size_m"], marker["size_m"], marker["thickness_m"])
            )
            self._bind_preview_surface(
                path, diffuse_color=marker["color"], roughness=0.6, metallic=0.0
            )

    def _create_planar_base_isaac(
        self, name: str, attrs: dict[str, Any]
    ) -> "PlanarJointBaseHandle":
        """A holonomic base driven through an articulation's x/y/yaw joints (e.g.
        RidgebackFranka's virtual base joints), sharing the articulation an arm
        on the same prim_path already loaded."""
        joints = list(attrs["planar_joints"])
        if len(joints) != 3:
            raise ValueError(f"base {name!r}: planar_joints must be [x, y, yaw] joint names")
        prim_path = attrs.get("prim_path") or f"/World/{_prim_name(name)}"
        art = self._arm_articulations.get(prim_path)
        if art is None:
            raise ValueError(
                f"base {name!r}: planar_joints drives the articulation an arm on "
                f"{prim_path} loads; configure that arm and add it to depends_on"
            )
        names = list(art.dof_names)
        missing = [joint for joint in joints if joint not in names]
        if missing:
            raise ValueError(f"base {name!r}: joints {missing} not in DOFs: {names}")
        handle = PlanarJointBaseHandle(
            self, art, [names.index(j) for j in joints], joints
        )
        self.world.add_physics_callback(f"{name}_drive", handle._on_physics_step)
        return handle

    def _create_swerve_base_isaac(self, name: str, attrs: dict[str, Any]) -> "SwerveBaseHandle":
        """A swerve base rolling on its own wheels: the steer and drive joints of
        the articulation an arm on the same prim_path loaded, floating on the floor."""
        from .swerve import SwerveDrive, parse_swerve_attrs, stage_modules

        try:
            cfg = parse_swerve_attrs(attrs)
        except ValueError as exc:
            raise ValueError(f"base {name!r}: {exc}") from exc
        prim_path = attrs.get("prim_path") or f"/World/{_prim_name(name)}"
        art = self._arm_articulations.get(prim_path)
        if art is None:
            raise ValueError(
                f"base {name!r}: swerve_modules drives the articulation an arm on "
                f"{prim_path} loads; configure that arm and add it to depends_on"
            )
        names = list(art.dof_names)
        pairs = cfg["pairs"]
        missing = [j for pair in pairs for j in pair if j not in names]
        if missing:
            raise ValueError(f"base {name!r}: joints {missing} not in DOFs: {names}")
        chassis_path = f"{prim_path}/{cfg['chassis_link']}"
        self._require_prim(chassis_path)
        root = self._isaac.get_prim_at_path(prim_path)
        modules = stage_modules(root, chassis_path, pairs, cfg["forward_axis"])
        wheels = [d for _, d in pairs]
        damping = float(attrs.get("wheel_drive_damping", SWERVE_WHEEL_DAMPING))
        # ponytail: the reset returns the robot to its spawn pose; fine at boot,
        # a jump if the base is reconfigured mid-session
        _velocity_drives(
            root, art, wheels, damping, lambda: self._reset_world_for_spawn("swerve drive setup")
        )
        drive = SwerveDrive(
            modules,
            max_linear_mps=float(attrs.get("max_linear_mps", 0.5)),
            max_angular_rps=float(attrs.get("max_angular_rps", 2.0)),
        )
        handle = SwerveBaseHandle(
            self,
            art,
            self._isaac.SingleXFormPrim(chassis_path),
            drive,
            [names.index(s) for s, _ in pairs],
            [names.index(d) for d in wheels],
            cfg["wheel_radius_m"],
            cfg["forward_axis"],
            [s for s, _ in pairs],
            wheels,
        )
        for m in modules:
            LOGGER.info(
                "base %s: swerve module %s/%s at (%.3f, %.3f) m, rolls %.0f deg at steer 0",
                name, m.steer, m.drive, *m.position, math.degrees(m.roll0),
            )
        self.world.add_physics_callback(f"{name}_drive", handle._on_physics_step)
        return handle

    # ------------------------------------------------------------------
    # rigid bodies: floating props, thruster motors, movement sensors
    # ------------------------------------------------------------------

    def _mock_body_for_prop(self, prop: dict[str, Any]) -> "BodyHandle":
        name = prop["name"]
        if name in self._bodies:
            return self._bodies[name]
        water_level = self.cfg.water_level_m() if self.cfg is not None else 0.0
        spec = BuoyancySpec.from_prop(prop, water_level)
        pose = self._mock_prop_poses[name]
        handle = MockBodyHandle(
            self,
            name,
            spec,
            float(prop.get("mass", 1.0)),
            pose["position"],
            pose["orientation_wxyz"],
        )
        self._bodies[name] = handle
        self._bodies[f"/World/{name}"] = handle
        return handle

    def _isaac_body_for_prop(self, prop: dict[str, Any], prim_path: str) -> "BodyHandle":
        """Wrap a just-spawned floating prop in a RigidPrim view and drive it
        with the force model (runs on the sim thread before the
        initial world.reset, which initializes the view)."""
        water_level = self.cfg.water_level_m() if self.cfg is not None else 0.0
        spec = BuoyancySpec.from_prop(prop, water_level)
        name = prop["name"]
        handle = self._isaac_body(name, prim_path, spec, initialize=False)
        if spec is not None:
            LOGGER.info(
                "prop %r floats: %.2fx%.2fx%.2f m, %.1f kg, rest draft %.3f m",
                name,
                *spec.size_m,
                spec.mass_kg,
                spec.draft_m,
            )
        return handle

    def _isaac_body(
        self,
        name: str,
        prim_path: str,
        spec: "BuoyancySpec | None",
        initialize: bool,
    ) -> "IsaacBodyHandle":
        existing = self._bodies.get(prim_path)
        if existing is not None:
            return existing  # type: ignore[return-value]
        self._require_prim(prim_path)
        # /World/A/hull and /World/B/hull must not share a scene name or a
        # physics callback, so key both by the whole path
        key = _body_key(prim_path)
        view = self._isaac.RigidPrim(prim_paths_expr=prim_path, name=f"{key}_body")
        self.world.scene.add(view)
        if initialize:
            # created while the sim is already running: no world.reset,
            # which would teleport everything back to its spawn pose
            view.initialize()
        positions, orientations = view.get_world_poses()
        spawn_position = tuple(float(v) for v in positions[0])
        spawn_orientation = tuple(float(v) for v in orientations[0])
        handle = IsaacBodyHandle(self, name, spec, spawn_position, spawn_orientation, view)
        self.world.add_physics_callback(f"{key}_body", handle._on_physics_step)
        self._bodies[name] = handle
        self._bodies[prim_path] = handle
        return handle

    def body(self, attrs: dict[str, Any], for_resource: str) -> "BodyHandle":
        """The rigid body a motor or movement sensor attaches to: a prop by
        name, or (with isaac) any rigid-body prim by path."""
        self._require_booted()
        prop = attrs.get("prop")
        prim_path = attrs.get("prim_path")
        if prop:
            prim_name = _prim_name(str(prop))
            if prim_name not in self._prop_specs:
                raise ValueError(
                    f"{for_resource}: unknown prop {prop!r}; the world has "
                    f"{sorted(self._prop_specs)}"
                )
            spec = self._prop_specs[prim_name]
            if spec.get("fixed"):
                raise ValueError(f"{for_resource}: prop {prop!r} is fixed and cannot move")
            if self.mock:
                return self._mock_body_for_prop(spec)
            existing = self._bodies.get(prim_name)
            if existing is not None:
                return existing
            return self.run(
                lambda: self._isaac_body(prim_name, f"/World/{prim_name}", None, initialize=True),
                timeout=60.0,
            )
        if prim_path:
            existing = self._bodies.get(str(prim_path))
            if existing is not None:
                return existing
            if self.mock:
                raise ValueError(
                    f"{for_resource}: mock mode knows props, not prim paths; set prop"
                )
            return self.run(
                lambda: self._isaac_body(
                    _body_key(str(prim_path)), str(prim_path), None, initialize=True
                ),
                timeout=60.0,
            )
        raise ValueError(f'{for_resource}: set "prop" (a world prop name) or "prim_path"')

    def remove_handle(self, name: str) -> None:
        """Forget a component's handle when viam-server closes it, so a
        renamed or removed resource does not leave a stale entry behind."""
        self._handles.pop(name, None)
        self._attached.pop(name, None)

    def remove_arm(self, name: str) -> None:
        """Forget a closed arm's handle and release any USD it loaded. The
        articulation stays in the stage (and in _arm_articulations) for the next
        arm that names its prim_path."""
        self.remove_handle(name)
        self.__dict__.get("_arm_gain_attrs", {}).pop(name, None)
        for prim_path, owner in list(self._arm_usd_owners.items()):
            if owner == name:
                del self._arm_usd_owners[prim_path]

    def create_motor(self, name: str, attrs: dict[str, Any]) -> "MotorHandle":
        from .spatial import to_vec3

        body = self.body(attrs, f"motor {name}")
        max_thrust = float(attrs.get("max_thrust_n", 20.0))
        reverse_thrust = float(attrs.get("reverse_thrust_n", max_thrust))
        max_rpm = float(attrs.get("max_rpm", 3000.0))
        for label, value in (
            ("max_thrust_n", max_thrust),
            ("reverse_thrust_n", reverse_thrust),
            ("max_rpm", max_rpm),
        ):
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"motor {name}: {label} must be finite and positive")
        position = to_vec3(attrs.get("position"))
        direction = to_vec3(attrs.get("direction"), (1.0, 0.0, 0.0))

        existing = self._handles.get(name)
        if existing is not None:
            old_attrs, handle = existing
            if not isinstance(handle, MotorHandle):
                raise TypeError(f"cached resource {name!r} is not a motor")
            placement = ("prop", "prim_path", "position", "direction")
            if handle.body is not body or any(
                old_attrs.get(key) != attrs.get(key) for key in placement
            ):
                if handle.body is not body:
                    handle.detach()
                # re-registering by name replaces the thruster in place and
                # carries its odometry over
                state = body.register_thruster(name, position, direction)
                handle = MotorHandle(body, state, max_thrust, reverse_thrust, max_rpm)
            else:
                handle.update_limits(max_thrust, reverse_thrust, max_rpm)
            self._handles[name] = (dict(attrs), handle)
            return handle

        state = body.register_thruster(name, position, direction)
        handle = MotorHandle(body, state, max_thrust, reverse_thrust, max_rpm)
        self._handles[name] = (dict(attrs), handle)
        return handle

    def create_movement_sensor(
        self, name: str, attrs: dict[str, Any]
    ) -> "MovementSensorHandle":
        body = self.body(attrs, f"movement_sensor {name}")
        spec = MovementSensorSpec.from_attrs(attrs)
        existing = self._handles.get(name)
        if existing is not None:
            _old_attrs, handle = existing
            if isinstance(handle, MovementSensorHandle) and handle.body is body:
                handle.update_spec(spec)
                self._handles[name] = (dict(attrs), handle)
                return handle
        handle = MovementSensorHandle(body, spec)
        self._handles[name] = (dict(attrs), handle)
        return handle

    # ------------------------------------------------------------------
    # scale
    # ------------------------------------------------------------------

    def create_scale(self, name: str, attrs: dict[str, Any]) -> ScaleHandle:
        """A platform scale: a kinematic box at the frame pose that weighs the
        contact forces from the dynamic props."""
        self._require_booted()
        spec = ScaleSpec.from_attrs(attrs, f"scale {name}")
        prim_name = _prim_name(name)
        centre = self._scale_centre(spec)

        # a reconfigure re-runs this with the old handle still attached: Isaac
        # refuses a second physics callback of the same name, so detach first
        old = self._handles.pop(name, None)
        if old is not None and hasattr(old[1], "close"):
            old[1].close()

        def register() -> None:
            # on the sim thread, which iterates the props for the world state store
            existing = self._prop_specs.get(prim_name)
            if existing is not None and not existing.get("scale_platform"):
                raise ValueError(f"scale {name}: a prop is already named {prim_name!r}")
            # the store publishes props flagged world_state, so the platform
            # shows in the 3D scene as a fixed box at its centre
            self._prop_specs[prim_name] = {
                "name": prim_name,
                "type": "cube",
                "fixed": True,
                "scale_platform": True,
                "world_state": True,
                "color": list(spec.color),
                "collider": {"type": "box", "size": list(spec.size_m)},
                # where the platform lives, so nothing that restores a prop's
                # spawn pose can send it to the origin
                "position": centre,
                "orientation_wxyz": spec.orientation_wxyz,
            }
            self._mock_prop_poses[prim_name] = {
                "position": centre,
                "orientation_wxyz": spec.orientation_wxyz,
            }
            self._obstacle_colliders.pop(prim_name, None)

        self.run(register)
        if self.mock:
            handle: ScaleHandle = MockScaleHandle(name, spec)
        else:
            handle = self.run(lambda: self._create_scale_isaac(name, spec), timeout=120.0)
        self._handles[name] = (dict(attrs), handle)
        return handle

    @staticmethod
    def _scale_centre(spec: ScaleSpec) -> tuple[float, float, float]:
        """World position of the platform's centre: half its height below the
        frame, along the frame's own z axis."""
        down = quat_rotate(spec.orientation_wxyz, (0.0, 0.0, -spec.size_m[2] / 2.0))
        return tuple(p + d for p, d in zip(spec.position, down))  # type: ignore[return-value]

    def _author_scale_platform(self, spec: ScaleSpec, prim_path: str) -> None:
        """Sim thread: (re)author the platform prim. A colour change alone does
        not come through here (the cache key excludes it): it applies on a
        restart."""
        import omni.usd
        from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

        stage = omni.usd.get_context().get_stage()
        cube = UsdGeom.Cube.Define(stage, prim_path)
        cube.CreateSizeAttr(1.0)
        cube.CreateDisplayColorAttr([Gf.Vec3f(*spec.color)])
        xf = UsdGeom.Xformable(cube.GetPrim())
        _get_or_add_xform_op(
            xf, UsdGeom.XformOp.TypeTranslate, xf.AddTranslateOp
        ).Set(Gf.Vec3d(*self._scale_centre(spec)))
        w, x, y, z = spec.orientation_wxyz
        _get_or_add_xform_op(xf, UsdGeom.XformOp.TypeOrient, xf.AddOrientOp).Set(
            Gf.Quatf(w, Gf.Vec3f(x, y, z))
        )
        _get_or_add_xform_op(xf, UsdGeom.XformOp.TypeScale, xf.AddScaleOp).Set(
            Gf.Vec3d(*spec.size_m)
        )
        prim = cube.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.RigidBodyAPI.Apply(prim).CreateKinematicEnabledAttr(True)
        physx_collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        physx_collision.CreateRestOffsetAttr(GRASP_REST_OFFSET_M)
        physx_collision.CreateContactOffsetAttr(GRASP_CONTACT_OFFSET_M)

    def _create_scale_isaac(self, name: str, spec: ScaleSpec) -> ScaleHandle:
        """Sim thread. Author the platform as a kinematic rigid body (the
        tensor contact view only reads rigid bodies; a kinematic one never
        moves), then rebuild the physics view with a world reset, as the
        Lite 6 gripper does after it edits colliders: that puts every prop
        back at its spawn pose."""
        prim_name = _prim_name(name)
        prim_path = f"/World/{prim_name}"
        key = (spec.size_m, spec.position, spec.orientation_wxyz)
        cached = self._scale_platforms.get(prim_name)
        authored = cached is None or cached[0] != key  # else unchanged since the last close
        if authored:
            self._author_scale_platform(spec, prim_path)
        paths = self._scale_filter_paths()
        if not paths:
            LOGGER.warning("scale %s: there are no dynamic props to weigh", name)
        try:
            self._keep_bodies_awake(name, paths)
        except Exception:
            LOGGER.exception("scale %s: could not disable sleeping on the props", name)
        try:
            return self._finish_scale(name, spec, prim_name, prim_path, key, cached, authored, paths)
        except BaseException:
            # no handle will be registered, so nothing else releases the bodies
            try:
                self._release_bodies(name)
            except Exception:
                LOGGER.exception("scale %s: could not restore the sleep thresholds", name)
            raise

    def _finish_scale(
        self,
        name: str,
        spec: ScaleSpec,
        prim_name: str,
        prim_path: str,
        key: Any,
        cached: Any,
        authored: bool,
        paths: list[str],
    ) -> ScaleHandle:
        """Sim thread: build or reuse the contact view and attach the handle."""
        cached_view = cached[1] if cached is not None and cached[0] == key else None
        state: dict[str, Any] = {"view": cached_view, "paths": cached[2] if cached else []}
        if cached_view is not None and state["paths"] == paths:
            # reused after a close: a view from before the close may be stale
            try:
                cached_view.initialize()
            except Exception:
                LOGGER.exception("scale %s: cached contact view is stale; rebuilding", name)
                state["view"] = None
        else:
            state["view"] = None
        if state["view"] is None:
            self._build_scale_view(prim_name, prim_path, paths, state)
        if authored and state["view"] is None:
            # a new collider edited physics USD while playing: reset even when
            # there is no view to build (the filter list is empty), or the
            # tensor views go stale
            self._reset_world()
        self._scale_platforms[prim_name] = (key, state["view"], state["paths"])
        return self._attach_scale(name, spec, prim_name, prim_path, state)

    def _scale_filter_paths(self) -> list[str]:
        """The rigid bodies a scale weighs: those of the world's non-fixed
        props (unlike MuJoCo, which weighs any contact). A cube prop is the
        body at /World/<name>; a usd prop contributes the dynamic rigid body on
        its root or on its descendants, and nothing when it has none (scenery:
        the contact view only reads rigid bodies, and one bad path fails it for
        every prop)."""
        paths: list[str] = []
        for prop_name, prop in self._prop_specs.items():
            if prop.get("fixed"):
                continue
            if str(prop.get("type", "cube")) == "cube":
                paths.append(f"/World/{prop_name}")
            else:
                paths.extend(self._rigid_bodies_under(f"/World/{prop_name}"))
        return paths

    def _rigid_bodies_under(self, prim_path: str) -> list[str]:
        """Sim thread: the dynamic (non-kinematic) rigid bodies at `prim_path`,
        or, if it is not one itself, on its descendants."""
        from pxr import Usd, UsdPhysics

        root = self.world.stage.GetPrimAtPath(prim_path)
        if not root or not root.IsValid():
            return []
        candidates = (
            [root]
            if root.HasAPI(UsdPhysics.RigidBodyAPI)
            else [
                p
                for p in Usd.PrimRange(root)
                if p != root and p.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
        )
        return [
            str(p.GetPath())
            for p in candidates
            if not UsdPhysics.RigidBodyAPI(p).GetKinematicEnabledAttr().Get()
        ]

    def _keep_bodies_awake(
        self, owner: str, paths: list[str], apply_api: Callable[[Any], Any] | None = None
    ) -> None:
        """Sim thread. PhysX stops reporting contacts for a sleeping body, so a
        parcel left on the platform would drift to 0 kg. A zero sleep threshold
        keeps the bodies a scale weighs (and only those) awake; the threshold
        authored before is saved and put back by `_release_bodies`. Edits
        physics USD while playing: the scale's own view build resets the
        world (a re-add that reuses its view does not), and the new threshold
        is read at the next reset. `apply_api` maps a prim to its
        PhysxRigidBodyAPI (injected in tests)."""
        if apply_api is None:
            from pxr import PhysxSchema

            apply_api = PhysxSchema.PhysxRigidBodyAPI.Apply
        stage = self.world.stage
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                continue
            api = apply_api(prim)
            saved = self._sleep_saved.get(path)
            if saved is None:
                attr = api.GetSleepThresholdAttr()
                previous = (
                    attr.Get() if attr and attr.IsValid() and attr.HasAuthoredValue() else None
                )
                saved = self._sleep_saved[path] = [previous, set()]
            saved[1].add(owner)
            attr = api.CreateSleepThresholdAttr()
            if attr.Get() != 0.0:
                attr.Set(0.0)

    def _release_bodies(
        self, owner: str, apply_api: Callable[[Any], Any] | None = None
    ) -> None:
        """Sim thread. Put back the sleep threshold each body had before the
        scales weighing it, once the last of them is gone."""
        if apply_api is None:
            from pxr import PhysxSchema

            apply_api = PhysxSchema.PhysxRigidBodyAPI.Apply
        for path, (previous, owners) in list(self._sleep_saved.items()):
            owners.discard(owner)
            if owners:
                continue
            del self._sleep_saved[path]
            prim = self.world.stage.GetPrimAtPath(path)
            if not prim or not prim.IsValid():
                continue
            attr = apply_api(prim).GetSleepThresholdAttr()
            if previous is None:
                attr.Clear()
            else:
                attr.Set(previous)

    def _make_scale_view(self, prim_name: str, prim_path: str, paths: list[str]) -> Any:
        """Sim thread. A contact view over `paths`, not yet initialized (None
        when there are no props to weigh). Needs no physics view, so it is safe
        to build before a reset."""
        if not paths:
            return None
        return self._isaac.RigidContactView(
            prim_paths_expr=[prim_path],
            filter_paths_expr=[paths],
            name=f"{prim_name}_contacts",
        )

    def _build_scale_view(
        self, prim_name: str, prim_path: str, paths: list[str], state: dict[str, Any]
    ) -> None:
        """Sim thread. (Re)create the contact view over `paths` and initialize
        it; a new collider or filter list invalidates the live physics view,
        so this resets the world (an internal reset) first."""
        state["paths"] = paths
        view = self._make_scale_view(prim_name, prim_path, paths)
        if view is None:
            state["view"] = None
            return
        self._reset_world()
        view.initialize()
        state["view"] = view

    def _attach_scale(
        self,
        name: str,
        spec: ScaleSpec,
        prim_name: str,
        prim_path: str,
        state: dict[str, Any],
    ) -> ScaleHandle:
        """Sim thread. Build the handle and register its physics callback."""
        up = quat_rotate(spec.orientation_wxyz, (0.0, 0.0, 1.0))
        callback = f"scale:{name}"

        def load() -> float | None:
            view = state["view"]
            if view is None:
                return 0.0
            if state.get("stale"):
                # a collider edit: re-initialize before reading. A failure
                # raises (a missed step) and is retried with a backoff (1, 2,
                # 4 ... steps, capped at about 1 s of sim time), logged once
                if state.get("skip", 0) > 0:
                    state["skip"] -= 1
                    return None
                try:
                    view.initialize()
                except Exception as e:
                    fails = state["fails"] = state.get("fails", 0) + 1
                    cap = max(1, round(1.0 / float(self.world.get_physics_dt())))
                    state["skip"] = min(2 ** (fails - 1), cap)
                    if fails == 1:
                        LOGGER.warning(
                            "scale %s: re-initializing its contact view failed, retrying: %s",
                            name,
                            e,
                        )
                    raise
                state["stale"] = False
                if state.get("fails"):
                    LOGGER.info("scale %s: contact view re-initialized after %d failures", name, state["fails"])
                state["fails"] = state["skip"] = 0
            import numpy as np

            forces = view.get_contact_force_matrix(dt=float(self.world.get_physics_dt()))
            if forces is None:
                return None
            if hasattr(forces, "detach"):
                forces = forces.detach().cpu().numpy()
            elif hasattr(forces, "numpy"):
                forces = forces.numpy()
            total = np.asarray(forces, dtype=float).reshape(-1, 3).sum(axis=0)
            # Only the component along the platform's normal is weight (side
            # friction is not). abs(), not a signed sum clamped at 0: which
            # sign a resting block produces depends on which body the view
            # reports forces on, and the code path doesn't pin that down (the
            # verified Isaac result, +0.03 kg, was obtained with abs).
            return abs(float(np.dot(total, up))) / GRAVITY

        def reinitialize() -> None:
            # on_world_reset: world.reset() leaves the view stale
            if state["view"] is not None:
                state["view"].initialize()
                state["stale"] = False
                state["fails"] = state["skip"] = 0

        def invalidate() -> None:
            state["stale"] = True

        def detach() -> None:
            self.run(lambda: self.world.remove_physics_callback(callback))

        handle = ScaleHandle(name, spec, load, reinitialize, detach, invalidate)
        self.world.add_physics_callback(callback, handle.on_step)
        return handle

    def remove_scale(self, name: str, handle: ScaleHandle | None = None) -> None:
        """Forget a closed scale and stop its physics callback. The platform
        prim stays in the stage (it can't be re-spawned without a restart), so
        it keeps colliding; a re-added scale of the same shape reuses it. With
        `handle`, do nothing if a newer scale of that name has replaced it."""
        entry = self._handles.get(name)
        if handle is not None and (entry is None or entry[1] is not handle):
            return
        self._handles.pop(name, None)
        if entry is not None and not self.mock:
            entry[1].close()
        prim_name = _prim_name(name)

        def drop() -> None:
            # the world state store publishes _prop_specs: stop showing it
            spec = self._prop_specs.get(prim_name)
            if spec is not None and spec.get("scale_platform"):
                del self._prop_specs[prim_name]
                self._mock_prop_poses.pop(prim_name, None)
            if not self.mock:
                try:
                    self._release_bodies(name)
                except Exception:
                    LOGGER.exception("scale %s: could not restore the sleep thresholds", name)

        self.run(drop)


    def base_mount_prim(self, name: str) -> Optional[str]:
        """Prim a sensor framed under base `name` rides on: its chassis_link
        under its prim_path (an asset base defaults to the asset's, else
        "chassis"; swerve bases to "base_link"). None when `name` is not a
        configured base. Raises ValueError for a usd_path / prim_path base with
        no chassis_link: its root Xform does not move, so there is no body to
        mount on."""
        entry = self._handles.get(name)
        if entry is None or not isinstance(entry[1], BaseHandle):
            return None
        attrs = entry[0]
        root = attrs.get("prim_path") or f"/World/{_prim_name(name)}"
        if attrs.get("chassis_link"):
            link = attrs["chassis_link"]
        elif "swerve_modules" in attrs:
            link = "base_link"
        elif attrs.get("asset"):
            # the chassis body the base drives (the root Xform does not move), as
            # _create_base_isaac finds it for its markers
            meta = KNOWN_ASSETS.get(str(attrs["asset"]), {})
            link = meta.get("chassis_link", "chassis")
        else:
            raise ValueError(
                f'base "{name}" has no asset or chassis_link, so there is no moving '
                'body to mount on (its root prim does not move): set "chassis_link" '
                'on the base, or set the sensor\'s "parent_prim"'
            )
        return f"{root}/{link}"

    def create_range_sensor(self, name: str, attrs: dict[str, Any]) -> "RangeSensorHandle":
        from .range_sensor import IsaacRangeSensorHandle, MockRangeSensorHandle, RangeSpec

        self._require_booted()
        spec = RangeSpec.from_attrs(attrs)
        if self.mock:
            handle: "RangeSensorHandle" = MockRangeSensorHandle(spec)
        else:
            def build() -> "RangeSensorHandle":
                self._require_prim(spec.parent_prim)
                return IsaacRangeSensorHandle(self, spec, name)

            handle = self.run(build)
        self._handles[name] = (dict(attrs), handle)
        return handle

    def component_prim(self, name: str) -> Optional[str]:
        """Prim a component named `name` stands for, to frame a sensor on or
        to leave out of its beam: a base's root, else the prop or prim_path its
        attributes name, else a world prop / added usd of that name. None when
        nothing is known by that name."""
        entry = self._handles.get(name)
        if entry is not None:
            attrs, handle = entry
            if isinstance(handle, BaseHandle):
                return attrs.get("prim_path") or f"/World/{_prim_name(name)}"
            if attrs.get("prop"):
                return f"/World/{_prim_name(str(attrs['prop']))}"
            if attrs.get("prim_path"):
                return str(attrs["prim_path"])
        if _prim_name(name) in self._prop_specs:
            return f"/World/{_prim_name(name)}"
        added = self._added_usd.get(name)
        return str(added["prim_path"]) if added else None

    def create_photo_eye(self, name: str, attrs: dict[str, Any]) -> "PhotoEyeHandle":
        from .photo_eye import IsaacPhotoEyeHandle, MockPhotoEyeHandle, PhotoEyeSpec

        self._require_booted()
        spec = PhotoEyeSpec.from_attrs(attrs)
        old = self._handles.get(name)
        if self.mock:
            handle: "PhotoEyeHandle" = MockPhotoEyeHandle(spec)
        else:
            def build() -> "PhotoEyeHandle":
                self._require_prim(spec.beam.parent_prim)
                eye = IsaacPhotoEyeHandle(self, spec, name)
                self.world.add_physics_callback(eye.callback_name, eye.on_physics_step)
                return eye

            handle = self.run(build)
        self._handles[name] = (dict(attrs), handle)
        # reconfigure: the new eye is built, so a failed build keeps the old one
        # running; its callback has its own name, so closing it leaves the new one
        if old is not None and old[1] is not handle and hasattr(old[1], "close"):
            old[1].close()
        return handle


def _local_ip() -> str:
    """Best-effort primary local IP (no traffic is actually sent)."""
    import socket

    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        finally:
            s.close()
    except Exception:
        return ""


def _usd_default_time() -> Any:
    from pxr import Usd

    return Usd.TimeCode.Default()


def fan_triangles(
    counts: Sequence[int], indices: Sequence[int]
) -> list[tuple[int, int, int]]:
    """Split USD polygon faces (vertex counts plus a flat index list) into
    triangles, fanning each face out from its first vertex."""
    triangles: list[tuple[int, int, int]] = []
    start = 0
    for count in counts:
        face = [int(i) for i in indices[start : start + count]]
        start += count
        triangles += [(face[0], face[i], face[i + 1]) for i in range(1, len(face) - 1)]
    return triangles


CCD_MODES = ("speculative", "swept")


def normalised_prop(raw: dict[str, Any]) -> dict[str, Any]:
    """The prop as every reader sees it: a key whose value is null is absent
    (so it means its default), whatever the key, also inside the buoyancy and
    collider blocks. Done once, where props are parsed, so no reader needs
    its own null handling. A null inside a list is not a key and is kept."""
    prop = {key: value for key, value in raw.items() if value is not None}
    for key in ("buoyancy", "collider"):
        block = prop.get(key)
        if isinstance(block, dict):
            prop[key] = {k: v for k, v in block.items() if v is not None}
    for key in ("scale", "color"):
        # Isaac builds both as a Vec3 that takes one number or three, and a
        # single number is the same on every axis: spell it out once, so no
        # reader indexes past the end of it
        value = prop.get(key)
        if isinstance(value, (list, tuple)) and len(value) == 1:
            prop[key] = [value[0]] * 3
    return prop


def _prop_number(prop: dict[str, Any], key: str, name: str) -> float | None:
    """prop[key] as spawn reads it (float(v); None is absent), or a clear error."""
    value = prop.get(key)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        raise ValueError(f"prop {name}: {key} must be a number, got {value!r}") from None


def _prop_numbers(prop: dict[str, Any], key: str, name: str) -> None:
    value = prop.get(key)
    if value is None:
        return
    try:
        [float(v) for v in value]
    except (TypeError, ValueError):
        raise ValueError(f"prop {name}: {key} must be a list of numbers, got {value!r}") from None


def _default(value: float | None, default: float) -> float:
    return default if value is None else value


def _prop_scale(prop: dict[str, Any], name: str) -> list[float]:
    """A cube's scale as spawn reads it. Isaac builds the scale as a Vec3d,
    which takes one number or three: any other length fails inside the spawn
    (ArgumentError) and rolls the whole save back, so it is refused here. So
    is a zero, negative or NaN element (a non-positive determinant or a failed
    SVD in the spawn: measured live, a retry every 5 s)."""
    _prop_numbers(prop, "scale", name)
    scale = [float(v) for v in prop["scale"]]
    if len(scale) not in (1, 3):
        raise ValueError(f"prop {name}: scale needs 1 or 3 numbers, got {len(scale)}")
    if not all(math.isfinite(v) and v > 0.0 for v in scale):
        raise ValueError(f"prop {name}: scale must be finite and positive, got {scale}")
    return scale


def _prop_color(prop: dict[str, Any], name: str) -> list[float]:
    """A cube's color as spawn reads it. Isaac builds it as a Vec3f, which takes
    one number or three: any other length fails inside the spawn (ArgumentError)
    and rolls the whole save back on every retry, so it is refused here."""
    _prop_numbers(prop, "color", name)
    color = [float(v) for v in prop["color"]]
    if len(color) not in (1, 3):
        raise ValueError(f"prop {name}: color needs 1 or 3 numbers, got {len(color)}")
    return color


def _prop_friction(prop: dict[str, Any], key: str, name: str) -> float:
    """A friction (None is the 1.0 default). A NaN crashes PhysX, and the module
    crashes again on every restart while the config holds it, so it is refused;
    infinity loads."""
    value = _default(_prop_number(prop, key, name), 1.0)
    if math.isnan(value):
        raise ValueError(f"prop {name}: {key} must not be NaN")
    if value < 0.0:
        raise ValueError(f"prop {name}: friction must be non-negative")
    return value


def _prop_size(prop: dict[str, Any], name: str) -> float:
    """A cube's size (None is the 0.05 default). Isaac builds no collision
    shape for a NaN, infinite or zero size (PhysX logs "Shape failed to be
    created" and the prop falls forever), so those are refused."""
    size = _default(_prop_number(prop, "size", name), 0.05)
    if not math.isfinite(size) or size == 0.0:
        raise ValueError(f"prop {name}: size must be a finite, non-zero number, got {prop['size']!r}")
    return size


def _prop_usd_path(prop: dict[str, Any], name: str) -> str:
    """A usd prop's usd_path, which has to be a non-blank string."""
    usd_path = prop.get("usd_path")
    if not isinstance(usd_path, str) or not usd_path.strip():
        raise ValueError(f"prop {name}: type 'usd' needs usd_path (a non-empty string)")
    return usd_path


def prop_ccd_mode(prop: dict[str, Any], name: str) -> str | None:
    """The prop's `ccd` setting as a mode: None (off, the default), or
    "speculative" (`true`) or "swept"."""
    value = prop.get("ccd")
    if value is None or value is False:
        return None
    if value is True:
        return "speculative"
    if isinstance(value, str) and value in CCD_MODES:
        return value
    raise ValueError(f"prop {name}: ccd must be true, false or one of {list(CCD_MODES)}")


def check_prop_spec(prop: dict[str, Any], name: str) -> None:
    """What _spawn_prop would refuse for the prop's own settings, without a
    stage or a file. Mirrors spawn's coercion (float(v), None is absent) and
    only checks what spawn reads: a usd prop never reads size, scale, color or
    friction, so junk there still loads and must keep loading."""
    kind = str(prop.get("type", "cube"))
    _vector3(prop.get("position", (0.0, 0.0, 0.0)), "position")
    if prop.get("orientation_wxyz") is not None:
        _quaternion(prop["orientation_wxyz"], "orientation_wxyz")
    if not prop.get("fixed"):
        _prop_number(prop, "mass", name)
    if kind == "usd":
        _prop_usd_path(prop, name)
    elif kind == "cube":
        if prop.get("visual_material") is not None:
            _visual_material_properties(prop["visual_material"])
        _prop_size(prop, name)
        if prop.get("scale") is not None:
            _prop_scale(prop, name)
        if prop.get("color") is not None:
            _prop_color(prop, name)
        for key in ("static_friction", "dynamic_friction"):
            _prop_friction(prop, key, name)
    else:
        raise ValueError(f"prop {name}: unknown type {kind!r} (cube or usd)")
    prop_ccd_mode(prop, name)


def _prim_name(name: str) -> str:
    """Component names may contain characters USD prim names can't."""
    return "".join(c if c.isalnum() or c == "_" else "_" for c in name)


def _logging_snapshot() -> tuple[int, dict[str, tuple[bool, int, list]]]:
    """The global logging.disable level and each viam logger's state."""
    return logging.root.manager.disable, {
        name: (logger.disabled, logger.level, list(logger.handlers))
        for name, logger in viam.logging.LOGGERS.items()
    }


def _restore_logging_safely(snapshot: tuple[int, dict[str, tuple[bool, int, list]]]) -> None:
    """_restore_logging, which reaches into viam.logging internals: an SDK
    change there costs the log fix, never the boot."""
    try:
        _restore_logging(snapshot)
    except Exception:
        LOGGER.exception("could not restore Python logging after kit boot")


def _restore_logging(snapshot: tuple[int, dict[str, tuple[bool, int, list]]]) -> None:
    """Undo what kit's boot did to Python logging. Without this the module's
    own logs stop reaching viam-server once SimulationApp starts. Logs what
    it had to undo, so the cause shows up in the machine's logs."""
    disable, loggers = snapshot
    changed = []
    if logging.root.manager.disable != disable:
        changed.append(f"logging.disable({logging.root.manager.disable})")
        logging.disable(disable)
    for name, (disabled, level, handlers) in loggers.items():
        logger = viam.logging.LOGGERS[name]
        if (logger.disabled, logger.level, logger.handlers) != (disabled, level, handlers):
            changed.append(f"{name} (disabled={logger.disabled}, level={logger.level}, "
                           f"{len(logger.handlers)} handlers)")
            logger.disabled = disabled
            logger.setLevel(level)
            logger.handlers[:] = handlers
    module_handler = next(
        (h for h in LOGGER.handlers if isinstance(h, viam.logging._ModuleHandler)), None
    )
    if module_handler is not None and not module_handler._worker._thread.is_alive():
        # Something in kit's boot runs logging.shutdown() (dictConfig does),
        # which closes viam's handler: its send thread stops but the handler
        # stays attached, so every later record is dropped. Build new ones.
        # ponytail: reaches into viam.logging internals; drop once the SDK
        # survives a closed handler
        viam.logging._SingletonEventLoopThread._instance = None
        viam.logging._addHandlers(viam.logging.LOGGERS.values())
        changed.append("viam's module log handler was closed")
    if changed:
        LOGGER.warning("restored Python logging changed by kit: %s", "; ".join(changed))


def _restart_required(kind: str, name: str, fields: set[str]) -> ValueError:
    return ValueError(
        f"{kind} {name!r} requires a module restart to change: "
        + ", ".join(sorted(fields))
    )


def _arm_usd_spawn(usd: str, attrs: Mapping[str, Any]) -> dict[str, Any]:
    """What an arm that loads a USD fixes in the stage: the resolved file
    (a new package version is a new path) and the base it was posed on."""
    spawn = {k: attrs.get(k) for k in ("position", "orientation_wxyz", "fixed_base_link")}
    spawn["usd"] = usd
    return spawn


def _body_key(prim_path: str) -> str:
    """A name for a body attached by prim path that is unique per path:
    /World/A/hull -> World_A_hull."""
    return _prim_name(prim_path.strip("/").replace("/", "_"))


def _import_isaac():
    """Import everything we need from isaac sim, tolerating the module
    renames across releases (isaacsim.* in >=4.5, omni.isaac.* before)."""

    class NS:
        pass

    ns = NS()

    try:
        from isaacsim.core.api import World
    except ImportError:
        from omni.isaac.core import World
    ns.World = World

    try:
        from isaacsim.core.utils.stage import (
            add_reference_to_stage,
            create_new_stage,
            open_stage,
        )
    except ImportError:
        from omni.isaac.core.utils.stage import (
            add_reference_to_stage,
            create_new_stage,
            open_stage,
        )
    ns.add_reference_to_stage = add_reference_to_stage
    ns.create_new_stage = create_new_stage
    ns.open_stage = open_stage

    try:
        from isaacsim.storage.native import get_assets_root_path
    except ImportError:
        from omni.isaac.core.utils.nucleus import get_assets_root_path
    ns.get_assets_root_path = get_assets_root_path

    try:
        from isaacsim.core.prims import SingleArticulation, SingleXFormPrim
    except ImportError:
        from omni.isaac.core.articulations import Articulation as SingleArticulation
        from omni.isaac.core.prims import XFormPrim as SingleXFormPrim
    ns.SingleArticulation = SingleArticulation
    ns.SingleXFormPrim = SingleXFormPrim

    try:
        from isaacsim.core.utils.types import ArticulationAction
    except ImportError:
        from omni.isaac.core.utils.types import ArticulationAction
    ns.ArticulationAction = ArticulationAction

    try:
        import omni.client

        ns.client = omni.client
    except ImportError:
        ns.client = None

    try:
        from isaacsim.core.api.sensors import RigidContactView
    except ImportError:
        from omni.isaac.core.sensors import RigidContactView
    ns.RigidContactView = RigidContactView

    try:
        from isaacsim.core.api.objects import DynamicCuboid, FixedCuboid
    except ImportError:
        from omni.isaac.core.objects import DynamicCuboid, FixedCuboid
    ns.DynamicCuboid = DynamicCuboid
    ns.FixedCuboid = FixedCuboid

    try:
        from isaacsim.core.api.materials import PhysicsMaterial
    except ImportError:
        from omni.isaac.core.materials import PhysicsMaterial
    ns.PhysicsMaterial = PhysicsMaterial

    try:
        from isaacsim.core.utils.prims import get_prim_at_path
    except ImportError:
        try:
            from omni.isaac.core.utils.prims import get_prim_at_path
        except ImportError:
            get_prim_at_path = None
    ns.get_prim_at_path = get_prim_at_path

    try:
        from isaacsim.sensors.camera import Camera
    except ImportError:
        from omni.isaac.sensor import Camera
    ns.Camera = Camera

    try:
        from isaacsim.robot.wheeled_robots.controllers.differential_controller import (
            DifferentialController,
        )
        from isaacsim.robot.wheeled_robots.robots import WheeledRobot
    except ImportError:
        from omni.isaac.wheeled_robots.controllers.differential_controller import (
            DifferentialController,
        )
        from omni.isaac.wheeled_robots.robots import WheeledRobot
    ns.WheeledRobot = WheeledRobot
    ns.DifferentialController = DifferentialController

    try:
        from isaacsim.core.prims import RigidPrim
    except ImportError:
        from omni.isaac.core.prims import RigidPrimView as RigidPrim
    ns.RigidPrim = RigidPrim

    return ns


# ======================================================================
# Handles - the interface component models talk to. All public methods are
# safe to call from any thread.
# ======================================================================


DEFAULT_ARM_IS_MOVING_VELOCITY_THRESHOLD_RAD_S = 1e-2


@dataclass(frozen=True)
class JointTrajectoryPoint:
    time_s: float
    positions: tuple[float, ...]


class ArmHandle:
    _sim: "SimManager"
    _base_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    _base_orientation: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    _base_prim: Any = None  # custom arms: the link the first joint hangs off
    _base_prim_offset: tuple[float, float, float, float] | None = None  # base = link * this
    # per joint_names() entry: True for a prismatic joint (native meters, Viam mm);
    # empty means every joint is revolute (native radians, Viam degrees)
    prismatic: tuple[bool, ...] = ()

    def get_joint_positions(self) -> list[float]:  # radians
        raise NotImplementedError

    def apply_live_attrs(self, attrs: Mapping[str, Any]) -> None:
        """Sim thread: take new velocity and acceleration limits."""
        deg_s = attrs.get("max_joint_deg_s")
        deg_s2 = attrs.get("max_joint_deg_s2")
        self._max_joint_rad_s = math.radians(float(deg_s)) if deg_s is not None else None
        self._max_joint_acceleration_rad_s2 = (
            math.radians(float(deg_s2)) if deg_s2 is not None else None
        )
        self._is_moving_velocity_threshold_rad_s = float(
            attrs.get(
                "is_moving_velocity_threshold_rad_s",
                DEFAULT_ARM_IS_MOVING_VELOCITY_THRESHOLD_RAD_S,
            )
        )

    def _positions_on_sim_thread(self) -> list[float]:
        """Read joint positions (radians) while already on the sim thread."""
        raise NotImplementedError

    def joint_names(self) -> tuple[str, ...]:
        raise NotImplementedError

    def set_joint_targets(self, positions: list[float]) -> None:
        raise NotImplementedError

    def wait_for_joint_targets(
        self, targets: Sequence[float], tolerance_rad: float
    ) -> Future[None]:
        """Resolve once every joint is within tolerance of its target.

        The check runs on the sim thread once per simulator frame, so the
        caller waits on simulator progress instead of polling over RPC with
        wall-clock sleeps. Cancelling the future removes the check."""
        if len(targets) == 0:
            raise ValueError("wait_for_joint_targets needs at least one target")
        if not math.isfinite(tolerance_rad) or tolerance_rad < 0.0:
            raise ValueError("tolerance_rad must be finite and non-negative")
        future: Future[None] = Future()
        callback_name = f"arm_wait_{id(self)}_{id(future)}"
        wanted = tuple(float(value) for value in targets)

        def _check(_step_size: float) -> None:
            if future.done():
                self._sim._step_callbacks.pop(callback_name, None)
                return
            try:
                current = self._positions_on_sim_thread()
                arrived = len(current) >= len(wanted) and all(
                    abs(actual - target) <= tolerance_rad
                    for actual, target in zip(current, wanted)
                )
            except BaseException as exc:
                self._sim._step_callbacks.pop(callback_name, None)
                future.set_exception(exc)
                return
            if arrived:
                self._sim._step_callbacks.pop(callback_name, None)
                future.set_result(None)

        def _attach() -> None:
            self._sim._step_callbacks[callback_name] = _check
            _check(0.0)

        self._sim.run(_attach)
        return future

    def start_trajectory(self, points: Sequence[JointTrajectoryPoint]) -> Future[None]:
        """Apply timestamped targets from the simulator physics callback."""
        raise NotImplementedError

    def set_nudge(self, offsets: list[float]) -> None:
        """Drive toward the commanded targets plus offsets (radians)."""
        raise NotImplementedError

    def nudge_offsets(self) -> list[float] | None:
        return None

    def stop_trajectory(self) -> None:
        """Remove the trajectory callback and hold the current joint positions."""
        raise NotImplementedError

    def is_moving(self) -> bool:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def dynamics_metadata(self) -> dict[str, Any]:
        raise NotImplementedError

    def get_end_pose(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        """((x,y,z) meters, (w,x,y,z) quaternion) of the end effector."""
        raise NotImplementedError

    def get_end_pose_in_base(
        self,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        """The end effector pose in the arm's base frame, as GetEndPosition
        reports it: the spawn pose, or for a custom arm the live pose of the
        link its first joint hangs off (its kinematics base)."""
        from .spatial import pose_in_frame

        if self._base_prim is None:
            position, rotation = self.get_end_pose()
            return pose_in_frame(
                self._base_position, self._base_orientation, position, rotation
            )

        def _read():  # both poses from the same physics step
            base_position, base_rotation = _pose_floats(self._base_prim.get_world_pose())
            if self._base_prim_offset is not None:
                from .spatial import quat_mul

                base_rotation = quat_mul(base_rotation, self._base_prim_offset)
            return pose_in_frame(
                base_position, base_rotation, *self._end_pose_on_sim_thread()
            )

        return self._sim.run(_read)

    def capture_state(self):
        """Return positions, velocities, target, and EE pose on the sim thread."""
        raise NotImplementedError

    def stage_chain(self, name: str, visual: bool) -> dict[str, Any]:
        """The arm's chain read from the stage, for stage_geometry.build_urdf."""
        raise NotImplementedError(
            f"no kinematics file known for arm {name}; set the "
            '"kinematics_url" attribute (SVA .json or .urdf)'
        )


class IsaacArmHandle(ArmHandle):
    _drive_stiffness: list[float] | None = None
    _drive_damping: list[float] | None = None

    def __init__(
        self,
        sim: SimManager,
        articulation,
        ee_prim,
        prim_path: str,
        joint_names: Sequence[str] | None = None,
        *,
        is_moving_velocity_threshold_rad_s: float = (
            DEFAULT_ARM_IS_MOVING_VELOCITY_THRESHOLD_RAD_S
        ),
        max_joint_deg_s: float | None = None,
        max_joint_deg_s2: float | None = None,
        initial_target: Sequence[float] | None = None,
        base_position: Sequence[float] = (0.0, 0.0, 0.0),
        base_orientation: Sequence[float] | None = None,
        drive_stiffness: float | Sequence[float] | None = None,
        drive_damping: float | Sequence[float] | None = None,
    ) -> None:
        if (
            not math.isfinite(is_moving_velocity_threshold_rad_s)
            or is_moving_velocity_threshold_rad_s < 0.0
        ):
            raise ValueError(
                "is_moving_velocity_threshold_rad_s must be finite and non-negative"
            )
        if max_joint_deg_s is not None and (
            not math.isfinite(max_joint_deg_s) or max_joint_deg_s <= 0.0
        ):
            raise ValueError("max_joint_deg_s must be finite and positive")
        if max_joint_deg_s2 is not None and (
            not math.isfinite(max_joint_deg_s2) or max_joint_deg_s2 <= 0.0
        ):
            raise ValueError("max_joint_deg_s2 must be finite and positive")
        self._sim = sim
        self._art = articulation
        self._ee = ee_prim
        self._prim_path = prim_path
        self._base_position = tuple(float(v) for v in base_position)
        if base_orientation is not None:
            self._base_orientation = _quaternion(base_orientation, "orientation_wxyz")
        self._joint_names = tuple(joint_names or tuple(articulation.dof_names))
        self._joint_indices: list[int] = []
        self._is_moving_velocity_threshold_rad_s = is_moving_velocity_threshold_rad_s
        self._max_joint_rad_s = (
            math.radians(max_joint_deg_s) if max_joint_deg_s is not None else None
        )
        self._max_joint_acceleration_rad_s2 = (
            math.radians(max_joint_deg_s2) if max_joint_deg_s2 is not None else None
        )
        self.refresh_dofs()
        count = len(self._joint_names)
        self._drive_stiffness = expand_drive_gain(
            drive_stiffness, "drive_stiffness", count, self._joint_names
        )
        self._drive_damping = expand_drive_gain(
            drive_damping, "drive_damping", count, self._joint_names
        )
        self._explicit_joints = bool(joint_names)
        self._warned_unrestricted_gains = False
        self._warn_unrestricted_gains()
        self.apply_drive_gains()
        self._target: list[float] | None = (
            list(initial_target) if initial_target is not None else None
        )
        self._commanded: list[float] | None = (
            list(self._target) if self._target is not None else None
        )
        self._nudge: list[float] | None = None
        self._trajectory_callback_name = f"arm_trajectory_{id(self)}"
        self._trajectory: list[tuple[float, Any, tuple[float, ...]]] = []
        self._trajectory_index = 0
        self._trajectory_elapsed_s = 0.0
        self._trajectory_future: Future[None] | None = None
        self._trajectory_attached = False
        self._ramp_callback_name = f"arm_ramp_{id(self)}"
        self._ramp_attached = False
        if self._max_joint_rad_s is not None:
            self._attach_ramp()

    def _attach_ramp(self) -> None:
        self._sim.world.add_physics_callback(
            self._ramp_callback_name, self._on_ramp_step
        )
        self._ramp_attached = True

    def apply_live_attrs(self, attrs: Mapping[str, Any]) -> None:
        """Sim thread: take new limits. A speed limit that appears starts the
        ramp that moves the arm; one that goes away stops it and drives the
        pending target directly."""
        super().apply_live_attrs(attrs)
        limited = self._max_joint_rad_s is not None
        if limited and not self._ramp_attached:
            self._attach_ramp()
        elif not limited and self._ramp_attached:
            self._sim.world.remove_physics_callback(self._ramp_callback_name)
            self._ramp_attached = False
            if self._target is not None:
                self._commanded = list(self._target)
                self._apply_commanded()

    def joint_names(self) -> tuple[str, ...]:
        return self._joint_names

    def refresh_dofs(self) -> None:
        names = list(self._art.dof_names)
        missing = [name for name in self._joint_names if name not in names]
        if missing:
            raise ValueError(
                f"arm joints {missing} not found in articulation dof_names: {names}"
            )
        self._joint_indices = [names.index(name) for name in self._joint_names]
        # No PhysX max-velocity clamp: it fights the stiff drive and slows the
        # arm far below the limit, so _on_ramp_step limits speed instead.

    def drive_gains(self) -> tuple[list[float] | None, list[float] | None]:
        """The (stiffness, damping) this arm applies, per joint; None where unset."""
        return self._drive_stiffness, self._drive_damping

    def set_drive_gains(
        self,
        stiffness: Sequence[float | None] | None,
        damping: Sequence[float | None] | None,
    ) -> None:
        """Replace this arm's per-joint gains and apply them live. Sim thread."""
        self._drive_stiffness = list(stiffness) if stiffness is not None else None
        self._drive_damping = list(damping) if damping is not None else None
        self._warn_unrestricted_gains()
        self.apply_drive_gains()

    def _warn_unrestricted_gains(self) -> None:
        """Once per arm: without joint_names every DOF of the articulation is
        this arm's, so a gain also reaches any gripper joints in it."""
        if (
            self._explicit_joints
            or self._warned_unrestricted_gains
            or (self._drive_stiffness is None and self._drive_damping is None)
        ):
            return
        self._warned_unrestricted_gains = True
        _log_unrestricted_gains(self._prim_path, self._joint_names)

    def apply_drive_gains(self) -> None:
        """Set this arm's drive_stiffness/drive_damping on its own DOF indices
        of the (possibly shared) articulation controller. Sim thread. A world
        reset re-zeroes controller gains, so SimManager._reset_world calls
        this again."""
        if self._drive_stiffness is None and self._drive_damping is None:
            return
        controller = self._art.get_articulation_controller()
        kps, kds = controller.get_gains()
        kps, kds = _set_dof_gains(
            kps, kds, self._joint_indices, self._drive_stiffness, self._drive_damping
        )
        controller.set_gains(kps=kps, kds=kds)

    def _positions_on_sim_thread(self) -> list[float]:
        return [
            float(v)
            for v in self._art.get_joint_positions(joint_indices=self._joint_indices)
        ]

    def get_joint_positions(self) -> list[float]:
        return self._sim.run(self._positions_on_sim_thread)

    def set_joint_targets(self, positions: list[float]) -> None:
        if len(positions) != len(self._joint_indices):
            raise ValueError(
                f"expected {len(self._joint_indices)} joint positions, got {len(positions)}"
            )
        if not all(math.isfinite(v) for v in positions):
            raise ValueError("joint targets must be finite")

        def _apply():
            self._target = list(positions)
            if self._max_joint_rad_s is None:
                self._commanded = list(positions)
                self._apply_commanded()
            elif self._commanded is None:
                # Measured pose includes any active nudge. A nudge stored across
                # a reset is re-applied in one step on the next command; nudges
                # are small, so that is negligible.
                self._commanded = self._positions_on_sim_thread()

        self._sim.run(_apply)

    def _on_ramp_step(self, step_size: float) -> None:
        commanded, target = self._commanded, self._target
        if (
            self._max_joint_rad_s is None
            or commanded is None
            or target is None
            or commanded == target
        ):
            return
        try:
            self._commanded = ramp_toward(
                commanded, target, self._max_joint_rad_s * float(step_size)
            )
            self._apply_commanded()
        except Exception:
            LOGGER.exception("arm %s ramp step failed", self._prim_path)

    def _apply_commanded(self, action: Any = None) -> None:
        """Drive toward the commanded (ramped) target plus any active nudge offset."""
        import numpy as np

        assert self._commanded is not None
        if self._nudge is None and action is not None:
            self._art.apply_action(action)
            return
        commanded = self._commanded
        if self._nudge is not None:
            commanded = [t + n for t, n in zip(self._commanded, self._nudge)]
        self._art.apply_action(
            self._sim._isaac.ArticulationAction(
                joint_positions=np.asarray(commanded, dtype=float),
                joint_indices=self._joint_indices,
            )
        )

    def set_nudge(self, offsets: list[float]) -> None:
        if len(offsets) != len(self._joint_indices):
            raise ValueError(
                f"expected {len(self._joint_indices)} nudge offsets, got {len(offsets)}"
            )
        self._nudge = list(offsets) if any(offsets) else None
        if self._target is not None:
            self._apply_commanded()

    def nudge_offsets(self) -> list[float] | None:
        return None if self._nudge is None else list(self._nudge)

    def start_trajectory(self, points: Sequence[JointTrajectoryPoint]) -> Future[None]:
        import numpy as np

        if not points:
            raise ValueError("trajectory must contain at least one point")
        future: Future[None] = Future()

        def _start() -> None:
            if self._trajectory_attached:
                raise RuntimeError("another arm trajectory is already active")
            trajectory: list[tuple[float, Any, tuple[float, ...]]] = []
            previous_time = -1.0
            for point in points:
                if not math.isfinite(point.time_s) or point.time_s < 0.0:
                    raise ValueError(
                        "trajectory point times must be finite and non-negative"
                    )
                if point.time_s <= previous_time:
                    raise ValueError("trajectory point times must strictly increase")
                if len(point.positions) != len(self._joint_indices):
                    raise ValueError(
                        f"expected {len(self._joint_indices)} joint positions, "
                        f"got {len(point.positions)}"
                    )
                if not all(math.isfinite(value) for value in point.positions):
                    raise ValueError("trajectory joint positions must be finite")
                positions = tuple(point.positions)
                action = self._sim._isaac.ArticulationAction(
                    joint_positions=np.asarray(positions, dtype=float),
                    joint_indices=self._joint_indices,
                )
                trajectory.append((point.time_s, action, positions))
                previous_time = point.time_s

            self._trajectory = trajectory
            self._trajectory_index = 0
            self._trajectory_elapsed_s = 0.0
            self._trajectory_future = future
            self._sim.world.add_physics_callback(
                self._trajectory_callback_name, self._on_trajectory_step
            )
            self._trajectory_attached = True

        self._sim.run(_start)
        return future

    def _on_trajectory_step(self, step_size: float) -> None:
        future = self._trajectory_future
        if future is None or future.done():
            return
        try:
            while (
                self._trajectory_index < len(self._trajectory)
                and self._trajectory[self._trajectory_index][0]
                <= self._trajectory_elapsed_s + 1e-9
            ):
                _, action, positions = self._trajectory[self._trajectory_index]
                self._target = list(positions)
                self._commanded = list(positions)
                self._apply_commanded(action)
                self._trajectory_index += 1
            if self._trajectory_index == len(self._trajectory):
                future.set_result(None)
            else:
                self._trajectory_elapsed_s += float(step_size)
        except BaseException as exc:
            future.set_exception(exc)

    def stop_trajectory(self) -> None:
        def _stop() -> None:
            import numpy as np

            if self._trajectory_attached:
                self._sim.world.remove_physics_callback(self._trajectory_callback_name)
                self._trajectory_attached = False
            current = tuple(
                float(value)
                for value in self._art.get_joint_positions(
                    joint_indices=self._joint_indices
                )
            )
            velocities_before_raw = self._art.get_joint_velocities(
                joint_indices=self._joint_indices
            )
            velocities_before = (
                None
                if velocities_before_raw is None
                else tuple(float(value) for value in velocities_before_raw)
            )
            nudge = self._nudge or [0.0] * len(current)
            held = [value - offset for value, offset in zip(current, nudge)]
            # An arm that already reached its target keeps it: a drive jittering
            # around the target would otherwise latch a jitter sample as the
            # new hold pose (the RDK calls Stop after every move).
            if (
                self._target is not None
                and (self._trajectory_future is None or self._trajectory_future.done())
                and all(
                    abs(h - t) <= STOP_KEEPS_TARGET_WITHIN_RAD
                    for h, t in zip(held, self._target)
                )
            ):
                held = list(self._target)
            hold = [h + offset for h, offset in zip(held, nudge)]
            action = self._sim._isaac.ArticulationAction(
                joint_positions=np.asarray(hold, dtype=float),
                joint_indices=self._joint_indices,
            )
            self._art.apply_action(action)
            self._art.set_joint_velocities(
                np.zeros(len(self._joint_indices), dtype=float),
                joint_indices=self._joint_indices,
            )
            velocities_after_raw = self._art.get_joint_velocities(
                joint_indices=self._joint_indices
            )
            velocities_after = (
                None
                if velocities_after_raw is None
                else tuple(float(value) for value in velocities_after_raw)
            )
            LOGGER.info(
                "arm %s stop command positions_rad=%s velocities_before_rad_s=%s "
                "velocities_after_clear_rad_s=%s previous_target_rad=%s",
                self._prim_path,
                current,
                velocities_before,
                velocities_after,
                self._target,
            )

            trace_name = f"arm_stop_trace_{id(self)}"
            sample_index = 0

            def _trace_stop(step_size: float) -> None:
                nonlocal sample_index
                try:
                    positions = tuple(
                        float(value)
                        for value in self._art.get_joint_positions(
                            joint_indices=self._joint_indices
                        )
                    )
                    velocities_raw = self._art.get_joint_velocities(
                        joint_indices=self._joint_indices
                    )
                    velocities = (
                        None
                        if velocities_raw is None
                        else tuple(float(value) for value in velocities_raw)
                    )
                    LOGGER.info(
                        "arm %s stop trace sample=%s step_size_s=%s "
                        "positions_rad=%s velocities_rad_s=%s hold_target_rad=%s",
                        self._prim_path,
                        sample_index,
                        step_size,
                        positions,
                        velocities,
                        self._target,
                    )
                    sample_index += 1
                    if sample_index >= 20:
                        self._sim._step_callbacks.pop(trace_name, None)
                except BaseException:
                    self._sim._step_callbacks.pop(trace_name, None)
                    LOGGER.exception("arm %s stop trace failed", self._prim_path)

            self._sim._step_callbacks[trace_name] = _trace_stop
            # The measured pose includes any active nudge; keep the target clean.
            self._target = held
            self._commanded = list(self._target)
            if self._trajectory_future is not None:
                self._trajectory_future.cancel()
            self._trajectory = []
            self._trajectory_future = None

        self._sim.run(_stop)

    def is_moving(self) -> bool:
        def _check():
            vels = self._art.get_joint_velocities(joint_indices=self._joint_indices)
            if vels is None:
                return False
            return bool(
                max(abs(float(v)) for v in vels)
                > self._is_moving_velocity_threshold_rad_s
            )

        return self._sim.run(_check)

    def stop(self) -> None:
        self.stop_trajectory()

    def dynamics_metadata(self) -> dict[str, Any]:
        def _metadata() -> dict[str, Any]:
            import numpy as np

            articulation = self._art
            controller = getattr(articulation, "_articulation_view", articulation)

            def values(method_names: tuple[str, ...]) -> list[float] | None:
                for method_name in method_names:
                    method = getattr(controller, method_name, None)
                    if callable(method):
                        raw: Any = method()
                        if raw is None:
                            return None
                        flattened = np.asarray(raw)
                        if flattened.ndim > 1:
                            flattened = flattened[0]
                        return [
                            float(flattened[index]) for index in self._joint_indices
                        ]
                return None

            result: dict[str, Any] = {
                "source": "isaac-articulation-controller",
                "prim_path": self._prim_path,
                "joint_names": list(self._joint_names),
                "controller_type": type(controller).__name__,
            }
            for key, method_names in (
                (
                    "max_velocity_rad_s",
                    ("get_joint_max_velocities", "get_max_velocities"),
                ),
                ("max_effort", ("get_max_efforts",)),
            ):
                raw_values = values(method_names)
                if raw_values is not None:
                    result[key] = raw_values
            if self._max_joint_rad_s is not None:
                result["max_velocity_rad_s"] = [self._max_joint_rad_s] * len(
                    self._joint_indices
                )
            if self._max_joint_acceleration_rad_s2 is not None:
                result["max_acceleration_rad_s2"] = [
                    self._max_joint_acceleration_rad_s2
                ] * len(self._joint_indices)
            get_gains = getattr(controller, "get_gains", None)
            if callable(get_gains):
                gains: Any = get_gains()
                stiffness = np.asarray(gains[0])
                damping = np.asarray(gains[1])
                if stiffness.ndim > 1:
                    stiffness = stiffness[0]
                    damping = damping[0]
                result["drive_stiffness"] = [
                    float(stiffness[index]) for index in self._joint_indices
                ]
                result["drive_damping"] = [
                    float(damping[index]) for index in self._joint_indices
                ]
            isaac = getattr(self._sim, "_isaac", None)
            getter = getattr(isaac, "get_prim_at_path", None)
            root = getter(self._prim_path) if getter else None
            if hasattr(root, "GetStage"):
                # acceleration drives scale the gains above by joint inertia
                types = _usd_drive_types(root, self._joint_names)
                result["drive_type"] = [
                    types.get(joint, "force") for joint in self._joint_names
                ]
            return result

        return self._sim.run(_metadata)

    def get_end_pose(self):
        if self._ee is None:
            raise NotImplementedError(
                "set end_effector_prim in the arm config to report end position"
            )

        return self._sim.run(self._end_pose_on_sim_thread)

    def _end_pose_on_sim_thread(self):
        if self._ee is None:
            raise NotImplementedError(
                "set end_effector_prim in the arm config to report end position"
            )
        return _pose_floats(self._ee.get_world_pose())

    def stage_chain(self, name: str, visual: bool) -> dict[str, Any]:
        if self._base_prim is None or self._ee is None:
            # a known asset or a lone custom USD: its base is the spawn pose, not a link
            return super().stage_chain(name, visual)
        from .stage_geometry import stage_chain

        return self._sim.run(
            lambda: stage_chain(
                self._sim._isaac.get_prim_at_path(self._prim_path),
                name,
                self.joint_names(),
                str(self._base_prim.prim_path),
                str(self._ee.prim_path),
                visual,
            )
        )

    def capture_state(self):
        positions = [
            float(v)
            for v in self._art.get_joint_positions(joint_indices=self._joint_indices)
        ]
        raw_velocities = self._art.get_joint_velocities(
            joint_indices=self._joint_indices
        )
        velocities = (
            [0.0] * len(positions)
            if raw_velocities is None
            else [float(v) for v in raw_velocities]
        )
        ee_position, ee_rotation = self.get_end_pose()
        return (
            positions,
            velocities,
            positions if self._target is None else list(self._target),
            ee_position,
            ee_rotation,
        )


class MockArmHandle(ArmHandle):
    """Joints move linearly toward their targets at a fixed speed."""

    SPEED = 1.0  # rad/s per joint

    def __init__(self, sim: SimManager, name: str, attrs: dict[str, Any]) -> None:
        self._sim = sim
        self.name = name
        dof = int(attrs.get("mock_dof", 6))
        meta = KNOWN_ASSETS.get(str(attrs.get("asset", "")), {})
        configured_names = tuple(meta.get("joint_names", ()))
        if attrs.get("joint_names"):
            # like Isaac: an explicit joint subset defines the arm's DOFs
            configured_names = tuple(attrs["joint_names"])
            dof = len(configured_names)
        self._joint_names = (
            configured_names
            if len(configured_names) == dof
            else tuple(f"joint{index + 1}" for index in range(dof))
        )
        self._drive_stiffness = expand_drive_gain(
            asset_default_gain(attrs, meta, "drive_stiffness"),
            "drive_stiffness", dof, self._joint_names,
        )
        self._drive_damping = expand_drive_gain(
            asset_default_gain(attrs, meta, "drive_damping"),
            "drive_damping", dof, self._joint_names,
        )
        if (
            not attrs.get("joint_names")
            and not meta.get("joint_names")
            and (self._drive_stiffness is not None or self._drive_damping is not None)
        ):
            _log_unrestricted_gains(name, self._joint_names)
        raw_acceleration_limit = attrs.get("max_joint_deg_s2")
        self._max_joint_acceleration_rad_s2 = (
            math.radians(float(raw_acceleration_limit))
            if raw_acceleration_limit is not None
            else None
        )
        self._lock = threading.Lock()
        initial_deg = attrs.get("initial_joint_positions_deg")
        if initial_deg is not None and len(initial_deg) != dof:
            raise ValueError(
                f"initial_joint_positions_deg needs {dof} values, got {len(initial_deg)}"
            )
        # The mock has no joint kinds, so every joint (a rail's too) is a
        # revolute joint here: a rail value reads back unchanged through the
        # degree scale, but the mm conversion is not exercised in mock mode.
        self._start = (
            [math.radians(float(v)) for v in initial_deg]
            if initial_deg is not None
            else [0.0] * dof
        )
        self._target = list(self._start)
        self._t0 = time.monotonic()
        self._trajectory_callback_name = f"arm_trajectory_{id(self)}"
        self._trajectory: tuple[JointTrajectoryPoint, ...] = ()
        self._trajectory_index = 0
        self._trajectory_elapsed_s = 0.0
        self._trajectory_future: Future[None] | None = None
        self._trajectory_attached = False

    def joint_names(self) -> tuple[str, ...]:
        return self._joint_names

    def _positions_at(self, now: float) -> list[float]:
        out = []
        dt = max(0.0, now - self._t0)
        for s, t in zip(self._start, self._target):
            delta = t - s
            travel = self.SPEED * dt
            if abs(delta) <= travel:
                out.append(t)
            else:
                out.append(s + math.copysign(travel, delta))
        return out

    def get_joint_positions(self) -> list[float]:
        with self._lock:
            return self._positions_at(time.monotonic())

    def _positions_on_sim_thread(self) -> list[float]:
        return self.get_joint_positions()

    def set_joint_targets(self, positions: list[float]) -> None:
        with self._lock:
            now = time.monotonic()
            self._start = self._positions_at(now)
            if len(positions) != len(self._start):
                raise ValueError(
                    f"expected {len(self._start)} joint positions, got {len(positions)}"
                )
            self._target = list(positions)
            self._t0 = now

    def start_trajectory(self, points: Sequence[JointTrajectoryPoint]) -> Future[None]:
        if not points:
            raise ValueError("trajectory must contain at least one point")
        trajectory = tuple(points)
        previous_time = -1.0
        for point in trajectory:
            if not math.isfinite(point.time_s) or point.time_s < 0.0:
                raise ValueError(
                    "trajectory point times must be finite and non-negative"
                )
            if point.time_s <= previous_time:
                raise ValueError("trajectory point times must strictly increase")
            if len(point.positions) != len(self._joint_names):
                raise ValueError(
                    f"expected {len(self._joint_names)} joint positions, "
                    f"got {len(point.positions)}"
                )
            if not all(math.isfinite(value) for value in point.positions):
                raise ValueError("trajectory joint positions must be finite")
            previous_time = point.time_s

        future: Future[None] = Future()

        def _start() -> None:
            if self._trajectory_attached:
                raise RuntimeError("another arm trajectory is already active")
            self._trajectory = trajectory
            self._trajectory_index = 0
            self._trajectory_elapsed_s = 0.0
            self._trajectory_future = future
            self._sim._step_callbacks[self._trajectory_callback_name] = (
                self._on_trajectory_step
            )
            self._trajectory_attached = True

        self._sim.run(_start)
        return future

    def _on_trajectory_step(self, step_size: float) -> None:
        future = self._trajectory_future
        if future is None or future.done():
            return
        try:
            while (
                self._trajectory_index < len(self._trajectory)
                and self._trajectory[self._trajectory_index].time_s
                <= self._trajectory_elapsed_s + 1e-9
            ):
                self.set_joint_targets(
                    list(self._trajectory[self._trajectory_index].positions)
                )
                self._trajectory_index += 1
            if self._trajectory_index == len(self._trajectory):
                future.set_result(None)
            else:
                self._trajectory_elapsed_s += float(step_size)
        except BaseException as exc:
            future.set_exception(exc)

    def stop_trajectory(self) -> None:
        def _stop() -> None:
            self._sim._step_callbacks.pop(self._trajectory_callback_name, None)
            self._trajectory_attached = False
            with self._lock:
                now = time.monotonic()
                self._start = self._positions_at(now)
                self._target = list(self._start)
                self._t0 = now
            if self._trajectory_future is not None:
                self._trajectory_future.cancel()
            self._trajectory = ()
            self._trajectory_future = None

        self._sim.run(_stop)

    def is_moving(self) -> bool:
        with self._lock:
            pos = self._positions_at(time.monotonic())
            return any(abs(p - t) > 1e-9 for p, t in zip(pos, self._target))

    def stop(self) -> None:
        self.stop_trajectory()

    def drive_gains(self):
        return self._drive_stiffness, self._drive_damping

    def set_drive_gains(self, stiffness, damping) -> None:
        self._drive_stiffness = list(stiffness) if stiffness is not None else None
        self._drive_damping = list(damping) if damping is not None else None

    def dynamics_metadata(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "source": "mock-linear-arm",
            "joint_names": list(self._joint_names),
            "max_velocity_rad_s": [self.SPEED] * len(self._joint_names),
        }
        if self._drive_stiffness is not None:
            result["drive_stiffness"] = list(self._drive_stiffness)
        if self._drive_damping is not None:
            result["drive_damping"] = list(self._drive_damping)
        if self._max_joint_acceleration_rad_s2 is not None:
            result["max_acceleration_rad_s2"] = [
                self._max_joint_acceleration_rad_s2
            ] * len(self._joint_names)
        return result

    def get_end_pose(self):
        # a fixed, deterministic pose for testing
        return ((0.3, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0))

    def capture_state(self):
        with self._lock:
            positions = self._positions_at(time.monotonic())
            velocities = [
                (
                    0.0
                    if math.isclose(position, target)
                    else math.copysign(self.SPEED, target - position)
                )
                for position, target in zip(positions, self._target)
            ]
            return (
                positions,
                velocities,
                list(self._target),
                (0.3, 0.0, 0.3),
                (1.0, 0.0, 0.0, 0.0),
            )


GRIPPER_OPEN_WIDTH_M = 0.085
GRIPPER_HOLDING_SETTLE_S = 0.25
GRIPPER_DRIVE_STIFFNESS = 30.0
GRIPPER_DRIVE_DAMPING = 1.0
GRIPPER_COUPLED_JOINTS = (
    "right_outer_knuckle_joint",
    "left_inner_finger_joint",
    "right_inner_finger_joint",
    "left_inner_finger_knuckle_joint",
    "right_inner_finger_knuckle_joint",
)


class GripperHandle:
    def jaw_limits(self) -> tuple[float, float]:
        """Return raw actuator positions as (fully open, fully closed)."""
        raise NotImplementedError

    def jaw_unit(self) -> str:
        raise NotImplementedError

    def get_jaw(self) -> float:
        raise NotImplementedError

    def set_jaw(self, position: float) -> None:
        raise NotImplementedError

    def open(self) -> None:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def is_moving(self) -> bool:
        raise NotImplementedError

    def is_holding(self) -> bool:
        raise NotImplementedError

    def capture_state(self) -> tuple[float, float]:
        """Return policy command and observation state in the gripper's mode."""
        raise NotImplementedError

    def set_drive_gains(self, stiffness: float, damping: float) -> None:
        """Sim thread: new finger drive gains. Grippers without drives ignore it."""

    def collision_pieces(
        self, position: Sequence[float], quat_wxyz: Sequence[float]
    ) -> list[tuple[str, Any, Any]]:
        """(link name, vertices m, faces) of a joint-name gripper's links (those
        below its arm's end effector link) as they are now, in the gripper's
        Viam frame: `position` and `quat_wxyz` from the end effector. Empty for
        other grippers."""
        return []


class IsaacGripperHandle(GripperHandle):
    def __init__(
        self,
        sim: SimManager,
        articulation,
        drive_joint: str,
        open_position: float,
        closed_position: float,
        holding_tolerance: float,
        *,
        binary: bool = False,
        position_unit: str = "rad",
        minimum_grasp_closure: float = 0.0,
        drive_stiffness: float = GRIPPER_DRIVE_STIFFNESS,
        drive_damping: float = GRIPPER_DRIVE_DAMPING,
        coupled_drive_joints: Sequence[str] = (),
        drive_coupled: bool = False,
        contact_view: Any = None,
        contact_dt: float = 1.0 / 60.0,
    ) -> None:
        if math.isclose(open_position, closed_position):
            raise ValueError("gripper open and closed positions must differ")
        self._sim = sim
        self._art = articulation
        self._open = open_position
        self._closed = closed_position
        self._holding_tolerance = holding_tolerance
        self._binary = binary
        self._position_unit = position_unit
        self._minimum_grasp_closure = minimum_grasp_closure
        self._drive_stiffness = drive_stiffness
        self._drive_damping = drive_damping
        self._contact_view = contact_view
        self._contact_dt = contact_dt
        self._last_contact_forces = (0.0, 0.0)
        self._max_contact_forces = (0.0, 0.0)
        self._contact_forces_error: str | None = None
        self._progress_epsilon = max(
            abs(closed_position - open_position) / 100.0,
            holding_tolerance / 2.0,
        )
        self._drive_joint = drive_joint
        self._coupled_drive_joints = tuple(coupled_drive_joints)
        self._drive_coupled = drive_coupled
        names = list(articulation.dof_names)
        self.refresh_dofs()
        self._target: float | None = None
        self._has_progressed = False
        self._best_gap: float | None = None
        self._last_progress_sim_time: float | None = None
        self._held_latch = False
        self._effort_closing = False
        self._configure_drives(names)
        if contact_view is not None:
            # The close effort must be re-applied every physics substep, not
            # once per rendered frame, so hold strength does not depend on the
            # rendering cadence.
            self._sim.world.add_physics_callback(
                f"gripper_hold_{id(self)}", self._on_physics_step
            )

    def refresh_dofs(self) -> None:
        """Re-resolve the finger joint indices by name (a reset can reorder the
        articulation's DOFs when another arm or gripper is mounted on it)."""
        names = list(self._art.dof_names)
        if self._drive_joint not in names:
            raise ValueError(
                f"gripper joint {self._drive_joint!r} not found in articulation "
                f"dof_names: {names}"
            )
        self._index = names.index(self._drive_joint)
        self._measure_indices = [self._index] + [
            names.index(name) for name in self._coupled_drive_joints if name in names
        ]
        # Mimic-coupled fingers (Robotiq, Lite6) follow the drive joint; independent
        # ones (Franka hand) need the same target driven on each.
        self._drive_indices = (
            list(self._measure_indices) if self._drive_coupled else [self._index]
        )

    def _configure_drives(self, names: Sequence[str]) -> None:
        indices = [
            names.index(name) for name in GRIPPER_COUPLED_JOINTS if name in names
        ]
        try:
            import numpy as np

            controller = self._art.get_articulation_controller()
            kps, kds = controller.get_gains()
            kps = np.array(kps, dtype=float).copy()
            kds = np.array(kds, dtype=float).copy()
            for index in indices:
                kps[index] = 0.0
                kds[index] = 0.1
            for index in self._drive_indices:
                kps[index] = self._drive_stiffness
                kds[index] = self._drive_damping
            controller.set_gains(kps=kps, kds=kds)
        except Exception as exc:
            raise RuntimeError("could not configure gripper joint drives") from exc

    def set_drive_gains(self, stiffness: float, damping: float) -> None:
        self._drive_stiffness = stiffness
        self._drive_damping = damping
        if not self._effort_closing:  # a hold re-applies them when it ends
            self._set_drive_gains(stiffness, damping)

    def _set_drive_gains(self, stiffness: float, damping: float) -> None:
        import numpy as np

        controller = self._art.get_articulation_controller()
        kps, kds = controller.get_gains()
        kps = np.array(kps, dtype=float).copy()
        kds = np.array(kds, dtype=float).copy()
        for index in self._drive_indices:
            kps[index] = stiffness
            kds[index] = damping
        controller.set_gains(kps=kps, kds=kds)

    def jaw_limits(self) -> tuple[float, float]:
        return self._open, self._closed

    def jaw_unit(self) -> str:
        return self._position_unit

    def _mean_jaw_position(self) -> float:
        positions = [
            float(value)
            for value in self._art.get_joint_positions(
                joint_indices=self._measure_indices
            )
        ]
        return sum(positions) / len(positions)

    def get_jaw(self) -> float:
        return self._sim.run(self._mean_jaw_position)

    def _contact_forces(self) -> tuple[float, float] | None:
        contact_view = getattr(self, "_contact_view", None)
        if contact_view is None:
            return None
        import numpy as np

        try:
            forces = contact_view.get_contact_force_matrix(dt=self._contact_dt)
        except Exception as e:
            # The PhysX tensor backend can refuse the read (for example
            # "Failed to get contact force matrix from backend"). Degrade to the
            # last known forces so IsMoving, stall detection and the physics
            # step keep running; with no fresh forces a grip is not firm.
            if self._contact_forces_error is None:
                LOGGER.warning(
                    "gripper contact forces unavailable (%s); using last known "
                    "forces",
                    e,
                )
            self._contact_forces_error = str(e)
            return self._last_contact_forces
        self._contact_forces_error = None
        if forces is None:
            return None
        if hasattr(forces, "detach"):
            forces = forces.detach().cpu().numpy()
        elif hasattr(forces, "numpy"):
            forces = forces.numpy()
        values = np.asarray(forces, dtype=float)
        if values.shape[0] != 2:
            raise RuntimeError(
                f"expected two finger contact sensors, got {values.shape}"
            )
        magnitudes = np.linalg.norm(values, axis=-1).sum(axis=1)
        current = float(magnitudes[0]), float(magnitudes[1])
        self._last_contact_forces = current
        self._max_contact_forces = tuple(
            max(previous, value)
            for previous, value in zip(self._max_contact_forces, current)
        )
        return current

    def contact_force_summary(self) -> dict[str, Any] | None:
        if self._contact_view is None:
            return None

        def read() -> dict[str, list[float]]:
            current = self._contact_forces() or self._last_contact_forces
            summary: dict[str, Any] = {
                "contact_force_n": list(current),
                "max_contact_force_n": list(self._max_contact_forces),
            }
            if self._contact_forces_error is not None:
                summary["contact_forces_error"] = self._contact_forces_error
            return summary

        return self._sim.run(read)

    def _apply_close_effort(self) -> None:
        import numpy as np

        direction = 1.0 if self._closed > self._open else -1.0
        self._art.apply_action(
            self._sim._isaac.ArticulationAction(
                joint_efforts=np.full(
                    len(self._drive_indices), direction * GRIPPER_HOLD_FORCE_N
                ),
                joint_indices=self._drive_indices,
            )
        )


    def _start_effort_close(self) -> None:
        def apply() -> None:
            initial_gap = abs(self._closed - self._mean_jaw_position())
            self._set_drive_gains(0.0, 0.0)
            self._target = self._closed
            self._has_progressed = False
            self._best_gap = initial_gap
            self._last_progress_sim_time = self._sim_time()
            self._held_latch = False
            self._last_contact_forces = (0.0, 0.0)
            self._max_contact_forces = (0.0, 0.0)
            self._effort_closing = True
            self._apply_close_effort()

        self._sim.run(apply)

    def _on_physics_step(self, _step_size: float) -> None:
        if self._effort_closing:
            self._apply_close_effort()
            if not self._held_latch:
                self._gap_and_stall()

    def set_jaw(self, position: float) -> None:
        import numpy as np

        low, high = sorted((self._open, self._closed))
        target = min(max(float(position), low), high)

        def apply() -> None:
            initial_gap = abs(target - self._mean_jaw_position())
            self._effort_closing = False
            self._set_drive_gains(self._drive_stiffness, self._drive_damping)
            self._art.apply_action(
                self._sim._isaac.ArticulationAction(
                    joint_positions=np.full(
                        len(self._drive_indices), target, dtype=float
                    ),
                    joint_efforts=np.zeros(len(self._drive_indices), dtype=float),
                    joint_indices=self._drive_indices,
                )
            )
            self._target = target
            self._has_progressed = False
            self._best_gap = initial_gap
            self._last_progress_sim_time = self._sim_time()
            self._held_latch = False
            self._last_contact_forces = (0.0, 0.0)
            self._max_contact_forces = (0.0, 0.0)

        self._sim.run(apply)

    def open(self) -> None:
        self.set_jaw(self._open)

    def close(self) -> None:
        if self._contact_view is None:
            self.set_jaw(self._closed)
        else:
            self._start_effort_close()

    def stop(self) -> None:
        # viam-server calls Stop when the session that sent Grab ends; a settled
        # grip has nothing to stop, and re-targeting the jaw where it stalled
        # would drop both the squeeze and the holding latch.
        if self.is_holding():
            return
        self.set_jaw(self.get_jaw())

    def _sim_time(self) -> float:
        if self._sim.mock:
            return self._sim._mock_sim_time_s
        return float(self._sim.world.current_time)

    def _gap_and_stall(self) -> tuple[float, bool]:
        if self._target is None:
            return 0.0, False
        measured = self._mean_jaw_position()
        gap = abs(self._target - measured)
        if self._best_gap is None or gap < self._best_gap - self._progress_epsilon:
            if self._best_gap is not None:
                self._has_progressed = True
            self._best_gap = gap
            self._last_progress_sim_time = self._sim_time()
        closure = abs(measured - self._open) / abs(self._closed - self._open)
        contact_view = getattr(self, "_contact_view", None)
        position_stalled = (
            contact_view is None
            and math.isclose(self._target, self._closed)
            and self._has_progressed
            and self._last_progress_sim_time is not None
            and self._sim_time() - self._last_progress_sim_time
            >= GRIPPER_HOLDING_SETTLE_S
            and gap > self._holding_tolerance
            and closure >= self._minimum_grasp_closure
        )
        force_stalled = False
        if contact_view is not None and math.isclose(self._target, self._closed):
            self._contact_forces()
            bilateral = all(
                force >= GRIPPER_CONTACT_FORCE_N for force in self._max_contact_forces
            )
            if bilateral and closure >= self._minimum_grasp_closure:
                force_stalled = True
        contact_settled = position_stalled or force_stalled
        if gap <= self._holding_tolerance:
            self._held_latch = False
        elif contact_settled:
            self._held_latch = True
        return gap, contact_settled

    def is_moving(self) -> bool:
        def check() -> bool:
            gap, stalled = self._gap_and_stall()
            return (
                gap > self._holding_tolerance and not stalled and not self._held_latch
            )

        return self._sim.run(check)

    def is_holding(self) -> bool:
        def check() -> bool:
            gap, _stalled = self._gap_and_stall()
            return gap > self._holding_tolerance and self._held_latch

        return self._sim.run(check)

    _stage_arm: Any = None  # a joint-name gripper's arm
    _stage_links: list | None = None

    def collision_pieces(self, position, quat_wxyz):
        arm = self._stage_arm
        if arm is None or arm._ee is None:
            return []
        import numpy as np

        from .stage_geometry import hand_links, matrix_from_pose, moved, planning_pieces

        def _read():
            from pxr import UsdGeom

            isaac = self._sim._isaac
            root = isaac.get_prim_at_path(arm._prim_path)
            meters = UsdGeom.GetStageMetersPerUnit(root.GetStage())
            if self._stage_links is None:  # each link's collision triangles, in its own frame
                stage = root.GetStage()
                self._stage_links = [
                    (path.rsplit("/", 1)[-1], isaac.SingleXFormPrim(path), piece)
                    for path in hand_links(root, str(arm._ee.prim_path))
                    if (piece := planning_pieces(stage.GetPrimAtPath(path)))
                ]
            # stage units throughout, meters out: the frame offset is meters
            frame = matrix_from_pose(*_pose_floats(arm._ee.get_world_pose()))
            offset = matrix_from_pose([v / meters for v in position], quat_wxyz)
            to_frame = np.linalg.inv(frame @ offset)
            return [
                (
                    name,
                    moved(to_frame @ matrix_from_pose(*_pose_floats(prim.get_world_pose())), vertices) * meters,
                    faces,
                )
                for name, prim, (vertices, faces) in self._stage_links
            ]

        return self._sim.run(_read)

    def capture_state(self) -> tuple[float, float]:
        measured = float(self._art.get_joint_positions(joint_indices=[self._index])[0])
        target = measured if self._target is None else self._target
        span = self._closed - self._open
        normalize = lambda value: min(max((value - self._open) / span, 0.0), 1.0)
        command = normalize(target)
        if self._binary:
            state = float(command >= 0.5)
            return state, state
        return command, normalize(measured)


class MockGripperHandle(GripperHandle):
    def __init__(self, name: str, attrs: dict[str, Any], arm: ArmHandle) -> None:
        self.name = name
        self._arm = arm
        meta = gripper_meta(attrs)
        self._position_unit = str(meta.get("position_unit", "rad"))
        self._binary = str(meta.get("gripper_mode", "position")) == "binary"
        if "open_deg" in meta:
            self._open = math.radians(float(attrs.get("open_deg", meta["open_deg"])))
            self._closed = math.radians(
                float(attrs.get("closed_deg", meta["closed_deg"]))
            )
            self._holding_tolerance = math.radians(
                float(attrs.get("holding_tolerance_deg", 2.0))
            )
        else:
            self._open = float(attrs.get("open_position", meta["open_position"]))
            self._closed = float(attrs.get("closed_position", meta["closed_position"]))
            self._holding_tolerance = float(
                attrs.get("holding_tolerance_m", meta["holding_tolerance"])
            )
        if math.isclose(self._open, self._closed):
            raise ValueError("gripper open and closed positions must differ")
        width = attrs.get("mock_object_width_m")
        self._object_width = None if width is None else float(width)
        self._open_width = float(meta.get("open_width_m", GRIPPER_OPEN_WIDTH_M))
        self._minimum_grasp_closure = float(meta.get("minimum_grasp_closure", 0.0))
        self._speed = abs(self._closed - self._open) * 2.0
        self._lock = threading.Lock()
        self._start = self._open
        self._target = self._open
        self._started = time.monotonic()

    def _contact_position(self) -> float:
        if self._object_width is None:
            return self._closed
        width = min(max(self._object_width, 0.0), self._open_width)
        fraction = 1.0 - width / self._open_width
        return self._open + fraction * (self._closed - self._open)

    def _effective_target(self) -> float:
        span = self._closed - self._open
        closure = (self._target - self._open) / span
        if closure <= 0.0:
            return self._target
        contact = (self._contact_position() - self._open) / span
        return self._open + min(closure, contact) * span

    def _jaw_at(self, now: float) -> float:
        target = self._effective_target()
        delta = target - self._start
        travel = min(self._speed * max(0.0, now - self._started), abs(delta))
        if travel >= abs(delta):
            return target
        return self._start + math.copysign(travel, delta)

    def jaw_limits(self) -> tuple[float, float]:
        return self._open, self._closed

    def jaw_unit(self) -> str:
        return self._position_unit

    def get_jaw(self) -> float:
        with self._lock:
            return self._jaw_at(time.monotonic())

    def set_jaw(self, position: float) -> None:
        low, high = sorted((self._open, self._closed))
        target = min(max(float(position), low), high)
        with self._lock:
            now = time.monotonic()
            self._start = self._jaw_at(now)
            self._target = target
            self._started = now

    def open(self) -> None:
        self.set_jaw(self._open)

    def close(self) -> None:
        self.set_jaw(self._closed)

    def stop(self) -> None:
        self.set_jaw(self.get_jaw())

    def is_moving(self) -> bool:
        with self._lock:
            return abs(self._jaw_at(time.monotonic()) - self._effective_target()) > 1e-9

    def is_holding(self) -> bool:
        with self._lock:
            measured = self._jaw_at(time.monotonic())
            at_contact = abs(measured - self._effective_target()) <= 1e-9
            span = self._closed - self._open
            closure = abs(measured - self._open) / abs(span)
            blocked = abs(self._target - measured) > self._holding_tolerance
            return at_contact and blocked and closure >= self._minimum_grasp_closure

    def capture_state(self) -> tuple[float, float]:
        with self._lock:
            measured = self._jaw_at(time.monotonic())
            span = self._closed - self._open
            normalize = lambda value: min(max((value - self._open) / span, 0.0), 1.0)
            command = normalize(self._target)
            if self._binary:
                state = float(command >= 0.5)
                return state, state
            return command, normalize(measured)


class SuctionGripperHandle(GripperHandle):
    """A vacuum cup. close() welds the dynamic prop under the cup to the cup's
    parent link with a fixed joint; open() removes the weld. It reuses the
    GripperHandle jaw interface with a 0 (released) .. 1 (attached) "jaw", so
    the gripper resource's open/grab/inputs paths need no second code path."""

    # how far inside the cup tip a prop surface may sit and still count
    PENETRATION_M = 0.002

    def __init__(self, sim: SimManager, name: str, attrs: dict[str, Any]) -> None:
        self._sim = sim
        self.name = name
        self._params = suction_params(attrs)
        self._held: str | None = None
        self._payload_unknown = False

    def update_pick_limits(self, attrs: dict[str, Any]) -> None:
        """Reconfigure: reach and payload are only read at grab time, so they
        apply live. The cup's size and mount are authored into the stage and
        keep their original values (the cached-handle warning says to restart)."""
        params = suction_params(attrs)
        for key in ("reach_m", "max_payload_kg"):
            self._params[key] = params[key]

    def cup_geometry(self) -> tuple[float, float]:
        """(radius, height) in meters of the cup as authored."""
        return self._params["cup_radius_m"], self._params["cup_height_m"]

    # -- per-backend hooks ---------------------------------------------------
    def _exec(self, fn: Callable[[], Any]) -> Any:
        return self._sim.run(fn)

    def _tip_pose(self):
        """Sim thread: the cup tip's world position and tool orientation."""
        raise NotImplementedError

    def _target_body(self, prop: str, spec: dict[str, Any]) -> str | None:
        """Sim thread: the prim path of the prop's dynamic rigid body, or None
        if it has no rigid body or is kinematic."""
        raise NotImplementedError

    def _body_mass(self, body: str, spec: dict[str, Any]) -> float | None:
        """Sim thread: the body's mass in kg, None if unknown."""
        raise NotImplementedError

    def _weld(self, prop: str, body: str) -> None:
        raise NotImplementedError

    def _unweld(self) -> None:
        raise NotImplementedError

    # -- gripper interface ---------------------------------------------------
    def jaw_limits(self) -> tuple[float, float]:
        return 0.0, 1.0

    def jaw_unit(self) -> str:
        return ""  # binary: there is no jaw position to report

    def get_jaw(self) -> float:
        return 1.0 if self._held else 0.0

    def set_jaw(self, position: float) -> None:
        if position >= 0.5:
            self.close()
        else:
            self.open()

    def open(self) -> None:
        self._exec(self._release)

    def stop(self) -> None:
        self.open()

    def close(self) -> None:
        self._exec(self._grab)

    def is_moving(self) -> bool:
        return False

    def is_holding(self) -> bool:
        return self._held is not None

    def capture_state(self) -> tuple[float, float]:
        value = 1.0 if self._held else 0.0
        return value, value

    def holding_meta(self) -> dict[str, Any]:
        return {
            "held_prop": self._held or "",
            # a max_payload_kg is set but the held prop's mass is not known
            "payload_unknown": bool(self._held) and self._payload_unknown,
        }

    def before_world_reset(self, user: bool = False) -> None:
        """Sim thread (or the mock): drop any attachment before a reset; a
        joint to a respawned prop would yank it."""
        self._release()

    def release_prop(self, prop: str) -> None:
        """Sim thread (or the mock): let go of ``prop`` if it is the held one,
        before something teleports it."""
        if self._held == prop:
            LOGGER.info(
                "gripper %r: releasing %r before it is moved", self.name, prop
            )
            self._release()

    # -- sim thread ----------------------------------------------------------
    def _release(self) -> None:
        if self._held is not None:
            self._unweld()
            self._held = None
            self._payload_unknown = False

    def _grab(self) -> None:
        if self._held is None:
            found = self._find_prop()
            if found is not None:
                prop, body, payload_unknown = found
                self._weld(prop, body)
                self._held = prop
                self._payload_unknown = payload_unknown

    def _find_prop(self) -> tuple[str, str, bool] | None:
        """(prop, rigid body path, payload_unknown) for the free rigid prop
        whose collider box the cup axis enters nearest the tip: the entry
        surface is between 2 mm inside the tip and reach_m past it, and the
        prop is within max_payload_kg."""
        from .spatial import quat_conj, quat_rotate

        tip, tool = self._tip_pose()
        axis = quat_rotate(tool, (0.0, 0.0, 1.0))
        limit = self._params["max_payload_kg"]
        reach = self._params["reach_m"]
        best: tuple[tuple[float, str], str, str, bool] | None = None
        for prop, spec in self._sim._prop_specs.items():
            if spec.get("fixed"):
                continue
            body = self._target_body(prop, spec)
            if body is None:
                continue
            mass = self._body_mass(body, spec)
            if limit is not None and mass is not None and mass > limit:
                continue
            collider = self._sim._obstacle_collider(prop, f"/World/{prop}", spec)
            half = _box_half_extents(collider)
            if half is None:
                continue
            position, orientation = self._sim._obstacle_pose(prop, f"/World/{prop}")
            inverse = quat_conj(orientation)
            centre = quat_rotate(orientation, collider.center_m)
            origin = quat_rotate(
                inverse, tuple(tip[i] - position[i] - centre[i] for i in range(3))
            )
            direction = quat_rotate(inverse, axis)
            lo, hi = -math.inf, math.inf
            for i in range(3):  # slab test of the cup axis against the prop's box
                if abs(direction[i]) < 1e-9:
                    if abs(origin[i]) > half[i]:
                        hi = -math.inf
                    continue
                t1 = (-half[i] - origin[i]) / direction[i]
                t2 = (half[i] - origin[i]) / direction[i]
                lo, hi = max(lo, min(t1, t2)), min(hi, max(t1, t2))
            # lo is where the axis enters the box: that surface, not an
            # interior point of a big collider, is what the cup meets
            if lo > hi or not -self.PENETRATION_M <= lo <= reach:
                continue
            key = (round(lo, 6), prop)  # nearest entry; ties go to the name
            if best is None or key < best[0]:
                best = (key, prop, body, limit is not None and mass is None)
        return best[1:] if best else None


def _box_half_extents(collider: Any) -> tuple[float, float, float] | None:
    """Half sizes of the box the cup tests against. A sphere or capsule is
    treated as its bounding box."""
    if collider is None:
        return None
    dims = collider.dims_m
    if collider.kind == "box":
        return (dims[0] / 2.0, dims[1] / 2.0, dims[2] / 2.0)
    if collider.kind == "sphere":
        return (dims[0], dims[0], dims[0])
    if collider.kind == "capsule":
        return (dims[0], dims[0], dims[1] / 2.0)
    return None


class MockSuctionGripperHandle(SuctionGripperHandle):
    """Offline suction: the cup rides the mock arm's fixed end pose, and the
    attachment is bookkeeping (mock props do not follow the arm)."""

    def __init__(
        self, sim: SimManager, name: str, attrs: dict[str, Any], arm: ArmHandle
    ) -> None:
        super().__init__(sim, name, attrs)
        self._arm = arm

    def _exec(self, fn: Callable[[], Any]) -> Any:
        return fn()  # mock mode has no sim thread

    def _tip_pose(self):
        from .spatial import quat_from_euler_deg, quat_mul, quat_rotate

        position, rotation = self._arm.get_end_pose()
        local = quat_from_euler_deg(*self._params["local_orientation_rpy_deg"])
        x, y, z = self._params["local_position"]
        cup = quat_rotate(local, (0.0, 0.0, self._params["cup_height_m"]))
        shift = quat_rotate(rotation, (x + cup[0], y + cup[1], z + cup[2]))
        return (
            tuple(position[i] + shift[i] for i in range(3)),
            quat_mul(rotation, local),
        )

    def _target_body(self, prop: str, spec: dict[str, Any]) -> str | None:
        """A cube prop is a rigid body. A usd prop is one only when it says so
        (``rigid_body: true``) or has a ``mass`` (Isaac needs a RigidBodyAPI
        root to apply one); ``kinematic: true`` marks a kinematic body."""
        if spec.get("kinematic"):
            return None
        if str(spec.get("type", "cube")) == "cube":
            return f"/World/{prop}"
        if spec.get("rigid_body") or spec.get("mass") is not None:
            return f"/World/{prop}"
        return None

    def _body_mass(self, body: str, spec: dict[str, Any]) -> float | None:
        mass = spec.get("mass")
        return None if mass is None else float(mass)

    def _weld(self, prop: str, body: str) -> None:
        pass

    def _unweld(self) -> None:
        pass


class IsaacSuctionGripperHandle(SuctionGripperHandle):
    def __init__(
        self,
        sim: SimManager,
        name: str,
        attrs: dict[str, Any],
        arm: "IsaacArmHandle",
        parent_prim: str,
        cup_path: str,
    ) -> None:
        super().__init__(sim, name, attrs)
        self._arm = arm
        self._parent = parent_prim
        self._cup = cup_path
        self._joint_path = f"{cup_path}/AttachJoint"

    def _tip_pose(self):
        from .spatial import quat_rotate

        # reset_xform_properties=False: the default rewrites the prim's xform
        # ops, a stage edit that makes PhysX drop the cup's collider while
        # playing and invalidates every tensor view (the next prop read fails)
        position, rotation = _pose_floats(
            self._sim._isaac.SingleXFormPrim(
                self._cup, reset_xform_properties=False
            ).get_world_pose()
        )
        shift = quat_rotate(rotation, (0.0, 0.0, self._params["cup_height_m"]))
        return tuple(position[i] + shift[i] for i in range(3)), tuple(rotation)

    def _target_body(self, prop: str, spec: dict[str, Any]) -> str | None:
        """The prop prim if it is a rigid body, else the one descendant that
        is; None for scenery, several candidate bodies, or a kinematic body.
        A joint to a prim that is not a rigid body can anchor to the world."""
        from pxr import Usd, UsdPhysics

        root = self._sim._isaac.get_prim_at_path(f"/World/{prop}")
        if root is None or not root.IsValid():
            return None
        if root.HasAPI(UsdPhysics.RigidBodyAPI):
            body = root
        else:
            bodies = [
                p
                for p in Usd.PrimRange(root)
                if p != root and p.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            if len(bodies) != 1:
                return None
            body = bodies[0]
        kinematic = UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get()
        return None if kinematic else str(body.GetPath())

    def _body_mass(self, body: str, spec: dict[str, Any]) -> float | None:
        from pxr import UsdPhysics

        prim = self._sim._isaac.get_prim_at_path(body)
        if prim.HasAPI(UsdPhysics.MassAPI):
            mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
            if mass is not None and mass > 0.0:  # 0 means "computed from density"
                return float(mass)
        mass = spec.get("mass")
        return None if mass is None else float(mass)

    def _weld(self, prop: str, body: str) -> None:
        from pxr import Gf, Sdf, UsdPhysics

        from .spatial import pose_in_frame

        isaac = self._sim._isaac
        link_position, link_rotation = _pose_floats(
            isaac.SingleXFormPrim(
                self._parent, reset_xform_properties=False
            ).get_world_pose()
        )
        if body == f"/World/{prop}":
            body_position, body_rotation = self._sim._obstacle_pose(prop, body)
        else:
            body_position, body_rotation = _pose_floats(
                isaac.SingleXFormPrim(
                    body, reset_xform_properties=False
                ).get_world_pose()
            )
        # the body's pose in the link frame, so nothing jumps when the joint appears
        local_position, local_rotation = pose_in_frame(
            tuple(link_position),
            tuple(link_rotation),
            tuple(body_position),
            tuple(body_rotation),
        )
        stage = isaac.get_prim_at_path(self._parent).GetStage()
        joint = UsdPhysics.FixedJoint.Define(stage, self._joint_path)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(self._parent)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(body)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*local_position))
        joint.CreateLocalRot0Attr(
            Gf.Quatf(local_rotation[0], Gf.Vec3f(*local_rotation[1:]))
        )
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        # the arm is an articulation; Isaac's own surface gripper keeps its
        # weld out of the articulation tree the same way
        joint.CreateExcludeFromArticulationAttr(True)

    def _unweld(self) -> None:
        stage = self._sim._isaac.get_prim_at_path(self._parent).GetStage()
        stage.RemovePrim(self._joint_path)


class IsaacNativeSuctionGripperHandle(IsaacSuctionGripperHandle):
    """The same cup on Isaac's own ``isaacsim.robot.surface_gripper``: a
    SurfaceGripper prim whose attachment-point joint (body0 = the arm link) the
    extension finds a part for, welds on Close and releases on Open. This class
    only commands it and reads its status and gripped objects back."""

    def __init__(self, sim, name, attrs, arm, parent_prim, cup_path, view) -> None:
        super().__init__(sim, name, attrs, arm, parent_prim, cup_path)
        self._view = view
        self._pending: tuple[float, float] | None = None  # (sim s, wall s) at Close
        self._opening: tuple[float, float] | None = None  # (sim s, wall s) at Open
        self._regrab = False  # a Grab arrived while an Open was still pending
        self._checked: str | None = None  # the held prop whose payload was checked

    def update_pick_limits(self, attrs: dict[str, Any]) -> None:
        super().update_pick_limits(attrs)
        params = suction_params(attrs)
        for key in ("coaxial_force_limit_n", "shear_force_limit_n"):
            self._params[key] = params[key]
        self._exec(self._push_properties)

    def _push_properties(self) -> None:
        """Sim thread: reach_m and the force limits onto the SurfaceGripper."""
        unbreakable = SUCTION_UNBREAKABLE_N
        self._view.set_surface_gripper_properties(
            max_grip_distance=[self._params["reach_m"]],
            coaxial_force_limit=[self._params["coaxial_force_limit_n"] or unbreakable],
            shear_force_limit=[self._params["shear_force_limit_n"] or unbreakable],
            retry_interval=[SUCTION_RETRY_INTERVAL_S],
        )

    # -- reading the extension -----------------------------------------------
    @property
    def _gripper_path(self) -> str:
        return f"{self._cup}/SurfaceGripper"

    def _interface(self) -> Any:
        """The extension's C++ interface. Isaac 5.0's GripperView has the status
        and action methods but lacks 5.1's get_gripped_objects, so only that
        read falls back to the per-path interface call."""
        iface = getattr(self, "_iface", None)
        if iface is None:
            iface = self._iface = _surface_gripper_binding("acquire_surface_gripper_interface").acquire_surface_gripper_interface()
        return iface

    def _status(self) -> str:
        if hasattr(self._view, "get_surface_gripper_status"):
            return _surface_gripper_status_name(self._view.get_surface_gripper_status()[0])
        return _surface_gripper_status_name(self._interface().get_gripper_status(self._gripper_path))

    def _gripped_bodies(self) -> list[str]:
        if hasattr(self._view, "get_gripped_objects"):
            gripped = self._view.get_gripped_objects()
            first = gripped[0] if len(gripped) else []
        else:
            first = self._interface().get_gripped_objects(self._gripper_path)
        return [str(first)] if isinstance(first, str) else [str(p) for p in first]

    def _action(self, value: float) -> None:
        if hasattr(self._view, "apply_gripper_action"):
            self._view.apply_gripper_action([value])
        else:
            self._interface().set_gripper_action(self._gripper_path, value)

    def _prop_of(self, body: str) -> str | None:
        for prop in self._sim._prop_specs:
            if body == f"/World/{prop}" or body.startswith(f"/World/{prop}/"):
                return prop
        return None

    def _refresh(self) -> None:
        """Sim thread: bring _held in line with the extension. A hold the cup
        must not keep (not a movable declared prop, or over max_payload_kg) is
        released here, so a refused part reads as nothing held."""
        status = self._status()
        if self._pending is not None and (
            status != "Open" or self._command_consumed(self._pending)
        ):
            self._pending = None
        if self._opening is not None:
            if status == "Open" or self._command_consumed(self._opening):
                self._opening = None
                if self._regrab:
                    # the Close that arrived behind the Open: send it now that
                    # the Open has landed (an action sent behind it is dropped)
                    self._regrab = False
                    if status == "Open" and self._pending is None:
                        self._pending = self._now()
                        self._action(1.0)
                    elif status != "Open":
                        LOGGER.warning(
                            "gripper %r: the Open did not land (status %s); dropping the queued Grab",
                            self.name, status,
                        )
            else:
                # an Open is applied on the next physics step; until then the
                # extension still reads Closed with the part, which is not a hold
                self._held = None
                self._checked = None
                self._payload_unknown = False
                return
        bodies = self._gripped_bodies() if status == "Closed" else []
        if not bodies:
            self._held = None
            self._checked = None
            self._payload_unknown = False
            return
        prop = self._prop_of(bodies[0])
        spec = self._sim._prop_specs.get(prop or "")
        if prop is None or spec is None or spec.get("fixed"):
            LOGGER.info("gripper %r: not holding %r (not a movable prop)", self.name, bodies[0])
            self._open_native()
            return
        if self._checked != prop:
            limit = self._params["max_payload_kg"]
            mass = self._body_mass(bodies[0], spec)
            if self._target_body(prop, spec) is None or (
                limit is not None and mass is not None and mass > limit
            ):
                LOGGER.info("gripper %r: releasing %r (kinematic or over payload)", self.name, prop)
                self._open_native()
                return
            self._checked = prop
            self._payload_unknown = limit is not None and mass is None
        self._held = prop

    def _command_consumed(self, since: tuple[float, float]) -> bool:
        """True once the sim has stepped past a command issued at ``since``
        (sim s, wall s), or given up waiting: a command is applied on a physics
        step, so right after a Close the status can still read Open and right
        after an Open it can still read Closed."""
        sim_s, wall_s = since
        try:
            world = self._sim.world
            stepped = world.current_time - sim_s >= 2.0 * float(world.get_physics_dt())
        except Exception:
            stepped = False
        return stepped or time.monotonic() - wall_s > 1.0

    def _now(self) -> tuple[float, float]:
        try:
            sim_s = float(self._sim.world.current_time)
        except Exception:
            sim_s = 0.0
        return sim_s, time.monotonic()

    def _open_native(self) -> None:
        self._action(-1.0)
        self._pending = None
        self._regrab = False
        self._opening = self._now()
        self._held = None
        self._checked = None
        self._payload_unknown = False

    # -- hooks the base class calls --------------------------------------------
    def _release(self) -> None:
        self._open_native()

    def _grab(self) -> None:
        self._refresh()  # _held may be stale: the extension breaks holds itself
        if self._opening is not None:
            # an Open is still pending; the Close goes out once it lands
            self._regrab = True
        elif self._held is None and self._pending is None:
            status = self._status()
            if status == "Open":
                self._pending = self._now()
                self._action(1.0)
            elif status == "" and not getattr(self, "_warned_unregistered", False):
                # Isaac 5.0 reports "" for a gripper it has not found
                self._warned_unregistered = True
                LOGGER.warning(
                    "gripper %r: the extension reports no status for %s (not registered "
                    "yet?); Grab ignored", self.name, self._gripper_path,
                )

    def release_prop(self, prop: str) -> None:
        self._exec(lambda: self._release_prop(prop))

    def _release_prop(self, prop: str) -> None:
        self._refresh()
        if self._held == prop or any(
            self._prop_of(b) == prop for b in self._gripped_bodies()
        ):
            LOGGER.info("gripper %r: releasing %r before it is moved", self.name, prop)
            self._open_native()

    # -- gripper interface: state comes from the extension -----------------------
    def is_moving(self) -> bool:
        def moving() -> bool:
            self._refresh()
            return self._pending is not None or self._regrab or self._status() == "Closing"

        return bool(self._exec(moving))

    def _synced(self) -> bool:
        self._exec(self._refresh)
        return self._held is not None

    def get_jaw(self) -> float:
        return 1.0 if self._synced() else 0.0

    def is_holding(self) -> bool:
        return self._synced()

    def capture_state(self) -> tuple[float, float]:
        value = 1.0 if self._synced() else 0.0
        return value, value

    def holding_meta(self) -> dict[str, Any]:
        self._synced()
        return super().holding_meta()


def _load_surface_gripper():
    """(GripperView, robot_schema) with the extension enabled. Raises if either
    is missing, which makes the caller fall back to the weld."""
    try:
        from isaacsim.core.utils.extensions import enable_extension
    except ImportError:
        from omni.isaac.core.utils.extensions import enable_extension
    if not enable_extension("isaacsim.robot.surface_gripper"):
        raise RuntimeError("extension isaacsim.robot.surface_gripper did not enable")
    from isaacsim.robot.surface_gripper import GripperView
    from usd.schema.isaac import robot_schema

    # raises ImportError where the binding moved; GripperStatus is not needed
    # here (Isaac 5.0 has no such enum and reports statuses as strings)
    _surface_gripper_binding("acquire_surface_gripper_interface")

    for needed in ("CreateSurfaceGripper", "ApplyAttachmentPointAPI"):
        if not hasattr(robot_schema, needed):
            raise ImportError(f"usd.schema.isaac.robot_schema has no {needed}")
    return GripperView, robot_schema


def _surface_gripper_binding(*needed: str):
    """The extension's C++ binding module. Isaac 6.1 moved it to
    ``surface_gripper/bindings/`` and only re-exports it as a package
    attribute, so ``import ...surface_gripper._surface_gripper`` fails there
    while this form also works on 5.x. Raises ImportError if the binding lacks
    any of ``needed``."""
    from isaacsim.robot.surface_gripper import _surface_gripper

    for name in needed:
        if not hasattr(_surface_gripper, name):
            raise ImportError(f"isaacsim.robot.surface_gripper._surface_gripper has no {name}")
    return _surface_gripper


def _new_gripper_view(view_class, path: str):
    """A GripperView over one prim. The path argument is ``paths`` in the 5.1
    experimental XformPrim; try the older keyword if that is rejected."""
    try:
        return view_class(paths=path)
    except TypeError:
        return view_class(prim_paths_expr=path)


def _surface_gripper_status_name(raw: Any) -> str:
    """'Open' | 'Closing' | 'Closed' from the view's status, whether it is a
    string or the GripperStatus enum / its value."""
    if isinstance(raw, str):
        return raw.capitalize()
    name = getattr(raw, "name", None)
    if name is None:
        name = _surface_gripper_binding("GripperStatus").GripperStatus(raw).name
    return str(name).capitalize()


class CameraHandle:
    def get_rgb(self):
        """Return an (H, W, 3) uint8 numpy array."""
        raise NotImplementedError

    def cosmos_camera(self) -> tuple[str, tuple[int, int]]:
        """Return camera prim and resolution for a dedicated render product."""
        raise NotImplementedError

    def capture_rgb(self):
        """Copy RGB state while already on the sim thread."""
        raise NotImplementedError

    def reconfigure(self, attrs: dict[str, Any]) -> None:
        """Apply live-mutable camera configuration on the simulator thread."""
        raise NotImplementedError

    def get_rgbd(self):
        """(rgb (H, W, 3) uint8, depth (H, W) float32 meters) from one frame."""
        raise NotImplementedError

    def intrinsics(self) -> tuple[float, float, float, float]:
        """(fx, fy, cx, cy) in pixels."""
        raise NotImplementedError


class IsaacCameraHandle(CameraHandle):
    def __init__(self, sim: SimManager, camera) -> None:
        self._sim = sim
        self._cam = camera
        self.last_read = time.monotonic()
        self.paused = False
        self.fresh_from = 0  # first _loop_index at which a read is fresh
        self._warned_no_texture = False

    def _set_rendering(self, enabled: bool) -> None:
        # Isaac's Camera.pause() only drops its Python data callback; the
        # render product keeps rendering every step unless its hydra texture
        # is switched off (Isaac Sim 5.0, the Replicator-documented switch).
        # ponytail: reaches into Camera._render_product; no public accessor.
        product = getattr(self._cam, "_render_product", None)
        texture = getattr(product, "hydra_texture", None)
        if texture is None:
            if not self._warned_no_texture:
                self._warned_no_texture = True
                LOGGER.warning(
                    "camera %s has no render product to switch off; pausing it "
                    "won't save its render cost",
                    getattr(self._cam, "prim_path", "?"),
                )
            return
        texture.set_updates_enabled(enabled)

    def pause(self) -> None:
        # paused first: if switching rendering off raises, the idle tick
        # must not retry (and log) every step
        self.paused = True
        self._cam.pause()
        self._set_rendering(False)

    def resume(self) -> None:
        self._set_rendering(True)
        self._cam.resume()
        self.paused = False
        # a fresh resume counts as a read, or the next tick re-pauses it
        self.last_read = time.monotonic()

    def reconfigure(self, attrs: dict[str, Any]) -> None:
        resolution = (int(attrs.get("width", 640)), int(attrs.get("height", 480)))
        if tuple(self._cam.get_resolution()) != resolution:
            # resizes the render product; its annotators hold old-size
            # frames until the frames in flight render out
            self._cam.set_resolution(resolution)
            self.fresh_from = self._sim._loop_index + self.RESUME_STEPS
        _apply_camera_configuration(self._cam, attrs)

    def release(self) -> None:
        """Sim thread, before a stage rebuild: free the render product."""
        try:
            self._cam.destroy()
        except Exception:
            # Isaac Sim 5.0: once one camera is destroyed, the others'
            # annotators point into a torn-down synthetic data graph and
            # detach raises before their render product is freed.
            # ponytail: reaches into Camera._render_product; no public accessor.
            product = getattr(self._cam, "_render_product", None)
            if product is None:
                raise
            product.destroy()

    # Steps to wait after resume before reading. With the render product
    # switched off while paused, its annotators still hold the pre-pause
    # image after one step (Isaac Sim 5.0: a 0.5 m base move was invisible
    # in the first read after resume), so wait out the frames in flight.
    RESUME_STEPS = 3

    def _read(self, capture: Callable[[], Any]):
        """On the sim thread: read now, or resume and read after the next
        RESUME_STEPS renders (a paused camera's last frame is stale)."""
        sim = self._sim
        if self.paused:
            self.resume()
            self.fresh_from = sim._loop_index + self.RESUME_STEPS
            return sim.run_after_next_step(capture, steps=self.RESUME_STEPS)
        if sim._loop_index < self.fresh_from:
            # steps=n resolves at the flush of iteration L+n-1, which for
            # n = fresh_from - L is the same flush the resuming read waits for
            return sim.run_after_next_step(capture, steps=self.fresh_from - sim._loop_index)
        return capture()

    def _get(self, capture: Callable[[], Any]):
        if threading.get_ident() == self._sim._sim_thread_id and (
            self.paused or self._sim._loop_index < self.fresh_from
        ):
            # run() executes inline on the sim thread; waiting for the future
            # would block the loop that must render the frame
            raise RuntimeError("cannot read a paused camera from the sim thread")
        result = self._sim.run(lambda: self._read(capture))
        return result.result(timeout=30.0) if isinstance(result, Future) else result

    def capture_rgb(self):
        self.last_read = time.monotonic()
        frame = self._cam.get_rgba()
        if frame is None or frame.size == 0:
            raise RuntimeError("no frame available yet - is the simulation playing?")
        return frame[:, :, :3].copy()

    def cosmos_camera(self) -> tuple[str, tuple[int, int]]:
        return str(self._cam.prim_path), tuple(self._cam.get_resolution())

    def get_rgb(self):
        return self._get(self.capture_rgb)

    def _capture_rgbd(self):
        import numpy as np

        rgb = self.capture_rgb()
        depth = self._cam.get_depth()
        if depth is None or depth.size == 0:
            raise RuntimeError("no depth frame available yet - is the simulation playing?")
        return rgb, np.asarray(depth, dtype=np.float32).squeeze().copy()  # some versions return (H, W, 1)

    def get_rgbd(self):
        return self._get(self._capture_rgbd)

    def _intrinsics(self) -> tuple[float, float, float, float]:
        # from the prim's real lens, so attached prim_path cameras without
        # fov_deg are correct too
        width, height = self._cam.get_resolution()
        fx = width * self._cam.get_focal_length() / self._cam.get_horizontal_aperture()
        return fx, fx, width / 2.0, height / 2.0

    def intrinsics(self) -> tuple[float, float, float, float]:
        return self._sim.run(self._intrinsics)


class MockCameraHandle(CameraHandle):
    def __init__(self, name: str, attrs: dict[str, Any]) -> None:
        self.name = name
        self._attrs = dict(attrs)
        self._w = int(attrs.get("width", 640))
        self._h = int(attrs.get("height", 480))

    def reconfigure(self, attrs: dict[str, Any]) -> None:
        self._attrs = dict(attrs)
        self._w = int(attrs.get("width", 640))
        self._h = int(attrs.get("height", 480))

    def get_rgb(self):
        import numpy as np

        # gradient background with a time-based moving bar so images change
        img = np.zeros((self._h, self._w, 3), dtype=np.uint8)
        img[:, :, 0] = np.linspace(0, 255, self._w, dtype=np.uint8)[None, :]
        img[:, :, 1] = np.linspace(0, 255, self._h, dtype=np.uint8)[:, None]
        x = int((time.monotonic() * 60) % self._w)
        img[:, max(0, x - 5) : x + 5, :] = 255
        return img

    def capture_rgb(self):
        return self.get_rgb()

    def get_rgbd(self):
        import numpy as np

        # tilted plane: 1 m at the top row to 2 m at the bottom
        rows = np.linspace(1.0, 2.0, self._h, dtype=np.float32)
        return self.get_rgb(), np.repeat(rows[:, None], self._w, axis=1)

    def intrinsics(self) -> tuple[float, float, float, float]:
        fov = math.radians(float(self._attrs.get("fov_deg", 70.0)))
        fx = (self._w / 2.0) / math.tan(fov / 2.0)
        return fx, fx, self._w / 2.0, self._h / 2.0


class BaseHandle:
    def set_velocity(
        self, linear_mps: float, angular_rps: float, left_mps: float = 0.0
    ) -> None:
        """Forward and leftward speed in the base frame; only a holonomic base
        honors left_mps."""
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError

    def is_moving(self) -> bool:
        raise NotImplementedError


class IsaacBaseHandle(BaseHandle):
    """A differential or skid-steer base: the controller's left and right wheel
    speeds go to every joint on that side."""

    def __init__(
        self,
        sim: SimManager,
        robot,
        controller,
        wheel_radius: float,
        wheel_base: float,
        sides: tuple[int, int] = (1, 1),
        chassis: Any = None,
        forward_axis: str = "+x",
        closed_loop: bool = False,
    ) -> None:
        from .swerve import FORWARD_AXES

        self._sim = sim
        self._robot = robot
        self._controller = controller
        self._chassis = chassis  # the chassis link's xform prim, read for closed-loop moves
        self._forward = (*FORWARD_AXES[forward_axis], 0.0)
        self.closed_loop = closed_loop and chassis is not None
        # A link whose forward is -x/-y is driven by negative wheel speeds (the wheels'
        # own positive direction is the link's +x). Left and right are the vehicle's
        # (forward-axis) sides, so reversing both wheel speeds reverses forward AND
        # yaw: the whole (linear, angular) command is negated.
        self._drive_sign = -1.0 if forward_axis.startswith("-") else 1.0
        self.turning_radius: float | None = None  # ackermann: caps the yaw rate of any command
        self._goal: DiffGoal | None = None
        self._yaw: float | None = None  # unwrapped chassis yaw
        self._clock = 0.0  # sim seconds, summed over physics steps
        self.wheel_radius = wheel_radius
        self.wheel_base = wheel_base
        self._sides = sides  # joints per side; the robot's wheel_dof_names are left, then right
        self.footprint = None  # (dims, center) of the chassis box in the base frame, m
        self._cmd = (0.0, 0.0)
        self._lock = threading.Lock()

    def _on_physics_step(self, step_size: float) -> None:
        # runs on the sim thread every physics step
        try:
            if self._goal is not None:
                self._step_goal(float(step_size))
            with self._lock:
                lin, ang = self._cmd
            action = self._controller.forward(
                command=[lin * self._drive_sign, ang * self._drive_sign]
            )
            if self._sides != (1, 1):
                left, right = (float(v) for v in action.joint_velocities)
                action.joint_velocities = [left] * self._sides[0] + [right] * self._sides[1]
            self._robot.apply_wheel_actions(action)
        except Exception as exc:
            LOGGER.exception("error driving base")
            self._fail_goal(exc)

    def _fail_goal(self, exc: Exception) -> None:
        """Fail the running move at once (not after its wall-clock timeout) and stop."""
        with self._lock:
            if self._goal is not None:
                self._goal.finish(RuntimeError(f"base move failed: {exc}"))
                self._goal = None
                self._cmd = (0.0, 0.0)  # the goal's own command; a SetVelocity one survives

    def _step_goal(self, step_size: float) -> None:
        # sim thread: steer the running closed-loop move from the chassis pose
        from .spatial import quat_rotate

        position, orientation = _pose_floats(self._chassis.get_world_pose())
        forward = quat_rotate(orientation, self._forward)  # type: ignore[arg-type]
        yaw = math.atan2(forward[1], forward[0])
        self._clock += step_size
        with self._lock:  # run_goal restarts the unwrapping under this lock too
            self._yaw = yaw if self._yaw is None else self._yaw + math.remainder(yaw - self._yaw, math.tau)
            goal = self._goal
            if goal is None:
                return
            lin, ang = goal.command(position[0], position[1], self._yaw, self._clock)
            if self.turning_radius is not None:  # a car-like base's heading correction too
                ang = ackermann_clamp(lin, ang, self.turning_radius)
            self._cmd = (lin, ang)
            if goal.done.is_set():
                self._goal = None

    def set_velocity(
        self, linear_mps: float, angular_rps: float, left_mps: float = 0.0
    ) -> None:
        with self._lock:
            self._end_goal("move was superseded by a new command")
            self._cmd = (float(linear_mps), float(angular_rps))

    def _end_goal(self, why: str) -> None:
        if self._goal is not None:
            self._goal.finish(RuntimeError(why))
            self._goal = None

    def configure(self, closed_loop: bool | None, turning_radius: float | None) -> None:
        """Apply the reconfigurable attributes to this (cached) handle. Closing
        moves on the chassis pose needs the chassis link the handle was built with."""
        wanted = wants_closed_loop(closed_loop, self._sides)
        if wanted and self._chassis is None:
            LOGGER.warning(
                "base: no chassis link was found when the base was built, so there is no "
                "chassis pose to close on; set chassis_link and restart the module"
            )
        self.closed_loop = wanted and self._chassis is not None
        self.turning_radius = turning_radius

    def before_world_reset(self, user: bool = False) -> None:
        """A reset teleports the base: a running closed-loop move would continue
        from a stale start, so it fails and its command is zeroed. A command with
        no goal behind it (SetVelocity, an open-loop move) is the caller's, and
        carries on, so resetting for another component doesn't stop this base."""
        with self._lock:
            if self._goal is not None:
                self._end_goal("move was interrupted: the world was reset")
                self._cmd = (0.0, 0.0)
            self._yaw = None

    def on_world_reset(self, user: bool = False) -> None:
        self.before_world_reset(user)

    def run_goal(self, kind: str, target: float, rate: float) -> None:
        """MoveStraight (m) / Spin (rad), closed loop on the chassis pose (a
        skid-steer slips, so the wheels' own speed under-delivers); blocks until
        it lands, and raises if it stalls, times out or is stopped or superseded."""
        if self._chassis is None:
            raise RuntimeError("closed-loop moves need the chassis link's pose (set chassis_link)")
        goal = DiffGoal(kind, target, rate)
        with self._lock:
            self._end_goal("move was superseded by a new command")
            self._cmd = (0.0, 0.0)
            if not goal.done.is_set():
                self._yaw = None
                self._goal = goal
        # wall clock: generous, for a slow sim; a paused one fails the move
        timeout = SWERVE_GOAL_MIN_WAIT_S + SWERVE_GOAL_WAIT_FACTOR * abs(target / rate)
        if not goal.done.wait(timeout):
            self.stop()
            raise TimeoutError(f"base move didn't finish within {timeout:.0f} s (is the sim paused?)")
        if goal.error is not None:
            raise goal.error

    def stop(self) -> None:
        with self._lock:
            self._end_goal("move was stopped")
            self._cmd = (0.0, 0.0)

    def is_moving(self) -> bool:
        with self._lock:
            return self._cmd != (0.0, 0.0) or self._goal is not None


class PlanarJointBaseHandle(BaseHandle):
    """Holonomic base over [x, y, yaw] joints. While a velocity is commanded,
    each physics step advances the joints' position targets by the base-frame
    velocity rotated into the joint (world) frame; stopping leaves the last
    target latched, so the stiff USD drives hold the pose."""

    def __init__(
        self,
        sim: SimManager,
        articulation,
        indices: list[int],
        joint_names: Sequence[str] | None = None,
    ) -> None:
        self._sim = sim
        self._art = articulation
        self._indices = indices
        self._joint_names = tuple(joint_names) if joint_names else None
        self._cmd = (0.0, 0.0, 0.0)  # forward m/s, yaw rad/s, left m/s
        self._remaining_s: float | None = None  # sim-time budget of a bounded move
        self._target: list[float] | None = None
        self._lock = threading.Lock()

    def refresh_dofs(self) -> None:
        """Re-resolve the joint indices by name after a reset changed the DOF order."""
        if self._joint_names:
            names = list(self._art.dof_names)
            self._indices = _resolve_dofs(names, self._joint_names)

    def _on_physics_step(self, step_size: float) -> None:
        import numpy as np

        with self._lock:
            forward, yaw_rate, left = self._cmd
            if self._remaining_s is not None:
                step_size = min(step_size, self._remaining_s)
                self._remaining_s -= step_size
                if self._remaining_s <= 0.0:
                    self._cmd, self._remaining_s = (0.0, 0.0, 0.0), None
        if (forward, yaw_rate, left) == (0.0, 0.0, 0.0) or step_size <= 0.0:
            self._target = None
            return
        try:
            if self._target is None:
                self._target = [
                    float(v)
                    for v in self._art.get_joint_positions(joint_indices=self._indices)
                ]
            self._target = planar_step(self._target, forward, left, yaw_rate, step_size)
            self._art.apply_action(
                self._sim._isaac.ArticulationAction(
                    joint_positions=np.asarray(self._target, dtype=float),
                    joint_indices=self._indices,
                )
            )
        except Exception:
            LOGGER.exception("error driving planar base")

    def set_velocity(
        self, linear_mps: float, angular_rps: float, left_mps: float = 0.0
    ) -> None:
        with self._lock:
            self._cmd = (float(linear_mps), float(angular_rps), float(left_mps))
            self._remaining_s = None

    def drive_for(
        self, linear_mps: float, angular_rps: float, duration_s: float, left_mps: float = 0.0
    ) -> None:
        """Hold a velocity for exactly duration_s of simulator time, so
        MoveStraight/Spin land on target however fast the sim runs."""
        with self._lock:
            self._cmd = (float(linear_mps), float(angular_rps), float(left_mps))
            self._remaining_s = float(duration_s)

    def stop(self) -> None:
        self.set_velocity(0.0, 0.0)

    def is_moving(self) -> bool:
        with self._lock:
            return self._cmd != (0.0, 0.0, 0.0)


class SwerveBaseHandle(BaseHandle):
    """A swerve base on its own wheels: every physics step reads the chassis
    pose, and the SwerveDrive controller sets each steer joint's position
    target and each drive joint's velocity target (rad, rad/s)."""

    def __init__(
        self,
        sim: SimManager,
        articulation,
        chassis,
        drive: "SwerveDrive",
        steer_indices: list[int],
        drive_indices: list[int],
        wheel_radius: float,
        forward_axis: str,
        steer_names: Sequence[str] | None = None,
        drive_names: Sequence[str] | None = None,
    ) -> None:
        from .swerve import FORWARD_AXES

        self._steer_names = tuple(steer_names) if steer_names else None
        self._drive_names = tuple(drive_names) if drive_names else None
        self._sim = sim
        self._art = articulation
        self._chassis = chassis
        self._drive = drive
        self._steer = steer_indices
        self._wheels = drive_indices
        self.wheel_radius = wheel_radius
        xs = [m.position[0] for m in drive.modules]
        # the track: the modules' spread across the base (Viam x), reported
        # as Base.Properties width like the differential bases' wheel_base
        self.wheel_base = max(xs) - min(xs)
        self._forward = (*FORWARD_AXES[forward_axis], 0.0)
        self._lock = threading.Lock()
        self._warned = False
        self._brake: Any = None  # wheel angles a stopped base holds

    def refresh_dofs(self) -> None:
        """Re-resolve the steer and drive indices by name after a reset changed the DOF order."""
        if self._steer_names and self._drive_names:
            names = list(self._art.dof_names)
            self._steer = _resolve_dofs(names, self._steer_names)
            self._wheels = _resolve_dofs(names, self._drive_names)

    def _on_physics_step(self, step_size: float) -> None:
        import numpy as np

        from .spatial import quat_rotate

        try:
            position, orientation = _pose_floats(self._chassis.get_world_pose())
            forward = quat_rotate(orientation, self._forward)  # type: ignore[arg-type]
            yaw = math.atan2(forward[1], forward[0])
            measured = [float(v) for v in self._art.get_joint_positions(joint_indices=self._steer)]
            with self._lock:
                angles, speeds = self._drive.step(
                    position[0], position[1], yaw, float(step_size),
                    float(self._sim.world.current_time), measured,
                )
                moving = self._drive.moving
            wheel_speeds = np.asarray(speeds, dtype=float) / self.wheel_radius
            if moving:
                self._brake = None
            else:
                # stopped: brake each wheel where it stopped (damping alone lets a
                # shove, or the lift's reaction, roll the base away)
                wheels = np.asarray(self._art.get_joint_positions(joint_indices=self._wheels), dtype=float)
                if self._brake is None:
                    self._brake = wheels
                # continuous joints report (-pi, pi]: take the short way round
                error = np.remainder(wheels - self._brake + math.pi, 2 * math.pi) - math.pi
                wheel_speeds = -SWERVE_BRAKE_GAIN * error
            # the controller's angles are unbounded; send each joint the
            # equivalent angle nearest where it is (a reset puts it back at 0)
            targets = [q + math.remainder(a - q, 2 * math.pi) for a, q in zip(angles, measured)]
            action = self._sim._isaac.ArticulationAction
            self._art.apply_action(
                action(joint_positions=np.asarray(targets, dtype=float), joint_indices=self._steer)
            )
            self._art.apply_action(
                action(joint_velocities=wheel_speeds, joint_indices=self._wheels)
            )
        except Exception:
            if not self._warned:
                LOGGER.exception("error driving swerve base")
                self._warned = True

    def set_velocity(
        self, linear_mps: float, angular_rps: float, left_mps: float = 0.0
    ) -> None:
        with self._lock:
            self._drive.set_velocity(-float(left_mps), float(linear_mps), float(angular_rps))

    def before_world_reset(self, user: bool = False) -> None:
        """Clear motion state before world.reset() so no physics step during
        the reset drives a stale goal."""
        self._clear_motion_state()

    def on_world_reset(self, user: bool = False) -> None:
        """Brake where the reset put the wheels."""
        self._clear_motion_state()

    def _clear_motion_state(self) -> None:
        with self._lock:
            self._drive.reset()
            self._brake = None

    def status(self) -> dict[str, Any]:
        """Each module's steer angle (measured and commanded), wheel speed and
        the articulation's (stiffness, damping) on both joints."""
        import numpy as np

        def read():
            gains = self._art.get_articulation_controller().get_gains()
            return (
                [float(v) for v in self._art.get_joint_positions(joint_indices=self._steer)],
                [float(v) for v in self._art.get_joint_velocities(joint_indices=self._wheels)],
                [float(v) for v in self._art.get_joint_positions(joint_indices=self._wheels)],
                [np.asarray(g, dtype=float).reshape(-1) for g in gains],
            )

        steer, wheels, wheel_q, (kps, kds) = self._sim.run(read)
        with self._lock:
            targets, moving = list(self._drive.angles), self._drive.moving
        return {
            "moving": moving,
            "modules": [
                {
                    "steer": m.steer,
                    "drive": m.drive,
                    "position_m": list(m.position),
                    "roll0_deg": math.degrees(m.roll0),
                    "steer_deg": math.degrees(steer[i]),
                    "steer_target_deg": math.degrees(targets[i]),
                    "wheel_rad_s": wheels[i],
                    "wheel_rad": wheel_q[i],
                    "steer_gains": [float(kps[self._steer[i]]), float(kds[self._steer[i]])],
                    "wheel_gains": [float(kps[self._wheels[i]]), float(kds[self._wheels[i]])],
                }
                for i, m in enumerate(self._drive.modules)
            ],
        }

    def run_goal(self, kind: str, target: float, rate: float) -> None:
        """MoveStraight (m) / Spin (rad), closed loop on the chassis pose; blocks
        until it lands, and raises if it stalls or is stopped or superseded."""
        with self._lock:
            goal = self._drive.start_goal(kind, target, rate)
        # wall clock: generous, for a slow sim; a paused one fails the move
        timeout = SWERVE_GOAL_MIN_WAIT_S + SWERVE_GOAL_WAIT_FACTOR * abs(target / rate)
        if not goal.done.wait(timeout):
            self.stop()
            raise TimeoutError(f"base move didn't finish within {timeout:.0f} s (is the sim paused?)")
        if goal.error is not None:
            raise goal.error

    def stop(self) -> None:
        with self._lock:
            self._drive.stop()

    def is_moving(self) -> bool:
        with self._lock:
            return self._drive.moving


def planar_step(
    pose: Sequence[float], forward: float, left: float, yaw_rate: float, dt: float
) -> list[float]:
    """Advance an (x, y, yaw) pose by a base-frame velocity over dt."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return [x + (c * forward - s * left) * dt, y + (s * forward + c * left) * dt, yaw + yaw_rate * dt]


class MockBaseHandle(BaseHandle):
    def __init__(self, name: str, attrs: dict[str, Any]) -> None:
        self.name = name
        meta = KNOWN_ASSETS.get(attrs.get("asset") or "", {})
        self.wheel_radius, self.wheel_base = wheeled_defaults(attrs, meta)
        self.footprint = None
        self._cmd = (0.0, 0.0)
        self._lock = threading.Lock()

    def set_velocity(
        self, linear_mps: float, angular_rps: float, left_mps: float = 0.0
    ) -> None:
        with self._lock:
            self._cmd = (float(linear_mps), float(angular_rps))

    def stop(self) -> None:
        self.set_velocity(0.0, 0.0)

    def is_moving(self) -> bool:
        with self._lock:
            return self._cmd != (0.0, 0.0)


class IsaacBodyHandle(BodyHandle):
    """A PhysX rigid body driven by the shared force model: every physics
    step reads the body's pose and velocities, sums buoyancy, drag and
    thruster forces, and applies them as one wrench at the body origin
    (PhysX accepts a single force-at-position per body per step)."""

    def __init__(
        self,
        sim: SimManager,
        name: str,
        spec: "BuoyancySpec | None",
        spawn_position: tuple[float, float, float],
        spawn_orientation: tuple[float, float, float, float],
        view,
    ) -> None:
        super().__init__(name, spec, spawn_position, spawn_orientation)
        self._sim = sim
        self._view = view
        self._warned = False

    def _on_physics_step(self, step_size: float) -> None:
        import numpy as np

        try:
            positions, orientations = self._view.get_world_poses()
            velocities = self._view.get_velocities()
            position = tuple(float(v) for v in np.asarray(positions)[0])
            orientation = tuple(float(v) for v in np.asarray(orientations)[0])
            velocity = np.asarray(velocities)[0]
            linear = tuple(float(v) for v in velocity[:3])
            angular = tuple(float(v) for v in velocity[3:6])
            force, torque = self._wrench(position, orientation, linear, angular)
            if any(force) or any(torque):
                self._view.apply_forces_and_torques_at_pos(
                    forces=np.array([force], dtype=np.float32),
                    torques=np.array([torque], dtype=np.float32),
                    is_global=True,
                )
            self._publish(
                position,
                orientation,
                linear,
                angular,
                float(step_size),
                float(self._sim.world.current_time),
            )
        except Exception:
            if not self._warned:
                LOGGER.exception("error stepping body %r", self.name)
                self._warned = True


UNRESOLVABLE_ASSET_HOST = "isaac-dev"
ASSETS_PATH_MARKER = "/Isaac/"
ASSET_CACHE_DIRNAME = "viam-isaac-sim-assets"
ASSET_LAYER_CACHE_VERSION = 1
ASSET_PREPARE_MAX_DEPTH = 4
PAD_PRIM_NAME_FRAGMENTS = ("pad", "fingertip", "inner_finger", "uflite_finger")


def _is_layer_path(asset_path: str) -> bool:
    if not (asset_path.startswith(("./", "../", "/")) or "://" in asset_path):
        return False
    return asset_path.rsplit("?", 1)[0].lower().endswith((".usd", ".usda", ".usdc"))


def asset_cache_dir() -> Path:
    base = os.environ.get("VIAM_MODULE_DATA") or tempfile.gettempdir()
    return Path(base) / ASSET_CACHE_DIRNAME


# ponytail: fixed band; Mabel's torso jitters ~1.2 deg around a reached
# target. Make it per-arm (path_tolerance_delta_deg) if a real arm needs tighter.
STOP_KEEPS_TARGET_WITHIN_RAD = math.radians(2.0)
URDF_IMPORT_VERSION = 2
# a cold import of a big robot (Mabel: ~150 meshes) takes minutes, longer than
# the 120 s spawn budget, so it gets its own
URDF_IMPORT_TIMEOUT_S = 900.0
# critically damped and stiff enough to hold a humanoid's limbs and lift against
# gravity (750 rad/s: 562500 per rad, about the stiffness revolute joints got
# before the per-degree fix); the importer's own default (25 rad/s, damping
# from <dynamics>) sags
URDF_DRIVE_DEFAULT = {"natural_frequency": 750.0, "damping_ratio": 1.0}


def _urdf_drive(attrs: dict[str, Any]) -> tuple[float, float]:
    """(natural_frequency rad/s, damping_ratio) from the `urdf_drive` attribute."""
    drive = attrs.get("urdf_drive") or {}
    if not isinstance(drive, Mapping) or set(drive) - set(URDF_DRIVE_DEFAULT):
        raise ValueError(
            f"urdf_drive must be an object with keys {sorted(URDF_DRIVE_DEFAULT)}"
        )
    nf, zeta = ({**URDF_DRIVE_DEFAULT, **drive}[k] for k in URDF_DRIVE_DEFAULT)
    try:
        nf, zeta = float(nf), float(zeta)
    except (TypeError, ValueError):
        raise ValueError("urdf_drive values must be numbers") from None
    if not (math.isfinite(nf) and nf > 0 and math.isfinite(zeta) and zeta >= 0):
        raise ValueError(
            "urdf_drive needs natural_frequency > 0 and damping_ratio >= 0"
        )
    return nf, zeta


def _import_urdf(urdf: str, fix_base: bool, drive: tuple[float, float]) -> str:
    """Import a URDF with Isaac's importer into a USD in the asset cache and
    return its path. Cached by the URDF's bytes and the import config; edits
    to the meshes it references need a URDF change (or a cleared cache)."""
    src = Path(urdf).resolve()
    config = f"|{src}|fix_base={fix_base}|drive={drive}|v{URDF_IMPORT_VERSION}"
    key = src.read_bytes() + config.encode()
    out = asset_cache_dir() / f"urdf-{src.stem}-{hashlib.sha1(key).hexdigest()[:12]}"
    usd = out / f"{src.stem}.usd"
    done = out / ".imported"
    if done.exists():
        return str(usd)
    # the importer reopens layers it finds, so start a retry from scratch
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    LOGGER.warning("importing %s; the sim pauses until it finishes", src)
    LOGGER.info("importing urdf %s -> %s", src, usd)
    started = time.monotonic()
    _run_urdf_importer(str(src), str(usd), fix_base, drive)
    done.touch()
    LOGGER.info("imported urdf %s in %.1fs", src.name, time.monotonic() - started)
    return str(usd)


def _set_urdf_drives(
    urdf: Any, interface: Any, robot: Any, natural_frequency: float, damping_ratio: float
) -> None:
    """Position-drive gains for every joint, with the importer UI's math:
    stiffness = compute_natural_stiffness (nf^2, times joint inertia for force
    drives), damping = 2 * m_eq * nf * damping_ratio (m_eq = 1, or the joint
    inertia for force drives). These are per radian; the importer writes them
    to USD as-is, where angular drives are per degree, so convert those."""
    joints = robot.joints  # a copy: written back below
    for name, joint in joints.items():
        drive = joint.drive
        if drive.target_type != urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION:
            continue
        force = drive.drive_type == urdf.UrdfJointDriveType.JOINT_DRIVE_FORCE
        m_eq = joint.inertia if force else 1.0
        per_unit = 1.0 if joint.type == urdf.UrdfJointType.JOINT_PRISMATIC else math.pi / 180
        drive.natural_frequency = natural_frequency
        drive.damping_ratio = damping_ratio
        drive.strength = (
            interface.compute_natural_stiffness(robot, name, natural_frequency) * per_unit
        )
        drive.damping = 2 * m_eq * natural_frequency * damping_ratio * per_unit
    robot.joints = joints


def _run_urdf_importer(
    urdf_path: str, dest_path: str, fix_base: bool, drive: tuple[float, float]
) -> None:
    """Isaac's URDF importer, writing dest_path (5.x also writes a
    configuration/ folder beside it). Meshes resolve against the URDF's
    directory; URDF effort limits become drive max forces."""
    try:
        from isaacsim.core.utils.extensions import enable_extension
    except ImportError:
        from omni.isaac.core.utils.extensions import enable_extension
    for ext in ("isaacsim.asset.importer.urdf", "omni.importer.urdf"):
        if enable_extension(ext):
            break
    import omni.kit.commands

    try:
        from isaacsim.asset.importer.urdf import _urdf
    except ImportError:
        from omni.importer.urdf import _urdf

    _, cfg = omni.kit.commands.execute("URDFCreateImportConfig")
    cfg.fix_base = fix_base
    cfg.self_collision = False
    # cameras and fixed_base_link address links by prim path, so keep them
    cfg.merge_fixed_joints = False
    cfg.import_inertia_tensor = True
    cfg.distance_scale = 1.0
    cfg.create_physics_scene = False
    cfg.make_default_prim = True
    cfg.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
    _, robot = omni.kit.commands.execute(
        "URDFParseFile", urdf_path=urdf_path, import_config=cfg
    )
    _set_urdf_drives(_urdf, _urdf.acquire_urdf_interface(), robot, *drive)
    ok, prim = omni.kit.commands.execute(
        "URDFImportRobot",
        urdf_path=urdf_path,
        urdf_robot=robot,
        import_config=cfg,
        dest_path=dest_path,
    )
    if not ok or not prim:
        raise RuntimeError(f"isaac could not import urdf {urdf_path}")


def _bucket_candidate(asset_path: str, assets_root: str) -> str | None:
    marker_at = asset_path.find(ASSETS_PATH_MARKER)
    if UNRESOLVABLE_ASSET_HOST not in asset_path or marker_at < 0:
        return None
    return assets_root.rstrip("/") + asset_path[marker_at:]


def _anchor_asset_path(asset_path: str, anchor_layer: str) -> str:
    if not asset_path.startswith(("./", "../")):
        return asset_path
    segments = anchor_layer.rsplit("/", 1)[0].split("/")
    floor = 3 if "://" in anchor_layer else 1
    for part in asset_path.split("/"):
        if part in ("", "."):
            continue
        if part == "..":
            if len(segments) > floor:
                segments.pop()
        else:
            segments.append(part)
    return "/".join(segments)


def _prepared_asset_path(
    asset_path: str,
    anchor_layer: str,
    assets_root: str,
    exists: Callable[[str], bool | None],
    report: dict[str, Any],
) -> str:
    candidate = _bucket_candidate(asset_path, assets_root)
    if candidate is not None:
        if exists(candidate) is False:
            report["missing"].append(candidate)
            return ""
        report["applied"].append((asset_path, candidate))
        return candidate
    anchored = _anchor_asset_path(asset_path, anchor_layer)
    if anchored != asset_path:
        report["anchored"].append((asset_path, anchored))
    return anchored


def _prim_range(usd: Any, root_prim: Any) -> Any:
    traverse_instances = getattr(usd, "TraverseInstanceProxies", None)
    if traverse_instances is None:
        return usd.PrimRange(root_prim)
    return usd.PrimRange(root_prim, traverse_instances())


def _remove_articulation_roots(
    usd: Any, usd_physics: Any, physx_schema: Any, root_prim: Any
) -> list[str]:
    removed: list[str] = []
    for prim in _prim_range(usd, root_prim):
        if prim.IsInstanceProxy() or not prim.HasAPI(usd_physics.ArticulationRootAPI):
            continue
        if prim.HasAPI(physx_schema.PhysxArticulationAPI):
            prim.RemoveAPI(physx_schema.PhysxArticulationAPI)
        prim.RemoveAPI(usd_physics.ArticulationRootAPI)
        removed.append(str(prim.GetPath()))
    return removed


def _deactivate_world_joints(
    usd: Any, usd_physics: Any, root_prim: Any
) -> list[str]:
    """Deactivate fixed joints under root_prim that anchor a body to the world
    (no body0 or no body1) or to a prim named `world`: an asset authored
    standalone pins its base that way, which would hold a mounted arm in place
    instead of letting it ride its mount link."""
    anchors = []
    for prim in _prim_range(usd, root_prim):
        if prim.IsInstanceProxy() or not prim.IsA(usd_physics.FixedJoint):
            continue
        ends = []
        for key in ("physics:body0", "physics:body1"):
            rel = prim.GetRelationship(key)
            ends.append([str(t) for t in rel.GetTargets()] if rel else [])
        if any(not end for end in ends) or any(
            end[0].rstrip("/").rsplit("/", 1)[-1] == "world" for end in ends
        ):
            anchors.append(prim)
    for prim in anchors:
        prim.SetActive(False)
    return [str(prim.GetPath()) for prim in anchors]


def _pad_collision_status(
    usd: Any, usd_physics: Any, root_prim: Any
) -> list[tuple[str, bool, bool]]:
    status: list[tuple[str, bool, bool]] = []
    for prim in _prim_range(usd, root_prim):
        if not any(
            fragment in prim.GetName().lower() for fragment in PAD_PRIM_NAME_FRAGMENTS
        ):
            continue
        on_self = bool(prim.HasAPI(usd_physics.CollisionAPI))
        in_subtree = on_self or any(
            child.HasAPI(usd_physics.CollisionAPI) for child in _prim_range(usd, prim)
        )
        status.append((str(prim.GetPath()), on_self, bool(in_subtree)))
    return status


def _describe_composition(
    usd: Any, sdf: Any, root_prim: Any, usd_path: str
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "children": [],
        "prim_count": 0,
        "layer_default_prim": "",
        "layer_root_prims": [],
    }
    try:
        result["children"] = [child.GetName() for child in root_prim.GetChildren()]
        result["prim_count"] = sum(1 for _ in _prim_range(usd, root_prim))
    except Exception:
        LOGGER.exception("could not inspect gripper composition at %s", root_prim)
    try:
        layer = sdf.Layer.FindOrOpen(usd_path)
        if layer is not None:
            result["layer_default_prim"] = str(layer.defaultPrim)
            result["layer_root_prims"] = [str(spec.path) for spec in layer.rootPrims]
    except Exception:
        LOGGER.exception("could not inspect gripper asset layer %s", usd_path)
    return result
