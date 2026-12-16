import math
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from viam.proto.app.robot import ComponentConfig, Frame
from viam.logging import getLogger
from viam.utils import struct_to_dict

from ..spatial import (
    Quat,
    Vec3,
    ov_to_quat,
    quat_from_axis_angle,
    quat_from_euler_deg,
    quat_mul,
    quat_rotate,
)


LOGGER = getLogger("viam-isaac-sim")


def get_attrs(config: ComponentConfig) -> Dict[str, Any]:
    return struct_to_dict(config.attributes)


def frame_pose(config: ComponentConfig) -> Tuple[Optional[Vec3], Optional[Quat]]:
    """Spawn pose from the component's standard frame config: position in
    meters (frame translations are mm) and a (w,x,y,z) quaternion, or None
    for whatever isn't set. The frame system is the preferred way to place
    isaac-sim components - it keeps viam's view of the machine (e.g. the
    motion service) consistent with where prims actually are in the sim."""
    if not config.HasField("frame"):
        return None, None
    frame = config.frame
    t = frame.translation
    position = (t.x / 1000.0, t.y / 1000.0, t.z / 1000.0)

    quat: Optional[Quat] = None
    o = frame.orientation
    which = o.WhichOneof("type")
    if which == "quaternion":
        q = o.quaternion
        quat = (q.w, q.x, q.y, q.z)
    elif which == "vector_radians":
        v = o.vector_radians
        quat = ov_to_quat(v.x, v.y, v.z, v.theta)
    elif which == "vector_degrees":
        v = o.vector_degrees
        quat = ov_to_quat(v.x, v.y, v.z, math.radians(v.theta))
    elif which == "euler_angles":
        e = o.euler_angles  # radians, applied as Rz(yaw)*Ry(pitch)*Rx(roll)
        qz = (math.cos(e.yaw / 2), 0.0, 0.0, math.sin(e.yaw / 2))
        qy = (math.cos(e.pitch / 2), 0.0, math.sin(e.pitch / 2), 0.0)
        qx = (math.cos(e.roll / 2), math.sin(e.roll / 2), 0.0, 0.0)
        quat = quat_mul(qz, quat_mul(qy, qx))
    elif which == "axis_angles":
        a = o.axis_angles
        quat = quat_from_axis_angle((a.x, a.y, a.z), a.theta)
    return position, quat


# A frame's orientation in the machine config's JSON form, as viam-server's
# spatialmath.OrientationConfig reads it: {"type": ..., "value": {...}}. Each
# entry maps the JSON type to the Orientation proto's oneof field and the
# (JSON key, proto field) pairs of its value. Angles stay in the type's unit.
# viam-server reads the value's keys case-insensitively, as Go's encoding/json
# does, and writes a quaternion's keys in upper case.
_ORIENTATION_TYPES: Dict[str, Tuple[str, Tuple[Tuple[str, str], ...]]] = {
    "ov_degrees": (
        "vector_degrees",
        (("x", "x"), ("y", "y"), ("z", "z"), ("th", "theta")),
    ),
    "ov_radians": (
        "vector_radians",
        (("x", "x"), ("y", "y"), ("z", "z"), ("th", "theta")),
    ),
    "quaternion": ("quaternion", (("W", "w"), ("X", "x"), ("Y", "y"), ("Z", "z"))),
    "euler_angles": (
        "euler_angles",
        (("roll", "roll"), ("pitch", "pitch"), ("yaw", "yaw")),
    ),
    "axis_angles": (
        "axis_angles",
        (("x", "x"), ("y", "y"), ("z", "z"), ("th", "theta")),
    ),
}


def finite_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    if not math.isfinite(value):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return float(value)


def frame_from_json(frame: Any, default_parent: str = "world") -> Frame:
    """A Frame proto from a frame in the machine config's JSON form:
    {"parent", "translation": {"x", "y", "z"} in mm, "orientation": {"type",
    "value"}}. A missing translation is the origin and a missing parent is
    default_parent."""
    if not isinstance(frame, Mapping):
        raise ValueError(f"frame must be an object, got {frame!r}")
    unknown = set(frame) - {"parent", "translation", "orientation"}
    if unknown:
        raise ValueError(f"frame has unknown fields: {sorted(unknown)}")
    out = Frame(parent=str(frame.get("parent") or default_parent))
    translation = frame.get("translation")
    if translation is not None:
        if not isinstance(translation, Mapping):
            raise ValueError("frame.translation must be an object")
        for axis in ("x", "y", "z"):
            setattr(
                out.translation,
                axis,
                finite_number(translation.get(axis, 0.0), f"frame.translation.{axis}"),
            )
    # No orientation leaves the proto's oneof unset, which validate_config and
    # frame_pose read as no orientation.
    orientation = frame.get("orientation")
    if orientation is None:
        return out
    if not isinstance(orientation, Mapping):
        raise ValueError("frame.orientation must be an object")
    kind = orientation.get("type")
    if kind == "no_orientation":
        return out
    if kind not in _ORIENTATION_TYPES:
        raise ValueError(
            f"frame.orientation.type must be one of "
            f"{sorted(_ORIENTATION_TYPES)}, got {kind!r}"
        )
    field, keys = _ORIENTATION_TYPES[kind]
    value = orientation.get("value")
    if not isinstance(value, Mapping):
        raise ValueError("frame.orientation.value must be an object")
    by_key = {str(key).lower(): v for key, v in value.items()}
    unknown = set(by_key) - {json_key.lower() for json_key, _ in keys}
    if unknown:
        raise ValueError(f"frame.orientation.value has unknown fields: {sorted(unknown)}")
    target = getattr(out.orientation, field)
    target.SetInParent()
    for json_key, proto_key in keys:
        if json_key.lower() in by_key:
            setattr(
                target,
                proto_key,
                finite_number(by_key[json_key.lower()], f"frame.orientation.value.{json_key}"),
            )
    return out


def frame_to_json(frame: Frame) -> Dict[str, Any]:
    """The inverse of frame_from_json, keeping the orientation's type."""
    t = frame.translation
    out: Dict[str, Any] = {
        "parent": frame.parent,
        "translation": {"x": t.x, "y": t.y, "z": t.z},
    }
    which = frame.orientation.WhichOneof("type")
    for kind, (field, keys) in _ORIENTATION_TYPES.items():
        if field == which:
            value = getattr(frame.orientation, field)
            out["orientation"] = {
                "type": kind,
                "value": {json_key: getattr(value, proto_key) for json_key, proto_key in keys},
            }
    return out


def camera_frame_orientation(config: ComponentConfig) -> Optional[Quat]:
    """Frame orientation for an unparented camera; viam-server fills in an
    identity quaternion when the user set none, so identity means unset."""
    quat = frame_pose(config)[1]
    if quat is None or abs(abs(quat[0]) - 1) < 1e-9:
        return None
    return quat


def apply_frame_to_attrs(
    config: ComponentConfig, attrs: Dict[str, Any]
) -> Dict[str, Any]:
    """Fold the frame config into the spawn attrs (frame wins over the
    legacy position/orientation attributes). A frame under another component
    is relative to it, not a world pose, so it leaves the attrs alone (e.g. a
    URDF robot's loader arm framed under a sibling arm)."""
    if config.HasField("frame") and config.frame.parent not in ("", "world"):
        if "mount_prim" in config.attributes.fields:
            return attrs  # a mounted arm is placed by mount_position, not its frame
        LOGGER.warning(
            "%s: frame parent %r is not world, so it is not used as the spawn "
            "pose; set the `position` attribute (meters, world) to place a prim "
            "this component spawns",
            config.name,
            config.frame.parent,
        )
        return attrs
    position, quat = frame_pose(config)
    if position is not None:
        attrs["position"] = list(position)
    if quat is not None:
        attrs["orientation_wxyz"] = list(quat)
    return attrs


def apply_camera_frame_to_attrs(
    config: ComponentConfig, attrs: Dict[str, Any]
) -> Dict[str, Any]:
    if (
        attrs.get("parent_prim")
        and config.HasField("frame")
        and config.frame.parent != "world"
    ):
        position, quat = frame_pose(config)
        attrs.pop("local_position", None)
        attrs.pop("local_orientation_rpy_deg", None)
        # The Viam parent frame can sit rotated inside the prim (e.g. an arm's
        # end frame vs its USD flange link); rotate the frame's pose into the
        # prim's coordinates so the sim and the frame system agree.
        offset = attrs.pop("parent_prim_rpy_deg", None)
        if offset is not None:
            r = quat_from_euler_deg(*(float(v) for v in offset))
            if position is not None:
                position = quat_rotate(r, position)
            quat = quat_mul(r, quat if quat is not None else (1.0, 0.0, 0.0, 0.0))
        if position is not None:
            attrs["local_position"] = list(position)
        if quat is not None:
            attrs["local_orientation_wxyz"] = list(quat)
        attrs["local_camera_axes"] = "ros"
        return attrs
    position, _ = frame_pose(config)
    quat = camera_frame_orientation(config)
    if position is not None:
        attrs["position"] = list(position)
    # Viam camera frames have Z out of the lens (optical), like real cameras;
    # target / legacy orientations keep Isaac "world" camera axes.
    if quat is not None:
        attrs["orientation_wxyz"] = list(quat)
        attrs["camera_axes"] = "ros"
    return attrs


def apply_lidar_frame_to_attrs(
    config: ComponentConfig, attrs: Dict[str, Any]
) -> Dict[str, Any]:
    """Lidars use Isaac-native axes (X forward, Z up) everywhere; with a
    parent_prim the frame is the pose relative to that prim."""
    position, quat = frame_pose(config)
    prefix = "local_" if attrs.get("parent_prim") else ""
    if position is not None:
        attrs[f"{prefix}position"] = list(position)
    if quat is not None:
        attrs[f"{prefix}orientation_wxyz"] = list(quat)
    return attrs


def frame_parent(config: ComponentConfig) -> Optional[str]:
    """The component the frame hangs off, or None for world / no frame."""
    if config.HasField("frame") and config.frame.parent not in ("", "world"):
        return config.frame.parent
    return None


WORLD_PRIM = "/World"


def has_world_frame(config: ComponentConfig) -> bool:
    """True when the component has a frame placed in the world (not under
    another component)."""
    return config.HasField("frame") and config.frame.parent in ("", "world")


def apply_range_sensor_frame_to_attrs(
    config: ComponentConfig,
    attrs: Dict[str, Any],
    base_mount_prim: Callable[[str], Optional[str]],
    component_prim: Optional[Callable[[str], Optional[str]]] = None,
) -> Dict[str, Any]:
    """Fold a Viam frame into the range sensor's mount. The frame's parent
    must be what the sensor rides on; its pose is in the mount prim's axes
    (for a base, the chassis link's: +X forward, +Y left, +Z up).
    `parent_prim_rpy_deg` rotates the frame into the prim's axes first (e.g.
    [0,0,-90] to keep a MuJoCo frame, whose base axes are +Y forward).
    Explicit parent_prim / local_position / local_orientation_wxyz /
    local_orientation_rpy_deg win over the frame; parent_prim defaults to the
    base's mount prim, else (when given) the prim component_prim(parent) names,
    taking that prim's axes as the frame's. A frame whose parent is the world is the sensor's world
    pose (as in MuJoCo): parent_prim defaults to "/World" and the pose is taken
    in that prim's frame (the world's, unless you moved it). With a world frame
    and an explicit parent_prim the frame is ignored (with a warning): it is a
    world pose, not an offset in that prim's frame."""
    attrs = dict(attrs)
    offset = attrs.pop("parent_prim_rpy_deg", None)
    parent = frame_parent(config)
    base_prim: Optional[str] = None
    if parent is None:
        if not has_world_frame(config):
            return attrs
        explicit = str(attrs.get("parent_prim") or "").rstrip("/")
        if explicit and explicit != WORLD_PRIM:
            # The frame is a world pose; an explicit parent_prim is some other
            # prim's frame, so the world pose can't be applied there.
            LOGGER.warning(
                "%s: frame.parent is the world but parent_prim is set; the frame "
                "is ignored (use local_position / local_orientation_* to place "
                "the sensor on parent_prim)%s",
                config.name,
                "; parent_prim_rpy_deg is ignored too" if offset is not None else "",
            )
            return attrs
        attrs["parent_prim"] = WORLD_PRIM
    else:
        try:
            base_prim = base_mount_prim(parent)
        except ValueError:
            if not attrs.get("parent_prim"):
                raise
            # a base, but the sensor names its own prim
            base_prim = attrs["parent_prim"]
        if not attrs.get("parent_prim"):
            mount = base_prim or (component_prim(parent) if component_prim else None)
            if mount is None:
                raise ValueError(
                    f'{config.name}: frame parent "{parent}" is not a configured '
                    'base, so set "parent_prim" to the prim the sensor is mounted on'
                )
            attrs["parent_prim"] = mount
    if offset is not None:
        rpy = tuple(float(v) for v in offset)
        if len(rpy) != 3 or not all(math.isfinite(v) for v in rpy):
            raise ValueError(f"{config.name}: parent_prim_rpy_deg must be 3 finite numbers")
    else:
        rpy = (0.0, 0.0, 0.0)
    r = quat_from_euler_deg(*rpy)
    position, quat = frame_pose(config)
    if position is not None and attrs.get("local_position") is None:
        attrs["local_position"] = list(quat_rotate(r, position))
    has_orientation = (
        attrs.get("local_orientation_rpy_deg") is not None
        or attrs.get("local_orientation_wxyz") is not None
    )
    if not has_orientation:
        attrs["local_orientation_wxyz"] = list(
            quat_mul(r, quat if quat is not None else (1.0, 0.0, 0.0, 0.0))
        )
    return attrs


def validate_sim_component(
    config: ComponentConfig, needs_source: bool = True
) -> Tuple[Sequence[str], Sequence[str]]:
    """Shared validation for arm/camera/base: they must name their world
    component (so viam-server starts it first) and, when they spawn a prim,
    say what to spawn."""
    attrs = struct_to_dict(config.attributes)
    world = attrs.get("world")
    if not world or not isinstance(world, str):
        raise ValueError(
            f'{config.name}: set the "world" attribute to the name of your '
            "viam-labs:isaac-sim:world component"
        )
    if needs_source and not (
        attrs.get("asset") or attrs.get("usd_path") or attrs.get("prim_path")
    ):
        raise ValueError(
            f'{config.name}: set "asset" (e.g. "ur20"), "usd_path", or '
            '"prim_path" (to attach to something already in the stage)'
        )
    return [world], []
