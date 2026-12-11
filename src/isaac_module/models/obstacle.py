"""viam-labs:isaac-sim:obstacle - a fixed object the motion planner also sees.

Place it with the standard frame (parent "world") and give the frame a
geometry: a box, sphere or capsule, or set the mesh attribute to a mesh file. RDK puts that geometry in the frame
system, so Viam's motion planner avoids it, and the module adds the same shape
to the Isaac stage as a fixed collider, so the arm, props and cameras meet it
too. Configure the shape once, in the frame.

Attributes:
  world (string, required)  - name of the viam-labs:isaac-sim:world component
  color ([r, g, b])         - 0 to 1 (default [0.7, 0.7, 0.7])
  visual_material (string)  - "wood" or "brushed_metal" instead of color
  static_friction (float)   - >= 0 (default 1)
  dynamic_friction (float)  - >= 0 (default 1)
  mesh (string)             - absolute path to a .stl, .obj or .ply file, instead
                              of frame.geometry. Read as meters, in the frame's axes
  scale (float)             - > 0, multiplies the mesh's vertices (0.001 for a mm file)
  max_triangles (int)       - 4 to 50000 (default 5000); a bigger mesh is decimated
  contact_offset_m (float)  - 0.001 to 0.1 m (default 0.02), mesh only. How far from the
                              surface the physics starts to see a falling body; raise it
                              for faster falls (a mesh has no thickness)

The geometry's translation and orientation place the shape within the frame.
Obstacles never move; world reset leaves them where they are. Removing or
editing the component removes or rebuilds its prim, with no module restart.
"""

import asyncio
import math
import time
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Mapping, Optional, Sequence, Tuple

from typing_extensions import Self
from viam.components.generic import Generic
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import Geometry, Mesh, Pose, ResourceName
from viam.resource.base import ResourceBase
from viam.resource.easy_resource import EasyResource
from viam.resource.types import Model, ModelFamily

from .. import FAMILY, NAMESPACE
from ..obstacle_mesh import (
    DEFAULT_MAX_TRIANGLES,
    DEFAULT_MESH_CONTACT_OFFSET_M,
    MeshData,
    check_contact_offset,
    check_max_triangles,
    check_mesh_source,
    check_scale,
    load_mesh,
)
from ..sim_manager import SimManager, _visual_material_properties
from ..spatial import Quat, Vec3, ov_to_quat, quat_mul, quat_rotate
from .utils import frame_pose, get_attrs, validate_sim_component

DEFAULT_COLOR = (0.7, 0.7, 0.7)
# the module logger: viam-server forwards "viam-isaac-sim..." loggers to machine logs
LOGGER = getLogger("viam-isaac-sim.obstacle")


@dataclass(frozen=True)
class ObstacleSpec:
    """One obstacle's shape and world pose, in meters.

    kind is "box" (size: full x, y, z lengths), "sphere" (size: (radius,)) or
    "capsule" (size: (radius, length tip to tip), along the shape's Z, as in
    Viam) or "mesh" (size: (); the triangles are in mesh, loaded by
    reconfigure, in the frame's axes). position and orientation_wxyz are the shape's centre in the world:
    the frame's pose composed with the geometry's own offset."""

    name: str
    kind: str
    size: Tuple[float, ...]
    position: Vec3
    orientation_wxyz: Quat
    color: Tuple[float, float, float]
    visual_material: Optional[str]
    static_friction: float
    dynamic_friction: float
    mesh_path: Optional[str] = None
    mesh_scale: float = 1.0
    max_triangles: int = DEFAULT_MAX_TRIANGLES
    # PhysX contact offset of a mesh collider (primitives keep the grasp offset)
    contact_offset_m: float = DEFAULT_MESH_CONTACT_OFFSET_M
    # what was loaded: compared, so a changed file is a changed spec
    mesh_digest: Optional[str] = None
    mesh: Optional[MeshData] = field(default=None, compare=False, repr=False)


def _positive(values: Sequence[float], what: str) -> None:
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError(f"{what} must be positive")


def geometry_shape(geometry: Geometry) -> Tuple[str, Tuple[float, ...]]:
    """A Viam frame geometry (mm) as (kind, size in meters)."""
    which = geometry.WhichOneof("geometry_type")
    if which == "box":
        dims = geometry.box.dims_mm
        values = (dims.x, dims.y, dims.z)
        _positive(values, "box dims_mm")
        return "box", tuple(v / 1000.0 for v in values)
    if which == "sphere":
        _positive((geometry.sphere.radius_mm,), "sphere radius_mm")
        return "sphere", (geometry.sphere.radius_mm / 1000.0,)
    if which == "capsule":
        radius, length = geometry.capsule.radius_mm, geometry.capsule.length_mm
        _positive((radius, length), "capsule radius_mm and length_mm")
        if length < 2 * radius:
            raise ValueError("a capsule's length_mm must be at least twice its radius_mm")
        if length == 2 * radius:
            return "sphere", (radius / 1000.0,)
        return "capsule", (radius / 1000.0, length / 1000.0)
    if which == "mesh":
        raise ValueError(
            "mesh geometries aren't supported in frame.geometry; use a box, "
            "sphere or capsule, or set the mesh attribute"
        )
    raise ValueError("set frame.geometry to a box, sphere or capsule")


def _center_quat(center: Pose) -> Quat:
    """A geometry centre's orientation; an unset orientation vector is identity."""
    if center.o_x == center.o_y == center.o_z == 0:
        return (1.0, 0.0, 0.0, 0.0)
    return ov_to_quat(center.o_x, center.o_y, center.o_z, math.radians(center.theta))


def _color(name: str, attrs: Mapping[str, Any]) -> Tuple[float, float, float]:
    color = attrs.get("color", list(DEFAULT_COLOR))
    if not (
        isinstance(color, (list, tuple))
        and len(color) == 3
        and all(
            isinstance(c, (int, float))
            and not isinstance(c, bool)
            and math.isfinite(c)
            and 0.0 <= c <= 1.0
            for c in color
        )
    ):
        raise ValueError(f"{name}: color must be a list of 3 numbers from 0 to 1")
    return (float(color[0]), float(color[1]), float(color[2]))


def _friction(name: str, attrs: Mapping[str, Any], key: str) -> float:
    value = attrs.get(key, 1.0)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name}: {key} must be a number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name}: {key} must be non-negative")
    return value


def parse_obstacle(config: ComponentConfig) -> ObstacleSpec:
    """Everything the obstacle needs from its config; ValueError if invalid."""
    name = config.name
    if not config.HasField("frame"):
        raise ValueError(
            f'{name}: set a frame with parent "world" and a box, sphere or '
            "capsule geometry"
        )
    if config.frame.parent != "world":
        raise ValueError(
            f'{name}: an obstacle\'s frame parent must be "world", '
            f"not {config.frame.parent!r}"
        )
    validate_sim_component(config, needs_source=False)
    attrs = get_attrs(config)
    has_mesh = "mesh" in attrs
    if not has_mesh and (
        "scale" in attrs or "max_triangles" in attrs or "contact_offset_m" in attrs
    ):
        raise ValueError(
            f"{name}: scale, max_triangles and contact_offset_m go with the mesh attribute"
        )
    mesh_fields: dict = {}
    if has_mesh:
        if config.frame.HasField("geometry"):
            raise ValueError(
                f"{name}: set either the mesh attribute or frame.geometry, not both"
            )
        if "visual_material" in attrs:
            raise ValueError(
                f"{name}: visual_material needs UV coordinates a mesh obstacle does "
                "not have; use color"
            )
        mesh_fields = dict(
            mesh_path=check_mesh_source(name, attrs["mesh"]),
            mesh_scale=check_scale(name, attrs.get("scale", 1.0)),
            max_triangles=check_max_triangles(
                name, attrs.get("max_triangles", DEFAULT_MAX_TRIANGLES)
            ),
            contact_offset_m=check_contact_offset(
                name, attrs.get("contact_offset_m", DEFAULT_MESH_CONTACT_OFFSET_M)
            ),
        )
        kind, size = "mesh", ()
    else:
        if not config.frame.HasField("geometry"):
            raise ValueError(f"{name}: set frame.geometry to a box, sphere or capsule")
        try:
            kind, size = geometry_shape(config.frame.geometry)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from None
    visual_material = attrs.get("visual_material")
    if visual_material is not None:
        try:
            _visual_material_properties(visual_material)
        except ValueError as error:
            raise ValueError(f"{name}: {error}") from None
    frame_position, frame_quat = frame_pose(config)
    frame_position = frame_position or (0.0, 0.0, 0.0)
    frame_quat = frame_quat or (1.0, 0.0, 0.0, 0.0)
    if has_mesh:
        # vertices are in the frame's own axes, as RDK treats a Geometries mesh
        # (its centre is the identity), so the frame pose is the mesh pose
        center_quat = (1.0, 0.0, 0.0, 0.0)
        offset = (0.0, 0.0, 0.0)
    else:
        center = config.frame.geometry.center
        center_quat = _center_quat(center)
        offset = quat_rotate(
            frame_quat, (center.x / 1000.0, center.y / 1000.0, center.z / 1000.0)
        )
    return ObstacleSpec(
        name=name,
        kind=kind,
        size=size,
        position=(
            frame_position[0] + offset[0],
            frame_position[1] + offset[1],
            frame_position[2] + offset[2],
        ),
        orientation_wxyz=quat_mul(frame_quat, center_quat),
        color=_color(name, attrs),
        visual_material=visual_material,
        static_friction=_friction(name, attrs, "static_friction"),
        dynamic_friction=_friction(name, attrs, "dynamic_friction"),
        **mesh_fields,
    )


def load_obstacle_mesh(spec: ObstacleSpec) -> ObstacleSpec:
    """spec with its mesh file read (ValueError if unreadable or unusable).
    Reads the file, so reconfigure calls it; validate_config does not."""
    if spec.kind != "mesh":
        return spec
    started = time.monotonic()
    try:
        mesh = load_mesh(spec.mesh_path, spec.mesh_scale, spec.max_triangles)
    except ValueError as error:
        raise ValueError(f"{spec.name}: {error}") from None
    LOGGER.info(
        "%s: %d -> %d triangles (grid cell %.1f mm), %d vertices, bounds %s to %s m, "
        "in %.2f s",
        spec.name,
        mesh.source_triangles,
        mesh.triangle_count,
        mesh.cell_m * 1000,
        len(mesh.vertices),
        tuple(round(v, 3) for v in mesh.bounds()[0]),
        tuple(round(v, 3) for v in mesh.bounds()[1]),
        time.monotonic() - started,
    )
    return replace(spec, mesh=mesh, mesh_digest=mesh.digest)


class IsaacObstacle(Generic, EasyResource):
    MODEL: ClassVar[Model] = Model(ModelFamily(NAMESPACE, FAMILY), "obstacle")

    def __init__(self, name: str) -> None:
        super().__init__(name)
        self._geometries: list[Geometry] = []
        # identifies this instance's prim, so closing an old instance after its
        # replacement was built does not remove the replacement's prim
        self._token: Optional[object] = None

    @classmethod
    def new(
        cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> Self:
        obstacle = cls(config.name)
        obstacle.reconfigure(config, dependencies)
        return obstacle

    @classmethod
    def validate_config(
        cls, config: ComponentConfig
    ) -> Tuple[Sequence[str], Sequence[str]]:
        parse_obstacle(config)
        return validate_sim_component(config, needs_source=False)

    def reconfigure(
        self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]
    ) -> None:
        # a failed load must not leave the previous mesh served to the planner
        self._geometries = []
        # the file is read before anything touches the stage
        spec = load_obstacle_mesh(parse_obstacle(config))
        self._token = SimManager.get().add_obstacle(spec)
        SimManager.get().attached(self, config, dependencies)
        if spec.mesh is not None:
            # the same decimated triangles the stage collides with, as ASCII PLY
            # in meters (RDK reads PLY as meters and converts to mm)
            geometry = Geometry(
                center=Pose(o_z=1),
                mesh=Mesh(content_type="ply", mesh=spec.mesh.ply),
            )
        else:
            geometry = Geometry()
            geometry.CopyFrom(config.frame.geometry)
        geometry.label = self.name
        # RDK plans against the frame config's geometry; this is for direct callers
        self._geometries = [geometry]

    async def close(self) -> None:
        if self._token is not None:
            token, self._token = self._token, None
            await asyncio.to_thread(SimManager.get().remove_obstacle, self.name, token)
        self._geometries = []

    async def get_geometries(self, **kwargs) -> list[Geometry]:
        return list(self._geometries)
