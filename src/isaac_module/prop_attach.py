"""Props attached to a gripper: a held prop rides the gripper's arm link.

A parallel gripper's physics grip does not always hold a prop while the arm
moves. attach welds the prop's rigid body to the link that carries the
gripper (the arm's end-effector link) with a PhysX fixed joint, at the prop's
pose relative to the link at that moment, so physics carries the prop with the
jaws on every substep and nothing jumps when the joint appears. detach removes
the joint and zeroes the prop's velocity, so the prop is released where it is
and falls or rests under physics from there. This is the weld that the
suction gripper uses, applied to a prop that a caller names.

Everything here runs on the sim thread.
"""

from dataclasses import dataclass
from typing import Any, Callable, Optional

from viam.logging import getLogger

from .spatial import Quat, Vec3, pose_in_frame, quat_mul, quat_rotate

LOGGER = getLogger("viam-isaac-sim.attach")


@dataclass(frozen=True)
class Attachment:
    prop: str
    gripper: str
    link: str  # prim path of the link the prop is welded to; "" in mock mode
    joint: str  # prim path of the fixed joint; "" in mock mode
    offset_position: Vec3  # the prop's pose in the link's frame, meters
    offset_orientation: Quat  # (w, x, y, z)

    def as_dict(self) -> dict[str, Any]:
        return {
            "prop": self.prop,
            "gripper": self.gripper,
            "link": self.link,
            "offset": {
                "position": list(self.offset_position),
                "orientation_wxyz": list(self.offset_orientation),
            },
        }


def _floats(pose: Any) -> tuple[Vec3, Quat]:
    position, rotation = pose
    return (
        tuple(float(v) for v in position[:3]),  # type: ignore[return-value]
        tuple(float(v) for v in rotation[:4]),
    )


class PropAttachments:
    """The props attached to grippers, by prop name. ``sim`` is the
    SimManager, which supplies ``mock``, ``_isaac`` and ``world``;
    ``read_prop_pose`` returns a prop's world pose on the sim thread."""

    def __init__(self, sim: Any, read_prop_pose: Callable[[str], tuple[Vec3, Quat]]):
        self._sim = sim
        self._read_prop_pose = read_prop_pose
        self._by_prop: dict[str, Attachment] = {}

    def get(self, prop: str) -> Optional[Attachment]:
        return self._by_prop.get(prop)

    def snapshot(self) -> dict[str, str]:
        """prop -> gripper, for status."""
        # list(): status reads this off the sim thread
        return {prop: a.gripper for prop, a in list(self._by_prop.items())}

    def attach(
        self,
        prop: str,
        gripper: str,
        link_pose: tuple[Vec3, Quat],
        link_path: str,
        prop_pose: Optional[tuple[Vec3, Quat]] = None,
    ) -> Attachment:
        """Weld prop to the link at its current pose relative to the link. A
        prop that is already attached is detached first. prop_pose is the
        prop's world pose when the caller has just set it: PhysX may report a
        teleport only after the next step, so a read could return the old pose."""
        self.release(prop)
        if not self._sim.mock:
            link_path, link_pose = self._rigid_link(link_path, link_pose)
        prop_position, prop_rotation = (
            prop_pose if prop_pose is not None else self._read_prop_pose(prop)
        )
        offset_position, offset_rotation = pose_in_frame(
            link_pose[0], link_pose[1], prop_position, prop_rotation
        )
        joint = ""
        if not self._sim.mock:
            body = self._rigid_body(prop)
            joint = f"{link_path}/attach_{prop}"
            if body != f"/World/{prop}":
                # the joint holds the body, which may sit below the prop's
                # root: chain the body's pose in the root's frame onto the
                # prop's offset
                root_position, root_rotation = self._usd_pose(f"/World/{prop}")
                body_position, body_rotation = self._usd_pose(body)
                in_root_position, in_root_rotation = pose_in_frame(
                    root_position, root_rotation, body_position, body_rotation
                )
                rotated = quat_rotate(offset_rotation, in_root_position)
                local_position = (
                    offset_position[0] + rotated[0],
                    offset_position[1] + rotated[1],
                    offset_position[2] + rotated[2],
                )
                local_rotation = quat_mul(offset_rotation, in_root_rotation)
            else:
                local_position, local_rotation = offset_position, offset_rotation
            self._weld(link_path, body, joint, local_position, local_rotation)
        attachment = Attachment(
            prop=prop,
            gripper=gripper,
            link=link_path if not self._sim.mock else "",
            joint=joint,
            offset_position=offset_position,
            offset_orientation=offset_rotation,
        )
        self._by_prop[prop] = attachment
        LOGGER.info("attached %r to gripper %r", prop, gripper)
        return attachment

    def release(self, prop: str) -> Optional[Attachment]:
        """Detach prop if it is attached: remove its joint and zero its
        velocity. Returns the attachment that ended, or None."""
        attachment = self._by_prop.pop(prop, None)
        if attachment is None:
            return None
        if not self._sim.mock:
            try:
                self._unweld(attachment)
            finally:
                self.zero_velocity(prop)
        LOGGER.info("detached %r from gripper %r", prop, attachment.gripper)
        return attachment

    def release_gripper(self, gripper: str) -> list[str]:
        """Detach every prop attached to gripper."""
        props = [p for p, a in self._by_prop.items() if a.gripper == gripper]
        for prop in props:
            self.release(prop)
        return props

    def release_all(self) -> None:
        for prop in list(self._by_prop):
            self.release(prop)

    # -- Isaac ---------------------------------------------------------------
    def _usd_pose(self, path: str) -> tuple[Vec3, Quat]:
        return _floats(
            self._sim._isaac.SingleXFormPrim(
                path, reset_xform_properties=False
            ).get_world_pose()
        )

    def _rigid_body(self, prop: str) -> str:
        """The prop prim if it is a rigid body, else its one descendant that
        is. A joint to a prim that is not a rigid body anchors to the world,
        and a kinematic body ignores the joint, so both are refused."""
        from pxr import Usd, UsdPhysics

        root = self._sim._isaac.get_prim_at_path(f"/World/{prop}")
        if root is None or not root.IsValid():
            raise ValueError(f"prop {prop!r} has no prim at /World/{prop}")
        if root.HasAPI(UsdPhysics.RigidBodyAPI):
            body = root
        else:
            bodies = [
                p
                for p in Usd.PrimRange(root)
                if p != root and p.HasAPI(UsdPhysics.RigidBodyAPI)
            ]
            if len(bodies) != 1:
                raise ValueError(
                    f"prop {prop!r} must have exactly one rigid body to attach, "
                    f"found {len(bodies)}"
                )
            body = bodies[0]
        if UsdPhysics.RigidBodyAPI(body).GetKinematicEnabledAttr().Get():
            raise ValueError(f"prop {prop!r} is kinematic and cannot be attached")
        return str(body.GetPath())

    def _rigid_link(
        self, link_path: str, link_pose: tuple[Vec3, Quat]
    ) -> tuple[str, tuple[Vec3, Quat]]:
        """The rigid body the joint can hold: the link itself, or its nearest
        ancestor that is a rigid body when the arm's end effector is a plain
        Xform such as a tool frame. A joint to a prim that is not a rigid body
        anchors to the world, which would freeze the prop in the air."""
        from pxr import UsdPhysics

        prim = self._sim._isaac.get_prim_at_path(link_path)
        current = prim
        while (
            current is not None
            and current.IsValid()
            and not current.IsPseudoRoot()
            and not current.HasAPI(UsdPhysics.RigidBodyAPI)
        ):
            current = current.GetParent()
        if current is None or not current.IsValid() or current.IsPseudoRoot():
            raise ValueError(f"{link_path} has no rigid body to attach a prop to")
        path = str(current.GetPath())
        if path == link_path:
            return link_path, link_pose
        return path, _floats(
            self._sim._isaac.SingleXFormPrim(
                path, reset_xform_properties=False
            ).get_world_pose()
        )

    def _weld(
        self, link: str, body: str, joint_path: str, position: Vec3, rotation: Quat
    ) -> None:
        from pxr import Gf, Sdf, UsdPhysics

        stage = self._sim._isaac.get_prim_at_path(link).GetStage()
        joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(link)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(body)])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*position))
        joint.CreateLocalRot0Attr(Gf.Quatf(rotation[0], Gf.Vec3f(*rotation[1:])))
        joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
        joint.CreateLocalRot1Attr(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
        # the arm is an articulation; the suction weld and Isaac's own
        # surface gripper keep their joints out of the articulation tree too
        joint.CreateExcludeFromArticulationAttr(True)

    def _unweld(self, attachment: Attachment) -> None:
        prim = self._sim._isaac.get_prim_at_path(attachment.link)
        if prim is not None and prim.IsValid():
            prim.GetStage().RemovePrim(attachment.joint)

    def zero_velocity(self, prop: str) -> None:
        """Release the prop at rest. A cube prop is a scene object with
        velocity setters; for another prop, the rigid body's USD velocity
        attributes are written, which PhysX reads while playing."""
        import numpy as np

        scene_object = self._sim.world.scene.get_object(prop)
        if scene_object is not None and hasattr(scene_object, "set_linear_velocity"):
            scene_object.set_linear_velocity(np.zeros(3))
            scene_object.set_angular_velocity(np.zeros(3))
            return
        from pxr import Gf, UsdPhysics

        try:
            body = self._sim._isaac.get_prim_at_path(self._rigid_body(prop))
        except ValueError:
            return
        api = UsdPhysics.RigidBodyAPI(body)
        api.CreateVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
        api.CreateAngularVelocityAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
