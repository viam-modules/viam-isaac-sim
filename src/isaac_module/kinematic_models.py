"""The kinematic model files this module ships for its known arms and grippers.

Each is built from the maker's robot description by
tools/build_kinematic_models.py: the robot's links and joints, its collision
meshes, and one GLB per link for a 3D viewer. An arm or gripper serves its
model through GetKinematics and the GLBs through Get3DModels.
"""

from __future__ import annotations

import math
from functools import cache
from pathlib import Path

from viam.kinematics import read_kinematic_model_file
from viam.proto.common import JointType, KinematicJoint, KinematicModel, Mesh

MODELS_DIR = Path(__file__).resolve().parent / "assets" / "kinematic_models"


@cache
def bundled(relative: str) -> KinematicModel:
    """A shipped model, by its path under assets/kinematic_models. Cached: the
    files never change, and the SDK copies a model before it sends one."""
    return read_kinematic_model_file(MODELS_DIR / relative)


def driven_joints(model: KinematicModel) -> list[KinematicJoint]:
    """The joints a model takes an input for: those that mimic no other."""
    return [joint for joint in model.joints if not joint.HasField("mimic")]


def input_limits(joint: KinematicJoint) -> tuple[float, float]:
    """A joint's limits as inputs are given: radians, or mm for a prismatic
    joint (the model itself holds degrees and mm)."""
    scale = 1.0 if joint.type == JointType.JOINT_TYPE_PRISMATIC else math.pi / 180.0
    return joint.limits.min * scale, joint.limits.max * scale


def link_models(model: KinematicModel) -> dict[str, Mesh]:
    """Each link's GLB keyed by link id, as Get3DModels serves them: a viewer
    draws one on the geometry labelled <component>:<link id>."""
    models = {}
    for link in model.links:
        for geometry in link.visual:
            if geometry.WhichOneof("geometry_type") == "mesh" and geometry.mesh.mesh:
                models[link.id] = Mesh(content_type="model/gltf-binary", mesh=geometry.mesh.mesh)
                break
    return models
