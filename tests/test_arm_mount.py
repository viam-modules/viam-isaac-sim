"""An arm mounted on a link of another robot's articulation (mount_prim),
authored on a real in-memory USD stage with stand-ins for the isaac namespace."""

import math
from types import SimpleNamespace

import pytest

pytest.importorskip("pxr")
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.arm import IsaacArm
from isaac_module.sim_manager import (
    UR_JOINT_NAMES,
    MockArmHandle,
    SimManager,
)

RAIL = "/World/rail"
CARRIAGE = f"{RAIL}/carriage"


def _config(attrs: dict, parent: str | None = "rail", depends_on=()) -> ComponentConfig:
    config = ComponentConfig(
        name="ur",
        attributes=dict_to_struct({"world": "sim-world", **attrs}),
        depends_on=list(depends_on),
    )
    if parent is not None:
        config.frame.parent = parent
    return config


def _define_joint(stage, cls, path, body0, body1):
    joint = cls.Define(stage, path)
    if body0:
        joint.CreateBody0Rel().SetTargets([Sdf.Path(body0)])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(body1)])
    return joint


class _Art:
    """The rail's articulation: gains the arm's DOFs once the world resets."""

    def __init__(self, stage):
        self._stage = stage
        self.dof_names = ["rail_joint"]
        self._articulation_view = SimpleNamespace(
            _is_initialized=True, _physics_view=object(), _default_joints_state=object()
        )

    def refresh(self):
        if self._stage.GetPrimAtPath(f"{RAIL}/ur/MountFixedJoint").IsValid():
            self.dof_names = ["rail_joint", *UR_JOINT_NAMES]


@pytest.fixture
def env(monkeypatch):
    import pxr

    def apply_state(prim, axis):
        def create(attr):
            def write(value):
                prim.CreateAttribute(f"state:{axis}:physics:{attr}", Sdf.ValueTypeNames.Float).Set(value)

            return write

        return SimpleNamespace(
            CreatePositionAttr=create("position"), CreateVelocityAttr=create("velocity")
        )

    # usd-core has no PhysX schemas; the asset never applies the articulation one
    monkeypatch.setattr(
        pxr,
        "PhysxSchema",
        SimpleNamespace(
            PhysxArticulationAPI=UsdPhysics.MassAPI,
            JointStateAPI=SimpleNamespace(Apply=apply_state),
        ),
        raising=False,
    )
    stage = Usd.Stage.CreateInMemory()
    for path in (RAIL, f"{RAIL}/base_link", CARRIAGE):
        UsdGeom.Xform.Define(stage, path)
    art = _Art(stage)
    calls = []

    def add_reference(usd_path, prim_path):
        calls.append(("ref", usd_path, prim_path))
        UsdGeom.Xform.Define(stage, prim_path)
        for link in ("base_link", "shoulder_link", "wrist_3_link"):
            UsdGeom.Xform.Define(stage, f"{prim_path}/{link}")
        UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(f"{prim_path}/base_link"))
        _define_joint(
            stage, UsdPhysics.FixedJoint, f"{prim_path}/joints/root_joint", None,
            f"{prim_path}/base_link",
        )
        for name in UR_JOINT_NAMES:
            _define_joint(
                stage, UsdPhysics.RevoluteJoint, f"{prim_path}/joints/{name}",
                f"{prim_path}/base_link", f"{prim_path}/shoulder_link",
            )

    def reset():
        calls.append("reset")
        art.refresh()

    manager = object.__new__(SimManager)
    manager._arm_articulations = {RAIL: art}
    manager._arm_usd_owners = {}
    manager._handles = {}
    manager._shared_bases = []
    manager.world = SimpleNamespace(reset=reset)
    manager._isaac = SimpleNamespace(
        get_assets_root_path=lambda: "/assets",
        add_reference_to_stage=add_reference,
        get_prim_at_path=stage.GetPrimAtPath,
        SingleXFormPrim=lambda path: SimpleNamespace(prim_path=path),
    )
    return SimpleNamespace(manager=manager, stage=stage, art=art, calls=calls)


def _mount(env, **extra):
    attrs = {"asset": "ur5e", "mount_prim": CARRIAGE, **extra}
    return env.manager._create_arm_isaac("ur", attrs)


def test_asset_is_referenced_under_the_mount_robot_and_roots_removed(env):
    _mount(env)

    assert env.calls[0] == ("ref", "/assets/Isaac/Robots/UniversalRobots/ur5e/ur5e.usd", f"{RAIL}/ur")
    root = env.stage.GetPrimAtPath(f"{RAIL}/ur/base_link")
    assert not root.HasAPI(UsdPhysics.ArticulationRootAPI)


def test_mount_link_is_fixed_to_the_asset_root_link_with_the_local_pose(env):
    _mount(env, mount_position=[0.0, 0.1, 0.2], mount_orientation_rpy_deg=[0, 0, 90])

    joint = UsdPhysics.FixedJoint(env.stage.GetPrimAtPath(f"{RAIL}/ur/MountFixedJoint"))
    assert joint.GetBody0Rel().GetTargets() == [Sdf.Path(CARRIAGE)]
    assert joint.GetBody1Rel().GetTargets() == [Sdf.Path(f"{RAIL}/ur/base_link")]
    assert tuple(joint.GetLocalPos0Attr().Get()) == pytest.approx((0.0, 0.1, 0.2))
    assert tuple(joint.GetLocalPos1Attr().Get()) == (0.0, 0.0, 0.0)
    # ur5e's 180 degree base yaw offset is stacked on the 90 degree mount yaw
    rot = joint.GetLocalRot0Attr().Get()
    assert rot.GetReal() == pytest.approx(math.cos(math.radians(270) / 2), abs=1e-6)
    assert tuple(rot.GetImaginary()) == pytest.approx(
        (0.0, 0.0, math.sin(math.radians(270) / 2)), abs=1e-6
    )
    assert joint.GetLocalRot1Attr().Get().GetReal() == 1.0


def test_known_asset_without_yaw_offset_uses_the_plain_mount_rotation(env):
    env.manager._create_arm_isaac(
        "ur", {"asset": "ur10", "mount_prim": CARRIAGE, "mount_orientation_rpy_deg": [0, 0, 90]}
    )
    rot = UsdPhysics.FixedJoint(
        env.stage.GetPrimAtPath(f"{RAIL}/ur/MountFixedJoint")
    ).GetLocalRot0Attr().Get()
    assert rot.GetReal() == pytest.approx(math.cos(math.radians(45)), abs=1e-6)


def test_world_anchoring_joint_of_the_asset_is_deactivated(env):
    _mount(env)
    assert not env.stage.GetPrimAtPath(f"{RAIL}/ur/joints/root_joint").IsActive()
    assert env.stage.GetPrimAtPath(f"{RAIL}/ur/joints/shoulder_pan_joint").IsActive()


def test_view_is_invalidated_then_world_reset(env):
    view = env.art._articulation_view
    _mount(env)

    assert env.calls[-1] == "reset"
    assert view._is_initialized is False
    assert view._physics_view is None
    assert view._default_joints_state is None


def test_handle_drives_the_asset_joints_on_the_mount_articulation(env):
    handle = _mount(env)

    assert handle._art is env.art
    assert handle.joint_names() == tuple(UR_JOINT_NAMES)
    assert handle._joint_indices == [1, 2, 3, 4, 5, 6]  # after rail_joint
    assert env.manager._arm_articulations[f"{RAIL}/ur"] is env.art
    assert env.manager._arm_usd_owners[f"{RAIL}/ur"] == "ur"
    assert handle._ee.prim_path == f"{RAIL}/ur/wrist_3_link"
    assert handle._base_prim.prim_path == f"{RAIL}/ur/base_link"
    # Rz(-180): the Viam base frame is the USD root link un-yawed
    assert handle._base_prim_offset == pytest.approx((0.0, 0.0, 0.0, -1.0), abs=1e-9)


def test_explicit_joint_names_and_usd_path_find_the_root_link_from_the_first_joint(env):
    handle = env.manager._create_arm_isaac(
        "ur",
        {
            "usd_path": "/robots/arm.usd",
            "joint_names": list(UR_JOINT_NAMES),
            "mount_prim": CARRIAGE,
        },
    )
    joint = UsdPhysics.FixedJoint(env.stage.GetPrimAtPath(f"{RAIL}/ur/MountFixedJoint"))
    assert joint.GetBody1Rel().GetTargets() == [Sdf.Path(f"{RAIL}/ur/base_link")]
    assert handle.joint_names() == tuple(UR_JOINT_NAMES)
    assert handle._base_prim_offset is None


def test_initial_joint_positions_are_authored_on_the_mounted_joints(env):
    home = [10.0, -90.0, 90.0, -90.0, -90.0, 0.0]
    _mount(env, initial_joint_positions_deg=home)

    joint = env.stage.GetPrimAtPath(f"{RAIL}/ur/joints/shoulder_lift_joint")
    assert joint.GetAttribute("drive:angular:physics:targetPosition").Get() == -90.0
    assert joint.GetAttribute("state:angular:physics:position").Get() == -90.0


def test_closed_arm_remounts_without_a_second_joint_or_reset(env):
    _mount(env)
    env.manager.remove_arm("ur")
    calls = list(env.calls)
    handle = _mount(env)

    assert env.calls == calls
    assert handle._art is env.art


def test_unknown_mount_prim_is_rejected(env):
    with pytest.raises(ValueError, match="prim not found"):
        _mount(env, mount_prim=f"{RAIL}/nope")
    assert "reset" not in env.calls


def test_mount_before_the_mount_robot_exists_is_rejected(env):
    env.manager._arm_articulations.clear()
    with pytest.raises(ValueError, match="not in an articulation.*depends_on"):
        _mount(env)


def test_mount_prim_without_an_asset_is_rejected(env):
    with pytest.raises(ValueError, match="needs an asset or usd_path"):
        env.manager._create_arm_isaac("ur", {"mount_prim": CARRIAGE})


def test_mock_arm_accepts_mount_prim():
    manager = SimManager()
    manager.mock = True
    handle = MockArmHandle(manager, "ur", {"asset": "ur5e", "mount_prim": CARRIAGE})
    assert handle.joint_names() == tuple(UR_JOINT_NAMES)


# --- validate_config -------------------------------------------------------


def test_validate_returns_the_mount_robot_as_a_dependency_from_the_frame_parent():
    deps, _ = IsaacArm.validate_config(_config({"asset": "ur5e", "mount_prim": CARRIAGE}))
    assert list(deps) == ["sim-world", "rail"]


def test_validate_takes_the_mount_robot_from_depends_on_without_a_frame():
    deps, _ = IsaacArm.validate_config(
        _config({"asset": "ur5e", "mount_prim": CARRIAGE}, parent=None, depends_on=["rail"])
    )
    assert list(deps) == ["sim-world", "rail"]


@pytest.mark.parametrize(
    ("attrs", "parent", "depends", "match"),
    (
        ({"asset": "ur5e", "mount_prim": CARRIAGE}, "world", (), "frame parent"),
        ({"asset": "ur5e", "mount_prim": CARRIAGE}, None, (), "frame parent"),
        ({"mount_prim": CARRIAGE, "prim_path": "/World/x"}, "rail", (), "needs \"asset\""),
        ({"asset": "ur5e", "mount_prim": "carriage"}, "rail", (), "absolute prim path"),
        ({"asset": "ur5e", "mount_prim": CARRIAGE, "prim_path": "/W/x"}, "rail", (), "prim_path cannot"),
        ({"asset": "ur5e", "mount_prim": CARRIAGE, "mount_position": [0, 1]}, "rail", (), "three finite"),
        ({"asset": "ur5e", "mount_position": [0, 0, 0]}, "rail", (), "needs mount_prim"),
    ),
)
def test_validate_rejects_bad_mount_config(attrs, parent, depends, match):
    with pytest.raises(ValueError, match=match):
        IsaacArm.validate_config(_config(attrs, parent=parent, depends_on=depends))
