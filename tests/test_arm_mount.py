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

    def get_articulation_controller(self):
        """#68's ur5e default damping is pushed onto the controller of the
        shared articulation when the handle is built."""
        art = self

        class Controller:
            def get_gains(self):
                n = len(art.dof_names)
                return [0.0] * n, [0.0] * n

            def set_gains(self, kps=None, kds=None):
                pass

        return Controller()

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
    UsdPhysics.RigidBodyAPI.Apply(stage.GetPrimAtPath(CARRIAGE))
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
    manager._arm_usd_spawns = {}
    manager._attached = {}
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


# --- review fixes -----------------------------------------------------------


def test_second_copy_of_an_asset_is_rejected_and_leaves_no_prim(env):
    _mount(env)

    with pytest.raises(ValueError, match="wrist_3_joint.*already exist"):
        env.manager._create_arm_isaac("ur2", {"asset": "ur5e", "mount_prim": CARRIAGE})

    assert not env.stage.GetPrimAtPath(f"{RAIL}/ur2").IsValid()
    assert f"{RAIL}/ur2" not in env.manager._arm_articulations


def test_renamed_arm_is_refused_while_the_old_mount_joint_remains(env):
    _mount(env)
    env.manager.remove_arm("ur")  # the rename closes the old arm first

    with pytest.raises(ValueError, match="restart the module"):
        env.manager._create_arm_isaac("ur_renamed", {"asset": "ur5e", "mount_prim": CARRIAGE})

    assert not env.stage.GetPrimAtPath(f"{RAIL}/ur_renamed").IsValid()


def test_bad_initial_joint_count_is_rejected_before_the_stage_is_edited(env):
    with pytest.raises(ValueError, match="needs 6 values"):
        _mount(env, initial_joint_positions_deg=[0.0, 1.0])

    assert env.calls == []  # nothing referenced, nothing reset
    assert not env.stage.GetPrimAtPath(f"{RAIL}/ur").IsValid()


def test_failure_after_referencing_removes_the_asset_again(env):
    with pytest.raises(ValueError, match="not found under"):
        _mount(
            env,
            joint_names=["shoulder_pan_joint", "nope"],
            initial_joint_positions_deg=[0.0, 0.0],
        )

    assert not env.stage.GetPrimAtPath(f"{RAIL}/ur").IsValid()
    assert "reset" not in env.calls


def _joint_stage():
    stage = Usd.Stage.CreateInMemory()
    for path in ("/a", "/a/base", "/a/inertia", "/a/l1", "/a/l2", "/a/world"):
        UsdGeom.Xform.Define(stage, path)
    return stage


def test_mount_prim_must_be_a_rigid_body(env):
    UsdGeom.Xform.Define(env.stage, f"{RAIL}/bracket")
    with pytest.raises(ValueError, match="not a rigid body"):
        _mount(env, mount_prim=f"{RAIL}/bracket")
    assert env.calls == []


def test_mount_refuses_a_prim_path_that_is_not_ours(env):
    UsdGeom.Xform.Define(env.stage, f"{RAIL}/ur")  # a user's link
    with pytest.raises(ValueError, match="already exists in the stage"):
        _mount(env)
    assert env.stage.GetPrimAtPath(f"{RAIL}/ur").IsValid()  # not removed
    assert env.calls == []


def test_joint_names_missing_from_the_asset_fail_before_joint_and_reset(env):
    with pytest.raises(ValueError, match=r"\['nope'\] not found under"):
        _mount(env, joint_names=["shoulder_pan_joint", "nope"])
    assert not env.stage.GetPrimAtPath(f"{RAIL}/ur").IsValid()
    assert "reset" not in env.calls


def test_late_handle_failure_removes_prim_and_leaves_registries_clean(env):
    def boom(*args, **kwargs):
        raise RuntimeError("handle failed")

    env.manager._mounted_arm_handle = boom
    with pytest.raises(RuntimeError, match="handle failed"):
        _mount(env)
    assert not env.stage.GetPrimAtPath(f"{RAIL}/ur").IsValid()
    assert f"{RAIL}/ur" not in env.manager._arm_articulations
    assert f"{RAIL}/ur" not in env.manager._arm_usd_owners
    assert env.calls.count("reset") == 2  # the mount's, then the undo's
    view = env.art._articulation_view
    assert view._is_initialized is False


def test_remount_warns_when_mount_attributes_differ(env, monkeypatch):
    from isaac_module import sim_manager

    _mount(env)
    env.manager.remove_arm("ur")
    warnings = []
    monkeypatch.setattr(sim_manager.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    _mount(env, mount_position=[0.0, 0.5, 0.0])
    assert len(warnings) == 1 and "mount_position" in warnings[0][-1]
    warnings.clear()
    env.manager.remove_arm("ur")
    _mount(env)  # same attributes as the first mount: silent
    assert warnings == []


def test_world_anchors_include_empty_body1_and_world_named_bodies():
    stage = _joint_stage()
    _define_joint(stage, UsdPhysics.FixedJoint, "/a/j_no_body0", None, "/a/base")
    no_body1 = UsdPhysics.FixedJoint.Define(stage, "/a/j_no_body1")
    no_body1.CreateBody0Rel().SetTargets([Sdf.Path("/a/base")])
    _define_joint(stage, UsdPhysics.FixedJoint, "/a/j_world0", "/a/world", "/a/base")
    _define_joint(stage, UsdPhysics.FixedJoint, "/a/j_world1", "/a/base", "/a/world")
    _define_joint(stage, UsdPhysics.FixedJoint, "/a/j_link", "/a/base", "/a/inertia")

    from isaac_module.sim_manager import _deactivate_world_joints

    pinned = _deactivate_world_joints(Usd, UsdPhysics, stage.GetPrimAtPath("/a"))

    assert sorted(pinned) == ["/a/j_no_body0", "/a/j_no_body1", "/a/j_world0", "/a/j_world1"]
    assert stage.GetPrimAtPath("/a/j_link").IsActive()


def test_root_link_climbs_from_a_mid_chain_joint_but_not_past_fixed_ancestors():
    stage = _joint_stage()
    _define_joint(stage, UsdPhysics.FixedJoint, "/a/fix", "/a/base", "/a/inertia")
    _define_joint(stage, UsdPhysics.RevoluteJoint, "/a/j1", "/a/inertia", "/a/l1")
    _define_joint(stage, UsdPhysics.RevoluteJoint, "/a/j2", "/a/l1", "/a/l2")

    from isaac_module.sim_manager import _walk_up_to_root_link

    root = stage.GetPrimAtPath("/a")
    assert _walk_up_to_root_link(Usd, root, "/a/l1") == "/a/inertia"  # subset j2.. pins the chain root
    assert _walk_up_to_root_link(Usd, root, "/a/inertia") == "/a/inertia"  # fixed base_link stays above


def test_frame_mismatch_warns_with_both_poses():
    from isaac_module.models.arm import _warn_mount_frame_mismatch

    warnings = []
    logger = SimpleNamespace(warning=lambda *a: warnings.append(a))
    attrs = {"asset": "ur5e", "mount_prim": CARRIAGE, "mount_position": [0, 0, 0.05]}

    matching = _config(attrs)
    matching.frame.translation.z = 50.0
    _warn_mount_frame_mismatch(logger, matching, attrs)
    assert warnings == []

    off = _config(attrs)
    off.frame.translation.z = 80.0
    _warn_mount_frame_mismatch(logger, off, attrs)
    assert len(warnings) == 1
    assert (0.0, 0.0, 80.0) in warnings[0] and (0.0, 0.0, 50.0) in warnings[0]

    turned = _config({**attrs, "mount_orientation_rpy_deg": [0, 0, 90]})
    turned.frame.translation.z = 50.0  # identity orientation against a 90 degree mount
    _warn_mount_frame_mismatch(logger, turned, {**attrs, "mount_orientation_rpy_deg": [0, 0, 90]})
    assert len(warnings) == 2


def test_frame_parent_to_a_mount_robot_does_not_warn_about_position(monkeypatch):
    from isaac_module.models import utils

    warnings = []
    monkeypatch.setattr(utils.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    mounted = _config({"asset": "ur5e", "mount_prim": CARRIAGE})
    attrs = {"asset": "ur5e", "mount_prim": CARRIAGE}
    assert utils.apply_frame_to_attrs(mounted, dict(attrs)) == attrs
    assert warnings == []
    plain = _config({"asset": "ur5e"})
    utils.apply_frame_to_attrs(plain, {})
    assert len(warnings) == 1


def test_validate_takes_the_part_after_the_last_colon_of_a_remote_frame_parent():
    deps, _ = IsaacArm.validate_config(
        _config({"asset": "ur5e", "mount_prim": CARRIAGE}, parent="remote:rail")
    )
    assert list(deps) == ["sim-world", "rail"]


def test_world_reset_refreshes_planar_swerve_and_gripper_indices():
    import numpy as np

    from isaac_module.sim_manager import (
        IsaacGripperHandle,
        PlanarJointBaseHandle,
        SwerveBaseHandle,
    )
    controller = SimpleNamespace(
        get_gains=lambda: (np.ones(12), np.ones(12)), set_gains=lambda kps, kds: None
    )
    art = SimpleNamespace(
        dof_names=["x", "y", "yaw", "s0", "d0", "f1", "f2"],
        get_articulation_controller=lambda: controller,
    )
    planar = PlanarJointBaseHandle(SimpleNamespace(), art, [0, 1, 2], ["x", "y", "yaw"])
    drive = SimpleNamespace(
        modules=[SimpleNamespace(position=(0.1, 0.1)), SimpleNamespace(position=(-0.1, 0.1))],
        reset=lambda: None,
    )
    swerve = SwerveBaseHandle(
        SimpleNamespace(), art, None, drive, [3], [4], 0.05, "+x", ["s0"], ["d0"]
    )
    gripper = IsaacGripperHandle(
        SimpleNamespace(), art, "f1", 0.04, 0.0, 0.001, position_unit="m",
        coupled_drive_joints=("f2",), drive_coupled=True,
    )
    assert gripper._drive_indices == [5, 6]

    manager = object.__new__(SimManager)
    manager._handles = {"p": ({}, planar), "s": ({}, swerve), "g": ({}, gripper)}
    manager._shared_bases = []
    manager.world = SimpleNamespace(reset=lambda: setattr(
        art, "dof_names", ["rail", "x", "y", "yaw", "f1", "f2", "s0", "d0"]
    ))
    manager._reset_world()

    assert planar._indices == [1, 2, 3]
    assert (swerve._steer, swerve._wheels) == ([6], [7])
    assert (gripper._index, gripper._measure_indices, gripper._drive_indices) == (4, [4, 5], [4, 5])


def test_second_gripper_with_an_existing_finger_joint_is_rejected(env, monkeypatch):
    arm = _mount(env)
    env.art.dof_names = [*env.art.dof_names, "finger_joint"]  # the first gripper's finger
    manager = env.manager
    monkeypatch.setattr(manager, "_resolve_usd", lambda attrs: ("/g.usd", {}))
    monkeypatch.setattr(manager, "_prepared_asset_layer", lambda *a: ("/g.usd", {}))
    stage = env.stage

    def add_gripper(usd_path, prim_path):
        UsdGeom.Xform.Define(stage, prim_path)
        UsdGeom.Xform.Define(stage, f"{prim_path}/base_link")
        _define_joint(
            stage, UsdPhysics.RevoluteJoint, f"{prim_path}/joints/finger_joint",
            f"{prim_path}/base_link", f"{prim_path}/base_link",
        )

    manager._isaac.add_reference_to_stage = add_gripper
    with pytest.raises(ValueError, match=r"finger joints \['finger_joint'\] already exist"):
        manager._create_gripper_isaac("g2", {"asset": "robotiq_2f_85"}, {}, arm)

    assert not stage.GetPrimAtPath(f"{arm._prim_path}/Gripper").IsValid()


def test_mount_on_a_wheeled_base_is_refused(monkeypatch):
    """In Isaac the mounted arm broke the base's spawn pose and wheel drive."""
    from types import SimpleNamespace

    import pytest
    import pxr

    monkeypatch.setattr(pxr, "PhysxSchema", SimpleNamespace(), raising=False)

    from isaac_module.sim_manager import SimManager

    manager = object.__new__(SimManager)
    manager._arm_articulations = {"/World/jackal": object()}
    manager._shared_bases = [(object(), "/World/jackal", ("w1", "w2"))]
    manager._resolve_usd = lambda attrs: ("/x/ur5e.usd", {"joint_names": ["a"]})
    manager._mount_robot_path = lambda prim: "/World/jackal"
    manager._isaac = SimpleNamespace(get_prim_at_path=lambda p: None)
    with pytest.raises(ValueError, match="wheeled base"):
        manager._create_mounted_arm_isaac(
            "ur", {"asset": "ur5e", "mount_prim": "/World/jackal/base_link"}
        )


def test_frame_parent_world_on_the_depends_on_route_does_not_warn_about_position():
    from isaac_module.models.arm import _warn_mount_frame_mismatch

    warnings = []
    logger = SimpleNamespace(warning=lambda *a: warnings.append(a))
    attrs = {"asset": "ur5e", "mount_prim": CARRIAGE, "mount_position": [0, 0, 0.05]}
    config = _config(attrs, parent="world", depends_on=["rail"])
    config.frame.translation.z = 900.0  # a world pose, not the mount pose
    _warn_mount_frame_mismatch(logger, config, attrs)
    assert warnings == []


def test_mounted_arm_with_mid_chain_joint_names_keeps_the_first_joints_parent_as_base(env, tmp_path):
    urdf = tmp_path / "arm.urdf"
    urdf.write_text("<robot/>")
    # asset: base -j_lift- lift -j1- l1 -j2- l2; the arm drives j1, j2 only
    def add_reference(usd_path, prim_path):
        for link in ("base", "lift", "l1", "l2"):
            UsdGeom.Xform.Define(env.stage, f"{prim_path}/{link}")
        UsdPhysics.ArticulationRootAPI.Apply(env.stage.GetPrimAtPath(f"{prim_path}/base"))
        for joint, parent, child in (
            ("j_lift", "base", "lift"), ("j1", "lift", "l1"), ("j2", "l1", "l2"),
        ):
            _define_joint(
                env.stage, UsdPhysics.RevoluteJoint, f"{prim_path}/joints/{joint}",
                f"{prim_path}/{parent}", f"{prim_path}/{child}",
            )

    env.manager._isaac.add_reference_to_stage = lambda usd_path, prim_path: add_reference(
        usd_path, prim_path
    )
    env.art.refresh = lambda: setattr(env.art, "dof_names", ["rail_joint", "j1", "j2"])
    env.manager._resolve_usd = lambda attrs: ("/converted/arm.usd", {})  # the URDF import needs Isaac
    handle = env.manager._create_arm_isaac(
        "ur",
        {"usd_path": str(urdf), "joint_names": ["j1", "j2"], "mount_prim": CARRIAGE},
    )
    # the mount joint still attaches the asset's root link ...
    joint = UsdPhysics.FixedJoint(env.stage.GetPrimAtPath(f"{RAIL}/ur/MountFixedJoint"))
    assert joint.GetBody1Rel().GetTargets() == [Sdf.Path(f"{RAIL}/ur/base")]
    # ... but the kinematics base is the link j1 hangs off
    assert handle._base_prim.prim_path == f"{RAIL}/ur/lift"


def test_end_position_in_the_base_frame_of_a_mounted_arm_is_un_yawed(env):
    handle = _mount(env)  # ur5e: base_yaw_offset_deg 180
    # link pose = M * Rz(180) with M at (1, 2, 3); end 0.5 m along M's y, not turned in M
    handle._base_prim = SimpleNamespace(
        prim_path=handle._base_prim.prim_path,
        get_world_pose=lambda: ((1.0, 2.0, 3.0), (0.0, 0.0, 0.0, 1.0)),
    )
    handle._ee = SimpleNamespace(
        get_world_pose=lambda: ((1.0, 2.5, 3.0), (1.0, 0.0, 0.0, 0.0))
    )
    handle._sim = SimpleNamespace(run=lambda fn: fn())

    position, rotation = handle.get_end_pose_in_base()

    assert position == pytest.approx((0.0, 0.5, 0.0), abs=1e-9)
    assert abs(rotation[0]) == pytest.approx(1.0, abs=1e-9)  # identity: the offset cancelled the yaw


def test_mount_robot_without_joint_names_warns_when_an_arm_mounts(env, monkeypatch):
    from isaac_module import sim_manager

    warnings = []
    monkeypatch.setattr(sim_manager.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    env.manager._arm_usd_owners[RAIL] = "rail"
    env.manager._handles["rail"] = ({"usd_path": "/rail.urdf"}, object())
    _mount(env)
    assert len(warnings) == 1 and "joint_names" in warnings[0][0]


def test_mounted_arm_seeds_its_target_from_the_clamped_initial_pose(env, monkeypatch):
    """_author_initial_joint_state clamps values within the tolerance of a
    limit (#62); the mounted arm's handle must start from what was authored."""
    import math

    from isaac_module import sim_manager

    authored = sim_manager._author_initial_joint_state

    def clamping(prim, joints, values):
        authored(prim, joints, values)
        return [179.9] + list(values[1:])

    monkeypatch.setattr(sim_manager, "_author_initial_joint_state", clamping)
    handle = _mount(env, initial_joint_positions_deg=[180.4, -90.0, 90.0, -90.0, -90.0, 0.0])
    assert handle._target[0] == pytest.approx(math.radians(179.9))
