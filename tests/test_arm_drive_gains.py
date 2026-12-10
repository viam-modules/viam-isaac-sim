"""Arm drive_stiffness / drive_damping: validation, per-arm DOF indices on a
shared articulation, USD authoring per joint type, UR defaults, and
reapplication after a world reset."""

from types import SimpleNamespace

import numpy as np
import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module import sim_manager
from isaac_module.models.arm import IsaacArm
from isaac_module.sim_manager import (
    asset_default_gain,
    KNOWN_ASSETS,
    MockArmHandle,
    SimManager,
    _author_arm_drive_gains,
    parse_drive_gain,
)

UR = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
      "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
DOFS = UR + ["finger_joint", "slide"]


def _config(attrs):
    return ComponentConfig(
        name="a",
        attributes=dict_to_struct({"world": "w", "prim_path": "/W/r", **attrs}),
    )


@pytest.mark.parametrize("value", [0, -1.0, float("nan"), float("inf"), True, "5", [], [1, 0], [1, "x"]])
def test_validate_rejects_bad_gains(value):
    for key in ("drive_stiffness", "drive_damping"):
        with pytest.raises(ValueError, match=key):
            parse_drive_gain(value, key)


def test_validate_config_checks_list_length_against_joints():
    IsaacArm.validate_config(_config({"asset": "ur5e", "drive_stiffness": [1.0] * 6}))
    IsaacArm.validate_config(_config({"asset": "ur5e", "drive_damping": 50}))
    with pytest.raises(ValueError, match="needs one value per joint \\(6\\), got 3"):
        IsaacArm.validate_config(_config({"asset": "ur5e", "drive_stiffness": [1.0] * 3}))
    with pytest.raises(ValueError, match="needs one value per joint \\(2\\)"):
        IsaacArm.validate_config(
            _config({"joint_names": ["a", "b"], "drive_damping": [1.0, 2.0, 3.0]})
        )
    with pytest.raises(ValueError, match="drive_damping must be finite and non-negative"):
        IsaacArm.validate_config(_config({"drive_damping": -3}))


class _Controller:
    def __init__(self, n):
        self.kps, self.kds = np.full((1, n), 7.0), np.full((1, n), 1.0)

    def get_gains(self):
        return self.kps, self.kds

    def set_gains(self, kps, kds):
        self.kps, self.kds = np.array(kps), np.array(kds)


class _Art:
    def __init__(self, dofs=DOFS):
        self.dof_names = list(dofs)
        self.controller = _Controller(len(dofs))

    def get_articulation_controller(self):
        return self.controller

    def set_default_state(self, **pose):
        pass

    def set_world_pose(self, **pose):
        pass


def _handle(art, joints, **kw):
    return sim_manager.IsaacArmHandle(SimpleNamespace(), art, None, "/World/r", joints, **kw)


def test_scalar_applies_to_every_joint_of_this_arm_only():
    art = _Art()
    arm = _handle(art, UR, drive_stiffness=20000, drive_damping=300.0)
    assert arm.drive_gains() == ([20000.0] * 6, [300.0] * 6)
    assert art.controller.kps.tolist() == [[20000.0] * 6 + [7.0] * 2]
    assert art.controller.kds.tolist() == [[300.0] * 6 + [1.0] * 2]


def test_list_is_per_joint_in_joint_names_order():
    art = _Art()
    _handle(art, ["elbow_joint", "shoulder_pan_joint"], drive_stiffness=[5.0, 9.0])
    kps = art.controller.kps.reshape(-1)
    assert kps[2] == 5.0 and kps[0] == 9.0
    assert kps[[1, 3, 4, 5, 6, 7]].tolist() == [7.0] * 6
    assert art.controller.kds.reshape(-1).tolist() == [1.0] * 8  # damping unset: untouched


def test_wrong_length_list_is_rejected_by_the_handle():
    with pytest.raises(ValueError, match="drive_damping needs one value per joint"):
        _handle(_Art(), UR, drive_damping=[1.0, 2.0])


def test_no_gains_leaves_controller_alone():
    art = _Art()
    art.get_articulation_controller = lambda: pytest.fail("touched the controller")
    _handle(art, UR)


def test_shared_articulation_only_touches_own_indices_and_survives_sibling():
    art = _Art()
    a = _handle(art, UR[:3], drive_stiffness=100.0, drive_damping=10.0)
    b = _handle(art, UR[3:], drive_stiffness=[1.0, 2.0, 3.0], drive_damping=2.0)
    assert art.controller.kps.reshape(-1).tolist() == [100.0] * 3 + [1.0, 2.0, 3.0, 7.0, 7.0]
    assert art.controller.kds.reshape(-1).tolist() == [10.0] * 3 + [2.0] * 3 + [1.0, 1.0]
    assert a.drive_gains()[0] == [100.0] * 3 and b.drive_gains()[1] == [2.0] * 3


def test_gains_reapplied_after_world_reset():
    art = _Art()
    arm = _handle(art, UR, drive_stiffness=20000.0, drive_damping=300.0)
    manager = object.__new__(SimManager)
    manager._handles = {"a": ({}, arm)}
    manager._shared_bases = []
    manager.world = SimpleNamespace(
        reset=lambda: setattr(art, "controller", _Controller(len(DOFS)))  # reset re-zeroes gains
    )
    manager._reset_world()
    assert art.controller.kps.reshape(-1).tolist() == [20000.0] * 6 + [7.0] * 2
    assert art.controller.kds.reshape(-1).tolist() == [300.0] * 6 + [1.0] * 2


def test_dynamics_metadata_reports_live_gains():
    art = _Art()
    art._articulation_view = None
    art.get_gains = art.controller.get_gains
    arm = _handle(art, UR, drive_stiffness=20000.0, drive_damping=300.0)
    arm._sim = SimpleNamespace(run=lambda fn: fn())
    arm._art = SimpleNamespace(_articulation_view=art.controller)
    meta = arm.dynamics_metadata()
    assert meta["drive_stiffness"] == [20000.0] * 6
    assert meta["drive_damping"] == [300.0] * 6


def _stage():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World/r", "Xform")
    UsdPhysics.RevoluteJoint.Define(stage, "/World/r/a")
    UsdPhysics.RevoluteJoint.Define(stage, "/World/r/b")
    UsdPhysics.PrismaticJoint.Define(stage, "/World/r/slide")
    return stage


def test_usd_authoring_is_per_joint_type_and_per_degree_for_angular():
    import math

    from pxr import UsdPhysics

    stage = _stage()
    root = stage.GetPrimAtPath("/World/r")
    _author_arm_drive_gains(root, ["a", "slide"], [180.0, 50.0], [90.0, 5.0])
    angular = UsdPhysics.DriveAPI(stage.GetPrimAtPath("/World/r/a"), "angular")
    assert angular.GetStiffnessAttr().Get() == pytest.approx(180.0 * math.pi / 180.0)
    assert angular.GetDampingAttr().Get() == pytest.approx(90.0 * math.pi / 180.0)
    linear = UsdPhysics.DriveAPI(stage.GetPrimAtPath("/World/r/slide"), "linear")
    assert linear.GetStiffnessAttr().Get() == 50.0
    assert linear.GetDampingAttr().Get() == 5.0
    # round-trips through the reader used to restore gains after a reset
    assert sim_manager._usd_drive_gains(root, {"a", "slide"}) == {
        "a": (pytest.approx(180.0), pytest.approx(90.0)),
        "slide": (50.0, 5.0),
    }
    # untouched joint gets no drive
    assert not stage.GetPrimAtPath("/World/r/b").HasAPI(UsdPhysics.DriveAPI, "angular")


def test_usd_authoring_rejects_missing_joint():
    stage = _stage()
    with pytest.raises(ValueError, match="nope"):
        _author_arm_drive_gains(stage.GetPrimAtPath("/World/r"), ["a", "nope"], [1.0, 1.0], None)


def test_usd_authoring_names_a_non_drive_joint_as_wrong_type():
    from pxr import UsdPhysics

    stage = _stage()
    UsdPhysics.FixedJoint.Define(stage, "/World/r/weld")
    with pytest.raises(ValueError, match=r"\['weld'\] are not revolute/prismatic"):
        _author_arm_drive_gains(stage.GetPrimAtPath("/World/r"), ["a", "weld"], [1.0, 1.0], None)


def test_null_gain_on_reconfigure_warns_once_and_keeps_gains(monkeypatch):
    art = _Art()
    arm = _handle(art, UR, drive_stiffness=100.0)
    manager = object.__new__(SimManager)
    manager.mock = True
    manager._handles = {"a": ({"asset": "ur5e", "drive_stiffness": 100.0}, arm)}
    warnings = []
    monkeypatch.setattr(sim_manager.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    nulled = {"asset": "ur5e", "drive_stiffness": None, "drive_damping": None}
    manager._update_arm_gains("a", nulled, arm)
    assert len(warnings) == 1  # stiffness went from 100 to null; damping was never set
    assert "drive_stiffness" in warnings[0][2] and "drive_damping" not in warnings[0][2]
    assert arm.drive_gains()[0] == [100.0] * 6
    manager._update_arm_gains("a", nulled, arm)  # the null persists: no new warning
    assert len(warnings) == 1


def test_one_null_gain_with_a_changed_other_still_warns(monkeypatch):
    arm = _handle(_Art(), UR, drive_stiffness=100.0, drive_damping=10.0)
    manager = object.__new__(SimManager)
    manager.mock = True
    manager._isaac = None
    manager._handles = {"a": ({"asset": "ur5e", "drive_stiffness": 100.0, "drive_damping": 10.0}, arm)}
    warnings = []
    monkeypatch.setattr(sim_manager.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    manager._update_arm_gains("a", {"asset": "ur5e", "drive_stiffness": None, "drive_damping": 20.0}, arm)
    assert len(warnings) == 1 and "drive_stiffness" in warnings[0][2]
    assert arm.drive_gains()[1] == [20.0] * 6


def test_only_the_ur5e_defaults_its_damping():
    assert KNOWN_ASSETS["ur5e"]["drive_damping"] == dict(zip(UR, [2000.0, 2000.0, 2000.0, 800.0, 800.0, 200.0]))
    assert "drive_stiffness" not in KNOWN_ASSETS["ur5e"]
    for name in ("ur3e", "ur10", "ur10e", "ur16e", "ur20", "lite6", "uf850_g2", "franka"):
        if name in KNOWN_ASSETS:
            assert "drive_stiffness" not in KNOWN_ASSETS[name]
            assert "drive_damping" not in KNOWN_ASSETS[name]


def _spawn(attrs, monkeypatch, dofs=UR):
    monkeypatch.setattr(sim_manager, "_reset_articulation_at_pose", lambda *a: None)
    manager = object.__new__(SimManager)
    manager._arm_articulations = {}
    manager._arm_usd_owners = {}
    manager._arm_usd_spawns = {}
    manager._attached = {}
    manager._shared_bases = []
    art = _Art(dofs)
    manager._resolve_usd = lambda a: ("/fake.usd", KNOWN_ASSETS.get(a.get("asset"), {}))
    manager._require_prim = lambda path: None
    manager._isaac = SimpleNamespace(
        add_reference_to_stage=lambda **kw: None,
        get_prim_at_path=lambda path: SimpleNamespace(),
        SingleXFormPrim=lambda path: SimpleNamespace(set_world_pose=lambda **p: None),
        SingleArticulation=lambda prim_path, name: art,
    )
    manager.world = SimpleNamespace(scene=SimpleNamespace(add=lambda a: None))
    manager._reset_world = lambda: None
    return manager._create_arm_isaac("a", {"prim_path": "/World/r", **attrs}), art


def test_ur_asset_default_applied_and_attributes_override(monkeypatch):
    _, art = _spawn({"asset": "ur5e"}, monkeypatch)
    assert art.controller.kps.reshape(-1).tolist() == [7.0] * 6  # authored stiffness kept
    assert art.controller.kds.reshape(-1).tolist() == [2000.0, 2000.0, 2000.0, 800.0, 800.0, 200.0]
    _, art = _spawn({"asset": "ur5e", "drive_stiffness": [1, 2, 3, 4, 5, 6], "drive_damping": 9}, monkeypatch)
    assert art.controller.kps.reshape(-1).tolist() == [1, 2, 3, 4, 5, 6]
    assert art.controller.kds.reshape(-1).tolist() == [9.0] * 6


def test_non_ur_asset_without_attributes_keeps_authored_drives(monkeypatch):
    _, art = _spawn({"asset": "franka"}, monkeypatch, FRANKA)
    assert art.controller.kps.reshape(-1).tolist() == [7.0] * 9
    assert art.controller.kds.reshape(-1).tolist() == [1.0] * 9
    _, art = _spawn({"usd_path": "/x.usd", "joint_names": UR}, monkeypatch)
    assert art.controller.kps.reshape(-1).tolist() == [7.0] * 6


def test_mock_arm_reports_gains():
    arm = MockArmHandle(SimpleNamespace(), "a", {"asset": "ur5e", "drive_damping": 12})
    meta = arm.dynamics_metadata()
    assert meta["drive_damping"] == [12.0] * 6
    assert "drive_stiffness" not in MockArmHandle(SimpleNamespace(), "b", {}).dynamics_metadata()


def test_damping_zero_allowed_stiffness_zero_rejected():
    assert parse_drive_gain(0, "drive_damping", allow_zero=True) == 0.0
    IsaacArm.validate_config(_config({"asset": "ur5e", "drive_damping": 0}))
    with pytest.raises(ValueError, match="drive_stiffness must be finite and positive"):
        IsaacArm.validate_config(_config({"asset": "ur5e", "drive_stiffness": 0}))


def test_ur5e_default_is_keyed_by_joint_name():
    reordered = ["wrist_3_joint", "shoulder_pan_joint"]
    arm = MockArmHandle(SimpleNamespace(), "a", {"asset": "ur5e", "joint_names": reordered})
    assert arm.drive_gains() == (None, [200.0, 2000.0])
    sub = MockArmHandle(SimpleNamespace(), "a", {"asset": "ur5e", "joint_names": UR[3:5]})
    assert sub.drive_gains()[1] == [800.0, 800.0]
    # validate_config no longer errors for a subset
    IsaacArm.validate_config(_config({"asset": "ur5e", "joint_names": UR[:3]}))
    # unknown joints keep their authored values (None)
    other = MockArmHandle(SimpleNamespace(), "a", {"asset": "ur5e", "joint_names": ["x", "elbow_joint"]})
    assert other.drive_gains()[1] == [None, 2000.0]


def test_handle_applies_name_keyed_default_and_skips_unset_joints():
    art = _Art(UR + ["x_joint"])
    _handle(
        art, ["wrist_3_joint", "x_joint", "elbow_joint"],
        drive_damping=KNOWN_ASSETS["ur5e"]["drive_damping"],
    )
    kds = art.controller.kds.reshape(-1).tolist()
    assert kds[5] == 200.0 and kds[2] == 2000.0 and kds[6] == 1.0  # x_joint untouched


def test_null_drive_damping_disables_the_default():
    arm = MockArmHandle(SimpleNamespace(), "a", {"asset": "ur5e", "drive_damping": None})
    assert arm.drive_gains() == (None, None)


def test_reconfigure_updates_cached_handle_live_and_in_usd():
    art = _Art()
    arm = _handle(art, UR, drive_stiffness=100.0)
    manager = object.__new__(SimManager)
    manager.mock = False
    manager._handles = {"a": ({"asset": "ur5e", "drive_stiffness": 100.0}, arm)}
    manager.run = lambda fn, timeout=None: fn()
    manager._isaac = SimpleNamespace(get_prim_at_path=lambda p: SimpleNamespace())
    manager._require_booted = lambda: None
    attrs = {"asset": "ur5e", "drive_stiffness": 300.0, "drive_damping": 0}
    assert manager.create_arm("a", attrs) is arm
    assert art.controller.kps.reshape(-1).tolist() == [300.0] * 6 + [7.0] * 2
    assert art.controller.kds.reshape(-1).tolist() == [0.0] * 6 + [1.0] * 2
    assert arm.drive_gains() == ([300.0] * 6, [0.0] * 6)


def test_reconfigure_authors_usd_on_a_real_prim():
    from pxr import UsdPhysics

    stage = _stage()
    art = _Art(["a", "b"])
    arm = _handle(art, ["a", "b"], drive_stiffness=1.0)
    manager = object.__new__(SimManager)
    manager.mock = False
    manager._handles = {"x": ({}, arm)}
    manager.run = lambda fn, timeout=None: fn()
    manager._isaac = SimpleNamespace(get_prim_at_path=lambda p: stage.GetPrimAtPath("/World/r"))
    manager._update_arm_gains("x", {"drive_stiffness": 180.0}, arm)
    drive = UsdPhysics.DriveAPI(stage.GetPrimAtPath("/World/r/a"), "angular")
    assert drive.GetStiffnessAttr().Get() == pytest.approx(3.14159265, rel=1e-6)
    assert art.controller.kps.reshape(-1).tolist() == [180.0, 180.0]


def test_drive_type_reported_per_joint():
    pytest.importorskip("pxr")
    from pxr import UsdPhysics

    stage = _stage()
    UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath("/World/r/a"), "angular").CreateTypeAttr("acceleration")
    UsdPhysics.DriveAPI.Apply(stage.GetPrimAtPath("/World/r/b"), "angular").CreateTypeAttr("force")
    types = sim_manager._usd_drive_types(stage.GetPrimAtPath("/World/r"), ["a", "b"])
    assert types == {"a": "acceleration", "b": "force"}


def test_missing_joint_fails_before_callbacks_with_arm_prefix():
    pytest.importorskip("pxr")
    stage = _stage()
    callbacks = []
    manager = object.__new__(SimManager)
    manager.world = SimpleNamespace(add_physics_callback=lambda *a: callbacks.append(a))
    manager._isaac = SimpleNamespace(get_prim_at_path=lambda p: stage.GetPrimAtPath("/World/r"))
    art = _Art(["a", "nope"])
    with pytest.raises(ValueError, match="arm 'q': .*nope"):
        manager._isaac_arm_handle(
            "q", {"joint_names": ["a", "nope"], "drive_stiffness": 5.0, "max_joint_deg_s": 30.0},
            {}, art, "/World/r",
        )
    assert callbacks == []


def test_reset_applies_gains_in_a_separate_pass():
    art = _Art()
    arm = _handle(art, UR, drive_damping=5.0)
    order = []
    arm.refresh_dofs = lambda: order.append("refresh")
    arm.apply_drive_gains = lambda: order.append("apply")
    other = _handle(_Art(), UR)
    other.refresh_dofs = lambda: order.append("refresh")
    other.apply_drive_gains = lambda: order.append("apply")
    manager = object.__new__(SimManager)
    manager._handles = {"a": ({}, arm), "b": ({}, other)}
    manager._shared_bases = []
    manager.world = SimpleNamespace(reset=lambda: None)
    manager._reset_world()
    assert order == ["refresh", "refresh", "apply", "apply"]


def test_ur5e_default_skipped_when_usd_path_overrides_the_asset(monkeypatch):
    _, art = _spawn({"asset": "ur5e", "usd_path": "/x.urdf"}, monkeypatch)
    assert art.controller.kds.reshape(-1).tolist() == [1.0] * 6
    assert MockArmHandle(
        SimpleNamespace(), "a", {"asset": "ur5e", "usd_path": "/x.usd"}
    ).drive_gains() == (None, None)
    explicit = MockArmHandle(
        SimpleNamespace(), "a", {"asset": "ur5e", "usd_path": "/x.usd", "drive_damping": 5}
    )
    assert explicit.drive_gains()[1] == [5.0] * 6
    _, art = _spawn({"asset": "ur5e"}, monkeypatch)  # stock USD still gets it
    assert art.controller.kds.reshape(-1)[0] == 2000.0


FRANKA = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
XARM = ["joint1", "joint2", "joint3", "joint4", "joint5", "joint6",
        "drive_joint", "left_finger_joint", "right_outer_knuckle_joint"]


def test_franka_asset_keeps_its_original_joint_count(monkeypatch):
    assert "joint_names" not in KNOWN_ASSETS["franka"]
    arm, art = _spawn({"asset": "franka"}, monkeypatch, FRANKA)
    assert len(arm.joint_names()) == 9  # fingers still driven through the arm
    assert MockArmHandle(SimpleNamespace(), "a", {"asset": "franka"}).joint_names() == tuple(
        f"joint{i}" for i in range(1, 7)
    )


def test_scalar_gain_on_franka_reaches_every_dof_and_warns_once(monkeypatch):
    warnings = []
    monkeypatch.setattr(sim_manager.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    arm, art = _spawn({"asset": "franka", "drive_damping": 40}, monkeypatch, FRANKA)
    assert art.controller.kds.reshape(-1).tolist() == [40.0] * 9
    assert len(warnings) == 1
    assert "joint_names" in warnings[0][0] and "may include gripper" in warnings[0][0]
    arm.set_drive_gains(None, [50.0] * 9)
    assert len(warnings) == 1


def test_joint_names_restrict_a_franka_gain_to_the_arm(monkeypatch):
    warnings = []
    monkeypatch.setattr(sim_manager.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    attrs = {"asset": "franka", "drive_damping": 40, "joint_names": FRANKA[:7]}
    arm, art = _spawn(attrs, monkeypatch, FRANKA)
    assert art.controller.kds.reshape(-1).tolist() == [40.0] * 7 + [1.0] * 2
    assert len(arm.joint_names()) == 7 and not warnings
    IsaacArm.validate_config(_config({**attrs, "drive_damping": [1.0] * 7}))
    with pytest.raises(ValueError, match=r"\(7\), got 9"):
        IsaacArm.validate_config(_config({**attrs, "drive_damping": [1.0] * 9}))


def test_scalar_gain_without_joint_names_reaches_every_dof_and_warns_once(monkeypatch):
    warnings = []
    monkeypatch.setattr(sim_manager.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    art = _Art(XARM)  # no name guess: drive_joint and friends all get the gain
    arm = _handle(art, None, drive_stiffness=500.0, drive_damping=40)
    assert art.controller.kds.reshape(-1).tolist() == [40.0] * 9
    assert arm.drive_gains()[0] == [500.0] * 9
    assert len(warnings) == 1 and "joint_names" in warnings[0][0] and "gripper" in warnings[0][0]
    arm.set_drive_gains([1.0] * 9, [2.0] * 9)
    assert len(warnings) == 1  # once per arm
    names = _Art(XARM)
    _handle(names, XARM, drive_damping=40)  # explicit joint_names: no warning
    _handle(_Art(XARM), None)  # no gains: no warning
    assert len(warnings) == 1


def test_manager_gains_cover_every_dof_without_joint_names():
    stiffness, damping = SimManager._arm_drive_gains({"drive_damping": 40}, {}, FRANKA)
    assert stiffness is None and damping == [40.0] * 9
    _, damping = SimManager._arm_drive_gains(
        {"joint_names": FRANKA[:7], "drive_damping": 40}, {}, FRANKA[:7]
    )
    assert damping == [40.0] * 7


def test_gripper_named_arm_joints_still_get_the_gain():
    names = ["gripper_arm_joint1", "steering_knuckle_fl"]
    _, damping = SimManager._arm_drive_gains({"drive_damping": 40}, {}, names)
    assert damping == [40.0, 40.0]


def test_list_length_mismatch_is_an_error_never_dropped():
    # franka has no joint_names: validation cannot know the count, so the
    # spawn (real DOFs) and the mock (its own count) decide, never a drop
    IsaacArm.validate_config(_config({"asset": "franka", "drive_damping": [1.0] * 9}))
    IsaacArm.validate_config(_config({"asset": "franka", "drive_damping": [1.0] * 6}))
    with pytest.raises(ValueError, match=r"\(9\), got 7"):
        SimManager._arm_drive_gains({"drive_damping": [1.0] * 7}, {}, FRANKA)
    with pytest.raises(ValueError, match=r"\(9\), got 7"):
        _handle(_Art(FRANKA), None, drive_stiffness=[1.0] * 7)
    mock = MockArmHandle(SimpleNamespace(), "a", {"asset": "franka", "drive_damping": [1.0] * 6})
    assert mock.drive_gains()[1] == [1.0] * 6  # a list that validates also reconfigures
    with pytest.raises(ValueError, match=r"\(6\), got 9"):
        MockArmHandle(SimpleNamespace(), "a", {"asset": "franka", "drive_damping": [1.0] * 9})


def test_removing_usd_path_live_keeps_the_urdf_arm_off_the_ur5e_default():
    arm = _handle(_Art(), UR)
    manager = object.__new__(SimManager)
    manager.mock = True
    manager._isaac = None
    spawn = {"asset": "ur5e", "usd_path": "/x.urdf"}
    manager._handles = {"a": (spawn, arm)}
    manager._update_arm_gains("a", {"asset": "ur5e"}, arm)
    assert arm.drive_gains() == (None, None)


def test_null_then_removed_logs_the_default_line(monkeypatch):
    arm = _handle(_Art(), UR, drive_damping=50.0)
    manager = object.__new__(SimManager)
    manager.mock = True
    manager._isaac = None
    manager._handles = {"a": ({"asset": "ur5e", "drive_damping": 50.0}, arm)}
    infos = []
    monkeypatch.setattr(sim_manager.LOGGER, "info", lambda *a, **k: infos.append(a))
    monkeypatch.setattr(sim_manager.LOGGER, "warning", lambda *a, **k: None)
    manager._update_arm_gains("a", {"asset": "ur5e", "drive_damping": None}, arm)
    assert infos == []
    manager._update_arm_gains("a", {"asset": "ur5e"}, arm)
    assert len(infos) == 1 and "drive_damping" in infos[0][2]


def test_removing_ur5e_damping_applies_default_and_logs(monkeypatch):
    arm = _handle(_Art(), UR, drive_damping=50.0)
    manager = object.__new__(SimManager)
    manager.mock = True
    manager._isaac = None
    manager._handles = {"a": ({"asset": "ur5e", "drive_damping": 50.0}, arm)}
    infos = []
    monkeypatch.setattr(sim_manager.LOGGER, "info", lambda *a, **k: infos.append(a))
    manager._update_arm_gains("a", {"asset": "ur5e"}, arm)
    assert arm.drive_gains()[1] == [2000.0, 2000.0, 2000.0, 800.0, 800.0, 200.0]
    assert len(infos) == 1 and "drive_damping" in infos[0][2]
    manager._update_arm_gains("a", {"asset": "ur5e"}, arm)
    assert len(infos) == 1


def test_remove_arm_clears_the_null_warning_state(monkeypatch):
    arm = _handle(_Art(), UR, drive_stiffness=100.0)
    manager = object.__new__(SimManager)
    manager.mock = True
    manager._isaac = None
    manager._arm_usd_owners = {}
    manager._arm_usd_spawns = {}
    manager._attached = {}
    manager._handles = {"a": ({"drive_stiffness": 100.0}, arm)}
    manager._update_arm_gains("a", {"drive_stiffness": None}, arm)
    assert "a" in manager._arm_gain_attrs
    manager.remove_arm("a")
    assert "a" not in manager._arm_gain_attrs


def test_arm_naming_a_gripper_asset_gets_no_default_gain(monkeypatch):
    for asset in ("lite6_gripper", "g2"):
        assert KNOWN_ASSETS[asset]["drive_damping"] and KNOWN_ASSETS[asset]["drive_stiffness"]
        assert asset_default_gain({"asset": asset}, KNOWN_ASSETS[asset], "drive_damping") is None
        assert asset_default_gain({"asset": asset}, KNOWN_ASSETS[asset], "drive_stiffness") is None
        # an explicit attribute still wins
        assert asset_default_gain(
            {"asset": asset, "drive_damping": 7}, KNOWN_ASSETS[asset], "drive_damping"
        ) == 7
    warnings = []
    monkeypatch.setattr(sim_manager.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    arm, _ = _spawn({"asset": "lite6_gripper"}, monkeypatch)
    assert arm.drive_gains() == (None, None) and not warnings
    mock = MockArmHandle(SimpleNamespace(), "a", {"asset": "lite6_gripper"})
    assert mock.drive_gains() == (None, None)


def test_mock_franka_scalar_gain_warns_once_like_real(monkeypatch):
    warnings = []
    monkeypatch.setattr(sim_manager.LOGGER, "warning", lambda *a, **k: warnings.append(a))
    MockArmHandle(SimpleNamespace(), "a", {"asset": "franka", "drive_damping": 40})
    assert len(warnings) == 1 and "may include gripper" in warnings[0][0]
    MockArmHandle(SimpleNamespace(), "b", {"asset": "franka"})
    MockArmHandle(SimpleNamespace(), "c", {"asset": "ur3e", "drive_damping": 40})
    assert len(warnings) == 1
