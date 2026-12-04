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
    with pytest.raises(ValueError, match="drive_damping must be finite and positive"):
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


def test_only_ur_assets_default_to_the_stable_gains():
    ur = {k for k, v in KNOWN_ASSETS.items() if k.startswith("ur") and "joint_names" in v}
    assert ur == {"ur3e", "ur5e", "ur10", "ur10e", "ur16e", "ur20"}
    for name in ur:
        assert KNOWN_ASSETS[name]["drive_stiffness"] == 20000.0
        assert KNOWN_ASSETS[name]["drive_damping"] == 300.0
    for name in ("lite6", "uf850_g2", "franka"):
        if name in KNOWN_ASSETS:
            assert "drive_stiffness" not in KNOWN_ASSETS[name]


def _spawn(attrs, monkeypatch):
    monkeypatch.setattr(sim_manager, "_reset_articulation_at_pose", lambda *a: None)
    manager = object.__new__(SimManager)
    manager._arm_articulations = {}
    manager._arm_usd_owners = {}
    manager._shared_bases = []
    art = _Art(UR)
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
    assert art.controller.kps.reshape(-1).tolist() == [20000.0] * 6
    assert art.controller.kds.reshape(-1).tolist() == [300.0] * 6
    _, art = _spawn({"asset": "ur5e", "drive_stiffness": [1, 2, 3, 4, 5, 6], "drive_damping": 9}, monkeypatch)
    assert art.controller.kps.reshape(-1).tolist() == [1, 2, 3, 4, 5, 6]
    assert art.controller.kds.reshape(-1).tolist() == [9.0] * 6


def test_non_ur_asset_without_attributes_keeps_authored_drives(monkeypatch):
    _, art = _spawn({"asset": "franka"}, monkeypatch)
    assert art.controller.kps.reshape(-1).tolist() == [7.0] * 6
    assert art.controller.kds.reshape(-1).tolist() == [1.0] * 6
    _, art = _spawn({"usd_path": "/x.usd", "joint_names": UR}, monkeypatch)
    assert art.controller.kps.reshape(-1).tolist() == [7.0] * 6


def test_mock_arm_reports_gains():
    arm = MockArmHandle(SimpleNamespace(), "a", {"asset": "ur5e", "drive_damping": 12})
    meta = arm.dynamics_metadata()
    assert meta["drive_stiffness"] == [20000.0] * 6
    assert meta["drive_damping"] == [12.0] * 6
    assert "drive_stiffness" not in MockArmHandle(SimpleNamespace(), "b", {}).dynamics_metadata()
