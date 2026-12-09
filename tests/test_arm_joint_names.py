"""`joint_names` validation and several arms sharing one Isaac articulation,
driven against stand-ins for the isaac namespace."""

from types import SimpleNamespace

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.arm import IsaacArm
import numpy as np

from isaac_module import sim_manager
from isaac_module.sim_manager import SimManager, _merge_position_gains

HUMANOID_DOFS = (
    [f"torso_j{i}" for i in range(1, 4)]
    + [f"head_j{i}" for i in range(1, 4)]
    + [f"L_arm_j{i}" for i in range(1, 8)]
    + [f"R_arm_j{i}" for i in range(1, 8)]
)


def _config(attrs: dict) -> ComponentConfig:
    return ComponentConfig(
        name="a",
        attributes=dict_to_struct({"world": "w", "prim_path": "/W/r", **attrs}),
    )


def test_validate_accepts_joint_names():
    IsaacArm.validate_config(_config({"joint_names": ["a", "b"]}))


@pytest.mark.parametrize(
    "value, match",
    (
        ([], "non-empty list"),
        ("torso_j1", "non-empty list"),
        (["a", 1], "non-empty list"),
        (["a", ""], "non-empty list"),
        (["a", "a"], "unique"),
    ),
)
def test_validate_rejects_bad_joint_names(value, match):
    with pytest.raises(ValueError, match=match):
        IsaacArm.validate_config(_config({"joint_names": value}))


class _Art:
    def __init__(self, prim_path, name):
        self.prim_path = prim_path
        self.name = name
        self.dof_names = list(HUMANOID_DOFS)

    def set_default_state(self, **pose):
        pass

    def set_world_pose(self, **pose):
        pass


def _manager():
    manager = object.__new__(SimManager)
    calls = []
    manager._arm_articulations = {}
    manager._arm_usd_owners = {}
    manager._arm_usd_spawns = {}
    manager._attached = {}
    manager._handles = {}
    manager._shared_bases = []
    manager.world = SimpleNamespace(
        scene=SimpleNamespace(add=lambda art: calls.append(("add", art.name))),
        reset=lambda: calls.append("reset"),
    )
    manager._isaac = SimpleNamespace(
        add_reference_to_stage=lambda **kw: calls.append(("usd", kw["prim_path"])),
        get_prim_at_path=lambda path: SimpleNamespace(IsValid=lambda: True),
        SingleXFormPrim=lambda path, **kw: SimpleNamespace(
            set_world_pose=lambda **pose: calls.append(("pose", path, pose))
        ),
        SingleArticulation=_Art,
    )
    return manager, calls


def test_second_arm_on_prim_reuses_articulation_without_reset_or_repose():
    manager, calls = _manager()
    torso = manager._create_arm_isaac(
        "torso",
        {
            "usd_path": "/robots/vega.usd",
            "prim_path": "/World/vega",
            "position": [1.0, 2.0, 0.0],
            "joint_names": ["torso_j1", "torso_j2", "torso_j3"],
        },
    )
    spawn_calls = list(calls)
    left = manager._create_arm_isaac(
        "left_arm",
        {
            "prim_path": "/World/vega",
            "joint_names": [f"L_arm_j{i}" for i in range(1, 8)],
        },
    )

    assert "reset" in spawn_calls
    assert calls == spawn_calls  # no re-pose to the origin, no scene.add, no reset
    assert left._art is torso._art
    assert torso._joint_indices == [0, 1, 2]
    assert left._joint_indices == list(range(6, 13))


def test_joint_names_default_to_every_dof():
    manager, _ = _manager()
    arm = manager._create_arm_isaac("whole", {"prim_path": "/World/vega"})
    assert arm.joint_names() == tuple(HUMANOID_DOFS)


def test_unknown_joint_error_names_the_arm():
    manager, _ = _manager()
    with pytest.raises(ValueError, match=r"arm 'head'.*\['neck'\] not found"):
        manager._create_arm_isaac(
            "head", {"prim_path": "/World/vega", "joint_names": ["neck"]}
        )


def test_only_one_arm_per_prim_may_load_the_usd():
    manager, _ = _manager()
    attrs = {"usd_path": "/robots/vega.usd", "prim_path": "/World/vega"}
    manager._create_arm_isaac("torso", attrs)
    with pytest.raises(ValueError, match="only one arm per prim_path"):
        manager._create_arm_isaac("head", attrs)


def test_closed_loader_arm_releases_prim_for_its_replacement():
    manager, calls = _manager()
    attrs = {"usd_path": "/robots/vega.usd", "prim_path": "/World/vega"}
    old = manager._create_arm_isaac("robot", attrs)
    spawn_calls = list(calls)

    manager.remove_arm("robot")  # what IsaacArm.close does on rename/removal
    new = manager._create_arm_isaac("torso", attrs)

    assert new._art is old._art
    assert calls == spawn_calls  # prims already in the stage: no reload, no reset
    with pytest.raises(ValueError, match="only one arm per prim_path"):
        manager._create_arm_isaac("head", attrs)  # the new loader holds the claim


WHEELS = ("L_wheel_j2", "R_wheel_j2")
VEGA_DOFS = list(WHEELS) + list(HUMANOID_DOFS)


def test_merge_position_gains_keeps_shape_and_wheels():
    kps, kds = np.zeros((1, 4)), np.full((1, 4), 300.0)
    out_kp, out_kd = _merge_position_gains(
        ["L_wheel_j2", "R_wheel_j2", "torso_j1", "head_j1"],
        kps,
        kds,
        {"torso_j1": (1e4, 300.0), "head_j1": (50.0, 5.0), "not_a_dof": (1.0, 1.0)},
    )
    assert out_kp.shape == (1, 4)
    assert out_kp.tolist() == [[0.0, 0.0, 1e4, 50.0]]
    assert out_kd.tolist() == [[300.0, 300.0, 300.0, 5.0]]
    assert kps.tolist() == [[0.0] * 4]  # inputs untouched


class _Controller:
    def __init__(self, n):
        self.kps, self.kds = np.full((1, n), 7.0), np.full((1, n), 1.0)

    def get_gains(self):
        return self.kps, self.kds

    def set_gains(self, kps, kds):
        self.kps, self.kds = np.array(kps), np.array(kds)

    def velocity_mode(self):  # what WheeledRobot.initialize does to the whole articulation
        self.kps = np.zeros_like(self.kps)


def test_base_sharing_articulation_keeps_arm_position_gains(monkeypatch):
    manager, calls = _manager()
    controller = _Controller(len(VEGA_DOFS))
    robot = SimpleNamespace(
        dof_names=VEGA_DOFS, name="base", get_articulation_controller=lambda: controller
    )
    manager.world.reset = lambda: (calls.append("reset"), controller.velocity_mode())
    manager.world.add_physics_callback = lambda *a: None
    manager._isaac.WheeledRobot = lambda **kw: robot
    manager._isaac.DifferentialController = lambda **kw: SimpleNamespace()
    usd = {name: (1e4, 300.0) for name in HUMANOID_DOFS}
    monkeypatch.setattr(
        sim_manager, "_usd_drive_gains", lambda prim, names: {n: usd[n] for n in names}
    )
    art = _Art("/World/vega", "torso")
    art.dof_names = VEGA_DOFS
    manager._isaac.SingleArticulation = lambda prim_path, name: art

    manager._create_base_isaac("base", {"prim_path": "/World/vega", "wheel_joints": list(WHEELS)})
    torso = manager._create_arm_isaac(
        "torso", {"prim_path": "/World/vega", "joint_names": ["torso_j1", "torso_j2", "torso_j3"]}
    )

    # the arm attaches to the base's articulation: no re-pose to its own
    # position, no second reset
    assert torso._art is robot
    assert calls.count("reset") == 1
    assert not [c for c in calls if c[0] == "pose"]
    kps = controller.kps.reshape(-1)
    assert kps[:2].tolist() == [0.0, 0.0]  # wheels stay velocity-controlled
    assert kps[2:].tolist() == [1e4] * len(HUMANOID_DOFS)

    # a world reset (the world `reset` DoCommand) re-zeroes them again; restore
    manager._handles["torso"] = ({}, torso)
    manager.run = lambda fn, **kw: fn()
    manager._booted = SimpleNamespace(is_set=lambda: True)
    manager._boot_error = None
    manager.mock = False
    manager.reset()
    assert controller.kps.reshape(-1)[2:].tolist() == [1e4] * len(HUMANOID_DOFS)


def test_world_reset_refreshes_sibling_arm_dof_indices():
    manager, _ = _manager()
    torso = manager._create_arm_isaac(
        "torso",
        {"usd_path": "/r.usd", "prim_path": "/World/vega", "joint_names": ["torso_j1"]},
    )
    left = manager._create_arm_isaac(
        "left", {"prim_path": "/World/vega", "joint_names": ["L_arm_j1"]}
    )
    manager._handles = {"torso": ({}, torso), "left": ({}, left)}
    # a gripper on the torso adds DOFs ahead of the left arm's joints
    torso._art.dof_names = ["torso_j1", "finger_joint", "x"] + HUMANOID_DOFS[1:]
    manager._reset_world()
    assert left._joint_indices == [torso._art.dof_names.index("L_arm_j1")]


def test_pin_link_to_world_fixes_root_at_spawn_pose():
    pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics
    pxr = SimpleNamespace(Sdf=Sdf, Usd=Usd, UsdGeom=UsdGeom, UsdPhysics=UsdPhysics)
    stage = pxr.Usd.Stage.CreateInMemory()
    pxr.UsdGeom.Xform.Define(stage, "/World/robot/world")

    sim_manager._pin_link_to_world(
        stage, "/World/robot/world", (1.0, 2.0, 0.0), (0.0, 0.0, 0.0, 1.0)
    )

    joint = pxr.UsdPhysics.FixedJoint(stage.GetPrimAtPath("/World/robot/world_viam_fixed_base"))
    assert joint.GetBody0Rel().GetTargets() == []  # world
    assert joint.GetBody1Rel().GetTargets() == [pxr.Sdf.Path("/World/robot/world")]
    assert tuple(joint.GetLocalPos0Attr().Get()) == (1.0, 2.0, 0.0)
    assert joint.GetLocalRot0Attr().Get().GetReal() == 0.0
    with pytest.raises(ValueError, match="no prim"):
        sim_manager._pin_link_to_world(stage, "/World/robot/nope", (0, 0, 0), None)


def test_wheel_only_base_regains_arm_gains_once_a_mounted_arm_adds_dofs(monkeypatch):
    manager, calls = _manager()
    controller = _Controller(2)
    robot = SimpleNamespace(
        dof_names=list(WHEELS), name="base", get_articulation_controller=lambda: controller
    )
    manager.world.add_physics_callback = lambda *a: None
    manager._isaac.WheeledRobot = lambda **kw: robot
    manager._isaac.DifferentialController = lambda **kw: SimpleNamespace()
    usd = {"arm_j1": (1e4, 300.0)}
    monkeypatch.setattr(
        sim_manager, "_usd_drive_gains", lambda prim, names: {n: usd[n] for n in names if n in usd}
    )
    manager._create_base_isaac("base", {"prim_path": "/World/b", "wheel_joints": list(WHEELS)})
    assert [b[1] for b in manager._shared_bases] == ["/World/b"]  # registered with no arm DOFs

    # a mounted arm's joints join the articulation, and the reset zeroes every gain
    robot.dof_names = [*WHEELS, "arm_j1"]
    controller.kps, controller.kds = np.zeros((1, 3)), np.ones((1, 3))
    manager._restore_shared_base_gains()

    assert controller.kps.reshape(-1).tolist() == [0.0, 0.0, 1e4]


class _LiveArt(_Art):
    """Records the live joint writes an attaching arm makes."""

    def __init__(self, prim_path, name):
        super().__init__(prim_path, name)
        n = len(self.dof_names)
        self.writes = []
        self.default = SimpleNamespace(
            positions=[0.0] * n, velocities=[0.0] * n, efforts=None
        )

    def get_joints_default_state(self):
        return self.default

    def set_joints_default_state(self, positions=None, velocities=None, **kw):
        self.default = SimpleNamespace(positions=positions, velocities=velocities)

    def set_joint_positions(self, positions, joint_indices=None):
        self.writes.append(("pos", list(positions), list(joint_indices)))

    def set_joint_velocities(self, velocities, joint_indices=None):
        self.writes.append(("vel", list(velocities), list(joint_indices)))

    def apply_action(self, action):
        self.writes.append(("action", list(action["joint_positions"]), list(action["joint_indices"])))


def _stub_usd(monkeypatch):
    authored = []
    monkeypatch.setattr(sim_manager, "_stage_meters_per_unit", lambda prim: 1.0)
    monkeypatch.setattr(
        sim_manager, "_validate_initial_joint_state", lambda prim, names, degrees: ([], list(degrees))
    )
    monkeypatch.setattr(
        sim_manager,
        "_author_initial_joint_state",
        lambda prim, names, degrees: (authored.append((list(names), list(degrees))), list(degrees))[1],
    )
    return authored


def test_shared_arm_initial_pose_authors_usd_and_moves_only_its_dofs(monkeypatch):
    import math

    manager, calls = _manager()
    manager._isaac.SingleArticulation = _LiveArt
    manager._isaac.ArticulationAction = lambda **kw: kw
    authored = _stub_usd(monkeypatch)
    manager._create_arm_isaac(
        "torso",
        {
            "usd_path": "/robots/vega.usd",
            "prim_path": "/World/vega",
            "joint_names": ["torso_j1", "torso_j2", "torso_j3"],
        },
    )
    spawn_calls = list(calls)
    names = [f"L_arm_j{i}" for i in range(1, 8)]
    degrees = [10.0 * i for i in range(1, 8)]
    left = manager._create_arm_isaac(
        "left_arm",
        {
            "prim_path": "/World/vega",
            "joint_names": names,
            "initial_joint_positions_deg": degrees,
        },
    )

    assert calls == spawn_calls  # still no reset or re-pose
    assert authored == [(names, degrees)]
    art = left._art
    radians = [math.radians(v) for v in degrees]
    assert left._joint_indices == list(range(6, 13))
    assert ("pos", pytest.approx(radians), left._joint_indices) in art.writes
    assert ("vel", [0.0] * 7, left._joint_indices) in art.writes
    assert ("action", pytest.approx(radians), left._joint_indices) in art.writes
    assert {w[2][0] for w in art.writes} == {6}  # never the torso's DOFs
    default = list(art.default.positions)
    assert default[6:13] == pytest.approx(radians)
    assert default[:6] == [0.0] * 6 and all(v == 0.0 for v in default[13:])
    assert left._target == pytest.approx(radians)  # handle doesn't drive back to zero


def test_takeover_authors_usd_and_default_state_but_never_touches_live_joints(
    monkeypatch,
):
    import math

    manager, calls = _manager()
    manager._isaac.SingleArticulation = _LiveArt
    manager._isaac.ArticulationAction = lambda **kw: kw
    authored = _stub_usd(monkeypatch)
    attrs = {"usd_path": "/robots/vega.usd", "prim_path": "/World/vega"}
    old = manager._create_arm_isaac("robot", attrs)
    manager.remove_arm("robot")
    spawn_calls = list(calls)
    names = ["torso_j1", "torso_j2", "torso_j3"]
    degrees = [10.0, 20.0, 30.0]
    new = manager._create_arm_isaac(
        "torso",
        {**attrs, "joint_names": names, "initial_joint_positions_deg": degrees},
    )

    assert new._art is old._art
    assert calls == spawn_calls
    assert authored == [(names, degrees)]
    assert new._art.writes == []  # the running robot is not teleported
    radians = [math.radians(v) for v in degrees]
    assert list(new._art.default.positions)[: len(names)] == pytest.approx(radians)


def test_invalid_shared_initial_pose_builds_no_handle_and_writes_nothing(monkeypatch):
    manager, _ = _manager()
    manager._isaac.SingleArticulation = _LiveArt
    authored = []
    monkeypatch.setattr(
        sim_manager,
        "_author_initial_joint_state",
        lambda prim, names, degrees: (authored.append(names), list(degrees))[1],
    )

    def reject(prim, names, degrees):
        raise ValueError("joint 'L_arm_j1' is not revolute")

    monkeypatch.setattr(sim_manager, "_validate_initial_joint_state", reject)
    manager._create_arm_isaac(
        "torso",
        {"usd_path": "/robots/vega.usd", "prim_path": "/World/vega", "joint_names": ["torso_j1"]},
    )
    built = []
    real = manager._isaac_arm_handle
    manager._isaac_arm_handle = lambda *a, **k: built.append(a) or real(*a, **k)
    with pytest.raises(ValueError, match="not revolute"):
        manager._create_arm_isaac(
            "left_arm",
            {
                "prim_path": "/World/vega",
                "joint_names": ["L_arm_j1"],
                "initial_joint_positions_deg": [5.0],
            },
        )
    assert built == [] and authored == []


def test_shared_arm_without_initial_pose_writes_nothing(monkeypatch):
    manager, _ = _manager()
    manager._isaac.SingleArticulation = _LiveArt
    manager._create_arm_isaac(
        "torso",
        {"usd_path": "/robots/vega.usd", "prim_path": "/World/vega", "joint_names": ["torso_j1"]},
    )
    left = manager._create_arm_isaac(
        "left_arm", {"prim_path": "/World/vega", "joint_names": ["L_arm_j1"]}
    )
    assert left._art.writes == []
    assert left._target is None


def test_shared_arm_initial_pose_needs_joint_names():
    manager, _ = _manager()
    manager._isaac.SingleArticulation = _LiveArt
    manager._create_arm_isaac(
        "torso",
        {"usd_path": "/robots/vega.usd", "prim_path": "/World/vega", "joint_names": ["torso_j1"]},
    )
    with pytest.raises(ValueError, match="joint_names or a known asset"):
        manager._create_arm_isaac(
            "x", {"prim_path": "/World/vega", "initial_joint_positions_deg": [1.0]}
        )
