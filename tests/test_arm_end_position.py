"""GetEndPosition reports the end effector in the arm's base frame, like a
real arm driver; episode capture keeps recording it in world coordinates."""

from types import SimpleNamespace

import pytest

from isaac_module import sim_manager
from isaac_module.sim_manager import KNOWN_ASSETS, IsaacArmHandle, SimManager
from isaac_module.spatial import quat_from_euler_deg

IDENTITY = (1.0, 0.0, 0.0, 0.0)


class _FakeSim:
    def run(self, fn, timeout=None):
        return fn()


def _handle(ee_position, ee_rotation=IDENTITY, **base):
    art = SimpleNamespace(dof_names=list(range(6)))
    ee = SimpleNamespace(get_world_pose=lambda: (ee_position, ee_rotation))
    return IsaacArmHandle(_FakeSim(), art, ee, "/World/arm", **base)


def test_arm_at_the_origin_reports_the_world_pose():
    yaw = quat_from_euler_deg(0.0, 0.0, 30.0)
    position, rotation = _handle((0.4, 0.1, 0.6), yaw).get_end_pose_in_base()
    assert position == pytest.approx((0.4, 0.1, 0.6))
    assert rotation == pytest.approx(yaw)


def test_offset_arm_reports_relative_to_its_base():
    handle = _handle((2.0, 0.25, 0.5), base_position=(1.5, 0.0, 0.0))
    position, rotation = handle.get_end_pose_in_base()
    assert position == pytest.approx((0.5, 0.25, 0.5))
    assert rotation == pytest.approx(IDENTITY)
    # episode capture reads get_end_pose, which stays in world coordinates
    assert handle.get_end_pose()[0] == pytest.approx((2.0, 0.25, 0.5))


def test_rotated_base_rotates_the_reported_pose():
    yaw = quat_from_euler_deg(0.0, 0.0, 90.0)
    handle = _handle(
        (1.0, 0.5, 0.2), yaw, base_position=(1.0, 0.0, 0.0), base_orientation=yaw
    )
    position, rotation = handle.get_end_pose_in_base()
    assert position == pytest.approx((0.5, 0.0, 0.2), abs=1e-9)
    assert rotation == pytest.approx(IDENTITY, abs=1e-9)


def test_spawn_gives_the_handle_the_frame_pose_without_the_usd_yaw_offset(
    monkeypatch,
):
    handle_kwargs = {}
    manager = object.__new__(SimManager)
    manager._arm_articulations = {}
    manager._arm_usd_owners = {}
    manager._shared_bases = []
    manager._resolve_usd = lambda a: ("/fake/arm.usd", KNOWN_ASSETS[a["asset"]])
    manager._require_prim = lambda path: None
    manager._isaac = SimpleNamespace(
        add_reference_to_stage=lambda usd_path, prim_path: None,
        get_prim_at_path=lambda path: SimpleNamespace(),
        SingleXFormPrim=lambda path: SimpleNamespace(set_world_pose=lambda **_: None),
        SingleArticulation=lambda prim_path, name: SimpleNamespace(),
    )
    manager.world = SimpleNamespace(scene=SimpleNamespace(add=lambda art: None))
    monkeypatch.setattr(sim_manager, "_reset_articulation_at_pose", lambda *a: None)
    monkeypatch.setattr(
        sim_manager,
        "IsaacArmHandle",
        lambda *args, **kwargs: handle_kwargs.update(kwargs),
    )
    frame = quat_from_euler_deg(0.0, 0.0, 90.0)
    manager._create_arm_isaac(
        "arm-2",
        {"asset": "ur20", "position": [1.5, 0.0, 0.0], "orientation_wxyz": list(frame)},
    )
    assert handle_kwargs["base_position"] == pytest.approx((1.5, 0.0, 0.0))
    assert handle_kwargs["base_orientation"] == pytest.approx(list(frame))


def test_custom_arm_reports_relative_to_its_first_joints_parent_link():
    # a humanoid's arm sharing one articulation: its kinematics base is the
    # link its first joint hangs off (which moves with the torso), not world
    yaw = quat_from_euler_deg(0.0, 0.0, 90.0)
    handle = _handle((1.0, 0.5, 0.2), yaw)
    handle._base_prim = SimpleNamespace(get_world_pose=lambda: ((1.0, 0.0, 0.0), yaw))
    runs = []
    handle._sim = SimpleNamespace(run=lambda fn, timeout=None: runs.append(fn) or fn())
    position, rotation = handle.get_end_pose_in_base()
    assert len(runs) == 1  # end and base read in the same physics step
    assert position == pytest.approx((0.5, 0.0, 0.2), abs=1e-9)
    assert rotation == pytest.approx(IDENTITY, abs=1e-9)


def _prim(name, children=(), body0=None):
    rel = SimpleNamespace(GetTargets=lambda: [body0] if body0 else [])
    return SimpleNamespace(
        GetName=lambda: name,
        GetChildren=lambda: list(children),
        GetRelationship=lambda rel_name: rel if rel_name == "physics:body0" else None,
    )


def test_custom_arm_spawn_finds_the_first_joints_parent_link():
    root = _prim(
        "robot",
        [
            _prim("torso"),
            _prim("joints", [_prim("arm_1", body0="/World/robot/torso")]),
        ],
    )
    assert sim_manager._joint_parent_link(root, "arm_1") == "/World/robot/torso"
    assert sim_manager._joint_parent_link(root, "missing") is None


def _wiring_manager(root):
    manager = object.__new__(SimManager)
    manager._isaac = SimpleNamespace(
        get_prim_at_path=lambda path: root,
        SingleXFormPrim=lambda path: SimpleNamespace(prim_path=path),
    )
    return manager


def _wired_base(meta=None, link_base=True, root=None):
    root = root or _prim("robot", [_prim("arm_1", body0="/World/robot/torso")])
    art = SimpleNamespace(dof_names=["arm_1", "arm_2"])
    handle = _wiring_manager(root)._isaac_arm_handle(
        "arm", {"joint_names": ["arm_1", "arm_2"]}, meta or {}, art, "/World/robot",
        link_base=link_base,
    )
    return handle._base_prim


def test_urdf_or_shared_arm_uses_its_first_joints_parent_link():
    assert _wired_base().prim_path == "/World/robot/torso"


def test_known_asset_keeps_the_spawn_pose_base():
    assert _wired_base(meta={"joint_names": ["arm_1", "arm_2"]}) is None


def test_single_custom_usd_arm_keeps_the_spawn_pose_base():
    assert _wired_base(link_base=False) is None


def test_no_parent_link_found_falls_back_to_the_spawn_pose():
    assert _wired_base(root=_prim("robot", [_prim("other")])) is None


def _spawn_recording_link_base(monkeypatch):
    """A manager whose _create_arm_isaac records the link_base each arm gets,
    once per create, so a close and re-create shows both."""
    calls = {}
    manager = object.__new__(SimManager)
    manager._arm_articulations = {}
    manager._arm_usd_owners = {}
    manager._handles = {}
    manager._shared_bases = []
    manager._require_prim = lambda path: None
    manager._isaac = SimpleNamespace(
        add_reference_to_stage=lambda usd_path, prim_path: None,
        get_prim_at_path=lambda path: SimpleNamespace(),
        SingleXFormPrim=lambda path: SimpleNamespace(set_world_pose=lambda **_: None),
        SingleArticulation=lambda prim_path, name: SimpleNamespace(),
    )
    manager.world = SimpleNamespace(scene=SimpleNamespace(add=lambda art: None))
    manager._restore_shared_base_gains = lambda: None
    monkeypatch.setattr(sim_manager, "_reset_articulation_at_pose", lambda *a: None)
    manager._isaac_arm_handle = lambda name, attrs, meta, art, path, link_base=False: (
        calls.setdefault(name, []).append(link_base)
    )
    manager._resolve_usd = lambda a: (a.get("usd_path") and "/cache/x.usd", {})
    return manager, calls


def test_create_arm_wires_link_base_for_urdf_and_shared_arms(monkeypatch):
    manager, calls = _spawn_recording_link_base(monkeypatch)
    manager._create_arm_isaac("single", {"usd_path": "/r/arm.usd", "prim_path": "/World/a"})
    manager._create_arm_isaac("urdf", {"usd_path": "/r/bot.URDF", "prim_path": "/World/b"})
    manager._create_arm_isaac("sibling", {"prim_path": "/World/b", "joint_names": ["j2"]})
    assert calls == {"single": [False], "urdf": [True], "sibling": [True]}


def test_usd_loader_with_joint_names_gets_link_base_like_its_siblings(monkeypatch):
    # a multi-limb robot loaded from a USD (not a URDF): the arm that loads it
    # drives a joint subset, so its base is a link that moves with the robot,
    # exactly like the sibling arms that attach to the same prim_path
    manager, calls = _spawn_recording_link_base(monkeypatch)
    manager._create_arm_isaac(
        "torso",
        {"usd_path": "/r/robot.usda", "prim_path": "/World/g2", "joint_names": ["j1"]},
    )
    manager._create_arm_isaac("left", {"prim_path": "/World/g2", "joint_names": ["j2"]})
    assert calls == {"torso": [True], "left": [True]}


def test_usd_loader_without_joint_names_keeps_the_spawn_pose_base(monkeypatch):
    # (an empty joint_names list never gets here: the arm's config validation rejects it)
    manager, calls = _spawn_recording_link_base(monkeypatch)
    manager._create_arm_isaac("single", {"usd_path": "/r/arm.USD", "prim_path": "/World/a"})
    assert calls == {"single": [False]}


def test_first_arm_on_a_staged_articulation_with_joint_names_gets_link_base(monkeypatch):
    # the robot is already in the stage (no usd_path) and this is the first arm
    # to attach: it drives a joint subset, so its base is a link like its siblings'
    manager, calls = _spawn_recording_link_base(monkeypatch)
    manager._create_arm_isaac("staged", {"prim_path": "/World/g2", "joint_names": ["j1"]})
    manager._create_arm_isaac("left", {"prim_path": "/World/g2", "joint_names": ["j2"]})
    assert calls == {"staged": [True], "left": [True]}


def test_staged_arm_without_joint_names_keeps_the_spawn_pose_base(monkeypatch):
    manager, calls = _spawn_recording_link_base(monkeypatch)
    manager._create_arm_isaac("staged", {"prim_path": "/World/a"})
    assert calls == {"staged": [False]}


def _close_and_recreate(manager, name, attrs):
    manager._create_arm_isaac(name, attrs)
    manager.remove_arm(name)  # what IsaacArm.close does; the articulation stays
    manager._create_arm_isaac(name, attrs)


def test_closed_and_recreated_lone_usd_arm_keeps_the_spawn_pose_base(monkeypatch):
    # the re-create takes over the articulation still in the stage; its base
    # must not flip to the first joint's link
    manager, calls = _spawn_recording_link_base(monkeypatch)
    _close_and_recreate(manager, "single", {"usd_path": "/r/arm.usd", "prim_path": "/World/a"})
    assert calls == {"single": [False, False]}


@pytest.mark.parametrize(
    "attrs",
    [
        {"usd_path": "/r/robot.usda", "joint_names": ["j1"]},
        {"usd_path": "/r/bot.urdf"},
    ],
)
def test_closed_and_recreated_link_base_loader_keeps_its_link_base(monkeypatch, attrs):
    manager, calls = _spawn_recording_link_base(monkeypatch)
    _close_and_recreate(manager, "torso", {**attrs, "prim_path": "/World/g2"})
    assert calls == {"torso": [True, True]}


def test_attaching_arm_without_joint_names_keeps_the_spawn_pose_base(monkeypatch):
    # the same rule as every other create path: no joint subset, no link base
    manager, calls = _spawn_recording_link_base(monkeypatch)
    manager._create_arm_isaac("urdf", {"usd_path": "/r/bot.urdf", "prim_path": "/World/b"})
    manager._create_arm_isaac("sibling", {"prim_path": "/World/b"})
    assert calls == {"urdf": [True], "sibling": [False]}


def test_base_link_path_names_the_link_base_or_none():
    root = _prim("robot", [_prim("arm_1", body0="/World/robot/torso")])
    art = SimpleNamespace(dof_names=["arm_1", "arm_2"])
    attrs = {"joint_names": ["arm_1", "arm_2"]}
    manager = _wiring_manager(root)
    linked = manager._isaac_arm_handle("arm", attrs, {}, art, "/World/robot", link_base=True)
    spawned = manager._isaac_arm_handle("arm", attrs, {}, art, "/World/robot", link_base=False)
    assert linked.base_link_path() == "/World/robot/torso"
    assert spawned.base_link_path() is None


def _g2_manager(monkeypatch, poses):
    """A manager that spawns real arm handles on a stand-in stage: /World/g2 with
    joint j1 hanging off chassis_link, and SingleXFormPrim world poses from poses."""
    manager = object.__new__(SimManager)
    manager._arm_articulations = {}
    manager._arm_usd_owners = {}
    manager._handles = {}
    manager._shared_bases = []
    manager._require_prim = lambda path: None
    manager._restore_shared_base_gains = lambda: None
    manager._resolve_usd = lambda a: (a.get("usd_path") and "/cache/g2.usda", {})
    manager.run = lambda fn, timeout=None: fn()
    root = _prim("g2", [_prim("joints", [_prim("j1", body0="/World/g2/chassis_link")])])
    manager._isaac = SimpleNamespace(
        add_reference_to_stage=lambda usd_path, prim_path: None,
        get_prim_at_path=lambda path: root,
        SingleXFormPrim=lambda path: SimpleNamespace(
            prim_path=path,
            set_world_pose=lambda **_: None,
            get_world_pose=lambda: poses[path],
        ),
        SingleArticulation=lambda prim_path, name: SimpleNamespace(dof_names=["j1", "j2"]),
    )
    manager.world = SimpleNamespace(scene=SimpleNamespace(add=lambda art: None))
    monkeypatch.setattr(sim_manager, "_reset_articulation_at_pose", lambda *a: None)
    return manager


@pytest.mark.parametrize("recreated", [False, True])
def test_usd_loader_with_joint_names_reports_against_the_moving_chassis_link(
    monkeypatch, recreated
):
    # the base drove 0.5 m and turned 90 degrees; the torso's end effector is
    # still (0.101, 0, 1.033) m from the chassis link, and that is what the
    # loader arm reports, whether it is the first create or a re-create
    yaw = quat_from_euler_deg(0.0, 0.0, 90.0)
    poses = {
        "/World/g2/chassis_link": ((0.5, 0.1, 0.0), yaw),
        "/World/g2/torso_ee": ((0.5, 0.201, 1.033), yaw),
    }
    manager = _g2_manager(monkeypatch, poses)
    attrs = {
        "usd_path": "/r/g2.usda",
        "prim_path": "/World/g2",
        "joint_names": ["j1"],
        "end_effector_prim": "/World/g2/torso_ee",
    }
    handle = manager._create_arm_isaac("torso", attrs)
    if recreated:
        manager.remove_arm("torso")
        handle = manager._create_arm_isaac("torso", attrs)
    position, rotation = handle.get_end_pose_in_base()
    assert position == pytest.approx((0.101, 0.0, 1.033), abs=1e-9)
    assert rotation == pytest.approx(IDENTITY, abs=1e-9)
