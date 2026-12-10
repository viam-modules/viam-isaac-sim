import asyncio
import math
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.arm import IsaacArm
from isaac_module.models.gripper import IsaacGripper
from isaac_module.models.world import IsaacWorld
from isaac_module.prop_attach import PropAttachments
from isaac_module.sim_manager import SimManager
from isaac_module.spatial import quat_from_euler_deg


def _config(name, attrs):
    return ComponentConfig(name=name, attributes=dict_to_struct(attrs))


@pytest.fixture
def manager(monkeypatch):
    value = SimManager()
    value.mock = True
    value._booted.set()
    value.run = lambda fn, timeout=30.0: fn()
    monkeypatch.setattr(SimManager, "_instance", value)
    value._register_props(
        [
            {"name": "box", "size": 0.05, "position": [0.3, 0.0, 0.2]},
            {"name": "table", "size": 0.5, "position": [1.0, 0.0, 0.0], "fixed": True},
        ]
    )
    IsaacArm.new(
        _config("pick-arm", {"world": "sim-world", "asset": "ur5e", "mock_dof": 6}), {}
    )
    return value


@pytest.fixture
def gripper(manager):
    return IsaacGripper.new(
        _config(
            "pick-gripper",
            {"world": "sim-world", "arm": "pick-arm", "closed_deg": 10, "grab_timeout_sec": 1},
        ),
        {},
    )


def test_attach_records_the_props_pose_in_the_arm_link_frame(manager, gripper):
    # the mock arm's end effector is at (0.3, 0, 0.3) with identity rotation
    result = manager.attach_prop("box", "pick-gripper")

    assert result["prop"] == "box" and result["gripper"] == "pick-gripper"
    assert result["offset"]["position"] == pytest.approx([0.0, 0.0, -0.1])
    assert result["offset"]["orientation_wxyz"] == pytest.approx([1.0, 0.0, 0.0, 0.0])
    assert manager.status()["attached_props"] == {"box": "pick-gripper"}


def test_detach_releases_the_prop_where_it_is(manager, gripper):
    manager.attach_prop("box", "pick-gripper")

    result = manager.detach_prop("box")

    assert result["detached"] is True and result["gripper"] == "pick-gripper"
    assert result["pose"]["position"] == pytest.approx([0.3, 0.0, 0.2])
    assert manager.status()["attached_props"] == {}
    assert manager.detach_prop("box")["detached"] is False


def test_gripper_open_releases_its_props(manager, gripper):
    manager.attach_prop("box", "pick-gripper")

    asyncio.run(gripper.open())

    assert manager.status()["attached_props"] == {}


@pytest.mark.parametrize("release", ["set_prop_pose", "park_props", "reset"])
def test_teleport_or_reset_releases_the_prop(manager, gripper, release):
    manager.attach_prop("box", "pick-gripper")

    if release == "set_prop_pose":
        manager.set_prop_pose("box", [0.5, 0.0, 0.1], [1.0, 0.0, 0.0, 0.0])
    elif release == "park_props":
        manager.park_props(["box"])
    else:
        manager.reset()

    assert manager.status()["attached_props"] == {}


def test_attaching_again_moves_the_attachment(manager, gripper):
    manager.attach_prop("box", "pick-gripper")
    manager.set_prop_pose("box", [0.3, 0.1, 0.25], [1.0, 0.0, 0.0, 0.0])

    result = manager.attach_prop("box", "pick-gripper")

    assert result["offset"]["position"] == pytest.approx([0.0, 0.1, -0.05])


def test_attach_with_a_pose_places_the_prop_and_welds_it_in_one_sim_step(manager, gripper):
    # the prop is placed and welded in one sim-thread call, so no physics
    # step can drop it out of the open jaws between the two
    calls = []
    manager.run = lambda fn, timeout=30.0: calls.append(fn) or fn()
    yawed = list(quat_from_euler_deg(0.0, 0.0, 90.0))

    result = asyncio.run(
        IsaacWorld("sim-world").do_command(
            {
                "command": "attach_prop",
                "prop": "box",
                "gripper": "pick-gripper",
                "position": [0.3, 0.0, 0.28],
                "orientation_wxyz": yawed,
            }
        )
    )

    assert len(calls) == 1
    # the mock arm's end effector is at (0.3, 0, 0.3) with identity rotation
    assert result["offset"]["position"] == pytest.approx([0.0, 0.0, -0.02])
    assert result["offset"]["orientation_wxyz"] == pytest.approx(yawed)
    assert manager.status()["attached_props"] == {"box": "pick-gripper"}
    assert manager.get_prop_pose("box")["position"] == pytest.approx([0.3, 0.0, 0.28])


@pytest.mark.parametrize(
    "pose",
    [
        {"position": [0.3, 0.0, 0.28]},
        {"orientation_wxyz": [1.0, 0.0, 0.0, 0.0]},
        {"position": [0.3, 0.0], "orientation_wxyz": [1.0, 0.0, 0.0, 0.0]},
    ],
)
def test_attach_refuses_a_partial_pose(manager, gripper, pose):
    with pytest.raises(ValueError):
        asyncio.run(
            IsaacWorld("sim-world").do_command(
                {"command": "attach_prop", "prop": "box", "gripper": "pick-gripper", **pose}
            )
        )

    assert manager.status()["attached_props"] == {}
    assert manager.get_prop_pose("box")["position"] == pytest.approx([0.3, 0.0, 0.2])


def test_attach_with_a_pose_in_the_end_frame_places_the_prop_on_the_end_at_the_weld(
    manager, gripper
):
    # the arm moves on between the caller's read and the weld; a pose in
    # the end frame stays right because the module reads the end itself
    turned = quat_from_euler_deg(0.0, 0.0, 90.0)
    ends = iter(
        [((0.3, 0.0, 0.3), turned), ((0.3, 0.0, 0.35), turned), ((0.3, 0.0, 0.4), turned)]
    )
    manager._handles["pick-arm"][1].get_end_pose = lambda: next(ends)
    half_turn = list(quat_from_euler_deg(180.0, 0.0, 0.0))

    result = asyncio.run(
        IsaacWorld("sim-world").do_command(
            {
                "command": "attach_prop",
                "prop": "box",
                "gripper": "pick-gripper",
                "frame": "end",
                "position": [0.01, 0.0, 0.15],
                "orientation_wxyz": half_turn,
            }
        )
    )

    assert result["offset"]["position"] == pytest.approx([0.01, 0.0, 0.15])
    assert result["offset"]["orientation_wxyz"] == pytest.approx(half_turn)
    # the end's x points along the world's y
    assert manager.get_prop_pose("box")["position"] == pytest.approx([0.3, 0.01, 0.45])


@pytest.mark.parametrize(
    "extra",
    [
        {"frame": "end"},
        {"frame": "gripper", "position": [0.0, 0.0, 0.1], "orientation_wxyz": [1, 0, 0, 0]},
    ],
)
def test_attach_refuses_an_end_frame_without_a_pose_and_an_unknown_frame(
    manager, gripper, extra
):
    with pytest.raises(ValueError):
        asyncio.run(
            IsaacWorld("sim-world").do_command(
                {"command": "attach_prop", "prop": "box", "gripper": "pick-gripper", **extra}
            )
        )

    assert manager.status()["attached_props"] == {}


def test_attach_refuses_unknown_and_fixed_props_and_unknown_grippers(manager, gripper):
    with pytest.raises(ValueError, match="unknown prop"):
        manager.attach_prop("nothing", "pick-gripper")
    with pytest.raises(ValueError, match="fixed"):
        manager.attach_prop("table", "pick-gripper")
    with pytest.raises(ValueError, match="not attached to the sim"):
        manager.attach_prop("box", "no-gripper")
    assert manager.status()["attached_props"] == {}


# -- the weld on Isaac, with pxr and the stage faked -------------------------


def _fake_pxr(monkeypatch, kinematic=False):
    joints = {}

    class FixedJoint:
        def __init__(self, path):
            self.path = path
            self.values = {}
            joints[path] = self

        @classmethod
        def Define(cls, stage, path):
            return cls(path)

        def __getattr__(self, name):
            if name.startswith("Create"):
                key = name[len("Create"):]

                def create(value=None):
                    if key.endswith("Rel"):
                        return SimpleNamespace(
                            SetTargets=lambda targets: self.values.__setitem__(
                                key, [str(t) for t in targets]
                            )
                        )
                    self.values[key] = value

                return create
            raise AttributeError(name)

    usd_physics = MagicMock()
    usd_physics.FixedJoint = FixedJoint
    usd_physics.RigidBodyAPI.return_value.GetKinematicEnabledAttr.return_value.Get.return_value = kinematic
    gf = SimpleNamespace(
        Vec3f=lambda *v: tuple(float(x) for x in v),
        Quatf=lambda w, v: (float(w), *v),
    )
    monkeypatch.setitem(
        sys.modules,
        "pxr",
        SimpleNamespace(Gf=gf, Sdf=SimpleNamespace(Path=str), UsdPhysics=usd_physics, Usd=MagicMock()),
    )
    return joints


class _Stage:
    def __init__(self):
        self.removed = []

    def RemovePrim(self, path):
        self.removed.append(path)


class _Cube:
    def __init__(self):
        self.velocities = []

    def set_linear_velocity(self, v):
        self.velocities.append(("linear", list(v)))

    def set_angular_velocity(self, v):
        self.velocities.append(("angular", list(v)))


def _isaac_attachments(stage, cube, prop_pose):
    def prim_at(path):
        return SimpleNamespace(
            IsValid=lambda: True,
            IsPseudoRoot=lambda: False,
            HasAPI=lambda api: True,
            GetPath=lambda: "/World/box" if "box" in path else path,
            GetStage=lambda: stage,
        )

    sim = SimpleNamespace(
        mock=False,
        _isaac=SimpleNamespace(get_prim_at_path=prim_at),
        world=SimpleNamespace(scene=SimpleNamespace(get_object=lambda name: cube)),
    )
    return PropAttachments(sim, lambda prop: prop_pose)


def test_isaac_attach_welds_the_body_at_its_pose_in_the_link_frame(monkeypatch):
    joints = _fake_pxr(monkeypatch)
    turned = quat_from_euler_deg(0.0, 0.0, 90.0)  # link yawed 90 degrees
    attachments = _isaac_attachments(
        _Stage(), _Cube(), ((0.3, 0.1, 0.2), (1.0, 0.0, 0.0, 0.0))
    )

    attachment = attachments.attach(
        "box", "pick-gripper", ((0.3, 0.0, 0.3), turned), "/World/arm/wrist_3_link"
    )

    joint = joints["/World/arm/wrist_3_link/attach_box"]
    assert joint.values["Body0Rel"] == ["/World/arm/wrist_3_link"]
    assert joint.values["Body1Rel"] == ["/World/box"]
    # world offset (0, 0.1, -0.1) seen from a link yawed 90 degrees
    assert joint.values["LocalPos0Attr"] == pytest.approx((0.1, 0.0, -0.1))
    assert attachment.offset_position == pytest.approx((0.1, 0.0, -0.1))
    assert joint.values["LocalRot0Attr"] == pytest.approx(
        (math.sqrt(0.5), 0.0, 0.0, -math.sqrt(0.5))
    )
    assert joint.values["ExcludeFromArticulationAttr"] is True


def test_isaac_attach_welds_at_a_given_pose_rather_than_reading_it_back(monkeypatch):
    # PhysX may not report a teleport until the next step: the weld uses the
    # pose the caller just set, not a stale read
    joints = _fake_pxr(monkeypatch)
    attachments = _isaac_attachments(
        _Stage(), _Cube(), ((0.3, 0.0, 0.1), (1.0, 0.0, 0.0, 0.0))
    )

    attachment = attachments.attach(
        "box",
        "pick-gripper",
        ((0.3, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0)),
        "/World/arm/wrist_3_link",
        prop_pose=((0.3, 0.0, 0.28), (1.0, 0.0, 0.0, 0.0)),
    )

    joint = joints["/World/arm/wrist_3_link/attach_box"]
    assert joint.values["LocalPos0Attr"] == pytest.approx((0.0, 0.0, -0.02))
    assert attachment.offset_position == pytest.approx((0.0, 0.0, -0.02))


def test_isaac_attach_welds_a_body_below_the_props_root_at_a_given_pose(monkeypatch):
    joints = _fake_pxr(monkeypatch)
    stage = _Stage()

    def prim(path, rigid):
        return SimpleNamespace(
            IsValid=lambda: True,
            IsPseudoRoot=lambda: False,
            HasAPI=lambda api: rigid,
            GetPath=lambda: path,
            GetStage=lambda: stage,
        )

    root, body = prim("/World/box", False), prim("/World/box/body", True)
    prims = {"/World/arm/link": prim("/World/arm/link", True), "/World/box": root,
             "/World/box/body": body}
    sys.modules["pxr"].Usd.PrimRange = lambda start: [root, body]
    # the stage still has the prop where it was; its body sits 1 cm above its root
    stale = {"/World/box": ((0.3, 0.0, 0.1), (1.0, 0.0, 0.0, 0.0)),
             "/World/box/body": ((0.3, 0.0, 0.11), (1.0, 0.0, 0.0, 0.0))}
    sim = SimpleNamespace(
        mock=False,
        _isaac=SimpleNamespace(
            get_prim_at_path=prims.get,
            SingleXFormPrim=lambda path, **kwargs: SimpleNamespace(
                get_world_pose=lambda: stale[path]
            ),
        ),
        world=SimpleNamespace(scene=SimpleNamespace(get_object=lambda name: _Cube())),
    )
    attachments = PropAttachments(sim, lambda prop: stale["/World/box"])
    turned = quat_from_euler_deg(0.0, 0.0, 90.0)

    attachments.attach(
        "box",
        "pick-gripper",
        ((0.3, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0)),
        "/World/arm/link",
        prop_pose=((0.3, 0.0, 0.28), turned),
    )

    joint = joints["/World/arm/link/attach_box"]
    assert joint.values["Body1Rel"] == ["/World/box/body"]
    assert joint.values["LocalPos0Attr"] == pytest.approx((0.0, 0.0, -0.01))
    assert joint.values["LocalRot0Attr"] == pytest.approx(turned)


def test_isaac_detach_removes_the_joint_and_stops_the_prop(monkeypatch):
    _fake_pxr(monkeypatch)
    stage, cube = _Stage(), _Cube()
    attachments = _isaac_attachments(stage, cube, ((0.3, 0.0, 0.2), (1.0, 0.0, 0.0, 0.0)))
    attachments.attach(
        "box", "pick-gripper", ((0.3, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0)), "/World/arm/link"
    )

    assert attachments.release_gripper("pick-gripper") == ["box"]

    assert stage.removed == ["/World/arm/link/attach_box"]
    assert cube.velocities == [("linear", [0.0, 0.0, 0.0]), ("angular", [0.0, 0.0, 0.0])]
    assert attachments.snapshot() == {}


def test_isaac_attach_refuses_a_kinematic_prop(monkeypatch):
    joints = _fake_pxr(monkeypatch, kinematic=True)
    attachments = _isaac_attachments(_Stage(), _Cube(), ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)))

    with pytest.raises(ValueError, match="kinematic"):
        attachments.attach("box", "g", ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)), "/World/link")

    assert joints == {} and attachments.snapshot() == {}



def test_isaac_attach_welds_to_the_rigid_link_above_a_tool_frame(monkeypatch):
    joints = _fake_pxr(monkeypatch)
    stage = _Stage()

    def prim(path, rigid, parent=None):
        return SimpleNamespace(
            IsValid=lambda: True,
            IsPseudoRoot=lambda: False,
            HasAPI=lambda api: rigid,
            GetPath=lambda: path,
            GetParent=lambda: parent,
            GetStage=lambda: stage,
        )

    wrist = prim("/World/arm/wrist_3_link", True)
    prims = {
        "/World/arm/wrist_3_link": wrist,
        "/World/arm/wrist_3_link/tool0": prim("/World/arm/wrist_3_link/tool0", False, wrist),
        "/World/box": prim("/World/box", True),
    }
    poses = {"/World/arm/wrist_3_link": ((0.3, 0.0, 0.4), (1.0, 0.0, 0.0, 0.0))}
    sim = SimpleNamespace(
        mock=False,
        _isaac=SimpleNamespace(
            get_prim_at_path=prims.get,
            SingleXFormPrim=lambda path, **kwargs: SimpleNamespace(
                get_world_pose=lambda: poses[path]
            ),
        ),
        world=SimpleNamespace(scene=SimpleNamespace(get_object=lambda name: _Cube())),
    )
    attachments = PropAttachments(sim, lambda prop: ((0.3, 0.0, 0.2), (1.0, 0.0, 0.0, 0.0)))

    attachment = attachments.attach(
        "box", "g", ((0.3, 0.0, 0.3), (1.0, 0.0, 0.0, 0.0)), "/World/arm/wrist_3_link/tool0"
    )

    assert attachment.link == "/World/arm/wrist_3_link"
    joint = joints["/World/arm/wrist_3_link/attach_box"]
    assert joint.values["Body0Rel"] == ["/World/arm/wrist_3_link"]
    assert joint.values["LocalPos0Attr"] == pytest.approx((0.0, 0.0, -0.2))


def test_attach_takes_the_prop_off_its_belt_and_a_belt_add_releases_it(manager, gripper):
    manager.set_belt([0.0, 0.0, 0.2], [1.0, 0.0, 0.2], 0.1, props=["box"])

    manager.attach_prop("box", "pick-gripper")

    assert "box" not in manager.get_belt()["props"]
    manager.belt_add("box", at_m=0.5)
    assert manager.status()["attached_props"] == {}
