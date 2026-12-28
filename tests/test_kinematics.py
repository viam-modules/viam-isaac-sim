import asyncio
import json

import pytest
from viam.components.arm import KinematicsFileFormat
from viam.errors import MethodNotImplementedError
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.arm import IsaacArm

# reuse the booted mock sim from test_mock_sim's fixtures via our own tiny setup
from isaac_module.sim_manager import KNOWN_ASSETS, SimConfig, SimManager
import threading


@pytest.fixture(scope="module")
def sim():
    manager = SimManager.get()
    if not manager._booted.is_set():
        t = threading.Thread(target=manager.main_loop, daemon=True)
        t.start()
        manager.ensure_booted(SimConfig(mock=True))
    return manager


def _arm(name, attrs):
    return IsaacArm.new(
        ComponentConfig(name=name, attributes=dict_to_struct(attrs)), {}
    )


def test_kinematics_from_file_url(sim, tmp_path):
    sva = {"name": "test-arm", "kinematic_param_type": "SVA", "links": [], "joints": []}
    path = tmp_path / "test-arm.json"
    path.write_text(json.dumps(sva))

    arm = _arm(
        "kin-file-arm",
        {"world": "sim-world", "asset": "ur20", "kinematics_url": path.as_uri()},
    )
    fmt, data = asyncio.run(arm.get_kinematics())
    assert fmt == KinematicsFileFormat.KINEMATICS_FILE_FORMAT_SVA
    assert json.loads(data)["name"] == "test-arm"


def test_kinematics_urdf_format_detection(sim, tmp_path):
    path = tmp_path / "test-arm.urdf"
    path.write_text("<robot name='t'/>")
    arm = _arm(
        "kin-urdf-arm",
        {"world": "sim-world", "asset": "ur20", "kinematics_url": path.as_uri()},
    )
    fmt, _ = asyncio.run(arm.get_kinematics())
    assert fmt == KinematicsFileFormat.KINEMATICS_FILE_FORMAT_URDF


def test_kinematics_missing_raises(sim):
    arm = _arm("kin-none-arm", {"world": "sim-world", "asset": "franka"})
    with pytest.raises(NotImplementedError, match="kinematics_url"):
        asyncio.run(arm.get_kinematics())


ARM_ASSETS = ("lite6", "uf850_g2", "ur3e", "ur5e", "ur10", "ur10e", "ur16e", "ur20")


@pytest.mark.parametrize("asset", ARM_ASSETS)
def test_known_asset_serves_its_bundled_kinematic_model(sim, asset):
    from isaac_module.kinematic_models import driven_joints

    arm = _arm(f"kin-{asset}-arm", {"world": "sim-world", "asset": asset})
    model = asyncio.run(arm.get_kinematic_model())
    # one input per joint the arm drives, in the arm's joint order
    assert [joint.id for joint in driven_joints(model)] == list(KNOWN_ASSETS[asset]["joint_names"])
    # the SDK writes the file an older client asks for from the model
    with pytest.raises(MethodNotImplementedError):
        asyncio.run(arm.get_kinematics())


@pytest.mark.parametrize("asset", ARM_ASSETS)
def test_known_asset_serves_a_model_for_each_link(sim, asset):
    arm = _arm(f"models-{asset}-arm", {"world": "sim-world", "asset": asset})
    model = asyncio.run(arm.get_kinematic_model())
    models = asyncio.run(arm.get_3d_models())
    assert len(models) == 7  # the base and six links
    assert all(mesh.content_type == "model/gltf-binary" for mesh in models.values())
    assert all(mesh.mesh.startswith(b"glTF") for mesh in models.values())
    # a viewer hangs each model on its link's collision geometry
    collision = {link.id for link in model.links if link.collision}
    assert set(models) <= collision


@pytest.mark.parametrize("asset", ("ur5e", "ur20"))
def test_turned_ur_models_start_at_the_controller_base(sim, asset):
    """These assets spawn turned half a turn (base_yaw_offset_deg), so their
    models carry the same turn between their base and the USD's base_link."""
    arm = _arm(f"yaw-{asset}-arm", {"world": "sim-world", "asset": asset})
    model = asyncio.run(arm.get_kinematic_model())
    mount = next(link for link in model.links if link.id == f"{asset}_base_mount")
    assert KNOWN_ASSETS[asset]["base_yaw_offset_deg"] == 180.0
    assert abs(mount.pose.euler_angles.yaw) == pytest.approx(180.0)


def test_lite6_model_ends_in_the_real_arms_end_frame():
    from isaac_module.kinematic_models import bundled

    links = {link.id: link for link in bundled(KNOWN_ASSETS["lite6"]["kinematic_model"]).links}
    assert links["lite6_end_mount"].parent == "link6"
    assert abs(links["lite6_end_mount"].pose.euler_angles.yaw) == pytest.approx(180.0)
    # the hand is fixed to link6, so its model is turned back
    hand = {link.id: link for link in bundled(KNOWN_ASSETS["lite6_gripper"]["kinematic_model"]).links}
    assert abs(hand["lite6_gripper_tcp_mount"].pose.euler_angles.yaw) == pytest.approx(180.0)


def test_another_end_effector_prim_is_derived_where_the_stage_can(sim, monkeypatch):
    tool = {"world": "sim-world", "asset": "ur5e", "end_effector_prim": "/World/arm/tool"}
    arm = _arm("end-tool-arm", tool)
    # nothing to derive from: the model still serves, with one warning
    warnings = []
    monkeypatch.setattr(arm.logger, "warning", lambda message, *args: warnings.append(message % args))
    asyncio.run(arm.get_kinematic_model())
    asyncio.run(arm.get_kinematic_model())
    assert len(warnings) == 1 and "tool" in warnings[0] and "wrist_3_link" in warnings[0]
    monkeypatch.setattr(arm._h(), "base_is_link", lambda: True)
    with pytest.raises(MethodNotImplementedError):
        asyncio.run(arm.get_kinematic_model())
    default = _arm("end-default-arm", tool | {"end_effector_prim": "/World/arm/wrist_3_link"})
    monkeypatch.setattr(default._h(), "base_is_link", lambda: True)
    assert asyncio.run(default.get_kinematic_model()).name == "ur5e"


def test_franka_model_ends_at_the_assets_hand(sim):
    franka = {"world": "sim-world", "asset": "franka", "mock_dof": 7}
    assert KNOWN_ASSETS["franka"]["end_effector_link"] == "panda_hand"
    hand = _arm("franka-hand-arm", franka | {"end_effector_prim": "/World/arm/panda_hand"})
    links = {link.id: link for link in asyncio.run(hand.get_kinematic_model()).links}
    # measured in Isaac Sim 5.0: the hand is turned -45 degrees from link8
    assert links["franka_end_mount"].parent == "fer_link8"
    assert links["franka_end_mount"].pose.euler_angles.yaw == pytest.approx(-45.0)
    assert len(asyncio.run(hand.get_3d_models())) == 8


def test_every_shipped_model_carries_its_license():
    from isaac_module.kinematic_models import MODELS_DIR

    folders = [path for path in MODELS_DIR.iterdir() if path.is_dir()]
    assert len(folders) == sum("kinematic_model" in asset for asset in KNOWN_ASSETS.values())
    for folder in folders:
        assert "Redistribution" in (text := (folder / "LICENSE").read_text()) or "Apache License" in text, folder.name
    assert "GRAPHICAL DOCUMENTATION" in (MODELS_DIR / "ur20" / "LICENSE-meshes.txt").read_text()


def test_kinematics_url_replaces_a_known_assets_model_and_link_models(sim, tmp_path):
    path = tmp_path / "other.json"
    path.write_text(json.dumps({"name": "other", "kinematic_param_type": "SVA", "links": [], "joints": []}))
    arm = _arm("models-override-arm", {"world": "sim-world", "asset": "ur20", "kinematics_url": path.as_uri()})
    with pytest.raises(MethodNotImplementedError):
        asyncio.run(arm.get_kinematic_model())
    assert asyncio.run(arm.get_3d_models()) == {}


def test_franka_model_needs_the_arm_to_be_its_seven_joints(sim):
    """A franka with no joint_names drives its hand's fingers too (six joints
    in the mock), which the seven-joint model does not describe."""
    from isaac_module.kinematic_models import bundled, driven_joints

    assert len(driven_joints(bundled(KNOWN_ASSETS["franka"]["kinematic_model"]))) == 7
    arm = _arm("kin-franka-all-arm", {"world": "sim-world", "asset": "franka"})
    with pytest.raises(MethodNotImplementedError):
        asyncio.run(arm.get_kinematic_model())
    assert asyncio.run(arm.get_3d_models()) == {}
    seven = _arm("kin-franka-arm", {"world": "sim-world", "asset": "franka", "mock_dof": 7})
    assert len(asyncio.run(seven.get_3d_models())) == 8


def _derived_arm(name, monkeypatch, **attrs):
    from test_stage_geometry import _chain

    arm = _arm(name, {"world": "sim-world", "joint_names": ["j1"], **attrs})
    monkeypatch.setattr(arm._handle, "stage_chain", lambda name, visual: _chain(), raising=False)
    return arm


def test_arm_without_kinematics_url_derives_urdf_from_the_stage(sim, monkeypatch):
    arm = _derived_arm("kin-derived-arm", monkeypatch)
    fmt, data = asyncio.run(arm.get_kinematics())
    assert fmt == KinematicsFileFormat.KINEMATICS_FILE_FORMAT_URDF
    assert b"<box" in data


def test_derived_arm_serves_mesh_collisions_with_its_kinematics(sim, monkeypatch):
    arm = _derived_arm("kin-mesh-arm", monkeypatch, planning_geometry="mesh")
    fmt, data, meshes = asyncio.run(arm.get_kinematics())
    assert b'filename="l1.ply"' in data
    assert meshes["l1.ply"].content_type == "ply"


def test_derived_arm_visual_models(sim, monkeypatch):
    pytest.importorskip("trimesh")
    arm = _derived_arm("kin-visual-arm", monkeypatch, visual_models=True)
    models = asyncio.run(arm.get_3d_models())
    assert list(models) == ["l1"]
    assert models["l1"].content_type == "model/gltf-binary"
    plain = _derived_arm("kin-novisual-arm", monkeypatch)
    assert asyncio.run(plain.get_3d_models()) == {}


@pytest.mark.parametrize(
    "attrs",
    [
        {"kinematics_url": "file:///x.json", "planning_geometry": "mesh"},
        {"kinematics_url": "file:///x.json", "visual_models": True},
        {"planning_geometry": "hull"},
        {"visual_models": "yes"},
    ],
)
def test_validate_rejects_stage_geometry_attrs_it_cannot_serve(attrs):
    config = ComponentConfig(
        name="bad", attributes=dict_to_struct({"world": "sim-world", **attrs})
    )
    with pytest.raises(ValueError):
        IsaacArm.validate_config(config)


def test_derived_kinematics_never_need_trimesh(sim, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "trimesh", None)  # import trimesh -> ImportError
    arm = _derived_arm("kin-notrimesh-arm", monkeypatch, visual_models=True)
    fmt, data = asyncio.run(arm.get_kinematics())
    assert fmt == KinematicsFileFormat.KINEMATICS_FILE_FORMAT_URDF
    assert asyncio.run(arm.get_3d_models()) == {}


def test_kinematics_loaded_across_a_reconfigure_are_not_kept(sim, monkeypatch):
    from test_stage_geometry import _chain

    arm = _arm("kin-race-arm", {"world": "sim-world", "joint_names": ["j1"]})

    def reconfigured_mid_load(name, visual):
        arm._generation += 1  # what reconfigure does
        return _chain()

    monkeypatch.setattr(arm._handle, "stage_chain", reconfigured_mid_load, raising=False)
    asyncio.run(arm.get_kinematics())
    assert arm._kinematics is None
