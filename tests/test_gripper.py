# ruff: noqa: RUF012
import asyncio
import json
import math
import sys
from types import SimpleNamespace
import numpy as np

import pytest
from grpclib import Status
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module import sim_manager
from isaac_module.models.arm import IsaacArm
from isaac_module.models.gripper import IsaacGripper
from isaac_module.sim_manager import (
    IsaacArmHandle,
    IsaacGripperHandle,
    MockGripperHandle,
    SimManager,
)


def _config(name: str, attrs: dict) -> ComponentConfig:
    return ComponentConfig(name=name, attributes=dict_to_struct(attrs))


@pytest.fixture
def manager(monkeypatch):
    value = SimManager()
    value.mock = True
    value._booted.set()
    # mock reset hooks run on the sim loop (feat/world-reset-hook); no loop here
    value.run = lambda fn, timeout=30.0: fn()
    monkeypatch.setattr(SimManager, "_instance", value)
    return value


def _arm(asset: str = "ur20") -> IsaacArm:
    return IsaacArm.new(
        _config("pick-arm", {"world": "sim-world", "asset": asset, "mock_dof": 6}),
        {},
    )


def _gripper(extra: dict | None = None) -> IsaacGripper:
    attrs = {
        "world": "sim-world",
        "arm": "pick-arm",
        "closed_deg": 10,
        "grab_timeout_sec": 1,
    }
    attrs.update(extra or {})
    return IsaacGripper.new(_config("pick-gripper", attrs), {})


def test_validate_requires_world_and_arm():
    with pytest.raises(ValueError, match="world"):
        IsaacGripper.validate_config(_config("g", {"arm": "a"}))
    with pytest.raises(ValueError, match="arm"):
        IsaacGripper.validate_config(_config("g", {"world": "w"}))


def test_validate_returns_both_dependencies_and_checks_frame_parent():
    config = _config("g", {"world": "sim-world", "arm": "pick-arm"})
    config.frame.parent = "pick-arm"
    dependencies, implicit = IsaacGripper.validate_config(config)
    assert list(dependencies) == ["sim-world", "pick-arm"]
    assert list(implicit) == []

    config.frame.parent = "other-arm"
    with pytest.raises(ValueError, match="frame.parent"):
        IsaacGripper.validate_config(config)


def test_validate_rejects_unknown_or_unsupported_jaw_layout():
    base = {"world": "sim-world", "arm": "pick-arm"}
    with pytest.raises(ValueError, match="unknown Lite6 jaw_layout"):
        IsaacGripper.validate_config(
            _config("g", {**base, "asset": "lite6_gripper", "jaw_layout": "left"})
        )
    with pytest.raises(ValueError, match="only supported"):
        IsaacGripper.validate_config(
            _config("g", {**base, "asset": "robotiq_2f_85", "jaw_layout": "wide"})
        )


def test_validate_rejects_non_boolean_sensorless():
    with pytest.raises(ValueError, match="sensorless must be a boolean"):
        IsaacGripper.validate_config(
            _config(
                "g",
                {"world": "sim-world", "arm": "pick-arm", "sensorless": "true"},
            )
        )


def test_manager_requires_an_attached_arm(manager):
    with pytest.raises(ValueError, match="not attached"):
        manager.create_gripper("g", {"arm": "missing", "asset": "robotiq_2f_85"})


def test_manager_rejects_non_gripper_asset(manager):
    _arm()
    with pytest.raises(ValueError, match="unknown gripper asset"):
        manager.create_gripper("g", {"arm": "pick-arm", "asset": "ur20"})


def test_lite6_gripper_requires_lite6_arm(manager):
    _arm()
    with pytest.raises(ValueError, match="requires arm asset 'lite6'"):
        manager.create_gripper(
            "pick-gripper", {"arm": "pick-arm", "asset": "lite6_gripper"}
        )


@pytest.mark.parametrize(
    ("jaw_layout", "tip_signs"),
    (
        ("narrow", (-1.0, 1.0)),
        ("middle_positive_y", (1.0, 1.0)),
        ("middle_negative_y", (-1.0, -1.0)),
        ("wide", (1.0, -1.0)),
    ),
)
def test_integrated_lite6_gripper_authors_compound_collisions(
    monkeypatch, jaw_layout, tip_signs
):
    initialization_events = []

    class FakeArticulation:
        dof_names = ["joint1", "finger_joint1", "finger_joint2"]

        @property
        def dof_properties(self):
            assert initialization_events[-2:] == [("reset",), ("refresh",)]
            return {
                "lower": [-1.0, 0.0, -0.00178],
                "upper": [1.0, 0.0089, 0.01068],
            }

    arm = object.__new__(IsaacArmHandle)
    arm._prim_path = "/World/pick_arm"
    arm._art = FakeArticulation()
    arm.refresh_dofs = lambda: initialization_events.append(("refresh",))

    manager = object.__new__(SimManager)
    manager._handles = {}
    created = {}
    cubes = {}
    collision_applications = []
    collision_enabled = {}
    material_bindings = {}
    contact_offsets = {}
    visual_rotations = {}
    visual_translations = {}
    mimic_attributes = {}
    contact_views = []

    class FakeOp:
        def __init__(self, op_type, setter):
            self.op_type = op_type
            self.setter = setter

        def GetOpType(self):
            return self.op_type

        def Set(self, value):
            self.setter(value)

    class FakePrim:
        def __init__(self, path, stage=None):
            self.path = path
            self._stage = stage
            self.ops = {}

        def IsValid(self):
            return True

        def GetStage(self):
            return self._stage

        def GetAttribute(self, name):
            return SimpleNamespace(
                Set=lambda value: mimic_attributes.update({(self.path, name): value})
            )

    class FakeXformOps:
        def __init__(self, prim):
            self.prim = prim

        def GetOrderedXformOps(self):
            return list(self.prim.ops.values())

        def _add_op(self, op_type, setter):
            if op_type in self.prim.ops:
                raise RuntimeError(f"duplicate xform op {op_type}")
            op = FakeOp(op_type, setter)
            self.prim.ops[op_type] = op
            return op

    class Proxy(FakeXformOps):
        def __init__(self, path):
            state = cubes.setdefault(path, {"prim": FakePrim(path)})
            self.path = path
            super().__init__(state["prim"])

        def CreateSizeAttr(self, value):
            cubes[self.path]["size"] = value

        def AddTranslateOp(self):
            return self._add_op(
                "translate", lambda value: cubes[self.path].update(translate=value)
            )

        def AddScaleOp(self):
            return self._add_op(
                "scale", lambda value: cubes[self.path].update(scale=value)
            )

        def CreateVisibilityAttr(self, value):
            cubes[self.path]["visibility"] = value

        def GetPrim(self):
            return self.prim

    class FakeXformable(FakeXformOps):
        def AddTranslateOp(self):
            return self._add_op(
                "translate",
                lambda value: visual_translations.update({self.prim.path: value}),
            )

        def AddRotateZOp(self):
            return self._add_op(
                "rotate_z",
                lambda value: visual_rotations.update({self.prim.path: value}),
            )

        def SetXformOpOrder(self, ops):
            self.prim.ops = {op.GetOpType(): op for op in ops}

    class FakeCollisionAPI:
        def __init__(self, prim):
            self.prim = prim

        def CreateCollisionEnabledAttr(self, value):
            collision_enabled[self.prim.path] = value

        @staticmethod
        def Apply(prim):
            collision_applications.append(prim.path)

    class FakePhysxCollisionAPI:
        def __init__(self, prim):
            self.prim = prim

        @classmethod
        def Apply(cls, prim):
            return cls(prim)

        def CreateRestOffsetAttr(self, value):
            contact_offsets[(self.prim.path, "rest")] = value

        def CreateContactOffsetAttr(self, value):
            contact_offsets[(self.prim.path, "contact")] = value

    class FakeContactView:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.initialized = False
            contact_views.append(self)

        def initialize(self):
            self.initialized = True

    class Binding:
        def __init__(self, prim):
            self.prim = prim

        def Bind(self, material, **kwargs):
            material_bindings[self.prim.path] = (material, kwargs)

    material = object()
    stage = SimpleNamespace(GetPrimAtPath=lambda path: prims.get(path))
    prims = {
        "/World/pick_arm/gripper": FakePrim("/World/pick_arm/gripper", stage),
        "/World/pick_arm/gripper/uflite_gripper_link": FakePrim(
            "/World/pick_arm/gripper/uflite_gripper_link"
        ),
        "/World/pick_arm/gripper/uflite_finger1/visuals": FakePrim(
            "/World/pick_arm/gripper/uflite_finger1/visuals"
        ),
        "/World/pick_arm/gripper/uflite_finger1/collisions": FakePrim(
            "/World/pick_arm/gripper/uflite_finger1/collisions"
        ),
        "/World/pick_arm/gripper/uflite_finger2/collisions": FakePrim(
            "/World/pick_arm/gripper/uflite_finger2/collisions"
        ),
        "/World/pick_arm/gripper/uflite_finger2/visuals": FakePrim(
            "/World/pick_arm/gripper/uflite_finger2/visuals"
        ),
        "/World/pick_arm/gripper/joints/finger_joint2": FakePrim(
            "/World/pick_arm/gripper/joints/finger_joint2"
        ),
    }
    manager._prop_specs = {"pick_block": {}}
    manager._shared_bases = []
    manager._handles = {"pick_arm": ({}, arm)}
    manager.cfg = SimpleNamespace(physics_dt=0.02)
    manager._isaac = SimpleNamespace(
        get_prim_at_path=lambda path: prims.get(path),
        PhysicsMaterial=lambda **kwargs: SimpleNamespace(material=material),
        SingleXFormPrim=lambda path: SimpleNamespace(path=path),
        RigidContactView=FakeContactView,
    )
    manager.world = SimpleNamespace(
        reset=lambda: initialization_events.append(("reset",))
    )
    monkeypatch.setitem(
        sys.modules,
        "pxr",
        SimpleNamespace(
            PhysxSchema=SimpleNamespace(PhysxCollisionAPI=FakePhysxCollisionAPI),
            Gf=SimpleNamespace(Vec3d=lambda *values: values),
            UsdGeom=SimpleNamespace(
                Cube=SimpleNamespace(Define=lambda stage, path: Proxy(path)),
                Tokens=SimpleNamespace(invisible="invisible"),
                XformOp=SimpleNamespace(
                    TypeRotateZ="rotate_z", TypeTranslate="translate", TypeScale="scale"
                ),
                Xformable=FakeXformable,
            ),
            UsdPhysics=SimpleNamespace(CollisionAPI=FakeCollisionAPI),
            UsdShade=SimpleNamespace(
                MaterialBindingAPI=SimpleNamespace(Apply=lambda prim: Binding(prim)),
                Tokens=SimpleNamespace(strongerThanDescendants="stronger"),
            ),
        ),
    )

    def fake_handle(*args, **kwargs):
        created["args"] = args
        created["kwargs"] = kwargs
        return created

    monkeypatch.setattr(sim_manager, "IsaacGripperHandle", fake_handle)
    result = manager._create_integrated_gripper_isaac(
        "pick-gripper",
        {"jaw_layout": jaw_layout},
        arm,
        sim_manager.KNOWN_ASSETS["lite6_gripper"],
    )

    assert result is created
    assert created["args"][3:5] == pytest.approx((0.0089, 0.0))
    assert initialization_events == [("reset",), ("refresh",)]
    assert created["kwargs"] == {
        "position_unit": "m",
        "minimum_grasp_closure": 0.05,
        "binary": True,
        "coupled_drive_joints": ("finger_joint2",),
        "drive_stiffness": 300.0,
        "drive_damping": 5.0,
        "contact_view": contact_views[0],
        "contact_dt": 0.02,
    }
    assert contact_views[0].initialized is True
    assert contact_views[0].kwargs["prim_paths_expr"] == [
        "/World/pick_arm/gripper/uflite_finger1/viam_collision/outer_tip",
        "/World/pick_arm/gripper/uflite_finger2/viam_collision/outer_tip",
    ]
    assert contact_views[0].kwargs["filter_paths_expr"] == [
        ["/World/pick_block"],
        ["/World/pick_block"],
    ]
    assert mimic_attributes == {
        (
            "/World/pick_arm/gripper/joints/finger_joint2",
            "physxMimicJoint:rotY:naturalFrequency",
        ): 1000.0,
        (
            "/World/pick_arm/gripper/joints/finger_joint2",
            "physxMimicJoint:rotY:dampingRatio",
        ): 1.0,
    }
    expected_geometry = {}
    expected_visual_translations = {}
    for finger_index, (natural_y_sign, y_sign) in enumerate(
        zip((1.0, -1.0), tip_signs), start=1
    ):
        prefix = f"/World/pick_arm/gripper/uflite_finger{finger_index}"
        mount_offset_y = -y_sign * 0.015600001 if y_sign != natural_y_sign else 0.0
        expected_visual_translations[f"{prefix}/visuals"] = (
            0.0,
            mount_offset_y,
            0.0,
        )
        expected_geometry[f"{prefix}/viam_collision/base"] = {
            "translate": (
                0.0,
                mount_offset_y + y_sign * 0.0078000005,
                0.0034,
            ),
            "scale": (0.010000002, 0.0078000005, 0.0034),
        }
        expected_geometry[f"{prefix}/viam_collision/outer_tip"] = {
            "translate": (
                0.0,
                mount_offset_y + y_sign * 0.0134000005,
                0.012050001,
            ),
            "scale": (0.010000002, 0.0022000005, 0.014750002),
        }
    assert visual_rotations == {
        "/World/pick_arm/gripper/uflite_finger1/visuals": (
            0.0 if tip_signs[0] == 1.0 else 180.0
        ),
        "/World/pick_arm/gripper/uflite_finger2/visuals": (
            0.0 if tip_signs[1] == -1.0 else 180.0
        ),
    }
    assert visual_translations == expected_visual_translations
    assert set(cubes) == set(expected_geometry)
    for path, expected in expected_geometry.items():
        assert cubes[path]["translate"] == expected["translate"]
        assert cubes[path]["scale"] == expected["scale"]
        assert cubes[path]["size"] == 1.0
        assert cubes[path]["visibility"] == "invisible"
    assert collision_applications == list(expected_geometry)
    assert set(material_bindings) == set(expected_geometry)
    for bound_material, binding_options in material_bindings.values():
        assert bound_material is material
        assert binding_options == {
            "bindingStrength": "stronger",
            "materialPurpose": "physics",
        }
    assert collision_enabled == {
        "/World/pick_arm/gripper/uflite_finger1/collisions": False,
        "/World/pick_arm/gripper/uflite_finger2/collisions": False,
    }
    for path in expected_geometry:
        assert contact_offsets[(path, "rest")] == 0.0
        assert contact_offsets[(path, "contact")] == 0.001
    # Reconfigure can rebuild the resource against the same stage. Existing
    # xform ops must be reused rather than authored a second time.
    manager._create_integrated_gripper_isaac(
        "pick-gripper",
        {"jaw_layout": jaw_layout},
        arm,
        sim_manager.KNOWN_ASSETS["lite6_gripper"],
    )


def test_handle_is_cached_and_arm_keeps_six_joint_contract(manager):
    arm = _arm()
    first = manager.create_gripper(
        "pick-gripper", {"arm": "pick-arm", "asset": "robotiq_2f_85"}
    )
    second = manager.create_gripper(
        "pick-gripper", {"arm": "pick-arm", "asset": "robotiq_2f_85"}
    )

    assert isinstance(first, MockGripperHandle)
    assert second is first
    assert len(asyncio.run(arm.get_joint_positions()).values) == 6


def test_open_grab_release_and_drive_joint_input(manager):
    _arm()
    gripper = _gripper({"mock_object_width_m": 0.04})

    async def scenario():
        await gripper.open()
        assert await gripper.get_current_inputs() == pytest.approx([0.0])
        assert await gripper.grab() is True
        holding = await gripper.is_holding_something()
        assert holding.is_holding_something is True
        assert 0.0 < holding.meta["input"] < 1.0

        await gripper.open()
        assert (await gripper.is_holding_something()).is_holding_something is False
        # inputs are the model's drive joint, in radians: closed_deg is 10 here
        await gripper.go_to_inputs([math.radians(5)])
        assert await gripper.get_current_inputs() == pytest.approx([math.radians(5)], abs=1e-3)

    asyncio.run(scenario())


def test_lite6_gripper_uses_nonblocking_binary_commands(manager):
    _arm("lite6")
    gripper = _gripper({"asset": "lite6_gripper", "mock_object_width_m": 0.01})

    async def scenario():
        await gripper.open()
        await gripper._wait_stopped()
        # inputs are finger_joint1's travel in mm: 8.9 open, 0 closed
        assert await gripper.get_current_inputs() == pytest.approx([8.9])
        assert await gripper.grab() is True
        assert await gripper.is_moving()
        await gripper._wait_stopped()
        status = await gripper.is_holding_something()
        assert status.is_holding_something is True
        assert 0.0 < status.meta["input"] < 1.0
        assert status.meta["open_m"] > status.meta["closed_m"]
        (held_mm,) = await gripper.get_current_inputs()
        assert 0.0 < held_mm < 8.9
        with pytest.raises(Exception) as error:
            await gripper.go_to_inputs([9.5])
        assert error.value.grpc_code == Status.INVALID_ARGUMENT

    asyncio.run(scenario())


def test_lite6_gripper_keeps_closing_when_sent_a_reading_taken_mid_close(manager):
    _arm("lite6")
    gripper = _gripper({"asset": "lite6_gripper", "mock_object_width_m": 0.01})

    async def scenario():
        await gripper.open()
        await gripper._wait_stopped()
        await gripper.grab()
        (mid_close_mm,) = await gripper.get_current_inputs()

        await gripper.go_to_inputs([mid_close_mm])

        await gripper._wait_stopped()
        (held_mm,) = await gripper.get_current_inputs()
        assert held_mm < mid_close_mm, "the jaw reopened to the stale reading"
        assert (await gripper.is_holding_something()).is_holding_something is True

    asyncio.run(scenario())


@pytest.mark.parametrize("command", ("grab", "open"))
def test_lite6_gripper_keeps_its_command_when_sent_a_reading_taken_before_the_jaw_moved(manager, monkeypatch, command):
    _arm("lite6")
    gripper = _gripper({"asset": "lite6_gripper"})

    async def scenario():
        await (gripper.open() if command == "grab" else gripper.grab())
        await gripper._wait_stopped()
        handle = gripper._h()
        still = handle.get_jaw()
        await getattr(gripper, command)()
        with monkeypatch.context() as patch:
            patch.setattr(handle, "get_jaw", lambda: still)  # not a step has run since the command
            reading = await gripper.get_current_inputs()
        assert reading == pytest.approx([still * 1000], abs=0.02)

        await gripper.go_to_inputs(reading)

        await gripper._wait_stopped()
        (end_mm,) = await gripper.get_current_inputs()
        assert end_mm == pytest.approx(0.0 if command == "grab" else 8.9)

    asyncio.run(scenario())


def test_lite6_gripper_still_opens_on_the_open_input_while_holding(manager):
    _arm("lite6")
    gripper = _gripper({"asset": "lite6_gripper", "mock_object_width_m": 0.01})

    async def scenario():
        await gripper.grab()
        await gripper._wait_stopped()
        await gripper.go_to_inputs([8.9])
        await gripper._wait_stopped()
        assert await gripper.get_current_inputs() == pytest.approx([8.9])

    asyncio.run(scenario())


@pytest.mark.parametrize(("asset", "arm"), [("robotiq_2f_85", "ur5e"), ("g2", "uf850_g2")])
def test_holding_hand_keeps_its_grip_when_sent_its_own_reading(manager, asset, arm):
    _arm(arm)
    attrs = {"world": "sim-world", "arm": "pick-arm", "asset": asset, "mock_object_width_m": 0.04}
    gripper = IsaacGripper.new(_config("pick-gripper", attrs), {})

    async def scenario():
        assert await gripper.grab() is True
        reading = await gripper.get_current_inputs()

        await gripper.go_to_inputs(reading)

        assert (await gripper.is_holding_something()).is_holding_something is True
        assert gripper._active_grip is True
        # a real move still lets go
        open_rad, _closed_rad = gripper._h().jaw_limits()
        await gripper.go_to_inputs([(reading[0] + open_rad) / 2])
        assert (await gripper.is_holding_something()).is_holding_something is False

    asyncio.run(scenario())


def test_lite6_gripper_holding_a_block_accepts_its_own_position(manager):
    _arm("lite6")
    gripper = _gripper({"asset": "lite6_gripper", "mock_object_width_m": 0.01})

    async def scenario():
        await gripper.grab()
        await gripper._wait_stopped()
        (held_mm,) = await gripper.get_current_inputs()

        await gripper.go_to_inputs([held_mm])

        assert await gripper.get_current_inputs() == pytest.approx([held_mm])
        assert (await gripper.is_holding_something()).is_holding_something is True

    asyncio.run(scenario())


def test_lite6_gripper_reports_command_success_before_failed_grasp(manager):
    _arm("lite6")
    gripper = _gripper({"asset": "lite6_gripper", "mock_object_width_m": 0.02})

    async def scenario():
        assert await gripper.grab() is True
        await gripper._wait_stopped()
        status = await gripper.is_holding_something()
        assert status.is_holding_something is False
        assert status.meta["firm_grasp"] is False

    asyncio.run(scenario())


def test_sensorless_holding_tracks_active_grip_commands(manager):
    _arm("lite6")
    gripper = _gripper({"asset": "lite6_gripper", "sensorless": True})

    async def scenario():
        assert (await gripper.is_holding_something()).is_holding_something is False

        assert await gripper.grab() is True
        status = await gripper.is_holding_something()
        assert status.is_holding_something is True
        assert status.meta["firm_grasp"] is False

        await gripper.stop()
        assert (await gripper.is_holding_something()).is_holding_something is False

        await gripper.go_to_inputs([0.0])  # finger_joint1 at 0 mm: closed
        assert (await gripper.is_holding_something()).is_holding_something is True

        await gripper.open()
        assert (await gripper.is_holding_something()).is_holding_something is False

        await gripper.do_command({"command": "set_input", "value": 1.0})
        assert (await gripper.is_holding_something()).is_holding_something is True

        await gripper.do_command({"command": "set_input", "value": 0.0})
        assert (await gripper.is_holding_something()).is_holding_something is False

    asyncio.run(scenario())


def test_sensorless_status_exposes_raw_firm_grasp_independently():
    class Handle:
        @staticmethod
        def jaw_limits():
            return 0.0, 1.0

        @staticmethod
        def get_jaw():
            return 0.5

        @staticmethod
        def jaw_unit():
            return "m"

        @staticmethod
        def is_holding():
            return True

    gripper = IsaacGripper("pick-gripper")
    gripper._handle = Handle()
    gripper._sensorless = True
    gripper._active_grip = False

    status = asyncio.run(gripper.is_holding_something())

    assert status.is_holding_something is False
    assert status.meta["firm_grasp"] is True


def _fake_effort_handle(view, position=(0.6,)):
    class FakeArticulation:
        @staticmethod
        def get_joint_positions(*, joint_indices):
            return list(position)

        @staticmethod
        def apply_action(action):
            pass

    class FakeSim:
        mock = True
        _mock_sim_time_s = 0.0
        _isaac = SimpleNamespace(
            ArticulationAction=lambda **kwargs: SimpleNamespace(**kwargs)
        )

        @staticmethod
        def run(callback):
            return callback()

    handle = object.__new__(IsaacGripperHandle)
    handle._art = FakeArticulation()
    handle._sim = FakeSim()
    handle._measure_indices = [0]
    handle._drive_indices = [0]
    handle._last_contact_forces = (0.0, 0.0)
    handle._max_contact_forces = (0.0, 0.0)
    handle._contact_forces_error = None
    handle._target = 1.0
    handle._open = 0.0
    handle._closed = 1.0
    handle._holding_tolerance = 0.01
    handle._minimum_grasp_closure = 0.05
    handle._contact_view = view
    handle._contact_dt = 0.02
    handle._best_gap = 1.0
    handle._progress_epsilon = 0.001
    handle._has_progressed = False
    handle._last_progress_sim_time = 0.0
    handle._held_latch = False
    handle._effort_closing = True
    return handle


class _RaisingView:
    @staticmethod
    def get_contact_force_matrix(*, dt):
        raise RuntimeError("Failed to get contact force matrix from backend")


def test_contact_force_read_failure_degrades_instead_of_raising():
    handle = _fake_effort_handle(_RaisingView())

    assert handle._contact_forces() == (0.0, 0.0)
    assert "contact force matrix" in handle._contact_forces_error
    _gap, stalled = handle._gap_and_stall()
    assert stalled is False
    assert handle.is_moving() is True
    assert handle.is_holding() is False
    handle._on_physics_step(0.02)  # would raise before the fix, via _gap_and_stall
    summary = handle.contact_force_summary()
    assert "contact force matrix" in summary["contact_forces_error"]
    assert summary["contact_force_n"] == [0.0, 0.0]


def test_contact_force_error_clears_and_last_known_forces_survive():
    force_matrix = np.array([[[0.3, 0.0, 0.0]], [[0.0, 0.0, 0.0]]])
    fail = [False]

    class View:
        @staticmethod
        def get_contact_force_matrix(*, dt):
            if fail[0]:
                raise RuntimeError("backend")
            return force_matrix

    handle = _fake_effort_handle(View())
    assert handle._contact_forces() == pytest.approx((0.3, 0.0))
    fail[0] = True
    assert handle._contact_forces() == pytest.approx((0.3, 0.0))
    assert handle._contact_forces_error == "backend"
    fail[0] = False
    handle._contact_forces()
    assert handle._contact_forces_error is None
    assert "contact_forces_error" not in handle.contact_force_summary()


def test_contact_force_shape_error_still_raises():
    class View:
        @staticmethod
        def get_contact_force_matrix(*, dt):
            return np.zeros((3, 1, 3))

    handle = _fake_effort_handle(View())
    with pytest.raises(RuntimeError, match="expected two finger contact sensors"):
        handle._contact_forces()


def test_sensorless_status_reports_contact_force_error_in_meta():
    handle = _fake_effort_handle(_RaisingView())
    gripper = IsaacGripper("pick-gripper")
    gripper._handle = handle
    gripper._sensorless = True
    gripper._active_grip = True
    handle.get_jaw = lambda: 0.5
    handle.jaw_limits = lambda: (0.0, 1.0)
    handle.jaw_unit = lambda: "m"

    status = asyncio.run(gripper.is_holding_something())

    assert status.is_holding_something is True
    assert "contact force matrix" in status.meta["contact_forces_error"]
    assert status.meta["firm_grasp"] is False


def test_lite6_without_sensorless_logs_warning(manager, caplog):
    _arm("lite6")
    _gripper({"asset": "lite6_gripper"})
    assert "lite6_gripper is normally sensorless" in caplog.text


def test_empty_closure_does_not_report_holding(manager):
    _arm()
    gripper = _gripper()
    assert asyncio.run(gripper.grab()) is False


def test_grab_timeout_reports_contact_force_stats():
    class Handle:
        @staticmethod
        def close():
            pass

        @staticmethod
        def is_moving():
            return True

        @staticmethod
        def contact_force_summary():
            return {
                "contact_force_n": [0.31, 0.04],
                "max_contact_force_n": [0.72, 0.09],
            }

    gripper = IsaacGripper("pick-gripper")
    gripper._handle = Handle()
    gripper._timeout = 0.0

    with pytest.raises(TimeoutError) as exc:
        asyncio.run(gripper.grab())

    message = str(exc.value)
    assert "contact_force_n" in message
    assert "[0.31, 0.04]" in message
    assert "max_contact_force_n" in message
    assert "[0.72, 0.09]" in message


def test_invalid_inputs_are_rpc_errors(manager):
    _arm()
    gripper = _gripper()

    async def scenario():
        with pytest.raises(Exception) as length_error:
            await gripper.go_to_inputs([])
        assert length_error.value.grpc_code == Status.INVALID_ARGUMENT
        with pytest.raises(Exception) as range_error:
            await gripper.go_to_inputs([1.1])
        assert range_error.value.grpc_code == Status.INVALID_ARGUMENT

    asyncio.run(scenario())


def test_set_input_command_latches_without_waiting(manager, monkeypatch):
    _arm()
    gripper = _gripper()

    async def must_not_wait(*args, **kwargs):
        raise AssertionError("immediate command waited for settlement")

    monkeypatch.setattr(gripper, "_wait_stopped", must_not_wait)

    async def scenario():
        result = await gripper.do_command({"command": "set_input", "value": 0.4})
        assert result == {"accepted": True}
        assert await gripper.is_moving()
        await gripper.stop()
        with pytest.raises(ValueError, match=r"\[0, 1\]"):
            await gripper.do_command({"command": "set_input", "value": float("nan")})

    asyncio.run(scenario())


def test_percent_open_is_the_inverse_of_the_input(manager):
    _arm()
    gripper = _gripper()

    async def scenario():
        assert (await gripper.get_properties()).percent_open_supported is True
        await gripper.set_percent_open(0.25)
        assert await gripper.is_moving() is False
        assert await gripper.get_current_inputs() == pytest.approx(
            [0.75 * math.radians(10)], abs=1e-3
        )
        assert await gripper.get_percent_open() == pytest.approx(0.25, abs=1e-3)
        await gripper.set_percent_open(1.0)
        assert await gripper.get_percent_open() == pytest.approx(1.0)
        for bad in (-0.1, 1.1, float("nan")):
            with pytest.raises(Exception) as error:
                await gripper.set_percent_open(bad)
            assert error.value.grpc_code == Status.INVALID_ARGUMENT

    asyncio.run(scenario())


def test_a_new_percent_open_or_stop_ends_the_one_in_flight(manager):
    _arm()
    gripper = _gripper()

    async def scenario():
        first = asyncio.ensure_future(gripper.set_percent_open(0.0))
        await asyncio.sleep(0.05)
        assert await gripper.is_moving()
        second = asyncio.ensure_future(gripper.set_percent_open(1.0))
        await asyncio.wait_for(first, 0.1)  # replaced: returns at once, no error
        assert not second.done()
        assert await gripper.is_moving()
        await second
        assert await gripper.is_moving() is False
        assert await gripper.get_percent_open() == pytest.approx(1.0)

        third = asyncio.ensure_future(gripper.set_percent_open(0.0))
        await asyncio.sleep(0.05)
        await gripper.stop()
        await asyncio.wait_for(third, 0.1)
        assert await gripper.is_moving() is False
        assert 0.0 < await gripper.get_percent_open() < 1.0

    asyncio.run(scenario())


def test_set_input_command_warns_once_that_it_is_deprecated(manager, caplog):
    _arm()
    gripper = _gripper()

    async def scenario():
        for value in (0.4, 0.0):
            assert await gripper.do_command({"command": "set_input", "value": value}) == {
                "accepted": True
            }

    asyncio.run(scenario())
    warnings = [r for r in caplog.records if "deprecated" in r.getMessage()]
    assert len(warnings) == 1
    assert "SetPercentOpen" in warnings[0].getMessage()


@pytest.mark.parametrize("asset", ("lite6_gripper", "suction"))
def test_binary_grippers_do_not_support_percent_open(manager, asset):
    _arm("lite6" if asset == "lite6_gripper" else "ur20")
    gripper = _gripper({"asset": asset})

    async def scenario():
        assert (await gripper.get_properties()).percent_open_supported is False
        for call in (gripper.set_percent_open(0.5), gripper.get_percent_open()):
            with pytest.raises(Exception) as error:
                await call
            assert error.value.grpc_code == Status.UNIMPLEMENTED

    asyncio.run(scenario())


def test_isaac_gripper_requires_no_progress_before_stall():
    position = [0.0]

    class FakeArticulation:
        @staticmethod
        def get_joint_positions(*, joint_indices):
            assert joint_indices == [0]
            return position

    class FakeSim:
        mock = True
        _mock_sim_time_s = 0.0

    handle = object.__new__(IsaacGripperHandle)
    handle._art = FakeArticulation()
    handle._sim = FakeSim()
    handle._index = 0
    handle._drive_indices = [0]
    handle._measure_indices = [0]
    handle._target = 1.0
    handle._open = 0.0
    handle._closed = 1.0
    handle._holding_tolerance = 0.01
    handle._progress_epsilon = 0.001
    handle._best_gap = 1.0
    handle._minimum_grasp_closure = 0.0
    handle._has_progressed = False
    handle._last_progress_sim_time = 0.0
    handle._held_latch = False

    handle._sim._mock_sim_time_s = 0.30
    _gap, stalled = handle._gap_and_stall()
    assert stalled is False

    position[0] = 0.2
    _gap, stalled = handle._gap_and_stall()
    assert stalled is False
    assert handle._has_progressed is True

    handle._sim._mock_sim_time_s = 0.54
    _gap, stalled = handle._gap_and_stall()
    assert stalled is False
    handle._sim._mock_sim_time_s = 0.56
    _gap, stalled = handle._gap_and_stall()
    assert stalled is True


def test_isaac_gripper_closes_with_continuous_effort():
    position = [0.6]
    force_matrix = np.array([[[0.3, 0.0, 0.0]], [[0.0, 0.0, 0.0]]])
    actions = []
    gains = [np.array([600.0]), np.array([7.0])]

    class FakeController:
        @staticmethod
        def get_gains():
            return tuple(value.copy() for value in gains)

        @staticmethod
        def set_gains(*, kps, kds):
            gains[:] = [kps, kds]

    class FakeArticulation:
        @staticmethod
        def get_joint_positions(*, joint_indices):
            return position

        @staticmethod
        def get_articulation_controller():
            return FakeController()

        @staticmethod
        def apply_action(action):
            actions.append(action)

    class FakeContactView:
        @staticmethod
        def get_contact_force_matrix(*, dt):
            assert dt == pytest.approx(0.02)
            return force_matrix

    class FakeSim:
        mock = True
        _mock_sim_time_s = 0.0
        _isaac = SimpleNamespace(
            ArticulationAction=lambda **kwargs: SimpleNamespace(**kwargs)
        )

        @staticmethod
        def run(callback):
            return callback()

    handle = object.__new__(IsaacGripperHandle)
    handle._art = FakeArticulation()
    handle._sim = FakeSim()
    handle._drive_indices = [0]
    handle._last_contact_forces = (0.0, 0.0)
    handle._max_contact_forces = (0.0, 0.0)
    handle._measure_indices = [0]
    handle._target = 1.0
    handle._open = 0.0
    handle._closed = 1.0
    handle._holding_tolerance = 0.01
    handle._minimum_grasp_closure = 0.05
    handle._drive_stiffness = 600.0
    handle._drive_damping = 7.0
    handle._contact_view = FakeContactView()
    handle._contact_dt = 0.02
    handle._best_gap = 1.0
    handle._progress_epsilon = 0.001
    handle._has_progressed = True
    handle._last_progress_sim_time = 0.0
    handle._held_latch = False
    handle._effort_closing = False

    handle.close()
    assert handle._effort_closing is True
    assert handle._held_latch is False
    assert gains[0] == pytest.approx([0.0])
    assert gains[1] == pytest.approx([0.0])
    assert not hasattr(actions[-1], "joint_positions")
    assert actions[-1].joint_efforts == pytest.approx([2.0])

    summary = handle.contact_force_summary()
    assert summary == {
        "contact_force_n": pytest.approx([0.3, 0.0]),
        "max_contact_force_n": pytest.approx([0.3, 0.0]),
    }
    handle._on_physics_step(0.02)
    assert handle._held_latch is False

    force_matrix[1, 0, 0] = 0.3
    handle._sim._mock_sim_time_s = 0.01
    handle._on_physics_step(0.02)
    assert handle._held_latch is True
    assert handle.is_holding() is True
    assert actions[-1].joint_efforts == pytest.approx([2.0])
    assert handle.contact_force_summary() == {
        "contact_force_n": pytest.approx([0.3, 0.3]),
        "max_contact_force_n": pytest.approx([0.3, 0.3]),
    }

    handle.set_jaw(0.0)
    assert handle._effort_closing is False
    assert gains[0] == pytest.approx([600.0])
    assert gains[1] == pytest.approx([7.0])
    assert actions[-1].joint_positions == pytest.approx([0.0])
    assert actions[-1].joint_efforts == pytest.approx([0.0])


def _link(model, link_id):
    return next(link for link in model.links if link.id == link_id)


def _hand_asset(asset: str) -> IsaacGripper:
    """A known gripper with its own open and closed positions."""
    attrs = {"world": "sim-world", "arm": "pick-arm", "asset": asset, "grab_timeout_sec": 1}
    return IsaacGripper.new(_config("pick-gripper", attrs), {})


@pytest.mark.parametrize("jaw_layout", tuple(sim_manager.LITE6_JAW_LAYOUTS))
def test_lite6_jaw_layout_preserves_tcp_and_planning_model(manager, jaw_layout):
    _arm("lite6")
    gripper = _gripper({"asset": "lite6_gripper", "jaw_layout": jaw_layout})

    async def scenario():
        model = await gripper.get_kinematic_model()
        # the hand hangs 83.6 mm behind the component frame, which is its TCP
        assert _link(model, "lite6_gripper_tcp_mount").pose.translation.z == pytest.approx(-83.6)
        assert list(model.output_frames) == ["lite6_gripper_tcp"]

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("asset", "arm", "tcp_mm", "drive", "links"),
    [
        ("robotiq_2f_85", "ur20", 134.0, "robotiq_85_left_knuckle_joint", 9),
        ("lite6_gripper", "lite6", 83.6, "finger_joint1", 3),
        ("g2", "uf850_g2", 172.0, "drive_joint", 7),
    ],
)
def test_known_hand_serves_its_kinematic_model_and_link_models(manager, asset, arm, tcp_mm, drive, links):
    from viam.errors import MethodNotImplementedError

    from isaac_module.kinematic_models import driven_joints

    _arm(arm)
    gripper = _hand_asset(asset)

    async def scenario():
        model = await gripper.get_kinematic_model()
        assert _link(model, f"{asset}_tcp_mount").pose.translation.z == pytest.approx(-tcp_mm)
        assert [joint.id for joint in driven_joints(model)] == [drive]
        models = await gripper.get_3d_models()
        assert len(models) == links
        assert set(models) <= {link.id for link in model.links}
        assert all(mesh.content_type == "model/gltf-binary" for mesh in models.values())
        assert all(mesh.mesh.startswith(b"glTF") for mesh in models.values())
        # every link with a model has the collision geometry a viewer hangs it on
        assert all(_link(model, link).collision for link in models)
        # viam-server poses the model's geometry and writes the file for an old client
        for served_by_the_model in (gripper.get_geometries, gripper.get_kinematics):
            with pytest.raises(MethodNotImplementedError):
                await served_by_the_model()

    asyncio.run(scenario())


def test_robotiq_model_opens_along_y_as_the_simulated_hand_does():
    from isaac_module.kinematic_models import bundled

    model = bundled(sim_manager.KNOWN_ASSETS["robotiq_2f_85"]["kinematic_model"])
    # the description's knuckles sit at x = +/-30.6 mm of a hand turned a quarter turn at its mount
    for side in ("left", "right"):
        origin = _link(model, f"robotiq_85_{side}_knuckle_joint_origin").pose.translation
        assert abs(origin.x) == pytest.approx(30.6, abs=0.1) and origin.y == pytest.approx(0.0)
    assert abs(_link(model, "robotiq_2f_85_tcp_mount").pose.euler_angles.yaw) == pytest.approx(90.0)


def test_known_hand_inputs_stay_within_its_drive_joint_limits(manager):
    from isaac_module.kinematic_models import driven_joints, input_limits

    _arm("uf850_g2")
    gripper = _hand_asset("g2")

    async def scenario():
        (drive,) = driven_joints(await gripper.get_kinematic_model())
        lower, upper = input_limits(drive)
        open_rad, closed_rad = gripper._h().jaw_limits()
        assert lower <= min(open_rad, closed_rad) and max(open_rad, closed_rad) <= upper
        await gripper.go_to_inputs([closed_rad])
        assert await gripper.get_current_inputs() == pytest.approx([closed_rad], abs=1e-3)
        assert await gripper.get_percent_open() == pytest.approx(0.0, abs=1e-3)
        await gripper.set_percent_open(1.0)
        assert await gripper.get_current_inputs() == pytest.approx([open_rad], abs=1e-3)
        with pytest.raises(Exception) as error:
            await gripper.go_to_inputs([upper + 0.1])
        assert error.value.grpc_code == Status.INVALID_ARGUMENT

    asyncio.run(scenario())


def test_suction_cup_still_serves_its_box(manager):
    _arm()
    gripper = _hand_asset("suction")

    async def scenario():
        _format, data = await gripper.get_kinematics()
        sva = json.loads(data)
        assert sva["joints"] == []
        assert len(await gripper.get_geometries()) == 1
        assert await gripper.get_3d_models() == {}

    asyncio.run(scenario())


FRANKA_HAND = {
    "joint_names": ["panda_finger_joint1", "panda_finger_joint2"],
    "open_position": 0.04,
    "closed_position": 0.0,
}


def test_validate_joint_gripper_needs_positions_and_no_asset():
    base = {"world": "w", "arm": "a"}
    IsaacGripper.validate_config(_config("g", {**base, **FRANKA_HAND}))
    with pytest.raises(ValueError, match="open_position is required"):
        IsaacGripper.validate_config(
            _config("g", {**base, "joint_names": ["panda_finger_joint1"], "closed_position": 0})
        )
    with pytest.raises(ValueError, match="asset or joint_names"):
        IsaacGripper.validate_config(
            _config("g", {**base, **FRANKA_HAND, "asset": "robotiq_2f_85"})
        )


def test_joint_gripper_grabs_without_a_preset(manager):
    _arm()
    gripper = _gripper({**FRANKA_HAND, "closed_deg": None, "mock_object_width_m": 0.05})

    async def scenario():
        await gripper.open()
        assert await gripper.grab() is True
        assert (await gripper.is_holding_something()).is_holding_something is True

    asyncio.run(scenario())


def test_independent_fingers_are_all_driven():
    class Controller:
        def __init__(self):
            self.kps, self.kds = np.full(9, 1e7), np.full(9, 1e5)

        def get_gains(self):
            return self.kps, self.kds

        def set_gains(self, kps, kds):
            self.kps, self.kds = np.asarray(kps), np.asarray(kds)

    controller = Controller()
    art = SimpleNamespace(
        dof_names=[f"panda_joint{i}" for i in range(1, 8)]
        + ["panda_finger_joint1", "panda_finger_joint2"],
        get_articulation_controller=lambda: controller,
    )
    handle = IsaacGripperHandle(
        SimpleNamespace(),
        art,
        "panda_finger_joint1",
        0.04,
        0.0,
        0.001,
        position_unit="m",
        coupled_drive_joints=("panda_finger_joint2",),
        drive_coupled=True,
        drive_stiffness=2000.0,
        drive_damping=100.0,
    )
    assert handle._drive_indices == [7, 8]
    assert controller.kps[7:].tolist() == [2000.0, 2000.0]  # tamed, not the USD's 1e7
    assert controller.kps[:7].tolist() == [1e7] * 7  # arm joints untouched


def test_stop_keeps_a_settled_grip():
    # viam-server stops the gripper when the session that sent Grab ends
    state = {"q": 0.04, "t": 0.0}

    class Controller:
        def get_gains(self):
            return np.ones(2), np.ones(2)

        def set_gains(self, kps, kds):
            pass

    class World:
        current_time = property(lambda self: state["t"])

    art = SimpleNamespace(
        dof_names=["f1", "f2"],
        get_articulation_controller=Controller,
        get_joint_positions=lambda joint_indices: np.full(len(joint_indices), state["q"]),
        apply_action=lambda action: None,
    )
    sim = SimpleNamespace(
        run=lambda fn: fn(),
        mock=False,
        world=World(),
        _isaac=SimpleNamespace(ArticulationAction=lambda **kw: kw),
    )
    handle = IsaacGripperHandle(
        sim, art, "f1", 0.04, 0.0, 0.001, position_unit="m",
        coupled_drive_joints=("f2",), drive_coupled=True,
    )
    handle.close()
    for q in (0.03, 0.025, 0.025, 0.025, 0.025):  # closes onto a 50 mm cube, stalls
        state["q"], state["t"] = q, state["t"] + 0.1
        handle.is_moving()
    assert handle.is_holding()

    handle.stop()
    assert handle.is_holding()
    assert handle._target == 0.0  # still squeezing toward closed


def _hand(manager, monkeypatch, pieces):
    IsaacArm.new(
        _config("pick-arm", {"world": "sim-world", "joint_names": ["a1"], "mock_dof": 1}),
        {},
    )
    config = _config(
        "hand",
        {
            "world": "sim-world",
            "arm": "pick-arm",
            "joint_names": ["f1", "f2"],
            "open_position": 0.0,
            "closed_position": 1.0,
            "position_unit": "rad",
        },
    )
    config.frame.parent = "pick-arm"
    config.frame.translation.y = -250.0
    gripper = IsaacGripper.new(config, {})
    seen = []

    def collision_pieces(position, quat):
        seen.append((position, quat))
        return pieces

    monkeypatch.setattr(gripper._handle, "collision_pieces", collision_pieces, raising=False)
    return gripper, seen


def test_joint_name_gripper_serves_its_links_collision_meshes(manager, monkeypatch):
    triangle = (np.array([[0, 0, 0], [0.1, 0, 0], [0, 0.1, 0]], float), np.array([[0, 1, 2]]))
    gripper, seen = _hand(manager, monkeypatch, [("palm", *triangle)])
    geometries = asyncio.run(gripper.get_geometries())
    assert [g.label for g in geometries] == ["hand:palm"]
    assert geometries[0].mesh.content_type == "ply"
    assert b"element face 1" in geometries[0].mesh.mesh
    assert geometries[0].center.o_z == 1
    # measured from the gripper's Viam frame: the arm's end plus its frame offset
    assert seen[0][0] == pytest.approx((0.0, -0.25, 0.0))


def test_joint_name_gripper_leaves_its_shape_to_get_geometries(manager, monkeypatch):
    gripper, _ = _hand(manager, monkeypatch, [])
    with pytest.raises(NotImplementedError):
        asyncio.run(gripper.get_kinematics())


# --- suction -----------------------------------------------------------------

# the mock arm's end pose is (0.3, 0, 0.3) with identity orientation; rolling the
# cup 180 degrees points its +z (the tool axis) at the floor
SUCTION_DOWN = {"asset": "suction", "local_orientation_rpy_deg": [180, 0, 0]}


def _suction(manager, extra: dict | None = None, props: list | None = None):
    manager._register_props(
        props
        if props is not None
        else [{"name": "box", "size": 0.1, "position": [0.3, 0.0, 0.23], "mass": 0.5}]
    )
    _arm()
    return _gripper({**SUCTION_DOWN, **(extra or {})})


def test_suction_validates_attributes():
    base = {"world": "sim-world", "arm": "pick-arm", "asset": "suction"}
    IsaacGripper.validate_config(_config("g", base))
    for key, value in (
        ("cup_radius_m", 0),
        ("cup_height_m", -1),
        ("reach_m", -0.1),
        ("max_payload_kg", 0),
        ("local_position", [0, 0]),
    ):
        with pytest.raises(ValueError, match=key):
            IsaacGripper.validate_config(_config("g", {**base, key: value}))


def test_suction_grab_picks_a_prop_in_reach(manager):
    gripper = _suction(manager)

    async def scenario():
        assert (await gripper.is_holding_something()).is_holding_something is False
        assert await gripper.grab() is True
        status = await gripper.is_holding_something()
        assert status.is_holding_something is True
        assert status.meta["held_prop"] == "box"
        assert await gripper.get_current_inputs() == [1.0]
        assert await gripper.is_moving() is False

    asyncio.run(scenario())


def test_suction_grab_out_of_reach_returns_false(manager):
    gripper = _suction(
        manager, props=[{"name": "box", "size": 0.1, "position": [0.3, 0.0, 0.2]}]
    )

    async def scenario():
        assert await gripper.grab() is False  # 30 mm below the tip
        assert (await gripper.is_holding_something()).is_holding_something is False
        # beside the cup axis, though its surface is at the tip's height
        manager._register_props(
            [{"name": "box", "size": 0.1, "position": [0.5, 0.0, 0.23]}]
        )
        assert await gripper.grab() is False

    asyncio.run(scenario())


def test_suction_reach_attribute_extends_the_pick(manager):
    far = [{"name": "box", "size": 0.1, "position": [0.3, 0.0, 0.2]}]
    gripper = _suction(manager, {"reach_m": 0.04}, far)
    assert asyncio.run(gripper.grab()) is True


def test_suction_ignores_fixed_props_and_overweight_props(manager):
    gripper = _suction(
        manager,
        {"max_payload_kg": 1.0},
        [{"name": "box", "size": 0.1, "position": [0.3, 0.0, 0.23], "mass": 2.0}],
    )
    assert asyncio.run(gripper.grab()) is False
    manager._register_props(
        [{"name": "box", "size": 0.1, "position": [0.3, 0.0, 0.23], "fixed": True}]
    )
    assert asyncio.run(gripper.grab()) is False


def test_suction_open_and_stop_release(manager):
    gripper = _suction(manager)

    async def scenario():
        assert await gripper.grab() is True
        await gripper.open()
        assert (await gripper.is_holding_something()).is_holding_something is False
        assert await gripper.grab() is True
        await gripper.stop()
        assert (await gripper.is_holding_something()).is_holding_something is False
        await gripper.go_to_inputs([1.0])
        assert (await gripper.is_holding_something()).is_holding_something is True
        await gripper.go_to_inputs([0.0])
        assert (await gripper.is_holding_something()).is_holding_something is False

    asyncio.run(scenario())


def test_suction_world_reset_drops_the_attachment(manager):
    gripper = _suction(manager)
    assert asyncio.run(gripper.grab()) is True
    manager.reset()
    assert asyncio.run(gripper.is_holding_something()).is_holding_something is False


def test_suction_geometry_is_the_cup_behind_the_tip(manager):
    gripper = _suction(manager, {"cup_radius_m": 0.03, "cup_height_m": 0.04})
    geometry = asyncio.run(gripper.get_geometries())[0]
    assert geometry.box.dims_mm.x == pytest.approx(60.0)
    assert geometry.box.dims_mm.z == pytest.approx(40.0)
    assert geometry.center.z == pytest.approx(-20.0)


def test_suction_needs_a_rigid_body_prop(manager):
    usd = {"name": "box", "type": "usd", "usd_path": "x.usd", "position": [0.3, 0.0, 0.23]}
    collider = {"collider": {"type": "box", "size": [0.1, 0.1, 0.1]}}
    # a usd prop with no mass and no rigid_body flag is scenery
    gripper = _suction(manager, props=[{**usd, **collider}])
    assert asyncio.run(gripper.grab()) is False
    for flags, picked in (
        ({"rigid_body": True}, True),
        ({"mass": 0.5}, True),
        ({"rigid_body": True, "kinematic": True}, False),
    ):
        manager._register_props([{**usd, **collider, **flags}])
        assert asyncio.run(gripper.grab()) is picked
        asyncio.run(gripper.open())


def test_suction_matches_the_entry_surface_not_the_interior(manager):
    # a 1 m tote whose top face is 0.5 m above the tip: the tip is deep inside
    tote = [{"name": "tote", "size": 1.0, "position": [0.3, 0.0, 0.0]}]
    gripper = _suction(manager, props=tote)
    assert asyncio.run(gripper.grab()) is False
    # the tip 1 mm inside the top face still counts
    manager._register_props([{"name": "tote", "size": 1.0, "position": [0.3, 0.0, -0.219]}])
    assert asyncio.run(gripper.grab()) is True


def test_suction_nearest_entry_wins_with_a_stable_tie_break(manager):
    props = [
        {"name": "b", "size": 0.1, "position": [0.3, 0.0, 0.23]},
        {"name": "a", "size": 0.1, "position": [0.3, 0.0, 0.23]},
        {"name": "far", "size": 0.1, "position": [0.3, 0.0, 0.234]},
    ]
    gripper = _suction(manager, {"reach_m": 0.05}, props)
    status = asyncio.run(_grab_status(gripper))
    assert status.meta["held_prop"] == "a"


async def _grab_status(gripper):
    await gripper.grab()
    return await gripper.is_holding_something()


def test_suction_picks_a_rotated_prop(manager):
    half_turn = math.sqrt(0.5)
    rotated = [
        {
            "name": "box",
            "size": 0.1,
            "scale": [2.0, 1.0, 1.0],
            "position": [0.38, 0.0, 0.23],
            "orientation_wxyz": [half_turn, 0.0, 0.0, half_turn],  # 90 deg about z
        }
    ]
    # rotated, its 0.2 m side lies along y and its 0.1 m side along x: the cup
    # axis at x=0.3 is 80 mm from the centre, outside the 50 mm half width
    gripper = _suction(manager, props=rotated)
    assert asyncio.run(gripper.grab()) is False
    rotated[0]["position"] = [0.34, 0.0, 0.23]
    manager._register_props(rotated)
    assert asyncio.run(gripper.grab()) is True


def test_suction_reports_an_unknown_payload(manager):
    free = [{"name": "box", "size": 0.1, "position": [0.3, 0.0, 0.23]}]
    gripper = _suction(manager, {"max_payload_kg": 1.0}, free)

    async def scenario():
        assert await gripper.grab() is True
        meta = (await gripper.is_holding_something()).meta
        assert meta["payload_unknown"] is True
        assert "jaw_m" not in meta and "open_m" not in meta
        await gripper.open()
        manager._register_props([{**free[0], "mass": 0.5}])
        assert await gripper.grab() is True
        assert (await gripper.is_holding_something()).meta["payload_unknown"] is False

    asyncio.run(scenario())


def test_suction_teleporting_the_held_prop_releases_it(manager):
    gripper = _suction(manager)

    async def scenario():
        assert await gripper.grab() is True
        manager._set_prop_pose("box", (1.0, 1.0, 1.0), (1.0, 0.0, 0.0, 0.0))
        assert (await gripper.is_holding_something()).is_holding_something is False
        assert await gripper.get_current_inputs() == [0.0]

    asyncio.run(scenario())


def test_suction_sensorless_holding_follows_the_attachment(manager):
    gripper = _suction(manager, {"sensorless": True})

    async def scenario():
        assert await gripper.grab() is True
        manager.reset()  # drops the weld without telling the resource
        assert (await gripper.is_holding_something()).is_holding_something is False
        assert await gripper.get_current_inputs() == [0.0]

    asyncio.run(scenario())


def test_suction_reconfigure_applies_reach_and_refuses_a_new_cup(manager):
    gripper = _suction(manager, {"cup_radius_m": 0.03})
    far = [{"name": "box", "size": 0.1, "position": [0.3, 0.0, 0.2]}]
    manager._register_props(far)
    assert asyncio.run(gripper.grab()) is False
    gripper = _gripper({**SUCTION_DOWN, "cup_radius_m": 0.03, "reach_m": 0.04})
    assert asyncio.run(gripper.grab()) is True
    with pytest.raises(ValueError, match="restart to change: cup_radius_m"):
        _gripper({**SUCTION_DOWN, "cup_radius_m": 0.05})


def test_suction_policy_metadata_is_binary(manager):
    gripper = _suction(manager)
    assert gripper.policy_metadata()["gripper_mode"] == "binary"


def test_reset_reinitializes_gripper_contact_views():
    """world.reset() leaves a RigidContactView stale; each one is rebuilt."""
    from types import SimpleNamespace

    from isaac_module.sim_manager import SimManager

    calls = []

    class View:
        def __init__(self, fail=False):
            self.fail = fail

        def initialize(self):
            calls.append(self)
            if self.fail:
                raise RuntimeError("no physics view")

    good, bad = View(), View(fail=True)
    stub = SimpleNamespace(
        _handles={
            "g1": ({}, SimpleNamespace(_contact_view=good)),
            "g2": ({}, SimpleNamespace(_contact_view=bad)),
            "arm": ({}, SimpleNamespace()),
            "g3": ({}, SimpleNamespace(_contact_view=None)),
        }
    )
    SimManager._reinitialize_contact_views(stub)
    assert calls == [good, bad]


def test_isaac_suction_reads_poses_without_rewriting_xform_ops():
    """A fresh SingleXFormPrim resets the prim's xform ops by default. On the
    cup collider (and the welded link and prop) that is a stage edit while
    playing: PhysX drops and re-adds the shape and every tensor view goes
    stale ("Failed to get rigid body transforms" on the next prop read). The
    suction handle must read poses with reset_xform_properties=False."""
    calls = []

    class Xform:
        def __init__(self, path, **kwargs):
            calls.append((path, kwargs))

        def get_world_pose(self):
            return np.array([0.0, 0.0, 0.5]), np.array([1.0, 0.0, 0.0, 0.0])

    sim = SimpleNamespace(_isaac=SimpleNamespace(SingleXFormPrim=Xform))
    handle = sim_manager.IsaacSuctionGripperHandle.__new__(
        sim_manager.IsaacSuctionGripperHandle
    )
    handle._sim = sim
    handle._cup = "/World/arm/wrist_3_link/cup"
    handle._params = {"cup_height_m": 0.02}
    tip, _rotation = handle._tip_pose()
    assert tip == pytest.approx((0.0, 0.0, 0.52))
    assert calls == [("/World/arm/wrist_3_link/cup", {"reset_xform_properties": False})]


def _recording_xform(calls):
    class Xform:
        def __init__(self, path, **kwargs):
            calls.append((path, kwargs))

        def get_world_pose(self):
            return np.array([0.0, 0.0, 0.5]), np.array([1.0, 0.0, 0.0, 0.0])

    return Xform


def _fake_pxr(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setitem(
        sys.modules,
        "pxr",
        SimpleNamespace(Gf=MagicMock(), Sdf=MagicMock(), UsdPhysics=MagicMock()),
    )


def _weld_handle(calls):
    sim = SimpleNamespace(
        _isaac=SimpleNamespace(
            SingleXFormPrim=_recording_xform(calls),
            get_prim_at_path=lambda path: SimpleNamespace(
                GetStage=lambda: SimpleNamespace()
            ),
        ),
        _obstacle_pose=lambda prop, body: ((0.0, 0.0, 0.4), (1.0, 0.0, 0.0, 0.0)),
    )
    handle = sim_manager.IsaacSuctionGripperHandle.__new__(
        sim_manager.IsaacSuctionGripperHandle
    )
    handle._sim = sim
    handle._parent = "/World/arm/wrist_3_link"
    handle._joint_path = "/World/arm/wrist_3_link/suction_joint"
    return handle


def test_isaac_suction_weld_reads_link_without_rewriting_xform_ops(monkeypatch):
    _fake_pxr(monkeypatch)
    calls = []
    handle = _weld_handle(calls)
    handle._weld("box", "/World/box")
    assert calls == [
        ("/World/arm/wrist_3_link", {"reset_xform_properties": False}),
    ]


def test_isaac_suction_weld_reads_nested_body_without_rewriting_xform_ops(
    monkeypatch,
):
    _fake_pxr(monkeypatch)
    calls = []
    handle = _weld_handle(calls)
    handle._weld("box", "/World/box/body")
    assert calls == [
        ("/World/arm/wrist_3_link", {"reset_xform_properties": False}),
        ("/World/box/body", {"reset_xform_properties": False}),
    ]


def test_get_prop_pose_fallback_reads_without_rewriting_xform_ops():
    """get_prop_pose on a usd prop (not a scene object) must not reset its
    xform ops either: it is called while playing, e.g. to check a suction target."""
    calls = []
    stub = SimpleNamespace(
        mock=False,
        _require_booted=lambda: None,
        _prop_spec=lambda name: ("carton", {}),
        run=lambda fn: fn(),
        world=SimpleNamespace(scene=SimpleNamespace(get_object=lambda name: None)),
        _isaac=SimpleNamespace(SingleXFormPrim=_recording_xform(calls)),
    )
    pose = sim_manager.SimManager.get_prop_pose(stub, "carton")
    assert pose["position"] == pytest.approx([0.0, 0.0, 0.5])
    assert calls == [("/World/carton", {"reset_xform_properties": False})]


def test_set_prop_pose_fallback_writes_without_rewriting_xform_ops():
    """set_prop_pose on a usd prop (not a scene object) runs while playing;
    the write must not reset the prop's xform ops first."""
    calls, writes = [], []
    Xform = _recording_xform(calls)

    class WritingXform(Xform):
        def set_world_pose(self, position, orientation):
            writes.append((position, orientation))

    stub = SimpleNamespace(
        mock=False,
        _handles={},
        _bodies={},
        world=SimpleNamespace(scene=SimpleNamespace(get_object=lambda name: None)),
        _isaac=SimpleNamespace(SingleXFormPrim=WritingXform),
    )
    sim_manager.SimManager._set_prop_pose(stub, "carton", (0.1, 0.2, 0.3), (1.0, 0.0, 0.0, 0.0))
    assert calls == [("/World/carton", {"reset_xform_properties": False})]
    assert writes == [([0.1, 0.2, 0.3], [1.0, 0.0, 0.0, 0.0])]


def test_drive_gains_apply_live_and_other_changes_need_a_restart(manager):
    import threading

    manager._sim_thread_id = threading.get_ident()  # run() inline
    _arm()
    # a joint-name hand takes its gains from config (an asset uses its own)
    fingers = {
        "joint_names": ["finger_left", "finger_right"],
        "open_position": 0.05,
        "closed_position": 0.0,
    }
    gripper = _gripper({**fingers, "drive_stiffness": 2000.0})
    handle = gripper._handle
    seen = []
    handle.set_drive_gains = lambda stiffness, damping: seen.append((stiffness, damping))

    gripper = _gripper({**fingers, "drive_stiffness": 500.0, "drive_damping": 20.0})

    assert gripper._handle is handle
    assert seen == [(500.0, 20.0)]
    with pytest.raises(ValueError, match="restart to change: open_position"):
        _gripper({**fingers, "open_position": 0.04, "drive_stiffness": 500.0, "drive_damping": 20.0})


def test_preset_gripper_gains_are_not_reported_as_applied_live(manager):
    """A preset takes its gains from KNOWN_ASSETS, never from config, so a
    gains edit can't apply live: it needs the restart it always did."""
    import threading

    manager._sim_thread_id = threading.get_ident()
    _arm()
    _gripper({"drive_stiffness": 2000.0})
    with pytest.raises(ValueError, match="restart to change: drive_stiffness"):
        _gripper({"drive_stiffness": 500.0})
