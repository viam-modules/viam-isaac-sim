"""Arms can spawn at a configured joint pose instead of zero joints, which
can interpenetrate a neighboring arm or the floor."""

import math
import sys
from types import SimpleNamespace

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module import sim_manager
from isaac_module.models.arm import IsaacArm
from isaac_module.sim_manager import (
    KNOWN_ASSETS,
    UR_JOINT_NAMES,
    MockArmHandle,
    SimManager,
    _author_initial_joint_state,
)

HOME_DEG = [102.1, -158.65, -98.84, 77.35, 78.32, 90.47]


STAGE = SimpleNamespace(meters_per_unit=1.0)


class _Joint:
    def __init__(self, prim=None):
        self.prim = prim

    def GetLowerLimitAttr(self):
        return SimpleNamespace(Get=lambda: self.prim.limits[0])

    def GetUpperLimitAttr(self):
        return SimpleNamespace(Get=lambda: self.prim.limits[1])


class _RevoluteJoint(_Joint):
    pass


class _PrismaticJoint(_Joint):
    pass


class _Prim:
    def __init__(self, path, kind=None, children=(), limits=(None, None)):
        self.path = path
        self.kind = kind
        self.children = list(children)
        self.limits = limits  # USD units: degrees, or stage units for a slide

    def GetStage(self):
        return STAGE

    def GetName(self):
        return self.path.rsplit("/", 1)[-1]

    def GetPath(self):
        return self.path

    def IsA(self, cls):
        return self.kind is not None and issubclass(self.kind, cls)


@pytest.fixture
def authored(monkeypatch):
    """Fake pxr recording what each joint's drive and joint state receive."""
    values = {}
    monkeypatch.setattr(STAGE, "meters_per_unit", 1.0)

    def _recorder(prim, prefix):
        def create(attr):
            return lambda value: values.__setitem__(
                (prim.GetName(), f"{prefix}.{attr}"), value
            )

        return SimpleNamespace(
            CreateTargetPositionAttr=create("target"),
            CreatePositionAttr=create("position"),
            CreateVelocityAttr=create("velocity"),
        )

    def prim_range(root):
        stack = [root]
        while stack:
            prim = stack.pop()
            yield prim
            stack.extend(prim.children)

    monkeypatch.setitem(
        sys.modules,
        "pxr",
        SimpleNamespace(
            Usd=SimpleNamespace(PrimRange=prim_range),
            UsdPhysics=SimpleNamespace(
                Joint=_Joint,
                RevoluteJoint=_RevoluteJoint,
                PrismaticJoint=_PrismaticJoint,
                DriveAPI=SimpleNamespace(
                    Apply=lambda prim, axis: _recorder(prim, f"drive:{axis}")
                ),
            ),
            UsdGeom=SimpleNamespace(GetStageMetersPerUnit=lambda stage: stage.meters_per_unit),
            PhysxSchema=SimpleNamespace(
                JointStateAPI=SimpleNamespace(
                    Apply=lambda prim, axis: _recorder(prim, f"state:{axis}")
                )
            ),
        ),
    )
    return values


def _ur_prim(kinds=None):
    kinds = kinds or {}
    joints = [
        _Prim(f"/World/arm/joints/{name}", kinds.get(name, _RevoluteJoint))
        for name in UR_JOINT_NAMES
    ]
    links = [_Prim("/World/arm/base_link"), _Prim("/World/arm/wrist_3_link")]
    return _Prim(
        "/World/arm", children=[*links, _Prim("/World/arm/joints", children=joints)]
    )


def test_initial_pose_is_authored_as_joint_state_and_drive_target(authored):
    _author_initial_joint_state(_ur_prim(), UR_JOINT_NAMES, HOME_DEG)

    for name, degrees in zip(UR_JOINT_NAMES, HOME_DEG):
        assert authored[(name, "drive:angular.target")] == degrees
        assert authored[(name, "state:angular.position")] == degrees
        assert authored[(name, "state:angular.velocity")] == 0.0


def test_initial_pose_must_cover_every_arm_joint(authored):
    with pytest.raises(ValueError, match="needs 6 values"):
        _author_initial_joint_state(_ur_prim(), UR_JOINT_NAMES, HOME_DEG[:5])
    assert authored == {}


def test_initial_pose_rejects_a_missing_joint(authored):
    root = _ur_prim()
    root.children[-1].children.pop()  # drop wrist_3_joint
    with pytest.raises(ValueError, match="wrist_3_joint"):
        _author_initial_joint_state(root, UR_JOINT_NAMES, HOME_DEG)


def test_initial_pose_rejects_a_joint_that_is_neither_revolute_nor_prismatic(authored):
    root = _ur_prim({"elbow_joint": _Joint})
    with pytest.raises(ValueError, match="elbow_joint.*neither revolute nor prismatic"):
        _author_initial_joint_state(root, UR_JOINT_NAMES, HOME_DEG)
    assert authored == {}  # validated before any joint was written


def test_prismatic_initial_pose_is_mm_authored_as_a_linear_drive_in_meters(authored):
    root = _Prim("/World/rail", children=[_Prim("/World/rail/rail_joint", _PrismaticJoint)])
    _author_initial_joint_state(root, ["rail_joint"], [1300.0])
    assert authored[("rail_joint", "drive:linear.target")] == pytest.approx(1.3)
    assert authored[("rail_joint", "state:linear.position")] == pytest.approx(1.3)
    assert authored[("rail_joint", "state:linear.velocity")] == 0.0


def test_initial_native_units():
    assert sim_manager._initial_native([90.0, 500.0], [False, True]) == pytest.approx(
        [math.pi / 2, 0.5]
    )
    assert sim_manager._initial_native([180.0], []) == pytest.approx([math.pi])


def test_initial_native_divides_a_prismatic_value_by_the_stage_unit():
    # a centimeter stage: 1300 mm is 130 stage units, as the USD authoring writes
    assert sim_manager._initial_native(
        [1300.0, 90.0], [True, False], meters_per_unit=0.01
    ) == pytest.approx([130.0, math.pi / 2])


def test_authoring_and_native_values_agree_on_a_non_meter_stage(authored):
    STAGE.meters_per_unit = 0.01
    root = _Prim("/World/rail", children=[_Prim("/World/rail/rail_joint", _PrismaticJoint)])
    _author_initial_joint_state(root, ["rail_joint"], [1300.0])
    native = sim_manager._initial_native([1300.0], [True], sim_manager._stage_meters_per_unit(root))
    assert authored[("rail_joint", "state:linear.position")] == pytest.approx(130.0)
    assert authored[("rail_joint", "drive:linear.target")] == pytest.approx(native[0])


def _rail(limits, kind=None):
    return _Prim(
        "/World/rail",
        children=[_Prim("/World/rail/rail_joint", kind or _PrismaticJoint, limits=limits)],
    )


def test_prismatic_value_outside_the_limits_is_rejected_with_nothing_written(authored):
    root = _rail((0.0, 2.0))  # meters
    _author_initial_joint_state(root, ["rail_joint"], [2000.0])  # the limit itself
    authored.clear()
    with pytest.raises(ValueError, match=r"rail_joint.*13000 mm.*limits \[0, 2000\] mm"):
        _author_initial_joint_state(root, ["rail_joint"], [13000.0])
    with pytest.raises(ValueError, match="rail_joint"):
        _author_initial_joint_state(root, ["rail_joint"], [-2.0])
    assert authored == {}


def test_prismatic_limits_are_read_in_stage_units(authored):
    STAGE.meters_per_unit = 0.01
    root = _rail((0.0, 200.0))  # 2 m in centimeters
    _author_initial_joint_state(root, ["rail_joint"], [1999.0])
    with pytest.raises(ValueError, match=r"limits \[0, 2000\] mm"):
        _author_initial_joint_state(root, ["rail_joint"], [2100.0])


def test_revolute_value_outside_the_limits_is_rejected(authored):
    root = _rail((-90.0, 90.0), _RevoluteJoint)
    _author_initial_joint_state(root, ["rail_joint"], [90.0])
    with pytest.raises(ValueError, match=r"rail_joint.*120 deg.*limits \[-90, 90\] deg"):
        _author_initial_joint_state(root, ["rail_joint"], [120.0])
    assert authored[("rail_joint", "drive:angular.target")] == 90.0


# A URDF limit of 3.14 rad is 179.909 deg: a configured 180 worked before limits
# were checked, so a value just past a limit is clamped (with a warning), not
# rejected. Anything further out still raises.
ROUNDED_PI_DEG = (-math.degrees(3.14), math.degrees(3.14))


def test_value_just_past_a_rounded_revolute_limit_is_clamped_with_a_warning(authored, caplog):
    root = _rail(ROUNDED_PI_DEG, _RevoluteJoint)
    with caplog.at_level("WARNING"):
        written = _author_initial_joint_state(root, ["rail_joint"], [180.0])
    assert written == pytest.approx([math.degrees(3.14)])
    assert authored[("rail_joint", "drive:angular.target")] == pytest.approx(math.degrees(3.14))
    assert authored[("rail_joint", "state:angular.position")] == pytest.approx(math.degrees(3.14))
    (warning,) = [r for r in caplog.records if r.levelname == "WARNING"]
    message = warning.getMessage()
    assert "rail_joint" in message and "180" in message and "179.909" in message


def test_value_far_past_a_rounded_revolute_limit_still_raises(authored):
    root = _rail(ROUNDED_PI_DEG, _RevoluteJoint)
    with pytest.raises(ValueError, match=r"rail_joint.*200 deg.*limits \[-179.909, 179.909\] deg"):
        _author_initial_joint_state(root, ["rail_joint"], [200.0])
    assert authored == {}


def test_the_negative_side_is_clamped_too(authored):
    root = _rail(ROUNDED_PI_DEG, _RevoluteJoint)
    assert _author_initial_joint_state(root, ["rail_joint"], [-180.0]) == pytest.approx(
        [-math.degrees(3.14)]
    )


def test_prismatic_value_within_a_millimeter_past_the_limit_is_clamped(authored, caplog):
    root = _rail((0.0, 2.6))  # meters
    with caplog.at_level("WARNING"):
        assert _author_initial_joint_state(root, ["rail_joint"], [2600.5]) == [2600.0]
    assert authored[("rail_joint", "state:linear.position")] == pytest.approx(2.6)
    assert any("rail_joint" in r.getMessage() for r in caplog.records)
    with pytest.raises(ValueError, match="2602 mm"):
        _author_initial_joint_state(root, ["rail_joint"], [2602.0])


def test_the_tolerance_is_the_margin_between_clamping_and_raising(authored, monkeypatch):
    root = _rail(ROUNDED_PI_DEG, _RevoluteJoint)
    _author_initial_joint_state(root, ["rail_joint"], [180.0])  # clamped
    monkeypatch.setattr(sim_manager, "INITIAL_POSE_LIMIT_TOLERANCE_DEG", 0.0)
    with pytest.raises(ValueError, match="180 deg"):
        _author_initial_joint_state(root, ["rail_joint"], [180.0])
    rail = _rail((0.0, 2.6))
    monkeypatch.setattr(sim_manager, "INITIAL_POSE_LIMIT_TOLERANCE_MM", 0.0)
    with pytest.raises(ValueError, match="2600.5 mm"):
        _author_initial_joint_state(rail, ["rail_joint"], [2600.5])


def test_float32_rounding_of_a_limit_is_accepted_without_a_warning(authored, caplog):
    # a float32 limit reads back a hair below the configured 360
    root = _rail((0.0, 359.99997), _RevoluteJoint)
    with caplog.at_level("WARNING"):
        assert _author_initial_joint_state(root, ["rail_joint"], [360.0]) == [360.0]
    assert not caplog.records


def test_spawn_seeds_the_handle_from_the_clamped_pose(monkeypatch):
    clamped = [v - 1.0 for v in HOME_DEG]
    calls = _spawn(
        monkeypatch,
        {"asset": "ur20", "initial_joint_positions_deg": HOME_DEG},
        author=lambda degrees: clamped,
    )
    assert calls["handle_kwargs"]["initial_target"] == pytest.approx(
        [math.radians(v) for v in clamped]
    )


@pytest.mark.parametrize(
    "limits",
    [(None, None), (float("-inf"), float("inf")), (0.0, 0.0), (5.0, -5.0)],
)
def test_unset_infinite_or_unlimited_limits_accept_any_value(authored, limits):
    _author_initial_joint_state(_rail(limits), ["rail_joint"], [13000.0])
    assert authored[("rail_joint", "state:linear.position")] == pytest.approx(13.0)


def test_validation_alone_writes_nothing_and_returns_joints_in_order(authored):
    joints, values = sim_manager._validate_initial_joint_state(
        _ur_prim(), UR_JOINT_NAMES, HOME_DEG
    )
    assert values == HOME_DEG
    assert [j.GetName() for j in joints] == list(UR_JOINT_NAMES)
    assert authored == {}


def test_shared_pose_check_rejects_before_any_handle_or_authoring(authored):
    manager = object.__new__(SimManager)
    manager._isaac = SimpleNamespace(get_prim_at_path=lambda path: _ur_prim(
        {"shoulder_pan_joint": _Joint}
    ))
    with pytest.raises(ValueError, match="shoulder_pan_joint.*neither revolute nor prismatic"):
        manager._check_shared_initial_pose(
            "arm", {"initial_joint_positions_deg": HOME_DEG}, KNOWN_ASSETS["ur20"],
            "/World/arm",
        )
    assert authored == {}
    manager._isaac = SimpleNamespace(get_prim_at_path=lambda path: _ur_prim())
    pose = manager._check_shared_initial_pose(
        "arm", {"initial_joint_positions_deg": HOME_DEG}, KNOWN_ASSETS["ur20"],
        "/World/arm",
    )
    assert pose == (list(UR_JOINT_NAMES), HOME_DEG)


def _spawn(monkeypatch, attrs, author=None):
    """Run _create_arm_isaac against fakes; return what was authored and the
    kwargs the arm handle was built with."""
    calls = {}
    manager = object.__new__(SimManager)
    manager._arm_articulations = {}
    manager._arm_usd_owners = {}
    manager._arm_usd_spawns = {}
    manager._attached = {}
    manager._shared_bases = []
    manager._resolve_usd = lambda a: ("/fake/arm.usd", KNOWN_ASSETS.get(a.get("asset"), {}))
    manager._require_prim = lambda path: None
    manager._isaac = SimpleNamespace(
        add_reference_to_stage=lambda usd_path, prim_path: None,
        get_prim_at_path=lambda path: path,
        SingleXFormPrim=lambda path: SimpleNamespace(set_world_pose=lambda **pose: None),
        SingleArticulation=lambda prim_path, name: SimpleNamespace(),
    )
    manager.world = SimpleNamespace(scene=SimpleNamespace(add=lambda art: None))
    monkeypatch.setattr(
        sim_manager, "_reset_articulation_at_pose", lambda *args: None
    )
    monkeypatch.setattr(
        sim_manager,
        "_author_initial_joint_state",
        lambda prim, names, degrees: (
            calls.update(authored=(prim, names, degrees)),
            list(degrees) if author is None else author(degrees),
        )[1],
    )
    monkeypatch.setattr(
        sim_manager,
        "IsaacArmHandle",
        lambda *args, **kwargs: calls.update(handle_kwargs=kwargs),
    )
    manager._create_arm_isaac("arm", attrs)
    return calls


def test_spawn_authors_the_initial_pose_and_seeds_the_commanded_target(monkeypatch):
    calls = _spawn(
        monkeypatch, {"asset": "ur20", "initial_joint_positions_deg": HOME_DEG}
    )
    assert calls["authored"] == ("/World/arm", UR_JOINT_NAMES, HOME_DEG)
    assert calls["handle_kwargs"]["initial_target"] == pytest.approx(
        [math.radians(v) for v in HOME_DEG]
    )


def test_spawn_without_an_initial_pose_is_unchanged(monkeypatch):
    calls = _spawn(monkeypatch, {"asset": "ur20"})
    assert "authored" not in calls
    assert calls["handle_kwargs"]["initial_target"] is None


def test_initial_pose_needs_known_joint_names(monkeypatch):
    with pytest.raises(ValueError, match="joint_names or a known asset"):
        _spawn(monkeypatch, {"initial_joint_positions_deg": HOME_DEG})


def test_mock_arm_starts_at_the_initial_pose():
    handle = MockArmHandle(
        None, "arm", {"asset": "ur20", "initial_joint_positions_deg": HOME_DEG}
    )
    assert handle.get_joint_positions() == pytest.approx(
        [math.radians(v) for v in HOME_DEG]
    )
    assert not handle.is_moving()


def test_mock_arm_rejects_an_initial_pose_of_the_wrong_length():
    with pytest.raises(ValueError, match="needs 6 values"):
        MockArmHandle(None, "arm", {"initial_joint_positions_deg": [0.0, 1.0]})


@pytest.mark.parametrize(
    "value", ("0", [], [0, "1"], [True, 0], [0, float("inf")], [float("nan")])
)
def test_initial_pose_must_be_a_list_of_finite_numbers(value):
    config = ComponentConfig(
        name="arm",
        attributes=dict_to_struct(
            {
                "world": "sim-world",
                "asset": "ur20",
                "initial_joint_positions_deg": value,
            }
        ),
    )

    with pytest.raises(ValueError, match="initial_joint_positions_deg"):
        IsaacArm.validate_config(config)


def _rail_root():
    return SimpleNamespace(GetStage=lambda: None)


@pytest.mark.parametrize(
    "meters_per_unit, rail_native", [(1.0, 1.3), (0.01, 130.0)]
)
def test_arm_handle_reseeds_the_target_in_native_units_for_a_prismatic_joint(
    monkeypatch, meters_per_unit, rail_native
):
    monkeypatch.setattr(sim_manager, "_prismatic_joint_names", lambda root: {"rail_joint"})
    monkeypatch.setattr(sim_manager, "_stage_meters_per_unit", lambda prim: meters_per_unit)
    manager = object.__new__(SimManager)
    manager._isaac = SimpleNamespace(
        get_prim_at_path=lambda path: _rail_root(),
        SingleXFormPrim=lambda path: SimpleNamespace(),
    )
    art = SimpleNamespace(dof_names=["rail_joint", "shoulder"])
    handle = manager._isaac_arm_handle(
        "rail",
        {"joint_names": ["rail_joint", "shoulder"], "initial_joint_positions_deg": [1300.0, 90.0]},
        {},
        art,
        "/World/rail",
    )
    assert handle.prismatic == (True, False)
    # the rail starts at 1.3 m, not 1300 "radians"; the shoulder in radians
    assert handle._target == pytest.approx([rail_native, math.pi / 2])
    assert handle._commanded == pytest.approx([rail_native, math.pi / 2])


def test_arm_handle_without_a_prismatic_joint_keeps_the_radian_seed(monkeypatch):
    monkeypatch.setattr(sim_manager, "_prismatic_joint_names", lambda root: set())
    manager = object.__new__(SimManager)
    manager._isaac = SimpleNamespace(
        get_prim_at_path=lambda path: _rail_root(),
        SingleXFormPrim=lambda path: SimpleNamespace(),
    )
    art = SimpleNamespace(dof_names=["a", "b"])
    handle = manager._isaac_arm_handle(
        "arm", {"joint_names": ["a", "b"], "initial_joint_positions_deg": [90.0, 180.0]}, {}, art,
        "/World/arm",
    )
    assert handle._target == pytest.approx([math.pi / 2, math.pi])


def test_shared_initial_pose_converts_a_prismatic_joint_to_stage_units(monkeypatch):
    import numpy as np

    authored = []
    monkeypatch.setattr(
        sim_manager, "_author_initial_joint_state", lambda prim, names, deg: (authored.append(deg), list(deg))[1]
    )
    written = {}
    art = SimpleNamespace(
        get_joints_default_state=lambda: None,
        get_joint_positions=lambda: np.zeros(3),
        set_joints_default_state=lambda positions, velocities: written.update(default=positions),
        set_joint_positions=lambda values, joint_indices: written.update(live=list(values)),
        set_joint_velocities=lambda values, joint_indices: None,
        apply_action=lambda action: written.update(action=action),
    )
    manager = object.__new__(SimManager)
    manager._isaac = SimpleNamespace(
        get_prim_at_path=lambda path: path,
        ArticulationAction=lambda joint_positions, joint_indices: list(joint_positions),
    )
    handle = SimpleNamespace(_art=art, _joint_indices=[0, 2], prismatic=(True, False))
    monkeypatch.setattr(sim_manager, "_stage_meters_per_unit", lambda prim: 0.01)
    manager._apply_shared_initial_pose(
        handle, "/World/arm", (["rail_joint", "shoulder"], [500.0, 90.0]), live=True
    )
    assert authored == [[500.0, 90.0]]  # authoring keeps Viam units
    # a centimeter stage: 500 mm is 50 stage units
    assert written["live"] == pytest.approx([50.0, math.pi / 2])
    assert list(written["default"]) == pytest.approx([50.0, 0.0, math.pi / 2])
    assert written["action"] == pytest.approx([50.0, math.pi / 2])


def test_tolerance_constants_apply_to_their_own_unit(authored, monkeypatch):
    monkeypatch.setattr(sim_manager, "INITIAL_POSE_LIMIT_TOLERANCE_DEG", 0.0)
    monkeypatch.setattr(sim_manager, "INITIAL_POSE_LIMIT_TOLERANCE_MM", 5.0)
    assert _author_initial_joint_state(_rail((0.0, 2.6)), ["rail_joint"], [2603.0]) == [2600.0]
    with pytest.raises(ValueError, match="180 deg"):
        _author_initial_joint_state(
            _rail(ROUNDED_PI_DEG, _RevoluteJoint), ["rail_joint"], [180.0]
        )
    monkeypatch.setattr(sim_manager, "INITIAL_POSE_LIMIT_TOLERANCE_DEG", 5.0)
    monkeypatch.setattr(sim_manager, "INITIAL_POSE_LIMIT_TOLERANCE_MM", 0.0)
    assert _author_initial_joint_state(
        _rail(ROUNDED_PI_DEG, _RevoluteJoint), ["rail_joint"], [183.0]
    ) == pytest.approx([math.degrees(3.14)])
    with pytest.raises(ValueError, match="2600.5 mm"):
        _author_initial_joint_state(_rail((0.0, 2.6)), ["rail_joint"], [2600.5])


def _two_joint_root():
    return _Prim("/World/arm", children=[
        _Prim("/World/arm/elbow", _RevoluteJoint, limits=ROUNDED_PI_DEG),
        _Prim("/World/arm/shoulder", _PrismaticJoint, limits=(0.0, 2.6)),
    ])


def test_no_clamp_warning_is_logged_when_a_later_joint_raises(authored, caplog):
    root = _two_joint_root()
    with caplog.at_level("WARNING"), pytest.raises(ValueError, match="shoulder"):
        _author_initial_joint_state(root, ["elbow", "shoulder"], [180.0, 5000.0])
    assert not caplog.records
    assert authored == {}


def test_shared_pose_check_returns_the_clamped_values(authored):
    manager = object.__new__(SimManager)
    manager._isaac = SimpleNamespace(get_prim_at_path=lambda path: _rail((0.0, 2.6)))
    pose = manager._check_shared_initial_pose(
        "arm", {"initial_joint_positions_deg": [2600.5], "joint_names": ["rail_joint"]},
        {}, "/World/arm",
    )
    assert pose == (["rail_joint"], [2600.0])


@pytest.mark.parametrize("takeover", [False, True])
def test_shared_spawn_seeds_the_handle_and_applies_the_clamped_pose(monkeypatch, takeover):
    clamped = (["rail_joint"], [2600.0])
    manager = object.__new__(SimManager)
    manager._arm_articulations = {"/World/arm": object()}
    manager._arm_usd_owners = {}
    manager._arm_usd_spawns = {}
    manager._resolve_usd = lambda a: ("/fake/arm.usd" if takeover else None, {})
    manager._check_shared_initial_pose = lambda name, attrs, meta, path: clamped
    seen = {}
    manager._isaac_arm_handle = lambda name, attrs, *args, **kwargs: (
        seen.update(attrs=attrs), "handle"
    )[1]
    manager._apply_shared_initial_pose = lambda handle, path, pose, live: seen.update(
        pose=pose, live=live
    )
    handle = manager._create_arm_isaac(
        "arm",
        {"prim_path": "/World/arm", "joint_names": ["rail_joint"],
         "initial_joint_positions_deg": [2600.5]},
    )
    assert handle == "handle"
    assert seen["attrs"]["initial_joint_positions_deg"] == [2600.0]
    assert seen["pose"] == clamped and seen["live"] is (not takeover)
