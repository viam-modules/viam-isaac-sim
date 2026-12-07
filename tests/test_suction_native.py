"""The Isaac path of the suction cup: backend selection, the fallback to the
weld, and the native handle against a fake GripperView (no Isaac needed)."""

import logging
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from isaac_module import sim_manager
from isaac_module.sim_manager import (
    IsaacArmHandle,
    IsaacNativeSuctionGripperHandle,
    IsaacSuctionGripperHandle,
    SimManager,
    suction_params,
)

PARENT = "/World/arm/wrist_3_link"


class FakeView:
    """Just the GripperView calls the handle makes. A close lands as Closing;
    tests move the status on the way the extension would."""

    def __init__(self, path="", consume=True):
        self.path = path
        self.status = "Open"
        self.gripped: list[str] = []
        self.actions: list[float] = []
        self.properties: dict = {}
        self.consume = consume

    def set_surface_gripper_properties(self, **kwargs):
        self.properties = kwargs

    def apply_gripper_action(self, values):
        self.actions.append(values[0])
        if not self.consume:
            return
        if values[0] > 0:
            self.status = "Closing"
        else:
            self.status, self.gripped = "Open", []

    def get_surface_gripper_status(self):
        return [self.status]

    def get_gripped_objects(self):
        return [list(self.gripped)]


class DeferredView(FakeView):
    """Like the extension: an action is applied on the next physics step, not
    when it is issued."""

    def __init__(self, path=""):
        super().__init__(path)
        self.queued: list[float] = []

    def apply_gripper_action(self, values):
        self.actions.append(values[0])
        self.queued.append(values[0])

    def step(self):
        for value in self.queued:
            if value > 0:
                self.status = "Closing"
            else:
                self.status, self.gripped = "Open", []
        self.queued = []


class FakeWorld:
    def __init__(self):
        self.current_time = 0.0

    def get_physics_dt(self):
        return 0.01

    def reset(self):
        self.resets = getattr(self, "resets", 0) + 1


@pytest.fixture
def manager(monkeypatch):
    value = SimManager()
    value.mock = False
    value._sim_thread_id = threading.get_ident()  # run() executes inline
    value._isaac = MagicMock()
    value.world = FakeWorld()
    value._prop_specs = {"box": {"mass": 0.5}, "pallet": {"fixed": True}}
    monkeypatch.setitem(sys.modules, "pxr", MagicMock())
    return value


def _handle(manager, extra=None, view=None):
    attrs = {"asset": "suction", **(extra or {})}
    handle = IsaacNativeSuctionGripperHandle(
        manager, "cup", attrs, object.__new__(IsaacArmHandle), PARENT,
        f"{PARENT}/cup_cup", view or FakeView(),
    )
    handle._body_mass = lambda body, spec: spec.get("mass")
    handle._target_body = lambda prop, spec: f"/World/{prop}"
    handle._push_properties()
    return handle


def _close_onto(handle, body="/World/box"):
    handle.close()
    handle._view.status, handle._view.gripped = "Closed", [body]


# --- attributes ---------------------------------------------------------------


def test_backend_defaults_to_native_and_validates():
    assert suction_params({})["suction_backend"] == "native"
    assert suction_params({"suction_backend": "weld"})["suction_backend"] == "weld"
    with pytest.raises(ValueError, match="suction_backend"):
        suction_params({"suction_backend": "magic"})


def test_force_limits_are_optional_and_positive():
    assert suction_params({})["coaxial_force_limit_n"] is None
    assert suction_params({"shear_force_limit_n": 12})["shear_force_limit_n"] == 12.0
    for key in ("coaxial_force_limit_n", "shear_force_limit_n"):
        with pytest.raises(ValueError, match=key):
            suction_params({key: 0})


# --- backend selection and fallback -----------------------------------------------


def _create(manager, extra=None):
    arm = object.__new__(IsaacArmHandle)
    attrs = {"asset": "suction", "parent_prim": PARENT, **(extra or {})}
    return manager._create_suction_isaac("cup", attrs, arm)


def _fake_schema():
    return SimpleNamespace(
        CreateSurfaceGripper=MagicMock(),
        ApplyAttachmentPointAPI=MagicMock(),
        Attributes=SimpleNamespace(
            FORWARD_AXIS=SimpleNamespace(name="isaac:forwardAxis"),
            CLEARANCE_OFFSET=SimpleNamespace(name="isaac:clearanceOffset"),
        ),
        Relations=SimpleNamespace(ATTACHMENT_POINTS=SimpleNamespace(name="isaac:attachmentPoints")),
    )


def test_native_backend_is_the_default(manager, monkeypatch):
    schema = _fake_schema()
    views = []
    monkeypatch.setattr(
        sim_manager,
        "_load_surface_gripper",
        lambda: ((lambda paths: views.append(FakeView(paths)) or views[-1]), schema),
    )
    handle = _create(manager, {"reach_m": 0.03, "shear_force_limit_n": 20})
    assert isinstance(handle, IsaacNativeSuctionGripperHandle)
    assert views[0].path == f"{PARENT}/cup_cup/SurfaceGripper"
    schema.CreateSurfaceGripper.assert_called_once()
    schema.ApplyAttachmentPointAPI.assert_called_once()
    props = views[0].properties
    assert props["max_grip_distance"] == [0.03]
    assert props["shear_force_limit"] == [20.0]
    assert props["coaxial_force_limit"] == [sim_manager.SUCTION_UNBREAKABLE_N]


def test_weld_backend_never_loads_the_extension(manager, monkeypatch):
    def boom():
        raise AssertionError("must not load the extension")

    monkeypatch.setattr(sim_manager, "_load_surface_gripper", boom)
    handle = _create(manager, {"suction_backend": "weld"})
    assert type(handle) is IsaacSuctionGripperHandle


def test_missing_extension_falls_back_to_the_weld_with_a_warning(manager, monkeypatch, caplog):
    def missing():
        raise ImportError("No module named 'isaacsim.robot.surface_gripper'")

    monkeypatch.setattr(sim_manager, "_load_surface_gripper", missing)
    with caplog.at_level(logging.WARNING):
        handle = _create(manager)
    assert type(handle) is IsaacSuctionGripperHandle
    assert "falling back to suction_backend 'weld'" in caplog.text


def test_a_view_that_fails_falls_back_and_removes_what_it_authored(manager, monkeypatch, caplog):
    def broken(paths):
        raise RuntimeError("no such prim type")

    monkeypatch.setattr(sim_manager, "_load_surface_gripper", lambda: (broken, _fake_schema()))
    with caplog.at_level(logging.WARNING):
        handle = _create(manager)
    assert type(handle) is IsaacSuctionGripperHandle
    stage = manager._isaac.get_prim_at_path.return_value.GetStage.return_value
    removed = {call.args[0] for call in stage.RemovePrim.call_args_list}
    assert removed == {f"{PARENT}/cup_cup/SurfaceGripper", f"{PARENT}/cup_cup/AttachmentPoint"}


def test_gripper_view_keyword_differs_by_release():
    class OldView:
        def __init__(self, prim_paths_expr=None):
            self.path = prim_paths_expr

    assert sim_manager._new_gripper_view(OldView, "/a").path == "/a"


@pytest.mark.parametrize(
    "raw, expected",
    [("Closed", "Closed"), (SimpleNamespace(name="CLOSING"), "Closing"), ("open", "Open")],
)
def test_status_name_accepts_strings_and_enums(raw, expected):
    assert sim_manager._surface_gripper_status_name(raw) == expected


# --- the native handle ----------------------------------------------------------------


def test_close_waits_for_closing_then_holds_the_prop(manager):
    handle = _handle(manager)
    handle.close()
    assert handle._view.actions == [1.0]
    assert handle.is_moving() is True  # Closing
    handle._view.status, handle._view.gripped = "Closed", ["/World/box/body"]
    assert handle.is_moving() is False
    assert handle.is_holding() is True
    assert handle.get_jaw() == 1.0
    assert handle.holding_meta() == {"held_prop": "box", "payload_unknown": False}


def test_a_close_with_nothing_in_reach_returns_to_open(manager):
    handle = _handle(manager)
    handle.close()
    manager.world.current_time += 0.3
    handle._view.status = "Open"  # retry interval expired
    assert handle.is_moving() is False
    assert handle.is_holding() is False


def test_close_not_yet_consumed_reads_as_moving_until_the_sim_steps(manager):
    handle = _handle(manager, view=FakeView(consume=False))
    handle.close()
    assert handle.is_moving() is True  # status still Open, no physics step yet
    manager.world.current_time += 0.05
    assert handle.is_moving() is False


def test_open_stop_and_reset_release(manager):
    handle = _handle(manager)
    for release in (handle.open, handle.stop, handle.on_world_reset):
        _close_onto(handle)
        assert handle.is_holding() is True
        release()
        assert handle._view.actions[-1] == -1.0
        assert handle.is_holding() is False
        assert handle.holding_meta()["held_prop"] == ""


def test_an_overweight_prop_is_refused(manager):
    handle = _handle(manager, {"max_payload_kg": 0.2})
    _close_onto(handle)
    assert handle.is_holding() is False
    assert handle._view.actions[-1] == -1.0


def test_an_unknown_payload_is_reported(manager):
    handle = _handle(manager, {"max_payload_kg": 1.0})
    manager._prop_specs["box"] = {}
    _close_onto(handle)
    assert handle.is_holding() is True
    assert handle.holding_meta()["payload_unknown"] is True


@pytest.mark.parametrize("body", ["/World/pallet", "/World/wall"])
def test_fixed_and_undeclared_bodies_are_refused(manager, body):
    handle = _handle(manager)
    _close_onto(handle, body)
    assert handle.is_holding() is False
    assert handle._view.actions[-1] == -1.0


def test_a_hold_broken_by_force_limits_clears(manager):
    handle = _handle(manager)
    _close_onto(handle)
    assert handle.is_holding() is True
    handle._view.status, handle._view.gripped = "Open", []  # shear limit exceeded
    assert handle.is_holding() is False


def test_release_prop_lets_go_only_of_the_held_prop(manager):
    handle = _handle(manager)
    _close_onto(handle)
    handle.release_prop("other")
    assert handle.is_holding() is True
    handle.release_prop("box")
    assert handle._view.actions[-1] == -1.0
    assert handle.is_holding() is False


def test_reconfigure_pushes_reach_and_force_limits(manager):
    handle = _handle(manager)
    handle.update_pick_limits(
        {"reach_m": 0.04, "coaxial_force_limit_n": 7, "shear_force_limit_n": 9}
    )
    props = handle._view.properties
    assert props["max_grip_distance"] == [0.04]
    assert props["coaxial_force_limit"] == [7.0]
    assert props["shear_force_limit"] == [9.0]


def test_an_open_not_yet_applied_is_not_a_hold_again(manager):
    handle = _handle(manager, view=DeferredView())
    _close_onto(handle)
    assert handle.is_holding() is True
    handle.open()  # the extension still reads Closed with the part until a step
    assert handle._view.status == "Closed" and handle._view.gripped == ["/World/box"]
    assert handle.is_holding() is False
    assert handle.is_holding() is False  # a second read must not re-hold it
    handle._view.step()
    assert handle._view.status == "Open"
    assert handle.is_holding() is False
    assert handle._opening is None


def test_an_open_that_never_lands_gives_up_after_the_sim_steps(manager):
    handle = _handle(manager, view=DeferredView())
    _close_onto(handle)
    handle.open()
    manager.world.current_time += 0.05  # stepped, but the extension still says Closed
    assert handle.is_holding() is True


def test_grab_again_after_a_force_limit_break_refreshes_a_stale_hold(manager):
    handle = _handle(manager)
    _close_onto(handle)
    assert handle.is_holding() is True
    # the extension breaks the hold on its own; nothing has read it since
    handle._view.status, handle._view.gripped = "Open", []
    handle._exec(handle._grab)
    assert handle._view.actions[-1] == 1.0
    assert handle._pending is not None
    handle._view.status, handle._view.gripped = "Closed", ["/World/box"]
    assert handle.is_holding() is True


@pytest.mark.xfail(
    reason="the extension applies Open on the next physics step, so the part is "
    "still gripped when release_prop / on_world_reset return; whether a teleport "
    "right after is safe is to be tested in Isaac",
    strict=False,
)
def test_release_is_synchronous_before_a_teleport(manager):
    handle = _handle(manager, view=DeferredView())
    _close_onto(handle)
    handle.release_prop("box")
    assert handle._view.gripped == []  # released before release_prop returns


def test_force_limits_are_runtime_keys():
    assert {"coaxial_force_limit_n", "shear_force_limit_n"} <= SimManager._RUNTIME_KEYS


def test_a_properties_failure_removes_the_authored_prims_and_falls_back(manager, monkeypatch):
    class BadView(FakeView):
        def set_surface_gripper_properties(self, **kwargs):
            raise RuntimeError("properties rejected")

    def bad_view(paths=None, prim_paths_expr=None):
        return BadView(paths or prim_paths_expr)

    monkeypatch.setattr(sim_manager, "_load_surface_gripper", lambda: (bad_view, _fake_schema()))
    handle = _create(manager)
    assert type(handle) is IsaacSuctionGripperHandle
    stage = manager._isaac.get_prim_at_path.return_value.GetStage.return_value
    removed = {call.args[0] for call in stage.RemovePrim.call_args_list}
    assert removed == {f"{PARENT}/cup_cup/SurfaceGripper", f"{PARENT}/cup_cup/AttachmentPoint"}
