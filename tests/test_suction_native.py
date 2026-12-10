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
    for release in (handle.open, handle.stop, handle.before_world_reset):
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


def test_release_before_a_teleport_sends_open_and_reads_released(manager):
    """The extension applies Open on the next physics step, so a teleport right
    after release_prop still races that step; that is only answerable in Isaac
    (see the PR body). What the module owns: Open is sent, the part no longer
    reads as held."""
    handle = _handle(manager, view=DeferredView())
    _close_onto(handle)
    handle.release_prop("box")
    assert handle._view.actions[-1] == -1.0
    assert handle.is_holding() is False


def test_a_grab_behind_a_pending_open_closes_once_the_open_lands(manager):
    handle = _handle(manager, view=DeferredView())
    _close_onto(handle)
    handle.open()
    handle.close()  # the Open has not landed: the Close must not be dropped
    assert handle._view.actions == [1.0, -1.0]
    assert handle.is_moving() is True
    handle._view.step()  # the Open lands
    assert handle.is_moving() is True  # the Close goes out, then it is closing
    assert handle._view.actions == [1.0, -1.0, 1.0]
    handle._view.step()
    assert handle._view.status == "Closing"
    handle._view.status, handle._view.gripped = "Closed", ["/World/box"]
    assert handle.is_holding() is True


def test_a_later_open_cancels_the_grab_behind_a_pending_open(manager):
    handle = _handle(manager, view=DeferredView())
    _close_onto(handle)
    handle.open()
    handle.close()
    handle.open()
    handle._view.step()
    assert handle.is_moving() is False
    assert handle._view.actions == [1.0, -1.0, -1.0]


def test_native_creation_resets_the_world_once(manager, monkeypatch):
    monkeypatch.setattr(
        sim_manager, "_load_surface_gripper", lambda: (lambda paths: FakeView(paths), _fake_schema())
    )
    _create(manager)
    assert manager.world.resets == 1


# --- Isaac 5.0 / 6.x extension differences ---------------------------------------------


class Interface:
    """The extension's per-path interface. Only 5.0's get_gripped_objects is
    reached through it, since 5.0's view lacks that one method."""

    def __init__(self):
        self.gripped: list[str] = []

    def get_gripped_objects(self, path):
        return list(self.gripped)


class View50:
    """Isaac 5.0's GripperView: status (strings) and action methods, no
    get_gripped_objects."""

    def __init__(self, iface):
        self._iface = iface
        self.status = "Open"
        self.actions: list[float] = []

    @property
    def gripped(self):
        return self._iface.gripped

    @gripped.setter
    def gripped(self, value):
        self._iface.gripped = value

    def set_surface_gripper_properties(self, **kwargs):
        pass

    def apply_gripper_action(self, values):
        self.actions.append(values[0])
        if values[0] > 0:
            self.status = "Closing"
        else:
            self.status, self.gripped = "Open", []

    def get_surface_gripper_status(self):
        return [self.status]


class IntStatusView(FakeView):
    """Isaac 5.1/6.1's GripperView: every method; the batch status call returns
    ints in the binding's GripperStatus order."""

    OPEN, CLOSING, CLOSED = 0, 1, 2

    def __init__(self, path=""):
        super().__init__(path)
        self.status = self.OPEN

    def apply_gripper_action(self, values):
        self.actions.append(values[0])
        if values[0] > 0:
            self.status = self.CLOSING
        else:
            self.status, self.gripped = self.OPEN, []


def _install_binding(monkeypatch, iface, with_status_enum=True, as_submodule=False):
    """A synthetic ``isaacsim.robot.surface_gripper`` binding: a package
    attribute only (Isaac 6.1), or also an importable submodule (5.x)."""
    import enum
    import types

    class GripperStatus(enum.IntEnum):
        Open = 0
        Closing = 1
        Closed = 2

    binding = types.ModuleType("isaacsim.robot.surface_gripper._surface_gripper")
    binding.acquire_surface_gripper_interface = lambda: iface
    if with_status_enum:
        binding.GripperStatus = GripperStatus
    package = types.ModuleType("isaacsim.robot.surface_gripper")
    package.__path__ = []
    package._surface_gripper = binding
    if as_submodule:
        monkeypatch.setitem(sys.modules, binding.__name__, binding)
    for name in ("isaacsim", "isaacsim.robot"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "isaacsim.robot.surface_gripper", package)
    return package


def test_status_ints_resolve_through_a_binding_that_is_only_a_package_attribute(monkeypatch):
    _install_binding(monkeypatch, Interface())
    assert sim_manager._surface_gripper_status_name(0) == "Open"
    assert sim_manager._surface_gripper_status_name(1) == "Closing"
    assert sim_manager._surface_gripper_status_name(2) == "Closed"


def _install_extension(
    monkeypatch, binding_present=True, iface=None, with_status_enum=True, as_submodule=False
):
    import types

    package = _install_binding(monkeypatch, iface or Interface(), with_status_enum, as_submodule)
    if not binding_present:
        del package._surface_gripper
    package.GripperView = object
    extensions = types.ModuleType("isaacsim.core.utils.extensions")
    extensions.enable_extension = lambda name: True
    for name in ("isaacsim.core", "isaacsim.core.utils"):
        module = types.ModuleType(name)
        module.__path__ = []
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, "isaacsim.core.utils.extensions", extensions)
    usd = types.ModuleType("usd")
    usd.__path__ = []
    schema_pkg = types.ModuleType("usd.schema")
    schema_pkg.__path__ = []
    isaac = types.ModuleType("usd.schema.isaac")
    isaac.__path__ = []
    isaac.robot_schema = _fake_schema()
    for name, module in (
        ("usd", usd), ("usd.schema", schema_pkg), ("usd.schema.isaac", isaac),
    ):
        monkeypatch.setitem(sys.modules, name, module)


def test_load_surface_gripper_accepts_the_6_1_layout(monkeypatch):
    _install_extension(monkeypatch)
    view_class, _ = sim_manager._load_surface_gripper()
    assert view_class is object


def _native_handle(manager, monkeypatch, view, **install):
    """A handle built by _create_suction_isaac through _load_surface_gripper
    against a release-shaped extension; a fall back to the weld would not be
    a native handle."""
    _install_extension(monkeypatch, **install)
    sys.modules["isaacsim.robot.surface_gripper"].GripperView = lambda paths: view
    monkeypatch.setattr(
        IsaacNativeSuctionGripperHandle, "_body_mass", lambda self, body, spec: spec.get("mass")
    )
    monkeypatch.setattr(
        IsaacNativeSuctionGripperHandle, "_target_body", lambda self, prop, spec: f"/World/{prop}"
    )
    handle = _create(manager)
    assert isinstance(handle, IsaacNativeSuctionGripperHandle)
    return handle


def _grab_hold_release(handle, view, closing, closed, open_):
    handle.close()
    assert view.actions == [1.0]
    view.status = closing
    assert handle.is_moving() is True
    view.status, view.gripped = closed, ["/World/box"]
    assert handle.is_holding() is True
    assert handle.holding_meta()["held_prop"] == "box"
    handle.open()
    assert view.actions[-1] == -1.0
    assert view.status == open_
    assert handle.is_holding() is False


def test_isaac_5_0_loads_natively_with_string_statuses_and_no_status_enum(
    manager, monkeypatch, caplog
):
    """5.0.0: no GripperStatus in the binding, string statuses from the view,
    and a view without get_gripped_objects (read through the interface)."""
    iface = Interface()
    view = View50(iface)
    with caplog.at_level(logging.WARNING):
        handle = _native_handle(manager, monkeypatch, view, iface=iface, with_status_enum=False)
    assert "falling back" not in caplog.text.lower()
    _grab_hold_release(handle, view, "Closing", "Closed", "Open")


@pytest.mark.parametrize("as_submodule", [True, False], ids=["isaac_5_1", "isaac_6_1"])
def test_isaac_5_1_and_6_1_read_int_statuses_from_the_view(
    manager, monkeypatch, caplog, as_submodule
):
    """5.1/6.1: the view has every method and returns ints that the binding's
    GripperStatus names; 6.1 exposes the binding only as a package attribute."""
    view = IntStatusView()
    with caplog.at_level(logging.WARNING):
        handle = _native_handle(manager, monkeypatch, view, as_submodule=as_submodule)
    assert "falling back" not in caplog.text.lower()
    _grab_hold_release(
        handle, view, IntStatusView.CLOSING, IntStatusView.CLOSED, IntStatusView.OPEN
    )


def test_a_grab_on_an_unregistered_gripper_warns_once(manager, caplog):
    """Isaac 5.0 reports "" for a gripper it has not found; Grab sends nothing."""
    handle = _handle(manager)
    handle._view.status = ""
    with caplog.at_level(logging.WARNING):
        handle.close()
        handle.close()
    assert handle._view.actions == []
    assert caplog.text.count("Grab ignored") == 1


def test_a_queued_grab_dropped_by_an_open_that_never_lands_is_logged(manager, caplog):
    handle = _handle(manager)
    handle._view.consume = False
    handle._view.status, handle._view.gripped = "Closed", ["/World/box"]
    handle._open_native()
    handle.close()
    assert handle._regrab
    manager.world.current_time = 10.0
    with caplog.at_level(logging.WARNING):
        handle._exec(handle._refresh)
    assert "dropping the queued Grab" in caplog.text
    assert not handle._regrab


def test_load_surface_gripper_raises_where_the_binding_is_missing(monkeypatch):
    _install_extension(monkeypatch, binding_present=False)
    with pytest.raises(ImportError):
        sim_manager._load_surface_gripper()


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
