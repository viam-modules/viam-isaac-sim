"""A changed props list applies to a running world without a restart."""

import asyncio
import threading

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.lighting import parse_lighting
from isaac_module.models.arm import IsaacArm
from isaac_module.models.gripper import IsaacGripper
from isaac_module.models.obstacle import IsaacObstacle
from isaac_module.sim_manager import SimConfig, SimManager

TRAY = {"name": "tray", "fixed": True, "position": [0.3, 0.0, 0.0]}
PEG = {"name": "peg", "mass": 0.03, "position": [0.1, 0.2, 0.02]}
NUT = {"name": "nut", "mass": 0.03, "position": [0.2, 0.2, 0.02]}


@pytest.fixture
def sim(monkeypatch):
    manager = SimManager()
    monkeypatch.setattr(SimManager, "_instance", manager)
    thread = threading.Thread(target=manager.main_loop, daemon=True)
    thread.start()
    manager.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG]))
    yield manager
    manager.request_stop()
    thread.join(timeout=5)


def test_props_are_added_removed_and_respawned(sim):
    moved = {**PEG, "position": [0.4, -0.1, 0.02]}
    sim.ensure_booted(SimConfig(mock=True, props=[moved, NUT]))

    assert set(sim._prop_specs) == {"peg", "nut"}
    assert sim.get_prop_pose("peg")["position"] == pytest.approx([0.4, -0.1, 0.02])
    assert sim.get_prop_pose("nut")["position"] == pytest.approx([0.2, 0.2, 0.02])
    with pytest.raises(ValueError, match="unknown prop"):
        sim.get_prop_pose("tray")
    assert "tray" not in sim._bodies


def test_timing_and_lighting_apply_live(sim):
    sim.ensure_booted(
        SimConfig(mock=True, physics_dt=0.005, dome_light=True, props=[TRAY, PEG])
    )
    assert sim.cfg.physics_dt == 0.005
    assert sim.cfg.dome_light is True


def test_launch_changes_still_need_a_restart(sim):
    with pytest.raises(ValueError, match="restart to change: headless$"):
        sim.ensure_booted(
            SimConfig(mock=True, headless=False, usd_stage="/a.usd", props=[TRAY, PEG])
        )
    assert sim.cfg.usd_stage is None


class _Thruster:
    """Stands in for a component model: attaches in reconfigure."""

    def __init__(self, sim, name, calls):
        self.name, self._sim, self._calls = name, sim, calls
        self._handle = None

    def reconfigure(self, config, dependencies):
        self._calls.append(self.name)
        self._handle = self._sim.create_motor(self.name, config)
        self._sim.attached(self, config, dependencies)


def test_a_new_stage_rebuilds_props_and_reattaches_components_in_order(sim):
    calls = []
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT]))
    first = _Thruster(sim, "first", calls)
    second = _Thruster(sim, "second", calls)
    first.reconfigure({"prop": "peg"}, {})
    second.reconfigure({"prop": "nut"}, {})
    old_handle, old_peg = first._handle, sim._bodies["peg"]
    calls.clear()

    sim.ensure_booted(SimConfig(mock=True, usd_stage="/room.usda", props=[TRAY, PEG, NUT]))

    assert sim.cfg.usd_stage == "/room.usda"
    assert calls == ["first", "second"]
    assert first._handle is not old_handle
    assert sim._bodies["peg"] is not old_peg
    assert first._handle.body is sim._bodies["peg"]


def test_dropping_a_kit_setting_needs_a_restart(sim):
    sim.ensure_booted(
        SimConfig(mock=True, kit_settings={"/rtx/post/aa/op": 3}, props=[TRAY, PEG])
    )
    # carb cannot unset it, so it would silently keep its value
    with pytest.raises(ValueError, match="restart to change: kit_settings"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG]))


def test_a_prop_a_motor_pushes_is_not_pulled_out_from_under_it(sim):
    sim.create_motor("thruster", {"prop": "peg"})

    with pytest.raises(ValueError, match=r"\['peg'\].*restart"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY]))

    assert set(sim._prop_specs) == {"tray", "peg"}


ROOM = SimConfig(mock=True, usd_stage="/room.usda", props=[TRAY, PEG])


def test_a_failed_rebuild_is_retried_even_with_the_same_config(sim):
    calls = []
    thruster = _Thruster(sim, "thruster", calls)
    thruster.reconfigure({"prop": "peg"}, {})
    replace = sim._replace_stage

    def broken(cfg):
        raise RuntimeError("stage would not open")

    sim._replace_stage = broken
    with pytest.raises(RuntimeError, match="would not open"):
        sim.ensure_booted(ROOM)
    assert sim.cfg.usd_stage is None
    assert thruster._handle is None

    calls.clear()
    sim._replace_stage = replace
    sim.ensure_booted(ROOM)
    assert sim.cfg.usd_stage == "/room.usda"
    assert calls == ["thruster"]
    assert thruster._handle is not None

    calls.clear()
    sim.ensure_booted(ROOM)  # a good rebuild is not repeated
    assert calls == []


def test_a_component_that_cannot_reattach_fails_the_rebuild(sim):
    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT]))
    calls = []
    good = _Thruster(sim, "good", calls)
    good.reconfigure({"prop": "peg"}, {})
    bad = _Thruster(sim, "bad", calls)
    bad.reconfigure({"prop": "nut"}, {})

    with pytest.raises(RuntimeError, match="could not re-attach: bad:.*unknown prop"):
        sim.ensure_booted(SimConfig(mock=True, usd_stage="/room.usda", props=[PEG]))
    assert good._handle is not None
    assert bad._handle is None


def _config(name, attrs):
    return ComponentConfig(
        name=name, attributes=dict_to_struct({"world": "sim-world", **attrs})
    )


def test_a_recreated_arm_reattaches_before_the_gripper_on_it(sim):
    arm_config = _config("arm", {"asset": "ur20", "mock_dof": 6})
    arm = IsaacArm.new(arm_config, {})
    gripper = IsaacGripper.new(_config("gripper", {"arm": "arm", "closed_deg": 10}), {})
    asyncio.run(arm.close())
    arm = IsaacArm.new(arm_config, {})  # now attached after its gripper
    assert list(sim._attached) == ["gripper", "arm"]

    sim.ensure_booted(ROOM)

    assert arm._handle is not None
    assert gripper._handle is not None


def test_a_rebuild_authors_lighting_and_obstacles_again(sim):
    sim.apply_lighting(parse_lighting({"lights": [{"type": "directional"}]}))
    table_config = _config("table", {})
    table_config.frame.parent = "world"
    table_config.frame.geometry.box.dims_mm.x = 600
    table_config.frame.geometry.box.dims_mm.y = 800
    table_config.frame.geometry.box.dims_mm.z = 20
    table = IsaacObstacle.new(table_config, {})
    old_token = table._token

    sim.ensure_booted(ROOM)

    # the world's reconfigure applies its lighting after ensure_booted: a
    # forgotten spec is authored into the new stage, not skipped as unchanged
    assert sim._lighting is None
    token, _ = sim._obstacles["table"]
    assert token is table._token is not old_token


def test_a_props_edit_keeps_spawner_and_scale_props(sim):
    sim.create_scale("scale", {"world": "w", "size_m": [0.35, 0.35, 0.45]})
    sim.create_spawner(
        "feed",
        {
            "world": "w",
            "spawn_pose": {"position": [1.0, 2.0, 0.5], "yaw_deg": 30},
            "classes": [{"name": "box", "size_m": [0.1, 0.15], "mass_kg": [0.4, 0.8]}],
            "pool_size": 2,
            "seed": 7,
        },
    )
    owned = set(sim._prop_specs) - {"tray", "peg"}
    assert owned

    sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, NUT]))

    assert set(sim._prop_specs) == owned | {"tray", "peg", "nut"}
    with pytest.raises(ValueError, match="already in use"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY, PEG, {"name": "scale"}]))


def test_a_usd_stage_that_does_not_open_fails_the_build():
    from types import SimpleNamespace

    stub = SimpleNamespace(_isaac=SimpleNamespace(open_stage=lambda path: False))
    with pytest.raises(RuntimeError, match="could not open usd_stage '/missing.usda'"):
        SimManager._build_stage(stub, SimConfig(usd_stage="/missing.usda"))


def test_a_component_viam_server_removed_is_not_reattached(sim):
    from types import SimpleNamespace

    from isaac_module import sdk_patches
    from viam.module.module import Module

    sdk_patches.apply()
    calls = []
    kept = _Thruster(sim, "kept", calls)
    kept.reconfigure({"prop": "peg"}, {})
    removed = _Thruster(sim, "removed", calls)
    removed.reconfigure({"prop": "peg"}, {})

    async def remove(name):
        pass

    server = SimpleNamespace(get_resource=lambda api, name: removed, remove_resource=remove)
    request = SimpleNamespace(name="rdk:component:generic/removed")
    asyncio.run(Module.remove_resource(SimpleNamespace(server=server), request))
    calls.clear()

    sim.ensure_booted(ROOM)

    assert calls == ["kept"]
