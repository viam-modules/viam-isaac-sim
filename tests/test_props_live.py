"""A changed props list applies to a running world without a restart."""

import threading

import pytest

from isaac_module.sim_manager import SimConfig, SimManager

TRAY = {"name": "tray", "fixed": True, "position": [0.3, 0.0, 0.0]}
PEG = {"name": "peg", "mass": 0.03, "position": [0.1, 0.2, 0.02]}
NUT = {"name": "nut", "mass": 0.03, "position": [0.2, 0.2, 0.02]}


@pytest.fixture
def sim():
    manager = SimManager()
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
