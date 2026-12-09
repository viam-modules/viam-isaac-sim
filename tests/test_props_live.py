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


def test_other_world_changes_still_need_a_restart(sim):
    with pytest.raises(ValueError, match="restart to change: physics_dt"):
        sim.ensure_booted(SimConfig(mock=True, physics_dt=0.001, props=[TRAY, PEG]))


def test_a_prop_a_motor_pushes_is_not_pulled_out_from_under_it(sim):
    sim.create_motor("thruster", {"prop": "peg"})

    with pytest.raises(ValueError, match=r"\['peg'\].*restart"):
        sim.ensure_booted(SimConfig(mock=True, props=[TRAY]))

    assert set(sim._prop_specs) == {"tray", "peg"}
