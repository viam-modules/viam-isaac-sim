"""A live save that rebuilds the world builds its floating props at the new
config's water level, not the previous one's."""

import threading

import pytest

from isaac_module.sim_manager import SimConfig, SimManager

FLOATER = {"name": "floater", "type": "cube", "size": 0.1, "mass": 0.3, "buoyancy": True}
PEG = {"name": "peg", "mass": 0.03, "position": [0.1, 0.2, 0.02]}


@pytest.fixture
def make_sim(monkeypatch):
    started = []

    def make(cfg):
        manager = SimManager()
        monkeypatch.setattr(SimManager, "_instance", manager)
        thread = threading.Thread(target=manager.main_loop, daemon=True)
        thread.start()
        started.append((manager, thread))
        manager.ensure_booted(cfg)
        return manager

    yield make
    for manager, thread in started:
        manager.request_stop()
        thread.join(timeout=5)


def test_adding_water_and_a_buoyant_prop_in_one_save_uses_the_new_level(make_sim):
    sim = make_sim(SimConfig(mock=True, props=[PEG]))
    sim.ensure_booted(SimConfig(mock=True, water={"level_m": 0.3}, props=[PEG, FLOATER]))

    assert sim.cfg.water_level_m() == 0.3
    assert sim._bodies["floater"].spec.water_level_m == 0.3


def test_moving_the_water_rebuilds_floaters_at_the_new_level(make_sim):
    sim = make_sim(SimConfig(mock=True, water={"level_m": 0.3}, props=[FLOATER]))
    assert sim._bodies["floater"].spec.water_level_m == 0.3

    sim.ensure_booted(SimConfig(mock=True, water={"level_m": 0.5}, props=[FLOATER]))

    assert sim._bodies["floater"].spec.water_level_m == 0.5
    assert sim._water_level() == 0.5


def test_a_failed_rebuild_keeps_the_old_level_and_retries_at_the_new_one(make_sim):
    old = SimConfig(mock=True, water={"level_m": 0.3}, props=[FLOATER])
    sim = make_sim(old)
    new = SimConfig(mock=True, water={"level_m": 0.5}, props=[FLOATER])
    build = sim._mock_body_for_prop

    def broken(prop):
        raise RuntimeError("body would not build")

    sim._mock_body_for_prop = broken
    with pytest.raises(RuntimeError, match="would not build"):
        sim.ensure_booted(new)
    assert sim.cfg.water_level_m() == 0.3
    assert sim._water_level() == 0.3  # nothing is left saying "building the new one"

    sim._mock_body_for_prop = build
    sim.ensure_booted(new)
    assert sim.cfg.water_level_m() == 0.5
    assert sim._bodies["floater"].spec.water_level_m == 0.5


def test_boot_uses_the_booting_config_water_level(make_sim):
    sim = make_sim(SimConfig(mock=True, water={"level_m": 0.3}, props=[FLOATER]))

    assert sim._bodies["floater"].spec.water_level_m == 0.3
