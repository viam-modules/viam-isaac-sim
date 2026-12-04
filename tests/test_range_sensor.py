import asyncio
import math
import threading

import pytest
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from isaac_module.models.range_sensor import IsaacRangeSensor
from isaac_module.range_sensor import (
    MockRangeSensorHandle,
    RangeSpec,
    measure,
    own_root,
    ray_directions,
    under,
)
from isaac_module.sim_manager import SimManager

BASE = {"world": "w", "parent_prim": "/World/bot/chassis"}


def spec(**kw):
    return RangeSpec.from_attrs({**BASE, **kw})


def config(**attrs):
    return ComponentConfig(
        name="bumper", attributes=dict_to_struct({**BASE, **attrs})
    )


@pytest.fixture
def manager(monkeypatch):
    m = SimManager()
    m.mock = True
    m._booted.set()
    m._sim_thread_id = threading.get_ident()
    monkeypatch.setattr(SimManager, "_instance", m)
    return m


@pytest.mark.parametrize(
    "bad",
    [
        {"cone_deg": -1},
        {"cone_deg": 180},
        {"rings": 0},
        {"rays_per_ring": 0},
        {"rings": 1.5},
        {"range_min_m": 0},
        {"range_max_m": -1},
        {"range_min_m": 2, "range_max_m": 1},
        {"range_min_m": 1, "range_max_m": 1},
        {"local_position": [0, 0]},
    ],
)
def test_invalid_config(bad):
    with pytest.raises(ValueError):
        IsaacRangeSensor.validate_config(config(**bad))


def test_parent_prim_and_world_required():
    with pytest.raises(ValueError, match="parent_prim"):
        IsaacRangeSensor.validate_config(
            ComponentConfig(name="s", attributes=dict_to_struct({"world": "w"}))
        )
    with pytest.raises(ValueError, match="world"):
        IsaacRangeSensor.validate_config(
            ComponentConfig(name="s", attributes=dict_to_struct({"parent_prim": "/World/a"}))
        )


def test_valid_config_and_defaults():
    assert IsaacRangeSensor.validate_config(config()) == (["w"], [])
    IsaacRangeSensor.validate_config(config(cone_deg=0))
    IsaacRangeSensor.validate_config(config(cone_deg=179.9))
    s = spec()
    assert (s.cone_deg, s.rings, s.rays_per_ring) == (20.0, 2, 8)
    assert (s.range_min_m, s.range_max_m) == (0.02, 4.0)


def test_ray_count():
    assert len(ray_directions(spec())) == 1 + 2 * 8
    assert len(ray_directions(spec(rings=3, rays_per_ring=5))) == 1 + 3 * 5


def test_cone_zero_single_ray():
    assert ray_directions(spec(cone_deg=0)) == [(1.0, 0.0, 0.0)]


def test_ring_angles_and_unit_length():
    rays = ray_directions(spec(cone_deg=40, rings=2, rays_per_ring=4))
    assert rays[0] == (1.0, 0.0, 0.0)
    for idx, expected in [(1, 10.0), (5, 20.0)]:  # first ray of ring 1, ring 2
        off = math.degrees(math.acos(rays[idx][0]))
        assert off == pytest.approx(expected)
    for r in rays:
        assert math.sqrt(sum(c * c for c in r)) == pytest.approx(1.0)


def test_first_ray_toward_plus_y_then_plus_z():
    rays = ray_directions(spec(cone_deg=40, rings=1, rays_per_ring=4))
    first, second = rays[1], rays[2]
    assert first[1] > 0 and first[2] == pytest.approx(0.0)
    assert second[1] == pytest.approx(0.0, abs=1e-12) and second[2] > 0


def test_measure_nearest_across_rays():
    s = spec(cone_deg=40, rings=1, rays_per_ring=4)
    rays = ray_directions(s)
    hits = {rays[0]: 2.0, rays[3]: 0.7, rays[2]: 1.1}
    assert measure(s, lambda d: hits.get(d)) == 0.7


def test_measure_no_hit_is_max():
    assert measure(spec(range_max_m=1.5), lambda d: None) == 1.5


def test_measure_too_near_is_min():
    s = spec(range_min_m=0.05)
    assert measure(s, lambda d: 0.01) == 0.05


def test_measure_hit_beyond_max_ignored():
    s = spec(range_max_m=1.0)
    assert measure(s, lambda d: 3.0) == 1.0


def test_under():
    assert under("/World/bot/wheel", "/World/bot")
    assert under("/World/bot", "/World/bot")
    assert not under("/World/bot2/wheel", "/World/bot")
    assert not under("", "/World/bot")


def test_own_root_articulation_on_robot_prim():
    roots = {"/World/bot"}
    assert own_root("/World/bot/chassis", roots.__contains__, lambda p: False) == "/World/bot"


def test_own_root_on_link_uses_parent():
    roots = {"/World/arm/base_link"}
    assert (
        own_root("/World/arm/base_link/x", roots.__contains__, lambda p: p in roots)
        == "/World/arm"
    )


def test_own_root_link_directly_under_world_stays():
    roots = {"/World/bot"}
    assert own_root("/World/bot/c", roots.__contains__, lambda p: True) == "/World/bot"


def test_own_root_none_is_mount_prim():
    assert own_root("/World/fixture/", lambda p: False, lambda p: False) == "/World/fixture"


def test_mock_default_and_override():
    assert MockRangeSensorHandle(spec(range_max_m=2.5)).readings() == {"distance": 2.5}
    assert MockRangeSensorHandle(spec(mock_distance_m=0.8)).readings() == {"distance": 0.8}
    assert MockRangeSensorHandle(spec(mock_distance_m=0.001)).readings() == {"distance": 0.02}


def test_resource_get_readings_and_do_command(manager):
    cfg = config(mock_distance_m=1.25)
    sensor = IsaacRangeSensor.new(cfg, {})
    assert asyncio.run(sensor.get_readings()) == {"distance": 1.25}
    assert asyncio.run(sensor.do_command({"x": 1})) == {}
    cfg2 = config(range_max_m=3)
    sensor.reconfigure(cfg2, {})
    assert asyncio.run(sensor.get_readings()) == {"distance": 3.0}
    asyncio.run(sensor.close())
