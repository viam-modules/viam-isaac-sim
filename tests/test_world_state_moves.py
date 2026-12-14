"""What reaches the world state store when props move in the mock sim.

test_world_state.py covers WorldStateSync with fake obstacle lists (add, move
only what moved, remove) and one world-level follow of set_prop_pose. These
cover the gaps: the store content against get_prop_pose, the sub-threshold
cases at the world level, a body the mock physics moves, props that stop being
published, and the README's planner example, run as written.
"""

import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from viam.proto.common import ResourceName

from isaac_module.models.world import IsaacWorld
from isaac_module.spatial import ov_to_quat
from isaac_module.world_state import ANGLE_EPSILON_RAD, POSITION_EPSILON_M

import test_world_state
from test_world_state import WORLD_ATTRS, FakeStore, _config, _until

sim = test_world_state.sim  # the module-scoped mock sim fixture

README = Path(__file__).resolve().parent.parent / "README.md"


async def _world(store=None, attrs=WORLD_ATTRS):
    deps = {ResourceName(name="world_state_store"): store} if store else {}
    return IsaacWorld.new(_config("sim-world", attrs), deps)


def _pose(store, name):
    return store.by_frame()[name].pose_in_observer_frame.pose


async def _set(world, prop, position, quat=(1, 0, 0, 0)):
    await world.do_command(
        {
            "command": "set_prop_pose",
            "prop": prop,
            "position": list(position),
            "orientation_wxyz": list(quat),
        }
    )


def test_the_store_pose_is_get_prop_pose_in_millimeters(sim):
    async def scenario():
        store = FakeStore()
        world = await _world(store)
        await _until(lambda: "pick_block" in store.by_frame())
        quat = ov_to_quat(0, 0, 1, math.radians(30))
        await _set(world, "pick_block", (0.4, -0.2, 0.05), quat)
        reply = await world.do_command({"command": "get_prop_pose", "prop": "pick_block"})
        position = reply["pose"]["position"]
        await _until(lambda: _pose(store, "pick_block").x == pytest.approx(400.0))
        pose = _pose(store, "pick_block")
        assert (pose.x, pose.y, pose.z) == pytest.approx(tuple(1000 * v for v in position))
        assert (pose.o_x, pose.o_y, pose.o_z) == pytest.approx((0, 0, 1), abs=1e-9)
        assert pose.theta == pytest.approx(30.0)  # degrees in the store
        await world.close()

    asyncio.run(scenario())


def test_a_move_under_the_thresholds_is_not_sent_and_one_over_is(sim):
    async def scenario():
        store = FakeStore()
        world = await _world(store)
        await _until(lambda: "pick_block" in store.by_frame())
        await _set(world, "pick_block", (1.0, 0.0, 0.02))
        await _until(lambda: _pose(store, "pick_block").x == pytest.approx(1000.0))
        await asyncio.sleep(0.1)  # a few ticks at 100 Hz
        sent = len(store.calls)

        near = POSITION_EPSILON_M * 0.6
        await _set(world, "pick_block", (1.0 + near, 0.0, 0.02))
        await _set(world, "pick_block", (1.0, 0.0, 0.02 + near))
        small_turn = ov_to_quat(0, 0, 1, ANGLE_EPSILON_RAD * 0.6)
        await _set(world, "pick_block", (1.0, 0.0, 0.02), small_turn)
        await asyncio.sleep(0.15)
        assert len(store.calls) == sent
        assert _pose(store, "pick_block").x == pytest.approx(1000.0)

        far = POSITION_EPSILON_M * 3
        await _set(world, "pick_block", (1.0 + far, 0.0, 0.02))
        await _until(lambda: _pose(store, "pick_block").x == pytest.approx(1001.5))
        big_turn = ov_to_quat(0, 0, 1, ANGLE_EPSILON_RAD * 3)
        await _set(world, "pick_block", (1.0 + far, 0.0, 0.02), big_turn)
        await _until(lambda: _pose(store, "pick_block").theta > 0)
        assert _pose(store, "pick_block").theta == pytest.approx(math.degrees(ANGLE_EPSILON_RAD * 3), rel=1e-3)
        await world.close()

    asyncio.run(scenario())


def test_a_body_moved_by_the_mock_physics_is_followed(sim):
    """Every mock prop has a frictionless sliding body; a velocity makes it
    move without set_prop_pose, as contact with an arm would in Isaac."""

    async def scenario():
        store = FakeStore()
        world = await _world(store)
        await _until(lambda: "pick_block" in store.by_frame())
        await _set(world, "pick_block", (0.0, 0.0, 0.02))
        await _until(lambda: _pose(store, "pick_block").x == pytest.approx(0.0))
        body = sim._bodies["pick_block"]
        with body._lock:
            body._velocity = (0.5, 0.0, 0.0)
        await _until(lambda: _pose(store, "pick_block").x > 50.0)
        reply = await world.do_command({"command": "get_prop_pose", "prop": "pick_block"})
        later = await _poll_x(store)
        assert later >= reply["pose"]["position"][0] * 1000 - 1e-6  # never behind a read
        await _set(world, "pick_block", (0.0, 0.0, 0.02))  # stops it too
        await world.close()

    async def _poll_x(store):
        await asyncio.sleep(0.05)
        return _pose(store, "pick_block").x

    asyncio.run(scenario())


def test_props_that_stop_being_published_leave_the_store(sim):
    async def scenario():
        store = FakeStore()
        world = await _world(store)
        await _until(lambda: {"pick_block", "pad", "barrel"} <= set(store.by_frame()))

        # a reconfigure without the prop removes its transform, keeps the rest
        fewer = {**WORLD_ATTRS, "props": [p for p in WORLD_ATTRS["props"] if p["name"] != "pad"]}
        world.reconfigure(_config("sim-world", fewer), {ResourceName(name="world_state_store"): store})
        await _until(lambda: "pad" not in store.by_frame())
        assert {"pick_block", "barrel"} <= set(store.by_frame())
        await world.close()

    asyncio.run(scenario())


def test_set_prop_pose_stands_in_for_a_held_prop_and_pins_the_world_state_flag(sim):
    """A STAND-IN, not a held-prop test. Pins current behaviour and does not
    endorse it. The mock cannot hold a prop (no gripper, no weld), so a
    set_prop_pose "lift" plays the held prop and this pins the only switch there is: the
    world_state flag. A prop with the default flag keeps being published
    wherever it moves, which is what a held prop does; one flagged false is
    never published, even when moved; from_toggler props default to false."""

    async def scenario():
        store = FakeStore()
        world = await _world(store)
        await _until(lambda: "pick_block" in store.by_frame())
        await _set(world, "hidden", (0.7, 0.0, 0.0))
        await _set(world, "table", (0.8, 0.0, 0.0))
        await _set(world, "pick_block", (0.9, 0.0, 0.5))  # "lifted" away
        await _until(lambda: _pose(store, "pick_block").x == pytest.approx(900.0))
        assert _pose(store, "pick_block").z == pytest.approx(500.0)
        assert "hidden" not in store.by_frame()
        assert "table" not in store.by_frame()
        await world.close()

    asyncio.run(scenario())


# ----------------------------------------------------------------------
# the README's planner example, run as written
# ----------------------------------------------------------------------


def _readme_example() -> str:
    text = README.read_text()
    match = re.search(r"<!-- planner-example -->\s*```python\n(.*?)```", text, re.DOTALL)
    assert match, "README has no <!-- planner-example --> python block"
    return match.group(1)


def test_readme_example_builds_a_planner_world_state(sim, monkeypatch):
    # the README tells the reader to copy spatial.py next to their script: the
    # example imports it as a top-level `spatial`, with no isaac_module
    from isaac_module import spatial

    monkeypatch.setitem(sys.modules, "spatial", spatial)
    namespace: dict = {}
    exec(compile(_readme_example(), "README.md", "exec"), namespace)  # noqa: S102
    build = namespace["world_state_from_props"]

    async def scenario():
        world = await _world()
        quat = ov_to_quat(0, 0, 1, math.radians(90))
        await _set(world, "pick_block", (0.4, 0.1, 0.05), quat)
        sizes = {"pick_block": (100, 50, 25), "pad": (80, 80, 10)}
        state = await build(world, sizes, exclude={"pad"})
        (frame,) = state.obstacles
        assert frame.reference_frame == "world"
        (geometry,) = frame.geometries
        assert geometry.label == "pick_block"
        assert geometry.WhichOneof("geometry_type") == "box"
        assert (geometry.box.dims_mm.x, geometry.box.dims_mm.y, geometry.box.dims_mm.z) == (100, 50, 25)
        c = geometry.center
        assert (c.x, c.y, c.z) == pytest.approx((400.0, 100.0, 50.0))
        assert (c.o_x, c.o_y, c.o_z, c.theta) == pytest.approx((0, 0, 1, 90.0), abs=1e-6)

        both = await build(world, sizes)
        labels = [g.label for f in both.obstacles for g in f.geometries]
        assert labels == ["pick_block", "pad"]  # unique labels
        await world.close()

    asyncio.run(scenario())


def test_readme_example_runs_with_only_the_copied_spatial_file(tmp_path):
    """Exactly what the README says: spatial.py copied next to the script and
    nothing from this repository importable."""
    from isaac_module import spatial

    shutil.copy(spatial.__file__, tmp_path / "spatial.py")
    script = tmp_path / "example.py"
    script.write_text(
        _readme_example()
        + """
import asyncio, json


class World:
    async def do_command(self, command):
        return {"pose": {"position": [0.4, 0.1, 0.05],
                         "orientation_wxyz": [0.7071067811865476, 0, 0, 0.7071067811865476]}}


state = asyncio.run(world_state_from_props(World(), {"block": (100, 50, 25)}))
center = state.obstacles[0].geometries[0].center
print(json.dumps([center.x, center.y, center.z, center.o_z, center.theta]))
"""
    )
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    result = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, env=env, capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr
    x, y, z, o_z, theta = json.loads(result.stdout.strip().splitlines()[-1])
    assert (x, y, z, o_z, theta) == pytest.approx((400, 100, 50, 1, 90), abs=1e-6)
    # and the isolation is real: the repository's package is not importable there
    probe = subprocess.run(
        [sys.executable, "-c", "import isaac_module"], cwd=tmp_path, env=env, capture_output=True, check=False
    )
    assert probe.returncode != 0
