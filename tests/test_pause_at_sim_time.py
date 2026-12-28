"""The world's pause_at_sim_time and resume_sim_time, against the real main loop."""

import asyncio
import struct
import threading
import time
from collections import deque

import pytest

from isaac_module.models.world import IsaacWorld
from isaac_module.sim_manager import SimConfig, SimManager

FRAMES_IN_FLIGHT = 2


class FakeWorld:
    """Isaac's World as far as the main loop uses it. step(render=True) is
    rendering_dt of physics and one render, render() is a render alone, and
    current_time sums the float32 step sizes PhysX reports."""

    def __init__(self, physics_dt=1.0 / 60.0, substeps=1, frames_in_flight=0):
        self.physics_dt = physics_dt
        self.substeps = substeps
        self.current_time = 0.0
        self.playing = True
        self.renders = 0
        self.renders_since_physics = 0
        self._frames = deque([0.0] * (frames_in_flight + 1), maxlen=frames_in_flight + 1)

    @property
    def image_time(self):
        """The sim time shown in the image a camera returns now."""
        return self._frames[0]

    def get_physics_dt(self):
        return self.physics_dt

    def is_playing(self):
        return self.playing

    def play(self):
        self.playing = True

    def pause(self):
        self.playing = False

    def reset(self):
        self.current_time = 0.0

    def physics(self, steps):
        step_size = struct.unpack("f", struct.pack("f", self.physics_dt))[0]
        for _ in range(steps):
            self.current_time += step_size
        self.renders_since_physics = 0

    def step(self, render=True):
        assert render
        if self.playing:
            self.physics(self.substeps)
        self.render()

    def render(self):
        self.renders += 1
        self.renders_since_physics += 1
        self._frames.append(self.current_time)
        time.sleep(0)  # lets the test's thread in


@pytest.fixture
def start(monkeypatch):
    """Runs a manager's main loop on a world, held where it is; None is mock mode."""
    running = []

    def _start(world, **cfg):
        manager = SimManager()
        monkeypatch.setattr(SimManager, "_instance", manager)
        if world is not None:
            world.pause()

            def boot():
                manager.world = world

            manager._boot = boot
        thread = threading.Thread(target=manager.main_loop, daemon=True)
        thread.start()
        running.append((manager, thread))
        manager.ensure_booted(SimConfig(mock=world is None, **cfg))
        if world is not None:
            _pause_at(manager, 0.0)
            world.play()
        return manager

    yield _start
    for manager, thread in running:
        manager.request_stop()
        thread.join(timeout=5)
        assert not thread.is_alive()


def _pause_at(manager, sim_time_s):
    return manager.pause_at_sim_time(sim_time_s).result(timeout=5)


def _on_answer(manager, sim_time_s, note):
    """What note returns at the moment the command is answered. A held sim renders
    on, so by the time the answer reaches the test its images have moved on."""
    noted = []

    def ask():  # on the sim thread, so the answer can't come before the callback
        waiter = manager.pause_at_sim_time(sim_time_s)
        waiter.add_done_callback(lambda _: noted.append(note()))
        return waiter

    manager.run(ask).result(timeout=5)
    _eventually(lambda: noted)
    return noted[0]


def _eventually(condition):
    deadline = time.monotonic() + 5.0
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.001)


def test_holds_the_sim_at_the_time_until_resumed(start):
    world = FakeWorld()
    manager = start(world)
    assert _pause_at(manager, 0.5) == {"sim_time_s": pytest.approx(0.5), "paused": True}

    # held without pausing the timeline: force-torque, photo eye and range
    # sensor reads fail while it is paused
    held_at, renders = world.current_time, world.renders
    _eventually(lambda: world.renders > renders + 5)
    assert world.current_time == held_at
    assert manager.is_playing()

    # a time already reached holds it where it is
    assert _pause_at(manager, 0.1) == {"sim_time_s": pytest.approx(0.5), "paused": True}

    manager.resume_sim_time()
    _eventually(lambda: world.current_time > held_at + 0.5)


def test_stops_at_the_first_rendered_frame_past_a_time_between_frames(start):
    manager = start(FakeWorld(substeps=4))
    assert _pause_at(manager, 0.1)["sim_time_s"] == pytest.approx(8.0 / 60.0)


@pytest.mark.parametrize("in_sync", [False, True])
def test_answers_once_images_show_the_time_it_holds(start, in_sync):
    # capture_after_render boots Kit with each update waiting for its render
    world = FakeWorld(frames_in_flight=0 if in_sync else FRAMES_IN_FLIGHT)
    manager = start(world, capture_after_render=in_sync)
    for k in range(1, 6):
        image, now = _on_answer(
            manager, k * 0.1, lambda: (world.image_time, world.current_time)
        )
        assert image == now == pytest.approx(k * 0.1)


def test_does_not_render_again_for_images_already_in_sync(start):
    world = FakeWorld()
    manager = start(world, capture_after_render=True)
    assert _on_answer(manager, 1.0, lambda: world.renders_since_physics) == 1


def test_lands_on_each_time_though_isaacs_clock_drifts(start):
    # float32(0.01) is short of 0.01: a minute in, the clock is over a
    # microsecond behind the steps it has taken
    world = FakeWorld(physics_dt=0.01)
    world.physics(6000)
    assert 60.0 - world.current_time > 1e-6
    manager = start(world)
    for k in range(1201, 1220):
        assert _pause_at(manager, k / 20.0)["sim_time_s"] == pytest.approx(k / 20.0, abs=1e-9)


def test_a_read_that_waits_for_renders_finishes_while_held(start):
    # an idle camera's first read waits for three
    manager = start(FakeWorld())
    _pause_at(manager, 0.1)
    waiting = manager.run(lambda: manager.run_after_next_step(lambda: "image", steps=3))
    assert waiting.result(timeout=5) == "image"


def test_a_reset_on_the_way_stops_it_at_the_start_of_the_new_run(start):
    world = FakeWorld()
    manager = start(world)
    waiter = manager.pause_at_sim_time(1e6)
    _eventually(lambda: world.current_time > 0.5)
    manager.run(manager._reset_world)  # as a component that spawns does
    assert waiter.result(timeout=5) == {"sim_time_s": 0.0, "paused": True}
    # and the run is now followed like any other
    assert _pause_at(manager, 0.2)["sim_time_s"] == pytest.approx(0.2)


def test_a_reset_while_held_is_heard_of_by_the_next_command(start):
    world = FakeWorld()
    manager = start(world)
    _pause_at(manager, 1.0)
    manager.reset()
    renders = world.renders
    _eventually(lambda: world.renders > renders + 5)
    assert world.current_time == 0.0
    assert _pause_at(manager, 1.1) == {"sim_time_s": 0.0, "paused": True}
    assert _pause_at(manager, 1.1)["sim_time_s"] == pytest.approx(1.1)


def test_answers_short_of_the_time_while_the_timeline_is_paused(start):
    world = FakeWorld()
    manager = start(world)
    _pause_at(manager, 0.5)
    manager.pause()
    assert _pause_at(manager, 1.0) == {"sim_time_s": pytest.approx(0.5), "paused": True}
    manager.play()
    assert _pause_at(manager, 1.0)["sim_time_s"] == pytest.approx(1.0)


def test_a_new_command_replaces_one_still_waiting(start):
    manager = start(FakeWorld())
    first = manager.pause_at_sim_time(1e6)
    second = manager.pause_at_sim_time(0.0)
    assert first.result(timeout=5)["paused"] is False
    assert second.result(timeout=5)["paused"] is True

    third = manager.pause_at_sim_time(1e6)
    manager.resume_sim_time()
    assert third.result(timeout=5)["paused"] is False


def test_a_waiting_command_fails_when_the_sim_cannot_get_there(start):
    manager = start(FakeWorld())
    waiter = manager.pause_at_sim_time(1e6)
    manager._rebuild_failed = True
    with pytest.raises(RuntimeError, match="rebuild"):
        waiter.result(timeout=5)
    manager._rebuild_failed = False

    waiter = manager.pause_at_sim_time(1e6)
    manager.request_stop()
    with pytest.raises(RuntimeError, match="stopped"):
        waiter.result(timeout=5)


def test_mock_holds_its_clock(start):
    manager = start(None)
    target = manager.sim_time_s() + 0.2
    assert _pause_at(manager, target) == {"sim_time_s": pytest.approx(target), "paused": True}
    ticks = []
    manager.run(lambda: manager._step_callbacks.update(probe=ticks.append))
    time.sleep(0.05)
    assert manager.sim_time_s() == pytest.approx(target)
    assert ticks == []
    manager.resume_sim_time()
    _eventually(lambda: manager.sim_time_s() > target + 0.05)
    assert sum(ticks) < 1.0  # the time spent held is not made up for


def test_world_commands(start):
    start(FakeWorld())
    world = IsaacWorld("sim-world")

    async def commands():
        answer = await world.do_command({"command": "pause_at_sim_time", "sim_time_s": 0.5})
        assert answer == {"sim_time_s": pytest.approx(0.5), "paused": True}

        # one that waits leaves the module free to serve others
        waiting = asyncio.create_task(
            world.do_command({"command": "pause_at_sim_time", "sim_time_s": 1e6})
        )
        await asyncio.sleep(0.05)
        assert await world.do_command({"command": "resume_sim_time"}) == {"ok": True}
        assert (await waiting)["paused"] is False

        for bad in ({}, {"sim_time_s": "soon"}, {"sim_time_s": float("nan")}):
            with pytest.raises(ValueError, match="sim_time_s"):
                await world.do_command({"command": "pause_at_sim_time", **bad})

    asyncio.run(commands())


def test_a_cancelled_command_does_not_stop_the_sim(start):
    manager = start(FakeWorld())
    world = IsaacWorld("sim-world")

    async def cancelled():
        waiting = asyncio.create_task(
            world.do_command({"command": "pause_at_sim_time", "sim_time_s": 1e6})
        )
        await asyncio.sleep(0.05)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        return await world.do_command({"command": "pause_at_sim_time", "sim_time_s": 0.0})

    assert asyncio.run(cancelled())["paused"] is True
    assert _pause_at(manager, 0.0)["paused"] is True
