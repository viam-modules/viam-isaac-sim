"""The shared world-reset notification: user vs internal resets, and
failure isolation between hooks."""

from types import SimpleNamespace

from isaac_module.sim_manager import SimManager


class _Hook:
    def __init__(self, fail=False):
        self.calls = []
        self.befores = []
        self.fail = fail

    def before_world_reset(self, user=False):
        self.befores.append(user)

    def on_world_reset(self, user=False):
        self.calls.append(user)
        if self.fail:
            raise RuntimeError("boom")


def _manager(*handles):
    m = SimManager()
    m.world = SimpleNamespace(reset=lambda: m.__dict__.setdefault("resets", []).append(1))
    m._handles = {f"h{i}": ({}, h) for i, h in enumerate(handles)}
    return m


def test_internal_reset_notifies_with_user_false():
    h = _Hook()
    m = _manager(h, object())  # a handle without the hook is skipped
    m._reset_world()
    assert h.calls == [False]


def test_user_reset_path_notifies_with_user_true():
    h = _Hook()
    m = _manager(h)
    m.mock = False
    m._booted.set()
    m.run = lambda fn: fn()
    m.reset()
    assert h.calls == [True]
    assert m.resets == [1]


def test_failing_hook_does_not_stop_others_or_the_reset():
    bad, good = _Hook(fail=True), _Hook()
    m = _manager(bad, good)
    m._reset_world(user=True)
    assert bad.calls == [True] and good.calls == [True]
    assert m.resets == [1]


def test_mock_reset_notifies_user():
    h = _Hook()
    m = _manager(h)
    m.mock = True
    m._booted.set()
    ran = []
    m.run = lambda fn: (ran.append(1), fn())[1]
    m.reset()
    assert ran and h.calls == [True] and h.befores == [True]
    assert not hasattr(m, "resets")


def test_before_hook_runs_before_world_reset_and_after_hook_after():
    order = []

    class H:
        def before_world_reset(self, user=False):
            order.append("before")

        def on_world_reset(self, user=False):
            order.append("after")

    m = _manager(H())
    m.world = SimpleNamespace(reset=lambda: order.append("reset"))
    m._reset_world()
    assert order == ["before", "reset", "after"]


def test_failing_before_hook_does_not_stop_the_reset():
    class H:
        def before_world_reset(self, user=False):
            raise RuntimeError("boom")

    good = _Hook()
    m = _manager(H(), good)
    m._reset_world()
    assert m.resets == [1] and good.calls == [False]


def test_nested_reset_is_skipped_with_a_warning(caplog):
    nested = []

    class Spawner:
        def on_world_reset(self, user=False):
            nested.append(m._reset_world())

    m = _manager(Spawner())
    with caplog.at_level("WARNING"):
        assert m._reset_world() is True
    assert nested == [False]  # the skipped nested reset reports it did not run
    assert m.resets == [1]
    assert "nested" in caplog.text
    m._reset_world()  # the guard is released afterwards
    assert m.resets == [1, 1]


def test_after_hooks_run_and_error_propagates_when_post_reset_work_raises():
    import pytest

    h = _Hook()
    m = _manager(h)

    def boom():
        raise RuntimeError("restore failed")

    m._restore_shared_base_gains = boom
    with pytest.raises(RuntimeError, match="restore failed"):
        m._reset_world()
    assert h.calls == [False]
    assert m._in_reset is False


def test_reset_world_rebuilds_contact_views_after_world_reset():
    """main's gripper contact-view rebuild survives the hook refactor: it runs
    after world.reset() and before the after-hooks sample anything."""
    order = []
    view = SimpleNamespace(initialize=lambda: order.append("view"))
    gripper = SimpleNamespace(_contact_view=view)

    class After:
        def on_world_reset(self, user=False):
            order.append("after_hook")

    m = _manager(gripper, After())
    m.world = SimpleNamespace(reset=lambda: order.append("world.reset"))
    m._reset_world()
    assert order == ["world.reset", "view", "after_hook"]


def test_reset_world_releases_suction_before_world_reset():
    from isaac_module.sim_manager import SuctionGripperHandle

    order = []
    suction = object.__new__(SuctionGripperHandle)
    suction._release = lambda: order.append("release")
    m = _manager(suction)
    m.world = SimpleNamespace(reset=lambda: order.append("world.reset"))
    m._reset_world()
    assert order == ["release", "world.reset"]


def test_after_hooks_skipped_when_world_reset_itself_raises():
    import pytest

    h = _Hook()
    m = _manager(h)

    def boom():
        raise RuntimeError("physx died")

    m.world = SimpleNamespace(reset=boom)
    with pytest.raises(RuntimeError, match="physx died"):
        m._reset_world()
    assert h.befores == [False] and h.calls == []
    assert m._in_reset is False


def test_old_signature_hooks_still_run():
    calls = []

    class Old:
        def before_world_reset(self):
            calls.append("before")

        def on_world_reset(self):
            calls.append("after")

    class Kw:
        def on_world_reset(self, **kwargs):
            calls.append(kwargs)

    m = _manager(Old(), Kw())
    m._reset_world(user=True)
    assert calls == ["before", "after", {"user": True}]


def test_spawn_reset_skipped_when_nested_is_warned(caplog):
    class Spawner:
        def on_world_reset(self, user=False):
            m._reset_world_for_spawn("spawn x")

    m = _manager(Spawner())
    with caplog.at_level("WARNING"):
        m._reset_world()
    m._handles = {}  # drop the hook before the un-nested call
    assert "spawn x: the world reset it needs was skipped" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING"):
        m._reset_world_for_spawn("spawn y")  # not nested: runs, no warning
    assert "skipped" not in caplog.text
