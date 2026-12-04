"""The shared world-reset notification: user vs internal resets, and
failure isolation between hooks."""

from types import SimpleNamespace

from isaac_module.sim_manager import SimManager


class _Hook:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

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
    m.reset()
    assert h.calls == [True]
