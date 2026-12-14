import pytest

from isaac_module.sim_manager import SimManager, _arm_usd_spawn


def test_changed_spawn_config_fails_instead_of_running_stale():
    sim = SimManager()
    first = sim._cached_handle("arm", "arm", {"usd_path": "/a.usd"}, object)

    # runtime-only keys reuse the handle
    same = sim._cached_handle(
        "arm", "arm", {"usd_path": "/a.usd", "kinematics_url": "k.urdf"}, object
    )
    assert same is first

    with pytest.raises(ValueError, match="requires a module restart to change: usd_path"):
        sim._cached_handle("arm", "arm", {"usd_path": "/b.usd"}, object)


def test_arm_takeover_compares_resolved_usd_and_base():
    sim = SimManager()
    loaded = _arm_usd_spawn("/pkg-0.1.0/arm.usd", {"position": [0, 0, 0]})
    assert not sim._spawn_changes(
        loaded, _arm_usd_spawn("/pkg-0.1.0/arm.usd", {"position": [0, 0, 0], "speed": 1})
    )
    assert sim._spawn_changes(
        loaded, _arm_usd_spawn("/pkg-0.1.1/arm.usd", {"position": [0, 0, 0.1]})
    ) == {"usd", "position"}


def test_logging_that_kit_disables_is_put_back():
    import logging.config

    from viam.logging import getLogger

    from isaac_module.sim_manager import _logging_snapshot, _restore_logging

    logger = getLogger("viam-isaac-sim.test")
    handlers = list(logger.handlers)
    before = _logging_snapshot()
    # what a library's dictConfig does to every logger it doesn't name
    logging.config.dictConfig({"version": 1})
    logging.disable(logging.WARNING)
    assert logger.disabled

    _restore_logging(before)

    assert not logger.disabled
    assert logger.handlers == handlers
    assert logging.root.manager.disable == before[0]


def test_module_log_handler_closed_by_kit_is_rebuilt():
    import logging.config
    import threading

    import viam.logging

    from isaac_module.sim_manager import LOGGER, _logging_snapshot, _restore_logging

    received = threading.Event()

    class Parent:
        async def log(self, name, level, time, message, stack):
            if "after kit" in message:
                received.set()

    viam.logging.setParent(Parent())
    try:
        before = _logging_snapshot()
        handler = LOGGER.handlers[0]
        # kit's boot: dictConfig closes every handler, stopping viam's send thread
        logging.config.dictConfig({"version": 1, "disable_existing_loggers": False})
        assert not handler._worker._thread.is_alive()

        _restore_logging(before)
        LOGGER.info("after kit")

        assert received.wait(timeout=5)
    finally:
        worker = LOGGER.handlers[0]._worker
        viam.logging._MODULE_PARENT = None
        viam.logging._addHandlers(viam.logging.LOGGERS.values())
        worker.stop()
        viam.logging._SingletonEventLoopThread._instance = None
