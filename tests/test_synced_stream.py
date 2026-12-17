import threading
from unittest.mock import Mock

import pytest

from isaac_module.sim_manager import ArmHandle, IsaacGripperHandle, SimManager


class ManualPhysics(SimManager):
    def __init__(self):
        self.arm = Mock(spec=ArmHandle)
        self.jaw = Mock(spec=IsaacGripperHandle)
        self.arm.joint_names.return_value = ('joint',)
        self.arm.get_joint_positions.side_effect = [[0.0], [0.04], [-0.01]]
        self.jaw.jaw_limits.return_value = (0.0, 0.8)
        self.jaw.get_jaw.side_effect = [0.4, 0.8]
        self._handles = {'arm': ({}, self.arm), 'jaw': ({}, self.jaw)}
        self._joint_and_gripper_stream_active = False
        self.callbacks = {}
        self.now = 0.0
        self.reset_during_stream = False

    def _require_booted(self):
        pass

    def is_playing(self):
        return True

    def sim_time_s(self):
        return self.now

    def _add_step_callback(self, key, fn):
        self.callbacks[key] = fn

    def _remove_step_callback(self, key):
        del self.callbacks[key]

    def run(self, fn, timeout=30.0):
        result = fn()
        if self.callbacks:
            for time in (0.0, 1 / 120, 1 / 15, 2 / 15):
                self.now = time
                for callback in list(self.callbacks.values()):
                    callback(1 / 120)
                if time == 0.0 and self.reset_during_stream:
                    self._reset_epoch += 1
        return result


def test_stream_uses_measured_pose_and_reads_after_each_target():
    sim = ManualPhysics()
    first, second = sim.stream_joint_and_gripper('arm', 'jaw', [
        {'joint_deltas': [0.1], 'percent_open': 0.5},
        {'joint_deltas': [-0.06], 'percent_open': 0.0},
    ], threading.Event())
    assert [first['sim_time_s'], second['sim_time_s']] == pytest.approx([0, 1 / 15])
    assert second['joint_targets'] == pytest.approx([-0.02])
    assert second['measured_joint_positions'] == [-0.01]
    assert [first['measured_percent_open'], second['measured_percent_open']] == [0.5, 0.0]
    assert [call.args[0] for call in sim.jaw.set_jaw.call_args_list] == [0.4, 0.8]
    assert not sim.callbacks


def test_stream_supports_absolute_joint_positions():
    sim = ManualPhysics()
    first, second = sim.stream_joint_and_gripper('arm', 'jaw', [
        {'joint_positions': [0.25], 'percent_open': 1.0},
        {'joint_positions': [-0.15], 'percent_open': 0.0},
    ], threading.Event())
    assert [first['joint_targets'], second['joint_targets']] == [[0.25], [-0.15]]
    assert [call.args[0] for call in sim.jaw.set_jaw.call_args_list] == [0.0, 0.8]


def test_reset_interrupts_remaining_actions():
    sim = ManualPhysics()
    sim.reset_during_stream = True
    action = {'joint_deltas': [0.1], 'percent_open': 0.5}
    with pytest.raises(RuntimeError, match='simulation reset'):
        sim.stream_joint_and_gripper('arm', 'jaw', [action, action], threading.Event())
    sim.arm.set_joint_targets.assert_called_once_with([0.1])
    sim.jaw.set_jaw.assert_called_once_with(0.4)
    assert not sim.callbacks


@pytest.mark.parametrize('invalid', [
    {'joint_deltas': [float('nan')], 'percent_open': 0.5},
    {'joint_deltas': [0.1], 'percent_open': 1.1},
    {'joint_deltas': [0.1, 0.2], 'percent_open': 0.5},
])
def test_invalid_later_action_does_not_apply_first(invalid):
    sim = ManualPhysics()
    with pytest.raises(ValueError):
        sim.stream_joint_and_gripper('arm', 'jaw', [
            {'joint_deltas': [0.1], 'percent_open': 0.5}, invalid,
        ], threading.Event())
    sim.arm.set_joint_targets.assert_not_called()
    sim.jaw.set_jaw.assert_not_called()
