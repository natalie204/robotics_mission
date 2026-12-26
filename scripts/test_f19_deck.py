"""Simulate ROS messages and time without starting a Node, Webots, or any motors."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import f19_deck as sync
import numpy as np


class Rig(sync.Approach):
    """Use real callbacks and navigation math, with in-memory feedback and commands."""

    def __init__(self):
        self.robot = 'robot2'
        self.payload = None
        self.calibration = dict(yaw_zero=0., yaw_sign=1, wheel_order=list(range(4)))
        self.inventory = self.calibration.copy()
        self.matrix = np.eye(3, 4)
        self.source = [-1]*3
        self.cancelled = False
        self.commands = []
        self.now = 10.
        self.n = 0
        self.sequence = 10
        self.block = False
        self.yaw = 0.
        self.feedback()

    def feedback(self):
        h = NS(stamp=NS(sec=self.sequence//10, nanosec=self.sequence % 10*100000000))
        self.on_gps(NS(header=h, point=NS(x=0., y=0., z=.297)))
        self.on_imu(NS(header=h, vector=NS(x=0., y=0., z=self.yaw)))
        self.on_motor_state(NS(header=h, name=[f'arm{i}' for i in range(1, 6)],
                               position=[0.]*5))

    def count_publishers(self, topic):
        return int(topic == sync.platform.WHEELS)+int(self.block)

    def send(self, values):
        self.commands.append((self.n, max(abs(x) for x in values)))

    def step(self, node, timeout_sec):
        self.now += .025
        self.n += 1
        if self.n == 1:
            self.gps_time = self.now
            self.imu_time = self.now-.344
            return
        if self.n % 4 == 0:
            self.sequence += 1
            if self.n >= 20:
                self.yaw = sync.deck.NORTH
            self.feedback()


class TestDeck(unittest.TestCase):
    def setUp(self):
        self.nav = NS(now=10.)
        for item in (patch.object(sync.time, 'monotonic', lambda: self.nav.now),
                     patch.object(sync.rclpy, 'ok', return_value=True),
                     patch.object(sync.rclpy, 'spin_once', side_effect=lambda *a, **k: self.step(*a, **k)),
                     patch.object(sync, 'say')):
            item.start()
            self.addCleanup(item.stop)
        self.nav = Rig()
        self.step = self.nav.step

    def test_exact_gap_and_resume(self):
        self.nav.travel((0., 0.))
        nonzero = [i for i, v in self.nav.commands if v]
        self.assertTrue(nonzero)
        self.assertGreater(min(nonzero), 12)
        self.assertEqual(self.nav.commands[0], (1, 0.))
        self.assertEqual(self.nav.commands[-1][1], 0.)
        self.assertIn('F19 R2 RESUME', [call.args[0] for call in sync.say.call_args_list])

    def test_separate_callbacks(self):
        def separate(node, timeout_sec):
            node.now += .025
            node.n += 1
            header = NS(stamp=NS(sec=2, nanosec=(node.n//12)*300000000))
            if node.n % 12 == 0:
                node.on_gps(NS(header=header, point=NS(x=0., y=0., z=.297)))
            if node.n % 12 == 1:
                node.on_imu(NS(header=header, vector=NS(x=0., y=0., z=0.)))
            if node.n % 12 == 2:
                node.on_motor_state(NS(header=header, name=list(node.joints),
                                       position=[0.]*5))
        self.step = separate
        self.nav.n = 11
        self.nav.recover((0., 0.), 20., 'test', 1)
        self.assertEqual(self.nav.n, 38)
        self.assertFalse(any(v for i, v in self.nav.commands))

    def test_no_imu(self):
        def missing(node, timeout_sec):
            node.now += .025
            node.gps_time = node.now
            node.imu_time = node.now-.344
        self.step = missing
        with self.assertRaisesRegex(RuntimeError, 'recovery timeout'):
            self.nav.travel((0., 0.))
        self.assertTrue(self.nav.commands)
        self.assertTrue(all(v == 0. for i, v in self.nav.commands))
        self.assertLess(self.nav.now, 14.1)

    def test_duplicates_cannot_resume(self):
        def duplicate(node, timeout_sec):
            node.step(node, timeout_sec)
            if node.n > 1:
                node.source[:] = [1_000_000_000]*3
        self.step = duplicate
        with self.assertRaisesRegex(RuntimeError, 'recovery timeout'):
            self.nav.travel((0., 0.))
        self.assertFalse(any(v for i, v in self.nav.commands))

    def test_ownership_during_hold(self):
        def competing(node, timeout_sec):
            node.step(node, timeout_sec)
            node.block = node.n == 2
        self.step = competing
        with self.assertRaisesRegex(RuntimeError, 'competing'):
            self.nav.travel((0., 0.))
        self.assertFalse(any(v for i, v in self.nav.commands))

    def test_tilt_even_if_stale(self):
        self.nav.imu = (.26, 0., 0.)
        with self.assertRaisesRegex(RuntimeError, 'tilt'):
            self.nav.travel((0., 0.))

    def test_unstowed_arm(self):
        self.nav.joints['arm3'] = .11
        with self.assertRaisesRegex(RuntimeError, 'not stowed'):
            self.nav.travel((0., 0.))

    def test_no_payload(self):
        with self.assertRaisesRegex(RuntimeError, 'empty robot2'):
            sync.drive([(0., 0.)], payload={'uid': 41})

    def test_scope_and_restoration(self):
        original = sync.two.drive
        with self.assertRaisesRegex(RuntimeError, 'test exit'):
            with sync.empty_approach():
                self.assertIs(sync.platform.two.drive, sync.drive)
                self.assertIs(sync.platform.two.observe, sync.two.observe)
                self.assertIs(sync.two.drive, original)
                raise RuntimeError('test exit')
        self.assertIs(sync.platform.two, sync.two)
        self.assertIs(sync.two.drive, original)


if __name__ == '__main__':
    unittest.main(verbosity=2)
