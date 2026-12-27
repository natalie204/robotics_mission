"""Test the F21 robot2 hold with controlled callback timing, without Webots."""
from contextlib import redirect_stdout
import io
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import f19_cargo as cargo
import f21_r2 as fix
import numpy as np
from robotics_control.f06_loaded_grip import LoadedGripReference, jaw_observation
from robotics_mission import f11_stability as grip
from robotics_mission import f18_ros as deck

GOAL = (-.809, .43)
POSE = (-.82316, .44924, 1.55248)


class Rig(fix.DeckFeedback, cargo.PairedCargo, deck.Dual):
    """Use production recovery, tray, contact and jaw checks with artificial sensors."""

    def __init__(self):
        self.robot = 'robot2'
        self.cancelled = False
        self.count, self.fault = 1, None
        self.commands = []
        self.now = 10.
        self.n = 0
        self.gps_time = self.imu_time = self.now
        self.joint_time = self.vision_time = self.now
        self.joints = dict(a=0., b=0., c=0., d=0., e=0., l=.0155, r=.0155)
        self.objects = {53: (np.zeros(3), np.eye(3))}
        model = NS(arms=list('abcde'), fingers=['l', 'r'], closed=np.zeros(2),
                   fk=lambda q: (np.zeros(3), np.array([0., 0., -1.]), np.array([1., 0., 0.])),
                   gap=lambda q, f: .021+sum(f),
                   pad_frames=lambda q, f: (np.zeros((2, 3)), np.array([1., 0., 0.])))
        f = np.full(2, .0155)
        obs = jaw_observation(model, np.zeros(5), f, *self.objects[53], .06)
        evidence = grip.ContactEvidence(np.full(2, .014), f, np.ones(2), .052, .06)
        self.payload = dict(uid=53, model=model, q=np.zeros(5), size=.06,
                            loaded_grip=LoadedGripReference(53, evidence, obs, obs))
        self.watch = object.__new__(deck.Monitor)
        self.watch.node = self
        self.watch.expected = (41, 2)
        self.watch.record = dict(uid=41, epoch=2, samples=20, t=1.)
        self.watch.last = self.now
        self.ride = deck.pair.Ride((41, 2), 53)
        self.pause = grip.Pause()
        self.matrix = np.eye(3, 4)

    def send(self, values):
        self.commands.append((self.n, max(abs(x) for x in values)))

    def count_publishers(self, topic):
        return self.count if topic == deck.TRAY else int(topic != deck.JOINTS)

    def pose(self):
        return POSE if self.n < 10 else (*GOAL, deck.deck.NORTH)

    def update(self):
        self.now += .08
        self.watch.last = self.now
        self.watch.record['t'] += .08
        self.joint_time = self.vision_time = self.gps_time = self.imu_time = self.now

    def step(self, node, timeout_sec):
        self.n += 1
        self.update()
        if self.n == 1:
            self.gps_time = self.now-.4483
            self.imu_time = self.now-.4464
            self.joint_time, self.vision_time = self.now-.4776, self.now-.49
            self.watch.last = self.now-.2186
        if self.n == 2:
            self.gps_time, self.imu_time = self.now-.48, self.now-.479
            self.joint_time, self.vision_time = self.now-.55946, self.now-.63155
            self.watch.last = self.now-.32
        if self.n in (3, 4):
            self.watch.last = self.now-.61
        if self.fault == 'timeout':
            self.watch.last = 9.
        if self.fault == 'lost' and self.n == 4:
            self.watch.record['epoch'] += 1
        if self.fault == 'cancel' and self.n == 3:
            self.cancelled = True


class TestDeckFeedback(unittest.TestCase):
    def setUp(self):
        self.nav = Rig()
        self.out = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(deck.time, 'monotonic', lambda: self.nav.now))
        self.enterContext(patch.object(deck.rclpy, 'ok', return_value=True))
        self.enterContext(patch.object(deck.rclpy, 'spin_once', self.nav.step, create=True))

    def test_log_second_hold(self):
        n = self.nav
        self.assertTrue(np.allclose(n.leg(GOAL), GOAL))
        trace = self.out.getvalue()
        self.assertIn('F19 CARGO HOLD', trace)
        self.assertIn('F21 R2 TRAY HOLD', trace)
        self.assertIn('F18 LOCALIZATION RECOVERED 3/3', trace)
        self.assertGreaterEqual(min(i for i, v in n.commands if v), 8)
        self.assertEqual(n.commands[-1][1], 0.)

    def test_delay_in_transit(self):
        n = self.nav
        n.watch.last -= .60
        self.assertTrue(n.monitor(n.now, POSE))
        for _ in range(3):
            n.update()
            self.assertTrue(n.monitor(n.now, POSE))
        self.assertIn('F21 R2 TRAY RECOVERED 3/3', self.out.getvalue())
        self.assertEqual(n.ride.frames, 0)
        n.update()
        self.assertFalse(n.monitor(n.now, POSE))
        self.assertEqual(n.ride.frames, 1)

    def test_repeated_tray(self):
        n = self.nav
        n.watch.last -= .60
        self.assertTrue(n.monitor(n.now, POSE))
        n.update()
        fixed = n.watch.last
        for _ in range(5):
            n.update()
            n.watch.last = fixed
            self.assertTrue(n.monitor(n.now, POSE))
        self.assertEqual(n._tray_gate.good, 1)
        self.assertEqual(n.ride.frames, 0)

    def test_no_publisher(self):
        self.nav.count = 0
        with self.assertRaisesRegex(RuntimeError, 'publisher'):
            self.nav.monitor(self.nav.now, POSE)

    def test_two_publishers(self):
        self.nav.count = 2
        with self.assertRaisesRegex(RuntimeError, 'publisher'):
            self.nav.monitor(self.nav.now, None)

    def test_epoch(self):
        self.nav.fault = 'lost'
        with self.assertRaisesRegex(RuntimeError, 'interval changed'):
            self.nav.leg(GOAL)
        self.assertFalse(any(v for i, v in self.nav.commands))

    def test_timeout(self):
        self.nav.fault = 'timeout'
        with self.assertRaisesRegex(RuntimeError, 'timeout'):
            self.nav.leg(GOAL)
        self.assertFalse(any(v for i, v in self.nav.commands))

    def test_slip_during_hold(self):
        self.nav.watch.last -= .6
        self.nav.objects[53][0][0] += .005
        with self.assertRaisesRegex(RuntimeError, 'SLIP'):
            self.nav.monitor(self.nav.now, None)

    def test_contact_lost(self):
        self.nav.watch.last -= .6
        self.nav.joints['l'] = self.nav.joints['r'] = .014
        with self.assertRaisesRegex(RuntimeError, 'CONTACT LOST'):
            self.nav.monitor(self.nav.now, POSE)

    def test_missing_held_cube(self):
        self.nav.objects.clear()
        with self.assertRaisesRegex(RuntimeError, 'missing held cube'):
            self.nav.monitor(self.nav.now, POSE)

    def test_cancel(self):
        self.nav.fault = 'cancel'
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            self.nav.leg(GOAL)
        self.assertFalse(any(v for i, v in self.nav.commands))

    def test_scope(self):
        original = deck.Dual
        with self.assertRaisesRegex(RuntimeError, 'test'):
            with cargo.paired_cargo(), fix.robot2_feedback():
                self.assertTrue(issubclass(deck.Dual, fix.DeckFeedback))
                self.assertTrue(issubclass(deck.Dual, cargo.PairedCargo))
                raise RuntimeError('test')
        self.assertIs(deck.Dual, original)


if __name__ == '__main__':
    unittest.main()
