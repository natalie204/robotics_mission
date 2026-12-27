"""Reproduce the F19 dual return with staggered callbacks, without Webots."""
from contextlib import redirect_stdout
import io
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import f19_cargo as cargo
import f21_r1 as fix
from f21_r2 import robot2_feedback, DeckFeedback
import numpy as np
from robotics_control.f06_loaded_grip import LoadedGripReference, jaw_observation
from robotics_mission import f11_stability as grip
from robotics_mission import f17_ros as row

GOAL = (-.82, 2.39)
POSE = (-1.9973, 2.38657, -1.57652)


class Rig(fix.FloorFeedback, cargo.PairedCargo, row.Dual):
    """Use production recovery, tray, contact and jaw checks with artificial sensors."""

    def __init__(self):
        self.robot = 'robot1'
        self.cancelled = False
        self.count, self.fault = 1, None
        self.commands = []
        self.now = 10.
        self.n = 0
        self.gps_time = self.imu_time = self.now
        self.joint_time, self.vision_time = self.now-.000158474002, self.now-.360564784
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
        self.watch = object.__new__(row.Monitor)
        self.watch.node = self
        self.watch.expected = (41, 2)
        self.watch.record = dict(uid=41, epoch=2, samples=20, t=1.)
        self.watch.last = self.now
        self.ride = row.pair.Ride((41, 2), 53)
        self.pause = grip.Pause()
        self.matrix = np.eye(3, 4)

    def send(self, values):
        self.commands.append((self.n, max(abs(x) for x in values)))

    def count_publishers(self, topic):
        return self.count if topic == row.TRAY else int(topic != row.JOINTS)

    def update(self):
        self.now += .08
        self.watch.last = self.now
        self.watch.record['t'] += .08
        self.joint_time = self.vision_time = self.gps_time = self.imu_time = self.now

    def pose(self):
        if self.fault == 'stuck':
            return POSE
        if self.n >= 45:
            return (*GOAL, row.YAW)
        if self.n >= 32:
            return (-1.30, 2.38972, -1.57079)
        if self.n >= 22:
            return (-1.44429, 2.38972, -1.57079)
        if self.n >= 12:
            return (-1.96919, 2.38983, -1.57241)
        if self.n >= 2:
            return (-1.98918, 2.38989, -1.57473)
        return POSE

    def step(self, node, timeout_sec):
        self.n += 1
        self.update()
        if self.n in (2, 12, 22, 32):
            a, b = {2: (.0006, .3026), 12: (.0011, .3150),
                    22: (.0004, .2376), 32: (.0006, .3401)}[self.n]
            self.gps_time -= a
            self.imu_time -= b
        if self.n in (3, 13):
            self.vision_time -= .32269 if self.n == 3 else .34974
        if self.n == 4:
            if self.fault == 'epoch':
                self.watch.record['epoch'] += 1
            if self.fault == 'lost':
                self.objects.clear()
            if self.fault == 'slip':
                self.objects[53][0][0] += .005
            if self.fault == 'cancel':
                self.cancelled = True
        if self.fault == 'outage' and self.n > 2:
            self.imu_time = 9.
        if self.fault == 'tray' and self.n in (4, 5):
            self.watch.last = self.now-.61


class TestF21Pickup(unittest.TestCase):
    def setUp(self):
        self.nav = Rig()
        self.out = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(patch.object(row.time, 'monotonic', lambda: self.nav.now))
        self.enterContext(patch.object(row.rclpy, 'ok', return_value=True))
        self.enterContext(patch.object(row.rclpy, 'spin_once', self.nav.step, create=True))

    def test_log(self):
        n = self.nav
        self.assertTrue(np.allclose(n.leg(GOAL), GOAL))
        trace = self.out.getvalue()
        self.assertEqual(trace.count('F17 LOCALIZATION RECOVERED 3/3'), 4)
        self.assertIn('F21 R1 PROGRESS', trace)
        self.assertIn('total 4', trace)
        self.assertTrue(any(v for i,v in n.commands if 36 <= i < 45))
        for start in (2, 12, 22, 32):
            self.assertFalse(any(v for i,v in n.commands if start <= i <= start+3))

    def test_without_progress(self):
        self.nav.fault = 'stuck'
        with self.assertRaisesRegex(RuntimeError, 'without 50 mm progress'):
            self.nav.leg(GOAL)
        self.assertEqual(self.nav.commands[-1][1], 0.)

    def test_oscillation(self):
        g = fix.Progress(GOAL)
        g.observe((-1., 2.39))
        g.interrupted('skew', '')
        for x in [-1.25, -1.03, -1., -.96, -1.1, -1.]:
            g.observe((x, 2.39))
        self.assertEqual(g.blocked, 1)
        g.observe((-.94, 2.39))
        self.assertEqual(g.blocked, 0)

    def test_timeout(self):
        self.nav.fault = 'outage'
        with self.assertRaisesRegex(RuntimeError, 'timeout'):
            self.nav.leg(GOAL)
        self.assertFalse(any(v for i,v in self.nav.commands if i >= 2))

    def test_tray_late(self):
        self.nav.fault = 'tray'
        self.assertTrue(np.allclose(self.nav.leg(GOAL), GOAL))

    def test_epoch(self):
        self.nav.fault = 'epoch'
        with self.assertRaisesRegex(RuntimeError, 'interval changed'):
            self.nav.leg(GOAL)

    def test_lost(self):
        self.nav.fault = 'lost'
        with self.assertRaisesRegex(RuntimeError, 'MISSING'):
            self.nav.leg(GOAL)

    def test_slip(self):
        self.nav.fault = 'slip'
        with self.assertRaisesRegex(RuntimeError, 'SLIP'):
            self.nav.leg(GOAL)

    def test_cancel(self):
        self.nav.fault = 'cancel'
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            self.nav.leg(GOAL)

    def test_duplicate(self):
        self.nav.count = 2
        with self.assertRaisesRegex(RuntimeError, 'publishers=2'):
            self.nav.leg(GOAL)
        self.assertFalse(any(v for _,v in self.nav.commands))

    def test_scope(self):
        original, original2 = row.Dual, cargo.f18_ros.Dual
        with self.assertRaisesRegex(RuntimeError, 'injected'):
            with cargo.paired_cargo(), robot2_feedback(), fix.robot1_feedback():
                self.assertTrue(issubclass(row.Dual, fix.FloorFeedback))
                self.assertTrue(issubclass(row.Dual, cargo.PairedCargo))
                self.assertTrue(issubclass(cargo.f18_ros.Dual, DeckFeedback))
                raise RuntimeError('injected')
        self.assertIs(row.Dual, original)
        self.assertIs(cargo.f18_ros.Dual, original2)


if __name__ == '__main__':
    unittest.main()
