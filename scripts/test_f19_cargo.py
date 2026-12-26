"""Reproduce the F19 dual return with staggered callbacks, without Webots."""
from contextlib import redirect_stdout
import io
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import f19_cargo as cargo
import numpy as np
from robotics_control.f06_loaded_grip import LoadedGripReference, jaw_observation
from robotics_mission import f11_stability as grip
from robotics_mission import f17_ros as row

GOAL = (-.82, 2.39)
POSE = (-1.9973, 2.38657, -1.57652)


class Rig(cargo.PairedCargo, row.Dual):
    """Use production recovery, tray, contact and jaw checks with artificial sensors."""

    def __init__(self):
        self.robot = 'robot1'
        self.cancelled = False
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
        return int(topic != row.JOINTS)

    def pose(self):
        return POSE if self.n < 8 else (*GOAL, row.YAW)

    def update(self):
        self.now += .08
        self.watch.last = self.now
        self.watch.record['t'] += .08
        self.joint_time = self.vision_time = self.gps_time = self.imu_time = self.now

    def step(self, node, timeout_sec):
        self.update()
        self.n += 1
        if self.n == 1:
            self.imu_time -= .3867
        if self.n in (2, 3):
            self.vision_time = self.now-.360564784
            self.joint_time = self.now-(.3875 if self.n == 2 else .000158474002)


class TestCargo(unittest.TestCase):
    def setUp(self):
        self.nav = Rig()
        self.enterContext(redirect_stdout(io.StringIO()))
        for item in (patch.object(row.time, 'monotonic', lambda: self.nav.now),
                     patch.object(row.rclpy, 'ok', return_value=True),
                     patch.object(row.rclpy, 'spin_once', self.nav.step)):
            item.start()
            self.addCleanup(item.stop)

    def test_exact_gap(self):
        n = self.nav
        with self.assertRaisesRegex(RuntimeError, 'stale/unpaired'):
            row.Dual.monitor(n, n.now, None)
        self.assertTrue(n.monitor(n.now, None))
        self.assertEqual(n.commands[-1][1], 0.)
        n.update()
        self.assertFalse(n.monitor(n.now, None))
        self.assertEqual(n.ride.frames, 0)

    def test_recovery_and_route(self):
        n = self.nav
        xy = n.leg(GOAL)
        self.assertTrue(np.allclose(xy, GOAL))
        moving = [i for i, v in n.commands if v]
        self.assertTrue(moving)
        self.assertGreater(min(moving), 6)
        self.assertEqual(n.commands[-1][1], 0.)

    def test_travel_three_new_pairs(self):
        n = self.nav
        self.assertTrue(n.monitor(n.now, POSE))
        n.update()
        for _ in range(8):
            self.assertTrue(n.monitor(n.now, POSE))
        self.assertEqual(n._pairs, 1)
        for _ in range(2):
            n.update()
            self.assertTrue(n.monitor(n.now, POSE))
        self.assertEqual(n.ride.frames, 0)
        n.update()
        self.assertFalse(n.monitor(n.now, POSE))
        self.assertEqual(n.ride.frames, 1)

    def test_missing_uid(self):
        self.nav.objects.clear()
        with self.assertRaisesRegex(RuntimeError, 'MISSING'):
            self.nav.monitor(self.nav.now, None)

    def test_dropped_tray(self):
        self.nav.watch.record['epoch'] += 1
        with self.assertRaisesRegex(RuntimeError, 'interval changed'):
            self.nav.monitor(self.nav.now, None)

    def test_real_slip(self):
        n = self.nav
        n.monitor(n.now, None)
        n.update()
        n.objects[53][0][0] += .005
        with self.assertRaisesRegex(RuntimeError, 'SLIP'):
            n.monitor(n.now, None)

    def test_contact_lost(self):
        n = self.nav
        n.monitor(n.now, None)
        n.update()
        n.joints['l'] = n.joints['r'] = .014
        with self.assertRaisesRegex(RuntimeError, 'CONTACT LOST'):
            n.monitor(n.now, None)

    def test_timeout(self):
        n = self.nav
        self.assertTrue(n.monitor(n.now, None))
        n.now += 3.01
        n.watch.last = n.joint_time = n.now
        with self.assertRaisesRegex(RuntimeError, 'timeout'):
            n.monitor(n.now, None)
        self.assertFalse(any(v for i, v in n.commands))

    def test_scope(self):
        modules = (cargo.f17_ros, cargo.f18_ros, cargo.f19_ros)
        originals = [m.Dual for m in modules]
        with self.assertRaisesRegex(ValueError, 'test'):
            with cargo.paired_cargo():
                for module, base in zip(modules, originals):
                    self.assertTrue(issubclass(module.Dual, base))
                    self.assertIs(module.Dual.monitor, cargo.PairedCargo.monitor)
                raise ValueError('test')
        self.assertEqual(originals, [m.Dual for m in modules])


if __name__ == '__main__':
    unittest.main(verbosity=2)
