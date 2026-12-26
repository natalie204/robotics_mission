"""F20 regression checks with controlled ROS callback timing and no actuators."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import f20_motion as motion
import numpy as np


class Rig:
    """Use the F20 drive loop and the F17 tray and recovery guards."""
    feedback = motion.Floor.feedback
    leg20 = motion.Floor.leg20

    def __init__(self):
        self.now, self.tick = 10., 0
        self.stops, self.sent = [], []
        self.count, self.fault = 1, None
        self.payload = {'uid': 53}
        self.robot = 'robot1'
        self.gps = [2.65, 2.39, .097]
        self.matrix = None
        self.objects = {53: object()}
        self.watch = object.__new__(motion.first.Monitor)
        self.watch.node, self.watch.expected = self, None
        self.watch.record = dict(uid=None, t=1., epoch=4, samples=0)
        self.watch.last = self.now-.36
        self.checked = []

    def step(self, node, timeout_sec):
        self.tick += 1
        self.now += .10
        t = self.now
        self.gps_time = t-.460 if self.tick == 1 else t
        self.imu_time = t-.4593 if self.tick == 1 else t
        self.joint_time = self.vision_time = t
        if self.tick >= 3 and self.fault != 'timeout':
            self.watch.last = t
            self.watch.record['t'] += .10
        if self.fault == 'frozen':
            self.vision_time = 10.1

    def count_publishers(self, topic):
        assert topic == motion.first.TRAY
        return self.count

    def ownership(self):
        pass

    def stop(self):
        self.stops.append(self.tick)

    def send(self, wheels):
        self.sent.append(self.tick)

    def pose(self):
        return np.array([2.65, 2.39, -1.57])

    def monitor(self, now, pose):
        self.watch.verify()
        if self.fault == 'slip':
            raise RuntimeError('SLIP')
        self.checked.append(self.tick)
        return False

    def run(self):
        ros = NS(ok=lambda: True, spin_once=self.step)
        with patch.object(motion, 'rclpy', ros), patch.object(motion, 'say'), \
                patch.object(motion.time, 'monotonic', lambda: self.now), \
                patch.object(motion.floor, 'steer', return_value=(np.zeros(3), True)), \
                patch.object(motion.grip, 'ramp', return_value=np.zeros(4)), \
                patch.object(motion, 'wheel_command', return_value=np.zeros(4)):
            self.leg20((2.65, -1.12), None)


class TestFeedback(unittest.TestCase):
    def setUp(self):
        self.r = Rig()

    def test_delayed_tray(self):
        self.r.run()
        self.assertEqual(self.r.checked[:3], [3, 4, 5])
        self.assertEqual(self.r.sent[0], 6)
        self.assertTrue(set(range(1, 6)).issubset(self.r.stops))

    def test_timeout(self):
        self.r.fault = 'timeout'
        with self.assertRaisesRegex(RuntimeError, 'timeout.*tray_ms='):
            self.r.run()
        self.assertFalse(self.r.sent)

    def test_duplicate(self):
        self.r.count = 2
        with self.assertRaisesRegex(RuntimeError, 'publishers=2'):
            self.r.run()
        self.assertFalse(self.r.sent)

    def test_no_publisher(self):
        self.r.count = 0
        with self.assertRaisesRegex(RuntimeError, 'publishers=0'):
            self.r.run()
        self.assertFalse(self.r.sent)

    def test_unexpected_cube(self):
        self.r.watch.record['uid'] = 41
        with self.assertRaisesRegex(ValueError, 'empty tray'):
            self.r.run()
        self.assertFalse(self.r.sent)

    def test_epoch_change(self):
        self.r.watch.expected = (41, 3)
        self.r.watch.record.update(uid=41, samples=9)
        with self.assertRaisesRegex(RuntimeError, 'interval changed'):
            self.r.run()
        self.assertFalse(self.r.sent)

    def test_repeated_frame(self):
        self.r.fault = 'frozen'
        with self.assertRaisesRegex(RuntimeError, 'timeout'):
            self.r.run()
        self.assertFalse(self.r.sent)

    def test_slip(self):
        self.r.fault = 'slip'
        with self.assertRaisesRegex(RuntimeError, 'SLIP'):
            self.r.run()
        self.assertFalse(self.r.sent)


if __name__ == '__main__':
    unittest.main()
