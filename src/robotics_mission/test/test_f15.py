"""Offline geometry, camera and trajectory regressions for F15."""
import unittest

import numpy as np
from robotics_control.f04_math import rotation
from robotics_mission.f15_core import (
    CAM, CENTER, command, measure, pose_of, ROUTE, R_CAM, tray_boxes,
)


class TestTray(unittest.TestCase):
    """Check all pocket boundaries and the simulated base loop."""

    def obj(self, offset):
        """Create a synthetic observation in the camera coordinates."""
        return dict(id=45, p=R_CAM.T @ (CENTER+offset-CAM), a=[0., 1., 0., -np.pi/2])

    def test_center(self):
        """Recover the support height and validate the low rails."""
        boxes = list(tray_boxes())
        self.assertEqual(len(boxes), 5)
        self.assertAlmostEqual(boxes[0][0][2]+boxes[0][1][2]/2+.03, CENTER[2])
        for p, size in boxes:
            self.assertLessEqual(abs(p[1])+size[1]/2, .17)
        uid, p, a = measure([self.obj([0, 0, 0])])
        self.assertEqual(uid, 45)
        np.testing.assert_allclose(p, CENTER)
        self.assertLess(a, .001)

    def test_missing(self):
        """Fail on loss, ambiguous cargo, changed identity or nonfinite data."""
        good = self.obj([0, 0, 0])
        for rows in [[], [good, good], [self.obj([np.nan, 0, 0])]]:
            with self.assertRaises(ValueError):
                measure(rows)
        with self.assertRaises(ValueError):
            measure([good], 44)

    def test_slip(self):
        """Reject a cube on the chassis, a displaced footprint and excess tilt."""
        for offset in [[.009, 0, 0], [0, -.009, 0], [0, 0, -.008], [0, 0, .01]]:
            with self.assertRaises(ValueError):
                measure([self.obj(offset)])
        tilted = self.obj([0, 0, 0])
        tilted['a'][-1] += .2
        with self.assertRaises(ValueError):
            measure([tilted])

    def test_guards(self):
        """Prevent leaving the test envelope or driving with an extended arm."""
        cal = dict(yaw_zero=0., yaw_sign=1)
        data = dict(gps=[0, 0, .297], imu=[0]*3, arm=[0]*5)
        for key, bad in [('arm', [.12]*5), ('gps', [.6, 0, .297]), ('imu', [0, 0, 1])]:
            with self.assertRaises(ValueError):
                pose_of('robot2', {**data, key: bad}, cal)

    def test_drive(self):
        """Verify the bounded wheel speeds and both yaw maneuvers."""
        mat = .012*np.array([[1., 1., 1., 1.], [-1., 1., 1., -1.], [-3., 3., -3., 3.]])
        pose = np.zeros(3)
        w = np.zeros(4)
        for goal in ROUTE:
            for _ in range(600):
                out, done = command(pose, goal, mat, w, .05)
                self.assertLessEqual(max(abs(out-w)), .075001)
                self.assertLessEqual(max(abs(out)), 1.45001)
                w = out
                body = mat @ w
                pose[:2] += rotation(pose[2]) @ body[:2]*.05
                pose[2] += body[2]*.05
                if done:
                    break
            self.assertTrue(done)


if __name__ == "__main__":
    unittest.main()
