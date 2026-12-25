"""Navigation and handoff guards without a running simulator."""
import unittest

import numpy as np
from robotics_control.f04_math import rotation
from robotics_control.f06_math import transform
from robotics_mission.f09_core import AISLE, YAW
from robotics_mission.f10_core import DOCK
from robotics_mission.f11_core import output
from robotics_mission.f13_core import check_site, command, empty_check, guard


class TestF13(unittest.TestCase):
    """Check all empty lanes and forbid bad states."""

    def test_routes(self):
        """Converge on four slots with an ideal holonomic plant."""
        for i in range(1, 5):
            pose = np.array([-.95, AISLE, YAW])
            for y in (AISLE, DOCK):
                target = [output(i)[0], y]
                for _ in range(1000):
                    twist, done = command(pose, target)
                    if done:
                        break
                    pose[:2] += rotation(pose[2]) @ twist[:2]*.08
                self.assertTrue(done)
                self.assertLess(np.linalg.norm(pose[:2]-target), .0031)

    def test_empty(self):
        """A nearly closed or cube-sized aperture never authorizes crossing."""
        empty_check(np.zeros(5), .071)
        for gap in (.021, .052, .060, float('nan')):
            with self.assertRaises(ValueError):
                empty_check(np.zeros(5), gap)
        with self.assertRaises(ValueError):
            empty_check(np.ones(5), .071)

    def test_diagonal(self):
        """Block a diagonal crossing and the platform itself."""
        for end in ((.46, DOCK), (.46, 1.4), (.46, 2.51), (np.nan, 2.4)):
            with self.assertRaises(ValueError):
                guard((-.95, AISLE), end)

    def test_yaw(self):
        """Reject a wrong or invalid orientation."""
        for angle in (0., np.nan):
            with self.assertRaises(ValueError):
                command([-.95, AISLE, angle], [.46, AISLE])

    def test_site(self):
        """Check station and measured cube, including height."""
        frame = transform([.46, DOCK, .097], [0., 0., 0.], YAW)
        check_site(1, output(1), frame)
        for bad in (output(2), output(1)+[0., 0., .02], output(1)+[.012, 0., 0.]):
            with self.assertRaises(ValueError):
                check_site(1, bad, frame)
