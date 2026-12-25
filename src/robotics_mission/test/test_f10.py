"""Platform delivery geometry and refusal tests."""
import unittest

import numpy as np
from robotics_control.f04_math import rotation
from robotics_mission.f09_core import AISLE, YAW
from robotics_mission.f10_core import DOCK, EDGE, TOP, route, slot, steer, verify


class TestF10(unittest.TestCase):
    """Use reported F09 positions, permutations and invalid placements."""

    def test_spacing(self):
        """Keep all cube corners on the deck and away from the center."""
        for i in range(1, 5):
            x, y, z = slot(i)
            self.assertTrue(-EDGE+.04 < x < -.04 and y < EDGE-.04)
            self.assertAlmostEqual(z, TOP+.03)
            for j in range(1, i):
                self.assertGreater(np.linalg.norm(slot(i)-slot(j)), .12)

    def test_carry(self):
        """Each row position must reach each slot using the corridor."""
        for i in range(1, 5):
            for x in (-3., -2.5, -2., -1.5):
                p = np.array([x+.003, 2.224, YAW+.008])
                for goal in route(dict(index=i, goal=[x, 2.22])):
                    for _ in range(1200):
                        v, arrived = steer(p, goal)
                        if arrived:
                            break
                        p[:2] += rotation(p[2]) @ v[:2]*.1
                        p[2] += .1*v[2]
                    self.assertTrue(arrived)
                self.assertLess(np.linalg.norm(p[:2]-[slot(i)[0], DOCK]), .0051)

    def test_unsafe(self):
        """Never drive through the row, platform guard or center."""
        for target in [(-2., 1.), (-.6, 1.65), (.1, AISLE)]:
            with self.assertRaises(ValueError):
                steer([target[0] if target[0] < 0 else -.6, AISLE, YAW], target)
        for yaw in (0., np.nan):
            with self.assertRaises(ValueError):
                steer([-.7, AISLE, yaw], [-.7, DOCK])

    def test_verified(self):
        """A flat cube may have rolled onto a different face."""
        verify(1, 41, 41, slot(1)+[0, 0, .003], np.eye(3))
        verify(1, 41, 41, slot(1), np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]]), True)

    def test_reject(self):
        """A misplaced, tilted, missing or different cube must block."""
        for uid, xyz, r in [(47, slot(1), np.eye(3)), (41, slot(2), np.eye(3)),
                            (41, slot(1)-[0, 0, .20], np.eye(3)),
                            (41, slot(1)+[0, 0, .01], np.eye(3)),
                            (41, slot(1), rotation_3d(.24)),
                            (41, slot(1)*np.nan, np.eye(3))]:
            with self.assertRaises(RuntimeError):
                verify(1, 41, uid, xyz, r, True)


def rotation_3d(angle):
    """Construct a tilted cube."""
    r = np.eye(3)
    r[1:, 1:] = rotation(angle)
    return r


if __name__ == '__main__':
    unittest.main()
