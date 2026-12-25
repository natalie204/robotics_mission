"""Offline regression tests for mobile manipulation coordinates and monitoring."""
import unittest

import numpy as np
from robotics_control.f06_math import (
    check_leg, held_consistent, station, to_base, to_world, transform,
)


class TestF06(unittest.TestCase):
    """Check coordinate math, bounded legs and loss detection."""

    def test_roundtrip(self):
        """World/base transform roundtrips with nonzero tilt and heading."""
        frame = transform([-2.5, .2, .10], [.02, -.03, .4], .4)
        p = [.42, -.1, -.07]
        np.testing.assert_allclose(to_base(to_world(p, frame), frame), p, atol=1e-9)

    def test_station(self):
        """Compute correct approach position at arbitrary fixed heading."""
        np.testing.assert_allclose(station([-2.08, 0], [.42, 0], 0), [-2.5, 0])
        np.testing.assert_allclose(station([0, .42], [.42, 0], np.pi/2), [0, 0],
                                   atol=1e-9)

    def test_short_transport(self):
        """Both nominal transport legs are legal in F04."""
        check_leg('robot1', [-2.5, 0, 0], [-2.5, -.30, 0], True)
        check_leg('robot2', [0, 0, 0], [0, -.25, 0], True)

    def test_invalid_leg(self):
        """Reject long, cross-center and out-of-platform legs."""
        for robot, start, end in [
            ('robot1', [-2.5, 0, 0], [2.5, 0, 0]),
            ('robot2', [0, 0, 0], [.8, 0, 0]),
            ('robot1', [-2.5, 0, 0], [-2.5, -.8, 0]),
            ('robot1', [-2.5, 0, 0], [-2.5, -.2, .5]),
        ]:
            with self.assertRaises(ValueError):
                check_leg(robot, start, end, True)

    def test_payload(self):
        """Reject grip loss, changed joint position, or displaced cube."""
        q = np.zeros(5)
        p = np.array([.42, 0, .03])
        self.assertTrue(held_consistent(q, q, .06, .06, p, p))
        self.assertFalse(held_consistent(q, q, .021, .06, p, p))
        self.assertFalse(held_consistent(q+.1, q, .06, .06, p, p))
        self.assertFalse(held_consistent(q, q, .06, .06, p+[0, 0, -.1], p))


if __name__ == '__main__':
    unittest.main()
