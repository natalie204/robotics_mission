"""Regression cases for incremental closing and pre-lift verification."""
import unittest

import numpy as np
from robotics_control.f06_grip import closure_steps, contact_check


class TestF06Grip(unittest.TestCase):
    """Distinguish a cube grasp from empty closure and missed contact."""

    def setUp(self):
        """Use actual exported aperture limits for this gripper."""
        self.open = np.array([.025, .025])
        self.closed = np.zeros(2)
        self.command = np.array([.0145, .0145])
        self.grasped = np.array([.0195, .0195])

    def verdict(self, measured, gap, shift=0, delta=(0, 0, -.0186)):
        """Convenience for standard cube verification."""
        return contact_check(measured, self.command, self.open, self.closed,
                             gap, .06, delta, shift)[0]

    def test_steps(self):
        """Generate bounded steps, final free target aperture 50 mm."""
        steps = closure_steps(self.open, self.closed, self.open, .071, .021, .06)
        np.testing.assert_allclose(steps[-1], self.command, atol=1e-8)
        self.assertLessEqual(np.max(abs(np.diff(np.vstack([self.open, steps]), axis=0))),
                             .0015+1e-10)

    def test_valid_contact(self):
        """Both fingers stopped against cube with same-ID stable geometry."""
        self.assertTrue(self.verdict(self.grasped, .06))

    def test_actual_failure(self):
        """Reject the logged empty-closure result and 85 mm displacement."""
        self.assertFalse(self.verdict([0, 0], .021, .0853, (-.0853, 0, -.018)))

    def test_no_contact(self):
        """Free fingers following the narrower command are not a grasp."""
        self.assertFalse(self.verdict(self.command, .05))

    def test_single_contact(self):
        """One obstructed finger does not prove a two-sided grip."""
        self.assertFalse(self.verdict([.0145, .0245], .06))

    def test_displaced_cube(self):
        """Even correct aperture cannot approve a displaced cube."""
        self.assertFalse(self.verdict(self.grasped, .06, .02))
        self.assertFalse(self.verdict(self.grasped, .06, .005, (.008, 0, 0)))


if __name__ == '__main__':
    unittest.main()
