"""Regression cases for terminal measured grasp acceptance."""
import unittest

import numpy as np
from robotics_control.f05_precision_math import grasp_gate


class TestPrecision(unittest.TestCase):
    """Use values taken from the reported timeout and adverse cases."""

    def setUp(self):
        """Set approximate measured orientation and exact logged positions."""
        self.values = [
            [0.0000093, -0.0132218, -0.0000028, 0.0006588, 0],
            [0.419881, -0.000002, -0.067116],
            [0.422559, -0.000005, -0.064046],
            [0.012822, 0, -0.999918],
            [-0.999918, 0, -0.012822],
            [0.421430, -0.000003, -0.075667],
            np.eye(3),
            0.06, 0.071, 0.016501,
        ]

    def test_logged_case(self):
        """Observed residual is small enough when grip geometry is valid."""
        ok, reason = grasp_gate(*self.values)
        self.assertTrue(ok, reason)

    def test_large_joint_error(self):
        """Do not accept a jam with large joint tracking error."""
        self.values[0][1] = -0.05
        self.assertFalse(grasp_gate(*self.values)[0])

    def test_misaligned_cube(self):
        """Do not close when live cube moved out of the open jaw."""
        self.values[5][0] += 0.014
        self.assertFalse(grasp_gate(*self.values)[0])

    def test_floor(self):
        """Reject insufficient exported collision clearance."""
        self.values[-1] = 0.001
        self.assertFalse(grasp_gate(*self.values)[0])

    def test_large_cartesian_error(self):
        """Reject a wrong TCP even with small joint errors."""
        self.values[2][2] += 0.02
        self.assertFalse(grasp_gate(*self.values)[0])

    def test_closed_gripper(self):
        """Reject a gripper that is not open enough."""
        self.values[-2] = 0.054
        self.assertFalse(grasp_gate(*self.values)[0])


if __name__ == '__main__':
    unittest.main()
