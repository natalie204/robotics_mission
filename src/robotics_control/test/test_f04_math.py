"""Offline regression tests for F04 math and planner."""
import math
import unittest

import numpy as np

from robotics_control.f04_math import (
    fit_matrix, plan, rotation, safe_point, safe_segment, velocity_to_goal,
    wheel_command, wrap,
)


class TestF04Math(unittest.TestCase):
    """Check coordinate math, calibration, path planning and convergence."""

    def setUp(self):
        self.matrix = np.array([
            [0.012, 0.012, 0.012, 0.012],
            [-0.012, 0.012, 0.012, -0.012],
            [-0.033, 0.033, -0.033, 0.033],
        ])

    def test_inverse(self):
        """Unsaturated twists round-trip through the measured matrix."""
        wanted = np.array([0.025, -0.01, 0.05])
        self.assertTrue(np.allclose(self.matrix @ wheel_command(self.matrix, wanted), wanted))

    def test_limit(self):
        """Saturation scales all wheels together."""
        cmd = wheel_command(self.matrix, [1.0, 0.3, 1.0])
        self.assertLessEqual(np.max(np.abs(cmd)), 2.0 + 1e-10)

    def test_fit_and_yaw_sign(self):
        """Synthetic observations recover the true sign and matrix."""
        for sign in (-1, 1):
            samples = []
            for yaw in (0.0, 0.7):
                for command in np.eye(4):
                    v = self.matrix @ command
                    end_yaw = yaw + v[2]
                    displacement = rotation((yaw + end_yaw) / 2) @ v[:2]
                    samples.append((command, (0, 0, sign * yaw),
                                    (*displacement, sign * end_yaw), 1.0))
            fitted, good = fit_matrix(samples, 0.0, sign)
            _, bad = fit_matrix(samples, 0.0, -sign)
            self.assertTrue(np.allclose(fitted, self.matrix))
            self.assertLess(good, bad)

    def test_wrap(self):
        """Yaw wrapping treats opposite ends of the interval continuously."""
        self.assertAlmostEqual(wrap(2 * math.pi + 0.1), 0.1)

    def test_platform_route(self):
        """R1 routes around, never through, the platform."""
        start = (-2.5, 0)
        route = plan('robot1', start, (2.5, 0))
        self.assertGreater(len(route), 1)
        for end in route:
            self.assertTrue(safe_segment('robot1', start, end))
            start = end

    def test_boundary(self):
        """Invalid goals and planned segments are rejected."""
        self.assertFalse(safe_point('robot2', (0.8, 0)))
        self.assertFalse(safe_segment('robot1', (-2.5, 0), (2.5, 0)))
        with self.assertRaises(ValueError):
            plan('robot2', (0, 0), (1, 0))
        with self.assertRaises(ValueError):
            plan('robot1', (-2.5, 0), (0, 0))

    def test_closed_loop_ideal_plant(self):
        """Navigation converges on an ideal holonomic plant around the platform."""
        pose = np.array([-2.5, 0.0, 0.0])
        target = (2.5, 0.0, 0.3)
        for _ in range(3000):
            twist, reached = velocity_to_goal('robot1', pose, target)
            if reached:
                break
            v = self.matrix @ wheel_command(self.matrix, twist)
            next_xy = pose[:2] + rotation(pose[2]) @ v[:2] * 0.1
            self.assertTrue(safe_segment('robot1', pose[:2], next_xy))
            pose[:2] = next_xy
            pose[2] = wrap(pose[2] + v[2] * 0.1)
        else:
            self.fail('Ideal plant failed to reach goal')


if __name__ == '__main__':
    unittest.main(verbosity=2)
