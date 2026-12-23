"""Offline checks for F05 target validation and feedback logic."""
import unittest

from robotics_control.f05_math import (
    endpoints, obstruction, reached, select_devices, validate_targets,
)


class TestF05(unittest.TestCase):
    """Validate joint and gripper helpers."""

    def setUp(self):
        """Create a synthetic bounded motor inventory."""
        names = [f'arm{i}' for i in range(1, 6)] + ['finger::left', 'finger::right']
        self.inventory = {'motors': [
            {'name': n, 'min': 0.0, 'max': 1.0 if n.startswith('arm') else 0.025,
             'wheel': False, 'position_sensor': True} for n in names]}
        self.arms, self.fingers, self.devices = select_devices(self.inventory)

    def test_select(self):
        """Discover both motor groups."""
        self.assertEqual(len(self.arms), 5)
        self.assertEqual(len(self.fingers), 2)

    def test_limits(self):
        """Reject invalid targets."""
        for value in (float('nan'), -0.01, 1.01):
            with self.assertRaises(ValueError):
                validate_targets({'arm1': value}, self.devices)

    def test_unknown(self):
        """Reject unregistered motors."""
        with self.assertRaises(ValueError):
            validate_targets({'wheel1': 0.1}, self.devices)

    def test_feedback(self):
        """Check feedback tolerance and missing joints."""
        self.assertTrue(reached({'arm1': 0.51}, {'arm1': 0.5}, 0.025))
        self.assertFalse(reached({}, {'arm1': 0.5}, 0.025))

    def test_endpoints(self):
        """Support independently reversed finger directions."""
        opened, closed = endpoints(self.fingers, self.devices, ['max', 'min'])
        left, right = self.fingers
        self.assertGreater(opened[left], closed[left])
        self.assertLess(opened[right], closed[right])

    def test_obstruction(self):
        """Empty closure is not a grasp; both fingers must be displaced."""
        opened, closed = endpoints(self.fingers, self.devices, ['max', 'min'])
        left, right = self.fingers
        self.assertFalse(obstruction(closed, closed, opened, closed))
        self.assertFalse(obstruction({left: 0.01}, closed, opened, closed))
        self.assertTrue(obstruction(
            {left: 0.01, right: 0.015}, closed, opened, closed))


if __name__ == '__main__':
    unittest.main()
