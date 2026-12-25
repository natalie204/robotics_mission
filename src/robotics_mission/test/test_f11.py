"""Offline R2 deck navigation, inventory, and delivery tests."""
import unittest

import numpy as np
from robotics_control.f04_math import rotation
from robotics_mission.f10_core import slot
from robotics_mission.f11_core import (
    LANE, NORTH, check_position, confirm_lift, delivery_base, legs, match, output,
    pickup_base, steer, valid_site,
)


class TestF11(unittest.TestCase):
    """Cover both deck edges and sensor rejection paths."""

    def test_positions(self):
        """Keep cubes entirely on the platform and clear of each other."""
        for i in range(1, 5):
            self.assertLess(slot(i)[0], 0.)
            self.assertGreater(output(i)[0], 0.)
            self.assertLess(np.max(np.abs(output(i)[:2]))+.03, 1.2)
            for k in range(1, i):
                self.assertGreater(np.linalg.norm(output(i)-output(k)), .11)

    def test_offset(self):
        """Confirm outer-slot lateral offset and compensation at delivery."""
        a = pickup_base(1, slot(1))
        held = rotation(NORTH).T @ (slot(1)[:2]-a)
        np.testing.assert_allclose(held, [.402, .13])
        b = delivery_base(1, held)
        np.testing.assert_allclose(b+rotation(NORTH) @ held, output(1)[:2])

    def test_all_legs(self):
        """Integrate the turn and all transfers using tuple poses from F04."""
        p = np.zeros(3)

        def travel(points, loaded):
            for point in points:
                for _ in range(900):
                    v, done = steer(tuple(p), point, loaded)
                    if done:
                        break
                    p[:2] += rotation(p[2]) @ v[:2]*.1
                    p[2] += v[2]*.1
                self.assertTrue(done)
                self.assertLess(np.linalg.norm(p[:2]-point), .0041)

        travel([(0., 0.), (0., LANE), (-.70, LANE), (-.70, .56)], False)
        for i in range(1, 5):
            a = pickup_base(i, slot(i))
            travel(legs(p[:2].copy(), a), False)
            held = rotation(p[2]).T @ (slot(i)[:2]-p[:2])
            b = delivery_base(i, held)
            travel(legs(a, b), True)
            self.assertLess(np.linalg.norm(p[:2]+rotation(p[2]) @ held-output(i)[:2]), .012)
        travel(legs(p[:2].copy(), (.64, .56)), False)

    def test_edges(self):
        """Reject unsafe base positions, lateral shortcuts and loaded turns."""
        for p in [(-.85, .42), (.89, .30), (0., .80), (np.nan, 0.)]:
            with self.assertRaises(ValueError):
                check_position(p)
        with self.assertRaises(ValueError):
            steer((-.8, .72, NORTH), (.7, .72), True)
        with self.assertRaises(ValueError):
            steer((0., 0., 0.), (0., 0.), True)

    def test_identity(self):
        """Require one matching physical ID at the correct input slot."""
        observations = {41: ('yellow', slot(1)), 52: ('green', slot(2))}
        self.assertEqual(match(observations, 1, 'yellow')[0], 41)
        self.assertIsNone(match({}, 1, 'yellow'))
        with self.assertRaises(ValueError):
            match(observations, 1, 'green')
        with self.assertRaises(ValueError):
            match(observations, 1, 'yellow', 53)
        observations[48] = ('yellow', slot(1))
        with self.assertRaises(ValueError):
            match(observations, 1, 'yellow')

    def test_lift(self):
        """A missing rise or a different UID must halt advancement."""
        job = dict(uid=41, index=1)
        payload = dict(uid=41, pickup_world=slot(1))
        confirm_lift(job, payload, slot(1)+[0, 0, .1])
        for shift in [[0, 0, 0], [.05, 0, .10], [0, 0, .2]]:
            with self.assertRaises(RuntimeError):
                confirm_lift(job, payload, slot(1)+shift)
        with self.assertRaises(RuntimeError):
            confirm_lift(job, dict(payload, uid=53), slot(1)+[0, 0, .1])

    def test_setdown(self):
        """Check world height and placement separately from grip."""
        self.assertTrue(valid_site(output(1), output(1)))
        self.assertFalse(valid_site(output(1), output(2)))
        self.assertFalse(valid_site(output(1)-[0, 0, .20], output(1)))


if __name__ == '__main__':
    unittest.main()
