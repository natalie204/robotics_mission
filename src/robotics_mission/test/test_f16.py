"""Offline geometry and camera tests. No Webots motor commands."""
import unittest

import numpy as np
from robotics_control.f05_vision import axis_angle
from robotics_mission.f15_core import CENTER
from robotics_mission.f16_core import (
    box, bridge, exit_sample, exit_shift, gap, jaw_axis, observations, PIVOT, rail_gaps, SIDE,
)


class TestF16(unittest.TestCase):
    """Test station restrictions, camera transforms and swept clearance."""

    def test_recorded_exit(self):
        """Replay the measured F16 robot1 position against the positive Y rail."""
        p = np.array([.03485, .13002, .03798])
        rot = np.eye(3)
        shift = exit_shift(p, rot)
        self.assertAlmostEqual(shift[1], -.00222)
        self.assertAlmostEqual(shift[0], 0.)
        before = rail_gaps(p, rot), p[2]
        bad = box([.03474851, .13012097, .04157707], rot, [.06]*3)
        with self.assertRaises(ValueError):
            exit_sample(p, before, bad, False)
        for frac in (.25, .5, .75, 1.):
            sample = box(p+frac*np.r_[shift, .0145], rot, [.06]*3)
            before = exit_sample(p, before, sample, frac == 1.)

    def test_edge_guards(self):
        """Reject overlap, descent, new wall contact and insufficient final rise."""
        rot = np.eye(3)
        with self.assertRaises(ValueError):
            exit_shift(CENTER+[.007, 0., 0.], rot)
        self.assertTrue(np.allclose(exit_shift(CENTER, rot), 0.))
        for d in ([0., 0., -.001], [0., 0., .009], [.006, 0., .014]):
            with self.assertRaises(ValueError):
                exit_sample(CENTER, (rail_gaps(CENTER, rot), CENTER[2]),
                            box(CENTER+d, rot, [.06]*3), True)

    def test_swing(self):
        """Keep the wrist path clear of the arm pivot."""
        a = np.array([.42, 0., .076])
        b = np.r_[CENTER[:2], .103]
        path = [a]+bridge(a, b)
        self.assertTrue(np.allclose(path[-1], b))
        self.assertGreater(min(np.linalg.norm(p[:2]-PIVOT) for p in path), .16)
        self.assertLess(max(np.linalg.norm(p-q) for p, q in zip(path, path[1:])), .019)

    def test_reject(self):
        """Refuse an out-of-range start or diagonal cube."""
        with self.assertRaises(ValueError):
            bridge(np.array([.2, 0., .076]), np.r_[CENTER[:2], .103])
        with self.assertRaises(ValueError):
            jaw_axis(axis_angle([0., 0., 1., .4]).as_matrix())

    def test_views(self):
        """Transform two independent views into one base frame."""
        rows = []
        for name, (eye, angle) in SIDE.items():
            r = axis_angle(angle)
            rows.append(dict(camera=name, id=43, model='f05_cube',
                             position=r.inv().apply(CENTER-eye),
                             orientation=angle[:3]+[-angle[3]]))
        p, rot = observations(rows)[43]
        np.testing.assert_allclose(p, CENTER)
        np.testing.assert_allclose(rot, np.eye(3), atol=1e-8)
        rows[0]['position'][0] += .02
        with self.assertRaises(ValueError):
            observations(rows)

    def test_contact(self):
        """Distinguish a free gap from a wall collision."""
        cube = box(CENTER, np.eye(3), [.06]*3)
        wall = box(CENTER+[.038, 0, 0], np.eye(3), [.004, .08, .02])
        self.assertGreater(gap(cube, wall), .005)
        shifted = box(CENTER+[.009, 0, 0], np.eye(3), [.06]*3)
        self.assertLess(gap(shifted, wall), 0.)


if __name__ == '__main__':
    unittest.main()
