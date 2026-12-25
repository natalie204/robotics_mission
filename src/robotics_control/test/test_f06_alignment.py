"""Offline geometry and safety regressions for F06 live visual alignment."""
import math
import unittest
from unittest.mock import patch

import numpy as np
from robotics_control import f06_alignment as alignment
from robotics_control.f06_alignment import (
    Realign, Snapshot, angle_between, axes_for, check_drift,
    closing_guard, confirm_closed, cube_turn, upright, width_on,
)
from robotics_control.f06_grip import ContactEvidence


def rotate_y(degrees):
    """Rotation about the base Y axis."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def snapshot(center=(.420363, -.01396, -.067115), rotation=None, fingers=(.025, .025)):
    """Create a stationary model/recognition observation for unit tests."""
    if rotation is None:
        rotation = np.eye(3)
    p = np.array(center)
    frame = (np.array([0., 0., .097115]), np.eye(3))
    return Snapshot(np.zeros(5), np.array(fingers), p, rotation,
                    frame[0]+p, rotation, frame)


class TestVisualAlignment(unittest.TestCase):
    """Test measured projection, symmetry, retry selection and prelift blocks."""

    def test_logged_projection(self):
        """Use the exact measured cube orientation from the failed run."""
        rotation = np.array([[.256462154, .00571421406, .966537382],
                             [-.00117204806, .999983628, -.00560095722],
                             [-.966553563, .000303605289, .256464653]])
        x = np.array([-1., 0., 0.])
        y = np.array([0., 1., 0.])
        self.assertAlmostEqual(width_on(rotation, x, .06)*1000, 73.722825, places=3)
        self.assertLess(width_on(rotation, y, .06), .071)
        options = axes_for(rotation, .06, .071, x)
        self.assertTrue(options)
        self.assertLess(angle_between(options[0], y), 1)
        self.assertFalse(upright(rotation))

    def test_axis_switch(self):
        """After a failure, try the other horizontal face if it fits."""
        x, y = np.eye(3)[:2]
        options = axes_for(np.eye(3), .06, .071, x, avoid=[x])
        self.assertLess(angle_between(options[0], y), 1)

    def test_insufficient_gap(self):
        """A narrow opening is not fixed by relaxing the geometry check."""
        self.assertFalse(axes_for(np.eye(3), .06, .061, np.eye(3)[0]))

    def test_symmetry(self):
        """Ninety-degree cube face relabeling is not physical geometry motion."""
        self.assertAlmostEqual(cube_turn(np.eye(3), rotate_y(90)), 0, places=6)
        self.assertAlmostEqual(cube_turn(np.eye(3), rotate_y(75)), 15, places=6)

    def test_drift(self):
        """Stop the descent on the logged 3.4 mm shift and tilted cube."""
        start = snapshot()
        after = snapshot(center=start.center+[.00344, 0, .002],
                         rotation=rotate_y(75))
        with self.assertRaises(Realign):
            check_drift(start, after)
        check_drift(start, snapshot(center=start.center+[.0008, 0, .0001]))

    def test_closure_guard(self):
        """A cube tipping during incremental closure must block before lift."""
        aligned = snapshot()
        after = snapshot(rotation=rotate_y(75))
        with patch.object(alignment, 'capture', return_value=after):
            with self.assertRaises(ValueError):
                closing_guard(None, 41, aligned, .06, .0216, np.eye(3)[0],
                              'closing', None)

    def test_empty_prelift(self):
        """Even a centered pose cannot lift after empty or asymmetric closing."""
        aligned = snapshot()

        class Model:
            """Minimum geometry interface for the final contact gate."""

            open = np.full(2, .025)
            closed = np.zeros(2)

            def fk(self, _q):
                """Return a fixed correctly aligned TCP."""
                return aligned.center+[0, 0, .0216], np.array([0., 0., -1.]), np.eye(3)[0]

            def gap(self, _q, f):
                """Use known nominal YouBot gap formula."""
                return .021+sum(f)

        class Arm:
            """Test object with no motor command capability."""

            model = Model()

        evidence = ContactEvidence(np.full(2, .0145), np.full(2, .0195),
                                   np.ones(2), .06, .06)
        with patch.object(alignment, 'fresh', return_value=snapshot(fingers=(0, 0))):
            with self.assertRaises(RuntimeError):
                confirm_closed(Arm(), 41, aligned, .06, .0216, np.eye(3)[0],
                               evidence)
        with patch.object(alignment, 'fresh', return_value=snapshot(fingers=(.0195, .0195))):
            confirm_closed(Arm(), 41, aligned, .06, .0216, np.eye(3)[0],
                           evidence)


if __name__ == '__main__':
    unittest.main()
