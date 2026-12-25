"""Regression tests for F09 static guards, camera extremes and job binding."""
import unittest
from unittest.mock import patch

import numpy as np
from robotics_control.f04_math import limits, rotation
from robotics_mission.f09_core import (
    AISLE, F04_ROW, READ, ROUTE, ROW_BOX, RouteBlocked, Tasks, YAW, check_segment, command,
    validate_stations,
)


COLORS = 'yellow green red blue blue green yellow red'.split()
PLATFORM = (-1.68, 1.68, -1.68, 1.68)
BOUNDS = (-3.50, 3.50, -2.50, 2.50)


def inventory(y=1.8):
    """Return a four-object camera survey in a different order from the plan."""
    return {i+40: (label, np.array([-3+.5*i, y, .03]))
            for i, label in enumerate(['blue', 'yellow', 'green', 'red'])}


def guards(blocks):
    """Override obstacle ordering only for this test."""
    return patch('robotics_mission.f09_core.limits', return_value=(BOUNDS, blocks))


class TestRoutes(unittest.TestCase):
    """Preserve real collision refusals while allowing a valid aisle."""

    def test_loaded_map(self):
        """Verify actual F04 imports and the complete empty route."""
        print('Loaded F04 bounds and blocks', limits('robot1'))
        for a, b in zip((READ,)+ROUTE, ROUTE):
            check_segment(a, b)
        jobs = Tasks(COLORS)
        jobs.bind(inventory())
        validate_stations(jobs.jobs)

    def test_west_actual_leg(self):
        """Replay the logged starting pose with sustained drift in both directions."""
        for drift in (0., .005, -.005, .008, -.008):
            pose = np.array([-3.451, 1.096, -1.577])
            for _ in range(850):
                velocity, done = command(pose, ROUTE[2])
                if done:
                    break
                pose[:2] += .1*(rotation(pose[2]) @ velocity[:2]+[drift, 0.])
                pose[2] += .1*velocity[2]
                self.assertLess(abs(pose[0]+3.455), .006)
            self.assertTrue(done)

    def test_west_center_first(self):
        """Recover lateral drift before advancing, never drive through a guard."""
        for x in (-3.428, -3.482):
            v, done = command((x, 1.663, YAW), ROUTE[2])
            self.assertFalse(done)
            world = rotation(YAW) @ v[:2]
            self.assertAlmostEqual(world[1], 0.)
            self.assertGreater(world[0]*(-3.455-x), 0.)
        with self.assertRaisesRegex(RouteBlocked, 'drive-to-goal obstacle=pickup_row'):
            command((-3.394, 1.663, YAW), ROUTE[2])

    def test_west_other_guard(self):
        """Do not discard an unexpected obstacle inside the logged segment."""
        with guards([PLATFORM, F04_ROW, (-3.46, -3.44, 1.9, 2.)]):
            with self.assertRaisesRegex(RouteBlocked, 'F04_extra_2'):
                command((-3.451, 1.096, -1.577), ROUTE[2])

    def test_order(self):
        """Check equivalent obstacle permutations."""
        for blocks in ([F04_ROW, PLATFORM], [PLATFORM, F04_ROW], [PLATFORM]):
            with guards(blocks):
                check_segment((-3.455, 1.1), (-3.455, AISLE))
                tasks = Tasks(COLORS)
                tasks.bind(inventory())
                validate_stations(tasks.jobs)
                for job in tasks.jobs:
                    self.assertAlmostEqual(job['goal'][1], 2.22)

    def test_low_edge(self):
        """Allow measurement variation but preserve a stop buffer."""
        for y in (1.778001, 1.78001, 1.8, 1.821999):
            tasks = Tasks(COLORS)
            tasks.bind(inventory(y))
            validate_stations(tasks.jobs)
            for j in tasks.jobs:
                self.assertGreater(j['goal'][1]-.007, ROW_BOX[3])
                self.assertLessEqual(j['goal'][1]-y, .426001)

    def test_scan_is_independent(self):
        """A blocked future station is not a failed identification."""
        tasks = Tasks(COLORS)
        with guards([PLATFORM, F04_ROW, (-2.54, -2.48, 2.20, 2.35)]):
            tasks.bind(inventory())
            self.assertEqual(len(tasks.jobs), 4)
            with self.assertRaisesRegex(RouteBlocked, 'id=41.*obstacle=F04_extra'):
                validate_stations(tasks.jobs)
            self.assertEqual(tasks.done, [])

    def test_obstacles(self):
        """Reject crossings and touching a closed boundary."""
        with guards([F04_ROW, PLATFORM]):
            with self.assertRaisesRegex(RouteBlocked, 'platform'):
                check_segment(READ, (-1., 0.))
            with self.assertRaisesRegex(RouteBlocked, 'pickup_row'):
                check_segment((-2.5, AISLE), (-2.5, ROW_BOX[3]))
            with self.assertRaisesRegex(RouteBlocked, 'bounds'):
                check_segment(READ, (-3.51, 0.))

    def test_invalid_platform(self):
        """Fail closed if no central platform can be identified."""
        with guards([F04_ROW]):
            with self.assertRaisesRegex(ValueError, 'central platform'):
                check_segment(READ, ROUTE[0])


if __name__ == '__main__':
    unittest.main()
