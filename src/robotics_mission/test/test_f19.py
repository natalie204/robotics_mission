"""Offline geometry, matrix, identity and transport tests."""
from itertools import permutations
from pathlib import Path
import re
import unittest

import numpy as np
from robotics_mission import f11_core as deck
from robotics_mission import f19_core as right
from robotics_mission.f09_core import AISLE, YAW
from robotics_mission.f10_core import DOCK
from robotics_mission.f14_map import fixture_colors


def sample(i, epoch=4):
    return dict(uid=41, epoch=epoch, t=i*.10, samples=i+3)


def passage():
    p = (.58, DOCK)
    return list(np.linspace(p, (.58, AISLE), 20))+list(np.linspace((.58, AISLE), right.END, 65))


class TestRetrieval(unittest.TestCase):
    """F19 tests independent of ROS publishers and active simulation."""

    def test_orders(self):
        for colors in permutations(('blue', 'green', 'red', 'yellow')):
            a, b = right.jobs(list(colors)+list(colors[::-1]), [77, 12])
            self.assertEqual((a['cube'], b['zone'], b['uid']), (colors[0], colors[2], 12))

    def test_duplicate(self):
        self.assertRaises(ValueError, right.jobs, ['red', 'green', 'blue', 'yellow']*2, [4, 4])

    def test_wrong_slot(self):
        self.assertRaises(ValueError, right.match, dict(index=2), 8, deck.output(1))

    def test_wrong_identity(self):
        self.assertRaises(ValueError, right.match, dict(index=1, uid=5), 6, deck.output(1))
        self.assertRaises(ValueError, right.match, dict(index=2), 6, deck.output(2), 6)

    def test_park(self):
        right.parked([.46, .43, .297])
        for bad in ([.46, .72, .297], [.46, .43, .097], [0., 0., .297]):
            self.assertRaises(ValueError, right.parked, bad)

    def test_fixtures(self):
        sim = Path(__file__).resolve().parents[2]/'robotics_simulation'
        for i in range(6):
            w = (sim/'worlds'/f'f19_right_{i}.wbt').read_text()
            ref = (sim/'worlds'/f'f17_pair_{i}.wbt').read_text()
            self.assertEqual(fixture_colors(w, sim), fixture_colors(ref, sim))
            rows = re.findall(r'\bF05AutoCube\s*\{[^{}]*?\btranslation\s+([-+.eE0-9]+)\s+'
                              r'([-+.eE0-9]+)\s+([-+.eE0-9]+)', w)
            self.assertEqual(len(rows), 4)
            for k in (1, 2):
                self.assertEqual(sum(deck.valid_site(np.array(x, float), deck.output(k))
                                     for x in rows), 1)

    def test_trajectories(self):
        for x in (.45, .46, .47):
            p = (x, DOCK)
            self.assertEqual(right.route(p, False), [(x, AISLE), (.58, AISLE), (.58, DOCK)])
        self.assertEqual(right.route((.58, DOCK), True)[-1], right.END)
        self.assertRaises(ValueError, right.route, (.46, DOCK), True)

    def test_lane(self):
        self.assertRaises(ValueError, right.steer, (.46, DOCK, YAW), (.58, DOCK))
        self.assertRaises(ValueError, right.steer, (.46, DOCK, 0.), (.46, AISLE))

    def test_dual(self):
        ride = right.Journey((41, 4), 53)
        for i, p in enumerate(passage()):
            ride.observe(sample(i), 53, .1*i, p)
        self.assertGreater(ride.finish(right.END), 2.10)

    def test_no_midway(self):
        ride = right.Journey((41, 4), 53)
        for i, p in enumerate(passage()):
            if not 1.4 < p[0] < 2.:
                ride.observe(sample(i), 53, .1*i, p)
        self.assertRaises(RuntimeError, ride.finish, right.END)

    def test_lost_cargo(self):
        ride = right.Journey((41, 4), 53)
        ride.observe(sample(0), 53, 0., (.58, DOCK))
        self.assertRaises(RuntimeError, ride.observe, sample(1, 5), 53, .1, (.58, DOCK))
        self.assertRaises(RuntimeError, ride.observe, sample(1), 71, .1, (.58, DOCK))

    def test_frozen_frame(self):
        ride = right.Journey((41, 4), 53)
        for i, p in enumerate(passage()):
            ride.observe(sample(i), 53, 0., p)
        self.assertRaises(RuntimeError, ride.finish, right.END)


if __name__ == '__main__':
    unittest.main(verbosity=2)
