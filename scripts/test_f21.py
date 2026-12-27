"""Offline regression checks for the two-trip controller."""
import itertools
from pathlib import Path
import unittest

import f21
import f21_core as core
import numpy as np
from robotics_mission.f14_map import Zone


class TestTwoTrips(unittest.TestCase):
    def setUp(self):
        names = ['yellow', 'green', 'red', 'blue']
        self.colors = names+['blue', 'green', 'yellow', 'red']
        self.inventory = {41+i*6: (k, np.array([-3.+i*.5, 1.8, .03]))
                          for i, k in enumerate(['yellow', 'red', 'green', 'blue'])}
        self.jobs, self.trips = core.bind(self.colors, self.inventory)
        points = [(3.2, 1.8), (2.1, -1.8), (2.1, 1.8), (3.2, -1.8)]
        self.zones = {c: Zone(c, np.array([x, y, .03]), (.5, .5))
                      for c, (x, y) in zip(names, points)}

    def test_six_worlds(self):
        sim = Path(__file__).resolve().parents[1]/'src/robotics_simulation'
        for case in range(6):
            zones, colors = core.delivery.layout(sim, case, True)
            self.assertGreaterEqual(len(core.plan(zones, colors)), 11)

    def test_all_zone_orders(self):
        for order in itertools.permutations(self.colors[:4]):
            core.plan(self.zones, self.colors[:4]+list(order))

    def test_order(self):
        local = [j for t in self.trips for j in t.jobs]
        self.assertEqual([j['index'] for j in local], [1, 2, 1, 2])
        self.assertEqual(core.verify_order(self.jobs, local), [41, 53, 47, 59])

    def test_mixed_pair(self):
        with self.assertRaises(ValueError):
            core.check_batch(self.trips[1], self.trips[0].jobs)

    def test_wrong_destination(self):
        self.trips[1].jobs[0]['zone'] = 'blue'
        with self.assertRaises(ValueError):
            core.verify_order(self.jobs, self.trips[0].jobs+self.trips[1].jobs)

    def test_missing_inventory(self):
        self.inventory.pop(47)
        with self.assertRaises(ValueError):
            core.bind(self.colors, self.inventory)

    def test_duplicate(self):
        with self.assertRaises(ValueError):
            core.verify_order(self.jobs, self.jobs[:2]*2)

    def test_protect_prior(self):
        prior = [self.zones[c].center for c in ('red', 'yellow')]
        p = core.staging(self.zones, prior)
        self.assertLess(p[1], 0)
        record = core.Record(self.trips[1].jobs, self.zones, p)
        with self.assertRaises(ValueError):
            record.stage(59, core.delivery.BUFFER, np.eye(3))
        record.stage(59, p, np.eye(3))
        np.testing.assert_allclose(record.buffer, p)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            f21.evidence('F21 ALL FOUR VERIFIED [41, 53, 47, 59]', 'full')


if __name__ == '__main__':
    unittest.main()
