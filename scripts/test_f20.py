"""Offline geometry, evidence, and negative tests for ordered placement."""
import itertools
from pathlib import Path
import unittest

import f20_core as core
import numpy as np
from robotics_mission.f14_map import RGB, Zone


class TestDelivery(unittest.TestCase):
    def setUp(self):
        points = [(2.1, 1.8), (3.2, 1.8), (2.1, -1.8), (3.2, -1.8)]
        self.zones = {c: Zone(c, np.array([x, y, .03]), (.48, .48))
                      for c, (x, y) in zip(RGB, points)}
        self.jobs = [dict(index=1, cube='yellow', zone='blue', uid=41),
                     dict(index=2, cube='green', zone='red', uid=53)]
        self.a, self.b = [self.zones[j['zone']].center for j in self.jobs]
        self.ledger = core.Delivery(self.jobs, self.zones)
        self.r = np.eye(3)

    def staged(self):
        self.ledger.stage(53, core.BUFFER, self.r)

    def first(self):
        self.staged()
        self.ledger.place(41, 'yellow', self.a, self.r)

    def both(self):
        self.first()
        self.ledger.reacquire(53, core.BUFFER, core.BUFFER+[0., 0., .12])
        self.ledger.place(53, 'green', self.b, self.r)

    def test_worlds(self):
        sim = Path(__file__).resolve().parents[1]/'src/robotics_simulation'
        for i in range(6):
            for integrated in (False, True):
                zones, colors = core.layout(sim, i, integrated)
                self.assertEqual(len(core.plan(zones, core.right.jobs(colors))), 4)

    def test_all_distinct_zone_orders(self):
        for a, b in itertools.permutations(self.zones, 2):
            jobs = [dict(self.jobs[0], zone=a), dict(self.jobs[1], zone=b)]
            paths = core.plan(self.zones, jobs)
            self.assertEqual(paths[0][-1], core.dock(self.zones[a].center))
            self.assertEqual(paths[1][-1], core.right.END)
            self.assertEqual(paths[2][-1], core.dock(self.zones[b].center))
            self.assertEqual(paths[3][-1], paths[0][-1])

    def test_duplicate(self):
        self.jobs[1]['uid'] = 41
        self.assertRaises(ValueError, core.Delivery, self.jobs, self.zones)

    def test_no_reverse_order(self):
        self.staged()
        self.assertRaises(ValueError, self.ledger.place, 53, 'green', self.b, self.r)

    def test_wrong_color(self):
        self.staged()
        self.assertRaises(ValueError, self.ledger.place, 41, 'red', self.a, self.r)

    def test_wrong_zone(self):
        self.staged()
        self.assertRaises(ValueError, self.ledger.place, 41, 'yellow', self.b, self.r)

    def test_no_release_without_staging(self):
        self.assertRaises(ValueError, self.ledger.place, 41, 'yellow', self.a, self.r)

    def test_cube_moved(self):
        self.first()
        self.assertRaises(ValueError, self.ledger.reacquire, 53, core.BUFFER+.02,
                          core.BUFFER+[0., 0., .12])

    def test_no_false_lift(self):
        self.first()
        self.assertRaises(ValueError, self.ledger.reacquire, 53, core.BUFFER, core.BUFFER)
        self.assertRaises(ValueError, self.ledger.place, 53, 'green', self.b, self.r)

    def test_tilt(self):
        self.assertRaises(ValueError, self.ledger.stage, 53, core.BUFFER,
                          np.array([[1., 0., 0.], [0., .8, -.6], [0., .6, .8]]))

    def test_duplicate_stage(self):
        self.staged()
        self.assertRaises(ValueError, self.staged)

    def test_obstacle(self):
        self.assertRaises(ValueError, core.path, core.right.END, core.dock(self.a),
                          [np.array([*core.right.END, .03])])

    def test_audit_changed(self):
        self.both()
        self.assertRaises(ValueError, self.ledger.audit, 1, 41, 'yellow',
                          self.a+[.018, 0., 0.], self.r)

    def test_ordered(self):
        self.both()
        self.ledger.audit(2, 53, 'green', self.b, self.r)
        self.ledger.audit(1, 41, 'yellow', self.a, self.r)
        self.assertEqual(len(self.ledger.placed), 2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
