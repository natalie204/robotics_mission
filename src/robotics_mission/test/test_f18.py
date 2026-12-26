"""Offline checks for ordered handoff, platform routing and crossing evidence."""
from itertools import permutations
from types import SimpleNamespace
import unittest

import numpy as np
from robotics_mission import f11_core as deck
from robotics_mission import f18_core as core
from robotics_mission.f10_core import slot


COLORS = ['yellow', 'green', 'red', 'blue']


def record(k, uid=41, epoch=2):
    return dict(uid=uid, epoch=epoch, t=k*.12, samples=k+3)


def passage():
    start = core.station(2, slot(2))
    stop = core.destination(2)
    points = [start]+core.route(start, stop)
    return [xy for a, b in zip(points, points[1:]) for xy in np.linspace(a, b, 25)]


class TestTrayRelease(unittest.TestCase):
    """Distinguish robot motion, unstable cargo, lost contact and stale samples."""

    def test_base_motion(self):
        w = core.TrayWindow()
        for i in range(6):
            s = SimpleNamespace(center=core.kin.CENTER, rotation=np.eye(3),
                                world=np.array([.002*(-1)**i, 0., .335]))
            ok = w.add(s, i*.1, [i]*3, True)
        self.assertTrue(ok)

    def test_cargo_motion(self):
        w = core.TrayWindow()
        for i in range(60):
            s = SimpleNamespace(center=core.kin.CENTER+[.002*(-1)**i, 0., 0.],
                                rotation=np.eye(3))
            self.assertFalse(w.add(s, .1*i, [i]*3, True))

    def test_old_frames(self):
        w = core.TrayWindow()
        s = SimpleNamespace(center=core.kin.CENTER, rotation=np.eye(3))
        for i in range(12):
            self.assertFalse(w.add(s, .1*i, [i, i, 0.], True))
        self.assertFalse(w.add(s, 1.2, [12]*3, False))
        self.assertEqual(w.n, 0)

    def test_floor_and_rails(self):
        k = core.kin
        f = np.full(2, .025)
        self.assertTrue(core.tray_pose(k.CENTER, k.I3, f, f)[0])
        for off in [[.009, 0., 0.], [0., 0., .003], [0., 0., -.003]]:
            self.assertFalse(core.tray_pose(k.CENTER+off, k.I3, f, f)[0])
        self.assertRaises(RuntimeError, core.tray_pose, k.CENTER, k.I3, f*.5, f)

    def test_tilt(self):
        k = core.kin
        f = np.full(2, .025)
        rot = k.axis_angle([1., 0., 0., .13]).as_matrix()
        self.assertFalse(core.tray_pose(k.CENTER, rot, f, f)[0])


class TestDeckMargin(unittest.TestCase):
    """Exercise the observed boundary and both departure modes."""

    def setUp(self):
        self.a, self.b = [core.station(i, slot(i)) for i in (1, 2)]

    def test_limit_is_unchanged(self):
        xy = (-.8402141466263108, .4561010670589333)
        self.assertAlmostEqual(deck.BASE_LIMIT, .84)
        self.assertRaises(ValueError, core.drive_step, (*xy, deck.NORTH), self.b, True)
        self.assertRaises(ValueError, core.adjacent, (*xy, deck.NORTH), self.a, self.b)

    def test_short_adjustment(self):
        for x in (-.834, -.829, -.825):
            start = (x, .738, deck.NORTH)
            points, close = core.adjacent(start, self.a, self.b)
            self.assertTrue(close)
            self.assertEqual(points, [self.b])
            v, _ = core.drive_step(start, self.b, close)
            self.assertLessEqual(np.linalg.norm(v[:2]), .014001)
            self.assertGreater((deck.rotation(deck.NORTH) @ v[:2])[0], 0.)

    def test_no_shortcut_outwards(self):
        start = (-.825, .738, deck.NORTH)
        end = (-.830, .718)
        points, close = core.adjacent(start, self.a, end)
        self.assertFalse(close)
        self.assertEqual(points[0], (-.809, deck.LANE))
        self.assertEqual(points[-1], end)

    def test_drift_rejected(self):
        for p in [(-.838, .737), (-.83, .67), (-.810, .738)]:
            self.assertRaises(ValueError, core.adjacent, (*p, deck.NORTH), self.a,
                              (1., .72))
        self.assertRaises(ValueError, core.adjacent, (-.81, .738, deck.NORTH),
                          self.a, self.b)
        self.assertRaises(RuntimeError, core.drive_step, (-.838, .72, deck.NORTH),
                          self.b, True)

    def test_loaded_departure(self):
        end = core.destination(2)
        for x in (-.831, -.820, -.804):
            points = core.departure((x, .718), end)
            self.assertGreaterEqual(points[0][0], -.809)
            self.assertEqual(points[0][1], deck.LANE)
            self.assertEqual(points[1], (end[0], deck.LANE))
            self.assertEqual(points[-1], end)

    def test_reverse_bias(self):
        for start in [self.a, self.b]:
            p = np.array([*start, deck.NORTH])
            if start == self.a:
                path, dock = core.adjacent(p, self.a, self.b)
            else:
                path, dock = core.departure(start, core.destination(2))[:1], False
            for goal in path:
                for _ in range(500):
                    twist, done = core.drive_step(p, goal, dock)
                    if done:
                        break
                    v = deck.rotation(p[2]) @ twist[:2]
                    v[0] -= .10*max(0., -v[1])
                    p[:2] += .07*v
                    deck.check_position(p)
                self.assertTrue(done)


class TestF18(unittest.TestCase):
    """Exercise all orders, the edge slot, and false positives during the crossing."""

    def test_orders(self):
        for order in permutations(COLORS):
            jobs = core.orders(list(order)+COLORS[::-1], [41, 53])
            self.assertEqual([j['cube'] for j in jobs], list(order[:2]))
            self.assertEqual([j['zone'] for j in jobs], COLORS[::-1][:2])
            self.assertEqual([j['index'] for j in jobs], [1, 2])

    def test_duplicate_or_invalid(self):
        for ids in ([41, 41], [53], [1, -3], [True, 1]):
            self.assertRaises(ValueError, core.orders, COLORS*2, ids)

    def test_outer_clearance(self):
        for dx in (-.005, 0., .005):
            p = slot(1)+[dx, 0., 0.]
            goal = core.station(1, p)
            self.assertLessEqual(abs(goal[0]), deck.BASE_LIMIT-.007)
            self.assertLess(goal[1], .743)
            self.assertTrue(.10 < goal[0]-p[0] < .14)

    def test_wrong_berth(self):
        self.assertRaises(ValueError, core.station, 1, slot(2))
        self.assertRaises(ValueError, core.station, 2, slot(2)+[0., 0., .05])

    def test_routes(self):
        a, b = [core.station(i, slot(i)) for i in (1, 2)]
        x, y = core.destination(1), core.destination(2)
        for start, finish in ((a, b), (b, y), (y, x)):
            route = core.route(start, finish)
            self.assertEqual(route[-1], finish)
            self.assertEqual(route[0][1], deck.LANE)
            self.assertEqual(route[1][1], deck.LANE)
        self.assertRaises(ValueError, core.route, a, (1., .7))

    def test_ride(self):
        ride = core.Crossing((41, 2), 53)
        for k, xy in enumerate(passage()):
            ride.observe(record(k), 53, k*.11, xy)
        self.assertGreater(ride.finish(xy), 1.35)
        self.assertRaises(RuntimeError, ride.finish, core.destination(1))

    def test_no_center_proof(self):
        ride = core.Crossing((41, 2), 53)
        for k, xy in enumerate(passage()):
            if abs(xy[0]) > .12:
                ride.observe(record(k), 53, k*.11, xy)
            else:
                ride.observe(record(0), 53, 0., xy)
        self.assertRaises(RuntimeError, ride.finish, core.destination(2))

    def test_identity_loss(self):
        ride = core.Crossing((41, 2), 53)
        start = passage()[0]
        self.assertRaises(RuntimeError, ride.observe, record(1, epoch=3), 53, .2, start)
        self.assertRaises(RuntimeError, ride.observe, record(1), 59, .2, start)
        self.assertRaises(RuntimeError, ride.observe, record(1), 53, .2, [.52, .72])
        self.assertRaises(ValueError, core.Crossing, (41, 2), 41)


if __name__ == '__main__':
    unittest.main(verbosity=2)
