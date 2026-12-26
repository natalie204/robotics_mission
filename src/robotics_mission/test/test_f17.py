"""Offline route, order and physical evidence regressions."""
from dataclasses import replace
from itertools import permutations
import unittest
from unittest.mock import Mock, patch

import numpy as np
from robotics_control.f06_grip import ContactEvidence
from robotics_control.f06_loaded_grip import (
    JawObservation, LoadedGripReference, validate_observation,
)
from robotics_mission import f11_stability as stability
from robotics_mission.f09_core import Tasks
from robotics_mission.f10_core import DOCK, slot
from robotics_mission.f15_core import CAM, CENTER, R_CAM
from robotics_mission.f16_core import CAMERAS, SIDE, axis_angle, observations
from robotics_mission.f17_core import (
    Pocket, Recovery, Ride, camera_frame, check, confirm_pick, localization, routes, token,
)


COLORS = ['yellow', 'red', 'green', 'blue']
END = np.array([slot(2)[0], DOCK])


def task(order=COLORS):
    """Use a synthetic four-cube inventory on the validated F09 strip."""
    t = Tasks(list(order)+COLORS[::-1])
    t.bind({i+30: (c, np.array([-3.+i*.5, 1.8, .03])) for i, c in enumerate(COLORS)})
    return t


def sample(uid=30):
    """Unrotated cube in the physical tray as seen by its top camera."""
    return [dict(id=uid, p=R_CAM.T@(CENTER-CAM), a=[0., 1., 0., -np.pi/2])]


def record(i):
    return dict(uid=30, epoch=1, t=i*.1, samples=i+3)


def view(uid, camera, xyz):
    """Create recognition data by inverting the calibrated camera transform."""
    eye, angle = {**CAMERAS, **SIDE}[camera]
    inverse = axis_angle(angle).inv()
    return dict(model='f05_cube', camera=camera, id=uid,
                position=inverse.apply(np.array(xyz)-eye).tolist(),
                orientation=[*angle[:3], -angle[3]])


class TestCameraFrame(unittest.TestCase):
    """Exercise UID isolation and conservative treatment of ambiguous obstacles."""

    def test_arrival(self):
        # Base coordinates from the reported arrival. The 9 mm error is synthetic.
        yellow = [.42411, .00053, -.067]
        red = [.42691, .50052, -.067]
        rows = [view(41, 'f05_cam_a', yellow), view(47, 'f05_cam_b', red),
                view(41, 'f16_rear', yellow), view(47, 'f16_side', np.add(red, [0, 0, .009]))]
        with self.assertRaisesRegex(ValueError, 'Camera conflict uid=47'):
            observations(rows)
        found, skipped = camera_frame(rows, {41})
        self.assertEqual(set(found), {41})
        np.testing.assert_allclose(found[41][0], yellow, atol=1e-8)
        self.assertIn('spread_mm=9.000', skipped[47])
        self.assertIn('f16_side', skipped[47])
        self.assertEqual(camera_frame([], {41}), ({}, {}))

    def test_active_target_stays_strict(self):
        for y in (0., .5):
            rows = [view(41, 'f05_cam_a', [.42, y, -.067]),
                    view(41, 'f16_rear', [.424, y, -.067])]
            for driving in (True, False):
                with self.assertRaisesRegex(ValueError, 'uid=41.*protected'):
                    camera_frame(rows, {41}, driving)

    def test_nearby_or_ambiguous_stays_strict(self):
        for x, y, end in [(.42, 0., .004), (.035, .124, .130), (.622, .01, .02),
                          (.42, -.5, .5), (.42, .12, .5)]:
            rows = [view(47, 'f05_cam_a', [x, y, 0.]), view(47, 'f16_side', [x, end, 0.])]
            with self.assertRaisesRegex(ValueError, 'uid=47.*near workspace'):
                camera_frame(rows, {41})

    def test_no_chain_of_small_errors(self):
        rows = [view(41, name, [.42, i*.002, 0.])
                for i, name in enumerate(('f05_cam_a', 'f05_cam_b', 'f16_side'))]
        self.assertRaises(ValueError, camera_frame, rows, {41})
        found, _ = camera_frame(rows[:2], {41})
        np.testing.assert_allclose(found[41][0], observations(rows[:2])[41][0])

    def test_travel(self):
        rows = [view(59, 'f16_rear', [.59, .25, -.067]),
                view(59, 'f16_side', [.59, .25, -.075])]
        self.assertIn(59, camera_frame(rows, {41, 53}, True)[1])
        self.assertRaises(ValueError, camera_frame, rows, {41, 59}, True)
        self.assertRaises(ValueError, camera_frame, rows, {41, 53}, False)

    def test_invalid_is_not_background(self):
        row = view(47, 'f16_side', [.42, .5, -.067])
        row['position'][1] = np.nan
        self.assertRaises(ValueError, camera_frame, [row], {41})


class TestLocalization(unittest.TestCase):
    """Exercise sensor outages independently of Webots and wall-clock speed."""

    def test_age_and_skew(self):
        self.assertEqual(localization(10., 9.9, 9.8)[0], '')
        self.assertEqual(localization(10., 9.5, 9.5)[0], 'GPS+IMU')
        self.assertEqual(localization(10., 9.6, 9.99)[0], 'skew')
        self.assertEqual(localization(10., 9.5, 9.99)[0], 'GPS+skew')
        self.assertEqual(localization(10., 9.99, 9.5)[0], 'IMU+skew')

    def test_stationary_recovery(self):
        gate = Recovery(1., False)
        self.assertFalse(gate.observe(1.1, [1.1]*4, True))
        self.assertFalse(gate.observe(1.2, [1.2, 1.2, 1.2, 1.1], True))
        self.assertFalse(gate.observe(1.3, [1.3]*4, True))
        self.assertTrue(gate.observe(1.4, [1.4]*4, True))

    def test_dual_needs_vision(self):
        gate = Recovery(1., True)
        for t in (1.1, 1.2, 1.3):
            self.assertFalse(gate.observe(t, [t]*4+[1.], True))
        self.assertFalse(gate.observe(1.4, [1.4]*5, True))
        self.assertFalse(gate.observe(1.5, [1.5]*5, False))
        self.assertEqual(gate.good, 0)
        self.assertFalse(gate.observe(1.6, [1.6]*5, True))
        self.assertFalse(gate.observe(1.7, [1.7]*5, True))
        self.assertTrue(gate.observe(1.8, [1.8]*5, True))

    def test_bounded_wait(self):
        gate = Recovery(1., False)
        self.assertRaises(RuntimeError, gate.observe, 5., [5.]*4, True)
        self.assertRaises(ValueError, gate.observe, 1.2, [1.2]*3, True)


class TestDeckGrip(unittest.TestCase):
    """Approximate the stage log in millimetres and exercise fail-closed paths."""

    def setUp(self):
        def obs(fingers, shift, relative, angle=0.):
            return JawObservation(np.zeros(3), np.array([shift, 0., 0.])/1000.,
                                  np.array(relative)/1000., axis_angle([0., 0., 1., angle]).as_matrix(),
                                  .051999, .060209, .021, np.array(fingers)/1000.)
        before = obs([15.493, 15.506], .0065, [.062, 0., 21.558])
        after = obs([13.986, 17.013], 1.5135, [.062, 0., 21.563])
        e = ContactEvidence(np.full(2, .013886), before.fingers, np.ones(2),
                            before.gap, before.width)
        self.ref = LoadedGripReference(53, e, before, after)
        self.live = obs([16.996, 14.003], -1.49678106, [.057, .081, 21.689],
                        np.deg2rad(.136))

    def test_log_replay(self):
        ref = self.ref
        with self.assertRaisesRegex(RuntimeError, 'jaw travel outside bound'):
            validate_observation(ref.evidence, ref.unloaded, ref.loaded, self.live)
        self.assertTrue(stability.evaluate(ref, self.live))
        self.assertFalse(stability.evaluate(ref, ref.loaded))

    def test_deck_recheck(self):
        # Use the actual F17 callback and F11 pause logic with controlled timestamps.
        from robotics_mission import f17_ros as mission
        arm = Mock()
        load = dict(uid=53, loaded_grip=self.ref)
        samples = iter([1., 1.21, 1.21, 1.34, 1.47])

        def receive(node, uid):
            self.assertEqual(uid, 53)
            node.last = node.vision_time = next(samples)
            return Mock()

        with patch.object(mission, 'fresh', side_effect=receive), \
                patch.object(mission, 'time') as clock, \
                patch.object(mission.grip, 'checked', return_value=(self.live, True)):
            clock.monotonic.side_effect = lambda: arm.last
            mission.deck_sample(arm, load, stability.Pause())
        self.assertEqual(arm.last, 1.47)
        self.assertEqual(arm.watch.verify.call_count, 5)
        arm.send.assert_not_called()
        arm.grip.assert_not_called()

    def test_real_slip(self):
        for delta in ([.004, 0., 0.], [0., 0., .0028], [.0013, 0., 0.]):
            moved = replace(self.live, relative=self.live.relative+delta)
            self.assertRaises(RuntimeError, stability.evaluate, self.ref, moved)

    def test_lost_contact_and_unsupported_motion(self):
        for bad in (replace(self.live, gap=.042),
                    replace(self.live, fingers=self.ref.evidence.command),
                    replace(self.live, fingers=self.ref.loaded.fingers),
                    replace(self.live, shift=np.array([-.0023, 0., 0.])),
                    replace(self.live, rotation=axis_angle([1., 0., 0., .15]).as_matrix())):
            self.assertRaises(RuntimeError, stability.evaluate, self.ref, bad)


class TestPair(unittest.TestCase):
    """Check all pickup orders and fail closed on insufficient evidence."""

    def test_orders(self):
        for order in permutations(COLORS):
            t = task(order)
            between, dual, redock = routes(t)
            self.assertEqual([j['cube'] for j in t.jobs], list(order))
            self.assertEqual(tuple(t.jobs[1]['goal']), between[-1])
            self.assertEqual(dual[-1], tuple(END))
            self.assertEqual(redock[-1], (slot(1)[0], DOCK))

    def test_order_and_identity(self):
        t = task()
        t.jobs[1]['uid'] = t.jobs[0]['uid']
        self.assertRaises(ValueError, routes, t)
        t = task()
        t.jobs.reverse()
        self.assertRaises(ValueError, routes, t)
        self.assertRaises(ValueError, Ride, (30, 1), 30)

    def test_pick(self):
        job = task().jobs[0]
        p = job['xyz']
        confirm_pick(job, 'yellow', 30, p, p+[0, 0, .12])
        for uid, color, rise in [(31, 'yellow', .12), (30, 'blue', .12), (30, 'yellow', .01)]:
            self.assertRaises(ValueError, confirm_pick, job, color, uid, p, p+[0, 0, rise])

    def test_loss_then_recovery(self):
        for bad in [[], sample(32), sample()+sample(35),
                    [dict(sample()[0], p=[0., 0., 0.])]]:
            p = Pocket()
            for i in range(3):
                data = p.observe(i*.1, sample())
            proof = token(data, 30)
            self.assertRaises(RuntimeError, check, p.observe(.3, bad), proof)
            for i in range(4, 9):
                data = p.observe(i*.1, sample())
            self.assertRaises(RuntimeError, check, data, proof)

    def test_gap(self):
        p = Pocket()
        for i in range(4):
            data = p.observe(i*.1, sample())
        self.assertRaises(RuntimeError, check, p.observe(1., sample()), token(data, 30))

    def test_false_arrival(self):
        r = Ride((30, 1), 31)
        self.assertRaises(RuntimeError, r.observe, record(0), 33, 1., END)
        for i in range(21):
            r.observe(record(i), 31, 1., END)
        self.assertEqual(r.frames, 1)
        self.assertRaises(RuntimeError, r.finish, END)
        for i in range(1, 21):
            r.observe(record(i), 31, i+1., END)
        self.assertRaises(RuntimeError, r.finish, END)

    def test_ride(self):
        r = Ride((30, 1), 31)
        for i, xy in enumerate(np.linspace([-2., 2.22], END, 20)):
            r.observe(record(i), 31, .12*i, xy)
        self.assertGreater(r.finish(END), .55)
        self.assertRaises(RuntimeError, r.finish, END+[.05, 0.])


if __name__ == '__main__':
    unittest.main(verbosity=2)
