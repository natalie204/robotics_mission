"""Regression tests for the loaded reference, replay of the December 25 log."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from robotics_control import f06_loaded_grip as loaded
from robotics_control.f06_alignment import Snapshot
from robotics_control.f06_grip import ContactEvidence


ROWS = [
    ([0.420226, -0.026483, -0.044627],
     [0.420223, -0.026486, -0.066275],
     [-2.08, -2e-06, 0.029981],
     [0.015503, 0.015496],
     [[0.99998, -0.0, -0.00621], [0.0, 1.0, 0.00041], [0.00621, -0.00041, 0.99998]]),
    ([0.420225, -0.026483, -0.024631],
     [0.420225, -0.025883, -0.046287],
     [-2.079871, 0.000593, 0.04994],
     [0.016076, 0.014923],
     [[0.99998, 0.0, -0.00621], [-0.0, 1.0, 0.0004], [0.00621, -0.0004, 0.99998]]),
    ([0.420224, -0.026483, -0.024629],
     [0.420222, -0.026027, -0.046283],
     [-2.079874, 0.000449, 0.049943],
     [0.015998, 0.015001],
     [[0.99998, 0.0, -0.0062], [-0.0, 1.0, 0.0004], [0.0062, -0.0004, 0.99998]]),
    ([0.420224, -0.026483, -0.024628],
     [0.420222, -0.026157, -0.046282],
     [-2.079874, 0.000318, 0.049942],
     [0.015832, 0.015167],
     [[0.99998, 0.0, -0.0062], [-0.0, 1.0, 0.0004], [0.0062, -0.0004, 0.99998]]),
    ([0.420226, -0.026483, -0.00463],
     [0.420228, -0.026249, -0.026293],
     [-2.079745, 0.000218, 0.069944],
     [0.015745, 0.015254],
     [[0.99998, 2e-05, -0.00622], [-1e-05, 1.0, 0.00039], [0.00622, -0.00039, 0.99998]]),
    ([0.420225, -0.026483, -0.004629],
     [0.420223, -0.026287, -0.026289],
     [-2.07975, 0.000181, 0.069947],
     [0.01572, 0.015279],
     [[0.99998, 2e-05, -0.0062], [-2e-05, 1.0, 0.00039], [0.0062, -0.00039, 0.99998]]),
    ([0.420224, -0.026483, -0.004628],
     [0.420222, -0.026364, -0.026289],
     [-2.079751, 0.000104, 0.069946],
     [0.015625, 0.015373],
     [[0.99998, 2e-05, -0.0062], [-2e-05, 1.0, 0.00039], [0.0062, -0.00039, 0.99998]]),
    ([0.420232, -0.026484, 0.015365],
     [0.42023, -0.025812, -0.006302],
     [-2.079621, 0.000647, 0.089946],
     [0.016134, 0.014865],
     [[0.99998, 4e-05, -0.00623], [-4e-05, 1.0, 0.00038], [0.00623, -0.00038, 0.99998]]),
    ([0.420225, -0.026483, 0.015371],
     [0.420225, -0.025708, -0.006299],
     [-2.079626, 0.000752, 0.089946],
     [0.01633, 0.014669],
     [[0.99998, 4e-05, -0.00621], [-4e-05, 1.0, 0.00038], [0.00621, -0.00038, 0.99998]]),
    ([0.420225, -0.026483, 0.015372],
     [0.420223, -0.025613, -0.006298],
     [-2.079628, 0.000846, 0.089948],
     [0.016376, 0.014623],
     [[0.99998, 4e-05, -0.0062], [-4e-05, 1.0, 0.00038], [0.0062, -0.00038, 0.99998]]),
    ([0.42023, -0.026483, 0.035367],
     [0.420229, -0.025698, 0.013692],
     [-2.0795, 0.000753, 0.109947],
     [0.016299, 0.0147],
     [[0.99998, 5e-05, -0.00622], [-5e-05, 1.0, 0.00037], [0.00622, -0.00037, 0.99998]]),
    ([0.420226, -0.026483, 0.03537],
     [0.420225, -0.025745, 0.013695],
     [-2.079504, 0.000707, 0.109948],
     [0.016264, 0.014734],
     [[0.99998, 5e-05, -0.00621], [-5e-05, 1.0, 0.00037], [0.00621, -0.00037, 0.99998]]),
    ([0.420225, -0.026483, 0.035372],
     [0.420223, -0.025829, 0.013696],
     [-2.079505, 0.000622, 0.109947],
     [0.016082, 0.014916],
     [[0.99998, 5e-05, -0.00621], [-5e-05, 1.0, 0.00037], [0.00621, -0.00037, 0.99998]]),
    ([0.420228, -0.026483, 0.055367],
     [0.420235, -0.028102, 0.033682],
     [-2.079372, -0.001659, 0.129939],
     [0.013848, 0.017151],
     [[0.99998, 6e-05, -0.00624], [-6e-05, 1.0, 0.00037], [0.00624, -0.00037, 0.99998]]),
]


class Model:
    """Offline model with the observed YouBot pad travel and logged TCP."""

    open = np.full(2, .025)
    closed = np.zeros(2)
    arms = [f'arm{i}' for i in range(1, 6)]
    fingers = ['finger::left', 'finger::right']

    def fk(self, q):
        """Use logged TCP as test coordinates, with the measured down/sep axes."""
        return q[:3], np.array([0., 0., -1.]), np.array([0., -1., 0.])

    def pad_frames(self, q, f):
        """Translate two pad centers according to individual motor readings."""
        p, _, sep = self.fk(q)
        return np.array([p-sep*(.015+f[0]), p+sep*(.015+f[1])]), sep

    def gap(self, _q, f):
        """Return the nominal distal inner clearance."""
        return .021+sum(f)


class Arm:
    """Fake arm with no actuators or ROS calls."""

    model = Model()


def snapshots():
    """Reconstruct logged points; infer translation only for the offline replay."""
    out = []
    for tcp, cube, world, fingers, rot in ROWS:
        q = np.r_[tcp, 0., 0.]
        center, world, rotation, f = map(np.array, (cube, world, rot, fingers))
        frame = (world-center, np.eye(3))
        out.append(Snapshot(q, f, center, rotation, world, rotation, frame))
    return out


def evidence():
    """Strict bilateral contact reference recorded before lifting."""
    return ContactEvidence(np.full(2, .013713), np.array([.015503, .015496]),
                           np.ones(2), .051999, .060025)


def reference():
    """Build the loaded reference from the three actual probe observations."""
    s = snapshots()
    with patch.object(loaded, 'fresh', side_effect=s[1:4]):
        _, ref = loaded.probe_and_reference(Arm(), 41, .06, s[0], evidence())
    return ref


class TestLoadedGrip(unittest.TestCase):
    """Check compensated tracking and actual failure modes."""

    def test_log_replay(self):
        """Replay the real probe, 40/60/80 mm steps and single final 100 mm sample."""
        s = snapshots()
        ref = reference()
        self.assertAlmostEqual(ref.loaded.gap*1000, 51.999, places=2)
        previous = s[3]
        for first in (4, 7, 10):
            with patch.object(loaded, 'fresh', side_effect=s[first:first+3]):
                previous = loaded.verify_loaded_lift_step(
                    Arm(), 41, .06, s[0], previous, ref)
        # Only one final sample was actually logged before the old check aborted.
        final = s[-1]
        obs, slip, residual = loaded.validate_loaded(
            Model(), final.q, final.f, final.center, final.rotation, .06, ref, 41)
        loaded.check_rise(Model(), s[0], previous, final, obs, ref.unloaded,
                          loaded.observe_snapshot(Model(), previous, .06))
        self.assertAlmostEqual((final.world[2]-s[0].world[2])*1000, 99.958, places=3)
        self.assertAlmostEqual((obs.shift-ref.unloaded.shift)[0]*1000, 1.655, places=3)
        self.assertLess(np.linalg.norm(slip)*1000, 0.2)
        self.assertAlmostEqual(np.sum(residual)*1000, 3.573, places=3)
        self.assertLess(np.min(residual)*1000, .75)

    def test_real_vertical_slip(self):
        """A stationary jaw with a cube dropping 4 mm must fail."""
        s, ref = snapshots()[-1], reference()
        with self.assertRaises(RuntimeError):
            loaded.validate_loaded(Model(), s.q, s.f, s.center+[0, 0, -.004],
                                   s.rotation, .06, ref, 41)

    def test_real_lateral_slip(self):
        """A cube sliding without a corresponding jaw shift must fail."""
        s, ref = snapshots()[-1], reference()
        with self.assertRaises(RuntimeError):
            loaded.validate_loaded(Model(), s.q, s.f, s.center+[0, -.004, 0],
                                   s.rotation, .06, ref, 41)

    def test_contact_lost(self):
        """Reject narrowing to the free target even if vision is unchanged."""
        s, ref = snapshots()[-1], reference()
        with self.assertRaises(RuntimeError):
            loaded.validate_loaded(Model(), s.q, evidence().command, s.center,
                                   s.rotation, .06, ref, 41)

    def test_excess_jaw_travel(self):
        """A constant aperture alone cannot justify unlimited differential motion."""
        s, ref = snapshots()[0], reference()
        with self.assertRaises(RuntimeError):
            loaded.validate_loaded(Model(), s.q, s.f+[-.004, .004],
                                   s.center+[0, -.004, 0], s.rotation, .06, ref, 41)

    def test_reference_not_rebased(self):
        """Do not accept accumulated slow slip through successive rebasing."""
        s, ref = snapshots()[3], reference()
        for drift in (.001, .002):
            loaded.validate_loaded(Model(), s.q, s.f, s.center+[0, 0, -drift],
                                   s.rotation, .06, ref, 41)
        with self.assertRaises(RuntimeError):
            loaded.validate_loaded(Model(), s.q, s.f, s.center+[0, 0, -.004],
                                   s.rotation, .06, ref, 41)

    def test_wrong_cube(self):
        """Never reuse the reference for a different cube."""
        s, ref = snapshots()[-1], reference()
        with self.assertRaises(RuntimeError):
            loaded.validate_loaded(Model(), s.q, s.f, s.center, s.rotation, .06, ref, 42)

    def test_probe_not_risen(self):
        """No loaded reference is created if only the arm went up."""
        s = snapshots()
        bad = replace(s[1], center=s[0].center, world=s[0].world)
        with patch.object(loaded, 'fresh', return_value=bad):
            with self.assertRaises(RuntimeError):
                loaded.probe_and_reference(Arm(), 41, .06, s[0], evidence())

    def test_transport_requires_live_same_id(self):
        """Check valid carry, missing cube, mismatched/stale streams and slip."""
        s, ref = snapshots()[-1], reference()
        model = Model()
        payload = dict(uid=41, model=model, q=s.q, size=.06, loaded_grip=ref)
        joints = dict(zip(model.arms+model.fingers, np.r_[s.q, s.f]))
        objects = {41: (s.center, s.rotation)}
        loaded.validate_carry_payload(payload, joints, objects, 10., 10., 10.1)
        for obj, j_time, v_time in (({}, 10., 10.), ({42: objects[41]}, 10., 10.),
                                    (objects, 9.0, 10.), (objects, 10., 9.4),
                                    ({41: (s.center+[0, 0, -.005], s.rotation)},
                                     10., 10.)):
            with self.assertRaises(RuntimeError):
                loaded.validate_carry_payload(payload, joints, obj, j_time, v_time, 10.1)


if __name__ == '__main__':
    unittest.main()
