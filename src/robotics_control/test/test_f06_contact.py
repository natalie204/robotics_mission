"""Regression cases for measured bilateral contact and camera-proven lift."""
import unittest
from unittest.mock import patch

import numpy as np
from robotics_control import f06_grip as grip
from robotics_control import f06_loaded_grip as loaded
from robotics_control.f06_alignment import Snapshot
from robotics_control.f06_grip import (
    ContactEvidence, contact_candidate, held_contact, validate_challenge,
    verified_contact,
)


OPEN = np.full(2, .025)
CLOSED = np.zeros(2)
WIDTH = .060025
EMPTY = .021
CENTER = np.array([.420231, -.023759, -.066277])
OFFSET = .02165
LOGGED_COMMAND = np.full(2, .014511)
LOGGED_FINGERS = np.array([.015538, .015567])
CHALLENGE = LOGGED_COMMAND-.0008
# Synthetic response after a physical obstruction: distinct from the user log.
CHALLENGE_FINGERS = LOGGED_FINGERS-.00020


def sample(f, shift=0.00002, width=WIDTH, delta=None):
    """Build a joint/camera observation matching the existing F06 tuple."""
    f = np.asarray(f, dtype=float)
    if delta is None:
        delta = np.array([.00002, 0., -OFFSET])
    return f, np.zeros(5), EMPTY+sum(f), width, delta, shift


def evidence():
    """Reference after the synthetic successful second target."""
    return ContactEvidence(CHALLENGE.copy(), CHALLENGE_FINGERS.copy(),
                           np.ones(2), EMPTY+sum(CHALLENGE_FINGERS), WIDTH)


class Model:
    """Minimal position/gap simulator for independent tests."""

    open = OPEN
    closed = CLOSED

    def gap(self, _q, f):
        """Use the nominal exported gap formula."""
        return EMPTY+sum(f)

    def fk(self, q):
        """Map test joint coordinates to a Cartesian top-down TCP."""
        return q[:3], np.array([0., 0., -1.]), np.array([0., -1., 0.])


    def pad_frames(self, q, f):
        """Return ideal distal-pad centers shifted by actual joint positions."""
        point, _, sep = self.fk(q)
        return np.array([point-sep*(.015+f[0]), point+sep*(.015+f[1])]), sep


class Arm:
    """A fake arm with exact camera tuple observations, no ROS or motors."""

    model = Model()
    fingers = ['left', 'right']
    last = 0.
    vision_time = 0.

    def __init__(self):
        """Record each commanded setpoint."""
        self.commands = []

    def refresh(self):
        """No-op; fake samples are generated below."""

    def send(self, targets):
        """Record ordered motor command."""
        self.commands.append(np.array([targets[n] for n in self.fingers]))


class TestAdaptiveContact(unittest.TestCase):
    """Exercise exact logged measurements, synthetic challenge and rejection."""

    def test_logged_candidate(self):
        """52.105 mm with a symmetric residual is eligible, not proof by itself."""
        data = sample(LOGGED_FINGERS)
        self.assertAlmostEqual(data[2]*1000, 52.105)
        ok, _ = contact_candidate(data, LOGGED_COMMAND, OPEN, CLOSED, EMPTY)
        self.assertTrue(ok)
        ok, _ = contact_candidate(sample([.016262, .016265]),
                                  np.full(2, .016010), OPEN, CLOSED, EMPTY)
        self.assertFalse(ok)

    def test_challenge_plateau(self):
        """A further command change with tiny measured response confirms contact."""
        ok, _ = validate_challenge(sample(LOGGED_FINGERS), LOGGED_COMMAND,
                                    sample(CHALLENGE_FINGERS), CHALLENGE,
                                    OPEN, CLOSED, EMPTY)
        self.assertTrue(ok)

    def test_tracking_lag_rejected(self):
        """Residual alone is insufficient if fingers still track the command."""
        ok, _ = validate_challenge(sample(LOGGED_FINGERS), LOGGED_COMMAND,
                                    sample(LOGGED_FINGERS-.0008), CHALLENGE,
                                    OPEN, CLOSED, EMPTY)
        self.assertFalse(ok)

    def test_empty_or_one_sided_rejected(self):
        """Never approve empty closure or missing contact on one finger."""
        for f in (CLOSED, LOGGED_COMMAND, [.01555, .014511]):
            ok, _ = contact_candidate(sample(f), LOGGED_COMMAND, OPEN, CLOSED, EMPTY)
            self.assertFalse(ok)

    def test_moved_cube_rejected(self):
        """Reject a displaced cube even with correct bilateral readings."""
        ok, _ = contact_candidate(sample(LOGGED_FINGERS, shift=.012),
                                  LOGGED_COMMAND, OPEN, CLOSED, EMPTY)
        self.assertFalse(ok)

    def test_contact_bound(self):
        """No approval for a model aperture too close to empty or too large."""
        for f in ([.010, .010], [.024, .024]):
            ok, _ = contact_candidate(sample(f), LOGGED_COMMAND, OPEN, CLOSED, EMPTY)
            self.assertFalse(ok)

    def test_reference_not_global_bias(self):
        """Subsequent checks use the per-pick baseline, not a fixed offset."""
        e = evidence()
        self.assertTrue(held_contact(e, e.measured, e.gap)[0])
        self.assertFalse(held_contact(e, CLOSED, EMPTY)[0])
        self.assertFalse(held_contact(e, e.measured-.002, e.gap-.004)[0])
        self.assertFalse(verified_contact(e, e.measured, e.gap, WIDTH,
                                          np.zeros(3), .020)[0])

    def test_controller_replays_contact_then_challenge(self):
        """Replay the seven real targets; only the synthetic challenge can pass."""
        arm = Arm()
        real_samples = [[.023570, .023570], [.022155, .022155],
                        [.020607, .020607], [.019170, .019170],
                        [.017715, .017715], [.016262, .016265],
                        LOGGED_FINGERS, CHALLENGE_FINGERS]
        clock = [0.]

        def feedback(_arm, _uid, _reference, _command, _label, *_args, **_kw):
            """Replay the recorded trajectory and synthetic challenge."""
            clock[0] += .2
            n = len(arm.commands)
            return sample(OPEN if not n else real_samples[n-1])

        with patch.object(grip, 'fresh_sample', side_effect=feedback), \
                patch.object(grip.time, 'monotonic', side_effect=lambda: clock[0]):
            record = grip.close_verified(arm, 41, .06, CENTER)
        self.assertEqual(len(arm.commands), 8)
        self.assertIsInstance(record, ContactEvidence)
        self.assertAlmostEqual(record.gap, .051705, places=6)
        np.testing.assert_allclose(arm.commands[-2]-arm.commands[-1], [.0008, .0008])

    def test_controller_rejects_free_fingers(self):
        """A freely following gripper has no contact evidence despite its aperture."""
        arm = Arm()
        clock = [0.]

        def feedback(_arm, _uid, _reference, command, _label, *_args, **_kw):
            """Make the fingers follow every target without obstruction."""
            clock[0] += .2
            return sample(command)

        with patch.object(grip, 'fresh_sample', side_effect=feedback), \
                patch.object(grip.time, 'monotonic', side_effect=lambda: clock[0]):
            with self.assertRaises(RuntimeError):
                grip.close_verified(arm, 41, .06, CENTER)


def snap(rise, cube_rise):
    """A distinct test snapshot after commanded TCP rise and observed cube rise."""
    f = CHALLENGE_FINGERS.copy()
    p = CENTER+[0, 0, OFFSET+rise]
    q = np.r_[p, 0., 0.]
    center = CENTER+[0, 0, cube_rise]
    frame = (np.array([0., 0., .096277]), np.eye(3))
    return Snapshot(q, f, center, np.eye(3), center+frame[0], np.eye(3), frame)


class TestPhysicalProbe(unittest.TestCase):
    """Prove the cube, not just the TCP, went up."""

    def test_cube_rises_with_tcp(self):
        """Three fresh samples see an actual 20 mm rise of the same cube."""
        before = snap(0., 0.)
        after = snap(.020, .020)
        with patch.object(loaded, 'fresh', side_effect=[after, after, after]) as read:
            result, _ = loaded.probe_and_reference(Arm(), 41, .06, before, evidence())
        self.assertEqual(read.call_count, 3)
        self.assertAlmostEqual(result.world[2]-before.world[2], .020)

    def test_cube_remaining_on_ground(self):
        """Do not allow further lift if the arm rises and the cube stays put."""
        before = snap(0., 0.)
        with patch.object(loaded, 'fresh', return_value=snap(.020, 0.)):
            with self.assertRaises(RuntimeError):
                loaded.probe_and_reference(Arm(), 41, .06, before, evidence())

    def test_cube_slips_during_probe(self):
        """One successful frame cannot authorize lift if the next shows slipping."""
        before = snap(0., 0.)
        with patch.object(loaded, 'fresh', side_effect=[snap(.020, .020),
                                                           snap(.020, .002)]):
            with self.assertRaises(RuntimeError):
                loaded.probe_and_reference(Arm(), 41, .06, before, evidence())


if __name__ == '__main__':
    unittest.main()
