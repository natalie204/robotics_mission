"""Reproduce the observed jaw excursions with controlled sensor hypotheses."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np
from robotics_control.f06_grip import ContactEvidence
from robotics_control.f06_loaded_grip import (
    LoadedGripReference, jaw_observation, validate_observation,
)
from robotics_mission.f11_stability import Pause, carry_check, evaluate, ramp


class Model:
    """Symmetric prismatic gripper, in meters."""

    closed = np.zeros(2)
    arms = [f'arm{i}' for i in range(1, 6)]
    fingers = ['finger::left', 'finger::right']

    def fk(self, q):
        """Use a fixed palm and vertical approach."""
        return np.zeros(3), np.array([0., 0., -1.]), np.array([0., -1., 0.])

    def pad_frames(self, q, f):
        """Move pad centers according to the two measured joints."""
        sep = self.fk(q)[2]
        return np.array([-sep*(.015+f[0]), sep*(.015+f[1])]), sep

    def gap(self, q, f):
        """Return the aperture implied by the F05 model."""
        return .021+sum(f)


def sample(shift):
    """Synthesize the stated lateral shift with fixed gap and cube-to-pad pose."""
    f = np.array([15.4995-shift, 15.4995+shift])*.001
    center = np.array([0., -shift, -21.609])*.001
    return jaw_observation(Model(), np.zeros(5), f, center, np.eye(3), .06)


def reference():
    """Reconstruct the first run's rounded pre-lift and loaded jaw readings."""
    before = sample(.0085)
    e = ContactEvidence(np.full(2, .013778), before.fingers, np.ones(2), before.gap, .06)
    return LoadedGripReference(41, e, before, sample(-1.6215))


class TestStability(unittest.TestCase):
    """Check that the F11-specific policy never disables the F06 safety tests."""

    def test_logged_travel(self):
        """The two measured excursions require rechecking when the cube follows."""
        ref = reference()
        for delta in (3.06554933, 3.16957292):
            obs = sample(delta-1.6215)
            with self.assertRaisesRegex(RuntimeError, 'jaw travel'):
                validate_observation(ref.evidence, ref.unloaded, ref.loaded, obs)
            self.assertTrue(evaluate(ref, obs))
        np.testing.assert_allclose(ref.loaded.shift, [-.0016215, 0, 0], atol=1e-10)

    def test_slip(self):
        """A simultaneous real slip, rotation, or contact loss must stop immediately."""
        ref = reference()
        a = sample(3.16957292-1.6215)
        for change in ([.0031, 0, 0], [0, 0, .0026], [0, .0014, 0]):
            with self.assertRaises(RuntimeError):
                evaluate(ref, replace(a, relative=a.relative+change))
        for bad in (replace(a, rotation=np.array([[.98, -.2, 0], [.2, .98, 0], [0, 0, 1]])),
                    replace(a, gap=.048), replace(a, fingers=np.full(2, .013778)),
                    replace(a, shift=a.shift+[0, .0016, 0]), sample(1.86)):
            with self.assertRaises(RuntimeError):
                evaluate(ref, bad)

    def test_normal_motion(self):
        """Previously accepted observations remain below the pause gate."""
        for mm in (-1.6215, -.88, 1.052):
            self.assertFalse(evaluate(reference(), sample(mm)))

    def test_pairs(self):
        """Repeated motor readings or repeated camera readings cannot unlock motion."""
        gate = Pause()
        for now, joint, vision in [(0, 0, 0), (.3, .3, .3), (.4, .4, .3), (.5, .3, .5),
                                   (.6, .6, .6)]:
            self.assertTrue(gate.hold(True, now, joint, vision, .00317))
        self.assertFalse(gate.hold(True, .8, .8, .8, .00317))
        self.assertFalse(gate.hold(True, .9, .9, .9, .00317))
        self.assertFalse(gate.hold(False, 1., 1., 1., .002))
        self.assertTrue(gate.hold(True, 1.2, 1.2, 1.2, .00317))
        with self.assertRaisesRegex(RuntimeError, 'timeout'):
            gate.hold(True, 4.3, 4.3, 4.3, .00317)

    def test_bad_streams(self):
        """No stale, missing, mismatched ID or changed posture may pass."""
        model = Model()
        ref = reference()
        joints = dict(zip(model.arms+model.fingers, np.r_[np.zeros(5), ref.loaded.fingers]))
        nav = SimpleNamespace(
            payload=dict(uid=41, model=model, size=.06, q=np.zeros(5), loaded_grip=ref),
            joint_time=2., vision_time=2., joints=joints, objects={})
        with self.assertRaises(RuntimeError):
            carry_check(nav, 2.)
        nav.objects[41] = (ref.loaded.midpoint+np.array([0., 0., -.021609]), np.eye(3))
        self.assertFalse(carry_check(nav, 2.)[1])
        with self.assertRaises(RuntimeError):
            carry_check(nav, 3.)
        nav.payload['loaded_grip'] = replace(ref, uid=50)
        with self.assertRaises(RuntimeError):
            carry_check(nav, 2.)
        nav.payload['loaded_grip'] = ref
        nav.joints['arm3'] = .08
        with self.assertRaises(RuntimeError):
            carry_check(nav, 2.)

    def test_ramp(self):
        """Limit wheel acceleration including normal braking."""
        prev = np.zeros(4)
        for command in [np.array([1., -.8, -.9, 1.]), np.zeros(4)]:
            for _ in range(20):
                current = ramp(prev, command, .07)
                self.assertLessEqual(np.max(abs(current-prev)), .105001)
                prev = current
            np.testing.assert_allclose(prev, command)
