"""Offline regression checks for robot2 release and telemetry."""
from importlib.util import find_spec, module_from_spec
import math
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from robotics_mission.f18_core import tray_pose
from scipy.spatial.transform import Rotation


class _OfflinePlatform:
    """Replace only the Webots parent of the driver under test."""

    def on_joints(self, msg):
        raise AssertionError('The test must explicitly check delegation to Webots')


def _load_offline():
    """Execute the actual release implementation in a private module instance."""
    spec = find_spec('robotics_mission.f19_release')
    if spec is None or spec.loader is None:
        raise ImportError('Build robotics_mission and source install/setup.bash')
    private = module_from_spec(spec)
    # Never install the private release module into the normal import cache.
    # This context restores the real parent even when module execution fails.
    parent = SimpleNamespace(PlatformDriver=_OfflinePlatform)
    with patch.dict(sys.modules, {'robotics_mission.f18_driver': parent}):
        spec.loader.exec_module(private)
    return private


_release = _load_offline()
ReleaseDriver = _release.ReleaseDriver
compare = _release.compare
metrics = _release.metrics
opening_limit = _release.opening_limit


TCP = np.array([.035, .124, .060])
DOWN = np.array([0., 0., -1.])
HELD = np.array([.01553, .01557])
OPEN = np.full(2, .025)


class TestRelease(unittest.TestCase):
    def test_limit(self):
        for step in (8, 16, 32, 64):
            v = opening_limit(TCP, DOWN, HELD, OPEN, step)
            self.assertTrue(0 < v <= .008)
            self.assertLessEqual(v*step/1000., .000321)

    def test_away(self):
        for p in ([.42, 0., .06], [.035, .124, .11]):
            self.assertIsNone(opening_limit(np.array(p), DOWN, HELD, OPEN, 32))
        self.assertIsNone(opening_limit(TCP, DOWN, OPEN, OPEN, 32))

    def test_unsafe_tilt(self):
        # Rotation around one axis reproduces the reported inclination,
        # not the unknown full 3D orientation.
        r = Rotation.from_euler('x', 42.334, degrees=True).as_matrix()
        p = np.array([.036212, .12008, .043902])
        self.assertFalse(tray_pose(p, r, OPEN, OPEN)[0])
        self.assertAlmostEqual(metrics(p, r)[0], 42.334)
        self.assertLess(metrics(p, r)[1], -1.)
        self.assertGreater(metrics(p, r)[2], 37.5)

    def test_orientation_disagreement(self):
        p = np.array([.036212, .12008, .043902])
        r = Rotation.from_euler('x', 42.334, degrees=True).as_matrix()
        self.assertIn('VIEW_DIFFERENCE', compare([(p, r), (p, np.eye(3))]))
        self.assertIn('TILT_AGREEMENT', compare([(p, r), (p, r)]))
        self.assertEqual(compare([(p, r)]), 'SINGLE_VIEW')

    def test_cube_symmetry(self):
        p = np.array([.035, .124, .038])
        rot = Rotation.from_euler('x', 90., degrees=True).as_matrix()
        self.assertIn('VIEWS_CLOSE', compare([(p, rot), (p, np.eye(3))]))

    def test_flat(self):
        p = np.array([.035089, .124097, .03798])
        self.assertTrue(tray_pose(p, np.eye(3), OPEN, OPEN)[0])
        self.assertAlmostEqual(metrics(p, np.eye(3))[1], -.02)

    def test_invalid(self):
        self.assertRaises(ValueError, opening_limit, TCP, DOWN, HELD, OPEN, math.nan)

    def test_dispatch(self):
        names = ['finger::left', 'finger::right']
        calls = []
        motor = SimpleNamespace(getMaxVelocity=lambda: 10., getMinPosition=lambda: 0.,
                                getMaxPosition=lambda: .025,
                                setPosition=lambda p: calls.append(('position', p)),
                                setVelocity=lambda v: calls.append(('velocity', v)))
        driver = ReleaseDriver()
        driver.name, driver.dt = 'robot2', 32
        driver.report = lambda label: None
        driver.motors = dict.fromkeys(names, motor)
        driver.robot = SimpleNamespace(getTime=lambda: 42.)
        driver.node = SimpleNamespace(get_logger=lambda: SimpleNamespace(info=lambda s: None))
        driver.sensors = dict.fromkeys(names, SimpleNamespace(getValue=lambda: .01555))
        driver.release_model = SimpleNamespace(fingers=names, arms=[], open=OPEN,
                                               fk=lambda q: (TCP, DOWN, None))
        with patch.object(_OfflinePlatform, 'on_joints') as parent:
            driver.on_joints(SimpleNamespace(name=names, position=HELD))
            parent.assert_called_once()
            driver.on_joints(SimpleNamespace(name=names[::-1], position=OPEN))
            self.assertEqual(parent.call_count, 1)
        self.assertEqual(calls, [('velocity', .008)]*2+[('position', .025)]*2)


if __name__ == '__main__':
    unittest.main(verbosity=2)
