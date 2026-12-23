"""Synthetic model checks; not a substitute for Webots physical tests."""
import unittest

import numpy as np
from robotics_control.f05_kinematics import ArmModel
from robotics_control.f05_vision import CAMERAS, axis_angle, face_axes, fuse


def make_model():
    """Construct a five-revolute-joint test geometry with two sliding fingers."""
    xml = ['<robot name="test"><link name="base"/>']
    motors = []
    parent = 'base'
    for i, (axis, xyz) in enumerate((
        ('0 0 1', '0 0 0.12'), ('0 1 0', '0 0 0.08'),
        ('0 1 0', '0 0 0.16'), ('0 1 0', '0 0 0.16'),
        ('0 0 1', '0 0 0.10'),
    ), 1):
        name, child = f'arm{i}', f'link{i}'
        xml.append(f'<link name="{child}"/><joint name="{name}" type="revolute">'
                   f'<parent link="{parent}"/><child link="{child}"/>'
                   f'<origin xyz="{xyz}"/><axis xyz="{axis}"/></joint>')
        motors.append({'name': name, 'min': -3.1, 'max': 3.1,
                       'position_sensor': True, 'wheel': False})
        parent = child
    for side, sign in [('left', 1), ('right', -1)]:
        name = f'finger::{side}'
        xml.append(f'<link name="{side}"><collision><origin xyz="0 0 0.05"/>'
                   '<geometry><box size="0.012 0.010 0.04"/></geometry>'
                   f'</collision></link><joint name="{name}" type="prismatic">'
                   f'<parent link="{parent}"/><child link="{side}"/>'
                   f'<origin xyz="0 {sign * 0.008} 0"/><axis xyz="0 {sign} 0"/>'
                   '</joint>')
        motors.append({'name': name, 'min': 0.0, 'max': 0.035,
                       'position_sensor': True, 'wheel': False})
    return ArmModel(''.join(xml) + '</robot>', {'motors': motors})


class TestAutomaticKinematics(unittest.TestCase):
    """Model, bounded IK, and perception conversion tests."""

    def test_model(self):
        """Infer opening and TCP from model rather than stored poses."""
        model = make_model()
        np.testing.assert_allclose(model.tcp_local, [0, 0, 0.05], atol=1e-8)
        np.testing.assert_allclose(model.open, [0.035, 0.035])
        self.assertAlmostEqual(model.max_gap, 0.076)
        self.assertAlmostEqual(model.min_gap, 0.006)

    def test_fk(self):
        """Known zero joint position produces expected TCP."""
        p, direction, axis = make_model().fk(np.zeros(5))
        np.testing.assert_allclose(p, [0, 0, 0.67], atol=1e-8)
        np.testing.assert_allclose(direction, [0, 0, 1], atol=1e-8)
        self.assertAlmostEqual(abs(axis[1]), 1)

    def test_ik(self):
        """Recover a reachable downward approach from a different seed."""
        model = make_model()
        q = np.array([0.3, 0.8, 1.0, np.pi - 1.8, 0.4])
        p, direction, axis = model.fk(q)
        self.assertGreater(np.dot(direction, [0, 0, -1]), 0.99)
        result = model.solve(p, axis, q + [0.1, -0.2, 0.1, 0.1, 0.1])
        np.testing.assert_allclose(model.fk(result)[0], p, atol=0.008)

    def test_vision(self):
        """Two camera views recover a known point in base coordinates."""
        p = np.array([0.42, 0.05, -0.09])
        data = []
        for camera, (translation, rotation) in CAMERAS.items():
            r = axis_angle(rotation)
            local = r.inv().apply(p - translation)
            data.append({'camera': camera, 'model': 'f05_cube', 'id': 42,
                         'position': local, 'orientation': [0, 0, 1, 0]})
        np.testing.assert_allclose(fuse(data)[42][0], p, atol=1e-8)

    def test_axes(self):
        """Upright cube has exactly two horizontal grasp axes."""
        self.assertEqual(len(face_axes(np.eye(3))), 2)


if __name__ == '__main__':
    unittest.main()
