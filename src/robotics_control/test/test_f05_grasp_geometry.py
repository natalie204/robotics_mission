"""Regression tests for the modeled proximal-jaw interference."""
import unittest
import xml.etree.ElementTree as ET

import numpy as np
from robotics_control.f05_grasp_geometry import grasp_offset, separation_margin


class TestGeometry(unittest.TestCase):
    """Check collision and raised grasp decisions."""

    def test_overlap(self):
        """A narrow jaw overlapping the cube must have negative clearance."""
        a = np.eye(3)
        gap = separation_margin(np.array([0.035, 0, 0]), a, np.array([0.019, .014, .015]),
                                np.zeros(3), a, np.full(3, .06))
        self.assertAlmostEqual(gap, -0.0045)

    def test_raise(self):
        """Raising the narrow jaw above the cube clears interference."""
        a = np.eye(3)
        gap = separation_margin(np.array([.035, 0, .0425]), a, np.array([.019, .014, .015]),
                                np.zeros(3), a, np.full(3, .06))
        self.assertAlmostEqual(gap, 0.005)

    def test_model_offset(self):
        """Offset computed from pad and proximal bounds, not a taught pose."""
        class FakeGripper:
            """Synthetic palm-frame gripper, based on the pad dimensions."""

            def __init__(self):
                self.palm = 'palm'
                self.open = np.zeros(2)
                self.forward_local = np.array([0, 0, 1])
                self.tcp_local = np.array([0, 0, .121])
                self.mapping = {}
                self.paths = {}
                self.links = {'palm': ET.fromstring('<link/>')}
                self.pads = []
                for i, side in enumerate((-1, 1)):
                    boxes = []
                    for z, dims in [(.121, [.009, .014, .032]),
                                    (.097, [.019, .014, .015])]:
                        t = np.eye(4)
                        t[:3, 3] = [side*.04, 0, z]
                        boxes.append((str(i), t, np.array(dims)))
                    self.pads.append(boxes)
                self.chosen = [boxes[0] for boxes in self.pads]

            def tf(self, link, q, f):
                """Return identity because geometry is already in palm coordinates."""
                return np.eye(4)

        self.assertAlmostEqual(grasp_offset(FakeGripper(), np.zeros(5), .06, np.eye(3)),
                               .0185)


if __name__ == '__main__':
    unittest.main()
