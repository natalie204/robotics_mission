"""F08 image geometry, order, confidence and freshness tests."""
import itertools
from math import cos, sin, tan
import unittest

import cv2
import numpy as np
from robotics_perception.f08_matrix import Stable, observe, sequence


RGB = dict(red=(0, 0, 255), green=(0, 255, 0), yellow=(0, 255, 255), blue=(255, 0, 0))
DEFAULT = 'yellow green red blue blue green yellow red'.split()


def scene(colors, height=.644, scale=1, shift=0, brightness=1):
    """Render the eight real F02 rectangles from world coordinates."""
    image = np.full((240*scale, 320*scale, 3), 100, np.uint8)

    def project(x, y):
        forward = -.23-.24-y
        depth = forward*cos(.65)+height*sin(.65)
        f = 160/tan(1.15/2)
        u = 160-f*(x+2.73)/depth
        v = 120+f*(height*cos(.65)-forward*sin(.65))/depth
        return round(u*scale)+shift, round(v*scale)

    for i, name in enumerate(colors):
        x, y = -3.30+.38*(i % 4), -1.60-.38*(i//4)
        corners = [project(x+a, y+b) for a, b in
                   [(-.15, -.15), (.15, -.15), (.15, .15), (-.15, .15)]]
        if name in RGB:
            cv2.fillConvexPoly(image, np.array(corners, np.int32), RGB[name])
    return (image*brightness).astype(np.uint8)


def labels(image):
    """Return labels in physical tile order."""
    return [c['color'] for c in observe(image)]


class TestF08(unittest.TestCase):
    """Exercise the reader without ROS or a Webots installation."""

    def test_default_order(self):
        """Correct both image-axis reversals."""
        self.assertEqual(labels(scene(DEFAULT)), DEFAULT)
        cells = observe(scene(DEFAULT))
        self.assertGreater(cells[0]['box'][0], cells[3]['box'][0])
        self.assertGreater(cells[0]['box'][1], cells[4]['box'][1])

    def test_pairs(self):
        """The destination for cell 01 comes from cell 05."""
        pairs = sequence(DEFAULT)['pairs']
        self.assertEqual([(r['cube'], r['zone']) for r in pairs],
                         [('yellow', 'blue'), ('green', 'green'),
                          ('red', 'yellow'), ('blue', 'red')])

    def test_all_orders(self):
        """Test the 24 x 24 possible images, including matching adjacent colors."""
        rows = list(itertools.permutations(RGB))
        for first, second in itertools.product(rows, repeat=2):
            colors = list(first+second)
            plan = sequence(labels(scene(colors)))
            self.assertEqual(plan['colors'], colors)

    def test_camera_variation(self):
        """Tolerate settling, dimmer light and small position errors."""
        for h in (.634, .668):
            for scale in (1, 2):
                self.assertEqual(labels(scene(DEFAULT, h, scale, 4, .45)), DEFAULT)

    def test_missing(self):
        """Reject a missing tile even with a colored distractor elsewhere."""
        image = scene(DEFAULT[:-1])
        image[150:200, 30:65] = RGB['red']
        self.assertEqual(labels(image)[7], 'unknown')
        with self.assertRaises(ValueError):
            sequence(labels(image))

    def test_mixed(self):
        """Reject a split central patch without enough evidence."""
        image = scene(DEFAULT)
        x, y, w, h = observe(image)[0]['box']
        image[y:y+h, x:x+w//2] = RGB['blue']
        self.assertEqual(labels(image)[0], 'unknown')

    def test_invalid_pickup(self):
        """A missing cube color cannot substitute for another one."""
        with self.assertRaises(ValueError):
            sequence(['red']+DEFAULT[1:], True)
        with self.assertRaises(ValueError):
            sequence(DEFAULT[:-1])

    def test_target_policy(self):
        """Require distinct zones by default, allow explicit repeated zones."""
        colors = DEFAULT[:-1]+['green']
        with self.assertRaises(ValueError):
            sequence(colors)
        self.assertEqual(sequence(colors, True)['target_order'], colors[4:])

    def test_stability(self):
        """Never count duplicate frames or combine two different sequences."""
        gate = Stable()
        for stamp in [1, 2, 3, 4, 4]:
            self.assertIsNone(gate.update(stamp, DEFAULT))
        other = DEFAULT[::-1]
        for stamp in range(5, 9):
            self.assertIsNone(gate.update(stamp, other))
        self.assertEqual(gate.update(9, other)['colors'], other)

    def test_reset(self):
        """Invalid frames, paused feeds and clock jumps reset the count."""
        gate = Stable()
        for i in range(6):
            gate.update(i, DEFAULT)
        self.assertIsNone(gate.update(6, []))
        self.assertEqual(gate.good, 0)
        gate.update(7, DEFAULT)
        self.assertIsNone(gate.update(2000000000, DEFAULT))
        self.assertEqual(gate.good, 1)
        self.assertIsNone(gate.update(4, DEFAULT))
        self.assertEqual(gate.good, 0)


if __name__ == '__main__':
    unittest.main()
