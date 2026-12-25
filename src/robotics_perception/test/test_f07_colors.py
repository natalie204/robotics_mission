"""Regression tests for F07 HSV classification and ROS image decoding."""
import unittest

import cv2
import numpy as np
from robotics_perception.f07_colors import (
    LAB, LabCheck, decode_image, lab_votes, masks_for, regions, summary, vote,
)


def card():
    """Create a synthetic camera frame with four colored targets on gray."""
    img = np.full((240, 320, 3), 115, np.uint8)
    for (x, y, _), bgr in zip(LAB, [(0, 255, 255), (0, 0, 255),
                                   (0, 255, 0), (255, 0, 0)]):
        img[y-11:y+12, x-18:x+19] = bgr
    return img


class TestF07(unittest.TestCase):
    """Cover both red bands, four target colors, noise and bad observations."""

    def test_four_colors(self):
        """Classify all colors under three simulated lighting levels."""
        for factor in (1, .6, .3):
            masks = masks_for((card()*factor).astype(np.uint8))
            self.assertEqual([x['color'] for x in lab_votes(masks)],
                             ['yellow', 'red', 'green', 'blue'])
            self.assertEqual(summary(regions(masks)),
                             dict(yellow=1, red=1, green=1, blue=1))

    def test_red_wrap(self):
        """Cover both HSV red intervals."""
        for hue in (0, 6, 174, 179):
            data = np.full((32, 32, 3), (hue, 250, 220), np.uint8)
            bgr = cv2.cvtColor(data, cv2.COLOR_HSV2BGR)
            self.assertEqual(vote(masks_for(bgr), (0, 0, 32, 32))[0], 'red')

    def test_distractors(self):
        """Reject black, white, gray, dark, orange and purple pixels."""
        for bgr in ((0, 0, 0), (255, 255, 255), (85, 85, 85), (0, 0, 20),
                    (0, 128, 255), (255, 0, 255)):
            img = np.full((24, 24, 3), bgr, np.uint8)
            self.assertEqual(regions(masks_for(img)), [])

    def test_padded_bgra(self):
        """Drop alpha and padding without changing color order."""
        src = card()
        data = np.zeros((240, 320*4+8), np.uint8)
        data[:, :1280] = cv2.cvtColor(src, cv2.COLOR_BGR2BGRA).reshape(240, -1)
        image = decode_image(data.tobytes(), 320, 240, 1288, 'bgra8')
        np.testing.assert_array_equal(image, src)

    def test_rgb(self):
        """Normalize alternate RGB channel orders."""
        src = card()
        for code, encoding, n in [(cv2.COLOR_BGR2RGB, 'rgb8', 3),
                                  (cv2.COLOR_BGR2RGBA, 'rgba8', 4)]:
            data = cv2.cvtColor(src, code)
            image = decode_image(data.tobytes(), 320, 240, 320*n, encoding)
            np.testing.assert_array_equal(image, src)

    def test_bad_image(self):
        """Malformed images must fail explicitly."""
        for step, encoding in [(10, 'bgra8'), (1280, 'bgra8'), (320, 'mono8')]:
            with self.assertRaises(ValueError):
                decode_image(b'abc', 320, 240, step, encoding)

    def test_unknown(self):
        """No forced label in a mixed ROI."""
        img = np.zeros((20, 20, 3), np.uint8)
        img[:10, :, 0] = 220
        img[10:, :, 2] = 220
        self.assertEqual(vote(masks_for(img), (0, 0, 20, 20))[0], 'unknown')

    def test_stability(self):
        """Repeated timestamps cannot count twice, and wrong layouts reset."""
        check = LabCheck()
        votes = lab_votes(masks_for(card()))
        self.assertFalse(check.update((1, 0), votes))
        self.assertFalse(check.update((1, 0), votes))
        self.assertEqual(check.good, 1)
        self.assertFalse(check.update((2, 0), votes[::-1]))
        self.assertEqual(check.good, 0)
        self.assertEqual([check.update((i, 0), votes) for i in range(3, 8)],
                         [False, False, False, False, True])

    def test_repeated_blobs(self):
        """Keep two independent red regions, discard speckle."""
        img = card()
        img[2:14, 2:14] = (0, 0, 255)
        img[200, 200] = (0, 0, 255)
        self.assertEqual(summary(regions(masks_for(img)))['red'], 2)


if __name__ == '__main__':
    unittest.main()
