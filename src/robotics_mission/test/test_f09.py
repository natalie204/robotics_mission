"""F09 offline tests of colors, task order, sensing, navigation and lift evidence."""
import itertools
import unittest

import numpy as np
from robotics_control.f04_math import rotation
from robotics_control.f05_vision import CAMERAS, axis_angle
from robotics_mission.f09_core import (
    AISLE, Catalog, READ, ROUTE, Tasks, YAW, check_segment, command, cube_color, sightings,
)


COLORS = 'yellow green red blue blue green yellow red'.split()
LABELS = 'red blue green yellow'.split()


def inventory():
    """Provide arbitrary cube IDs and a deliberately shuffled arrangement."""
    return {i+61: (name, np.array([-3+.5*i, 1.8, .03])) for i, name in enumerate(LABELS)}


def planned():
    """Bind the F08 example to sensor readings."""
    tasks = Tasks(COLORS)
    tasks.bind(inventory())
    return tasks


class TestOrdered(unittest.TestCase):
    """Cover both the nominal flow and blocked cases."""

    def test_all_matrices(self):
        """Check all 576 permutations with different spatial and task orders."""
        rows = list(itertools.permutations(LABELS))
        for first, last in itertools.product(rows, repeat=2):
            tasks = Tasks(first+last)
            tasks.bind(inventory())
            self.assertEqual([j['uid'] for j in tasks.jobs],
                             [61+LABELS.index(name) for name in first])
            self.assertEqual([j['zone'] for j in tasks.jobs], list(last))

    def test_rgb(self):
        """F07 uses actual pixels for each cube."""
        for name, pixel in zip(LABELS, [(0, 0, 190), (180, 0, 0), (0, 160, 0), (0, 190, 190)]):
            img = np.full((60, 80, 3), 80, np.uint8)
            img[20:40, 30:50] = pixel
            self.assertEqual(cube_color(img, (40, 30), (20, 20)), (name, 1.0))
            self.assertEqual(cube_color(img, (1, 5), (20, 20))[0], 'unknown')
            self.assertEqual(cube_color(img, (60, 45), (9, 9))[0], 'unknown')

    def test_pair_views(self):
        """Fuse actual camera extrinsics and reject color disagreements."""
        records = []
        for name, (offset, axis) in CAMERAS.items():
            relative = axis_angle(axis).inv().apply(np.array([.59, .25, -.067])-offset)
            records.append(dict(camera=name, id=106, position=relative, model='f05_cube',
                                color='blue', coverage=.9, orientation=[0, 0, 1, 0]))
        frame = (np.array([-2.25, 2.39, .097]), np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]))
        np.testing.assert_allclose(sightings(records, frame)[106][1], [-2., 1.8, .03])
        records[0]['color'] = 'red'
        self.assertEqual(sightings(records, frame), {})

    def test_fresh(self):
        """Require fresh consecutive observations despite duplicate frames."""
        cat = Catalog()
        for t in (1, 1, 1, 2):
            cat.update(t, inventory())
        self.assertFalse(cat.found)
        cat.update(3, {})
        for t in (4, 5, 6):
            cat.update(t, inventory())
        self.assertEqual(len(cat.found), 4)

    def test_ambiguous(self):
        """Reject missing objects and duplicate labels."""
        bad = inventory()
        del bad[62]
        with self.assertRaises(ValueError):
            Tasks(COLORS).bind(bad)
        bad[62] = ('red', np.array([-2.5, 1.8, .03]))
        with self.assertRaises(ValueError):
            Tasks(COLORS).bind(bad)

    def test_stations(self):
        """Use observed location and fixed heading to derive a 42 cm reach."""
        for job in planned().jobs:
            local = rotation(YAW).T @ (job['xyz'][:2]-job['goal'])
            np.testing.assert_allclose(local, [.42, 0.], atol=1e-8)

    def test_aisle(self):
        """Integrate the controller for all four stops with imperfect dynamics."""
        targets = list(ROUTE)
        for job in planned().jobs:
            aisle = (job['goal'][0], AISLE)
            targets.extend((aisle, job['goal'], aisle))
        pose = np.array([*READ, YAW+.014])
        for target in targets:
            for _ in range(1100):
                twist, done = command(pose, target)
                if done:
                    break
                pose[:2] += rotation(pose[2]) @ (twist[:2]*[.096, .101])
                pose[2] += .1*twist[2]
            self.assertTrue(done)
            self.assertLess(np.linalg.norm(pose[:2]-target), .0061)

    def test_blocked(self):
        """Block row crossings, walls, platform, nonfinite values and heading loss."""
        for point in [(-3.6, 1), (-2.5, 2.35), (-1., 0.), (1., 0.), (np.nan, 0.)]:
            with self.assertRaises(ValueError):
                check_segment(READ, point)
        with self.assertRaises(ValueError):
            command([*READ, 0], ROUTE[0])

    def test_lift(self):
        """Verify four different IDs and their actual measured rises."""
        tasks = planned()
        for job in tasks.jobs:
            p = job['xyz']
            tasks.complete(job['uid'], job['cube'], p, p+[0, 0, .10], p)
        self.assertEqual(tasks.done, [64, 63, 61, 62])
        with self.assertRaises(ValueError):
            tasks.complete(62, 'blue', p, p+[0, 0, .10], p)

    def test_rejections(self):
        """Never advance on wrong ID, wrong color, slip, false lift or bad return."""
        tasks = planned()
        p = tasks.jobs[0]['xyz']
        for uid, color, delta in [(61, 'yellow', [0, 0, .1]), (64, 'red', [0, 0, .1]),
                                  (64, 'yellow', [0, 0, .04]), (64, 'yellow', [.06, 0, .1])]:
            with self.assertRaises(ValueError):
                tasks.complete(uid, color, p, p+delta, p)
        with self.assertRaises(ValueError):
            tasks.complete(64, 'yellow', p, p+[0, 0, .1], p+[0, .08, 0])
        self.assertFalse(tasks.done)


if __name__ == '__main__':
    unittest.main()
