"""Offline geometry, routing, release and mission acceptance tests."""
import itertools
from pathlib import Path
import tempfile
import unittest

import numpy as np
from robotics_control.f04_math import rotation
from robotics_mission.f09_core import YAW
from robotics_mission.f14_core import check_plan, geometry, legal, route, steer, verify
from robotics_mission.f14_map import RGB, Zone, read_zones


class TestF14(unittest.TestCase):
    """Exercise all target permutations without starting Webots."""

    def setUp(self):
        """Use synthetic destinations to avoid depending on a particular course map."""
        self.zones = {c: Zone(c, np.array([2.6, y, .03]), (.48, .48))
                      for c, y in zip(RGB, (-1.8, -.6, .6, 1.8))}
        self.job = dict(uid=41, index=1, cube='yellow', zone='blue')
        self.blue = self.zones['blue']

    def test_orders(self):
        """All permutations, including independent pickup and drop colors."""
        for names in itertools.permutations(RGB):
            jobs = [dict(index=i+1, zone=z) for i, z in enumerate(names)]
            paths = check_plan(self.zones, jobs)
            self.assertEqual(len(paths), 4)
            for name, (loaded, _) in zip(names, paths):
                self.assertTrue(np.allclose(loaded[-1], self.zones[name].center[:2]+[0, .42]))

    def test_no_center(self):
        """Deny loaded crossing and blocked paths through the platform."""
        limits = geometry([], True)
        self.assertFalse(legal([.46, 2.], [-.46, 2.], limits))
        self.assertFalse(legal([.46, 2.], [2.4, -1.], limits))
        with self.assertRaises(ValueError):
            route([.46, 2.], [-.46, 2.], limits)

    def test_previous_drop(self):
        """Every segment must avoid the previous cube."""
        limits = geometry([[2.6, 0., .03]], True)
        p = (2.6, 2.)
        path = route(p, (2.6, -1.), limits)
        self.assertGreater(len(path), 1)
        for q in path:
            self.assertTrue(legal(p, q, limits))
            p = q

    def test_feedback(self):
        """Follow actual planned segments on an ideal holonomic base."""
        pose = np.array([.46, 1.757, YAW])
        limits = geometry([], True)
        for goal in check_plan(self.zones, [self.job])[0][0]:
            for _ in range(1500):
                velocity, done = steer(pose, goal, limits, True)
                if done:
                    break
                pose[:2] += rotation(YAW) @ velocity[:2]*.08
            self.assertTrue(done)

    def test_placement(self):
        """Refuse the wrong destination, wrong ID, wrong height or excessive drift."""
        z = self.blue
        verify(z, self.job, 41, z.center, np.eye(3))
        for zone, uid, d in ((z, 43, [0, 0, 0]), (self.zones['yellow'], 41, [0, 0, 0]),
                             (z, 41, [0, 0, .02]), (z, 41, [.05, 0, 0])):
            with self.assertRaises(ValueError):
                verify(zone, self.job, uid, zone.center+d, np.eye(3))

    def test_zone_fields(self):
        """Accept explicit and default fields. Reject missing or duplicate colors."""
        with tempfile.TemporaryDirectory() as folder:
            proto = Path(folder)/'protos'
            proto.mkdir()
            (proto/'TargetZone.proto').write_text(
                'PROTO TargetZone [ field SFColor color 1 0 0 field SFVec3f size .5 .5 .002 ]')
            parts = []
            for i, (name, rgb) in enumerate(RGB.items()):
                field = '' if name == 'red' else 'color '+' '.join(map(str, rgb))
                parts.append(f'DEF ZONE_{name} TargetZone {{ translation 2 {i-1} .001 {field} }}')
            self.assertEqual(set(read_zones('\n'.join(parts), folder)), set(RGB))
            for bad in (parts[:-1], parts+parts[:1]):
                with self.assertRaises(ValueError):
                    read_zones('\n'.join(bad), folder)
