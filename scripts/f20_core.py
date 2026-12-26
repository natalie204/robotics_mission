"""Geometry and ordered delivery proof for the retained F19 pair."""
import math

import numpy as np
from robotics_mission import f14_core as floor
from robotics_mission import f19_core as right
from robotics_mission.f09_core import AISLE, SIZE
from robotics_mission.f14_map import fixture_colors, read_zones


BUFFER = np.array([right.END[0], right.END[1]-.420, SIZE/2])


def require(ok, message):
    if not ok:
        raise ValueError('F20 '+message)


def layout(sim, case, integrated):
    """Use the same world as the selected F19 Webots launch."""
    name = ('f17_pair_' if integrated else 'f19_right_')+str(case)+'.wbt'
    text = (sim/'worlds'/name).read_text()
    zones = read_zones(text, sim)
    for z in zones.values():
        delta = abs(z.center[:2]-BUFFER[:2])
        require(np.any(delta > np.asarray(z.size)/2+.070),
                'temporary position overlaps '+z.color)
        require(np.linalg.norm(delta) > .49, 'temporary cube too close to '+z.color)
    return zones, fixture_colors(text, sim)


def dock(position):
    p = np.asarray(position, dtype=float)
    require(p.shape == (3,) and np.isfinite(p).all(), 'bad floor target')
    return (float(p[0]), float(p[1]+.420))


def path(start, goal, obstacles, held=False):
    """Retreat before lateral motion around a released cube. Protect the whole leg."""
    start, goal = tuple(start[:2]), tuple(goal[:2])
    limits = floor.geometry(obstacles, held)
    require(min(start[0], goal[0]) > 1.70, 'outside delivery floor')
    # The robot always faces south. Clear a cube left at the current dock first.
    points = []
    x, y = start
    if y < 0:
        points += [(x, y+.22), (floor.LANE_X, y+.22)]
    else:
        points += [(x, AISLE)]
    if goal[1] < 0:
        stage = goal[1]+floor.APPROACH
        if y >= 0:
            points += [(floor.LANE_X, AISLE)]
        points += [(floor.LANE_X, stage), (goal[0], stage)]
    else:
        if y < 0:
            points += [(floor.LANE_X, AISLE)]
        points += [(goal[0], AISLE)]
    if not held and goal[1] < 0 and y > 0:
        # Keep to the destination column while the staging lane is occupied.
        direct = [(x, AISLE), (goal[0], AISLE), goal]
        if floor.checked_path(start, direct, limits):
            points = direct
    checked = floor.checked_path(start, points+[goal], limits)
    if checked is None:
        checked = floor.route(start, goal, limits)
    require(checked and all(p[0] > 1.70 for p in checked), 'no right-side path')
    return checked, limits


def plan(zones, jobs):
    require(len(jobs) == 2 and [j['index'] for j in jobs] == [1, 2],
            'expected ordered pickup pair')
    a, b = [zones[j['zone']] for j in jobs]
    require(a.color != b.color and jobs[0]['cube'] != jobs[1]['cube'], 'duplicate task')
    x, y = dock(a.center), dock(b.center)
    legs = [(right.END, x, [BUFFER], False), (x, right.END, [BUFFER, a.center], False),
            (right.END, y, [a.center], True), (y, x, [a.center, b.center], False)]
    return [path(*leg)[0] for leg in legs]


def check_buffer(uid, job, world, rot):
    require(uid == job['uid'] and job['index'] == 2, 'wrong temporary cube')
    p = np.asarray(world)
    require(p.shape == (3,) and np.isfinite(p).all()
            and np.linalg.norm(p[:2]-BUFFER[:2]) < .016 and abs(p[2]-.03) < .004,
            'temporary position outside pickup window')
    require(np.max(abs(rot[2])) >= math.cos(math.radians(5)), 'temporary cube tilted')
    return p.copy()


class Delivery:
    """Track physical IDs and evidence independently of camera order."""

    def __init__(self, jobs, zones):
        plan(zones, jobs)
        a, b = jobs
        require(all(type(j.get('uid')) is int and j['uid'] >= 0 for j in jobs)
                and a['uid'] != b['uid'], 'expected two different live IDs')
        self.jobs = tuple(dict(j) for j in jobs)
        self.zones = zones
        self.buffer = None
        self.held_again = False
        self.placed = []

    def stage(self, uid, position, rot):
        require(self.buffer is None and not self.placed, 'double staging')
        self.buffer = check_buffer(uid, self.jobs[1], position, rot)

    def reacquire(self, uid, start, end):
        require(len(self.placed) == 1 and not self.held_again and uid == self.jobs[1]['uid'],
                'wrong pickup sequence')
        require(np.linalg.norm(start-self.buffer) <= .012
                and np.linalg.norm(end[:2]-start[:2]) <= .014
                and .09 <= end[2]-start[2] <= .15, 'second cube did not follow lift')
        self.held_again = True

    def place(self, uid, label, world, rot):
        i = len(self.placed)
        require(self.buffer is not None and i < 2 and (i == 0 or self.held_again),
                'wrong placement sequence')
        job = self.jobs[i]
        require(label == job['cube'], 'wrong observed color')
        pos = floor.verify(self.zones[job['zone']], job, uid, world, rot)
        self.placed.append(pos)

    def audit(self, index, uid, label, world, rot):
        require(len(self.placed) == 2 and index in (1, 2), 'incomplete pair')
        job = self.jobs[index-1]
        pos = floor.verify(self.zones[job['zone']], job, uid, world, rot)
        require(label == job['cube'] and np.linalg.norm(pos-self.placed[index-1]) <= .012,
                'cube changed since placement')
