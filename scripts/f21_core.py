"""Plan two consecutive trips from one matrix and one live inventory."""
from copy import deepcopy
from types import SimpleNamespace

import f20_core as delivery
import numpy as np
from robotics_mission import f17_core as cargo
from robotics_mission.f09_core import AISLE, Tasks
from robotics_mission.f10_core import slot
from robotics_mission.f13_core import guard


def require(ok, message):
    if not ok:
        raise ValueError('F21 '+message)


def batches(colors):
    """Use physical slots 1 and 2 twice, without changing global job order."""
    colors = Tasks(colors).plan['colors']
    return [colors[i:4]+colors[:i]+colors[4+i:]+colors[4:4+i] for i in (0, 2)]


def bind(colors, found):
    tasks = Tasks(colors)
    tasks.bind(found)
    require(len({j['uid'] for j in tasks.jobs}) == 4 and
            all(type(j['uid']) is int and j['uid'] >= 0 for j in tasks.jobs),
            'four distinct camera IDs required')
    trips = []
    for i, sequence in enumerate(batches(colors)):
        # F17 checks all four pickup stations and uses the first two for this trip.
        local = Tasks(sequence)
        local.bind(deepcopy(found))
        routes = cargo.routes(local)
        jobs = local.jobs[:2]
        require([j['uid'] for j in jobs] == [j['uid'] for j in tasks.jobs[2*i:2*i+2]],
                'batch order differs from inventory')
        trips.append(SimpleNamespace(number=i+1, colors=sequence, jobs=jobs, routes=routes))
    return tasks.jobs, trips


def check_batch(trip, jobs):
    keys = ('index', 'cube', 'zone', 'uid')
    require(len(jobs) == 2 and
            all(all(a[k] == b[k] for k in keys) for a, b in zip(trip.jobs, jobs)),
            'handoff differs from original pair')



def staging(zones, prior):
    """Two occupied northern zones would trap the base behind the usual buffer."""
    if len(prior) == 2 and min(p[1] for p in prior) > 0:
        point = np.array([delivery.right.END[0], -1.80, .03])
        for z in zones.values():
            delta = abs(z.center[:2]-point[:2])
            require(np.any(delta > np.asarray(z.size)/2+.070) and np.linalg.norm(delta) > .49,
                    'southern staging overlaps a zone')
        return point
    return delivery.BUFFER.copy()


class Record(delivery.Delivery):
    def __init__(self, jobs, zones, point):
        super().__init__(jobs, zones)
        self.point = point.copy()

    def validate_stage(self, uid, position, rot):
        offset = np.asarray(position)-self.point
        # F20 bounds are relative to its nominal buffer. Apply the same
        # tolerance in the translated staging frame, retaining real coordinates.
        delivery.check_buffer(uid, self.jobs[1], delivery.BUFFER+offset, rot)

    def stage(self, uid, position, rot):
        require(self.buffer is None and not self.placed, 'double staging')
        self.validate_stage(uid, position, rot)
        self.buffer = np.asarray(position).copy()


def plan(zones, colors):
    """Check all floor legs including the already occupied destinations."""
    prior = []
    start = delivery.right.END
    guard(start, (float(slot(1)[0]), AISLE))
    legs = []
    for n, seq in enumerate(batches(colors)):
        jobs = delivery.right.jobs(seq)
        delivery.plan(zones, jobs)
        a, b = [zones[j['zone']].center for j in jobs]
        x, y = delivery.dock(a), delivery.dock(b)
        point = staging(zones, prior)
        park = delivery.dock(point)
        if not np.allclose(start, park):
            legs.append(delivery.path(start, park, prior, True)[0])
            start = park
        for goal, obstacles, held in [(x, prior+[point], False),
                                      (park, prior+[point, a], False),
                                      (y, prior+[a], True), (x, prior+[a, b], False)]:
            legs.append(delivery.path(start, goal, obstacles, held)[0])
            start = goal
        prior.extend([a, b])
        if n == 0:
            legs.append(delivery.path(start, delivery.right.END, prior)[0])
            start = delivery.right.END
    for p in prior[:2]:
        goal = delivery.dock(p)
        legs.append(delivery.path(start, goal, prior)[0])
        start = goal
    return legs


def verify_order(jobs, results):
    require(len(results) == len(jobs) == 4 and len({j['uid'] for j in jobs}) == 4,
            'incomplete delivery')
    keys = ('uid', 'cube', 'zone')
    for i, (job, result) in enumerate(zip(jobs, results), 1):
        require(job['index'] == i and all(result[k] == job[k] for k in keys),
                'incorrect delivery '+str(i))
    return [j['uid'] for j in jobs]
