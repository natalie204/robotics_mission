"""F09 task ledger, image voting and fixed-heading aisle geometry."""
import math

import numpy as np
from robotics_control.f04_math import limits, rotation, segment_hits, wrap
from robotics_control.f05_vision import fuse
from robotics_control.f06_math import station, to_world
from robotics_perception.f07_colors import HUES, masks_for, vote
from robotics_perception.f08_matrix import sequence


# robotictreehashset
YAW = -math.pi/2
READ = (-2.73, -.23)
AISLE = 2.39
ROUTE = ((-3.455, -.23), (-3.455, 1.1), (-3.455, AISLE), (-2.25, AISLE))
ROW = (-3.0, -1.5, 1.80)
LIFT = .10
SIZE = .06


def cube_color(image, position, size):
    """Vote on the central image pixels of a recognition box, ignoring metadata."""
    x, y = map(int, position)
    w, h = map(int, size)
    a, b = max(2, int(w*.19)), max(2, int(h*.19))
    if (min(w, h) < 7 or x-a < 0 or y-b < 0 or
            x+a >= image.shape[1] or y+b >= image.shape[0]):
        return 'unknown', 0.
    crop = image[y-b:y+b+1, x-a:x+a+1]
    return vote(masks_for(crop), (0, 0, 2*a+1, 2*b+1), fraction=.62)


def sightings(records, frame):
    """Pair measured position and HSV by camera object ID, reject contradictions."""
    result = {}
    for uid, (center, _) in fuse(records).items():
        labels = {r['color'] for r in records if r['id'] == uid and
                  r['color'] in HUES and r['coverage'] >= .62}
        if len(labels) != 1:
            continue
        world = to_world(center, frame)
        if np.isfinite(world).all():
            result[uid] = (labels.pop(), world)
    return result


def in_row(p):
    """Limit acquisition to the known floor strip, independent of cube color."""
    return (ROW[0]-.025 <= p[0] <= ROW[1]+.025 and
            abs(p[1]-ROW[2]) <= .022 and abs(p[2]-SIZE/2) <= .012)


class Catalog:
    """Build one stable, unambiguous inventory from fresh stationary views."""

    def __init__(self):
        """Use independent runs for every visible object."""
        self.found = {}
        self.history = {}
        self.last = -math.inf

    def update(self, stamp, observed):
        """Require three distinct observations before recording an ID."""
        if not math.isfinite(stamp) or stamp <= self.last:
            return
        if stamp-self.last > 1:
            self.history.clear()
        self.last = stamp
        current = {}
        for uid, (color, p) in observed.items():
            if color not in HUES or not in_row(p):
                continue
            samples = self.history.get(uid, [])
            if samples and (color != samples[0][0] or
                            np.linalg.norm(p-samples[0][1]) > .012):
                samples = []
            current[uid] = (samples+[(color, p.copy())])[-3:]
            if len(current[uid]) == 3:
                for key, (label, xyz) in self.found.items():
                    if key == uid:
                        if label != color or np.linalg.norm(p-xyz) > .02:
                            raise ValueError('Inconsistent color or position for same cube')
                    elif label == color or np.linalg.norm(p[:2]-xyz[:2]) < .32:
                        raise ValueError('Duplicate cube color or unsafe spacing')
                self.found[uid] = (color, np.mean([s[1] for s in current[uid]], axis=0))
        self.history = current


class Tasks:
    """Freeze one matrix and commit each pickup only after physical verification."""

    def __init__(self, colors):
        """Validate the two rows with F08 before any navigation."""
        self.plan = sequence(colors)
        self.jobs = []
        self.done = []

    def bind(self, found):
        """Map each requested color to one visually identified object."""
        if self.jobs or len(found) != 4 or {v[0] for v in found.values()} != set(HUES):
            raise ValueError('Need four different IDs and four different colors')
        by_color = {color: (uid, p) for uid, (color, p) in found.items()}
        jobs = []
        for pair in self.plan['pairs']:
            uid, p = by_color[pair['cube']]
            if not in_row(p) or any(np.linalg.norm(p[:2]-j['xyz'][:2]) < .32 for j in jobs):
                raise ValueError('Cube outside approved row or too close to another cube')
            goal = station(p[:2], [.42, 0], YAW)
            jobs.append(dict(pair, uid=uid, xyz=p.copy(), goal=goal))
        self.jobs = jobs

    def verify_lift(self, uid, color, before, after):
        """Prove actual vertical motion of the expected cube in order."""
        if len(self.done) >= len(self.jobs):
            raise ValueError('No pending task')
        job = self.jobs[len(self.done)]
        rise = float(after[2]-before[2])
        if (uid != job['uid'] or color != job['cube'] or not in_row(before) or
                not np.isfinite(after).all() or np.linalg.norm(before-job['xyz']) > .025 or
                np.linalg.norm(after[:2]-before[:2]) > .025 or
                not LIFT-.012 <= rise <= LIFT+.018):
            raise ValueError('Incorrect ID, color, displacement or lift height')
        return rise

    def complete(self, uid, color, before, after, returned):
        """No duplicate pickups or early commits on a failed release."""
        self.verify_lift(uid, color, before, after)
        if (uid in self.done or not in_row(returned) or
                np.linalg.norm(returned-before) > .025):
            raise ValueError('Cube did not return to its starting position')
        self.done.append(uid)


# F09_ROUTE_V2
# F04's original cube-row mask is replaced only for the existing stowed F09 lab.
F04_ROW = (-3.48, -1.02, 1.32, 2.28)
ROW_MARGIN = .395
ROW_BOX = (ROW[0]-ROW_MARGIN, ROW[1]+ROW_MARGIN,
           ROW[2]-ROW_MARGIN, ROW[2]+ROW_MARGIN)


def obstacles():
    """Locate the central platform geometrically, regardless of F04 list order."""
    bounds, blocks = limits('robot1')
    boxes = []
    platforms = 0
    for i, block in enumerate(blocks):
        rect = tuple(float(v) for v in block)
        if len(rect) != 4 or not all(math.isfinite(v) for v in rect):
            raise ValueError(f'Invalid F04 rectangle {i}: {rect}')
        x0, x1, y0, y1 = rect
        if x0 >= x1 or y0 >= y1:
            raise ValueError(f'Invalid F04 rectangle {i}: {rect}')
        if x0 < 0 < x1 and y0 < 0 < y1:
            boxes.append(('platform', rect))
            platforms += 1
        elif not all(abs(a-b) < 1e-8 for a, b in zip(rect, F04_ROW)):
            # Preserve unrecognized exclusions rather than guessing their purpose.
            boxes.append((f'F04_extra_{i}', rect))
    if platforms != 1:
        raise ValueError(f'Expected one central platform, got F04 blocks={blocks}')
    boxes.append(('pickup_row', ROW_BOX))
    return bounds, boxes


def xy(point):
    """Keep enough digits to diagnose a millimetre-scale rejection."""
    return f'({float(point[0]):.6f},{float(point[1]):.6f})'


class RouteBlocked(ValueError):
    """A motion proposal failed a geometric check."""


def check_segment(a, b, phase='route'):
    """Check the whole segment, retaining all known geometric exclusions."""
    bounds, boxes = obstacles()
    lo, hi, bottom, top = bounds
    for p in (a, b):
        if not (lo <= p[0] <= min(hi, -.5) and bottom <= p[1] <= top):
            raise RouteBlocked(f'{phase} obstacle=bounds start={xy(a)} end={xy(b)} '
                               f'bounds={bounds}')
    for name, rect in boxes:
        if segment_hits(a, b, rect):
            raise RouteBlocked(f'{phase} obstacle={name} start={xy(a)} end={xy(b)} '
                               f'box={rect}')


def validate_stations(jobs):
    """Check all stations before any pickup. Never trade guard clearance for reach."""
    if len(jobs) != 4:
        raise ValueError('Expected four bound jobs')
    approved = []
    for job in jobs:
        p = job['xyz']
        label = f"pickup[{job['index']}] id={job['uid']} color={job['cube']} cube={xy(p)}"
        if not in_row(p):
            raise RouteBlocked(label+' outside pickup strip')
        # A 6 mm arrival tolerance must not put the base inside the row guard.
        # Use only the tested reach window, 420 to 426 mm.
        for extra_mm in (0, 2, 4, 6):
            reach = .420+extra_mm/1000
            goal = np.asarray(station(p[:2], [reach, 0], YAW), dtype=float)
            expected = np.array([p[0], p[1]+reach])
            if goal.shape != (2,) or not np.allclose(goal, expected, atol=1e-7, rtol=0):
                raise RouteBlocked(f'{label} invalid station={goal} expected={expected}')
            try:
                check_segment((goal[0], AISLE), goal, label)
                check_segment(goal, (goal[0], goal[1]-.007), label+' arrival-buffer')
            except RouteBlocked:
                if extra_mm == 6:
                    raise
                continue
            approved.append(goal)
            break
    for job, goal in zip(jobs, approved):
        job['goal'] = goal


def command(pose, target):
    """F04 holonomic feedback with a tighter tolerance for the pickup station."""
    pos = np.asarray(pose[:2], dtype=float)
    err = np.asarray(target)-pos
    angle = wrap(YAW-pose[2])
    if not np.isfinite(np.r_[pose, target]).all() or abs(angle) > .12:
        raise ValueError('Lost fixed heading or invalid telemetry')
    check_segment(pos, target, 'drive-to-goal')
    distance = float(np.linalg.norm(err))
    done = distance <= .006 and abs(angle) <= .012
    speed = min(.058, .82*distance)
    world = err*(speed/max(distance, 1e-9)) if distance > .005 else np.zeros(2)
    if tuple(target) in ROUTE[1:3]:
        # The west lane only has 45 mm to the map bound and 60 mm to the row.
        # Correct sideways error independently of the remaining forward distance.
        cross = abs(err[0])
        forward = .046 if cross <= .010 else (.018 if cross <= .020 else 0.)
        world = np.array([np.clip(1.45*err[0], -.028, .028),
                          np.clip(.82*err[1], -forward, forward)])
    check_segment(pos, pos+.5*world, 'drive-prediction')
    twist = np.r_[rotation(pose[2]).T @ world, np.clip(angle, -.10, .10)]
    return (np.zeros(3) if done else twist), done
