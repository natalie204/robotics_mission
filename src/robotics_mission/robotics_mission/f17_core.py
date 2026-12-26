"""Ordered two-cube routes and sampled physical evidence for robot1."""
import math

import numpy as np
from robotics_mission.f09_core import AISLE, check_segment, validate_stations
from robotics_mission.f10_core import DOCK, route, slot
from robotics_mission.f15_core import measure
from robotics_mission.f16_core import observations


def routes(tasks):
    """Check all stations first and keep matrix order even at the two deck slots."""
    jobs = tasks.jobs
    validate_stations(jobs)
    a, b = jobs[:2]
    for i, job in enumerate((a, b)):
        pair = tasks.plan['pairs'][i]
        if any(job[k] != pair[k] for k in ('index', 'cube', 'zone')) or job['index'] != i+1:
            raise ValueError('F17 matrix order changed')
    if a['uid'] == b['uid'] or a['cube'] == b['cube']:
        raise ValueError('F17 duplicate pickup')
    x, y = a['goal'][0], b['goal'][0]
    between = [(x, AISLE), (y, AISLE), tuple(b['goal'])]
    dual = route(b)
    # Back away before changing the dock, including with a cube in the tray.
    redock = [(slot(2)[0], AISLE), (slot(1)[0], AISLE), (slot(1)[0], DOCK)]
    start = a['goal']
    for goal in between+dual+redock:
        check_segment(start, goal, 'F17')
        start = goal
    return between, dual, redock


def confirm_pick(job, label, uid, before, after):
    """Prove the measured world lift from the right pickup station."""
    rise = float(after[2]-before[2])
    if (uid != job['uid'] or label != job['cube']
            or not np.isfinite(np.r_[before, after]).all()
            or np.linalg.norm(before-job['xyz']) > .024
            or np.linalg.norm(after[:2]-before[:2]) > .020 or not .100 <= rise <= .139):
        raise ValueError(f'F17 invalid pickup uid={uid} color={label} rise={rise}')
    return rise


class Pocket:
    """Track uninterrupted occupancy by ID across ROS client changes."""

    def __init__(self):
        """One instance lives in the driver for the duration of the launch."""
        self.last = self.uid = None
        self.epoch = self.samples = 0

    def observe(self, stamp, objects):
        """Start a new interval on a gap, invalid reading, or change of ID."""
        uid = None
        reason = ''
        try:
            uid, _, _ = measure(objects)
        except (ValueError, KeyError, TypeError) as err:
            reason = str(err)
        if not math.isfinite(stamp):
            raise ValueError('Bad tray time')
        if (self.last is None or not 0 < stamp-self.last <= .32 or uid != self.uid):
            self.epoch += 1
            self.samples = 0
        self.last, self.uid = stamp, uid
        self.samples = self.samples+1 if uid is not None else 0
        return dict(t=stamp, epoch=self.epoch, uid=uid, samples=self.samples, reason=reason)


def token(data, uid):
    """Capture a validated interval after stow, before robot1 departs."""
    if (data['uid'] != uid or data['samples'] < 3 or not math.isfinite(data['t'])
            or data['epoch'] < 1):
        raise RuntimeError(f'F17 missing tray proof for {uid}: {data}')
    return uid, data['epoch']


def check(data, expected):
    """Refuse even a transient loss hidden by rediscovery of the original ID."""
    if token(data, expected[0]) != expected:
        raise RuntimeError(f'F17 tray interval changed expected={expected} actual={data}')


class Ride:
    """Require both cargo streams while covering a real distance to slot two."""

    def __init__(self, expected, uid):
        """Bind the physical pair before starting wheel control."""
        if uid == expected[0]:
            raise ValueError('One cube cannot occupy both locations')
        self.expected, self.uid = expected, uid
        self.start = self.last = None
        self.frames = 0

    def observe(self, data, uid, vision_time, xy):
        """Call only after validating the measured gripper at this wheel update."""
        check(data, self.expected)
        if uid != self.uid or not np.isfinite(np.r_[xy, vision_time]).all():
            raise RuntimeError('F17 wrong gripper ID or invalid position')
        if self.last is None:
            self.start = np.array(xy)
        elif data['t'] <= self.last[0] or vision_time <= self.last[1]:
            return
        self.frames += 1
        self.last = data['t'], vision_time

    def finish(self, xy):
        """End only at the physical dock after both loads have travelled together."""
        if (self.frames < 10 or not np.isfinite(xy).all()
                or math.dist(xy, [slot(2)[0], DOCK]) > .012
                or math.dist(self.start, xy) < .55):
            raise RuntimeError(f'F17 incomplete joint trip frames={self.frames} end={xy}')
        return math.dist(self.start, xy)


def camera_frame(rows, protected=(), driving=False):
    """Separate F17 observations by ID without relaxing the F16 contact tolerance."""
    groups = {}
    for item in rows:
        # Use the same camera transforms, validation and recognition filters as F16.
        for uid, (pos, rot) in observations([item]).items():
            if type(uid) is not int or uid < 0 or pos.shape != (3,):
                raise ValueError('F17 invalid recognition identity or position')
            groups.setdefault(uid, []).append((item['camera'], pos, rot))
    accepted, excluded = {}, {}
    for uid, views in groups.items():
        if len(views) == 1:
            accepted[uid] = views[0][1:]
            continue
        xyz = np.stack([view[1] for view in views])
        delta = xyz[:, None, :]-xyz[None, :, :]
        spread = float(np.max(np.linalg.norm(delta, axis=2)))
        if spread <= .003:
            # Preserve the validated F16 camera priority and pose as a pair.
            accepted[uid] = views[-1][1:]
            continue
        detail = ' '.join(f'{name}={np.round(p*1000, 1).tolist()}' for name, p, _ in views)
        info = f'uid={uid} spread_mm={spread*1000:.3f} base_mm {detail}'
        # Include the 216 mm lateral swing and the 622 mm dock reach, plus margins.
        # Wheels move only with the arm stowed or fixed at the front carry posture.
        # Ignore height so the slot occupancy check keeps its entire XY footprint.
        front, side = (.55, .30) if driving else (.83, .365)
        outside = (xyz[:, 0].max() < -.35 or xyz[:, 0].min() > front
                   or xyz[:, 1].min() > side or xyz[:, 1].max() < -side)
        if uid in protected or not outside:
            reason = 'protected' if uid in protected else 'near workspace'
            raise ValueError(f'F17 Camera conflict {info} reason={reason}')
        # Every estimate must be outside on the same side. Do not retain old poses.
        excluded[uid] = info
    return accepted, excluded


def localization(now, gps, imu):
    """Use F17's existing receipt-time limits. Diagnose which threshold tripped."""
    ages = now-gps, now-imu
    skew = abs(gps-imu)
    reason = [name for name, age in zip(('GPS', 'IMU'), ages) if not 0 <= age <= .42]
    if not skew <= .23:
        reason.append('skew')
    diag = (f'GPS_ms={ages[0]*1000:.1f} IMU_ms={ages[1]*1000:.1f} '
            f'skew_ms={skew*1000:.1f}')
    return '+'.join(reason), diag


class Recovery:
    """Track a bounded stationary wait on a single navigation leg."""

    def __init__(self, now, loaded):
        self.started = now
        self.previous = (now,)*(5 if loaded else 4)
        self.good = 0

    def observe(self, now, stamps, valid):
        """Require distinct post-stop receipts for every required sensor."""
        if now-self.started >= 4.:
            raise RuntimeError('F17 localization recovery timeout')
        if len(stamps) != len(self.previous):
            raise ValueError('F17 missing recovery streams')
        if not valid or not all(math.isfinite(t) and t <= now for t in stamps):
            self.good = 0
            self.previous = (now,)*len(stamps)
            return False
        if all(t > prev for t, prev in zip(stamps, self.previous)):
            self.previous = tuple(stamps)
            self.good += 1
        return self.good >= 3 and now-self.started >= .15
