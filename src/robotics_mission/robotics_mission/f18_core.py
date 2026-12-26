"""Checked robot2 deck routes and a lateral, camera-localized tray entry."""
import math

import numpy as np
from robotics_control.f06_alignment import cube_turn
from robotics_mission import f11_core as deck
from robotics_mission import f16_core as kin
from robotics_mission.f09_core import Tasks
from robotics_mission.f10_core import slot
from robotics_mission.f17_core import Ride


def orders(colors, ids):
    """Validate a two-slot manifest without assuming a fixed cube ID or color."""
    jobs = [dict(p) for p in Tasks(colors).plan['pairs'][:2]]
    if (len(ids) != 2 or any(type(i) is not int or i < 0 for i in ids)
            or ids[0] == ids[1]):
        raise ValueError('F18 expected two distinct cube IDs')
    for job, uid in zip(jobs, ids):
        job['uid'] = uid
    return jobs


def station(index, point):
    """Keep 8 mm or more inside the F11 base corridor at the outer slot."""
    if index not in (1, 2) or not deck.valid_site(point, slot(index)):
        raise ValueError('Invalid F18 input')
    if index == 1:
        goal = (max(-.832, point[0]+.121), min(.739, point[1]-.397))
    else:
        goal = (max(-.831, point[0]), point[1]-.417)
    deck.check_position(goal)
    return tuple(map(float, goal))


def destination(index):
    """Robot2 remains north-facing throughout the transfer."""
    if index not in (1, 2):
        raise ValueError('Invalid F18 destination')
    p = deck.output(index)
    return (float(p[0]), float(p[1]-.417))


def route(start, end):
    """Keep every lateral step in the clear lane."""
    points = deck.legs(start, end)
    for p, q in zip([start]+points, points):
        deck.steer((*p, deck.NORTH), q, True)
    return points


def departure(start, end):
    """Retreat toward the lane with an inward correction on the left edge."""
    points = route(start, end)
    if start[0] < -.809:
        # Even at the hard limit the correction is <=31 mm. Larger lateral
        # movements still happen only in the lane, as required by F11.
        points[0] = (-.809, deck.LANE)
        for p, q in zip([start]+points, points):
            deck.steer((*p, deck.NORTH), q, True)
    return points


def adjacent(pose, first, second):
    """Plan a short reverse docking adjustment only at the two input slots."""
    p = np.asarray(pose, dtype=float)
    a, b = np.asarray(first, dtype=float), np.asarray(second, dtype=float)
    for xy in (p[:2], a, b):
        deck.check_position(xy)
    if (not np.isfinite(p).all() or math.dist(p[:2], a) > .012
            or not -.833 <= a[0] <= -.810 or not .715 <= a[1] <= .740
            or not -.832 <= b[0] <= -.802 or not .700 <= b[1] <= .736):
        raise ValueError(f'F18 unexpected pickup station {p} {a} {b}')
    dx, dy = b-p[:2]
    if (0. <= dx <= .028 and -.040 <= dy <= 0. and math.hypot(dx, dy) <= .045
            and min(p[0], b[0]) >= -deck.BASE_LIMIT+.005):
        deck.steer(p, second, True)
        return [tuple(second)], True
    return departure(p[:2], second), False


def drive_step(pose, goal, docking=False):
    """Retain the F11 controller and constrain motion near the left edge."""
    twist, arrived = deck.steer(pose, goal, True)
    speed = .034
    if docking:
        dx, dy = np.asarray(goal)-pose[:2]
        if (not -.837 <= pose[0] <= -.79 or not .690 <= pose[1] <= .747
                or abs(dx) > .034 or math.hypot(dx, dy) > .050):
            raise RuntimeError(f'F18 docking drift pose={pose} goal={goal}')
        speed = .014
    elif pose[0] < -.795 and pose[1] > deck.LANE+.01:
        speed = .022
    twist[:2] *= min(1., speed/max(np.linalg.norm(twist[:2]), 1e-10))
    return twist, arrived


class Crossing(Ride):
    """Require actual paired feedback from the left berth to the right berth."""

    def observe(self, data, uid, vision_time, xy):
        deck.check_position(xy)
        if self.start is None and (xy[0] > -.78 or xy[1] < .67):
            raise RuntimeError('F18 wrong starting berth')
        before = self.frames
        super().observe(data, uid, vision_time, xy)
        if self.frames == before:
            return
        if abs(xy[0]) < .12 and abs(xy[1]-deck.LANE) < .035 and self.frames > 1:
            self.center_seen = True

    def finish(self, xy):
        deck.check_position(xy)
        if (self.frames < 10 or not getattr(self, 'center_seen', False)
                or math.dist(xy, destination(2)) > .012
                or xy[0]-self.start[0] < 1.32):
            raise RuntimeError('F18 crossing not proven')
        return math.dist(self.start, xy)


def first_path(model, initial, front, axis, offset):
    """Use a lateral pickup and a vertical arc based on the F16 arm pivot."""
    if (not np.isfinite(np.r_[initial, front, axis, offset]).all()
            or np.max(abs(initial)) > .07 or not -.083 < front[2] < -.050
            or not .381 < front[0] < .423 or not .092 < front[1] < .154
            or abs(offset-kin.OFFSET) > .002):
        raise ValueError(f'F18 outside outer pickup window {front}')
    low = front+[0., 0., offset]
    high = kin.CENTER+[0., 0., offset]
    a, b = np.r_[front[:2], .076], np.r_[kin.CENTER[:2], .103]
    start, end = a[:2]-kin.PIVOT, b[:2]-kin.PIVOT
    angles = np.linspace(math.atan2(start[1], start[0]), math.atan2(end[1], end[0]), 30)
    arc = [np.r_[kin.PIVOT+.216*np.array([math.cos(t), math.sin(t)]), .103] for t in angles]
    # Retract before raising the wrist so joint 4 stays away from its stop.
    inset = np.r_[arc[0][:2], .076]
    points = (kin.line(a, inset, .009)+kin.line(inset, arc[0], .009)
              + arc[1:]+kin.line(arc[-1], b, .009))
    q = kin.solve(model, a, axis, np.array([.48, -.72, -.72, -1.68, -1.09]))
    descent = kin.ik_path(model, q, kin.line(a, low, .009), axis)
    lift = kin.ik_path(model, descent[-1], kin.line(low, a, .018), axis)
    swing = kin.ik_path(model, lift[-1], points, axis)
    lower = kin.ik_path(model, swing[-1], kin.line(b, high, .009), axis)
    back = list(reversed([swing[-1]]+lower[:-1]))+kin.interpolate(swing[-1], np.zeros(5), .12)
    return kin.Route(kin.interpolate(initial, q, .12), descent, lift, swing, lower, back)


def neighbor(guard, point, rot):
    """Include the other slot and a small extra margin in swept clearance."""
    guard.fixed.append(('adjacent cube', kin.box(point, rot, kin.DIMS+.006)))


def tray_pose(center, rotation, fingers, opened):
    """Check the released cube against the actual pocket support in base_link."""
    values = np.r_[center, rotation.ravel(), fingers, opened]
    if not np.isfinite(values).all() or np.max(abs(fingers-opened)) > .0015:
        raise RuntimeError('F18 open fingers not confirmed or nonfinite observation')
    half = abs(rotation) @ (kin.DIMS/2)
    bottom = center[2]-half[2]-.008
    tilt = math.degrees(math.acos(float(np.clip(max(abs(rotation[2])), 0., 1.))))
    reach = float(max(abs(center[:2]-kin.CENTER[:2])+half[:2]))
    ok = (tilt <= 5. and reach <= .0375 and abs(bottom) <= .0015
          and abs(center[2]-kin.CENTER[2]) <= .004
          and np.linalg.norm(center[:2]-kin.CENTER[:2]) <= .008)
    return ok, bottom, tilt, reach


class TrayWindow:
    """Require consecutive camera/motor observations stable in tray coordinates."""

    def __init__(self):
        self.ref = None
        self.last = None
        self.n = 0

    def add(self, s, now, stamps, valid):
        if not valid:
            self.ref = self.last = None
            self.n = 0
            return False
        if not np.isfinite(np.r_[now, stamps]).all():
            raise ValueError('F18 invalid release timestamps')
        if self.last is not None and not all(t > p for t, p in zip(stamps, self.last)):
            return False
        self.last = tuple(stamps)
        if (self.ref is None or now-self.previous > .55 or
                np.linalg.norm(s.center-self.ref.center) > .0015 or
                cube_turn(s.rotation, self.ref.rotation) > 2.):
            self.ref, self.start, self.n = s, now, 0
        self.n += 1
        self.previous = now
        return self.n >= 3 and now-self.start >= .35
