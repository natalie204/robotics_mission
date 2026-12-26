"""Checked robot1 side retrieval and dual transit on the right half."""
import math

import numpy as np
from robotics_control.f06_math import to_base
from robotics_mission import f10_core as dock
from robotics_mission import f11_core as deck
from robotics_mission import f14_core as floor
from robotics_mission import f16_core as kin
from robotics_mission import f17_core as pair
from robotics_mission import f18_core as previous
from robotics_mission.f09_core import AISLE, Tasks


END = (floor.LANE_X, AISLE)


def jobs(colors, ids=None):
    if ids is None:
        return [dict(j) for j in Tasks(colors).plan['pairs'][:2]]
    return previous.orders(colors, ids)


def match(job, uid, xyz, other=None):
    if (type(uid) is not int or uid < 0 or uid == other or uid != job.get('uid', uid)
            or not deck.valid_site(xyz, deck.output(job['index']))):
        raise ValueError(f'F19 wrong cube uid={uid} at {xyz} for {job}')
    job['uid'] = uid


def parked(p):
    if (not np.isfinite(p).all() or not .30 <= p[0] <= .86
            or not .35 <= p[1] <= .60 or abs(p[2]-.297) > .035):
        raise ValueError(f'F19 robot2 must clear the output row {p}')


def route(start, loaded):
    """Leave the rim before moving laterally. No crossing through the platform."""
    x = deck.output(2)[0] if loaded else deck.output(1)[0]
    if not np.isfinite(start).all() or math.dist(start, (x, dock.DOCK)) > .028:
        raise ValueError(f'F19 wrong departure {start}')
    points = [(start[0], AISLE)]
    if loaded:
        points.append(END)
    else:
        points += [(deck.output(2)[0], AISLE), (deck.output(2)[0], dock.DOCK)]
    checked = floor.checked_path(start, points, floor.geometry([], True))
    if not checked:
        raise ValueError('F19 invalid carry route')
    return checked


def steer(pose, goal, origin=None):
    if min(pose[1], goal[1]) < AISLE-.045 and (
            abs(pose[0]-goal[0]) > .035 or
            min(pose[0], goal[0]) < .420 or max(pose[0], goal[0]) > .620):
        raise ValueError(f'F19 drift outside docking lane pose={pose} goal={goal}')
    return floor.steer(pose, goal, floor.geometry([], True), True, origin)


class Journey(pair.Ride):
    """Require fresh paired grip and pocket evidence through the whole transit."""

    def observe(self, data, uid, vision_time, xy):
        if self.start is None and math.dist(xy, (deck.output(2)[0], dock.DOCK)) > .028:
            raise RuntimeError('F19 incorrect starting dock')
        before = self.frames
        super().observe(data, uid, vision_time, xy)
        if before == self.frames:
            return
        self.last_xy = tuple(xy)
        if abs(xy[1]-AISLE) < .035 and abs(xy[0]-.58) < .04:
            self.clear = True
        if getattr(self, 'clear', False) and 1.48 < xy[0] < 1.82 and abs(xy[1]-AISLE) < .035:
            self.midway = True

    def finish(self, xy):
        if (self.frames < 12 or not getattr(self, 'midway', False)
                or not np.isfinite(xy).all() or math.dist(xy, END) > .012
                or math.dist(xy, self.start) < 2.10 or math.dist(xy, self.last_xy) > .012):
            raise RuntimeError('F19 dual transit incomplete')
        return math.dist(xy, self.start)


def equipment(model, index, frame):
    """Protect the first load or reserve the second slot plus measurement margin."""
    guard = kin.Guard(model, -frame[0][2])
    if index == 1:
        p = to_base(deck.output(2), frame)
        guard.fixed.append(('second slot', kin.box(p, frame[1].T, [.102, .102, .080])))
    elif index == 2:
        guard.fixed.append(('tray cube', kin.box(kin.CENTER, kin.I3, [.078]*3)))
    else:
        raise ValueError('Unexpected F19 index')
    return guard


def check_fold(guard, q, f, center, rot, path):
    """Include actual grasp offsets and rotating payload in the swept volume."""
    p, axes = dock.tool(guard.model, q)
    local, orientation = axes.T @ (center-p), axes.T @ rot
    for target in path:
        for mid in kin.interpolate(q, target, .03):
            tcp, basis = dock.tool(guard.model, mid)
            guard.pose(mid, f, kin.box(tcp+basis @ local, basis @ orientation, kin.DIMS), True)
        q = target


def transfer_path(guard, s):
    """Use the F13 folded wrist direction and solve continuously over the tray."""
    model = guard.model
    tcp, down, sep = model.fk(s.q)
    axis = np.r_[sep[:2], 0.]
    if down[2] > -.999 or sep[1] > -.995 or not np.isfinite(axis).all():
        raise ValueError('F19 incompatible wrist at fold')
    axis /= np.linalg.norm(axis)
    offset = tcp-s.center
    if not .016 < offset[2] < .027 or np.linalg.norm(offset[:2]) > .006:
        raise ValueError(f'F19 unstable carry offset {offset}')
    a = np.r_[tcp[:2], .076]
    b = np.r_[kin.CENTER[:2], .103]
    points = kin.line(tcp, a, .009)+kin.bridge(a, b)
    swing = kin.ik_path(model, s.q, points, axis)
    target = kin.CENTER+offset+[0., 0., .0008]
    lower = kin.ik_path(model, swing[-1], kin.line(b, target, .009), axis)
    guard.stroke(s.q, swing+lower, None, s.rotation, offset, s.f)
    retreat = list(reversed([swing[-1]]+lower[:-1]))+kin.interpolate(swing[-1], np.zeros(5), .12)
    guard.stroke(lower[-1], retreat, kin.CENTER, s.rotation, None)
    return swing, axis
