"""Empty crossing, side approach and a compact return to the floor carry posture."""
import math

import numpy as np
from robotics_control.f04_math import limits, rotation, segment_hits, wrap
from robotics_control.f05_grasp_geometry import collision_shapes, cube_clearances
from robotics_control.f06_math import to_world
from robotics_mission.f09_core import AISLE, SIZE, YAW
from robotics_mission.f10_core import DOCK, EDGE, TOP, interpolate, solve, tool
from robotics_mission.f11_core import output, valid_site


DEPTH = .02165
RISES = (.018, .036, .054, .070)


def empty_check(q, gap):
    """Require stow and an opening wider than a cube before and during crossing."""
    if (np.shape(q) != (5,) or not np.isfinite(np.r_[q, gap]).all()
            or np.max(np.abs(q)) > .07 or not .067 <= gap <= .073):
        raise ValueError('F13 crossing requires upright arm and fully open fingers')


def guard(a, b):
    """Only allow empty motion in the north aisle and perpendicular docking lanes."""
    bounds, boxes = limits('robot1')
    if not np.isfinite(np.r_[a, b]).all():
        raise ValueError('Invalid crossing coordinates')
    for x, y in (a, b):
        if not (bounds[0] <= x <= bounds[1] and DOCK-.022 <= y <= bounds[3]):
            raise ValueError('Outside F13 corridor')
    if any(segment_hits(a, b, rect) for rect in boxes):
        raise ValueError('Platform or pickup row in path')
    if min(a[1], b[1]) < AISLE-.035 and (
            min(a[0], b[0]) < .423 or max(a[0], b[0]) > .86 or abs(a[0]-b[0]) > .030):
        raise ValueError('Cross the center only in the north aisle')


def command(pose, goal):
    """Slow down for final alignment at the platform edge."""
    start = np.asarray(pose[:2])
    guard(start, goal)
    yaw = wrap(YAW-pose[2])
    if not math.isfinite(yaw) or abs(yaw) > .10:
        raise ValueError('F13 lost south heading')
    delta = np.asarray(goal)-start
    if np.linalg.norm(delta) <= .003 and abs(yaw) <= .005:
        return np.zeros(3), True
    v = np.clip(delta*1.1, -.058, .058)
    guard(start, start+.42*v)
    return np.r_[rotation(pose[2]).T @ v, np.clip(yaw, -.09, .09)], False


def check_site(i, world, frame):
    """Use actual coordinates rather than a slot center as the IK target."""
    if (not valid_site(world, output(i)) or
            not np.isfinite(np.r_[frame[0], frame[1].ravel()]).all() or
            abs(world[0]-frame[0][0]) > .009 or abs(frame[0][1]-DOCK) > .012):
        raise ValueError(f'F13 slot or docking misalignment at {world}, base={frame[0]}')


def clearance(model, shapes, q, f, frame):
    """Test transformed link boxes against floor, deck and center line."""
    if not np.isfinite(q).all() or np.any(q < model.lo-.0001) or np.any(q > model.hi+.0001):
        raise ValueError('Invalid F13 arm configuration')
    for link, _, local, dims in shapes:
        tf = model.tf(link, q, f) @ local
        low = to_world(tf[:3, 3], frame)-np.abs(frame[1] @ tf[:3, :3]) @ (dims/2)
        if low[0] <= .02 or low[2] < .005 or (low[1] < EDGE+.004 and low[2] < TOP+.004):
            raise ValueError(f'F13 link clearance failed for {link}, low={low}')


def horizontal(model, q, f, center, rot, opened):
    """Validate depth along the tool, lateral centering and palm clearance."""
    p, direction, sep = model.fk(q)
    d = center-p
    width = SIZE*np.sum(np.abs(rot.T @ sep))
    gap = model.gap(q, f)
    across = abs(d @ sep)
    if (not np.isfinite(np.r_[q, f, d, rot.ravel(), gap, width]).all() or
            direction[0] < .997 or abs(direction[2]) > .035 or
            abs(d @ direction-DEPTH) > .003 or abs(d @ np.cross(direction, sep)) > .004 or
            across > .004 or (opened and across > (gap-width)/2-.001)):
        raise ValueError(f'F13 horizontal alignment rejected. gap={gap} width={width} delta={d}')
    for fingers, skip in ((f, not opened), (model.closed, True)):
        boxes = cube_clearances(model, q, fingers, center, rot, SIZE, skip_grasp_pads=skip)
        if not boxes or boxes[0][0] < .0005:
            raise ValueError(f'F13 modeled finger interference {boxes[:1]}')


def approach(model, q0, center, rot, frame):
    """Unfold outside the rim, then enter with open fingers parallel to the deck."""
    forward = frame[1].T @ np.array([0., -1., 0.])
    end = center-forward*DEPTH
    seed = np.array([0., -.7, -1., -1.44, 0.])
    pre = solve(model, seed, end-.073*forward, forward)
    high = solve(model, pre, end-.073*forward+frame[1].T @ [0., 0., .076], forward)
    path = interpolate(q0, high, .075)+interpolate(high, pre, .045)
    for d in (.056, .042, .028, .014, 0.):
        q = solve(model, path[-1], end-d*forward, forward)
        path.extend(interpolate(path[-1], q, .032))
    shapes = list(collision_shapes(model))
    if not shapes:
        raise ValueError('Missing F13 URDF collision geometry')
    prev = q0
    for goal in path:
        for mid in interpolate(prev, goal, .028):
            clearance(model, shapes, mid, model.open, frame)
            boxes = cube_clearances(model, mid, model.open, center, rot, SIZE)
            if not boxes or boxes[0][0] < .0004:
                raise ValueError(f'F13 open approach obstructed {boxes[:1]}')
        prev = goal
    horizontal(model, prev, model.open, center, rot, True)
    return path


def withdrawal(model, q0, f, center, rot, frame):
    """First lift vertically, then pitch the held object back outside the rim."""
    tcp, basis = tool(model, q0)
    offset = basis.T @ (center-tcp)
    orientation = basis.T @ rot
    forward = frame[1].T @ np.array([0., -1., 0.])
    up = frame[1].T @ np.array([0., 0., 1.])
    path = []
    seed = q0
    for height in RISES:
        seed = solve(model, seed, tcp+height*up, forward)
        path.append(seed)
    pivot = solve(model, seed, np.array([.44, 0., .265]), forward)
    vertical = model.solve(np.array([.420, 0., .055]), [0., -1., 0.], np.zeros(5))
    path.extend(interpolate(seed, pivot, .045))
    path.extend(interpolate(pivot, vertical, .045))
    shapes = list(collision_shapes(model))
    if not shapes:
        raise ValueError('Missing F13 collision model')
    prev = q0
    for k, goal in enumerate(path):
        for mid in interpolate(prev, goal, .022):
            clearance(model, shapes, mid, f, frame)
            p, b = tool(model, mid)
            xyz = to_world(p+b @ offset, frame)
            low = xyz-np.abs(frame[1] @ b @ orientation) @ np.full(3, SIZE/2)
            limit = TOP-.004 if k == 0 else TOP+.003
            if (low[0] < .03 or low[2] < .015 or
                    (low[1] < EDGE+.003 and low[2] < limit)):
                raise ValueError(f'F13 predicted payload collision at {low}')
        prev = goal
    return path[:len(RISES)], path[len(RISES):]
