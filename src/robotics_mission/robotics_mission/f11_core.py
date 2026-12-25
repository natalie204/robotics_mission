"""North-facing robot2 routes and physical slot checks on the transfer platform."""
import math

import numpy as np
from robotics_control.f04_math import rotation, wrap
from robotics_control.f06_math import station
from robotics_mission.f10_core import EDGE, TOP, slot


NORTH = math.pi/2
LANE = .43
OUT_X = (.46, .58, .70, .82)
DECK_Z = TOP+.03
BASE_LIMIT = EDGE-.34-.02


def output(i):
    """Right-half staging slots, in the same order as the F10 input."""
    if i not in (1, 2, 3, 4):
        raise ValueError('Bad transfer index')
    return np.array([OUT_X[i-1], 1.135, DECK_Z])


def check_position(p):
    """Bound the center of the base and keep a clear strip under the cubes."""
    if (not np.isfinite(p).all() or abs(p[0]) > BASE_LIMIT or
            not -.08 <= p[1] <= .747):
        raise ValueError(f'Outside F11 deck corridor: {p}')


def pickup_base(i, point):
    """Use a lateral reach for the outer slot instead of driving to its edge."""
    if not valid_site(point, slot(i)):
        raise ValueError('Input cube outside expected F10 slot')
    base = np.array([max(-.820, point[0]), point[1]-(.402 if i == 1 else .416)])
    check_position(base)
    reach = np.linalg.norm(point[:2]-base)
    if not .395 <= reach <= .432:
        raise ValueError(f'Outside tested F11 reach {reach}')
    return base


def delivery_base(i, held):
    """Match the measured offset in the jaws without turning while loaded."""
    if not np.isfinite(held).all() or not .38 < held[0] < .44 or abs(held[1]) > .16:
        raise ValueError(f'Invalid carry offset {held}')
    goal = station(output(i)[:2], held[:2], NORTH)
    goal[0] = min(goal[0], .820)
    check_position(goal)
    if np.linalg.norm(goal+rotation(NORTH) @ held[:2]-output(i)[:2]) > .03:
        raise ValueError('Delivery requires excessive lateral repositioning')
    return goal


def legs(start, end):
    """Back away before crossing the center, then advance straight to the row."""
    points = [(start[0], LANE), (end[0], LANE), tuple(end)]
    for p in (start, *points):
        check_position(p)
    return points


def steer(pose, goal, loaded):
    """Allow the initial turn only at the center, with an empty robot."""
    p = np.asarray(pose, dtype=float)
    check_position(p)
    check_position(goal)
    delta = np.asarray(goal)-p[:2]
    err = wrap(NORTH-p[2])
    if abs(err) > .10 and (loaded or np.linalg.norm(p[:2]) > .10):
        raise ValueError(f'Heading error on deck: {err}')
    if abs(delta[0]) > .035 and max(p[1], goal[1]) > LANE+.035:
        raise ValueError('Lateral transit too close to the cube row')
    if np.linalg.norm(delta) <= .004 and abs(err) <= .008:
        return np.zeros(3), True
    speed = .041 if loaded else .055
    v = np.clip(1.3*delta, -speed, speed)
    if abs(err) > .032:
        v *= 0.
    check_position(p[:2]+.45*v)
    return np.r_[rotation(p[2]).T @ v, np.clip(1.2*err, -.16, .16)], False


def valid_site(world, expected):
    """Match a resting 60 mm cube on the deck."""
    d = np.asarray(world)-expected
    return (np.isfinite(d).all() and np.linalg.norm(d[:2]) <= .017 and
            -.003 < d[2] < .004)


def confirm_lift(job, payload, world):
    """Reject wrong identity, off-site pickup or insufficient physical rise."""
    start = payload['pickup_world']
    d = world-start
    if (payload['uid'] != job['uid'] or not valid_site(start, slot(job['index']))
            or not np.isfinite(d).all() or np.linalg.norm(d[:2]) > .025
            or not .088 <= d[2] <= .118):
        raise RuntimeError(f'Lift rejected for {job["uid"]}, delta={d}')


def match(found, index, color, expected_uid=None):
    """Accept exactly one ID of the correct color at this station."""
    hits = [(uid, name, p) for uid, (name, p) in found.items() if valid_site(p, slot(index))]
    if len(hits) > 1:
        raise ValueError('Ambiguous cube IDs')
    if not hits:
        return None
    uid, name, p = hits[0]
    if name != color or (expected_uid is not None and uid != expected_uid):
        raise ValueError(f'Expected {color} id={expected_uid}, saw {name} id={uid}')
    return uid, p
