"""Coordinate transforms and conservative short transport checks."""
import math

import numpy as np
from robotics_control.f04_math import safe_segment, wrap
from scipy.spatial.transform import Rotation


def transform(gps, rpy, yaw):
    """Build the base-to-world rigid transform with calibrated world yaw."""
    gps, rpy = np.asarray(gps), np.asarray(rpy)
    if not np.all(np.isfinite(np.r_[gps, rpy, yaw])):
        raise ValueError('Nonfinite localization')
    return gps, Rotation.from_euler('xyz', [rpy[0], rpy[1], yaw]).as_matrix()


def to_world(point, frame):
    """Convert base-frame point into world coordinates."""
    return frame[0] + frame[1] @ np.asarray(point)


def to_base(point, frame):
    """Convert world point into base coordinates."""
    return frame[1].T @ (np.asarray(point) - frame[0])


def station(object_xy, local_xy, yaw):
    """Compute base center that places local XY at the world target."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.asarray(object_xy) - np.array([[c, -s], [s, c]]) @ local_xy


def check_leg(robot, start, end, carrying=False):
    """Restrict F06 to short, straight, same-side laboratory legs."""
    start, end = np.asarray(start), np.asarray(end)
    if not np.all(np.isfinite(np.r_[start, end])):
        raise ValueError('Nonfinite navigation target')
    if not safe_segment(robot, start[:2], end[:2]):
        raise ValueError('F04 static safety boundary blocks straight lab leg')
    if abs(wrap(end[2]-start[2])) > 0.08:
        raise ValueError('F06 is a fixed-heading test, not turning with payload')
    if robot == 'robot1' and (start[0]*end[0] <= 0):
        raise ValueError('F06 does not test crossing the arena center')
    if np.linalg.norm(end[:2]-start[:2]) > (0.60 if carrying else 0.85):
        raise ValueError('F06 laboratory leg exceeds length limit')


def held_consistent(actual, reference, gap, size, point, expected):
    """Conservative sensor-based payload monitor."""
    actual, reference, point, expected = map(
        lambda v: np.asarray(v, dtype=float), (actual, reference, point, expected))
    if not np.all(np.isfinite(np.r_[actual, reference, gap, size, point, expected])):
        return False
    return (np.max(np.abs(actual-reference)) <= 0.035
            and size-0.017 < gap < size+0.017
            and np.linalg.norm(point-expected) <= 0.035)
