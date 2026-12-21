"""Pure planar navigation and empirical wheel calibration mathematics."""
import heapq
import math

import numpy as np


def wrap(angle):
    """Wrap radians to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def rotation(yaw):
    """Return a body-to-world planar rotation."""
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def fit_matrix(samples, yaw0, sign):
    """Fit wheel speeds to body-frame twist from timed pose displacements."""
    inputs, outputs = [], []
    for wheels, start, end, duration in samples:
        yaw_delta = sign * wrap(end[2] - start[2])
        middle = sign * wrap(start[2] - yaw0) + yaw_delta / 2
        xy = rotation(middle).T @ (np.array(end[:2]) - start[:2]) / duration
        inputs.append(wheels)
        outputs.append([*xy, yaw_delta / duration])
    u, y = np.array(inputs).T, np.array(outputs).T
    matrix = y @ np.linalg.pinv(u)
    residual = float(np.sqrt(np.mean((matrix[:2] @ u - y[:2]) ** 2)))
    return matrix, residual


def wheel_command(matrix, twist, limit=2.0):
    """Allocate wheel rates and scale together to preserve the direction."""
    speeds = np.linalg.pinv(matrix) @ np.asarray(twist, dtype=float)
    peak = float(np.max(np.abs(speeds)))
    if peak > limit:
        speeds *= limit / peak
    return speeds


def limits(robot):
    """Return allowed center rectangle and inflated static obstacles."""
    if robot == 'robot1':
        return (-3.50, 3.50, -2.50, 2.50), [
            (-1.68, 1.68, -1.68, 1.68),
            (-3.48, -1.02, 1.32, 2.28),
        ]
    if robot == 'robot2':
        return (-0.65, 0.65, -0.65, 0.65), []
    raise ValueError('Unknown robot')


def inside(point, rectangle):
    """Check a point against a closed axis-aligned rectangle."""
    x, y = point
    a, b, c, d = rectangle
    return a <= x <= b and c <= y <= d


def segment_hits(start, end, rect):
    """Test a line segment against a closed obstacle using slab clipping."""
    low, high = 0.0, 1.0
    for p, q, lo, hi in zip(start, end, (rect[0], rect[2]), (rect[1], rect[3])):
        delta = q - p
        if abs(delta) < 1e-12:
            if not lo <= p <= hi:
                return False
        else:
            t1, t2 = sorted(((lo - p) / delta, (hi - p) / delta))
            low, high = max(low, t1), min(high, t2)
            if low > high:
                return False
    return True


def safe_point(robot, point):
    """Check center-position constraints."""
    bounds, obstacles = limits(robot)
    return inside(point, bounds) and not any(inside(point, r) for r in obstacles)


def safe_segment(robot, start, end):
    """Check a segment against bounds and obstacles."""
    _, obstacles = limits(robot)
    return (safe_point(robot, start) and safe_point(robot, end)
            and not any(segment_hits(start, end, r) for r in obstacles))


def plan(robot, start, goal):
    """Find a shortest visible path via padded obstacle corners."""
    start, goal = tuple(start), tuple(goal)
    if not safe_point(robot, start) or not safe_point(robot, goal):
        raise ValueError('Start or goal outside allowed center area')
    if safe_segment(robot, start, goal):
        return [goal]
    _, obstacles = limits(robot)
    nodes = [start, goal]
    for a, b, c, d in obstacles:
        for x in (a - 0.09, b + 0.09):
            for y in (c - 0.09, d + 0.09):
                if safe_point(robot, (x, y)):
                    nodes.append((x, y))
    queue = [(0.0, 0, [])]
    visited = set()
    while queue:
        cost, i, path = heapq.heappop(queue)
        if i in visited:
            continue
        visited.add(i)
        if i == 1:
            return [nodes[j] for j in path]
        for j, p in enumerate(nodes):
            if j != i and j not in visited and safe_segment(robot, nodes[i], p):
                heapq.heappush(queue, (cost + math.dist(nodes[i], p), j, path + [j]))
    raise ValueError('No safe path')


def velocity_to_goal(robot, pose, goal):
    """Return a bounded body twist and whether the pose tolerance is met."""
    x, y, yaw = pose
    dx, dy = goal[0] - x, goal[1] - y
    distance = math.hypot(dx, dy)
    angle = wrap(goal[2] - yaw)
    if distance <= 0.03 and abs(angle) <= 0.06:
        return np.zeros(3), True
    target = plan(robot, (x, y), goal[:2])[0]
    v = np.array(target) - (x, y)
    norm = float(np.linalg.norm(v))
    speed = min(0.055 if robot == 'robot2' else 0.075, norm * 0.9)
    world_v = v * speed / norm if norm > 1e-9 and distance > 0.03 else np.zeros(2)
    return np.array([*(rotation(yaw).T @ world_v),
                     max(-0.25, min(0.25, 1.0 * angle))]), False
