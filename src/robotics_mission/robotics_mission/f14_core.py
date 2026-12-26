"""Plan right-side navigation for a south-facing base and verify floor placement."""
import heapq
import math

import numpy as np
from robotics_control.f04_math import inside, rotation, segment_hits, wrap
from robotics_control.f06_math import station
from robotics_mission.f09_core import AISLE, SIZE, YAW, obstacles
from robotics_mission.f10_core import DOCK
from robotics_mission.f11_core import output


GATE = (.82, AISLE)


def geometry(placed, loaded):
    """Use F04 platform inflation, plus measured obstacles on the destination floor."""
    bounds, static = obstacles()
    permitted = (max(.36, bounds[0]), bounds[1]-.015, bounds[2]+.015, bounds[3]-.015)
    boxes = []
    for _, (a, b, c, d) in static:
        boxes.append((a-.012, b+.012, c-.012, d+.012))
    for p in placed:
        x, y = p[:2]
        if not np.isfinite([x, y]).all():
            raise ValueError('Missing previous cube position')
        # A stowed base must be able to leave after release at 420 mm reach.
        side = .405 if loaded else .387
        front = .50 if loaded else side
        boxes.append((x-side, x+side, y-side, y+front))
    return permitted, boxes


def legal(a, b, limits):
    """Validate the entire center segment, including the predicted braking point."""
    bound, boxes = limits
    return (np.isfinite(np.r_[a, b]).all() and inside(a, bound) and inside(b, bound)
            and not any(segment_hits(a, b, r) for r in boxes))


def route(start, goal, limits):
    """Shortest visible path around buffered rectangle corners."""
    a, b = tuple(start[:2]), tuple(goal[:2])
    if not legal(a, a, limits) or not legal(b, b, limits):
        raise ValueError(f'F14 blocked endpoint start={a} goal={b} bounds={limits}')
    if legal(a, b, limits):
        return [b]
    vertices = [a, b]
    for x0, x1, y0, y1 in limits[1]:
        for x in (x0-.048, x1+.048):
            for y in (y0-.048, y1+.048):
                if legal((x, y), (x, y), limits):
                    vertices.append((x, y))
    queue = [(0., 0, ())]
    used = set()
    while queue:
        cost, i, path = heapq.heappop(queue)
        if i in used:
            continue
        if i == 1:
            return [vertices[j] for j in path]
        used.add(i)
        for j, p in enumerate(vertices):
            if j not in used and legal(vertices[i], p, limits):
                heapq.heappush(queue, (cost+math.dist(vertices[i], p), j, path+(j,)))
    raise ValueError(f'F14 no clear path from {a} to {b}')


def station_for(zone, held):
    """Compensate for the measured F13 gripper offset."""
    if not np.isfinite(held).all() or np.linalg.norm(np.asarray(held)[:2]-[.42, 0.]) > .020:
        raise ValueError('F14 invalid carry offset')
    return station(zone.center[:2], np.asarray(held)[:2], YAW)


# Midway between the two zone columns in the F14 worlds (2.10 and 3.20).
# Each leg is checked against the actual map and prior measured placements.
LANE_X = 2.65
APPROACH = .26


def checked_path(start, points, limits):
    """Return a complete legal path or None. Never use a partial route."""
    result = []
    p = tuple(start[:2])
    for q in points:
        q = tuple(map(float, q))
        if not legal(p, q, limits):
            return None
        if p != q:
            result.append(q)
        p = q
    return result


def loaded_route(start, zone, held, placed):
    """Retreat north. Separate the eastward crossing from the long southward leg."""
    limits = geometry(placed, True)
    away = (start[0], max(start[1], 1.96))
    if not legal(start[:2], away, limits):
        raise ValueError('F14 cannot retreat clear of the platform')
    goal = tuple(station_for(zone, held))
    path = [(start[0], AISLE)]
    if goal[1] < 0:
        stage = goal[1]+APPROACH
        path.extend([(LANE_X, AISLE), (LANE_X, stage), (goal[0], stage)])
    else:
        path.append((goal[0], AISLE))
    preferred = checked_path(start, path+[goal], limits)
    if preferred and start[1] <= AISLE:
        return preferred
    # Retain general visibility planning for differently arranged worlds.
    return [away]+route(away, goal, limits)


def return_route(start, limits):
    """Clear the released cube before moving sideways to the return lane."""
    x, y = start[:2]
    path = []
    if y < 0:
        path.extend([(x, y+APPROACH), (LANE_X, y+APPROACH), (LANE_X, AISLE)])
    else:
        path.append((x, AISLE))
    preferred = checked_path(start, path+[GATE], limits)
    if preferred is not None:
        return preferred
    return route(start, GATE, limits)


def tracking_error(origin, goal, xy):
    """World-frame correction perpendicular to the original segment in meters."""
    axis = np.asarray(goal, dtype=float)-origin
    length = float(np.linalg.norm(axis))
    if not math.isfinite(length):
        raise ValueError('F14 invalid leg origin')
    if length <= .004:
        return np.zeros(2)
    unit = axis/length
    delta = np.asarray(goal)-xy
    return delta-unit*np.dot(delta, unit)


def steer(pose, goal, limits, loaded, origin=None):
    """Correct lateral drift independently of distance to the waypoint."""
    xy = np.asarray(pose[:2])
    angle = wrap(YAW-pose[2])
    if not np.isfinite(angle) or abs(angle) > .09 or not legal(xy, goal, limits):
        raise ValueError(f'F14 unsafe leg from {pose} to {goal} yaw_error={angle:.5f} '
                         f'position_ok={legal(xy, xy, limits)}')
    delta = np.asarray(goal)-xy
    if np.linalg.norm(delta) <= .004 and abs(angle) < .007:
        return np.zeros(3), True
    speed = .041 if loaded else .058
    cross = tracking_error(xy if origin is None else origin, goal, xy)
    along = delta-cross
    # Slow forward motion for errors over 15 mm. At 35 mm only recenter.
    scale = np.clip((.035-np.linalg.norm(cross))/.020, 0., 1.)
    forward = along*min(1., speed*scale/max(np.linalg.norm(along), 1e-10))
    velocity = forward+1.25*cross
    velocity *= min(1., speed/max(np.linalg.norm(velocity), 1e-10))
    if abs(angle) > .035:
        velocity *= 0.
    if not legal(xy, xy+.55*velocity, limits):
        raise ValueError(f'F14 predicted obstacle from {pose} toward {goal}')
    return np.r_[rotation(pose[2]).T @ velocity, np.clip(1.5*angle, -.09, .09)], False


def verify(zone, job, uid, world, rot):
    """Require the same upright cube fully inside the requested colored area."""
    p, r = np.asarray(world), np.asarray(rot)
    if (uid != job['uid'] or job['zone'] != zone.color or p.shape != (3,)
            or r.shape != (3, 3) or not np.isfinite(np.r_[p, r.ravel()]).all()
            or not np.allclose(r.T @ r, np.eye(3), atol=.015)
            or abs(np.linalg.det(r)-1) > .02 or np.max(abs(r[2])) < math.cos(math.radians(6))):
        raise ValueError('Wrong ID, zone or resting orientation')
    d = p-zone.center
    half = np.abs(r) @ np.full(3, SIZE/2)
    if (np.linalg.norm(d[:2]) > .030 or abs(d[2]) > .006
            or np.any(abs(d[:2])+half[:2]+.002 > np.array(zone.size)/2)):
        raise ValueError(f'F14 placement outside {zone.color} zone, error_m={d}')
    return p.copy()


def check_plan(zones, jobs):
    """Validate routes in order, accounting for all previously placed cubes."""
    points = []
    paths = []
    for job in jobs:
        z = zones[job['zone']]
        start = (output(job['index'])[0], DOCK)
        path = loaded_route(start, z, [.42, 0.], points)
        points.append(z.center.copy())
        back = return_route(path[-1], geometry(points, False))
        paths.append((path, back))
    return paths
