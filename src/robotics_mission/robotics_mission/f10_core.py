"""Platform targets and checked arm motion for the F02 transfer deck."""
import math

import numpy as np
from robotics_control.f04_math import rotation, wrap
from robotics_control.f05_grasp_geometry import collision_shapes
from robotics_control.f06_math import to_base, to_world
from robotics_mission.f09_core import AISLE, SIZE, YAW, check_segment
from scipy.optimize import least_squares


DOCK = 1.757
EDGE = 1.2
TOP = .20
SLOTS = (-.95, -.82, -.69, -.56)


def slot(index):
    """Four stations on the north edge, wholly on the first half."""
    if index not in range(1, 5):
        raise ValueError('Invalid slot')
    return np.array([SLOTS[index-1], 1.135, TOP+SIZE/2])


def route(job):
    """Retreat straight, traverse above the row, then approach from the north."""
    x = slot(job['index'])[0]
    points = [(job['goal'][0], AISLE), (x, AISLE), (x, DOCK)]
    for a, b in zip([job['goal']]+points, points):
        check_segment(a, b, 'F10 carry')
    return points


def steer(pose, goal):
    """Small cross-track errors are corrected independently of distance remaining."""
    p = np.asarray(pose)
    if not np.isfinite(np.r_[p, goal]).all() or abs(wrap(YAW-p[2])) > .09:
        raise ValueError('Bad carry pose or yaw')
    delta = np.asarray(goal)-p[:2]
    error = wrap(YAW-p[2])
    check_segment(p[:2], goal, 'carry')
    if np.linalg.norm(delta) < .005 and abs(error) < .009:
        return np.zeros(3), True
    v = np.clip(1.12*delta, -.043, .043)
    if abs(error) > .035:
        v *= .35
    check_segment(p[:2], p[:2]+.55*v, 'carry prediction')
    return np.r_[rotation(p[2]).T @ v, np.clip(1.25*error, -.08, .08)], False


def tool(model, q):
    """Return TCP and an orthonormal basis fixed in the wrist."""
    p, forward, axis = model.fk(q)
    return p, np.column_stack((axis, np.cross(forward, axis), forward))


def solve(model, seed, tcp, forward):
    """Solve horizontal IK with lateral fingers and a continuous elbow branch."""
    def error(q):
        p, direction, _ = model.fk(q)
        return np.r_[p-tcp, .17*(direction[2]-forward[2]), .17*q[4]]

    q = least_squares(error, seed, bounds=(model.lo, model.hi), max_nfev=100,
                      gtol=1e-10, xtol=1e-10, ftol=1e-10).x
    p, direction, sep = model.fk(q)
    if (np.linalg.norm(p-tcp) > .001 or np.dot(direction, forward) < .997
            or abs(sep[1]) < .995 or abs(direction[2]-forward[2]) > .003):
        raise ValueError(f'F10 horizontal IK failed at {tcp}, actual {p}')
    return q


def interpolate(a, b, step=.055):
    """Bound each joint increment and reject nonfinite paths."""
    if not np.isfinite(np.r_[a, b]).all():
        raise ValueError('Nonfinite joint target')
    n = max(1, math.ceil(np.max(np.abs(b-a))/step))
    return list(np.linspace(a, b, n+1)[1:])


def geometry(model, shapes, q, f, frame):
    """Check URDF collision boxes against the deck, floor and center plane."""
    if not np.isfinite(q).all() or np.any(q < model.lo-.0001) or np.any(q > model.hi+.0001):
        raise ValueError('Invalid F10 joints')
    for link, _, local, dims in shapes:
        tf = model.tf(link, q, f) @ local
        p = to_world(tf[:3, 3], frame)
        half = np.abs(frame[1] @ tf[:3, :3]) @ (dims/2)
        low = p-half
        if (p[0]+half[0] >= -.02 or low[2] < .005 or
                (low[1] < EDGE+.004 and low[2] < TOP+.004)):
            raise ValueError(f'F10 clearance rejected {link} at {p}, low={low}')


def plan(model, q0, f, center, cube_rot, frame, target):
    """Pitch above the floor, extend over the rim, lower, withdraw, stow."""
    if (not np.isfinite(np.r_[q0, f, center, cube_rot.ravel(), frame[0],
                              frame[1].ravel(), target]).all()
            or np.linalg.norm(frame[0][:2]-[target[0], DOCK]) > .012
            or not any(np.allclose(target, slot(i)) for i in range(1, 5))):
        raise ValueError('Invalid station or payload')
    tcp, basis = tool(model, q0)
    offset = basis.T @ (center-tcp)
    orientation = basis.T @ cube_rot
    # Roll about the vertical tool axis first if the original grip was longitudinal.
    rolled = q0.copy()
    rolled[4] = 0.
    forward = frame[1].T @ np.array([0., -1., 0.])
    pivot = solve(model, rolled, np.array([.44, 0., .265]), forward)
    held = interpolate(q0, rolled)+interpolate(rolled, pivot)
    # Compensate for the measured tool-to-cube offset, including jaw asymmetry.
    def above(z, seed):
        base = to_base(target+[0, 0, z], frame)
        q = seed
        for _ in range(2):
            q = solve(model, q, base-tool(model, q)[1] @ offset, forward)
        return q

    high = above(.070, pivot)
    held.extend(interpolate(pivot, high))
    for height in (.055, .040, .028, .018, .010, .005, .003):
        q = above(height, held[-1])
        held.extend(interpolate(held[-1], q, .032))
    end = held[-1]
    final, basis = tool(model, end)
    predicted = to_world(final+basis @ offset, frame)
    if np.linalg.norm(predicted-target-[0, 0, .003]) > .0015:
        raise ValueError('Setdown IK residual too large')
    retreat = []
    seed = end
    for d in (.014, .028, .042, .056, .073):
        q = solve(model, seed, final-d*forward, forward)
        retreat.extend(interpolate(seed, q, .032))
        seed = q
    raised = solve(model, seed, final-.073*forward+frame[1].T @ [0., 0., .076], forward)
    retreat.extend(interpolate(seed, raised))
    retreat.extend(interpolate(raised, np.zeros(5), .085))
    shapes = list(collision_shapes(model))
    if not shapes:
        raise ValueError('Missing URDF collision geometry')
    previous = q0
    for path, fingers, loaded in ((held, f, True), (retreat, model.open, False)):
        for q in path:
            for mid in interpolate(previous, q, .025):
                geometry(model, shapes, mid, fingers, frame)
                if loaded:
                    p, basis = tool(model, mid)
                    world = to_world(p+basis @ offset, frame)
                    half = np.abs(frame[1] @ basis @ orientation) @ np.full(3, SIZE/2)
                    low = world-half
                    if (low[2] < .015 or world[0]+half[0] >= -.03 or
                            (low[1] < EDGE+.003 and low[2] < TOP-.001)):
                        raise ValueError(f'F10 predicted cube clearance rejected {low}')
            previous = q
    return held, retreat


def verify(index, uid, seen, world, rotation, released=False):
    """Require the planned ID resting on a full cube face in its own slot."""
    delta = np.asarray(world)-slot(index)
    if (uid != seen or not np.isfinite(np.r_[delta, rotation.ravel()]).all()
            or np.linalg.norm(delta[:2]) > (.017 if released else .012)
            or not -.003 < delta[2] < (.004 if released else .009)
            or np.max(np.abs(rotation[2])) < math.cos(math.radians(5))):
        raise RuntimeError(f'F10 setdown rejected id={seen} delta={delta}')
