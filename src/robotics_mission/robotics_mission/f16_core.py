"""Stationary F16 floor/deck-to-pocket IK and swept geometry."""
from dataclasses import dataclass
import math

import numpy as np
from robotics_control.f05_grasp_geometry import collision_shapes, separation_margin
from robotics_control.f05_kinematics import origin, vector
from robotics_control.f05_vision import axis_angle, CAMERAS
from robotics_control.f06_alignment import upright
from robotics_mission.f15_core import CENTER, tray_boxes


SIZE = .06
PIVOT = np.array([.156, 0.])
OFFSET = .02165
I3 = np.eye(3)
DIMS = np.full(3, SIZE)
# Additional oblique cameras cover the wrist swing and open sides of the tray.
SIDE = {
    'f16_side': ([.22, .72, .18], [.129634, .129634, -.983051, 1.587602]),
    'f16_rear': ([-.47, .34, .27], [.128176, .772288, -.62222, .44828]),
}


def observations(rows):
    """Use only the current frame. Reject disagreeing views of one ID."""
    cameras = {**CAMERAS, **SIDE}
    found = {}
    for row in rows:
        if row['model'] != 'f05_cube' or row['camera'] not in cameras:
            continue
        eye, angle = cameras[row['camera']]
        rot = axis_angle(angle)
        p = np.array(eye)+rot.apply(row['position'])
        r = (rot*axis_angle(row['orientation'])).as_matrix()
        if not np.isfinite(np.r_[p, r.ravel()]).all():
            raise ValueError('Invalid cube pose')
        uid = row['id']
        if uid in found and np.linalg.norm(found[uid][0]-p) > .003:
            raise ValueError(f'Camera conflict uid={uid}')
        found[uid] = p, r
    return found


def jaw_axis(rot):
    """Choose the near-X cube face, preserving the wrist branch through the arc."""
    if not upright(rot, 5):
        raise ValueError('Cube not upright')
    axis = rot[:, np.argmax(abs(rot[0]))].copy()
    if axis[0] < 0:
        axis *= -1
    if axis[0] < .995:
        raise ValueError('F16 requires a square landing orientation')
    axis[2] = 0.
    return axis/np.linalg.norm(axis)


def line(a, b, step):
    """Include the end once, excluding the initial point."""
    return list(np.linspace(a, b, max(1, math.ceil(np.linalg.norm(b-a)/step))+1)[1:])


def bridge(front, pocket):
    """TCP path from front hover to pocket hover in base coordinates."""
    a, b = front[:2]-PIVOT, pocket[:2]-PIVOT
    ra, rb = np.linalg.norm(a), np.linalg.norm(b)
    if not (.242 < ra < .282 and .15 < rb < .192 and abs(a[1]) < .02):
        raise ValueError(f'F16 outside tested reach front={front} pocket={pocket}')
    start = math.atan2(a[1], a[0])
    stop = math.atan2(b[1], b[0])
    arc = [np.r_[PIVOT+.216*np.array([math.cos(t), math.sin(t)]), .103]
           for t in np.linspace(start, stop, 31)]
    return line(front, arc[0], .012)+arc[1:]+line(arc[-1], pocket, .012)


def solve(model, point, axis, seed):
    """Enforce directed jaws, joint margins and a near-vertical tool."""
    q = model.solve(point, axis, seed)
    p, down, sep = model.fk(q)
    if (not np.isfinite(q).all() or np.linalg.norm(p-point) > .0008
            or down[2] > -.9996 or sep @ axis < .9996
            or np.min(np.minimum(q-model.lo, model.hi-q)) < .012):
        raise ValueError(f'IK rejected target={point} actual={p} q={q} axis={sep}')
    return q


def ik_path(model, q, points, axis):
    """Keep the same IK branch for all consecutive positions."""
    out = []
    for p in points:
        new = solve(model, p, axis, q)
        if max(abs(new-q)) > .24:
            raise ValueError(f'IK branch jump {q} -> {new}')
        out.append(new)
        q = new
    return out


def interpolate(a, b, step):
    """Joint interpolation with a bounded largest increment."""
    return list(np.linspace(a, b, max(1, math.ceil(max(abs(b-a))/step))+1)[1:])


@dataclass
class Route:
    """Open approach, contact stroke, loaded stroke and open return to stow."""

    approach: list
    descent: list
    lift: list
    swing: list
    lower: list
    retreat: list


def rail_gaps(center, rot):
    """Signed clearances in tray_boxes order (-X, -Y, +X, +Y), in meters."""
    delta = np.asarray(center)[:2]-CENTER[:2]
    reach = np.abs(rot[:2]) @ (DIMS/2)
    return np.r_[.036-reach+delta, .036-reach-delta]


def exit_shift(center, rot):
    """Bias the probe inward only near a rail, using the observed cube footprint."""
    gaps = rail_gaps(center, rot)
    half = abs(rot) @ (DIMS/2)
    if (not np.isfinite(np.r_[center, rot.ravel()]).all()
            or np.min(gaps) < -.00035 or not upright(rot, 3.)
            or abs(center[2]-half[2]-.008) > .0015):
        raise ValueError(f'F16 unsafe tray source xyz={center} gaps_mm={gaps*1000}')
    # Restore a 2.2 mm horizontal reserve on the affected axes.
    tight = np.maximum(0., .0022-gaps)
    shift = tight[:2]-tight[2:]
    if max(abs(shift)) > .00256 or min(rail_gaps(center+np.r_[shift, 0.], rot)) < .001:
        raise ValueError('F16 cannot separate from rails within probe limits')
    return shift


def exit_lift(model, q, center, rot, axis, label):
    """Lift and separate in a single short probe, then continue vertically."""
    tcp = model.fk(q)[0]
    shift = exit_shift(center, rot)
    top = np.r_[tcp[:2], .103]
    points = line(tcp, top, .018)
    # Keep Z increments identical to the validated F06 lift check.
    for p in points:
        p[:2] += shift
    print('F16 EXIT V2', label, 'gaps_mm', np.round(1000*rail_gaps(center, rot), 3),
          'inward_xy_mm', np.round(1000*shift, 3), flush=True)
    return ik_path(model, q, points, axis)


def exit_sample(start, previous, cube, final):
    """Allow only existing near-contact during the first rising, separating stroke."""
    p, rot = cube[:2]
    now = rail_gaps(p, rot)
    gaps, z = previous
    dz = p[2]-start[2]
    if (not np.isfinite(np.r_[p, now]).all() or p[2] <= z or not 0. < dz <= .019
            or max(abs(p[:2]-start[:2])) > .003 or np.min(now) < -.00035):
        raise ValueError(f'F16 unsafe extraction sample {p}')
    for i, initial in enumerate(rail_gaps(start, rot)):
        if initial < .001 and gaps[i] < .001:
            if now[i] <= gaps[i]:
                raise ValueError(f'F16 probe moves toward rail {i}')
        elif now[i] < .001:
            raise ValueError(f'F16 new rail conflict {i}')
    if final and (min(now) < .001 or p[2]-cube[3][2] < .021):
        raise ValueError('F16 first probe has not cleared the rails')
    return now, p[2]


def plan(model, initial, front, pocket, axis, loading, offset, rot=I3):
    """Compute each station from measured centers, with independent support heights."""
    if (not np.isfinite(np.r_[initial, front, pocket, axis, offset]).all()
            or np.linalg.norm(pocket-CENTER) > .013 or not -.083 < front[2] < -.050
            or not .016 < offset < .025 or max(abs(initial)) > .07):
        raise ValueError('F16 invalid station or initial arm state')
    low = np.array(front)+[0., 0., offset]
    high = np.array(pocket)+[0., 0., offset]
    a, b = np.r_[low[:2], .076], np.r_[high[:2], .103]
    points = [a]+bridge(a, b)
    # Numerical IK seed for the arm branch with positive-X separation.
    q = solve(model, a, axis, np.array([0., -.68, -.82, -1.64, -1.57]))
    arc = [q]+ik_path(model, q, points[1:], axis)
    if not loading:
        arc.reverse()
        low, high, a, b = high, low, b, a
    descent = ik_path(model, arc[0], line(a, low, .009), axis)
    lift = (ik_path(model, descent[-1], line(low, a, .018), axis) if loading else
            exit_lift(model, descent[-1], pocket, rot, axis, 'PLAN'))
    lower = ik_path(model, arc[-1], line(b, high, .009), axis)
    retreat = list(reversed([arc[-1]]+lower[:-1]))
    retreat.extend(interpolate(arc[-1], np.zeros(5), .12))
    return Route(interpolate(initial, arc[0], .12), descent, lift, arc[1:], lower, retreat)


def box(p, rot, dims):
    """OBB plus world-aligned extents for broad-phase rejection."""
    return np.array(p), rot, np.asarray(dims), abs(rot) @ np.asarray(dims)/2


def gap(a, b):
    """Use the exact separating axes when projected boxes are close."""
    coarse = float(np.max(abs(a[0]-b[0])-a[3]-b[3]))
    return coarse if coarse > .003 else separation_margin(*a[:3], *b[:3])


def obstacles(model):
    """Chassis, arm support, rear plate, wheel envelopes and tray."""
    out = [('tray', box(p, I3, dims)) for p, dims in tray_boxes()]
    for link in (model.root, 'arm', 'plate'):
        if link not in model.links:
            raise ValueError(f'Missing base geometry {link}')
        base = model.tf(link, np.zeros(5), model.open)
        for col in model.links[link].findall('collision'):
            t = base @ origin(col.find('origin'))
            rect = col.find('geometry/box')
            cyl = col.find('geometry/cylinder')
            if rect is not None:
                dim = vector(rect.get('size'), [0.]*3)
            elif cyl is not None:
                d = 2*float(cyl.get('radius'))
                dim = [d, d, float(cyl.get('length'))]
            else:
                raise ValueError('F16 unknown base collision geometry')
            out.append((link, box(t[:3, 3], t[:3, :3], dim)))
    for x in (-.228, .228):
        for y in (-.158, .158):
            out.append(('wheel', box([x, y, -.055], I3, [.100, .072, .100])))
    return out


class Guard:
    """Sample swept joint segments including carried cube and tray clearances."""

    def __init__(self, model, floor):
        """Use the real URDF and the measured local support level."""
        self.model, self.floor = model, floor
        self.fixed = obstacles(model)
        self.shapes = list(collision_shapes(model))
        if not self.shapes:
            raise ValueError('No arm collision shapes')
        self.count = 0

    def pose(self, q, f, cube, loaded, separating=()):
        """Reject sampled collisions, allowing cube contact with its support."""
        self.count += 1
        if not np.isfinite(np.r_[q, f, cube[0], cube[1].ravel()]).all():
            raise ValueError('Nonfinite collision input')
        if loaded:
            if cube[0][2]-cube[3][2] < self.floor-.003:
                raise ValueError('Cube below support')
            for name, fixed in self.fixed:
                # A rail is eligible only after exit_sample proved separation.
                if any(fixed is rail for rail in separating):
                    continue
                margin = -.002 if name == 'tray' and fixed[0][2] < .005 else .001
                if gap(cube, fixed) < margin:
                    raise ValueError(f'Payload close to {name} xyz={cube[0]}')
        tf = {}
        for link, index, local, dims in self.shapes:
            if link not in tf:
                tf[link] = self.model.tf(link, q, f)
            t = tf[link] @ local
            shape = box(t[:3, 3], t[:3, :3], dims)
            if shape[0][2]-shape[3][2] < self.floor+.002:
                raise ValueError(f'Low arm link {link}')
            for name, fixed in self.fixed:
                if gap(shape, fixed) < .001:
                    raise ValueError(f'{link} near {name} q={q}')
            if not (loaded and link in self.model.fingers and index == 0):
                if gap(shape, cube) < .0006:
                    raise ValueError(f'Arm near cube {link}[{index}] q={q}')

    def stroke(self, q, path, center, rot, offset, f=None):
        """Check each segment from its actual start. Return the final joints."""
        model = self.model
        for goal in path:
            for mid in interpolate(q, goal, .035):
                if f is None:
                    self.pose(mid, model.open, box(center, rot, DIMS), False)
                else:
                    point, down, _ = model.fk(mid)
                    if down[2] > -.999:
                        raise ValueError('Tool tilted during carry')
                    self.pose(mid, f, box(point-offset, rot, DIMS), True)
            q = goal
        return q

    def extraction(self, q, path, center, rot, offset, f):
        """Constrain the initial pocket contact, then restore full carry clearance."""
        exit_shift(center, rot)
        gaps = rail_gaps(center, rot)
        previous = gaps, center[2]
        rails = [fixed for name, fixed in self.fixed
                 if name == 'tray' and fixed[0][2] > .005]
        if len(rails) != 4:
            raise ValueError('Unexpected tray geometry')
        samples = interpolate(q, path[0], .008)
        for i, mid in enumerate(samples):
            point, down, _ = self.model.fk(mid)
            if down[2] > -.999:
                raise ValueError('F16 tilted extraction tool')
            cube = box(point-offset, rot, DIMS)
            previous = exit_sample(center, previous, cube, i == len(samples)-1)
            separating = [rail for rail, g in zip(rails, previous[0]) if g < .001]
            self.pose(mid, f, cube, True, separating)
        return self.stroke(path[0], path[1:], None, rot, offset, f)

    def validate(self, q, route, start, target, rot, offset, unloading=False):
        """Screen the nominal pickup, transfer, release and stow before motion."""
        q = self.stroke(q, route.approach+route.descent, start, rot, offset)
        fingers = np.full(2, .0155)
        if unloading:
            q = self.extraction(q, route.lift, start, rot, offset, fingers)
        else:
            q = self.stroke(q, route.lift, None, rot, offset, fingers)
        q = self.stroke(q, route.swing+route.lower, None, rot, offset, fingers)
        self.stroke(q, route.retreat, target, rot, offset)
        return self.count
