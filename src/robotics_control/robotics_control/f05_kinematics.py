"""Model-based forward/inverse kinematics for the actual exported Webots arm."""
import itertools
import math
import re
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def vector(value, default):
    """Parse a URDF vector."""
    return np.array([float(x) for x in value.split()] if value else default)


def origin(node):
    """Return a URDF origin transform."""
    out = np.eye(4)
    if node is not None:
        out[:3, 3] = vector(node.get('xyz'), [0, 0, 0])
        out[:3, :3] = Rotation.from_euler(
            'xyz', vector(node.get('rpy'), [0, 0, 0])).as_matrix()
    return out


def unit(vec):
    """Normalize a nonzero vector."""
    norm = np.linalg.norm(vec)
    if norm < 1e-8:
        raise ValueError('Degenerate model direction')
    return vec / norm


def key(name):
    """Normalize exported URDF joint names for matching."""
    return re.sub(r'[^a-z0-9]', '', name.lower())


class ArmModel:
    """Derive the arm chain and approximate grasp center from URDF collisions."""

    def __init__(self, urdf, inventory):
        """Read model and reject incomplete or incompatible geometry."""
        tree = ET.fromstring(urdf)
        self.links = {n.get('name'): n for n in tree.findall('link')}
        self.joints = {n.get('name'): n for n in tree.findall('joint')}
        self.parent = {n.find('child').get('link'): n for n in self.joints.values()}
        roots = set(self.links) - set(self.parent)
        if len(roots) != 1:
            raise ValueError(f'Expected one URDF root, got {roots}')
        self.root = roots.pop()
        motors = {m['name']: m for m in inventory['motors'] if not m['wheel']}
        self.arms = sorted(n for n in motors if re.fullmatch(r'arm[1-5]', n.lower()))
        self.fingers = sorted(n for n in motors if 'finger' in n.lower())
        if len(self.arms) != 5 or len(self.fingers) != 2:
            raise ValueError(f'Expected 5 arms and 2 fingers: {list(motors)}')
        self.names = self.arms + self.fingers
        self.mapping = {}
        for n in self.names:
            matches = [k for k in self.joints if key(k) == key(n)]
            if len(matches) != 1:
                raise ValueError(f'URDF motor {n} not uniquely found: {list(self.joints)}')
            self.mapping[n] = matches[0]
            m = motors[n]
            if (m['min'] is None or m['max'] is None or
                    not m['min'] < m['max'] or not m['position_sensor']):
                raise ValueError(f'{n}: bounded motor with position sensor required')
        self.lo = np.array([motors[n]['min'] for n in self.arms])
        self.hi = np.array([motors[n]['max'] for n in self.arms])
        self.flo = np.array([motors[n]['min'] for n in self.fingers])
        self.fhi = np.array([motors[n]['max'] for n in self.fingers])
        self.palm = self.joints[self.mapping[self.arms[-1]]].find('child').get('link')
        self.paths = {}
        for n in self.names:
            joint = self.joints[self.mapping[n]]
            expected = ('revolute', 'continuous') if n in self.arms else ('prismatic',)
            if joint.get('type') not in expected:
                raise ValueError(f'Unexpected joint type for {n}: {joint.get("type")}')
        for link in self.links:
            path = []
            cursor = link
            while cursor != self.root:
                joint = self.parent[cursor]
                path.insert(0, joint)
                cursor = joint.find('parent').get('link')
                if len(path) > len(self.links):
                    raise ValueError('Cyclic URDF')
            self.paths[link] = path
        chain = [j.get('name') for j in self.paths[self.palm]]
        if [self.mapping[n] for n in self.arms] != [n for n in chain
                                                     if n in self.mapping.values()]:
            raise ValueError('Unexpected arm joint chain')
        # Precompute joint transforms for fast repetitive FK.
        self.prepared = {}
        for name, joint in self.joints.items():
            axis = joint.find('axis')
            self.prepared[name] = (
                origin(joint.find('origin')),
                unit(vector(axis.get('xyz') if axis is not None else None, [1, 0, 0])),
                joint.get('type'),
            )
        self.pads = []
        for n in self.fingers:
            jname = self.mapping[n]
            # Use explicit collision boxes on finger links and their fixed descendants.
            boxes = []
            for link, path in self.paths.items():
                ids = [j.get('name') for j in path]
                if jname not in ids or any(j.get('type') != 'fixed'
                                           for j in path[ids.index(jname) + 1:]):
                    continue
                for collision in self.links[link].findall('collision'):
                    box = collision.find('geometry/box')
                    if box is None:
                        continue
                    size = vector(box.get('size'), [0, 0, 0])
                    if np.all(size > 0):
                        boxes.append((link, origin(collision.find('origin')), size))
            if not boxes:
                raise ValueError(f'No finger collision boxes for {n}; inspect exported URDF')
            self.pads.append(boxes)
        # Work in palm coordinates independent of base and arm posture.
        mid = (self.lo + self.hi) / 2
        fmid = (self.flo + self.fhi) / 2
        palm = self.tf(self.palm, mid, fmid)
        inv = np.linalg.inv(palm)
        centers = [[(inv @ self.tf(link, mid, fmid) @ t)[:3, 3]
                    for link, t, _ in boxes] for boxes in self.pads]
        average = (np.mean(centers[0], axis=0) + np.mean(centers[1], axis=0)) / 2
        sep = unit(np.mean(centers[1], axis=0) - np.mean(centers[0], axis=0))
        forward = unit(average - sep * np.dot(average, sep))
        # Pick the most distal collision box per finger.
        self.chosen = [boxes[int(np.argmax(np.array(points) @ forward))]
                       for boxes, points in zip(self.pads, centers)]
        # Determine opening direction from geometry, not assumed motor sign.
        options = [np.array(x) for x in itertools.product(
            *[(a, b) for a, b in zip(self.flo, self.fhi)])]
        spans = [self.gap(mid, f) for f in options]
        self.open = options[int(np.argmax(spans))]
        self.closed = options[int(np.argmin(spans))]
        if np.any(np.isclose(self.open, self.closed)):
            raise ValueError('Cannot infer independent two-finger opening')
        self.max_gap = max(spans)
        self.min_gap = min(spans)
        p, axis = self.pad_frames(mid, self.open)
        t = np.linalg.inv(palm)
        self.tcp_local = (t @ np.r_[np.mean(p, axis=0), 1])[:3]
        self.separation_local = t[:3, :3] @ axis
        self.forward_local = unit(self.tcp_local - self.separation_local *
                                  np.dot(self.tcp_local, self.separation_local))
        if not 0.015 < np.linalg.norm(self.tcp_local) < 0.25:
            raise ValueError(f'Unreasonable TCP offset: {self.tcp_local}')

    def tf(self, link, q, f):
        """Compute base-to-link transform with measured motor values."""
        values = {self.mapping[n]: v for n, v in zip(self.names, np.r_[q, f])}
        out = np.eye(4)
        for joint in self.paths[link]:
            name = joint.get('name')
            frame, axis, kind = self.prepared[name]
            out = out @ frame
            if kind == 'fixed':
                continue
            if name not in values:
                raise ValueError(f'Unmodeled movable joint in chain: {name}')
            value = values[name]
            motion = np.eye(4)
            if kind in ('revolute', 'continuous'):
                motion[:3, :3] = Rotation.from_rotvec(axis * value).as_matrix()
            elif kind == 'prismatic':
                motion[:3, 3] = axis * value
            else:
                raise ValueError(f'Unknown joint type {kind}')
            out = out @ motion
        return out

    def pad_frames(self, q, f):
        """Return collision pad centers and separation direction."""
        transforms = [self.tf(link, q, f) @ t for link, t, _ in self.chosen]
        points = np.array([t[:3, 3] for t in transforms])
        return points, unit(points[1] - points[0])

    def gap(self, q, f):
        """Estimate clear inner gap between the chosen collision boxes."""
        frames = [self.tf(link, q, f) @ t for link, t, _ in self.chosen]
        delta = frames[1][:3, 3] - frames[0][:3, 3]
        axis = unit(delta)
        half = sum(np.dot(np.abs(t[:3, :3].T @ axis), box[2]) / 2
                   for t, box in zip(frames, self.chosen))
        return float(np.linalg.norm(delta) - half)

    def fk(self, q):
        """Return TCP, tool approach axis and opening axis in base frame."""
        t = self.tf(self.palm, q, self.open)
        return (t[:3, :3] @ self.tcp_local + t[:3, 3],
                t[:3, :3] @ self.forward_local,
                t[:3, :3] @ self.separation_local)

    def solve(self, point, horizontal, seed):
        """Solve bounded five-axis IK for top-down grip at requested point."""
        point = np.array(point)
        horizontal = unit(np.array(horizontal))
        down = np.array([0, 0, -1.0])

        def error(q, side):
            p, approach, sep = self.fk(q)
            return np.r_[p - point, 0.12 * (approach - down), 0.07 * (sep - side)]

        best = None
        seeds = [np.clip(seed, self.lo, self.hi), (self.lo + self.hi) / 2]
        rng = np.random.default_rng(42)
        seeds += [rng.uniform(self.lo, self.hi) for _ in range(12)]
        for s in seeds:
            for side in (horizontal, -horizontal):
                result = least_squares(error, s, args=(side,), bounds=(self.lo, self.hi),
                                       max_nfev=160, ftol=1e-7, xtol=1e-7, gtol=1e-7)
                p, approach, sep = self.fk(result.x)
                if (np.linalg.norm(p - point) < 0.008 and np.dot(approach, down) > 0.985
                        and abs(np.dot(sep, horizontal)) > 0.985):
                    score = np.linalg.norm(result.x - seed)
                    if best is None or score < best[0]:
                        best = score, result.x
                    if score < 0.18:
                        return result.x
            if best is not None:
                return best[1]
        raise ValueError(f'No feasible top-down IK at {point.round(3).tolist()}')

    def waypoints(self, start, end, axis, seed, spacing=0.025):
        """Plan small Cartesian steps and reject discontinuous joint branches."""
        count = max(1, math.ceil(np.linalg.norm(end - start) / spacing))
        out = []
        for point in np.linspace(start, end, count + 1)[1:]:
            q = self.solve(point, axis, seed)
            if np.max(np.abs(q - seed)) > 0.7:
                raise ValueError('IK branch jump: no continuous approach')
            out.append(q)
            seed = q
        return out
