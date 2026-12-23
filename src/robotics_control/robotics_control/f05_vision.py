"""Fixed virtual recognition camera geometry and base-frame conversion."""
import math

import numpy as np
from scipy.spatial.transform import Rotation


# Both devices are added to each robot's bodySlot, independently of F04 camera.
# Webots cameras look along local +X. Rotation maps camera into robot frame.
CAMERAS = {
    'f05_cam_a': ([0.55, -0.55, 0.72], [0, 0.79, 0.61, 1.77]),
    'f05_cam_b': ([0.55, 0.55, 0.72], [0, 0.79, -0.61, 1.77]),
}


def axis_angle(values):
    """Convert Webots axis-angle to a SciPy rotation."""
    axis = np.array(values[:3], dtype=float)
    norm = np.linalg.norm(axis)
    if norm < 1e-10:
        return Rotation.identity()
    return Rotation.from_rotvec(axis / norm * values[3])


def fuse(detections):
    """Transform camera detections and fuse views with matching object IDs."""
    groups = {}
    for item in detections:
        if item['camera'] not in CAMERAS or item['model'] != 'f05_cube':
            continue
        translation, rotation = CAMERAS[item['camera']]
        rot = axis_angle(rotation)
        p = np.array(translation) + rot.apply(item['position'])
        orientation = (rot * axis_angle(item['orientation'])).as_matrix()
        if np.all(np.isfinite(p)):
            groups.setdefault(item['id'], []).append((p, orientation))
    result = {}
    for uid, views in groups.items():
        points = np.array([p for p, _ in views])
        if np.max(np.linalg.norm(points - points.mean(axis=0), axis=1)) > 0.035:
            continue
        result[uid] = (points.mean(axis=0), views[0][1])
    return result


def face_axes(orientation):
    """Choose horizontal face normals from a nearly upright cube."""
    candidates = []
    for axis in orientation.T:
        if abs(axis[2]) < math.sin(math.radians(15)):
            direction = np.array([axis[0], axis[1], 0])
            candidates.append(direction / np.linalg.norm(direction))
    if len(candidates) < 2:
        raise ValueError('Cube is not upright or its orientation is unreliable')
    return candidates
