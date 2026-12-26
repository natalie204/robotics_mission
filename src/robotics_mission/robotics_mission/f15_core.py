"""Tray dimensions, URDF reach checks and sensor-based acceptance for F15."""
import math

import numpy as np
from robotics_control.f04_math import rotation, wheel_command, wrap
from robotics_control.f05_grasp_geometry import collision_shapes, separation_margin
from robotics_control.f05_kinematics import ArmModel
from robotics_control.f05_vision import axis_angle


CENTER = np.array([.035, .124, .038])
CAM = np.array([.035, .124, .340])
R_CAM = axis_angle([0., 1., 0., math.pi/2]).as_matrix()
START = {'robot1': [-2.50, 0., .097], 'robot2': [0., 0., .297]}
# Local offsets on a fixed, level floor or deck. Test both translation axes and yaw.
ROUTE = ((.28, 0., 0.), (.28, .22, 0.), (.28, .22, .21),
         (.28, .22, 0.), (0., .22, 0.), (0., 0., 0.))


def tray_boxes():
    """Physical floor and four low rails expressed in base_link."""
    x, y = CENTER[:2]
    yield (x, y, .004), (.080, .080, .008)
    for sign in (-1, 1):
        yield (x+sign*.038, y, .014), (.004, .080, .012)
        yield (x, y+sign*.038, .014), (.072, .004, .012)


def reach(xml, inventory):
    """Sample only the terminal 50 mm vertical stroke, with open fingers."""
    arm = ArmModel(xml, inventory)
    shapes = list(collision_shapes(arm))
    if not shapes or len(arm.fingers) != 2:
        raise ValueError('Missing URDF collision geometry')
    # A numerical seed, never a motor setpoint.
    q = np.array([2.34, -.04, -1.46, -1.65, .77])
    lowest = math.inf
    residual = 0.
    for i, z in enumerate(np.linspace(.110, .060, 11)):
        target = np.r_[CENTER[:2], z]
        old = q
        q = arm.solve(target, np.array([1., 0., 0.]), old)
        tcp, direction, axis = arm.fk(q)
        residual = max(residual, float(np.linalg.norm(tcp-target)))
        if (not np.isfinite(q).all() or residual > .001 or direction[2] > -.999
                or abs(axis[0]) < .999 or min(np.min(q-arm.lo), np.min(arm.hi-q)) < .025
                or (i and max(abs(q-old)) > .2)):
            raise ValueError(f'F15 discontinuous or inaccurate IK at {target}')
        for link, _, local, size in shapes:
            t = arm.tf(link, q, arm.open) @ local
            extent = np.abs(t[:3, :3]) @ size/2
            # A separating world axis is sufficient to prove clearance.
            for center, dims in [*tray_boxes(), (CENTER, (.06,)*3)]:
                delta = np.asarray(center)-t[:3, 3]
                sep = float(np.max(abs(delta)-extent-np.asarray(dims)/2))
                if sep < .003:
                    sep = separation_margin(t[:3, 3], t[:3, :3], size, np.asarray(center),
                                            np.eye(3), np.asarray(dims))
                if sep < .002:
                    raise ValueError(f'F15 clearance {link} {sep*1000:.2f} mm')
                lowest = min(lowest, sep)
    return residual*1000, lowest*1000


def measure(row, expected=None):
    """Require a single free cube inside the pocket, with a persistent Webots ID."""
    if len(row) != 1:
        raise ValueError(f'Cargo camera expected one cube, saw {len(row)}')
    obj = row[0]
    uid = obj['id']
    if not isinstance(uid, int) or uid < 0 or (expected is not None and uid != expected):
        raise ValueError(f'Cargo identity changed {expected} -> {uid}')
    p, a = np.asarray(obj['p'], float), np.asarray(obj['a'], float)
    if p.shape != (3,) or a.shape != (4,) or not np.isfinite(np.r_[p, a]).all():
        raise ValueError('Invalid cargo recognition')
    if np.linalg.norm(a[:3]) < 1e-8 and abs(a[3]) > 1e-6:
        raise ValueError('Invalid cargo orientation')
    pos = CAM+R_CAM @ p
    r = R_CAM @ axis_angle(a).as_matrix()
    tilt = math.degrees(math.acos(np.clip(np.max(abs(r[2])), 0., 1.)))
    delta = abs(pos-CENTER)
    extent = abs(r) @ np.full(3, .030)
    # Interior half-width 36 mm. Allow 1.5 mm for the contact solver and sensing.
    if (np.max(delta[:2]+extent[:2]) > .0375 or delta[2] > .004 or tilt > 5.):
        raise ValueError(f'Cargo outside pocket uid={uid} xyz={pos} tilt_deg={tilt:.2f}')
    return uid, pos, tilt


def pose_of(name, data, cal):
    """Check synchronized GPS, IMU, motor feedback and workspace margins."""
    start = np.array(START[name])
    xyz, angles, arm = (np.asarray(data[k], float) for k in ('gps', 'imu', 'arm'))
    if (xyz.shape != (3,) or angles.shape != (3,) or arm.shape != (5,)
            or not np.isfinite(np.r_[xyz, angles, arm]).all()):
        raise ValueError('Invalid base telemetry')
    xy = xyz[:2]-start[:2]
    yaw = wrap(angles[2]-cal['yaw_zero'])*cal['yaw_sign']
    if (abs(xyz[2]-start[2]) > .028 or np.max(abs(angles[:2])) > .09
            or np.max(abs(arm)) > .07 or not -.09 <= xy[0] <= .39
            or not -.09 <= xy[1] <= .33 or abs(yaw) > .35):
        raise ValueError(f'{name} unsafe pose gps={xyz} imu={angles} yaw={yaw} arm={arm}')
    return np.r_[xy, yaw]


def command(pose, goal, matrix, last, dt):
    """Use calibrated feedback and bounded wheel acceleration on both bases."""
    delta = np.asarray(goal)-pose
    delta[2] = wrap(delta[2])
    done = np.linalg.norm(delta[:2]) < .006 and abs(delta[2]) < .012
    v = delta[:2]*min(1.3, .048/max(np.linalg.norm(delta[:2]), 1e-8))
    if abs(delta[2]) > .04:
        v *= 0.
    twist = np.r_[rotation(pose[2]).T @ v, np.clip(delta[2]*1.4, -.12, .12)]
    demand = np.zeros(4) if done else wheel_command(matrix, twist, limit=1.45)
    d = demand-last
    out = last+d*min(1., 1.5*min(.1, dt)/max(max(abs(d)), 1e-9))
    return out, done and max(abs(out)) < 1e-6
