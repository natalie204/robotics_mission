"""Limit robot2 opening speed at its tray and record each independent view."""
from itertools import combinations
import json
import math

import numpy as np
from robotics_control.f05_kinematics import ArmModel
from robotics_control.f05_vision import axis_angle
from robotics_control.f06_alignment import cube_turn
from robotics_mission.f15_core import CAM, CENTER, R_CAM
from robotics_mission.f16_core import observations
from robotics_mission.f18_driver import PlatformDriver


def opening_limit(tcp, down, reading, opened, dt):
    """Match the tray by measured tool position, never by fixed joint angles."""
    if not np.isfinite(np.r_[tcp, down, reading, opened, dt]).all() or dt <= 0:
        raise ValueError('F19 invalid tool or joint measurement')
    if (np.linalg.norm(tcp[:2]-CENTER[:2]) > .015 or
            not .046 <= tcp[2] <= .077 or down[2] > -.995):
        return None
    if np.max(abs(reading-opened)) < .0001:
        return None
    # At most 8 mm/s and 0.32 mm per Webots step on either pad.
    return min(.008, .00032/(dt*.001))


def metrics(p, rot):
    """Use the F15 base frame, 8 mm thick support and 60 mm cube."""
    if not np.isfinite(np.r_[p, rot.ravel()]).all():
        raise ValueError('Nonfinite cargo view')
    half = abs(rot) @ np.full(3, .030)
    tilt = math.degrees(math.acos(float(np.clip(max(abs(rot[2])), 0., 1.))))
    bottom = p[2]-half[2]-.008
    extent = max(abs(p[:2]-CENTER[:2])+half[:2])
    return tilt, 1000*bottom, 1000*extent


def describe(name, uid, p, rot):
    tilt, bottom, extent = metrics(p, rot)
    return (f'{name} uid={uid} mm={np.round(p*1000, 2).tolist()} '
            f'tilt_deg={tilt:.2f} bottom_mm={bottom:.2f} extent_mm={extent:.2f}')


def compare(rows):
    """Report differences, not a vote to override physical safety checks."""
    if len(rows) < 2:
        return 'SINGLE_VIEW'
    distance = max(1000*np.linalg.norm(x[0]-y[0]) for x, y in combinations(rows, 2))
    angle = max(cube_turn(x[1], y[1]) for x, y in combinations(rows, 2))
    tilts = [metrics(*row)[0] for row in rows]
    if distance > 3. or angle > 3.:
        verdict = 'VIEW_DIFFERENCE'
    elif min(tilts) > 5.:
        verdict = 'TILT_AGREEMENT'
    else:
        verdict = 'VIEWS_CLOSE'
    return f'{verdict} spread_mm={distance:.2f} turn_deg={angle:.2f}'


class ReleaseDriver(PlatformDriver):
    """Keep the original F18 telemetry, object poses, checks and closing commands."""

    def init(self, webots_node, properties):
        super().init(webots_node, properties)
        self.release_model = ArmModel(self.auto_urdf, json.loads(self.inventory))
        self.tracing = None
        self.node.get_logger().info('F19 R2 RELEASE V2 ready')

    def report(self, label):
        """Diagnostics only. Camera schedules are different, so print simulation time."""
        model = self.release_model
        fingers = [round(1000*float(self.sensors[n].getValue()), 3) for n in model.fingers]
        views, groups = [], {}
        for name, camera in list(self.auto_cameras.items())+[('top', self.tray_cam)]:
            try:
                for obj in camera.getRecognitionObjects():
                    if obj.getModel() != 'f05_cube':
                        continue
                    uid = obj.getId()
                    p, a = list(obj.getPosition()), list(obj.getOrientation())
                    if name == 'top':
                        point = CAM+R_CAM @ p
                        rot = R_CAM @ axis_angle(a).as_matrix()
                    else:
                        row = dict(id=uid, model='f05_cube', camera=name,
                                   position=p, orientation=a)
                        point, rot = observations([row])[uid]
                    if np.linalg.norm(point-CENTER) < .105:
                        views.append(describe(name, uid, point, rot))
                        groups.setdefault(uid, []).append((point, rot))
            except (ValueError, KeyError, TypeError, RuntimeError) as err:
                views.append(f'{name} unavailable {err}')
        for uid, rows in groups.items():
            views.append(f'uid={uid} '+compare(rows))
        text = ' | '.join(views) or 'no visible cube near pocket'
        self.node.get_logger().info(
            f'F19 R2 VIEW {label} sim_s={self.robot.getTime():.3f} fingers_mm={fingers} {text}')

    def on_joints(self, msg):
        model = self.release_model
        if (self.name != 'robot2' or len(msg.name) != 2 or len(msg.position) != 2
                or set(msg.name) != set(model.fingers)):
            return super().on_joints(msg)
        requested = dict(zip(msg.name, msg.position))
        goal = np.array([requested[n] for n in model.fingers], float)
        if not np.array_equal(goal, model.open):
            return super().on_joints(msg)
        q = np.array([self.sensors[n].getValue() for n in model.arms])
        reading = np.array([self.sensors[n].getValue() for n in model.fingers])
        tcp, down, _ = model.fk(q)
        limit = opening_limit(tcp, down, reading, model.open, self.dt)
        if limit is None:
            return super().on_joints(msg)
        motors = [self.motors[n] for n in model.fingers]
        speed = min(limit, *(m.getMaxVelocity() for m in motors))
        if not math.isfinite(speed) or speed <= 0 or any(
                not m.getMinPosition() <= value <= m.getMaxPosition()
                for m, value in zip(motors, goal)):
            raise ValueError('F19 invalid opening command')
        self.report('BEFORE')
        # Apply the same speed limit to both fingers in this simulation step.
        # The next ordinary finger command restores the inherited velocity.
        for motor in motors:
            motor.setVelocity(speed)
        for motor, value in zip(motors, goal):
            motor.setPosition(float(value))
        now = self.robot.getTime()
        self.tracing = (now, now, 0)
        self.node.get_logger().info(
            f'F19 R2 SOFT OPEN speed_mm_s={1000*speed:.2f} tcp_mm={(tcp*1000).round(2).tolist()}')

    def step(self):
        super().step()
        if self.tracing is None:
            return
        start, previous, count = self.tracing
        now = self.robot.getTime()
        if now-start > 4.:
            self.tracing = None
        elif now-previous >= (.14 if count < 10 else .50):
            self.report(f'+{now-start:.2f}s')
            self.tracing = (start, now, count+1)
