"""Physical cargo acceptance on two independent, instrumented YouBots."""
from functools import partial
import json
import math
import time

import numpy as np
import rclpy
from robotics_control.f04_ros import config_path
from robotics_mission.f15_core import CENTER, ROUTE, START, command, measure, pose_of, reach
from std_msgs.msg import Empty, Float64MultiArray, String


def say(*args):
    """Flush telemetry for a piped WSL session."""
    print('F15', *args, flush=True)


class Trial:
    """Require fresh samples throughout settle, travel, turning and braking."""

    def __init__(self, name, cal, moving):
        """Validate the saved calibration and start a bounded trial."""
        self.name = name
        self.cal = cal
        self.matrix = np.asarray(cal['matrix'], float)
        if (cal['robot'] != name or self.matrix.shape != (3, 4)
                or not np.isfinite(self.matrix).all() or np.linalg.matrix_rank(self.matrix) < 3
                or cal['yaw_sign'] not in (-1, 1) or not math.isfinite(cal['yaw_zero'])):
            raise ValueError(f'Bad F04 calibration for {name}')
        self.moving = moving
        self.index = -1
        self.last = self.since = self.began = self.uid = None
        self.allow_drive = False
        self.samples = 0
        self.peak = np.zeros(3)
        self.w = np.zeros(4)
        self.done = False
        self.wall = time.monotonic()

    def update(self, data):
        """Advance only on fresh simulation time and the same upright cube."""
        stamp = float(data['t'])
        dt = .03 if self.last is None else stamp-self.last
        if not math.isfinite(stamp) or not 0. < dt <= .32:
            raise ValueError(f'Stale or skipped sample dt={dt:.4f}')
        self.last = stamp
        self.wall = time.monotonic()
        pose = pose_of(self.name, data, self.cal)
        uid, p, tilt = measure(data['objects'], self.uid)
        if self.uid is None:
            self.uid = uid
            self.began = stamp
            say('DETECTED', self.name, uid, 'center_mm', (p*1000).round(2))
        d = abs(p-CENTER)
        self.peak = np.maximum(self.peak, [max(d[:2])*1000, d[2]*1000, tilt])
        self.samples += 1
        if self.index < 0 or self.done or self.index == len(ROUTE):
            if np.linalg.norm(pose[:2]) > .018 or abs(pose[2]) > .035:
                raise ValueError(f'Unexpected motion at rest {pose}')
            self.w = np.zeros(4)
            if self.done:
                return self.w
            if (stamp-self.began >= 3. and self.samples >= 15
                    and (not self.moving or self.index >= 0 or self.allow_drive)):
                if self.index < 0 and self.moving:
                    self.index = 0
                    self.began = stamp
                    say('SETTLED', self.name, uid)
                else:
                    self.done = True
                    say('STABLE', self.name, uid, 'samples', self.samples)
            return self.w
        if stamp-self.began > 45:
            raise ValueError(f'Travel timeout leg={self.index+1} pose={pose}')
        self.w, arrived = command(pose, ROUTE[self.index], self.matrix, self.w, dt)
        if not arrived:
            self.since = None
        elif self.since is None:
            self.since = stamp
        elif stamp-self.since >= .55:
            say('ARRIVED', self.name, self.index+1, 'offset', pose.round(4))
            self.index += 1
            self.since = None
            self.began = stamp
        return self.w


def execute(mode):
    """Check both live URDFs, then supervise both drivers on every cargo frame."""
    node = rclpy.create_node('f15_tray_test')
    trials, models, inventories, pubs = {}, {}, {}, {}
    active = False

    def cancel(_):
        raise RuntimeError('F15 navigation cancelled')

    def inventory(msg, name):
        inventories[name] = json.loads(msg.data)

    def model(msg, name):
        models[name] = msg.data

    def check(name):
        if (node.count_publishers('/'+name+'/wheel_velocity_cmd') != 1
                or node.count_publishers('/'+name+'/joint_position_cmd') != 0
                or node.count_publishers('/'+name+'/f15_cargo') != 1
                or pubs[name].get_subscription_count() != 1):
            raise RuntimeError(f'{name} conflicting or disconnected interfaces')

    def sample(msg, name):
        if not active:
            return
        try:
            check(name)
            speeds = trials[name].update(json.loads(msg.data))
            pubs[name].publish(Float64MultiArray(data=speeds.tolist()))
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f'{name} {exc}') from exc

    try:
        for name in START:
            prefix = '/'+name+'/'
            cal = json.loads(config_path(name).read_text())
            trials[name] = Trial(name, cal, mode == 'drive')
            pubs[name] = node.create_publisher(Float64MultiArray, prefix+'wheel_velocity_cmd', 1)
            node.create_subscription(Empty, prefix+'nav_cancel', cancel, 1)
            node.create_subscription(
                String, prefix+'device_inventory',
                partial(inventory, name=name), 1)
            node.create_subscription(String, prefix+'f05_urdf',
                                     partial(model, name=name), 1)
        end = time.monotonic()+25.
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.05)
            if len(models) == len(inventories) == 2:
                break
        if len(models) != 2 or len(inventories) != 2:
            raise RuntimeError('Missing F15 URDF or inventory')
        for name, trial in trials.items():
            if inventories[name]['wheel_order'] != trial.cal['wheel_order']:
                raise RuntimeError('Wrong wheel calibration for '+name)
            error, clearance = reach(models[name], inventories[name])
            say('IK OK', name, f'error_mm={error:.4f} clearance_mm={clearance:.3f}')
        # Subscribe after the IK calculation so no old camera frames enter the trial.
        for name in START:
            node.create_subscription(String, '/'+name+'/f15_cargo',
                                     partial(sample, name=name), 4)
        end = time.monotonic()+12.
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.03)
            if all(node.count_publishers('/'+n+'/f15_cargo') == 1 for n in START):
                break
        for name in START:
            check(name)
            trials[name].wall = time.monotonic()
        active = True
        end = time.monotonic()+360
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=.04)
            for name, trial in trials.items():
                if time.monotonic()-trial.wall > (1.0 if trial.samples else 6.):
                    raise RuntimeError('Missing cargo timestamps for '+name)
            if all(t.samples >= 15 for t in trials.values()):
                if trials['robot1'].uid == trials['robot2'].uid:
                    raise RuntimeError('Cargo IDs not independent')
                for t in trials.values():
                    t.allow_drive = True
            if all(t.done for t in trials.values()):
                for name, trial in trials.items():
                    say('RESULT', name, 'uid', trial.uid, 'frames', trial.samples,
                        'peak_axis_mm, height_error_mm, tilt_deg', trial.peak.round(3))
                print('PASS F15', mode.upper(), '2/2', flush=True)
                return
        raise RuntimeError('F15 interrupted or timed out')
    finally:
        active = False
        try:
            if rclpy.ok():
                for _ in range(3):
                    for pub in pubs.values():
                        pub.publish(Float64MultiArray(data=[0.]*4))
                    time.sleep(.045)
        finally:
            node.destroy_node()
