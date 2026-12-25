"""One-way Webots platform delivery. Robot 2 remains parked."""
import json
import math
import time

import numpy as np
import rclpy
from robotics_control.f04_math import wheel_command
from robotics_control.f06_alignment import fresh
from robotics_control.f06_loaded_grip import validate_loaded
from robotics_control.f06_math import to_world, transform
from robotics_control.f06_ros import CarryNavigator, new_arm, wait_until
from robotics_mission.f09_core import AISLE, LIFT, ROUTE, SIZE, Tasks, YAW, validate_stations
from robotics_mission.f09_ros import (
    AisleNavigator, drive, read_matrix, sample, say, scan, stationary, stowed,
)
from robotics_mission.f10_core import DOCK, plan, route, slot, steer, verify
from std_msgs.msg import String


class Transport(AisleNavigator):
    """F09 fixed heading and F06 paired same-ID monitoring."""

    def __init__(self, payload):
        """Start a wheel-only controller with its own camera subscription."""
        super().__init__()
        self.payload = payload
        self.joints = {}
        self.objects = {}
        self.joint_time = self.vision_time = self.last_payload_log = -math.inf
        self.create_subscription(String, 'f05_objects', self.on_cube_state, 1)

    on_joints = CarryNavigator.on_motor_state
    on_cube_state = CarryNavigator.on_cube_state
    check_payload = CarryNavigator.check_payload

    def leg(self, goal):
        """No wheel command before telemetry and load validation."""
        stable = None
        deadline = time.monotonic()+150
        send_at = 0.
        say('F10 CARRY', self.payload['uid'], 'to', goal)
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.04)
            now = time.monotonic()
            if (self.cancelled or self.count_publishers('/robot1/wheel_velocity_cmd') != 1
                    or self.count_publishers('/robot1/joint_position_cmd')):
                raise RuntimeError('Cancelled or competing controllers')
            if now < send_at:
                continue
            send_at = now+.07
            if (now-min(self.gps_time, self.imu_time) > .42
                    or abs(self.gps_time-self.imu_time) > .23):
                raise RuntimeError('Stale carry localization')
            self.check_payload()
            pose = self.pose()
            twist, arrived = steer(pose, goal)
            self.send(wheel_command(self.matrix, twist, limit=1.45))
            stable = (stable or now) if arrived else None
            if stable and now-stable >= .5:
                say('F10 ARRIVED', np.round(pose, 5))
                return
        raise RuntimeError('Carry timeout')


def carry(payload, points):
    """Always stop the base before returning arm ownership."""
    nav = Transport(payload)
    try:
        nav.wait_ready()
        if nav.calibration['wheel_order'] != nav.inventory['wheel_order']:
            raise RuntimeError('F04 wheel calibration mismatch')
        wait_until(nav, lambda: payload['uid'] in nav.objects and nav.joints and
                   not nav.count_publishers('/robot1/joint_position_cmd') and
                   nav.count_publishers('/robot1/wheel_velocity_cmd') == 1,
                   'Carry sensors or control ownership unavailable')
        for goal in points:
            nav.leg(goal)
    finally:
        try:
            if rclpy.ok():
                for _ in range(3):
                    nav.stop()
                    time.sleep(.08)
        finally:
            nav.destroy_node()


def preflight(arm):
    """Check all nominal slots with the actual URDF, before moving the base."""
    model = arm.model
    center = np.array([.420, 0., .033])
    q = model.solve(center+[0., 0., .022], [0., -1., 0.], arm.angles())
    for i in range(1, 5):
        target = slot(i)
        frame = transform([target[0], DOCK, .097], [0., 0., 0.], YAW)
        held, back = plan(model, q, (model.open+model.closed)/2, center, np.eye(3),
                          frame, target)
        say('F10 IK OK', i, target, 'steps', len(held), len(back))
    arm.refresh()
    say('PASS F10 PLAN 4/4')


def loaded(arm, payload):
    """Require the original loaded reference during wrist rotation too."""
    uid = payload['uid']
    s = fresh(arm, uid)
    validate_loaded(arm.model, s.q, s.f, s.center, s.rotation,
                    SIZE, payload['loaded_grip'], uid)
    return s


def clear_slot(arm, uid, frame, target):
    """Reject another observed object near this destination."""
    for other, (p, _) in arm.objects.items():
        if other != uid and np.linalg.norm((to_world(p, frame)-target)[:2]) < .103:
            raise RuntimeError(f'Slot occupied by {other}')


def place(arm, job, payload):
    """Generate an arrival-specific path and release at verified coordinates only."""
    uid = job['uid']
    i = job['index']
    target = slot(i)
    if payload['uid'] != uid:
        raise RuntimeError('Wrong payload')
    s = loaded(arm, payload)
    if np.max(abs(s.q-payload['q'])) > .035:
        raise RuntimeError('Arm drift at dock')
    clear_slot(arm, uid, s.frame, target)
    held, retreat = plan(arm.model, s.q, s.f, s.center, s.rotation, s.frame, target)
    say('F10 DECK PLAN', i, uid, target, 'steps', len(held), len(retreat))
    origin = s.frame[0].copy()
    s = loaded(arm, payload)
    for k, q in enumerate(held):
        if np.linalg.norm(s.frame[0]-origin) > .009 or np.max(abs(q-s.q)) > .10:
            raise RuntimeError('Base moved or arm tracking lost at deck')
        arm.follow('F10 PLACE', [q])
        s = loaded(arm, payload)
        if k % 10 == 0:
            say('F10 IN HAND', uid, k, s.world.round(5))
    for _ in range(3):
        s = loaded(arm, payload)
        clear_slot(arm, uid, s.frame, target)
        verify(i, uid, payload['uid'], s.world, s.world_rotation)
    say('F10 RELEASE VERIFIED LOCATION', uid, s.world.round(5))
    arm.grip('open')
    arm.refresh()
    if arm.finger_gap() < SIZE+.005:
        raise RuntimeError('Gripper did not open')
    arm.follow('F10 WITHDRAW AND STOW', retreat)
    stowed(arm)
    start = time.monotonic()
    count = 0
    while time.monotonic()-start < 1.5 or count < 5:
        s = fresh(arm, uid)
        verify(i, uid, payload['uid'], s.world, s.world_rotation, released=True)
        count += 1
    say('F10 PLACED', i, job['cube'], uid, 'world', s.world.round(5))
    return s.world.tolist()


def execute(mode):
    """Use a fresh F08 order and F09 inventory, never advance on a failed placement."""
    status = rclpy.create_node('f10_platform', namespace='/robot1')
    try:
        orders = status.create_publisher(String, 'color_sequence', 1)
        events = status.create_publisher(String, 'f10/status', 10)
        with stationary() as arm:
            info = read_matrix(arm)
            tasks = Tasks(info['colors'])
            if status.count_publishers('/robot1/color_sequence') != 1:
                raise RuntimeError('Competing matrix publisher')
            orders.publish(String(data=json.dumps(info)))
            say('F10 ORDER', tasks.plan['pairs'])
            preflight(arm)
        if mode == 'plan':
            return
        drive(*ROUTE)
        tasks.bind(scan())
        validate_stations(tasks.jobs)
        paths = [route(j) for j in tasks.jobs]
        for j, points in zip(tasks.jobs, paths):
            say('F10 ROUTE', j['index'], j['cube'], j['uid'], points, slot(j['index']))
        if mode == 'routes':
            say('PASS F10 ROUTES 4/4')
            return
        for job, points in zip(tasks.jobs, paths):
            uid = job['uid']
            i = job['index']
            if i != len(tasks.done)+1 or uid in tasks.done:
                raise RuntimeError('F10 sequence violation')
            drive(points[0], job['goal'])
            with stationary() as arm:
                label = sample(arm, job=job)
                payload = arm.pick(uid, SIZE, LIFT)
                s = loaded(arm, payload)
                tasks.verify_lift(payload['uid'], label, payload['pickup_world'], s.world)
                say('F10 LIFT VERIFIED', i, uid)
            carry(payload, points)
            arm = new_arm('robot1')
            try:
                world = place(arm, job, payload)
            finally:
                arm.destroy_node()
            tasks.done.append(uid)
            events.publish(String(data=json.dumps(dict(
                phase='PLACED', index=i, uid=uid, cube=label, zone=job['zone'], world=world))))
            if mode == 'first':
                say('PASS F10 FIRST', uid)
                return
            if i < 4:
                drive((points[-1][0], AISLE))
        if len(set(tasks.done)) != 4:
            raise RuntimeError('Incomplete F10 ledger')
        say('PASS F10 PLATFORM 4/4', tasks.done)
    finally:
        status.destroy_node()
