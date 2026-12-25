"""Robot 2 transfers real cubes on the F11 platform using F06 manipulation."""
from contextlib import contextmanager
import json
import math
import time

import numpy as np
import rclpy
from robotics_control.f04_math import rotation, wheel_command, wrap
from robotics_control.f04_ros import Navigator, Telemetry, calibrate, config_path
from robotics_control.f05_grasp_geometry import validate_pick_path
from robotics_control.f06_alignment import fresh, support_clearance, upright
from robotics_control.f06_loaded_grip import validate_loaded
from robotics_control.f06_ros import CarryNavigator, new_arm, wait_until
from robotics_mission.f09_core import LIFT, SIZE, Tasks, sightings
from robotics_mission.f09_ros import read_matrix, say, stationary, stowed
from robotics_mission.f10_core import TOP, slot
from robotics_mission.f11_core import (
    LANE, NORTH, check_position, confirm_lift, delivery_base, legs, match, output,
    pickup_base, steer, valid_site,
)
from robotics_mission.f11_stability import Pause, carry_check, details, place_at, ramp
from sensor_msgs.msg import JointState
from std_msgs.msg import String


R2 = 'robot2'
TOPIC = '/robot2/f11_cubes'


@contextmanager
def arm2(empty=True):
    """Acquire arm control only when the navigator is gone."""
    arm = new_arm(R2)
    try:
        if empty:
            stowed(arm)
        check_position(arm.base_pose()[:2])
        if abs(arm.frame()[0][0][2]-.297) > .035:
            raise RuntimeError('Robot2 is not on the expected deck')
        yield arm
    finally:
        arm.destroy_node()


class Deck(Navigator):
    """Local F11 corridor controller. Keep F04 calibration and F06 slip checks."""

    def __init__(self, payload):
        """Own wheel commands exclusively."""
        super().__init__(R2)
        self.payload = payload
        self.cancelled = False
        self.joints = {}
        self.objects = {}
        self.joint_time = self.vision_time = self.last_payload_log = -math.inf
        self.create_subscription(JointState, 'motor_states', self.on_motor_state, 1)
        self.create_subscription(String, 'f05_objects', self.on_cube_state, 1)

    on_motor_state = CarryNavigator.on_motor_state
    on_cube_state = CarryNavigator.on_cube_state

    def tick(self):
        """Commands are issued only from travel."""

    def on_cancel(self, msg):
        """Stop on cancellation or external competing requests."""
        self.cancelled = True
        self.stop()

    on_manual = on_cancel
    on_goal = on_cancel

    def travel(self, target):
        """Check feedback and deck limits before each command."""
        stable = None
        deadline = time.monotonic()+120
        tick = 0.
        previous = np.zeros(4)
        sent = time.monotonic()-.07
        pause = Pause()
        say('F11 DRIVE', 'loaded' if self.payload else 'empty', target)
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.04)
            now = time.monotonic()
            if now < tick:
                continue
            tick = now+.07
            if (self.cancelled or self.count_publishers('/robot2/wheel_velocity_cmd') != 1
                    or self.count_publishers('/robot2/joint_position_cmd')):
                raise RuntimeError('Cancelled or competing robot2 controller')
            pose = self.pose()
            if abs(self.gps[2]-.297) > .035 or now-self.joint_time > .55:
                raise RuntimeError('Unsafe deck elevation or stale arm')
            if self.payload:
                obs, extra = carry_check(self, now)
                ref = self.payload['loaded_grip']
                travel = obs.shift[0]-ref.loaded.shift[0]
                if now-self.last_payload_log >= 1. or (extra and not pause.approved):
                    details('F11 CARRY VERIFIED', ref, obs)
                    self.last_payload_log = now
                if pause.hold(extra, now, self.joint_time, self.vision_time, travel):
                    self.stop()
                    previous = np.zeros(4)
                    sent = now
                    stable = None
                    continue
            elif not all(abs(self.joints[f'arm{i}']) < .07 for i in range(1, 6)):
                raise RuntimeError('Robot2 arm not stowed')
            twist, arrived = steer(pose, target, self.payload is not None)
            if self.payload:
                twist = twist.copy()
                twist[:2] *= min(1., .034/max(np.linalg.norm(twist[:2]), 1e-10))
            wheels = wheel_command(self.matrix, twist, limit=1.5)
            if self.payload:
                wheels = ramp(previous, wheels, now-sent)
                previous = wheels.copy()
                sent = now
                arrived = arrived and np.max(np.abs(wheels)) < 1e-7
            self.send(wheels)
            stable = (stable or now) if arrived else None
            if stable and now-stable >= .45:
                say('F11 ARRIVED', np.round(pose, 5))
                return
        raise RuntimeError(f'Robot2 timeout to {target}')


def drive(points, payload=None):
    """Stop motors even if sensing, grip or planning fails."""
    nav = Deck(payload)
    try:
        nav.wait_ready()
        if nav.calibration['wheel_order'] != nav.inventory['wheel_order']:
            raise RuntimeError('Wheel order differs from robot2 calibration')
        wait_until(nav, lambda: nav.joints and (not payload or payload['uid'] in nav.objects)
                   and nav.count_publishers('/robot2/wheel_velocity_cmd') == 1
                   and not nav.count_publishers('/robot2/joint_position_cmd'),
                   'Waiting for robot2 feedback and exclusive wheel control')
        for point in points:
            nav.travel(point)
    finally:
        try:
            if rclpy.ok():
                for _ in range(3):
                    nav.stop()
                    time.sleep(.08)
        finally:
            nav.destroy_node()


def observe(arm, jobs, outbound=False):
    """Require three successive camera frames per ID and matching HSV color."""
    queue = []
    sub = arm.create_subscription(String, TOPIC, lambda m: queue.append(m.data), 1)
    last = -math.inf
    runs = {}
    deadline = time.monotonic()+10
    previous = None
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            arm.spin()
            arm.exclusive()
            if not queue:
                continue
            data = json.loads(queue.pop())
            queue.clear()
            stamp = data['stamp']
            if stamp <= last:
                continue
            if stamp-last > .65:
                runs.clear()
            last = stamp
            if arm.count_publishers(TOPIC) != 1:
                raise RuntimeError('Expected one robot2 color driver')
            seen = sightings(data['objects'], arm.frame()[0])
            labels = sorted((uid, c) for uid, (c, p) in seen.items())
            if previous != labels:
                say('F11 VISION', [(u, c, np.round(p, 4)) for u, (c, p) in seen.items()])
                previous = labels
            for job in jobs:
                i = job['index']
                if outbound:
                    uid = job['uid']
                    item = seen.get(uid)
                    hit = ((uid, item[1]) if item and item[0] == job['cube']
                           and valid_site(item[1], output(i)) else None)
                else:
                    hit = match(seen, i, job['cube'], job.get('uid'))
                if hit is None:
                    runs.pop(i, None)
                    continue
                uid, point = hit
                old = runs.get(i, [])
                if old and (old[-1][0] != uid or np.linalg.norm(old[-1][1]-point) > .008):
                    old = []
                runs[i] = (old+[hit])[-3:]
            if all(len(runs.get(j['index'], [])) == 3 for j in jobs):
                ids = [runs[j['index']][-1][0] for j in jobs]
                if len(set(ids)) != len(jobs):
                    raise RuntimeError('Duplicate ID in deck inventory')
                return {j['index']: runs[j['index']][-1] for j in jobs}
        raise RuntimeError(f'Robot2 camera did not confirm required slots. Seen={previous}')
    finally:
        arm.destroy_subscription(sub)


def preflight(arm):
    """Verify nominal top-down pickup and transfer stations with the live robot2 URDF."""
    pose = arm.base_pose()
    if np.linalg.norm(pose[:2]) > .05 or abs(wrap(pose[2])) > .05:
        raise RuntimeError('Reset the F11 world or check robot2 yaw calibration')
    z = TOP+.03-arm.frame()[0][0][2]
    for i in range(1, 5):
        src = slot(i)
        base = pickup_base(i, src)
        point = np.r_[rotation(NORTH).T @ (src[:2]-base), z]
        axis = [0., -1., 0.]
        down = point+[0, 0, .02165]
        above = down+[0, 0, LIFT]
        q = arm.model.solve(above, axis, arm.angles())
        arm.model.waypoints(above, down, axis, q)
        radius = arm.envelope(q, arm.model.open, point, SIZE)
        if radius > .48:
            raise RuntimeError(f'Excessive carry envelope {radius}')
        path = legs(base, delivery_base(i, point))
        say('F11 IK OK', i, 'base', base, 'reach', np.round(point, 4), 'route', path)
    arm.refresh()
    say('PASS F11 PLAN 4/4')


def pickup(job, approach_only):
    """Re-identify the slot at close range and use the validated F06 camera/IK grip."""
    with arm2() as arm:
        observe(arm, [job])
        uid = job['uid']
        p = arm.observe(uid)
        if not .38 <= p[0] <= .44 or abs(p[1]) > .16:
            raise RuntimeError(f'Approach error {p}')
        plan = arm.plan(uid, None, SIZE, LIFT)
        for other, (point, rot) in arm.objects.items():
            if other != uid and np.linalg.norm(point-p) < .24:
                validate_pick_path(arm.model, arm.angles(), plan[3]+plan[4], point, rot, SIZE)
        if approach_only:
            say('PASS F11 APPROACH', job['cube'], uid)
            return None
        payload = arm.pick(uid, SIZE, LIFT)
        s = fresh(arm, uid)
        validate_loaded(arm.model, s.q, s.f, s.center, s.rotation,
                        SIZE, payload['loaded_grip'], uid)
        confirm_lift(job, payload, s.world)
        say('F11 LIFT VERIFIED', uid, np.round(s.world, 4))
        return payload


def release(job, payload):
    """Set down, stow safely, then verify the same released cube on the right."""
    i, uid = job['index'], job['uid']
    target = output(i)
    with arm2(False) as arm:
        if payload['uid'] != uid:
            raise RuntimeError('Delivery ID mismatch')
        place_at(arm, payload, target)
        s = fresh(arm, uid)
        if np.max(abs(s.f-arm.model.open)) > .002:
            raise RuntimeError('Fingers still closed')
        count = max(1, math.ceil(np.max(abs(s.q))/.12))
        path = list(np.linspace(s.q, np.zeros(5), count+1)[1:])
        for p, rot in arm.objects.values():
            if np.linalg.norm(p-s.center) < .24:
                validate_pick_path(arm.model, s.q, path, p, rot, SIZE)
        if any(support_clearance(arm.model, q, s.f, s.frame, TOP) < .003 for q in path):
            raise RuntimeError('Arm return path too close to platform')
        arm.follow('F11 STOW', path)
        stowed(arm)
        observe(arm, [job], outbound=True)
        for _ in range(4):
            s = fresh(arm, uid)
            if not valid_site(s.world, target) or not upright(s.world_rotation, 6.):
                raise RuntimeError(f'Cube not settled on deck {s.world}')
        say('F11 TRANSFER VERIFIED', i, job['cube'], uid, np.round(s.world, 4))
        return s.world.tolist()


def execute(mode):
    """Run one independent deck test. Robot1 reads the matrix but stays parked."""
    say('F11 STABILITY V2: frozen grip, paired recheck, loaded wheel ramp')
    if mode == 'calibrate':
        if config_path(R2).exists():
            raise RuntimeError('Existing robot2 calibration preserved')
        node = Telemetry(R2, 'calibration')
        try:
            calibrate(node)
        finally:
            node.destroy_node()
        return
    with stationary() as arm:
        tasks = Tasks(read_matrix(arm)['colors'])
    jobs = [dict(pair) for pair in tasks.plan['pairs']]
    say('F11 ORDER', jobs)
    with arm2() as arm:
        preflight(arm)
    if mode == 'plan':
        return
    drive([(0., 0.), (0., LANE), (-.70, LANE), (-.70, .56)])
    with arm2() as arm:
        inventory = observe(arm, jobs)
    for job in jobs:
        uid, point = inventory[job['index']]
        job.update(uid=uid, goal=pickup_base(job['index'], point))
        say('F11 MATCH', job['index'], job['cube'], uid, np.round(point, 4))
    say('PASS F11 SCAN 4/4')
    if mode == 'scan':
        return
    status = rclpy.create_node('f11_transfer', namespace='/robot2')
    try:
        pub = status.create_publisher(String, 'f11/status', 10)
        previous = (-.70, .56)
        for job in jobs:
            uid, i = job['uid'], job['index']
            if uid in tasks.done or i != len(tasks.done)+1:
                raise RuntimeError('Invalid transfer order')
            drive(legs(previous, job['goal']))
            payload = pickup(job, mode == 'approach')
            if mode == 'approach':
                return
            previous = delivery_base(i, payload['relative'])
            drive(legs(job['goal'], previous), payload)
            world = release(job, payload)
            tasks.done.append(uid)
            pub.publish(String(data=json.dumps(dict(
                phase='TRANSFERRED', uid=uid, index=i, cube=job['cube'],
                zone=job['zone'], world=world))))
            if mode == 'first':
                say('PASS F11 FIRST', uid)
                return
        drive(legs(previous, (.64, .56)))
        with arm2() as arm:
            observe(arm, jobs, outbound=True)
        say('PASS F11 TRANSFER 4/4', tasks.done)
    finally:
        status.destroy_node()
