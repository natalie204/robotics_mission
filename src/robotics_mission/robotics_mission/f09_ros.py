"""F09 matrix, stationary cube survey, approach, verified lift and return."""
from contextlib import contextmanager
import json
import math
import time

import numpy as np
import rclpy
from rclpy.qos import qos_profile_sensor_data
from robotics_control.f04_math import wheel_command, wrap
from robotics_control.f04_ros import Navigator, config_path
from robotics_control.f05_grasp_geometry import validate_pick_path
from robotics_control.f06_alignment import fresh, support_clearance
from robotics_control.f06_loaded_grip import validate_loaded
from robotics_control.f06_ros import new_arm, wait_until
from robotics_mission.f09_core import (
    AISLE, Catalog, LIFT, READ, ROUTE, SIZE, Tasks, YAW, command, obstacles, sightings,
    validate_stations,
)
from robotics_perception.f07_colors import decode_image
from robotics_perception.f08_matrix import Stable, observe
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String


ROBOT = 'robot1'


def say(*args):
    """Flush each trace immediately for WSL logs."""
    print(*args, flush=True)


@contextmanager
def stationary():
    """F06 acquires exclusive joint control only after wheel commands stop."""
    arm = new_arm(ROBOT)
    try:
        stowed(arm)
        yield arm
    finally:
        arm.destroy_node()


def stowed(arm):
    """Require the upright travel pose, including after release."""
    arm.refresh()
    q = arm.angles()
    fingers = arm.current(arm.fingers)
    f = np.array([fingers[n] for n in arm.fingers])
    if np.max(np.abs(q)) > .07 or arm.envelope(q, f) > .341:
        raise RuntimeError('Arm not upright or outside travel envelope')


def read_matrix(arm):
    """Freeze the first stable F08 reading at its calibrated pose."""
    gate = Stable()
    result = []

    def receive(msg):
        p = arm.base_pose()
        if math.dist(p[:2], READ) > .025 or abs(wrap(p[2]-YAW)) > .025:
            raise RuntimeError('Reset the F09 world to the F08 camera pose')
        pixels = decode_image(msg.data, msg.width, msg.height, msg.step, msg.encoding)
        colors = [item['color'] for item in observe(pixels)]
        stamp = msg.header.stamp
        plan = gate.update(stamp.sec*1000000000+stamp.nanosec, colors)
        if gate.good in (1, 5):
            say('MATRIX', colors, 'stable', gate.good)
        if plan:
            plan['stamp'] = [stamp.sec, stamp.nanosec]
            result.append(plan)

    topic = '/robot1/camera/image_raw'
    arm.create_subscription(Image, topic, receive, qos_profile_sensor_data)
    wait_until(arm, lambda: bool(result), 'No stable 8-tile matrix at spawn', timeout=30)
    if arm.count_publishers(topic) != 1:
        raise RuntimeError('Require exactly one robot1 camera')
    return result[0]


class AisleNavigator(Navigator):
    """F04 localization and wheel allocation with a stowed-only F09 aisle guard."""

    def __init__(self):
        """Do not accept external manual/goal commands during this mission."""
        super().__init__(ROBOT)
        self.last_arm = -math.inf
        self.create_subscription(JointState, 'motor_states', self.on_joints, 1)
        self.cancelled = False

    def tick(self):
        """Navigation runs synchronously in travel, without the F04 goal timer."""

    def on_cancel(self, msg):
        """Latch the normal F04 cancel request during an empty-base leg."""
        self.cancelled = True
        self.stop()

    def on_goal(self, msg):
        """Block on competing navigation requests."""
        self.on_cancel(msg)

    def on_manual(self, msg):
        """Block on competing manual requests."""
        self.on_cancel(msg)

    def on_joints(self, msg):
        """Only allow motion when all five measured joints remain stowed."""
        values = dict(zip(msg.name, msg.position))
        joints = np.array([values.get(f'arm{i}', math.nan) for i in range(1, 6)])
        if not np.isfinite(joints).all() or np.max(np.abs(joints)) > .07:
            self.cancelled = True
        self.last_arm = time.monotonic()

    def travel(self, target):
        """Track one straight leg with telemetry, clearance and time limits."""
        start = self.pose()
        say('EMPTY DRIVE', np.round(start, 3), '->', np.round(target, 3))
        command(start, target)
        deadline = time.monotonic()+125
        stable = lost = None
        trace_at = 0.
        next_send = time.monotonic()
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.04)
            now = time.monotonic()
            if self.cancelled or self.count_publishers('/robot1/wheel_velocity_cmd') != 1 or (
                    self.count_publishers('/robot1/joint_position_cmd') != 0):
                raise RuntimeError('Motion cancelled, competing controller or arm not stowed')
            if now < next_send:
                continue
            next_send = now+.07
            if (now-min(self.last_arm, self.imu_time, self.gps_time) > .42 or
                    abs(self.gps_time-self.imu_time) > .23):
                self.stop()
                stable = None
                lost = lost or now
                if now-lost > 2:
                    raise RuntimeError('Stale GPS, IMU or arm telemetry')
                continue
            lost = None
            pose = self.pose()
            if tuple(target) in ROUTE[1:3] and now >= trace_at:
                say('WEST LANE', 'pose=', np.round(pose, 6),
                    'target=', target, 'error_x_mm=', round((pose[0]-target[0])*1000, 2))
                trace_at = now+1.
            twist, reached = command(pose, target)
            self.send(wheel_command(self.matrix, twist, limit=1.65))
            stable = (stable or now) if reached else None
            if stable and now-stable >= .45:
                say('ARRIVED', np.round(pose, 4))
                return
        raise RuntimeError('Navigation timeout')


def drive(*targets):
    """Hold the arm stowed and issue a stop before returning control."""
    nav = AisleNavigator()
    try:
        nav.wait_ready()
        wait_until(nav, lambda: time.monotonic()-nav.last_arm < .5 and
                   not nav.count_publishers('/robot1/joint_position_cmd'),
                   'Arm feedback missing or competing arm client')
        if nav.inventory['wheel_order'] != nav.calibration['wheel_order']:
            raise RuntimeError('Wrong F04 wheel order')
        for target in targets:
            nav.travel(target)
    finally:
        if rclpy.ok():
            for _ in range(3):
                nav.stop()
                time.sleep(.08)
        nav.destroy_node()


def sample(arm, catalog=None, job=None):
    """Observe several new frames while the base is stationary."""
    slot = []

    def receive(msg):
        slot[:] = [json.loads(msg.data)]

    topic = '/robot1/f09_cubes'
    sub = arm.create_subscription(String, topic, receive, 1)
    last, consecutive, frames = -math.inf, 0, 0
    deadline = time.monotonic()+9
    try:
        while rclpy.ok() and time.monotonic() < deadline:
            arm.spin()
            arm.exclusive()
            if not slot:
                continue
            data = slot.pop()
            stamp = data['stamp']
            if stamp <= last:
                continue
            if stamp-last > 1:
                consecutive = 0
            last = stamp
            frames += 1
            if arm.count_publishers(topic) != 1:
                raise RuntimeError('Need one F09 cube sensor publisher')
            found = sightings(data['objects'], arm.frame()[0])
            if frames == 1:
                say('CAMERA CUBES', [(i, c, p.round(3).tolist()) for i, (c, p) in found.items()])
            if job is None:
                catalog.update(stamp, found)
                if len(catalog.found) == 4 or frames >= 9:
                    return
            else:
                match = found.get(job['uid'])
                if match is None:
                    consecutive = 0
                    continue
                label, xyz = match
                if label != job['cube'] or np.linalg.norm(xyz-job['xyz']) > .024:
                    raise RuntimeError(f'Cube moved or color changed: {label}, {xyz}')
                consecutive += 1
                if consecutive == 3:
                    say('RECONFIRMED', label, job['uid'], xyz.round(4))
                    return label
        raise RuntimeError('No confirmed F09 cube observations. Check driver and camera view.')
    finally:
        arm.destroy_subscription(sub)


def scan():
    """Use more than one viewpoint if cubes overlap in either image."""
    catalog = Catalog()
    for x in (-2.25, -2.83, -1.67):
        if x != -2.25:
            say('PHASE EXTRA SCAN VIEW', x, AISLE)
            drive((x, AISLE))
        with stationary() as arm:
            catalog.history.clear()
            sample(arm, catalog=catalog)
        say('INVENTORY', [(k, v[0], v[1].round(3).tolist()) for k, v in catalog.found.items()])
        if len(catalog.found) == 4:
            break
    return catalog.found


def stow_after_release(arm, uid, initial):
    """Validate a measured reverse approach before driving to another cube."""
    state = fresh(arm, uid)
    count = max(1, math.ceil(np.max(np.abs(initial-state.q))/.15))
    path = list(np.linspace(state.q, initial, count+1)[1:])
    if np.max(np.abs(state.f-arm.model.open)) > .002:
        raise RuntimeError('Gripper not open after release')
    validate_pick_path(arm.model, state.q, path, state.center, state.rotation, SIZE)
    for q in path:
        if support_clearance(arm.model, q, state.f, state.frame, 0.) < .003:
            raise RuntimeError('Unsafe return path')
    arm.follow('STOW AFTER RELEASE', path)
    stowed(arm)


def pickup(arm, tasks, job, approach_only):
    """Require color, UID and location before lift. Recheck UID, grip and height after."""
    initial = arm.angles()
    uid = job['uid']
    label = sample(arm, job=job)
    p = arm.observe(uid)
    if np.linalg.norm(p[:2]-[.42, 0.]) > .024:
        raise RuntimeError(f'Outside F06 reach window {p}')
    if approach_only:
        arm.plan(uid, None, SIZE, LIFT)
        say('PASS F09 APPROACH', label, uid)
        return
    payload = arm.pick(uid, SIZE, LIFT)
    state = fresh(arm, uid)
    validate_loaded(arm.model, state.q, state.f, state.center, state.rotation,
                    SIZE, payload['loaded_grip'], uid)
    before = payload['pickup_world'].copy()
    rise = tasks.verify_lift(payload['uid'], label, before, state.world)
    say('ORDERED LIFT VERIFIED', job['index'], label, 'id', uid, 'rise_mm', round(1000*rise, 2))
    arm.place_at(payload, before.copy())
    returned = arm.verify_world(uid, before, tolerance=.025)
    stow_after_release(arm, uid, initial)
    returned_color = sample(arm, job=job)
    tasks.complete(uid, returned_color, before, state.world, returned)
    say('TASK VERIFIED', job['index'], label, '->', job['zone'], 'returned to source')


def execute(mode):
    """Run the ordered pickup lab without crossing the platform or sending robot2 goals."""
    if not config_path(ROBOT).is_file():
        raise RuntimeError('Missing config/f04_robot1.json. Use your F04 calibration.')
    status = rclpy.create_node('f09_mission', namespace='/robot1')
    plan_pub = status.create_publisher(String, 'color_sequence', 1)
    events = status.create_publisher(String, 'f09/status', 5)

    def event(phase, **details):
        events.publish(String(data=json.dumps(dict(phase=phase, **details))))

    try:
        with stationary() as arm:
            plan = read_matrix(arm)
            tasks = Tasks(plan['colors'])
            if status.count_publishers('/robot1/color_sequence') != 1:
                raise RuntimeError('Stop other matrix readers')
            plan_pub.publish(String(data=json.dumps(plan)))
            event('PLANNED', pairs=tasks.plan['pairs'])
            say('F09 PLAN', tasks.plan['pairs'])
        if mode == 'plan':
            say('PASS F09 PLAN')
            return
        say('F09 ROUTE V2', 'bounds/obstacles', obstacles())
        say('PHASE TRAVEL TO SCAN', ROUTE)
        drive(*ROUTE)
        say('PHASE INVENTORY')
        found = scan()
        tasks.bind(found)
        for job in tasks.jobs:
            say('BOUND', job['index'], job['cube'], job['uid'], 'cube_xyz',
                job['xyz'].round(6), 'nominal_station', job['goal'].round(6))
        if mode in ('scan', 'routes'):
            say('PASS F09 SCAN: 4 IDs, 4 colors, no pickup commanded')
        if mode == 'scan':
            return
        say('PHASE STATION CHECK')
        validate_stations(tasks.jobs)
        for job in tasks.jobs:
            say('STATION OK', job['uid'], job['cube'], job['goal'].round(6))
        if mode == 'routes':
            say('PASS F09 ROUTES: 4/4, no approach commanded')
            return
        for job in tasks.jobs:
            event('APPROACH', index=job['index'], uid=job['uid'], color=job['cube'])
            drive((job['goal'][0], AISLE), job['goal'])
            with stationary() as arm:
                pickup(arm, tasks, job, mode == 'approach')
            if mode == 'approach':
                return
            event('VERIFIED', index=job['index'], uid=job['uid'], zone=job['zone'])
            drive((job['goal'][0], AISLE))
            if mode == 'first':
                say('PASS F09 FIRST', tasks.done)
                return
        if len(set(tasks.done)) != 4:
            raise RuntimeError('Incomplete task ledger')
        event('COMPLETE', ids=tasks.done)
        say('PASS F09 ORDERED 4/4', tasks.plan['pickup_order'], 'IDs', tasks.done)
    finally:
        status.destroy_node()
