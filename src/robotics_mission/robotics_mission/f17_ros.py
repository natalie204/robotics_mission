"""One ordered two-cube trip from the pickup row to the transfer platform."""
from contextlib import contextmanager
import json
import time

import numpy as np
import rclpy
from robotics_control.f04_math import wheel_command, wrap
from robotics_control.f04_ros import SensorUnavailable
from robotics_control.f05_auto_ros import AutomaticArm
from robotics_control.f06_alignment import fresh, settled
from robotics_control.f06_ros import wait_until
from robotics_mission import f09_ros as row
from robotics_mission import f10_core as dock
from robotics_mission import f10_ros as deck
from robotics_mission import f11_stability as grip
from robotics_mission import f16_core as kin
from robotics_mission import f16_ros as tray
from robotics_mission import f17_core as pair
from robotics_mission.f09_core import AISLE, ROUTE, Tasks, YAW
from robotics_mission.f09_ros import say
from std_msgs.msg import String


TRAY = '/robot1/f17_tray'
WHEELS = '/robot1/wheel_velocity_cmd'
JOINTS = '/robot1/joint_position_cmd'


class Monitor:
    """Follow a single unbroken tray interval across ROS ownership changes."""

    def __init__(self, node, expected):
        self.node = node
        self.expected = expected
        self.record = None
        self.last = -np.inf
        node.create_subscription(String, TRAY, self.receive, 1)

    def receive(self, msg):
        data = json.loads(msg.data)
        if self.expected is not None:
            pair.check(data, self.expected)
        if self.record and data['t'] <= self.record['t']:
            raise RuntimeError('Tray clock did not advance')
        self.record = data
        self.last = time.monotonic()

    def verify(self):
        if time.monotonic()-self.last > .55 or self.node.count_publishers(TRAY) != 1:
            raise RuntimeError('Missing, stale or competing F17 tray feedback')
        if self.expected is not None:
            pair.check(self.record, self.expected)
        return self.record


def update_scene(node, msg, driving=False):
    """Use only the current frame and report background disagreements once per ID."""
    protected = set()
    if node.watch.expected is not None:
        protected.add(node.watch.expected[0])
    if driving:
        if node.payload is not None:
            protected.add(node.payload['uid'])
    elif node.focus is not None:
        protected.add(node.focus)
    node.objects = {}
    node.vision_time = -np.inf
    objects, excluded = pair.camera_frame(json.loads(msg.data), protected, driving)
    node.objects = objects
    node.vision_time = time.monotonic()
    if not hasattr(node, 'reported_background'):
        node.reported_background = set()
    for uid, info in excluded.items():
        if uid not in node.reported_background:
            say('F17 BACKGROUND CONFLICT', info, 'protected', sorted(protected))
            node.reported_background.add(uid)


class Arm(tray.TrayArm):
    """Use F16 joint convergence on the F10 deck strokes."""

    def on_objects(self, msg):
        """Keep unrelated background conflicts out of the pickup feedback loop."""
        update_scene(self, msg)

    def follow(self, label, positions):
        for q in positions:
            self.move_q(q)

    def grip(self, action):
        if action != 'open':
            raise ValueError('Only a verified setdown may use this method')
        self.motion(self.opened)


@contextmanager
def station(expected=None, stowed=True, focus=None):
    """Acquire arm control only when the base controller has gone away."""
    arm = Arm('robot1')
    try:
        arm.focus = focus
        arm.watch = Monitor(arm, expected)
        arm.initialize()
        wait_until(arm, lambda: arm.watch.record and not arm.count_publishers(WHEELS),
                   'Waiting for tray or wheel shutdown')
        arm.exclusive()
        AutomaticArm.model_ready(arm)
        arm.refresh()
        if stowed:
            row.stowed(arm)
        arm.watch.verify()
        yield arm
    finally:
        arm.destroy_node()


def at(arm, goal):
    p = arm.base_pose()
    if (not np.isfinite(p).all() or np.linalg.norm(np.array(p[:2])-goal) > .012
            or abs(wrap(p[2]-YAW)) > .022):
        raise RuntimeError(f'F17 station mismatch pose={p} goal={goal}')


def guard_with_cargo(model, floor):
    g = kin.Guard(model, floor)
    g.fixed.append(('first cube', kin.box(kin.CENTER, kin.I3, [.078]*3)))
    return g


def second_path(model, q, center, rot):
    axis = kin.jaw_axis(rot)
    off = tray.grasp_offset(model, q, kin.SIZE, rot, margin=.008)
    if abs(off-kin.OFFSET) > .002:
        raise RuntimeError('Unexpected front contact depth')
    route = kin.plan(model, q, center, kin.CENTER, axis, True, off, rot)
    g = guard_with_cargo(model, center[2]-.03)
    low = g.stroke(q, route.approach+route.descent, center, rot, None)
    g.stroke(low, route.lift, None, rot, np.r_[0., 0., off], np.full(2, .0155))
    return route, g, axis, off


def pickup(arm, job, expected=None):
    """Verify the physical source against the frozen inventory before closure."""
    uid = job['uid']
    arm.pocket(expected[0] if expected else None)
    label = row.sample(arm, job=job)
    s = settled(arm, uid)
    at(arm, job['goal'])
    if label != job['cube'] or np.linalg.norm(s.world-job['xyz']) > .024:
        raise RuntimeError('F17 pickup station or color changed')
    if expected:
        path, guard, axis, off = second_path(arm.model, s.q, s.center, s.rotation)
    else:
        path, guard, axis, off = tray.motion_plan(arm, s, True)
    last, ref = tray.acquire(arm, uid, s, path, guard, axis, off, True)
    rise = pair.confirm_pick(job, label, uid, s.world, last.world)
    say('F17 PICK VERIFIED', job['index'], label, uid, 'rise_mm', round(1000*rise, 2))
    if expected:
        return payload(arm, uid, last, ref)
    tray.transfer(arm, uid, last, ref, path, guard, axis, True, s.world)
    row.stowed(arm)
    return pair.token(arm.watch.verify(), uid)


def payload(arm, uid, last, ref):
    p = dict(uid=uid, size=kin.SIZE, model=arm.model, q=last.q.copy(), loaded_grip=ref)
    grip.stationary_check(arm, p)
    arm.watch.verify()
    return p


class Dual(deck.Transport):
    """Keep the original F11 grip reference while also checking the tray."""

    def __init__(self, expected, load):
        super().__init__(load)
        self.watch = Monitor(self, expected)
        self.pause = grip.Pause()
        self.ride = pair.Ride(expected, load['uid']) if load else None

    def on_cube_state(self, msg):
        update_scene(self, msg, driving=True)

    def monitor(self, now, pose):
        data = self.watch.verify()
        if self.payload is None:
            q = np.array([self.joints.get(f'arm{i}', np.nan) for i in range(1, 6)])
            if now-self.joint_time > .5 or not np.isfinite(q).all() or max(abs(q)) > .07:
                raise RuntimeError('Unverified stowed arm during tray travel')
            return False
        obs, extra = grip.carry_check(self, now)
        travel = obs.shift[0]-self.payload['loaded_grip'].loaded.shift[0]
        if self.pause.hold(extra, now, self.joint_time, self.vision_time, travel):
            return True
        if pose is not None:
            self.ride.observe(data, self.payload['uid'], self.vision_time, pose[:2])
        return False

    def ownership(self):
        """Never recover from cancellation or a competing controller."""
        if (self.cancelled or self.count_publishers(WHEELS) != 1
                or self.count_publishers(JOINTS)):
            self.stop()
            raise RuntimeError('F17 cancelled or competing commands')

    def recover(self, goal, deadline):
        """Keep zero wheel output while rebuilding trust in localization."""
        start = time.monotonic()
        gate = pair.Recovery(start, self.payload is not None)
        last_stop = last_report = -np.inf
        diag = 'no feedback'
        while rclpy.ok() and time.monotonic() < min(start+4., deadline):
            rclpy.spin_once(self, timeout_sec=.025)
            self.ownership()
            now = time.monotonic()
            if now-last_stop >= .06:
                self.stop()
                last_stop = now
            issue, diag = pair.localization(now, self.gps_time, self.imu_time)
            stamps = [self.gps_time, self.imu_time, self.joint_time, self.watch.last]
            # The persistent tray monitor also checks the ID and epoch on every callback.
            if self.count_publishers(TRAY) != 1:
                raise RuntimeError('F17 tray publisher lost or duplicated during stop')
            if self.payload is not None:
                stamps.append(self.vision_time)
                # Retain F11's missing-cube, contact, slip and timing checks.
                cargo_ok = not self.monitor(now, None)
            else:
                cargo_ok = now-self.joint_time <= .5 and now-self.watch.last <= .55
                if cargo_ok:
                    self.monitor(now, None)
            pose = None
            if not issue and cargo_ok:
                try:
                    pose = self.pose()
                except SensorUnavailable:
                    issue = 'GPS/IMU expired'
            if now >= min(start+4., deadline):
                break
            if gate.observe(now, stamps, pose is not None):
                # Revalidate heading and the entire remaining segment before restart.
                dock.steer(pose, goal)
                say('F17 LOCALIZATION RECOVERED 3/3', diag, 'pose', np.round(pose, 5))
                return
            if now-last_report >= 1.:
                say('F17 LOCALIZATION WAIT', issue or 'sampling', diag,
                    'fresh', gate.good, 'joint_ms', round(1000*(now-self.joint_time), 1),
                    'tray_ms', round(1000*(now-self.watch.last), 1))
                last_report = now
        raise RuntimeError(f'F17 localization timeout goal={goal} {diag}')

    def leg(self, goal):
        stable = None
        start = time.monotonic()
        last = start-.07
        wheels = np.zeros(4)
        interruptions = 0
        say('F17 DRIVE', 'dual' if self.ride else 'tray', goal)
        while rclpy.ok() and time.monotonic()-start < 165:
            rclpy.spin_once(self, timeout_sec=.03)
            self.ownership()
            now = time.monotonic()
            issue, diag = pair.localization(now, self.gps_time, self.imu_time)
            if not issue:
                if now-last < .06:
                    continue
                try:
                    pose = self.pose()
                except SensorUnavailable:
                    issue = 'GPS/IMU expired'
            if issue:
                self.stop()
                stable = None
                wheels[:] = 0.
                interruptions += 1
                say('F17 LOCALIZATION HOLD', issue, diag, 'goal', goal, 'attempt', interruptions)
                if interruptions > 3:
                    raise RuntimeError('F17 repeated localization interruptions '+diag)
                self.recover(goal, start+165)
                last = time.monotonic()
                continue
            dt, last = now-last, now
            if self.monitor(now, pose):
                self.stop()
                wheels[:] = 0.
                stable = None
                continue
            twist, arrived = dock.steer(pose, goal)
            wheels = grip.ramp(wheels, wheel_command(self.matrix, twist, limit=1.45), dt)
            self.send(wheels)
            stable = (stable or now) if arrived and max(abs(wheels)) < .001 else None
            if stable and now-stable >= .5:
                say('F17 ARRIVED', np.round(pose, 5))
                return pose[:2]
        raise RuntimeError(f'F17 travel timeout to {goal}')


def go(expected, points, load=None):
    nav = Dual(expected, load)
    try:
        nav.wait_ready()
        if nav.calibration['wheel_order'] != nav.inventory['wheel_order']:
            raise RuntimeError('F04 wheel calibration mismatch')
        wait_until(nav, lambda: nav.joints and nav.watch.record and
                   (not load or load['uid'] in nav.objects) and
                   nav.count_publishers(WHEELS) == 1 and not nav.count_publishers(JOINTS),
                   'F17 missing cargo or wheel ownership')
        for goal in points:
            xy = nav.leg(goal)
        if nav.ride:
            distance = nav.ride.finish(xy)
            say('F17 DUAL TRIP VERIFIED', expected[0], load['uid'],
                'net_m', round(distance, 3), 'samples', nav.ride.frames)
    finally:
        try:
            if rclpy.ok():
                for _ in range(3):
                    nav.stop()
                    time.sleep(.08)
        finally:
            nav.destroy_node()


def extract(arm, uid):
    """Leave the rails with F16 V2 and stop the swing at the front hover."""
    arm.pocket(uid)
    s = settled(arm, uid)
    tray.validate_release(s, kin.CENTER, True, True)
    axis = kin.jaw_axis(s.rotation)
    offset = tray.grasp_offset(arm.model, s.q, kin.SIZE, s.rotation, margin=.008)
    front = np.array([.420, 0., .03-s.frame[0][2]])
    path = kin.plan(arm.model, s.q, front, s.center, axis, False, offset, s.rotation)
    guard = kin.Guard(arm.model, front[2]-.03)
    guard.validate(s.q, path, s.center, front, s.rotation, np.r_[0., 0., offset],
                   unloading=True)
    arm.refresh()
    arm.watch.verify()
    arm.watch.expected = None
    s, ref = tray.acquire(arm, uid, s, path, guard, axis, offset, False)
    for q in path.swing:
        s = tray.check_load(arm, uid, s, ref)
        if max(abs(s.q-q)) > .24:
            raise RuntimeError('F17 extraction branch changed')
        guard.stroke(s.q, [q], None, s.rotation, arm.model.fk(s.q)[0]-s.center, s.f)
        arm.move_q(q)
        s = fresh(arm, uid)
    arm.pocket(None)
    return payload(arm, uid, s, ref)


def check_deck(model, q, f, center, rot, frame, index):
    """Include the occupied tray in deck clearance before executing placement."""
    held, retreat = dock.plan(model, q, f, center, rot, frame, dock.slot(index))
    guard = (guard_with_cargo(model, -frame[0][2]) if index == 2
             else kin.Guard(model, -frame[0][2]))
    pos, basis = dock.tool(model, q)
    off = basis.T@(center-pos)
    orient = basis.T@rot
    for target in held:
        pos, basis = dock.tool(model, target)
        guard.pose(target, f, kin.box(pos+basis@off, basis@orient, kin.DIMS), True)
    placed = kin.box(pos+basis@off, basis@orient, kin.DIMS)
    for target in retreat:
        guard.pose(target, model.open, placed, False)

    return held, retreat


def deck_sample(arm, load, pause):
    """Stop advancing the arm during an F11 differential-jaw recheck."""
    uid, ref = load['uid'], load['loaded_grip']
    while True:
        s = fresh(arm, uid)
        arm.watch.verify()
        obs, extra = grip.checked(arm.model, s.q, s.f, s.center, s.rotation,
                                  kin.SIZE, ref, uid)
        travel = float(obs.shift[0]-ref.loaded.shift[0])
        if extra and pause.since is None and not pause.approved:
            slip = float(np.linalg.norm(obs.relative-ref.loaded.relative))
            say('F17 DECK RECHECK', uid, 'travel_mm', round(1000*travel, 4),
                'relative_mm', round(1000*slip, 4), 'gap_mm', round(1000*obs.gap, 4))
        if not pause.hold(extra, time.monotonic(), arm.last, arm.vision_time, travel):
            return s


def place(arm, job, load):
    """Execute the checked F10 deck path with F11 validation at every waypoint."""
    uid, i = job['uid'], job['index']
    if uid != load['uid'] or i not in (1, 2):
        raise RuntimeError('F17 unexpected deck payload or slot')
    pause = grip.Pause()
    target = dock.slot(i)
    s = deck_sample(arm, load, pause)
    if np.max(abs(s.q-load['q'])) > .035:
        raise RuntimeError('F17 arm posture changed before setdown')
    deck.clear_slot(arm, uid, s.frame, target)
    origin = s.frame[0].copy()
    held, retreat = check_deck(arm.model, s.q, s.f, s.center, s.rotation, s.frame, i)
    say('F17 DECK PLAN', i, uid, target, 'steps', len(held), len(retreat))
    arm.refresh()
    s = deck_sample(arm, load, pause)
    deck.clear_slot(arm, uid, s.frame, target)
    for k, q in enumerate(held):
        if np.linalg.norm(s.frame[0]-origin) > .009 or np.max(abs(q-s.q)) > .10:
            raise RuntimeError('F17 base moved or arm tracking lost at deck')
        arm.follow('F17 PLACE', [q])
        s = deck_sample(arm, load, pause)
        if k % 10 == 0:
            say('F17 IN HAND', uid, k, s.world.round(5))
    for _ in range(3):
        s = deck_sample(arm, load, pause)
        if np.linalg.norm(s.frame[0]-origin) > .009:
            raise RuntimeError('F17 base moved before deck release')
        deck.clear_slot(arm, uid, s.frame, target)
        dock.verify(i, uid, load['uid'], s.world, s.world_rotation)
    say('F17 RELEASE VERIFIED LOCATION', i, uid, s.world.round(5))
    arm.grip('open')
    arm.refresh()
    if arm.finger_gap() < kin.SIZE+.005:
        raise RuntimeError('F17 gripper did not open')
    arm.follow('F17 WITHDRAW AND STOW', retreat)
    row.stowed(arm)
    start = time.monotonic()
    count = 0
    while time.monotonic()-start < 1.5 or count < 5:
        s = fresh(arm, uid)
        arm.watch.verify()
        dock.verify(i, uid, load['uid'], s.world, s.world_rotation, released=True)
        count += 1
    say('F17 PLACED', i, job['cube'], uid, 'world', s.world.round(5))
    return s.world.tolist()


def execute(mode):
    """Each test starts in a fresh six-case-compatible F09 world."""
    say('F17 VISION V2', 'per-ID validation, limit_mm=3')
    say('F17 NAV V3', 'GPS/IMU hold and recovery')
    say('F17 STAGE V4', 'F11 grip checks at deck')
    run(mode)
    say('PASS F17', mode.upper())


def run(mode):
    with station() as arm:
        arm.pocket(None)
        info = row.read_matrix(arm)
        tasks = Tasks(info['colors'])
        say('F17 ORDER', tasks.plan['pairs'])
        if mode == 'plan':
            front = np.array([.42, 0., -.067])
            path, _, _, off = second_path(arm.model, arm.angles(), front, kin.I3)
            q = path.lift[-1]
            for i in (1, 2):
                frame = deck.transform([dock.slot(i)[0], dock.DOCK, .097], [0., 0., 0.], YAW)
                check_deck(arm.model, q, np.full(2, .0155),
                           arm.model.fk(q)[0]-[0., 0., off], kin.I3, frame, i)
            return
    row.drive(*ROUTE)
    tasks.bind(row.scan())
    between, dual, redock = pair.routes(tasks)
    a, b = tasks.jobs[:2]
    say('F17 PAIR ORDER', [(j['uid'], j['cube'], j['zone']) for j in (a, b)])
    if mode == 'scan':
        return
    row.drive((a['goal'][0], AISLE), a['goal'])
    with station(focus=a['uid']) as arm:
        expected = pickup(arm, a)
        say('F17 FIRST IN TRAY', expected)
    if mode == 'load':
        return
    go(expected, between)
    with station(expected, focus=b['uid']) as arm:
        load = pickup(arm, b, expected)
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
        say('F17 PAIR VERIFIED', expected[0], load['uid'])
    if mode == 'pair':
        return
    go(expected, dual, load)
    with station(expected, stowed=False, focus=b['uid']) as arm:
        at(arm, dual[-1])
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
        if mode == 'transport':
            return
        if mode != 'stage':
            raise ValueError('Unexpected F17 mode')
        place(arm, b, load)
        arm.pocket(a['uid'])
        arm.watch.verify()
    go(expected, redock)
    with station(expected, focus=a['uid']) as arm:
        at(arm, redock[-1])
        load = extract(arm, a['uid'])
        place(arm, a, load)
        arm.pocket(None)
        for job in (a, b):
            uid = job['uid']
            s = settled(arm, uid)
            dock.verify(job['index'], uid, uid, s.world, s.world_rotation, released=True)
            say('F17 SLOT VERIFIED', job['index'], uid, job['cube'], job['zone'])
    row.drive((redock[-1][0], AISLE))
