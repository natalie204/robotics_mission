"""One physical, ordered, dual-cube crossing by robot2 on the platform."""
from contextlib import contextmanager
import json
import time
import uuid

import numpy as np
import rclpy
from robotics_control.f04_math import wheel_command, wrap
from robotics_control.f04_ros import SensorUnavailable
from robotics_control.f05_auto_ros import AutomaticArm
from robotics_control.f06_alignment import fresh, settled, upright
from robotics_control.f06_math import to_base
from robotics_control.f06_ros import wait_until
from robotics_mission import f09_ros as row
from robotics_mission import f11_core as deck
from robotics_mission import f11_ros as two
from robotics_mission import f11_stability as grip
from robotics_mission import f16_core as kin
from robotics_mission import f16_ros as tray
from robotics_mission import f17_core as pair
from robotics_mission import f17_ros as one
from robotics_mission import f18_core as core
from robotics_mission.f09_core import AISLE, ROUTE, Tasks
from robotics_mission.f09_ros import say
from robotics_mission.f10_core import slot
from std_msgs.msg import String


TRAY = '/robot2/f18_tray'
WHEELS = '/robot2/wheel_velocity_cmd'
JOINTS = '/robot2/joint_position_cmd'


class Bus:
    """One ROS node per robot. Advance only after the peer receives this run's frame."""

    def __init__(self):
        self.run = uuid.uuid4().hex
        self.seq = 0
        self.nodes, self.pub, self.queue = {}, {}, {1: [], 2: []}
        for i in (1, 2):
            node = rclpy.create_node('f18_exchange', namespace=f'/robot{i}')
            self.nodes[i] = node
            self.pub[i] = node.create_publisher(String, 'f18/pair', 10)
            node.create_subscription(String, f'/robot{3-i}/f18/pair',
                                     lambda msg, i=i: self.queue[i].append(msg.data), 10)

    def send(self, sender, phase, **fields):
        self.seq += 1
        target = 3-sender
        node = self.nodes[target]
        topic = f'/robot{sender}/f18/pair'
        body = dict(run=self.run, seq=self.seq, sender=sender, phase=phase, **fields)
        packet = json.dumps(body, allow_nan=False)
        start = time.monotonic()
        sent = -np.inf
        while rclpy.ok() and time.monotonic()-start < 10.:
            count = node.count_publishers(topic)
            if count > 1:
                raise RuntimeError('F18 competing handoff publisher')
            if count == 1 and self.pub[sender].get_subscription_count() > 0:
                if time.monotonic()-sent >= .4:
                    self.pub[sender].publish(String(data=packet))
                    sent = time.monotonic()
            rclpy.spin_once(node, timeout_sec=.05)
            while self.queue[target]:
                raw = self.queue[target].pop(0)
                data = json.loads(raw)
                if data.get('run') != self.run or data.get('seq', -1) < self.seq:
                    continue
                if raw != packet or node.count_publishers(topic) != 1:
                    raise RuntimeError('Unexpected F18 handoff frame')
                say('F18 RX', target, phase, self.seq)
                return data
        raise RuntimeError('F18 ROS handoff timeout '+phase)

    def close(self):
        for node in self.nodes.values():
            node.destroy_node()


def at(arm, xy, heading=deck.NORTH):
    p = arm.base_pose()
    deck.check_position(p[:2])
    if (not np.isfinite(p).all() or np.linalg.norm(np.asarray(p[:2])-xy) > .012
            or abs(wrap(p[2]-heading)) > .022 or abs(arm.frame()[0][0][2]-.297) > .035):
        raise RuntimeError(f'F18 dock error actual={p} expected={xy}')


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
            raise RuntimeError('Missing, stale or competing F18 tray feedback')
        if self.expected is not None:
            pair.check(self.record, self.expected)
        return self.record


@contextmanager
def station(expected=None, stowed=True, focus=None):
    """Acquire arm control only when the base controller has gone away."""
    arm = one.Arm('robot2')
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


class Dual(two.Deck):
    """Use robot2 telemetry with F18 paired monitoring and bounded recovery."""

    def __init__(self, expected, load):
        super().__init__(load)
        self.watch = Monitor(self, expected)
        self.pause = grip.Pause()
        self.ride = core.Crossing(expected, load['uid']) if load else None

    def on_cube_state(self, msg):
        one.update_scene(self, msg, driving=True)

    def pose(self):
        p = super().pose()
        if abs(self.gps[2]-.297) > .035:
            raise RuntimeError('F18 base elevation changed')
        deck.check_position(p[:2])
        return p

    monitor = one.Dual.monitor

    def ownership(self):
        """Never recover from cancellation or a competing controller."""
        if (self.cancelled or self.count_publishers(WHEELS) != 1
                or self.count_publishers(JOINTS)):
            self.stop()
            raise RuntimeError('F18 cancelled or competing commands')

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
                raise RuntimeError('F18 tray publisher lost or duplicated during stop')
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
                deck.steer(pose, goal, True)
                say('F18 LOCALIZATION RECOVERED 3/3', diag, 'pose', np.round(pose, 5))
                return
            if now-last_report >= 1.:
                say('F18 LOCALIZATION WAIT', issue or 'sampling', diag,
                    'fresh', gate.good, 'joint_ms', round(1000*(now-self.joint_time), 1),
                    'tray_ms', round(1000*(now-self.watch.last), 1))
                last_report = now
        raise RuntimeError(f'F18 localization timeout goal={goal} {diag}')

    def leg(self, goal, docking=False):
        if docking and (self.payload is not None or self.ride is not None):
            raise RuntimeError('F18 short correction requires a stowed arm')
        report = -np.inf
        stable = None
        start = time.monotonic()
        last = start-.07
        wheels = np.zeros(4)
        interruptions = 0
        say('F18 DRIVE', 'dual' if self.ride else 'tray', goal)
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
                say('F18 LOCALIZATION HOLD', issue, diag, 'goal', goal, 'attempt', interruptions)
                if interruptions > 3:
                    raise RuntimeError('F18 repeated localization interruptions '+diag)
                self.recover(goal, start+165)
                last = time.monotonic()
                continue
            dt, last = now-last, now
            if self.monitor(now, pose):
                self.stop()
                wheels[:] = 0.
                stable = None
                continue
            twist, arrived = core.drive_step(pose, goal, docking)
            if pose[0] < -.78 and (now-report >= .8 or arrived and stable is None):
                say('F18 EDGE', 'pose', np.round(pose, 5), 'goal', goal,
                    'margin_mm', round(1000*(deck.BASE_LIMIT-abs(pose[0])), 3))
                report = now
            wheels = grip.ramp(wheels, wheel_command(self.matrix, twist, limit=1.35), dt)
            self.send(wheels)
            stable = (stable or now) if arrived and max(abs(wheels)) < .001 else None
            if stable and now-stable >= .5:
                say('F18 ARRIVED', np.round(pose, 5))
                return pose[:2]
        raise RuntimeError(f'F18 travel timeout to {goal}')


def go(expected, points, load=None, *, docks=None):
    nav = Dual(expected, load)
    try:
        nav.wait_ready()
        if nav.calibration['wheel_order'] != nav.inventory['wheel_order']:
            raise RuntimeError('F04 wheel calibration mismatch')
        wait_until(nav, lambda: nav.joints and nav.watch.record and
                   (not load or load['uid'] in nav.objects) and
                   nav.count_publishers(WHEELS) == 1 and not nav.count_publishers(JOINTS),
                   'F18 missing cargo or wheel ownership')
        docking = False
        if docks is not None:
            if load is not None or points is not None:
                raise RuntimeError('F18 invalid tray adjustment request')
            pose = nav.pose()
            nav.ownership()
            nav.monitor(time.monotonic(), pose)
            points, docking = core.adjacent(pose, *docks)
            say('F18 REPOSITION', 'SHORT' if docking else 'LANE',
                'from', np.round(pose, 5), 'path', points)
        for goal in points:
            xy = nav.leg(goal, docking)
        if nav.ride:
            distance = nav.ride.finish(xy)
            say('F18 DUAL CROSSING VERIFIED', expected[0], load['uid'],
                'net_m', round(distance, 3), 'samples', nav.ride.frames)
    finally:
        try:
            if rclpy.ok():
                for _ in range(3):
                    nav.stop()
                    time.sleep(.08)
        finally:
            nav.destroy_node()


def design(model, q, center, rot, adjacent):
    axis = kin.jaw_axis(rot)
    offset = tray.grasp_offset(model, q, kin.SIZE, rot, margin=.008)
    path = core.first_path(model, q, center, axis, offset)
    guard = kin.Guard(model, center[2]-.03)
    core.neighbor(guard, *adjacent)
    guard.validate(q, path, center, kin.CENTER, rot, np.r_[0., 0., offset])
    return path, guard, axis, offset


def exit_plan(model, q, front, pocket, rot, adjacent):
    axis = kin.jaw_axis(rot)
    offset = tray.grasp_offset(model, q, kin.SIZE, rot, margin=.008)
    path = kin.plan(model, q, front, pocket, axis, False, offset, rot)
    guard = kin.Guard(model, front[2]-.03)
    core.neighbor(guard, *adjacent)
    guard.validate(q, path, pocket, front, rot, np.r_[0., 0., offset], unloading=True)
    return path, guard, axis, offset


def preflight(arm):
    """Check all four arm strokes without commanding the robot."""
    at(arm, (0., 0.), 0.)
    arm.pocket(None)
    q = arm.angles()
    a, b = np.array([.397, .121, -.067]), np.array([.417, 0., -.067])
    r = kin.I3
    design(arm.model, q, a, r, (a-[0., .13, 0.], r))
    path, guard, _, offset = one.second_path(arm.model, q, b, r)
    guard.stroke(path.lift[-1], path.lift[-2::-1]+[path.descent[-1]], None, r,
                 np.r_[0., 0., offset], np.full(2, .0155))
    exit_plan(arm.model, q, b, kin.CENTER, r, (b-[0., .12, 0.], r))
    say('F18 IK VERIFIED', 'outer pickup, tray, second pickup, unloading')


def check_site(s, target):
    if not deck.valid_site(s.world, target) or not upright(s.world_rotation, 5.):
        raise RuntimeError(f'F18 cube outside slot actual={s.world} target={target}')


def released_sample(arm, uid, origin, phase, overhead=False):
    """Measure live relative support and print both frames when stability is lost."""
    window = core.TrayWindow()
    start = time.monotonic()
    report = -np.inf
    first = None
    status = 'no fresh observations'
    while time.monotonic()-start < 7.:
        try:
            s = fresh(arm, uid, timeout=2.)
        except RuntimeError as err:
            raise RuntimeError(f'F18 {phase} uid={uid} {status} {err}') from err
        now = time.monotonic()
        if first is None:
            first = s
        deck.check_position(s.frame[0][:2])
        drift = np.linalg.norm(s.frame[0]-origin)
        if drift > .009 or abs(wrap(arm.base_pose()[2]-deck.NORTH)) > .022:
            raise RuntimeError(f'F18 base moved at release uid={uid} drift_mm={1000*drift:.3f}')
        ok, bottom, tilt, reach = core.tray_pose(s.center, s.rotation, s.f, arm.model.open)
        stamps = [arm.last, arm.vision_time]
        if overhead:
            data = arm.watch.verify()
            if data['uid'] != uid:
                raise RuntimeError(f'F18 overhead lost uid={uid} data={data}')
            stamps.append(data['t'])
        ready = window.add(s, now, stamps, ok)
        status = (f'uid={uid} base_mm={np.round(s.center*1000, 3).tolist()} '
                  f'bottom_mm={bottom*1000:.3f} tilt_deg={tilt:.3f} '
                  f'extent_mm={reach*1000:.3f} '
                  f'local_delta_mm={1000*np.linalg.norm(s.center-first.center):.3f} '
                  f'world_delta_mm={1000*np.linalg.norm(s.world-first.world):.3f} '
                  f'base_drift_mm={1000*drift:.3f} stable={window.n}')
        if now-report >= .75 or ready:
            say('F18 TRAY', phase, status)
            report = now
        # While the open fingertips still flank the cube, require a safe pose
        # for a vertical withdrawal. Full stability is required after clearance.
        if ok and ((not overhead and window.n >= 3) or ready):
            tray.validate_release(s, kin.CENTER, True, True)
            return s
    raise RuntimeError(f'F18 {phase} tray settle timeout {status}')


def finish_tray(arm, uid, origin, guard, hover, axis):
    """Separate vertically, then prove a stable load after stowing the arm."""
    arm.motion(arm.opened)
    say('F18 OPEN CONFIRMED', uid)
    s = released_sample(arm, uid, origin, 'BEFORE_WITHDRAW')
    model = arm.model
    # Withdraw vertically from the measured release pose without replaying
    # lateral corrections made while lowering the held cube.
    tcp = model.fk(s.q)[0]
    height = model.fk(hover)[0][2]
    if not .027 < height-tcp[2] < .060:
        raise RuntimeError(f'F18 unexpected withdrawal height {height-tcp[2]}')
    top = np.r_[tcp[:2], height]
    back = kin.ik_path(model, s.q, kin.line(tcp, top, .009), axis)
    for q in back:
        p = model.fk(s.q)[0]
        goal = model.fk(q)[0]
        if goal[2] <= p[2] or np.linalg.norm(goal[:2]-p[:2]) > .004:
            raise RuntimeError(f'F18 unsafe withdrawal step {goal-p}')
        guard.pose(s.q, s.f, kin.box(s.center, s.rotation, kin.DIMS), False)
        guard.stroke(s.q, [q], s.center, s.rotation, None)
        arm.move_q(q)
        s = fresh(arm, uid)
        tray.validate_release(s, kin.CENTER, True, True)
        if (max(abs(s.f-model.open)) > .0015
                or np.linalg.norm(s.frame[0]-origin) > .009):
            raise RuntimeError('F18 finger or base motion during withdrawal')
    say('F18 TRAY CLEARANCE VERIFIED', uid)
    retreat = kin.interpolate(s.q, np.zeros(5), .12)
    guard.stroke(s.q, retreat, s.center, s.rotation, None)
    arm.follow('F18 STOW', retreat)
    row.stowed(arm)
    arm.pocket(uid)
    proof = pair.token(arm.watch.verify(), uid)
    arm.watch.expected = proof
    s = released_sample(arm, uid, origin, 'AFTER_STOW', overhead=True)
    if max(abs(s.q)) > .018:
        raise RuntimeError('F18 arm did not stow')
    arm.watch.verify()
    say('F18 LOAD VERIFIED', uid, 'epoch', proof[1])
    return proof


def load_first(arm, uid, s, ref, route, guard, axis):
    """Follow F16's checked swing with a bottom-aware release above the pocket."""
    model = arm.model
    origin = s.frame[0].copy()
    say('SWING', uid, len(route.swing))
    for k, q in enumerate(route.swing):
        s = tray.check_load(arm, uid, s, ref)
        if max(abs(s.q-q)) > .24:
            raise RuntimeError('Swing branch changed')
        guard.stroke(s.q, [q], None, s.rotation, model.fk(s.q)[0]-s.center, s.f)
        arm.move_q(q)
        s = fresh(arm, uid)
        if k % 8 == 0:
            say('CARRY', k+1, 'cube', s.center.round(5))
    say('LOWER', uid)
    hover = s.q.copy()
    down = []
    for k in range(26):
        s = tray.check_load(arm, uid, s, ref)
        target = kin.CENTER
        tcp = model.fk(s.q)[0]
        height = float(abs(s.rotation[2]) @ (kin.DIMS/2))
        delta = target-s.center+[0., 0., height-.030+.0008]
        if np.linalg.norm(delta[:2]) > .010 or delta[2] > .004:
            raise RuntimeError(f'Unsafe setdown correction {delta}')
        if np.linalg.norm(delta) <= .00065:
            break
        goal = tcp+delta*min(1., .009/max(np.linalg.norm(delta), 1e-8))
        q = kin.solve(model, goal, axis, s.q)
        if max(abs(q-s.q)) > .20:
            raise RuntimeError('Lowering branch changed')
        guard.stroke(s.q, [q], None, s.rotation, tcp-s.center, s.f)
        arm.move_q(q)
        down.append(q)
        s = fresh(arm, uid)
    else:
        raise RuntimeError('Setdown did not converge')
    if not down:
        raise RuntimeError('No controlled setdown')
    for _ in range(3):
        s = tray.check_load(arm, uid, fresh(arm, uid), ref)
        target = kin.CENTER
        tray.validate_release(s, target, True)
        bottom = s.center[2]-float(abs(s.rotation[2]) @ (kin.DIMS/2))-.008
        if not -.0003 <= bottom <= .0016 or np.linalg.norm(s.frame[0]-origin) > .009:
            raise RuntimeError(f'F18 unsafe release bottom_mm={1000*bottom:.3f} or base drift')
    say('F18 RELEASE VERIFIED TARGET', uid, 'error_mm', ((s.center-target)*1000).round(2))
    return finish_tray(arm, uid, origin, guard, hover, axis)


def take(arm, job, other, expected=None):
    """Take a fresh color and ID reading at the actual pickup station."""
    uid = job['uid']
    arm.pocket(expected[0] if expected else None)
    two.observe(arm, [job] if expected else [job, other])
    if not expected:
        adj = settled(arm, other['uid'])
        check_site(adj, slot(2))
    s = settled(arm, uid)
    at(arm, job['goal'])
    check_site(s, slot(job['index']))
    if expected is None:
        path, guard, axis, offset = design(
            arm.model, s.q, s.center, s.rotation, (to_base(adj.world, s.frame), adj.rotation))
    else:
        path, guard, axis, offset = one.second_path(arm.model, s.q, s.center, s.rotation)
    say('F18 GRASP PLAN', job['index'], uid, 'base_m', s.center.round(5))
    last, ref = tray.acquire(arm, uid, s, path, guard, axis, offset, True)
    rise = pair.confirm_pick(job, job['cube'], uid, s.world, last.world)
    say('F18 PICK VERIFIED', job['index'], uid, 'rise_mm', round(1000*rise, 2))
    if expected is not None:
        return one.payload(arm, uid, last, ref)
    proof = load_first(arm, uid, last, ref, path, guard, axis)
    row.stowed(arm)
    check_site(settled(arm, other['uid']), slot(2))
    pair.check(arm.watch.verify(), proof)
    return proof


def clear(arm, uid, frame, target):
    one.deck.clear_slot(arm, uid, frame, target)


def put_second(arm, job, load, expected):
    """Lower the held cube on the deck while the first remains inside its tray."""
    uid = job['uid']
    if job['index'] != 2 or uid != load['uid'] or expected[0] == uid:
        raise RuntimeError('Wrong second load')
    pause = grip.Pause()
    target = deck.output(2)
    s = one.deck_sample(arm, load, pause)
    clear(arm, uid, s.frame, target)
    guard = one.guard_with_cargo(arm.model, deck.TOP-s.frame[0][2])
    hover = s.q.copy()
    down = []
    _, direction, sep = arm.model.fk(s.q)
    axis = np.r_[sep[:2], 0.]
    axis /= np.linalg.norm(axis)
    if direction[2] > -.999 or np.max(abs(s.q-load['q'])) > .035:
        raise RuntimeError('F18 loaded posture changed')
    for _ in range(26):
        at(arm, core.destination(2))
        tcp = arm.model.fk(s.q)[0]
        delta = to_base(target, s.frame)-s.center+[0., 0., .0015]
        if np.linalg.norm(delta[:2]) > .021 or delta[2] > .004:
            raise RuntimeError(f'F18 unsafe setdown correction {delta}')
        if np.linalg.norm(delta) <= .00125:
            break
        goal = tcp+delta*min(1., .009/max(np.linalg.norm(delta), 1e-8))
        q = kin.solve(arm.model, goal, axis, s.q)
        if max(abs(q-s.q)) > .20:
            raise RuntimeError('F18 discontinuous setdown')
        guard.stroke(s.q, [q], None, s.rotation, tcp-s.center, s.f)
        arm.move_q(q)
        down.append(q)
        s = one.deck_sample(arm, load, pause)
    else:
        raise RuntimeError('F18 descent timeout')
    if not down:
        raise RuntimeError('F18 no controlled descent')
    for _ in range(3):
        s = one.deck_sample(arm, load, pause)
        clear(arm, uid, s.frame, target)
        tray.validate_release(s, to_base(target, s.frame), False)
    say('F18 RELEASE VERIFIED', uid, s.world.round(5))
    arm.motion(arm.opened)
    s = settled(arm, uid)
    check_site(s, target)
    if max(abs(s.f-arm.model.open)) > .0015:
        raise RuntimeError('Gripper did not open')
    back = list(reversed([hover]+down[:-1]))+kin.interpolate(hover, np.zeros(5), .12)
    guard.stroke(s.q, back, s.center, s.rotation, None)
    arm.follow('F18 STOW', back)
    row.stowed(arm)
    arm.pocket(expected[0])
    arm.watch.verify()
    two.observe(arm, [job], outbound=True)
    check_site(settled(arm, uid), target)
    say('F18 PLACED', 2, uid)


def put_first(arm, a, b):
    """Clear the rails with F16 V2. Protect the second output throughout the swing."""
    uid = a['uid']
    arm.pocket(uid)
    adj = settled(arm, b['uid'])
    check_site(adj, deck.output(2))
    s = settled(arm, uid)
    tray.validate_release(s, kin.CENTER, True, True)
    at(arm, core.destination(1))
    target = deck.output(1)
    clear(arm, uid, s.frame, target)
    path, guard, axis, off = exit_plan(
        arm.model, s.q, to_base(target, s.frame), s.center, s.rotation,
        (to_base(adj.world, s.frame), adj.rotation))
    arm.refresh()
    arm.pocket(uid)
    arm.watch.verify()
    arm.watch.expected = None
    last, ref = tray.acquire(arm, uid, s, path, guard, axis, off, False)
    tray.transfer(arm, uid, last, ref, path, guard, axis, False, target)
    arm.pocket(None)
    row.stowed(arm)
    say('F18 PLACED', 1, uid)


def stage_one(tasks):
    """Use F17 V4 on the original floor cubes and preserve both Webots IDs."""
    row.drive(*ROUTE)
    tasks.bind(row.scan())
    between, dual, redock = pair.routes(tasks)
    a, b = tasks.jobs[:2]
    row.drive((a['goal'][0], AISLE), a['goal'])
    with one.station(focus=a['uid']) as arm:
        expected = one.pickup(arm, a)
    one.go(expected, between)
    with one.station(expected, focus=b['uid']) as arm:
        load = one.pickup(arm, b, expected)
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
    one.go(expected, dual, load)
    with one.station(expected, stowed=False, focus=b['uid']) as arm:
        one.at(arm, dual[-1])
        arm.pocket(a['uid'])
        one.place(arm, b, load)
        arm.pocket(a['uid'])
        arm.watch.verify()
    one.go(expected, redock)
    with one.station(expected, focus=a['uid']) as arm:
        one.at(arm, redock[-1])
        load = one.extract(arm, a['uid'])
        one.place(arm, a, load)
        arm.pocket(None)
        for job in (a, b):
            check_site(settled(arm, job['uid']), slot(job['index']))
    row.drive((redock[-1][0], AISLE))
    say('F18 ROBOT1 CLEAR', a['uid'], b['uid'])
    return [a['uid'], b['uid']]


def run(mode, bus):
    """Accept an ordered two-cube manifest and prove the joint crossing."""
    with one.station() as arm:
        colors = row.read_matrix(arm)['colors']
    with station() as arm:
        preflight(arm)
    if mode == 'plan':
        return
    ids = stage_one(Tasks(colors)) if mode == 'integrated' else []
    packet = bus.send(1, 'PAIR_READY', colors=colors, ids=ids)
    if mode == 'integrated':
        jobs = core.orders(packet['colors'], packet['ids'])
    else:
        jobs = [dict(p) for p in Tasks(packet['colors']).plan['pairs'][:2]]
    two.drive([(0., 0.), (0., deck.LANE), (-.70, deck.LANE), (-.70, .56)])
    with station() as arm:
        seen = two.observe(arm, jobs)
    observed = [seen[1][0], seen[2][0]]
    if ids and observed != ids:
        raise RuntimeError('Robot2 IDs differ from robot1')
    a, b = jobs = core.orders(packet['colors'], observed)
    for job in jobs:
        i = job['index']
        job.update(xyz=seen[i][1], goal=core.station(i, seen[i][1]))
        say('F18 INPUT', i, job['uid'], job['cube'], 'zone', job['zone'], job['goal'])
    bus.send(2, 'PAIR_IDENTIFIED', ids=observed)
    if mode == 'scan':
        return
    two.drive(core.route((-.70, .56), a['goal']))
    with station(focus=a['uid']) as arm:
        expected = take(arm, a, b)
    say('F18 FIRST IN TRAY', expected)
    if mode == 'load':
        return
    go(expected, None, docks=(a['goal'], b['goal']))
    with station(expected, focus=b['uid']) as arm:
        load = take(arm, b, a, expected)
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
    say('F18 PAIR VERIFIED', observed)
    if mode == 'pair':
        return
    go(expected, core.departure(b['goal'], core.destination(2)), load)
    with station(expected, stowed=False, focus=b['uid']) as arm:
        at(arm, core.destination(2))
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
        if mode == 'transport':
            return
        if mode not in ('stage', 'integrated'):
            raise RuntimeError('Unexpected F18 mode')
        put_second(arm, b, load, expected)
    go(expected, core.route(core.destination(2), core.destination(1)))
    with station(expected, focus=a['uid']) as arm:
        at(arm, core.destination(1))
        put_first(arm, a, b)
        two.observe(arm, jobs, outbound=True)
        for job in jobs:
            s = settled(arm, job['uid'])
            check_site(s, deck.output(job['index']))
            say('F18 OUTPUT VERIFIED', job['index'], job['uid'], job['cube'],
                job['zone'], s.world.round(5))
    two.drive([(core.destination(1)[0], deck.LANE)])
    bus.send(2, 'PAIR_TRANSFERRED', ids=observed)
    bus.send(1, 'ACK', ids=observed)


def execute(mode):
    say('F18 TRAY V2', 'local release and independent overhead confirmation')
    say('F18 ROUTE V3', 'adjacent docking and inset departure')
    bus = Bus()
    try:
        run(mode, bus)
        say('PASS F18', mode.upper())
    finally:
        bus.close()
