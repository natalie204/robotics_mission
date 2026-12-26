"""F19 robot1 retrieves the two robot2 outputs without resetting the integrated world."""
import math
import time

import numpy as np
import rclpy
from robotics_control.f04_math import wheel_command, wrap
from robotics_control.f04_ros import SensorUnavailable
from robotics_control.f06_alignment import check_drift, fresh, settled
from robotics_control.f06_grip import verified_contact
from robotics_control.f06_loaded_grip import (
    probe_and_reference, verify_loaded_hold, verify_loaded_lift_step,
)
from robotics_control.f06_ros import wait_until
from robotics_mission import f09_ros as row
from robotics_mission import f10_ros as one
from robotics_mission import f11_core as deck
from robotics_mission import f11_stability as grip
from robotics_mission import f13_ros as pickup
from robotics_mission import f14_ros as travel
from robotics_mission import f16_core as kin
from robotics_mission import f16_ros as tray
from robotics_mission import f17_core as pair
from robotics_mission import f17_ros as first
from robotics_mission import f18_core as core
from robotics_mission import f18_ros as platform
from robotics_mission import f19_core as right
from robotics_mission.f09_core import AISLE, SIZE, YAW
from robotics_mission.f09_ros import say
from robotics_mission.f10_core import DOCK, TOP, slot
from robotics_mission.f13_contact import close_verified
from robotics_mission.f13_core import (
    approach, check_site, empty_check, horizontal, withdrawal,
)
from robotics_mission.f17_ros import JOINTS, TRAY, WHEELS


class Exchange(platform.Bus):
    """Capture only data confirmed by the other ROS peer in this same launch."""

    def __init__(self):
        super().__init__()
        self.plan = None
        self.done = False
        self.index = 0

    def send(self, sender, phase, **fields):
        sequence = [(1, 'PAIR_READY'), (2, 'PAIR_IDENTIFIED'),
                    (2, 'PAIR_TRANSFERRED'), (1, 'ACK')]
        if self.index >= 4 or sequence[self.index] != (sender, phase):
            raise RuntimeError('Unexpected F19 message order')
        packet = super().send(sender, phase, **fields)
        if self.index == 0:
            self.plan = right.jobs(packet['colors'], packet['ids'])
        if packet['ids'] != [j['uid'] for j in self.plan]:
            raise RuntimeError('F19 handoff identities changed')
        self.index += 1
        self.done = self.index == 4
        return packet


def handoff():
    bus = Exchange()
    try:
        platform.run('integrated', bus)
        if not bus.done:
            raise RuntimeError('F19 incomplete ROS handoff')
        say('F19 LIVE HANDOFF VERIFIED', bus.plan)
        return bus.plan
    finally:
        bus.close()


class Dual(first.Dual):
    """F19 cargo, ownership and recovery with a right-side F14 steering law."""

    def __init__(self, expected, load):
        super().__init__(expected, load)
        self.ride = right.Journey(expected, load['uid']) if load else None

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
                raise RuntimeError('F19 tray publisher lost or duplicated during stop')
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
                right.steer(pose, goal)
                say('F19 LOCALIZATION RECOVERED 3/3', diag, 'pose', np.round(pose, 5))
                return
            if now-last_report >= 1.:
                say('F19 LOCALIZATION WAIT', issue or 'sampling', diag,
                    'fresh', gate.good, 'joint_ms', round(1000*(now-self.joint_time), 1),
                    'tray_ms', round(1000*(now-self.watch.last), 1))
                last_report = now
        raise RuntimeError(f'F19 localization timeout goal={goal} {diag}')

    def leg(self, goal):
        stable = None
        origin = None
        start = time.monotonic()
        last = start-.07
        wheels = np.zeros(4)
        interruptions = 0
        say('F19 DRIVE', 'dual' if self.ride else 'tray', goal)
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
                say('F19 LOCALIZATION HOLD', issue, diag, 'goal', goal, 'attempt', interruptions)
                if interruptions > 3:
                    raise RuntimeError('F19 repeated localization interruptions '+diag)
                self.recover(goal, start+165)
                last = time.monotonic()
                continue
            dt, last = now-last, now
            if self.monitor(now, pose):
                self.stop()
                wheels[:] = 0.
                stable = None
                continue
            if origin is None:
                origin = tuple(pose[:2])
            twist, arrived = right.steer(pose, goal, origin)
            twist[:2] *= min(1., .034/max(1e-10, np.linalg.norm(twist[:2])))
            wheels = grip.ramp(wheels, wheel_command(self.matrix, twist, limit=1.45), dt)
            self.send(wheels)
            stable = (stable or now) if arrived and max(abs(wheels)) < .001 else None
            if stable and now-stable >= .5:
                say('F19 ARRIVED', np.round(pose, 5))
                return pose[:2]
        raise RuntimeError(f'F19 travel timeout to {goal}')


def go(expected, points, load=None):
    nav = Dual(expected, load)
    try:
        nav.wait_ready()
        if nav.calibration['wheel_order'] != nav.inventory['wheel_order']:
            raise RuntimeError('F04 wheel calibration mismatch')
        wait_until(nav, lambda: nav.joints and nav.watch.record and
                   (not load or load['uid'] in nav.objects) and
                   nav.count_publishers(WHEELS) == 1 and not nav.count_publishers(JOINTS),
                   'F19 missing cargo or wheel ownership')
        for goal in points:
            xy = nav.leg(goal)
        if nav.ride:
            distance = nav.ride.finish(xy)
            say('F19 DUAL TRIP VERIFIED', expected[0], load['uid'],
                'net_m', round(distance, 3), 'samples', nav.ride.frames)
    finally:
        try:
            if rclpy.ok():
                for _ in range(3):
                    nav.stop()
                    time.sleep(.08)
        finally:
            nav.destroy_node()


def retrieve(arm, index, uid):
    """Use live measurements and separately verify contact, rise and retention."""
    model = arm.model
    start = settled(arm, uid, TOP, SIZE)
    check_site(index, start.world, start.frame)
    empty_check(start.q, model.gap(start.q, start.f))
    path = approach(model, start.q, start.center, start.rotation, start.frame)
    guard = right.equipment(model, index, start.frame)
    guard.stroke(start.q, path, start.center, start.rotation, None)
    check_drift(start, fresh(arm, uid))
    arm.follow('F13 SIDE APPROACH', path)
    aligned = settled(arm, uid, TOP, SIZE)
    check_drift(start, aligned)
    check_site(index, aligned.world, aligned.frame)
    horizontal(model, aligned.q, aligned.f, aligned.center, aligned.rotation, True)
    say('F13 ALIGNED', uid, 'base', aligned.frame[0], 'cube', aligned.world)

    def monitor(phase, data):
        f, q = data[:2]
        p, rot = arm.objects[uid]
        horizontal(model, q, f, p, rot, phase == 'before')

    evidence = close_verified(arm, uid, SIZE, aligned.center.copy(), guard=monitor)
    before = fresh(arm, uid)
    check_drift(aligned, before)
    horizontal(model, before.q, before.f, before.center, before.rotation, False)
    ascent, fold = withdrawal(model, before.q, before.f, before.center,
                              before.rotation, before.frame)
    right.check_fold(guard, before.q, before.f, before.center, before.rotation, ascent+fold)
    say('F19 FOLD CLEAR', index, uid)
    s = fresh(arm, uid)
    check_drift(before, s)
    horizontal(model, s.q, s.f, s.center, s.rotation, False)
    p, direction, axis = model.fk(s.q)
    d = s.center-p
    delta = np.array([d @ axis, d @ np.cross(direction, axis), d @ direction])
    ok, reason = verified_contact(evidence, s.f, model.gap(s.q, s.f),
                                  SIZE*np.sum(abs(s.rotation.T @ axis)), delta,
                                  np.linalg.norm(s.center-before.center))
    if not ok or np.max(abs(s.q-before.q)) > .012:
        raise RuntimeError('F13 contact changed before lift. '+reason)
    arm.follow('F13 PROBE', ascent[:1])
    last, ref = probe_and_reference(arm, uid, SIZE, s, evidence)
    for q in ascent[1:]:
        arm.follow('F13 LIFT', [q])
        last = verify_loaded_lift_step(arm, uid, SIZE, s, last, ref)
    rise = last.world[2]-s.world[2]
    if not .060 <= rise <= .080 or np.linalg.norm(last.world[:2]-s.world[:2]) > .012:
        raise RuntimeError(f'F13 lift displacement rejected {last.world-s.world}')
    say('F13 LIFT VERIFIED', uid, 'rise_mm', round(1000*rise, 2))
    payload = dict(uid=uid, model=model, loaded_grip=ref, size=SIZE,
                   pickup_world=s.world.copy(), lift=rise)
    for q in fold:
        if np.max(abs(q-last.q)) > .095 or np.linalg.norm(last.frame[0]-s.frame[0]) > .009:
            raise RuntimeError('F13 tracking or base drift during withdrawal')
        arm.follow('F13 FOLD', [q])
        last = one.loaded(arm, payload)
        if last.world[0] <= .08 or last.world[2] < .07:
            raise RuntimeError('F13 unsafe payload position')
    final = verify_loaded_hold(arm, uid, SIZE, last, ref)
    if (arm.envelope(final.q, final.f, final.center, SIZE) > .48 or
            model.fk(final.q)[1][2] > -.995 or
            np.linalg.norm(final.center-[.420, 0., .033]) > .018):
        raise RuntimeError('F13 compact carry pose rejected')
    payload.update(q=final.q.copy(), relative=final.center.copy())
    say('PASS F13 RETRIEVE', index, uid, 'world', final.world, 'verified hold 5s')
    return payload, guard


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
            raise RuntimeError(f'F19 {phase} uid={uid} {status} {err}') from err
        now = time.monotonic()
        if first is None:
            first = s
        if abs(s.frame[0][2]-.097) > .035 or abs(s.frame[0][1]-DOCK) > .016:
            raise RuntimeError('F19 floor dock moved')
        drift = np.linalg.norm(s.frame[0]-origin)
        if drift > .009 or abs(wrap(arm.base_pose()[2]-YAW)) > .022:
            raise RuntimeError(f'F19 base moved at release uid={uid} drift_mm={1000*drift:.3f}')
        ok, bottom, tilt, reach = core.tray_pose(s.center, s.rotation, s.f, arm.model.open)
        stamps = [arm.last, arm.vision_time]
        if overhead:
            data = arm.watch.verify()
            if data['uid'] != uid:
                raise RuntimeError(f'F19 overhead lost uid={uid} data={data}')
            stamps.append(data['t'])
        ready = window.add(s, now, stamps, ok)
        status = (f'uid={uid} base_mm={np.round(s.center*1000, 3).tolist()} '
                  f'bottom_mm={bottom*1000:.3f} tilt_deg={tilt:.3f} '
                  f'extent_mm={reach*1000:.3f} '
                  f'local_delta_mm={1000*np.linalg.norm(s.center-first.center):.3f} '
                  f'world_delta_mm={1000*np.linalg.norm(s.world-first.world):.3f} '
                  f'base_drift_mm={1000*drift:.3f} stable={window.n}')
        if now-report >= .75 or ready:
            say('F19 TRAY', phase, status)
            report = now
        # While the open fingertips still flank the cube, require a safe pose
        # for a vertical withdrawal. Full stability is required after clearance.
        if ok and ((not overhead and window.n >= 3) or ready):
            tray.validate_release(s, kin.CENTER, True, True)
            return s
    raise RuntimeError(f'F19 {phase} tray settle timeout {status}')


def finish_tray(arm, uid, origin, guard, hover, axis):
    """Separate vertically, then prove a stable load after stowing the arm."""
    arm.motion(arm.opened)
    say('F19 OPEN CONFIRMED', uid)
    s = released_sample(arm, uid, origin, 'BEFORE_WITHDRAW')
    model = arm.model
    # Withdraw vertically from the measured release pose without replaying
    # lateral corrections made while lowering the held cube.
    tcp = model.fk(s.q)[0]
    height = model.fk(hover)[0][2]
    if not .027 < height-tcp[2] < .060:
        raise RuntimeError(f'F19 unexpected withdrawal height {height-tcp[2]}')
    top = np.r_[tcp[:2], height]
    back = kin.ik_path(model, s.q, kin.line(tcp, top, .009), axis)
    for q in back:
        p = model.fk(s.q)[0]
        goal = model.fk(q)[0]
        if goal[2] <= p[2] or np.linalg.norm(goal[:2]-p[:2]) > .004:
            raise RuntimeError(f'F19 unsafe withdrawal step {goal-p}')
        guard.pose(s.q, s.f, kin.box(s.center, s.rotation, kin.DIMS), False)
        guard.stroke(s.q, [q], s.center, s.rotation, None)
        arm.move_q(q)
        s = fresh(arm, uid)
        tray.validate_release(s, kin.CENTER, True, True)
        if (max(abs(s.f-model.open)) > .0015
                or np.linalg.norm(s.frame[0]-origin) > .009):
            raise RuntimeError('F19 finger or base motion during withdrawal')
    say('F19 TRAY CLEARANCE VERIFIED', uid)
    retreat = kin.interpolate(s.q, np.zeros(5), .12)
    guard.stroke(s.q, retreat, s.center, s.rotation, None)
    arm.follow('F19 STOW', retreat)
    row.stowed(arm)
    arm.pocket(uid)
    proof = pair.token(arm.watch.verify(), uid)
    arm.watch.expected = proof
    s = released_sample(arm, uid, origin, 'AFTER_STOW', overhead=True)
    if max(abs(s.q)) > .018:
        raise RuntimeError('F19 arm did not stow')
    arm.watch.verify()
    say('F19 LOAD VERIFIED', uid, 'epoch', proof[1])
    return proof


def load_first(arm, uid, s, ref, swing, guard, axis):
    """Follow F16's checked swing with a bottom-aware release above the pocket."""
    model = arm.model
    origin = s.frame[0].copy()
    say('SWING', uid, len(swing))
    for k, q in enumerate(swing):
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
            raise RuntimeError(f'F19 unsafe release bottom_mm={1000*bottom:.3f} or base drift')
    say('F19 RELEASE VERIFIED TARGET', uid, 'error_mm', ((s.center-target)*1000).round(2))
    return finish_tray(arm, uid, origin, guard, hover, axis)


def identify(job, proof):
    index = job['index']
    with first.station(proof, focus=job.get('uid')) as arm:
        arm.pocket(proof[0] if proof else None)
        uid, xyz = pickup.inspect_slot(arm, index, job if 'uid' in job else None)
        right.match(job, uid, xyz, proof[0] if proof else None)
        model = arm.model
        dx = xyz[0]-arm.base_pose()[0]
    if abs(dx) > .004:
        goal = (float(xyz[0]), DOCK)
        if proof:
            go(proof, [goal])
        else:
            travel.empty_drive(model, 'F19 ALIGN', goal)
    with first.station(proof, focus=uid) as arm:
        actual, xyz = pickup.inspect_slot(arm, index, job)
        right.match(job, actual, xyz, proof[0] if proof else None)
        arm.pocket(proof[0] if proof else None)
        check_site(index, xyz, arm.frame()[0])
        empty_check(arm.angles(), arm.finger_gap())
        say('F19 MATCH VERIFIED', index, uid, job['cube'], 'zone', job['zone'], xyz)


def take(job, proof=None):
    uid, index = job['uid'], job['index']
    with first.station(proof, focus=uid) as arm:
        arm.pocket(proof[0] if proof else None)
        actual, xyz = pickup.inspect_slot(arm, index, job)
        right.match(job, actual, xyz, proof[0] if proof else None)
        payload, guard = retrieve(arm, index, uid)
        arm.watch.verify()
        if proof:
            arm.pocket(proof[0])
            grip.stationary_check(arm, payload)
            return payload, tuple(arm.base_pose()[:2])
        last = grip.stationary_check(arm, payload)
        swing, axis = right.transfer_path(guard, last)
        say('F19 TRAY PLAN VERIFIED', uid, 'swing_steps', len(swing))
        last = fresh(arm, uid)
        expected = load_first(arm, uid, last, payload['loaded_grip'], swing, guard, axis)
        row.stowed(arm)
        arm.watch.verify()
        return expected, tuple(arm.base_pose()[:2])


def execute(mode, colors):
    """Fixture modes use the selected tiles. Integrated uses the live F18 exchange."""
    a, b = handoff() if mode == 'integrated' else right.jobs(colors)
    with platform.station() as arm:
        right.parked(arm.frame()[0][0])
        arm.pocket(None)
    with first.station() as arm:
        arm.pocket(None)
        if math.dist(arm.base_pose()[:2], (slot(1)[0], AISLE)) > .035:
            raise RuntimeError('F19 incorrect empty crossing start')
        arm.grip('open')
        arm.refresh()
        empty_check(arm.angles(), arm.finger_gap())
        model = arm.model
    x = float(deck.output(1)[0])
    travel.empty_drive(model, 'F19 EMPTY CROSS', (x, AISLE), (x, DOCK))
    identify(a, None)
    say('F19 CROSS VERIFIED', a['uid'])
    if mode == 'cross':
        return
    proof, start = take(a)
    say('F19 FIRST IN TRAY', proof)
    if mode == 'load':
        return
    go(proof, right.route(start, False))
    identify(b, proof)
    load, start = take(b, proof)
    say('F19 PAIR VERIFIED', a['uid'], b['uid'])
    if mode == 'pair':
        return
    if mode not in ('transport', 'integrated'):
        raise RuntimeError('Unexpected F19 mode')
    go(proof, right.route(start, True), load)
    with first.station(proof, stowed=False, focus=b['uid']) as arm:
        first.at(arm, right.END)
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
        say('F19 BOTH RETAINED', a['uid'], b['uid'], 'base', arm.base_pose())
