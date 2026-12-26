"""Ordered unloading from the live F19 pair, in the same ROS/Webots session."""
import time

from f19_cargo import PairedCargo
import f20_core as core
import numpy as np
import rclpy
from robotics_control.f04_math import wheel_command
from robotics_control.f04_ros import SensorUnavailable
from robotics_control.f06_alignment import fresh, settled
from robotics_control.f06_math import to_base
from robotics_control.f06_ros import wait_until
from robotics_mission import f09_ros as row
from robotics_mission import f11_stability as grip
from robotics_mission import f14_core as floor
from robotics_mission import f16_core as kin
from robotics_mission import f16_ros as tray
from robotics_mission import f17_core as pair
from robotics_mission import f17_ros as first
from robotics_mission import f19_ros as pickup
from robotics_mission.f09_ros import say
from robotics_mission.f13_core import empty_check


class Single:
    """Track one load in the gripper after the other cube was delivered."""

    def __init__(self, uid):
        self.uid, self.last, self.frames = uid, -np.inf, 0

    def observe(self, data, uid, vision_time, xy):
        core.require(data['uid'] is None and uid == self.uid, 'unexpected cargo identity')
        if vision_time > self.last:
            self.frames += 1
            self.last = vision_time


class Floor(PairedCargo, first.Dual):
    """Reuse the F17 watch and F19 timing guard, with F14 floor limits."""

    def __init__(self, expected, load):
        super().__init__(expected, None)
        self.payload = load
        self.ride = Single(load['uid']) if load else None

    def feedback(self, now):
        """Hold for late sensor callbacks. Never move on an unchecked tray."""
        count = self.count_publishers(first.TRAY)
        age = now-self.watch.last
        issue, diag = pair.localization(now, self.gps_time, self.imu_time)
        diag += (f' tray_ms={age*1000:.1f} publishers={count}'
                 f' joint_ms={(now-self.joint_time)*1000:.1f}'
                 f' expected={self.watch.expected}')
        if self.payload is not None:
            diag += (f' vision_ms={(now-self.vision_time)*1000:.1f}'
                     f' held={self.payload["uid"]}')
        if count != 1:
            self.stop()
            raise RuntimeError('F20 tray publisher missing or competing '+diag)
        if self.watch.record is None or not np.isfinite(age) or age < 0:
            self.stop()
            raise RuntimeError('F20 missing or invalid tray record '+diag)
        if self.watch.expected is None:
            core.require(self.watch.record['uid'] is None, 'expected an empty tray')
        else:
            pair.check(self.watch.record, self.watch.expected)
        if self.payload is None:
            f = [self.joints.get('finger::'+s, np.nan) for s in ('left', 'right')]
            core.require(np.isfinite(f).all() and max(abs(np.asarray(f)-.025)) < .002,
                         'unexpected finger motion')
        # Enter the same stopped state as a GPS/IMU gap. The original F17
        # monitor remains strict at 550 ms and checks every interval change.
        if age > .50:
            return None, 'tray late '+diag
        if issue or (not self.payload and now-self.joint_time > .50):
            return None, diag
        try:
            p = self.pose()
        except SensorUnavailable:
            return None, diag
        core.require(abs(self.gps[2]-.097) < .035, 'unexpected floor elevation')
        # monitor() calls watch.verify() before any motion or credit towards
        # recovery. Do not call it with stale data during a stationary hold.
        return p, diag

    def leg20(self, goal, limits):
        say('F20 DRIVE', goal, 'loaded', bool(self.payload))
        deadline = time.monotonic()+165
        origin = stable = gate = None
        last, interruptions = time.monotonic()-.07, 0
        wheels = np.zeros(4)
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.03)
            self.ownership()
            now = time.monotonic()
            if now-last < .06:
                continue
            dt, last = now-last, now
            pose, diag = self.feedback(now)
            if pose is None and gate is None:
                self.stop()
                interruptions += 1
                core.require(interruptions <= 3, 'repeated localization failure '+diag)
                say('F20 LOCALIZATION HOLD', diag)
                gate = pair.Recovery(now, self.payload is not None)
                report_at = now+.50
            if gate is not None:
                self.stop()
                wheels[:] = 0.
                stable = None
                stamps = [self.gps_time, self.imu_time, self.joint_time, self.watch.last]
                if self.payload is not None:
                    stamps.append(self.vision_time)
                if now >= report_at:
                    say('F20 FEEDBACK WAIT', diag, 'fresh', gate.good)
                    report_at = now+.50
                if now-gate.started >= 4.:
                    raise RuntimeError('F20 sensor recovery timeout '+diag)
                valid = pose is not None and not self.monitor(now, None)
                if gate.observe(now, stamps, valid):
                    floor.steer(pose, goal, limits, bool(self.payload), origin)
                    gate = None
                    say('F20 LOCALIZATION RECOVERED 3/3')
                continue
            if self.monitor(now, pose):
                self.stop()
                wheels[:] = 0.
                stable = None
                continue
            if origin is None:
                origin = tuple(pose[:2])
            twist, arrived = floor.steer(pose, goal, limits, bool(self.payload), origin)
            cap = .034 if self.payload else .050
            twist[:2] *= min(1., cap/max(1e-10, np.linalg.norm(twist[:2])))
            demand = wheel_command(self.matrix, twist, limit=1.45)
            wheels = grip.ramp(wheels, demand, dt) if self.payload else demand
            self.send(wheels)
            stable = (stable or now) if arrived and max(abs(wheels)) < .001 else None
            if stable and now-stable >= .5:
                say('F20 ARRIVED', np.round(pose, 5))
                return
        raise RuntimeError(f'F20 travel timeout {goal}')


def drive(start, goal, placed, proof=None, load=None):
    core.require(not (proof and load), 'unexpected dual after staging')
    nav = Floor(proof, load)
    try:
        nav.wait_ready()
        core.require(nav.calibration['wheel_order'] == nav.inventory['wheel_order'],
                     'wheel calibration mismatch')

        def ready():
            if (not nav.joints or not nav.watch.record or
                    nav.count_publishers(first.WHEELS) != 1 or nav.count_publishers(first.JOINTS)
                    or (load and load['uid'] not in nav.objects)):
                return False
            now = time.monotonic()
            return (not pair.localization(now, nav.gps_time, nav.imu_time)[0]
                    and now-nav.joint_time < .4 and now-nav.watch.last < .4)

        wait_until(nav, ready, 'F20 missing feedback or competing commands')
        p = nav.pose()
        core.require(np.linalg.norm(np.asarray(p[:2])-start) <= .015, 'unexpected departure')
        points, limits = core.path(p, goal, placed, load is not None)
        for point in points:
            nav.leg20(point, limits)
        if load:
            core.require(nav.ride.frames >= 3, 'no independent grip observations during delivery')
    finally:
        try:
            for _ in range(3):
                if not rclpy.ok():
                    break
                nav.stop()
                time.sleep(.08)
        finally:
            nav.destroy_node()


def receive(integrated, colors):
    """Use the F19 pickup controllers and retain their live grip proof."""
    a, b = pickup.handoff() if integrated else core.right.jobs(colors)
    with pickup.platform.station() as arm:
        core.right.parked(arm.frame()[0][0])
        arm.pocket(None)
    with first.station() as arm:
        arm.pocket(None)
        core.require(np.linalg.norm(arm.base_pose()[:2]-[pickup.slot(1)[0], core.AISLE]) < .035,
                     'wrong F19 approach start')
        arm.grip('open')
        arm.refresh()
        empty_check(arm.angles(), arm.finger_gap())
        model = arm.model
    x = float(pickup.deck.output(1)[0])
    pickup.travel.empty_drive(model, 'F20 EMPTY CROSS', (x, core.AISLE), (x, pickup.DOCK))
    pickup.identify(a, None)
    proof, start = pickup.take(a)
    pickup.go(proof, core.right.route(start, False))
    pickup.identify(b, proof)
    load, start = pickup.take(b, proof)
    core.require(proof[0] == a['uid'] and load['uid'] == b['uid'], 'retention mismatch')
    pickup.go(proof, core.right.route(start, True), load)
    say('F20 PAIR RECEIVED', a['uid'], b['uid'])
    return (a, b), proof, load


def inspect(arm, job, target):
    """Require the same physical cube, color and stable resting pose after stow."""
    uid = job['uid']
    row.stowed(arm)
    empty_check(arm.angles(), arm.finger_gap())
    s = settled(arm, uid, float(target[2])-.03)
    core.require(np.linalg.norm(s.world-target) < .030, 'cube away from requested site')
    label = row.sample(arm, job=dict(job, xyz=s.world.copy()))
    t = settled(arm, uid, float(target[2])-.03)
    core.require(np.linalg.norm(t.world-s.world) < .005, 'cube moved after release')
    arm.watch.verify()
    return label, t


def lower(arm, job, load, target, proof=None):
    """Descend from the measured hover and check the landing before opening."""
    uid, model = job['uid'], arm.model
    core.require(uid == load['uid'], 'wrong setdown ID')
    pause = grip.Pause()
    s = first.deck_sample(arm, load, pause)
    origin = s.frame[0].copy()
    floor_z = float(target[2]-.03-origin[2])
    guard = first.guard_with_cargo(model, floor_z) if proof else kin.Guard(model, floor_z)
    tcp, down, sep = model.fk(s.q)
    core.require(down[2] < -.999 and max(abs(s.q-load['q'])) < .035, 'wrong carry posture')
    axis = np.r_[sep[:2], 0.]
    axis /= np.linalg.norm(axis)
    above = to_base(target, s.frame)-s.center
    core.require(np.linalg.norm(above[:2]) < .035 and -.16 < above[2] < -.06,
                 f'outside setdown reach {above}')
    for other, (p, _) in arm.objects.items():
        if other != uid and np.linalg.norm(p[:2]-to_base(target, s.frame)[:2]) < .11:
            raise RuntimeError(f'F20 occupied target uid={other}')
    # Align horizontally at hover, then approach in steps of at most 9 mm.
    hover = s.q.copy()
    steps = []
    for _ in range(28):
        s = first.deck_sample(arm, load, pause)
        core.require(np.linalg.norm(s.frame[0]-origin) < .008, 'base drift during setdown')
        delta = to_base(target, s.frame)-s.center+[0., 0., .0012]
        core.require(delta[2] < .004 and np.linalg.norm(delta[:2]) < .035, 'setdown drift')
        if np.linalg.norm(delta) <= .00125:
            break
        if np.linalg.norm(delta[:2]) > .002:
            delta[2] = 0.
        tcp = model.fk(s.q)[0]
        goal = tcp+delta*min(1., .009/np.linalg.norm(delta))
        q = kin.solve(model, goal, axis, s.q)
        core.require(max(abs(q-s.q)) < .20, 'IK branch changed')
        guard.stroke(s.q, [q], None, s.rotation, tcp-s.center, s.f)
        arm.move_q(q)
        steps.append(q)
    else:
        raise RuntimeError('F20 setdown did not converge')
    core.require(len(steps) >= 3, 'short descent')
    for _ in range(3):
        s = first.deck_sample(arm, load, pause)
        tray.validate_release(s, to_base(target, s.frame), False)
        core.require(np.linalg.norm(s.frame[0]-origin) < .008, 'drift before release')
    retreat = list(reversed([hover]+steps[:-1]))+kin.interpolate(hover, np.zeros(5), .12)
    guard.stroke(s.q, retreat, s.center, s.rotation, None)
    say('F20 OPEN AT TARGET', uid, 'error_mm', ((s.world-target)*1000).round(2))
    arm.grip('open')
    t = settled(arm, uid, float(target[2])-.03)
    core.require(max(abs(t.f-model.open)) < .0015, 'gripper did not open')
    tray.validate_release(t, to_base(target, t.frame), False, True)
    guard.stroke(t.q, retreat, t.center, t.rotation, None)
    arm.follow('F20 RETREAT', retreat)
    arm.pocket(proof[0] if proof else None)
    return inspect(arm, job, target)


def repick(arm, job, ledger):
    """Reacquire cube 2 from its measured floor pose, not from saved motor angles."""
    uid = job['uid']
    arm.pocket(None)
    label, s = inspect(arm, job, ledger.buffer)
    core.check_buffer(uid, job, s.world, s.world_rotation)
    core.require(label == job['cube'] and np.linalg.norm(s.world-ledger.buffer) < .012,
                 'second cube moved before pickup')
    axis = kin.jaw_axis(s.rotation)
    offset = tray.grasp_offset(arm.model, s.q, kin.SIZE, s.rotation, margin=.008)
    route = kin.plan(arm.model, s.q, s.center, kin.CENTER, axis, True, offset, s.rotation)
    guard = kin.Guard(arm.model, s.center[2]-.03)
    low = guard.stroke(s.q, route.approach+route.descent, s.center, s.rotation, None)
    guard.stroke(low, route.lift, None, s.rotation, np.r_[0., 0., offset], np.full(2, .0155))
    last, ref = tray.acquire(arm, uid, s, route, guard, axis, offset, True)
    payload = first.payload(arm, uid, last, ref)
    ledger.reacquire(uid, s.world, last.world)
    say('F20 SECOND LIFT VERIFIED', uid, 'rise_mm', round((last.world[2]-s.world[2])*1000, 2))
    return payload


def execute(mode, colors, zones):
    jobs, proof, load = receive(mode == 'integrated', colors)
    ledger = core.Delivery(jobs, zones)
    a, b = ledger.jobs
    za, zb = [zones[j['zone']] for j in ledger.jobs]
    ga, gb = core.dock(za.center), core.dock(zb.center)
    end = core.right.END
    with first.station(proof, stowed=False, focus=b['uid']) as arm:
        first.at(arm, end)
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
        label, s = lower(arm, b, load, core.BUFFER, proof)
        core.require(label == b['cube'], 'temporary color mismatch')
        ledger.stage(b['uid'], s.world, s.world_rotation)
        say('F20 BUFFER VERIFIED', b['uid'], ledger.buffer.round(4), 'tray', a['uid'])
    if mode == 'stage':
        return
    drive(end, ga, [ledger.buffer], proof=proof)
    with first.station(proof, focus=a['uid']) as arm:
        first.at(arm, ga)
        load = first.extract(arm, a['uid'])
        label, s = lower(arm, a, load, za.center)
        ledger.place(a['uid'], label, s.world, s.world_rotation)
        say('F20 ZONE VERIFIED', 1, a['uid'], label, '->', za.color, s.world.round(5))
    if mode == 'first':
        return
    home = core.dock(ledger.buffer)
    drive(ga, home, [ledger.buffer, *ledger.placed])
    with first.station(focus=b['uid']) as arm:
        first.at(arm, home)
        load = repick(arm, b, ledger)
    if mode == 'repick':
        return
    drive(home, gb, ledger.placed, load=load)
    with first.station(stowed=False, focus=b['uid']) as arm:
        first.at(arm, gb)
        label, s = lower(arm, b, load, zb.center)
        ledger.place(b['uid'], label, s.world, s.world_rotation)
        say('F20 ZONE VERIFIED', 2, b['uid'], label, '->', zb.color, s.world.round(5))
        if mode == 'second':
            return
        label, s = inspect(arm, b, zb.center)
        ledger.audit(2, b['uid'], label, s.world, s.world_rotation)
        say('F20 AUDIT VERIFIED', 2, b['uid'])
    drive(gb, ga, ledger.placed)
    with first.station(focus=a['uid']) as arm:
        first.at(arm, ga)
        arm.pocket(None)
        label, s = inspect(arm, a, za.center)
        ledger.audit(1, a['uid'], label, s.world, s.world_rotation)
        say('F20 AUDIT VERIFIED', 1, a['uid'])
    say('F20 BOTH DELIVERED', a['uid'], b['uid'], 'in order')
