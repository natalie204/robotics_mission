"""F14 floor delivery, ordered Webots handoffs and empty returns."""
import math
import time

import numpy as np
import rclpy
from robotics_control.f04_math import wheel_command
from robotics_control.f04_ros import SensorUnavailable
from robotics_control.f05_grasp_geometry import validate_pick_path
from robotics_control.f06_alignment import fresh, support_clearance
from robotics_control.f06_ros import new_arm, wait_until
from robotics_mission import f10_ros as one
from robotics_mission import f11_ros as two
from robotics_mission import f11_stability as grip
from robotics_mission import f13_handoff as hand
from robotics_mission import f13_ros as pickup
from robotics_mission.f09_core import AISLE, ROUTE, SIZE, Tasks, validate_stations
from robotics_mission.f09_ros import say
from robotics_mission.f10_core import DOCK, slot
from robotics_mission.f11_core import legs, output
from robotics_mission.f13_core import command as cross_command, empty_check
from robotics_mission.f14_core import (
    check_plan, geometry, loaded_route, return_route, steer, tracking_error, verify,
)
from robotics_mission.f14_map import fixture_colors, read_zones


class EmptyDrive(pickup.EmptyCrossing):
    """F14 only. Hold still when telemetry is stale and require three new triples."""

    def __init__(self, model, phase):
        """Keep the original F13 empty-hand and F09 ownership guards."""
        self.phase = phase
        self.cancel_source = 'arm not stowed'
        super().__init__(model)

    def on_cancel(self, msg):
        """A real cancellation must never be treated as a temporary sensor gap."""
        self.cancel_source = 'nav_cancel'
        super().on_cancel(msg)

    def on_manual(self, msg):
        """Block manual control during a mission."""
        self.cancel_source = 'cmd_vel'
        super().on_cancel(msg)

    def on_goal(self, msg):
        """Block another navigation client."""
        self.cancel_source = 'goal_pose'
        super().on_cancel(msg)

    def on_joints(self, msg):
        """Retain the measured stow and aperture checks, including during a hold."""
        try:
            super().on_joints(msg)
        except (ValueError, KeyError) as exc:
            self.stop()
            raise RuntimeError(f'F14 {self.phase} invalid empty arm: {exc}') from exc

    def snapshot(self):
        """Measure local receipt age, not simulated elapsed time."""
        wheels = self.count_publishers('/robot1/wheel_velocity_cmd')
        joints = self.count_publishers('/robot1/joint_position_cmd')
        listeners = self.wheels.get_subscription_count()
        stamps = (self.gps_time, self.imu_time, self.last_arm)
        now = time.monotonic()
        ages = [now-t for t in stamps]
        skew = abs(stamps[0]-stamps[1])
        issues = [name for name, age in zip(('GPS', 'IMU', 'arm'), ages)
                  if not 0 <= age <= .42]
        if not skew <= .25:
            issues.append('GPS/IMU skew')
        diag = (f'phase={self.phase} GPS_s={ages[0]:.3f} IMU_s={ages[1]:.3f} '
                f'arm_s={ages[2]:.3f} skew_s={skew:.3f} wheel_pub={wheels} '
                f'joint_pub={joints} wheel_sub={listeners}')
        if self.cancelled:
            self.stop()
            raise RuntimeError(f'F14 cancelled by {self.cancel_source} {diag}')
        if wheels != 1 or joints != 0:
            issues.append('command ownership')
        if not listeners:
            issues.append('no wheel subscriber')
        return now, stamps, issues, diag

    def wait_fresh(self, initial):
        """Wait stationary, then require three distinct updates from every stream."""
        why = 'START' if initial else 'RECOVER'
        start = time.monotonic()
        previous = (start,)*3
        last_report = last_stop = -math.inf
        good = 0
        diag = 'no feedback'
        budget = 15. if initial else 4.
        while rclpy.ok() and time.monotonic()-start < budget:
            rclpy.spin_once(self, timeout_sec=.03)
            now, stamps, issues, diag = self.snapshot()
            if not initial and 'command ownership' in issues:
                self.stop()
                raise RuntimeError('F14 conflicting publishers during hold '+diag)
            if not self.inventory:
                issues.append('missing inventory')
            elif self.calibration['wheel_order'] != self.inventory['wheel_order']:
                raise RuntimeError('F14 wheel calibration mismatch '+diag)
            if now-last_stop >= .06 and 'command ownership' not in issues:
                self.stop()
                last_stop = now
            if issues:
                good = 0
                previous = (now,)*3
            elif all(t > old for t, old in zip(stamps, previous)):
                try:
                    self.pose()
                except SensorUnavailable:
                    good = 0
                    previous = (now,)*3
                    continue
                good += 1
                previous = stamps
                if good >= 3 and now-start >= .15 and now-start < budget:
                    say('F14 EMPTY '+why+' READY 3/3', diag)
                    return
            if now-last_report >= 1.:
                say('F14 EMPTY '+why, ', '.join(issues) or 'sampling', diag)
                last_report = now
        raise RuntimeError(f'F14 empty {why} timeout {diag}')

    def follow_empty(self, target, limits=None):
        """Only resume on valid localization, rechecking the remaining segment."""
        end = time.monotonic()+120
        since = None
        tick = 0.
        pauses = 0
        origin = None
        say('F14 EMPTY LEG', self.phase, np.round(target, 4))
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.03)
            now, _, issues, diag = self.snapshot()
            if 'command ownership' in issues:
                self.stop()
                raise RuntimeError('F14 command ownership lost '+diag)
            if not issues:
                try:
                    pose = self.pose()
                except SensorUnavailable:
                    issues.append('localization unavailable')
            if issues:
                self.stop()
                since = None
                pauses += 1
                say('F14 EMPTY HOLD', ', '.join(issues), diag)
                if pauses > 3:
                    raise RuntimeError('F14 repeated telemetry interruptions '+diag)
                self.wait_fresh(False)
                continue
            if now < tick:
                continue
            tick = now+.05
            if limits is None:
                speed, done = cross_command(pose, target)
            else:
                if origin is None:
                    origin = tuple(pose[:2])
                speed, done = steer(pose, target, limits, False, origin)
            self.send(wheel_command(self.matrix, speed, limit=1.65))
            since = (since or now) if done else None
            if since and now-since >= .45:
                say('F14 EMPTY ARRIVED', self.phase, np.round(pose, 4))
                return
        raise RuntimeError(f'F14 empty travel timeout {self.phase} target={target}')


def empty_drive(model, phase, *targets, placed=None):
    """Always stop and destroy the wheel owner before the next arm client."""
    say('F14 EMPTY V2', phase)
    nav = EmptyDrive(model, phase)
    try:
        nav.wait_fresh(True)
        limits = None
        if placed is not None:
            limits = geometry(placed, False)
            targets = return_route(nav.pose()[:2], limits)
            say('F14 RETURN ROUTE V3', np.round(targets, 4).tolist())
        for target in targets:
            nav.follow_empty(target, limits)
    finally:
        try:
            if rclpy.ok():
                for _ in range(3):
                    nav.stop()
                    time.sleep(.06)
        finally:
            nav.destroy_node()


def layout(sim, case, fixture=False):
    """Use exactly the world that the launcher selects."""
    path = sim/'worlds'/('f13_receive.wbt' if fixture else f'f09_pick_{case}.wbt')
    text = path.read_text()
    try:
        zones = read_zones(text, sim)
    except ValueError:
        say('F14 CHECK ZONE FIELDS IN', path, 'AND', sim/'protos')
        raise
    say('F14 WORLD', path)
    for z in zones.values():
        say('F14 ZONE', z.color, z.center, 'size', z.size)
    return zones, text


def plan(sim, case, fixture=False):
    """Inspect known files offline, without publishing any commands."""
    zones, text = layout(sim, case, fixture)
    jobs = Tasks(fixture_colors(text, sim)).plan['pairs']
    for j, (out, back) in zip(jobs, check_plan(zones, jobs)):
        say('F14 PLAN', j['index'], j['cube'], '->', j['zone'],
            'loaded', np.round(out, 3).tolist(), 'return', np.round(back, 3).tolist())
    say('PASS F14 PLAN 4/4')
    return zones, jobs


def leg(nav, target, limits, payload):
    """Keep control exclusive and monitor the original grasp at every control update."""
    loaded = payload is not None
    now = time.monotonic()
    origin = tuple(nav.pose()[:2])
    report = now
    stop_at = now+55+math.dist(origin, target)/.018
    tick, last = now, now-.05
    stable = None
    previous = np.zeros(4)
    pause = grip.Pause()
    say('F14 DRIVE', 'loaded' if loaded else 'empty', np.round(target, 4))
    while rclpy.ok() and time.monotonic() < stop_at:
        rclpy.spin_once(nav, timeout_sec=.03)
        now = time.monotonic()
        if (nav.cancelled or nav.count_publishers('/robot1/wheel_velocity_cmd') != 1
                or nav.count_publishers('/robot1/joint_position_cmd')):
            raise RuntimeError('F14 cancelled or competing motor commands')
        if now < tick:
            continue
        tick = now+.055
        if now-min(nav.gps_time, nav.imu_time) > .42 or (not loaded and now-nav.last_arm > .42):
            raise RuntimeError('F14 stale telemetry')
        if loaded:
            obs, extra = grip.carry_check(nav, now)
            travel = obs.shift[0]-payload['loaded_grip'].loaded.shift[0]
            if pause.hold(extra, now, nav.joint_time, nav.vision_time, travel):
                nav.stop()
                previous, last, stable = np.zeros(4), now, None
                continue
        pose = nav.pose()
        if now >= report:
            error = tracking_error(origin, target, pose[:2])
            say('F14 TRACK V3', 'pose', np.round(pose, 5), 'goal', np.round(target, 4),
                'cross_mm', round(float(np.linalg.norm(error))*1000, 2))
            report = now+2.
        twist, arrived = steer(pose, target, limits, loaded, origin)
        demand = wheel_command(nav.matrix, twist, limit=1.45 if loaded else 1.65)
        if loaded:
            demand = grip.ramp(previous, demand, now-last)
            previous, last = demand.copy(), now
            arrived = arrived and np.max(np.abs(demand)) < 1e-7
        nav.send(demand)
        stable = (stable or now) if arrived else None
        if stable and now-stable >= .45:
            say('F14 ARRIVED', np.round(pose, 4))
            return
    raise RuntimeError(f'F14 travel timeout to {target}')


def navigate(model, placed, zone=None, payload=None):
    """Create one wheel owner. Always stop it before handing off to the arm."""
    nav = one.Transport(payload) if payload else pickup.EmptyCrossing(model)
    try:
        nav.wait_ready()
        if nav.calibration['wheel_order'] != nav.inventory['wheel_order']:
            raise RuntimeError('F14 wheel calibration mismatch')

        def ready():
            sensors = (nav.joints and payload['uid'] in nav.objects if payload
                       else time.monotonic()-nav.last_arm < .35)
            return (sensors and nav.count_publishers('/robot1/wheel_velocity_cmd') == 1
                    and not nav.count_publishers('/robot1/joint_position_cmd'))

        wait_until(nav, ready, 'F14 missing feedback or exclusive motor access')
        start = nav.pose()[:2]
        limits = geometry(placed, bool(payload))
        path = (loaded_route(start, zone, payload['relative'], placed) if payload
                else return_route(start, limits))
        say('F14 LOADED ROUTE V3' if payload else 'F14 RETURN ROUTE V3',
            np.round(path, 4).tolist())
        for point in path:
            leg(nav, point, limits, payload)
    finally:
        try:
            if rclpy.ok():
                for _ in range(3):
                    nav.stop()
                    time.sleep(.07)
        finally:
            nav.destroy_node()


def receive(job, isolated, cross_only=False):
    """Cross stowed and empty, independently confirm the cube and reuse F13 V2."""
    i = job['index']
    with two.arm2() as deck:
        x, y = deck.base_pose()[:2]
        if not (.30 < x < .86 and .35 <= y <= .60):
            raise RuntimeError('F14 robot2 has not cleared the row')
    with one.stationary() as arm:
        model = arm.model
        start = [slot(1 if isolated else i)[0], AISLE]
        if np.linalg.norm(arm.base_pose()[:2]-start) > .035:
            raise RuntimeError('F14 expected robot1 at its left retreat point')
        if isolated:
            arm.grip('open')
        arm.refresh()
        empty_check(arm.angles(), arm.finger_gap())
    empty_drive(model, f'OUTBOUND index={i}', (output(i)[0], AISLE), (output(i)[0], DOCK))
    with one.stationary() as arm:
        uid, xyz = pickup.inspect_slot(arm, i, None if isolated else job)
        dx = xyz[0]-arm.base_pose()[0]
    if abs(dx) > .004:
        empty_drive(model, f'ALIGN index={i}', (xyz[0], DOCK))
    if isolated:
        job['uid'] = uid
    with one.stationary() as arm:
        actual, _ = pickup.inspect_slot(arm, i, job)
        if actual != uid:
            raise RuntimeError('F14 ID changed during fine docking')
        if not cross_only:
            return pickup.retrieve(arm, i, uid, False)
        empty_check(arm.angles(), arm.finger_gap())
        x = arm.base_pose()[0]
    empty_drive(model, f'TEST BACK index={i}', (x, AISLE), (slot(i)[0], AISLE))
    say('PASS F14 CROSS', i, uid)


def place(job, payload, zone):
    """Check release position and confirm identity, color and footprint after stow."""
    uid = job['uid']
    if payload['uid'] != uid or zone.color != job['zone']:
        raise RuntimeError('F14 refused a mismatched job')
    arm = new_arm('robot1')
    try:
        grip.place_at(arm, payload, zone.center)
        s = fresh(arm, uid)
        if np.max(abs(s.f-arm.model.open)) > .002:
            raise RuntimeError('F14 fingers failed to open')
        verify(zone, job, uid, s.world, s.world_rotation)
        count = max(1, math.ceil(np.max(abs(s.q))/.12))
        path = list(np.linspace(s.q, np.zeros(5), count+1)[1:])
        for p, rot in arm.objects.values():
            if np.linalg.norm(p-s.center) < .24:
                validate_pick_path(arm.model, s.q, path, p, rot, SIZE)
        if any(support_clearance(arm.model, q, s.f, s.frame, zone.center[2]-.03)
               < .003 for q in path):
            raise RuntimeError('F14 arm too close to floor')
        arm.follow('F14 STOW', path)
        one.stowed(arm)
        empty_check(arm.angles(), arm.finger_gap())
        one.sample(arm, job=dict(job, xyz=s.world))
        for _ in range(4):
            t = fresh(arm, uid)
            result = verify(zone, job, uid, t.world, t.world_rotation)
            if np.linalg.norm(result-s.world) > .005:
                raise RuntimeError('F14 cube moved during release verification')
        say('F14 ZONE VERIFIED', job['index'], uid, job['cube'], '->', zone.color,
            'world', result.round(5), 'error_mm', ((result-zone.center)*1000).round(2))
        return result
    finally:
        arm.destroy_node()


def deliver(job, zones, placed, isolated=False):
    """One right-side delivery, then a confirmed empty return across the line."""
    zone = zones[job['zone']]
    say('F14 DELIVERY', job, 'destination', zone.center)
    payload = receive(job, isolated)
    if payload['uid'] != job['uid']:
        raise RuntimeError('F14 wrong pickup ID')
    navigate(payload['model'], placed, zone, payload)
    landed = place(job, payload, zone)
    placed.append(landed)
    empty_drive(payload['model'], 'GATE', placed=placed)
    destination = (slot(job['index'])[0], AISLE)
    empty_drive(payload['model'], 'RETURN', destination)
    with one.stationary() as arm:
        empty_check(arm.angles(), arm.finger_gap())
        if np.linalg.norm(arm.base_pose()[:2]-destination) > .015:
            raise RuntimeError('F14 empty return incomplete')
    say('F14 EMPTY RETURN VERIFIED', job['uid'])


def execute(mode, index, zones, fixture_jobs):
    """Use live matrix colors throughout a full transaction, one cube at a time."""
    placed = []
    if mode in ('cross', 'deliver'):
        job = dict(fixture_jobs[index-1])
        if mode == 'cross':
            receive(job, True, cross_only=True)
            return
        deliver(job, zones, placed, isolated=True)
        say('PASS F14 DELIVER', job)
        return
    count = 1 if mode == 'first' else 4
    with hand.pair() as (a, b):
        with one.stationary() as arm:
            colors = one.read_matrix(arm)['colors']
            tasks = Tasks(colors)
            check_plan(zones, tasks.plan['pairs'][:count])
            one.preflight(arm)
        a.send(b, 'PLAN', colors=colors, count=count)
        with two.arm2() as arm:
            two.preflight(arm)
        ready = b.send(a, 'READY', jobs=b.book.jobs)
        if ready['jobs'] != tasks.plan['pairs'][:count]:
            raise RuntimeError('F14 plan mismatch')
        one.drive(*ROUTE)
        tasks.bind(one.scan())
        validate_stations(tasks.jobs)
        previous = None
        observed = []
        for job in tasks.jobs[:count]:
            if a.book.expected != 'PLACED' or job['index'] != len(tasks.done)+1:
                raise RuntimeError('F14 out of order')
            world, base = hand.stage(tasks, job)
            packet = a.send(b, 'PLACED', **hand.identity(job), world=world, base=base)
            incoming, xyz = hand.claim(packet, previous)
            b.send(a, 'CLAIMED', **hand.identity(incoming), world=xyz)
            world, previous = hand.transfer(incoming)
            receipt = b.send(a, 'TRANSFERRED', **hand.identity(incoming), world=world,
                             base=previous)
            # Verify each deck output while it still exists, before R1 takes it.
            two.drive(legs(previous, (.64, .56)))
            with two.arm2() as arm:
                seen = two.observe(arm, [incoming], outbound=True)
                previous = arm.base_pose().tolist()
            uid = int(seen[job['index']][0])
            if uid != receipt['uid'] or uid in observed:
                raise RuntimeError('F14 wrong deck output')
            observed.append(uid)
            deliver(hand.identity(receipt), zones, placed)
            a.send(b, 'ACK', **hand.identity(receipt))
            tasks.done.append(uid)
            say('F14 TASK VERIFIED', len(placed), '/', count)
        final = b.send(a, 'COMPLETE', ids=observed)
        if (final['ids'] != tasks.done or len(placed) != count or a.book.expected != 'DONE'
                or b.book.expected != 'DONE'):
            raise RuntimeError('F14 incomplete delivery ledger')
        say('PASS F14 FIRST 1/1' if count == 1 else 'PASS F14 RUN 4/4', tasks.done)
