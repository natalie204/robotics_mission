"""Cross empty, retrieve from the right and verify a compact carrying pose."""
import json
import time

import numpy as np
import rclpy
from robotics_control.f04_math import wheel_command
from robotics_control.f06_alignment import check_drift, fresh, settled
from robotics_control.f06_grip import verified_contact
from robotics_control.f06_loaded_grip import (
    probe_and_reference, verify_loaded_hold, verify_loaded_lift_step,
)
from robotics_control.f06_math import to_base, transform
from robotics_control.f06_ros import wait_until
from robotics_mission import f10_ros as one
from robotics_mission import f11_ros as two
from robotics_mission import f13_handoff as handoff
from robotics_mission.f09_core import AISLE, SIZE, YAW, sightings
from robotics_mission.f09_ros import AisleNavigator, say
from robotics_mission.f10_core import DOCK, TOP, slot
from robotics_mission.f11_core import output, valid_site
from robotics_mission.f13_contact import close_verified
from robotics_mission.f13_core import (
    approach, check_site, command, empty_check, horizontal, withdrawal,
)
from std_msgs.msg import String


class EmptyCrossing(AisleNavigator):
    """Use F04 telemetry and block motion on any loss of open/stowed feedback."""

    def __init__(self, model):
        """Keep the URDF model for measured finger opening."""
        self.model = model
        super().__init__()

    def on_joints(self, msg):
        """Check the physical finger readings on every received motor frame."""
        super().on_joints(msg)
        data = dict(zip(msg.name, msg.position))
        q = np.array([data[f'arm{i}'] for i in range(1, 6)])
        f = np.array([data['finger::left'], data['finger::right']])
        empty_check(q, self.model.gap(q, f))

    def go(self, target):
        """Corner only after a stable stop and continuously require ownership."""
        end = time.monotonic()+120
        since = None
        tick = 0.
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.03)
            now = time.monotonic()
            if (self.cancelled or self.count_publishers('/robot1/wheel_velocity_cmd') != 1
                    or self.count_publishers('/robot1/joint_position_cmd')
                    or now-min(self.last_arm, self.imu_time, self.gps_time) > .42):
                raise RuntimeError('F13 crossing cancelled, stale or competing commands')
            if now < tick:
                continue
            tick = now+.05
            speed, done = command(self.pose(), target)
            self.send(wheel_command(self.matrix, speed, limit=1.65))
            since = (since or now) if done else None
            if since and now-since >= .45:
                say('F13 EMPTY ARRIVED', np.round(self.pose(), 4))
                return
        raise RuntimeError('F13 crossing timeout')


def travel(model, *targets):
    """Never use this navigator to transport a payload."""
    nav = EmptyCrossing(model)
    try:
        nav.wait_ready()
        wait_until(nav, lambda: time.monotonic()-nav.last_arm < .35 and
                   nav.count_publishers('/robot1/wheel_velocity_cmd') == 1 and
                   not nav.count_publishers('/robot1/joint_position_cmd'), 'No ownership')
        if nav.calibration['wheel_order'] != nav.inventory['wheel_order']:
            raise RuntimeError('F13 wheel order mismatch')
        for target in targets:
            nav.go(target)
    finally:
        try:
            if rclpy.ok():
                for _ in range(3):
                    nav.stop()
                    time.sleep(.06)
        finally:
            nav.destroy_node()


def inspect_slot(arm, index, received):
    """Verify stable RGB and recognition ID for three independent frames."""
    topic = '/robot1/f09_cubes'
    queue = []
    sub = arm.create_subscription(String, topic, lambda m: queue.append(m.data), 1)
    end = time.monotonic()+12
    last = -np.inf
    run = []
    try:
        while rclpy.ok() and time.monotonic() < end:
            arm.spin()
            arm.exclusive()
            if not queue:
                continue
            data = json.loads(queue[-1])
            queue.clear()
            stamp = data['stamp']
            if stamp <= last:
                continue
            if stamp-last > .8:
                run.clear()
            last = stamp
            if arm.count_publishers(topic) != 1:
                raise RuntimeError('Competing robot1 cube publishers')
            seen = sightings(data['objects'], arm.frame()[0])
            hits = [(uid, color, xyz) for uid, (color, xyz) in seen.items()
                    if valid_site(xyz, output(index))]
            if len(hits) != 1:
                run.clear()
                continue
            uid, color, xyz = hits[0]
            if received and (received['index'], received['uid'], received['cube']) != (
                    index, uid, color):
                raise RuntimeError('F13 camera disagrees with F12 handoff')
            if run and (run[0][:2] != (uid, color) or np.linalg.norm(run[0][2]-xyz) > .005):
                run.clear()
            run.append(hits[0])
            if len(run) == 3:
                say('F13 MATCH', index, uid, color, xyz)
                return uid, xyz
        raise RuntimeError(f'No stable F13 color/ID at output {index}')
    finally:
        arm.destroy_subscription(sub)


def retrieve(arm, index, uid, dry):
    """Use live measurements and separately verify contact, rise and retention."""
    model = arm.model
    start = settled(arm, uid, TOP, SIZE)
    check_site(index, start.world, start.frame)
    empty_check(start.q, model.gap(start.q, start.f))
    path = approach(model, start.q, start.center, start.rotation, start.frame)
    check_drift(start, fresh(arm, uid))
    arm.follow('F13 SIDE APPROACH', path)
    aligned = settled(arm, uid, TOP, SIZE)
    check_drift(start, aligned)
    check_site(index, aligned.world, aligned.frame)
    horizontal(model, aligned.q, aligned.f, aligned.center, aligned.rotation, True)
    say('F13 ALIGNED', uid, 'base', aligned.frame[0], 'cube', aligned.world)
    if dry:
        arm.follow('F13 OPEN RETRACT', list(reversed([start.q]+path[:-1])))
        one.stowed(arm)
        check_drift(start, settled(arm, uid, TOP, SIZE))
        say('PASS F13 APPROACH', index, uid)
        return None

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
    return payload


def execute(mode, index):
    """Short fixture tests or a continuous first handoff starting at the matrix."""
    if mode in ('link', 'scan', 'first', 'run'):
        return handoff.execute(mode)
    received = None
    if mode == 'integrated':
        received = handoff.execute('first')[0]
        say('F13 EXPECTED', received)
    with two.arm2() as deck:
        x, y = deck.base_pose()[:2]
        if not (.30 < x < .86 and .35 <= y <= .60):
            raise RuntimeError('Robot2 has not cleared the output row')
    dest = output(index)
    with one.stationary() as arm:
        model = arm.model
        if mode == 'plan':
            for i in range(1, 5):
                xyz = output(i)
                frame = transform([xyz[0], DOCK, .097], [0., 0., 0.], YAW)
                center = to_base(xyz, frame)
                path = approach(model, np.zeros(5), center, frame[1].T, frame)
                up, back = withdrawal(model, path[-1], model.open, center, frame[1].T, frame)
                say('F13 IK', i, len(path), len(up), len(back))
            say('PASS F13 PLAN 4/4')
            return
        if np.linalg.norm(arm.base_pose()[:2]-[slot(1)[0], AISLE]) > .035:
            raise RuntimeError('F13 start is not the expected empty retreat point')
        if received is None:
            arm.grip('open')
        arm.refresh()
        empty_check(arm.angles(), arm.finger_gap())
    travel(model, (dest[0], AISLE), (dest[0], DOCK))
    with one.stationary() as arm:
        uid, xyz = inspect_slot(arm, index, received)
        dx = xyz[0]-arm.base_pose()[0]
    if abs(dx) > .004:
        travel(model, (xyz[0], DOCK))
    with one.stationary() as arm:
        actual, xyz = inspect_slot(arm, index, received)
        if actual != uid:
            raise RuntimeError('F13 ID changed after docking')
        say('PASS F13 CROSS', index, uid)
        if mode == 'cross':
            return
        result = retrieve(arm, index, uid, mode == 'approach')
        if received and result['uid'] == received['uid']:
            say('PASS F13 INTEGRATED 1/1', received)
        return result
