"""F16 stationary tray transfer with measured closure, lift and release."""
import json
import time

import numpy as np
from robotics_control.f05_auto_ros import AutomaticArm
from robotics_control.f05_grasp_geometry import grasp_offset
from robotics_control.f06_alignment import (
    closing_guard, confirm_closed, endpoint, fresh, settled, upright,
)
from robotics_control.f06_grip import close_verified
from robotics_control.f06_loaded_grip import probe_and_reference, verify_loaded_lift_step
from robotics_control.f06_math import to_base
from robotics_control.f06_ros import MobileArm
from robotics_mission.f11_stability import checked
from robotics_mission.f15_core import CENTER, measure, START
from robotics_mission.f16_core import (
    box, DIMS, Guard, ik_path, interpolate, jaw_axis, line, observations, OFFSET, plan, SIZE,
    exit_lift, rail_gaps, solve,
)
from std_msgs.msg import Empty, String


def say(*args):
    """Flush stage markers to the launch log."""
    print('F16', *args, flush=True)


class TrayArm(MobileArm):
    """Reuse the calibrated frame, feedback and F06 actuator interfaces."""

    def __init__(self, robot):
        """Subscribe to the independent pocket monitor and cancellation topic."""
        super().__init__(robot)
        self.tray = None
        self.create_subscription(String, self.prefix+'f15_cargo', self.on_tray, 1)
        self.create_subscription(Empty, self.prefix+'nav_cancel', self.on_cancel, 1)

    def on_cancel(self, _):
        """Cancel without sending a release."""
        raise RuntimeError('F16 cancelled')

    def on_objects(self, msg):
        """Transform the four cameras without altering F05 global calibration."""
        self.objects = observations(json.loads(msg.data))
        self.vision_time = time.monotonic()

    def on_tray(self, msg):
        """Cache the independent top view, usable when the arm has cleared it."""
        self.tray = json.loads(msg.data)

    def pocket(self, expected):
        """Check three distinct frames with the arm stowed."""
        previous = self.tray['t'] if self.tray else -1.
        end = time.monotonic()+5.
        good = 0
        while time.monotonic() < end:
            self.spin()
            self.exclusive()
            if not self.tray or self.tray['t'] <= previous:
                continue
            previous = self.tray['t']
            objects = self.tray['objects']
            if expected is None:
                if objects:
                    raise RuntimeError('Expected empty tray')
            else:
                measure(objects, expected)
            good += 1
            if good == 3:
                say('TRAY VERIFIED', 'empty' if expected is None else expected)
                return
        raise RuntimeError('No fresh overhead tray confirmation')

    def motion(self, goal):
        """Require two distinct converged motor samples per arm or finger target."""
        names = list(goal)
        self.exclusive()
        self.send(goal)
        start = time.monotonic()
        last = self.last
        stable = 0
        tol = .00065 if names[0] in self.fingers else .003
        while time.monotonic()-start < 8.:
            self.spin()
            self.exclusive()
            if self.last <= last:
                continue
            last = self.last
            actual = self.current(names)
            error = max(abs(actual[n]-goal[n]) for n in names)
            stable = stable+1 if error <= tol else 0
            if stable >= 2:
                return
        raise RuntimeError(f'Joint timeout target={goal} measured={self.actual}')

    def move_q(self, q):
        """Send only a checked five-joint setpoint."""
        self.motion(dict(zip(self.arms, q.tolist())))


def support(robot):
    """The F16 test has one front support and one tray per robot."""
    return np.array([START[robot][0]+.42, 0., .03 if robot == 'robot1' else .23])


def locate(arm, loading, expected=None):
    """Identify the single source and refuse a visibly occupied destination."""
    arm.refresh()
    arm.exclusive()
    if max(abs(arm.angles())) > .04:
        raise RuntimeError('Expected stowed arm')
    frame, yaw = arm.frame()
    if np.linalg.norm(frame[0]-START[arm.robot]) > .02 or abs(yaw) > .035:
        raise RuntimeError('Use the dedicated F16 stationary world')
    front = to_base(support(arm.robot), frame)
    source, dest = (front, CENTER) if loading else (CENTER, front)
    ids = []
    for uid, (p, _) in arm.objects.items():
        if np.linalg.norm(p-source) < .024:
            ids.append(uid)
        if np.linalg.norm(p-dest) < .095:
            raise RuntimeError(f'Occupied destination uid={uid}')
    if len(ids) != 1 or (expected is not None and ids[0] != expected):
        raise RuntimeError(f'Unexpected source IDs {ids}, expected {expected}')
    uid = ids[0]
    arm.pocket(None if loading else uid)
    s = settled(arm, uid)
    say('SOURCE', arm.robot, uid, 'base_m', s.center.round(5))
    return uid, s


def validate_release(s, target, tray, released=False):
    """Require a centered, upright, same-ID observation before and after release."""
    error = s.center-target
    half = abs(s.rotation) @ (DIMS/2)
    if (not np.isfinite(np.r_[error, half]).all() or not upright(s.rotation, 5)
            or np.linalg.norm(error[:2]) > (.008 if tray else .012)
            or abs(error[2]) > (.004 if released else .005)
            or (tray and np.max(abs(error[:2])+half[:2]) > (.0375 if released else .0355))):
        raise RuntimeError(f'Placement outside bounds tray={tray} error_mm={error*1000}')


def check_load(arm, uid, s, ref):
    """Use frozen F11 anchors and require three new samples on jaw excursion."""
    for attempt in range(4):
        _, extra = checked(arm.model, s.q, s.f, s.center, s.rotation, SIZE, ref, uid)
        if not extra or attempt == 3:
            return s
        s = fresh(arm, uid)
    raise RuntimeError('F16 unstable grip')


def motion_plan(arm, s, loading):
    """Validate the entire nominal path while the robot is stationary."""
    front = s.center if loading else to_base(support(arm.robot), s.frame)
    pocket = CENTER if loading else s.center
    axis = jaw_axis(s.rotation)
    target = pocket if loading else front
    offset = grasp_offset(arm.model, s.q, SIZE, s.rotation, margin=.008)
    if abs(offset-OFFSET) > .002:
        raise RuntimeError(f'Unexpected finger contact depth {offset}')
    path = plan(arm.model, s.q, front, pocket, axis, loading, offset, s.rotation)
    guard = Guard(arm.model, front[2]-.03)
    count = guard.validate(s.q, path, s.center, target, s.rotation,
                           np.array([0., 0., offset]), unloading=not loading)
    say('PLAN OK', 'LOAD' if loading else 'UNLOAD', 'samples', count,
        'TCP offset_mm', round(offset*1000, 3), 'target', target.round(5))
    return path, guard, axis, offset


def acquire(arm, uid, start, route, guard, axis, offset, loading):
    """Camera-correct the last stroke, verify both contacts and prove the lift."""
    arm.refresh()
    arm.motion(arm.opened)
    say('OPEN APPROACH')
    for q in route.approach:
        arm.move_q(q)
    anchor = start.world if loading else start.center
    for goal in route.descent:
        s = fresh(arm, uid)
        current = s.world if loading else s.center
        if np.linalg.norm(current-anchor) > .004:
            raise RuntimeError('Source moved before closure')
        point = arm.model.fk(goal)[0]+s.center-start.center
        q = solve(arm.model, point, axis, s.q)
        if max(abs(q-s.q)) > .23:
            raise RuntimeError('Descent branch changed')
        guard.stroke(s.q, [q], s.center, s.rotation, None)
        arm.move_q(q)
    for attempt in range(3):
        s = settled(arm, uid)
        goal = s.center+[0., 0., offset]
        if np.linalg.norm(arm.model.fk(s.q)[0]-goal) <= .00125:
            break
        if attempt == 2 or np.linalg.norm(arm.model.fk(s.q)[0]-goal) > .005:
            raise RuntimeError('No bounded visual correction')
        q = solve(arm.model, goal, axis, s.q)
        guard.stroke(s.q, [q], s.center, s.rotation, None)
        arm.move_q(q)
    endpoint(arm.model, s, SIZE, offset, axis)
    say('ALIGNED', uid, s.center.round(5))
    p = arm.model.fk(s.q)[0]
    top = np.r_[p[:2], .076 if loading else .103]
    if loading:
        lift = ik_path(arm.model, s.q, line(p, top, .018), axis)
        guard.stroke(s.q, lift, None, s.rotation, p-s.center, np.full(2, .0155))
    else:
        lift = exit_lift(arm.model, s.q, s.center, s.rotation, axis, 'ALIGNED')
        guard.extraction(s.q, lift, s.center, s.rotation, p-s.center, np.full(2, .0155))
    evidence = close_verified(
        arm, uid, SIZE, s.center.copy(),
        guard=lambda phase, data: closing_guard(
            arm, uid, s, SIZE, offset, axis, phase, data))
    held = confirm_closed(arm, uid, s, SIZE, offset, axis, evidence)
    if not loading:
        p = arm.model.fk(held.q)[0]
        lift = exit_lift(arm.model, held.q, held.center, held.rotation, axis, 'CLOSED')
        guard.extraction(held.q, lift, held.center, held.rotation, p-held.center, held.f)
    arm.move_q(lift[0])
    last, ref = probe_and_reference(arm, uid, SIZE, held, evidence)
    if not loading:
        bottom = last.center[2]-(abs(last.rotation[2]) @ (DIMS/2))
        clearance = bottom-.020
        say('EXIT PROBE V2', uid, 'bottom_above_rails_mm', round(1000*clearance, 3),
            'gaps_mm', np.round(1000*rail_gaps(last.center, last.rotation), 3))
        if (clearance < .001 or np.linalg.norm(last.center[:2]-held.center[:2]) > .005):
            raise RuntimeError('F16 extraction did not clear the pocket')
    for q in lift[1:]:
        arm.move_q(q)
        last = verify_loaded_lift_step(arm, uid, SIZE, held, last, ref)
    rise = last.center[2]-held.center[2]
    if rise < top[2]-p[2]-.005:
        raise RuntimeError('Short lift')
    say('LIFT VERIFIED', uid, 'rise_mm', round(rise*1000, 2))
    return last, ref


def transfer(arm, uid, s, ref, route, guard, axis, loading, world):
    """Recheck measured payload and target before each small motion."""
    model = arm.model
    say('SWING', uid, len(route.swing))
    for k, q in enumerate(route.swing):
        s = check_load(arm, uid, s, ref)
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
        s = check_load(arm, uid, s, ref)
        target = CENTER if loading else to_base(world, s.frame)
        tcp = model.fk(s.q)[0]
        delta = target-s.center+[0., 0., .0015]
        if np.linalg.norm(delta[:2]) > .010 or delta[2] > .004:
            raise RuntimeError(f'Unsafe setdown correction {delta}')
        if np.linalg.norm(delta) <= .00125:
            break
        goal = tcp+delta*min(1., .009/max(np.linalg.norm(delta), 1e-8))
        q = solve(model, goal, axis, s.q)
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
        s = check_load(arm, uid, fresh(arm, uid), ref)
        target = CENTER if loading else to_base(world, s.frame)
        validate_release(s, target, loading)
    say('RELEASE VERIFIED TARGET', uid, 'error_mm', ((s.center-target)*1000).round(2))
    arm.motion(arm.opened)
    s = settled(arm, uid)
    validate_release(s, CENTER if loading else to_base(world, s.frame), loading, True)
    retreat = list(reversed([hover]+down[:-1]))+interpolate(hover, np.zeros(5), .12)
    guard.stroke(s.q, retreat, s.center, s.rotation, None)
    for q in retreat:
        arm.move_q(q)
    arm.pocket(uid if loading else None)
    s = settled(arm, uid)
    validate_release(s, CENTER if loading else to_base(world, s.frame), loading, True)
    if max(abs(s.f-model.open)) > .0015 or max(abs(s.q)) > .018:
        raise RuntimeError('Arm did not clear the load')
    say('LOAD VERIFIED' if loading else 'UNLOAD VERIFIED', uid, 'world', s.world.round(5))


def execute(mode, robot):
    """Use a single ROS joint owner and preserve the original cube identity."""
    arm = TrayArm(robot)
    try:
        arm.initialize()
        arm.exclusive()
        AutomaticArm.model_ready(arm)
        arm.refresh()
        uid = None
        world = support(robot)
        loading_first = mode not in ('unload', 'plan-unload')
        for loading in ([True, False] if mode == 'cycle' else [loading_first]):
            uid, s = locate(arm, loading, uid)
            if loading:
                world = s.world.copy()
            route, guard, axis, offset = motion_plan(arm, s, loading)
            if mode in ('plan', 'plan-unload'):
                break
            s, ref = acquire(arm, uid, s, route, guard, axis, offset, loading)
            transfer(arm, uid, s, ref, route, guard, axis, loading, world)
        print('PASS F16', mode.upper(), robot, 'uid', uid, flush=True)
    finally:
        arm.destroy_node()
