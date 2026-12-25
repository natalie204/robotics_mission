"""F06 short, fixed-heading mobile manipulation using F04 and F05."""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import rclpy
from robotics_control.f04_math import wrap
from robotics_control.f04_ros import Navigator, config_path, make_pose
from robotics_control.f05_diagnostics import DiagnosticArm
from robotics_control.f05_grasp_geometry import collision_shapes
from robotics_control.f05_vision import fuse
from robotics_control.f06_alignment import (
    align_and_descend, closing_guard, confirm_closed, fresh,
)
from robotics_control.f06_grip import close_verified
from robotics_control.f06_loaded_grip import (
    log_loaded, probe_and_reference, validate_carry_payload, validate_loaded,
    verify_loaded_hold, verify_loaded_lift_step,
)
from robotics_control.f06_math import (
    check_leg, station, to_base, to_world, transform,
)
from sensor_msgs.msg import JointState
from std_msgs.msg import String


def wait_until(node, predicate, description, timeout=12):
    """Process feedback while waiting for ROS graph or fresh sensors."""
    end = time.monotonic() + timeout
    while time.monotonic() < end and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=0.1)
        if predicate():
            return
    raise RuntimeError(description)


class MobileArm(DiagnosticArm):
    """Stationary F05 client with calibrated world-frame perception."""

    def frame(self):
        """Use fresh GPS and IMU with F04 calibrated heading."""
        now = time.monotonic()
        if (self.gps is None or self.imu is None or
                now-min(self.gps_time, self.imu_time) > 0.7 or
                abs(self.gps_time-self.imu_time) > 0.35):
            raise RuntimeError('Missing fresh GPS/IMU for coordinate conversion')
        cal = json.loads(config_path(self.robot).read_text())
        yaw = cal['yaw_sign'] * wrap(float(self.imu[2])-cal['yaw_zero'])
        if max(abs(self.imu[0]), abs(self.imu[1])) > 0.15:
            raise RuntimeError('Base tilt too large')
        return transform(self.gps, self.imu, yaw), yaw

    def base_pose(self):
        """Read the world XY and calibrated yaw."""
        frame, yaw = self.frame()
        return np.array([*frame[0][:2], yaw])

    def cube_world(self, uid):
        """Require a fresh recognition observation of the requested cube."""
        p = self.observe(uid)
        frame, _ = self.frame()
        return to_world(p, frame)

    def verify_world(self, uid, expected, seconds=4, tolerance=0.035, z_tolerance=0.015):
        """Confirm same-ID cube at a world target with repeated fresh samples."""
        end = time.monotonic() + seconds
        last = -math.inf
        good = 0
        while time.monotonic() < end:
            self.spin()
            self.exclusive()
            if self.vision_time == last or time.monotonic()-self.vision_time > 0.6:
                continue
            last = self.vision_time
            if uid not in self.objects:
                good = 0
                continue
            try:
                frame, _ = self.frame()
                p = to_world(self.objects[uid][0], frame)
            except RuntimeError:
                good = 0
                continue
            if np.linalg.norm(p-expected) <= tolerance and abs(p[2]-expected[2]) <= z_tolerance:
                good += 1
                if good >= 3:
                    print('CUBE WORLD VERIFIED:', uid, p.round(4).tolist(), flush=True)
                    return p
            else:
                good = 0
        raise RuntimeError(f'Cube {uid} not confirmed near world target {expected}')

    def envelope(self, q, f, cube=None, size=0.06):
        """Conservative XY radius of exported arm primitives and payload."""
        radius = 0.34  # F04 base geometry allowance; the arm can extend farther.
        signs = np.array([[a, b, c] for a in [-1, 1] for b in [-1, 1]
                          for c in [-1, 1]])
        for link, _, local, dims in collision_shapes(self.model):
            t = self.model.tf(link, q, f) @ local
            corners = t[:3, 3] + (signs*dims/2) @ t[:3, :3].T
            radius = max(radius, float(np.max(np.linalg.norm(corners[:, :2], axis=1))))
        if cube is not None:
            radius = max(radius, float(np.linalg.norm(cube[:2])+size*math.sqrt(2)/2))
        return radius

    def pick(self, uid, size, lift):
        """Use initial F05 hover, then live visual alignment, closure and lift."""
        plan = self.plan(uid, None, size, lift)
        uid, center, _, approach, _, _, _, _, _, lift = plan
        self.exclusive()
        self.grip('open')
        self.follow('APPROACH', approach)
        # F06_VISUAL_ALIGNMENT_V1: no blind descent or stale lift waypoints.
        aligned, ascent, offset, axis = align_and_descend(self, uid, size, lift, center)
        pickup_world = aligned.world.copy()
        # F06_ADAPTIVE_CONTACT_V1: per-pick measured plateau, not a nominal gap verdict.
        evidence = close_verified(
            self, uid, size, aligned.center.copy(),
            guard=lambda phase, data: closing_guard(
                self, uid, aligned, size, offset, axis, phase, data))
        held = confirm_closed(self, uid, aligned, size, offset, axis, evidence)
        # F06_LOADED_REFERENCE_V1: prove lift before freezing the loaded grip frame.
        self.follow('PROBE LIFT', ascent[:1])
        previous, loaded = probe_and_reference(self, uid, size, held, evidence)
        print('PROBE LIFT VERIFIED: same cube rose with measured jaws', flush=True)
        for q in ascent[1:]:
            self.follow('LIFT', [q])
            previous = verify_loaded_lift_step(self, uid, size, held, previous, loaded)
        lifted_world = previous.world
        if lifted_world[2]-pickup_world[2] < lift-0.012:
            raise RuntimeError('Same cube did not rise sufficiently in world Z')
        print('PICK VERIFIED:', uid, 'world rise_m=', lifted_world[2]-pickup_world[2],
              flush=True)
        stable = verify_loaded_hold(self, uid, size, previous, loaded)
        p, q, f = stable.center, stable.q, stable.f
        radius = self.envelope(q, f, p, size)
        print(f'CARRY ENVELOPE radius_m={radius:.3f}', flush=True)
        if radius > 0.48:
            raise RuntimeError('Arm/payload extends beyond F04 laboratory allowance')
        return {'uid': uid, 'model': self.model, 'q': q.copy(), 'relative': p.copy(),
                'size': size, 'pickup_world': pickup_world.copy(), 'lift': lift,
                'loaded_grip': loaded}

    def place_at(self, payload, target):
        """Plan short stationary placement from the measured held position."""
        uid, size = payload['uid'], payload['size']
        state = fresh(self, uid)
        held, q0, f = state.center, state.q, state.f
        obs, slip, residual = validate_loaded(
            self.model, q0, f, held, state.rotation, size, payload['loaded_grip'], uid)
        if np.max(np.abs(q0-payload['q'])) > 0.035:
            raise RuntimeError('Payload arm posture changed after navigation')
        log_loaded('ARRIVAL GRIP VERIFIED', obs, slip, residual)
        frame, _ = self.frame()
        desired = to_base(target, frame)
        if np.linalg.norm(desired[:2]-held[:2]) > 0.10:
            raise RuntimeError('Arrival too far for this short stationary placement')
        for other, (p, _) in self.objects.items():
            if other != uid and np.linalg.norm(p[:2]-desired[:2]) < size*1.7:
                raise RuntimeError(f'Visible cube {other} occupies placement')
        tcp, approach, sep = self.model.fk(q0)
        if -approach[2] < math.cos(math.radians(3)):
            raise RuntimeError('Held arm is not in vertical grasp pose')
        axis = np.r_[sep[:2], 0.]
        axis /= np.linalg.norm(axis)
        offset = tcp-held
        final = desired+offset
        above = np.array([final[0], final[1], tcp[2]])
        if above[2]-final[2] < 0.05:
            raise RuntimeError('Insufficient height for placing on selected surface')
        sideways = self.model.waypoints(tcp, above, axis, q0, spacing=0.015)
        lower = self.model.waypoints(above, final, axis, sideways[-1], spacing=0.02)
        retreat = list(reversed([sideways[-1]]+lower[:-1]))
        floor = desired[2]-size/2
        # F05-style check for finger pads; payload bottom must not go below floor.
        for q in sideways+lower+retreat:
            p = self.model.fk(q)[0]
            if p[2]-offset[2]-size/2 < floor-0.008:
                raise RuntimeError('Planned payload penetrates support')
            for link, t, dims in self.model.chosen:
                box = self.model.tf(link, q, self.model.open) @ t
                bottom = box[2, 3]-np.dot(np.abs(box[2, :3]), dims)/2
                if bottom < floor-0.002:
                    raise RuntimeError('Planned pad penetrates support')
        print('PLACE PLAN OK world=', target.round(4), 'local=', desired.round(4),
              flush=True)
        for q in sideways:
            self.follow('PLACE_ABOVE', [q])
            state = fresh(self, uid)
            validate_loaded(self.model, state.q, state.f, state.center,
                            state.rotation, size, payload['loaded_grip'], uid)
        for q in lower[:-1]:
            self.follow('PLACE_LOWER', [q])
            state = fresh(self, uid)
            validate_loaded(self.model, state.q, state.f, state.center,
                            state.rotation, size, payload['loaded_grip'], uid)
        # At setdown the support may take the load; require actual world target.
        self.follow('PLACE_LOWER', lower[-1:])
        # Do not release at an unverified location.
        self.verify_world(uid, target, tolerance=0.025, z_tolerance=0.010)
        self.grip('open')
        self.follow('PLACE_RETREAT', retreat)
        self.verify_world(uid, target, tolerance=0.035)
        end = time.monotonic()+2
        while time.monotonic() < end:
            self.verify_world(uid, target, seconds=2, tolerance=0.035)
        print('PASS F06: same cube transported and placed at world target', flush=True)


class CarryNavigator(Navigator):
    """Exclusive F04 navigator with read-only payload feedback during travel."""

    def __init__(self, robot, payload=None):
        """Install monitoring before spinning F04's timer."""
        super().__init__(robot)
        self.payload = payload
        self.joints = {}
        self.objects = {}
        self.joint_time = self.vision_time = -math.inf
        self.last_payload_log = -math.inf
        self.create_subscription(JointState, 'motor_states', self.on_motor_state, 1)
        self.create_subscription(String, 'f05_objects', self.on_cube_state, 1)

    def on_motor_state(self, msg):
        """Cache measured joint positions, including fingers."""
        if len(msg.name) == len(msg.position):
            self.joints = dict(zip(msg.name, msg.position))
            self.joint_time = time.monotonic()

    def on_cube_state(self, msg):
        """Track the original physical cube without sending arm commands."""
        self.objects = fuse(json.loads(msg.data))
        self.vision_time = time.monotonic()

    def check_payload(self):
        """Stop on actual slip, missing same-ID vision or loss of frozen contact."""
        if self.payload is None:
            return
        now = time.monotonic()
        obs, slip, residual = validate_carry_payload(
            self.payload, self.joints, self.objects, self.joint_time, self.vision_time, now)
        if now-self.last_payload_log >= 1.0:
            log_loaded('CARRY GRIP VERIFIED', obs, slip, residual)
            self.last_payload_log = now

    def send(self, values):
        """Limit carrying speeds relative to the already constrained F04 driver."""
        factor = 0.45 if self.payload is not None else 1.0
        super().send(np.asarray(values)*factor)

    def tick(self):
        """Stop the navigation goal before applying wheel commands on payload loss."""
        if self.goal is not None and self.payload is not None:
            try:
                self.check_payload()
            except (RuntimeError, ValueError, KeyError) as exc:
                self.finish('BLOCKED', str(exc))
        super().tick()


def new_arm(robot):
    """Wait for exclusive stationary arm ownership after destroying navigator."""
    arm = MobileArm(robot)
    try:
        arm.initialize()
        wait_until(arm, lambda: arm.count_publishers(arm.prefix+'wheel_velocity_cmd') == 0,
                   'Wheel publisher still present; stop other navigator')
        arm.exclusive()
        arm.model_ready()
        arm.refresh()
        def localization_ready():
            try:
                arm.frame()
                return True
            except RuntimeError:
                return False
        wait_until(arm, localization_ready, 'Base localization not ready')
        return arm
    except Exception:
        arm.destroy_node()
        raise


def drive(robot, goal, payload=None):
    """Run F04 alone, with a stop and destruction before next arm operation."""
    nav = CarryNavigator(robot, payload)
    try:
        nav.wait_ready()
        wait_until(nav, lambda: nav.count_publishers('/'+robot+'/joint_position_cmd') == 0,
                   'Joint publisher still present; stop arm client')
        def navigation_ready():
            try:
                nav.ready_pose()
                return True
            except ValueError:
                return False
        wait_until(nav, navigation_ready, 'F04 navigator or wheel ownership not ready')
        start = nav.ready_pose()
        check_leg(robot, start, goal, carrying=payload is not None)
        if payload is not None:
            def ready():
                try:
                    nav.check_payload()
                    return True
                except (RuntimeError, ValueError, KeyError):
                    return False
            wait_until(nav, ready, 'Payload monitor not ready')
        print('NAVIGATE:', robot, 'from', start, 'to', goal.tolist(),
              'carrying=', payload is not None, flush=True)
        nav.on_goal(make_pose(*goal, nav.get_clock().now().to_msg()))
        deadline = time.monotonic()+160
        last = -math.inf
        while time.monotonic() < deadline and rclpy.ok():
            rclpy.spin_once(nav, timeout_sec=0.1)
            if time.monotonic()-last > 3:
                print('NAV STATUS:', nav.state, nav.reason, flush=True)
                last = time.monotonic()
            if nav.state == 'SUCCEEDED':
                if payload is not None:
                    nav.check_payload()
                print('NAV SUCCEEDED:', nav.pose(), flush=True)
                return
            if nav.state in ('BLOCKED', 'REJECTED', 'CANCELED'):
                raise RuntimeError(f'Navigation {nav.state}: {nav.reason}')
        raise RuntimeError('F06 navigation timeout')
    finally:
        if rclpy.ok():
            nav.stop()
            # Process zero commands, then relinquish wheel publisher.
            for _ in range(3):
                nav.stop()
                time.sleep(0.10)
        nav.destroy_node()


def run(args):
    """Sequence perception, empty approach, verified pickup, carry and placement."""
    robot = args.robot
    arm = None
    try:
        arm = new_arm(robot)
        if args.command != 'inspect' and np.max(np.abs(arm.angles())) > 0.08:
            raise RuntimeError('Reset lab to initial upright arm pose before F06')
        uid, _ = arm.target(args.cube_id)
        world = arm.cube_world(uid)
        start = arm.base_pose()
        yaw = start[2]
        goal_xy = station(world[:2], [0.42, 0.0], yaw)
        goal = np.r_[goal_xy, yaw]
        print('CUBE WORLD:', uid, world.round(4), 'PICKUP STATION:', goal.round(4),
              flush=True)
        if args.command == 'inspect':
            return
        drop = None
        if args.command == 'cycle':
            drop = np.array([*args.drop, world[2]])
            check_leg(robot, goal, np.r_[station(drop[:2], [0.42, 0], yaw), yaw], True)
        if args.stage:
            stage = start.copy()
            stage[:2] += np.array([-math.sin(yaw), math.cos(yaw)])*args.stage
            if arm.envelope(arm.angles(), np.array(list(
                    arm.current(arm.fingers).values()))) > 0.48:
                raise RuntimeError('Initial arm footprint exceeds lab allowance')
            arm.destroy_node()
            arm = None
            drive(robot, stage)
            arm = new_arm(robot)
            world = arm.cube_world(uid)
            yaw = start[2]
            goal = np.r_[station(world[:2], [0.42, 0], yaw), yaw]
        arm.destroy_node()
        arm = None
        drive(robot, goal)
        arm = new_arm(robot)
        position = arm.observe(uid)
        print('APPROACH VERIFIED: cube relative to base', position.round(4), flush=True)
        # Dry run model feasibility after localization (no arm movement in approach).
        if args.command == 'approach':
            arm.plan(uid, None, args.size, args.lift)
            print('PASS F06 approach: live cube reachable after navigation', flush=True)
            return
        payload = arm.pick(uid, args.size, args.lift)
        # Use the measured carried location to derive actual destination station.
        drop[2] = payload['pickup_world'][2]
        target = np.r_[station(drop[:2], payload['relative'][:2], yaw), yaw]
        check_leg(robot, arm.base_pose(), target, carrying=True)
        arm.destroy_node()
        arm = None
        drive(robot, target, payload)
        arm = new_arm(robot)
        arm.place_at(payload, drop)
    finally:
        if arm is not None:
            arm.destroy_node()


def main():
    """Run F06 from the workspace with existing calibrations and lab launch."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['inspect', 'approach', 'cycle'])
    parser.add_argument('robot', choices=['robot1', 'robot2'])
    parser.add_argument('--cube-id', type=int)
    parser.add_argument('--drop', type=float, nargs=2, metavar=('WORLD_X', 'WORLD_Y'))
    parser.add_argument('--stage', type=float, default=0.0,
                        help='Optional empty lateral detour to exercise approach')
    parser.add_argument('--size', type=float, default=0.06)
    parser.add_argument('--lift', type=float, default=0.10)
    args = parser.parse_args()
    if args.command == 'cycle' and args.drop is None:
        parser.error('cycle requires --drop WORLD_X WORLD_Y')
    if (not -0.30 <= args.stage <= 0.30 or not 0.02 <= args.size <= 0.15
            or not 0.07 <= args.lift <= 0.20):
        parser.error('Invalid stage, cube width or lift')
    if args.drop is not None and not np.isfinite(args.drop).all():
        parser.error('Invalid drop coordinates')
    if not Path(config_path(args.robot)).is_file():
        parser.error('F04 calibration missing; use the validated F04 calibration')
    rclpy.init(args=[])
    try:
        run(args)
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        print('BLOCKED F06:', exc, flush=True)
        print('No automatic release on failure; inspect simulation before recovery.',
              flush=True)
        raise SystemExit(1) from exc
    finally:
        if rclpy.ok():
            rclpy.shutdown()
