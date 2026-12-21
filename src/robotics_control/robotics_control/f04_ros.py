"""F04 ROS 2 localization, calibration, navigation and acceptance CLI."""
import argparse
import json
import math
from pathlib import Path
import time

from geometry_msgs.msg import PointStamped, PoseStamped, Twist, Vector3Stamped
import numpy as np
import rclpy
from rclpy.node import Node
from robotics_control.f04_math import (
    fit_matrix, plan, rotation, safe_point, safe_segment, velocity_to_goal,
    wheel_command, wrap,
)
from std_msgs.msg import Empty, Float64MultiArray, String


def config_path(robot):
    """Store measured calibration in the workspace, not the install tree."""
    return Path.cwd() / 'config' / ('f04_' + robot + '.json')


def make_pose(x, y, yaw, stamp):
    """Construct a world-frame planar PoseStamped."""
    p = PoseStamped()
    p.header.frame_id = 'world'
    p.header.stamp = stamp
    p.pose.position.x, p.pose.position.y = float(x), float(y)
    p.pose.orientation.z = math.sin(yaw / 2)
    p.pose.orientation.w = math.cos(yaw / 2)
    return p


def goal_id(msg):
    """Identify a goal by its timestamp."""
    return f'{msg.header.stamp.sec}:{msg.header.stamp.nanosec}'


# F04_SENSOR_RECOVERY_V1
class SensorUnavailable(ValueError):
    """Temporary loss of fresh GPS or IMU."""


class Telemetry(Node):
    """Read the F03 sensors and publish its existing raw wheel commands."""

    def __init__(self, robot, name):
        super().__init__(name, namespace='/' + robot)
        self.robot = robot
        self.gps = self.imu = self.inventory = None
        self.gps_time = self.imu_time = -math.inf
        self.create_subscription(PointStamped, 'gps_position', self.on_gps, 1)
        self.create_subscription(Vector3Stamped, 'imu_rpy', self.on_imu, 1)
        self.create_subscription(String, 'device_inventory', self.on_inventory, 10)
        self.wheels = self.create_publisher(Float64MultiArray, 'wheel_velocity_cmd', 10)

    def on_gps(self, msg):
        """Cache the GPS reading."""
        self.gps = (msg.point.x, msg.point.y, msg.point.z)
        self.gps_time = time.monotonic()

    def on_imu(self, msg):
        """Cache the IMU reading."""
        self.imu = (msg.vector.x, msg.vector.y, msg.vector.z)
        self.imu_time = time.monotonic()

    def on_inventory(self, msg):
        """Cache real motor name order."""
        try:
            self.inventory = json.loads(msg.data)
        except ValueError:
            self.inventory = None

    def raw_pose(self):
        """Reject missing, stale, invalid or tilted sensor readings."""
        now = time.monotonic()
        if (self.gps is None or self.imu is None
                or now - min(self.gps_time, self.imu_time) > 0.45
                or abs(self.gps_time - self.imu_time) > 0.25):
            raise SensorUnavailable(
                f'Missing or stale GPS/IMU: GPS age={now-self.gps_time:.3f}s, '
                f'IMU age={now-self.imu_time:.3f}s, '
                f'receive gap={abs(self.gps_time-self.imu_time):.3f}s'
            )
        if not all(math.isfinite(v) for v in (*self.gps, *self.imu)):
            raise ValueError('Non-finite GPS/IMU')
        if max(abs(self.imu[0]), abs(self.imu[1])) > 0.25:
            raise ValueError('Robot tilt exceeds limit')
        expected_z = 0.12 if self.robot == 'robot1' else 0.32
        if abs(self.gps[2] - expected_z) > 0.12:
            raise ValueError('Unexpected elevation')
        return self.gps[0], self.gps[1], self.imu[2]

    def send(self, values):
        """Publish four raw wheel rates."""
        self.wheels.publish(Float64MultiArray(data=[float(v) for v in values]))

    def stop(self):
        """Send a zero wheel command."""
        self.send([0.0] * 4)

    def wait_ready(self):
        """Wait for telemetry and the driver subscription."""
        end = time.monotonic() + 15
        while time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=0.1)
            try:
                pose = self.raw_pose()
                if self.inventory and self.wheels.get_subscription_count():
                    return pose
            except ValueError:
                pass
        raise RuntimeError('No live F03 telemetry/driver; run the F03 launch first')


def calibrate(node):
    """Identify a 3x4 response matrix at two orientations, with safety checks."""
    start = node.wait_ready()
    expected = (-2.5, 0) if node.robot == 'robot1' else (0, 0)
    if math.dist(start[:2], expected) > 0.15:
        raise RuntimeError('Reset the world to F03 initial pose before calibration')
    if node.count_publishers('/' + node.robot + '/wheel_velocity_cmd') != 1:
        raise RuntimeError('Stop other wheel publishers before calibration')
    yaw0 = start[2]
    order = node.inventory['wheel_order']
    if len(order) != 4:
        raise ValueError('Four wheel motors required')
    patterns = np.array([[1, 1, 1, 1], [1, -1, 1, -1],
                         [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float)
    samples = []

    def drive(values, seconds):
        deadline = time.monotonic() + seconds
        last = -math.inf
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.025)
            pose = node.raw_pose()
            if not safe_point(node.robot, pose[:2]) or math.dist(pose[:2], start[:2]) > 0.42:
                node.stop()
                raise RuntimeError('Calibration drift or boundary limit')
            now = time.monotonic()
            if now - last >= 0.09:
                node.send(values)
                last = now

    def sweep():
        for pattern in patterns:
            for direction in (1, -1):
                command = direction * 1.5 * pattern
                a = node.raw_pose()
                t0 = time.monotonic()
                drive(command, 1.5)
                duration = time.monotonic() - t0
                drive(np.zeros(4), 0.45)
                b = node.raw_pose()
                samples.append((command, a, b, duration))
                print('Pulse:', command.tolist(), 'delta:', np.round(
                    [b[0] - a[0], b[1] - a[1], wrap(b[2] - a[2])], 4), flush=True)

    try:
        sweep()
        first, _ = fit_matrix(samples, yaw0, 1)
        if np.linalg.matrix_rank(first, tol=0.004) != 3:
            raise RuntimeError('Rank < 3: check wheel friction and movement')
        yaw_command = wheel_command(first, [0, 0, 0.24], 1.5)
        for _ in range(40):
            if wrap(node.raw_pose()[2] - yaw0) >= 0.65:
                break
            drive(yaw_command, 0.25)
        else:
            raise RuntimeError('Could not rotate for yaw sign validation')
        drive(np.zeros(4), 0.5)
        sweep()
        candidates = sorted(
            [(sign, *fit_matrix(samples, yaw0, sign)) for sign in (-1, 1)],
            key=lambda item: item[2],
        )
        sign, matrix, error = candidates[0]
        if np.linalg.matrix_rank(matrix, tol=0.004) != 3:
            raise RuntimeError('Calibration matrix is not full row rank')
        if error > 0.025 or candidates[1][2] - error < 0.002:
            raise RuntimeError(
                f'Ambiguous yaw sign or noisy fit: errors {error:.4f}, {candidates[1][2]:.4f}'
            )
        path = config_path(node.robot)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {'robot': node.robot, 'wheel_order': order, 'yaw_zero': yaw0,
                  'yaw_sign': sign, 'matrix': matrix.tolist(), 'xy_rmse': error}
        path.write_text(json.dumps(record, indent=2) + '\n')
        print(f'PASS calibration: {path}\n{json.dumps(record, indent=2)}')
    finally:
        node.stop()


class Navigator(Telemetry):
    """Drive validated goals and manual velocity through the F03 driver."""

    def __init__(self, robot):
        super().__init__(robot, 'navigation')
        self.calibration = json.loads(config_path(robot).read_text())
        self.matrix = np.asarray(self.calibration['matrix'], dtype=float)
        if (self.calibration['robot'] != robot or self.matrix.shape != (3, 4)
                or not np.isfinite(self.matrix).all()
                or np.linalg.matrix_rank(self.matrix, tol=0.004) != 3
                or self.calibration['yaw_sign'] not in (-1, 1)):
            raise ValueError('Invalid calibration')
        self.pose_pub = self.create_publisher(PoseStamped, 'pose', 10)
        self.status_pub = self.create_publisher(String, 'nav_status', 10)
        self.create_subscription(PoseStamped, 'goal_pose', self.on_goal, 10)
        self.create_subscription(Twist, 'cmd_vel', self.on_manual, 10)
        self.create_subscription(Empty, 'nav_cancel', self.on_cancel, 10)
        self.goal = None
        self.identifier = ''
        self.state = 'IDLE'
        self.reason = ''
        self.manual = np.zeros(3)
        self.manual_time = -math.inf
        self.deadline = 0.0
        self.within_since = None
        self.last_status = 0.0
        self.sensor_hold_started = None
        self.sensor_stable_since = None
        self.create_timer(0.10, self.tick)

    def pose(self):
        """Map IMU heading onto the initial world heading of zero."""
        x, y, yaw = self.raw_pose()
        yaw = self.calibration['yaw_sign'] * wrap(yaw - self.calibration['yaw_zero'])
        return x, y, yaw

    def ready_pose(self):
        """Require a valid pose, wheel order and exclusive wheel publisher."""
        pose = self.pose()
        if not self.inventory or self.inventory['wheel_order'] != self.calibration['wheel_order']:
            raise ValueError('Waiting for matching motor inventory')
        if self.count_publishers('/' + self.robot + '/wheel_velocity_cmd') != 1:
            raise ValueError('Conflicting wheel publisher; stop raw commands')
        if not safe_point(self.robot, pose[:2]):
            raise ValueError('Outside safe center area')
        return pose

    def finish(self, state, reason):
        """End goal and clear manual motion."""
        self.goal = None
        self.manual_time = -math.inf
        self.state, self.reason = state, reason
        self.within_since = None
        self.sensor_hold_started = None
        self.sensor_stable_since = None
        self.stop()

    def on_goal(self, msg):
        """Accept only valid world-frame targets in safe space."""
        self.identifier = goal_id(msg)
        self.manual_time = -math.inf
        try:
            p, q = msg.pose.position, msg.pose.orientation
            if (msg.header.frame_id != 'world'
                    or not all(math.isfinite(v) for v in (p.x, p.y, q.x, q.y, q.z, q.w))
                    or abs(q.x) + abs(q.y) > 1e-5
                    or abs(math.hypot(q.z, q.w) - 1) > 0.01):
                raise ValueError('Expected world-frame planar pose and unit quaternion')
            goal = (p.x, p.y, wrap(2 * math.atan2(q.z, q.w)))
            pose = self.ready_pose()
            plan(self.robot, pose[:2], goal[:2])
            self.goal = goal
            self.state, self.reason = 'ACTIVE', ''
            self.within_since = None
            self.sensor_hold_started = None
            self.sensor_stable_since = None
            self.deadline = time.monotonic() + 300
        except ValueError as exc:
            self.finish('REJECTED', str(exc))

    def on_manual(self, msg):
        """Accept short-lived body-frame Twist only when no goal is running."""
        values = np.array([msg.linear.x, msg.linear.y, msg.angular.z])
        if self.goal is None and np.isfinite(values).all():
            norm = np.linalg.norm(values[:2])
            limit = 0.055 if self.robot == 'robot2' else 0.075
            if norm > limit:
                values[:2] *= limit / norm
            values[2] = np.clip(values[2], -0.25, 0.25)
            self.manual, self.manual_time = values, time.monotonic()
            self.state, self.reason = 'MANUAL', ''

    def on_cancel(self, _):
        """Stop an active goal immediately."""
        self.finish('CANCELED', 'Cancel requested')

    def tick(self):
        """Publish localization and apply constrained navigation commands."""
        now = time.monotonic()
        pose = None
        try:
            pose = self.ready_pose()
            self.pose_pub.publish(make_pose(*pose, self.get_clock().now().to_msg()))
            twist = np.zeros(3)
            recovering = self.sensor_hold_started is not None
            if recovering:
                if now - self.sensor_hold_started >= 2.0:
                    raise ValueError('GPS/IMU recovery timeout')
                if self.sensor_stable_since is None:
                    self.sensor_stable_since = now
                elif now - self.sensor_stable_since >= 0.2:
                    self.sensor_hold_started = None
                    self.sensor_stable_since = None
                    self.state, self.reason = 'ACTIVE', ''
                    recovering = False
            if recovering:
                # A valid reading is back, but hold until stable.
                self.stop()
            elif self.goal is not None:
                if now > self.deadline:
                    raise ValueError('Goal timeout')
                twist, reached = velocity_to_goal(self.robot, pose, self.goal)
                if reached:
                    if self.within_since is None:
                        self.within_since = now
                    elif now - self.within_since >= 0.5:
                        self.finish('SUCCEEDED', 'Within 3 cm and 0.06 rad')
                else:
                    self.within_since = None
            elif now - self.manual_time <= 0.35:
                twist = self.manual.copy()
            elif self.state == 'MANUAL':
                self.finish('IDLE', 'Manual command expired')
            prediction = np.array(pose[:2]) + rotation(pose[2]) @ twist[:2] * 0.5
            if not safe_segment(self.robot, pose[:2], prediction):
                raise ValueError('Predicted motion violates safe boundary')
            self.send(wheel_command(self.matrix, twist))
        except SensorUnavailable as exc:
            if self.goal is None:
                self.finish('BLOCKED', str(exc))
            else:
                self.stop()
                self.within_since = None
                self.sensor_stable_since = None
                if self.sensor_hold_started is None:
                    self.sensor_hold_started = now
                if now - self.sensor_hold_started >= 2.0 or now >= self.deadline:
                    self.finish('BLOCKED', 'GPS/IMU recovery timeout: ' + str(exc))
                else:
                    self.state, self.reason = 'WAITING_FOR_SENSORS', str(exc)
        except (ValueError, KeyError) as exc:
            self.finish('BLOCKED', str(exc))
        if now - self.last_status >= 0.2:
            self.last_status = now
            self.status_pub.publish(String(data=json.dumps({
                'state': self.state, 'reason': self.reason, 'goal_id': self.identifier,
                'pose': pose, 'goal': self.goal,
            })))


def request(robot, target, expected='SUCCEEDED', timeout=310):
    """Send a unique goal and verify correlated terminal status."""
    node = rclpy.create_node('f04_goal_client', namespace='/' + robot)
    pub = node.create_publisher(PoseStamped, 'goal_pose', 10)
    cancel = node.create_publisher(Empty, 'nav_cancel', 10)
    received = {}

    def on_status(msg):
        received.update(json.loads(msg.data))

    node.create_subscription(String, 'nav_status', on_status, 10)
    sent = False
    completed = False
    try:
        until = time.monotonic() + 10
        while pub.get_subscription_count() == 0 or not received.get('pose'):
            if time.monotonic() > until:
                raise RuntimeError('Navigator not ready; check its terminal')
            rclpy.spin_once(node, timeout_sec=0.1)
        msg = make_pose(*target, node.get_clock().now().to_msg())
        identifier = goal_id(msg)
        pub.publish(msg)
        sent = True
        print(f'{robot} goal {target}', flush=True)
        end = time.monotonic() + timeout
        last_print = 0.0
        while time.monotonic() < end and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
            if received.get('goal_id') != identifier:
                continue
            if time.monotonic() - last_print >= 5:
                print(received, flush=True)
                last_print = time.monotonic()
            state = received.get('state')
            if state in ('SUCCEEDED', 'REJECTED', 'BLOCKED', 'CANCELED'):
                completed = True
                if state != expected:
                    raise RuntimeError(f'Expected {expected}, got {received}')
                if expected == 'SUCCEEDED':
                    pose = received['pose']
                    error = math.dist(pose[:2], target[:2])
                    yaw_error = abs(wrap(pose[2] - target[2]))
                    if error > 0.03 or yaw_error > 0.06:
                        raise RuntimeError(f'Excess final error: {error}, {yaw_error}')
                    print(f'PASS {robot}: error={error:.3f} m, yaw={yaw_error:.3f} rad')
                else:
                    print(f'PASS {robot}: {expected}: {received["reason"]}')
                return
        raise RuntimeError('Goal response timeout')
    finally:
        if sent and not completed and rclpy.ok():
            for _ in range(3):
                cancel.publish(Empty())
                time.sleep(0.10)
        node.destroy_node()


def main():
    """Run one F04 operation from the workspace root."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    cal = sub.add_parser('calibrate')
    cal.add_argument('robot', choices=('robot1', 'robot2'))
    nav = sub.add_parser('navigate')
    nav.add_argument('robot', choices=('robot1', 'robot2', 'both'))
    goal = sub.add_parser('goal')
    goal.add_argument('robot', choices=('robot1', 'robot2'))
    goal.add_argument('x', type=float)
    goal.add_argument('y', type=float)
    goal.add_argument('yaw', type=float, nargs='?', default=0.0)
    sub.add_parser('test')
    args = parser.parse_args()
    rclpy.init(args=[])
    nodes = []
    executor = None
    try:
        if args.operation == 'calibrate':
            node = Telemetry(args.robot, 'calibration')
            nodes.append(node)
            calibrate(node)
        elif args.operation == 'navigate':
            names = ('robot1', 'robot2') if args.robot == 'both' else (args.robot,)
            from rclpy.executors import SingleThreadedExecutor
            executor = SingleThreadedExecutor()
            for name in names:
                node = Navigator(name)
                nodes.append(node)
                executor.add_node(node)
            print('F04 navigator started; awaiting sensor data and goals', flush=True)
            executor.spin()
        elif args.operation == 'goal':
            request(args.robot, (args.x, args.y, args.yaw))
        else:
            for target in [(-2.5, -0.5, 0), (-2.4, -2.0, 0),
                           (-2.4, 0.0, 0), (2.4, 0.0, 0),
                           (2.4, -1.0, 0.3)]:
                request('robot1', target)
            for target in [(-0.3, 0, 0), (0.3, 0.25, 0.3), (0, 0, 0)]:
                request('robot2', target)
            request('robot2', (1.0, 0.0, 0.0), expected='REJECTED')
            request('robot1', (0.0, 0.0, 0.0), expected='REJECTED')
            print('F04 goal and boundary acceptance test PASSED')
    except KeyboardInterrupt:
        print('Interrupted; F03 watchdog will stop any remaining wheel command')
    finally:
        for node in nodes:
            if rclpy.ok():
                node.stop()
            node.destroy_node()
        if executor is not None:
            executor.shutdown()
        if rclpy.ok():
            rclpy.shutdown()
