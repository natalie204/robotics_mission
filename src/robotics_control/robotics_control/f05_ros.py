"""F05 ROS 2 arm teach, gripper calibration and physical cycle test."""
import argparse
import json
import math
from pathlib import Path
import time

import rclpy
from rclpy.node import Node
from robotics_control.f05_math import (
    endpoints, obstruction, reached, select_devices, validate_targets,
)
from sensor_msgs.msg import JointState
from std_msgs.msg import String


class ArmClient(Node):
    """Use the F03 feedback and bounded joint command interface."""

    def __init__(self, robot):
        """Create a dedicated client for one stationary robot."""
        super().__init__('f05_arm_client_' + robot)
        self.robot = robot
        self.prefix = '/' + robot + '/'
        self.inventory = None
        self.actual = {}
        self.last = -math.inf
        self.create_subscription(
            String, self.prefix + 'device_inventory', self.on_inventory, 10)
        self.create_subscription(
            JointState, self.prefix + 'motor_states', self.on_state, 10)
        self.pub = self.create_publisher(
            JointState, self.prefix + 'joint_position_cmd', 10)
        self.arms = []
        self.fingers = []
        self.devices = {}
        self.profile = {}

    def on_inventory(self, msg):
        """Record a matching inventory message."""
        data = json.loads(msg.data)
        if data.get('robot') == self.robot:
            self.inventory = data

    def on_state(self, msg):
        """Record the latest named motor measurements."""
        if len(msg.name) == len(msg.position):
            self.actual = dict(zip(msg.name, msg.position))
            self.last = time.monotonic()

    def spin(self):
        """Process ROS feedback."""
        rclpy.spin_once(self, timeout_sec=0.1)

    def ready(self):
        """Wait for driver and live state discovery."""
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            self.spin()
            if (self.inventory and self.actual and
                    time.monotonic() - self.last < 1 and
                    self.pub.get_subscription_count() > 0):
                return
        raise RuntimeError('No fresh state/inventory or joint subscriber. Start Webots.')

    def exclusive(self):
        """Do not command arms alongside another controller or navigator."""
        if self.count_publishers(self.prefix + 'wheel_velocity_cmd'):
            raise RuntimeError('Stop navigator and other wheel publishers first.')
        if self.count_publishers(self.prefix + 'joint_position_cmd') > 1:
            raise RuntimeError('Another arm command publisher exists.')

    def current(self, names):
        """Require fresh finite measured joint positions."""
        if time.monotonic() - self.last > 1:
            raise RuntimeError('Motor feedback stale')
        if any(n not in self.actual or not math.isfinite(self.actual[n]) for n in names):
            raise RuntimeError(f'Missing finite feedback: {names}')
        return {n: self.actual[n] for n in names}

    def refresh(self):
        """Drain queued messages before the next manual action."""
        end = time.monotonic() + 0.4
        while time.monotonic() < end:
            self.spin()

    def load(self, path):
        """Validate saved calibration against current device names and bounds."""
        self.profile = json.loads(path.read_text())
        self.arms, self.fingers, self.devices = select_devices(
            self.inventory, self.profile['arms'], self.profile['fingers'])
        self.opened, self.closed = endpoints(
            self.fingers, self.devices, self.profile['open_at'])
        for pose in self.profile['poses'].values():
            if set(pose) != set(self.arms):
                raise ValueError('Pose does not contain exactly the arm joints')
            validate_targets(pose, self.devices)

    def send(self, targets):
        """Publish a validated bounded position command."""
        self.exclusive()
        validate_targets(targets, self.devices)
        msg = JointState()
        msg.name = list(targets)
        msg.position = list(targets.values())
        self.pub.publish(msg)

    def move(self, targets, tolerance=0.025, timeout=30):
        """Wait for stable fresh position feedback; fail on timeout."""
        self.refresh()
        self.current(targets)
        self.send(targets)
        deadline = time.monotonic() + timeout
        stable = None
        last_sent = time.monotonic()
        while time.monotonic() < deadline:
            self.spin()
            self.exclusive()
            now = time.monotonic()
            if now - self.last > 2:
                raise RuntimeError('Motor feedback stopped; sequence halted')
            if now - last_sent > 0.5:
                self.send(targets)
                last_sent = now
            if now - self.last < 0.6 and reached(self.actual, targets, tolerance):
                stable = stable if stable is not None else now
                if now - stable >= 0.4:
                    return
            else:
                stable = None
        raise RuntimeError(f'Joint timeout; measured {self.actual}')

    def dwell(self, seconds):
        """Wait while requiring fresh arm feedback and exclusive access."""
        stop = time.monotonic() + seconds
        while time.monotonic() < stop:
            self.spin()
            self.exclusive()
            if time.monotonic() - self.last > 2:
                raise RuntimeError('Feedback lost during hold')

    def grip(self, action):
        """Move fingers, allowing obstruction on a closing command."""
        self.refresh()
        self.current(self.arms)
        target = self.opened if action == 'open' else self.closed
        if action == 'open' and all(
                self.devices[n]['position_sensor'] for n in self.fingers):
            self.move(target, tolerance=0.0015, timeout=15)
        else:
            self.send(target)
            self.dwell(3)

    def goto(self, name):
        """Replay a recorded arm pose."""
        print('Moving:', name, flush=True)
        self.move(self.profile['poses'][name])

    def check_grip(self):
        """Check displacement against empty closure, not grasp certainty."""
        actual = self.current(self.fingers)
        if not obstruction(actual, self.profile['empty'], self.opened, self.closed):
            raise RuntimeError('No two-finger obstruction; inspect grip before continuing')


def save_profile(path, profile):
    """Write calibration atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(profile, indent=2) + '\n')
    temp.replace(path)


def confirm(question):
    """Require explicit human visual confirmation."""
    if input(question + ' [yes/no] ').strip().lower() != 'yes':
        raise RuntimeError('Visual check rejected; sequence stopped')


def teach(client, path):
    """Interactively teach positions from real measured joints."""
    print('Commands: show | jog NAME DELTA | set NAME VALUE | save POSE')
    print('goto POSE | open | close | empty | quit')
    while True:
        try:
            words = input('f05> ').split()
            if not words:
                continue
            command = words[0]
            client.refresh()
            if command == 'quit':
                return
            if command == 'show':
                print(client.current(client.arms))
                print('Fingers:', {n: client.actual.get(n) for n in client.fingers})
                print('Saved:', list(client.profile['poses']))
            elif command in ('jog', 'set') and len(words) == 3:
                name, value = words[1], float(words[2])
                if name not in client.arms:
                    raise ValueError('Use an arm motor name')
                old = client.current([name])[name]
                target = old + value if command == 'jog' else value
                if abs(target - old) > 0.25:
                    raise ValueError('Limit one teaching step to 0.25 rad')
                client.move({name: target})
            elif command == 'save' and len(words) == 2:
                client.profile['poses'][words[1]] = client.current(client.arms)
                save_profile(path, client.profile)
                print('Saved:', words[1])
            elif command == 'goto' and len(words) == 2:
                client.goto(words[1])
            elif command in ('open', 'close'):
                client.grip(command)
            elif command == 'empty':
                confirm('Are both fingers clear of every object?')
                client.grip('close')
                baseline = client.current(client.fingers)
                if not reached(baseline, client.closed, 0.002):
                    raise RuntimeError('Empty fingers did not reach closed targets')
                client.profile['empty'] = baseline
                save_profile(path, client.profile)
                client.grip('open')
                print('Empty closure calibrated')
            else:
                print('Unknown command')
        except (ValueError, KeyError) as error:
            print('Invalid:', error)


def cycle(client, visual_only):
    """Replay taught poses and request confirmation of real cube handling."""
    required = ('stow', 'pregrasp', 'grasp', 'lift')
    if not all(p in client.profile['poses'] for p in required):
        raise RuntimeError(f'Teach all poses first: {required}')
    if not visual_only and not client.profile.get('empty'):
        raise RuntimeError('Calibrate empty fingers first, or use --visual-only')
    confirm('Base stationary, cube aligned, workspace clear and poses rehearsed?')
    client.goto('stow')
    client.grip('open')
    client.goto('pregrasp')
    client.goto('grasp')
    client.grip('close')
    if not visual_only:
        client.check_grip()
    client.goto('lift')
    client.dwell(5)
    if not visual_only:
        client.check_grip()
    confirm('Was the cube visibly off its surface and held throughout 5 seconds?')
    client.goto('grasp')
    confirm('Is cube supported at the placement point?')
    client.grip('open')
    client.goto('pregrasp')
    client.goto('stow')
    confirm('Cube released, stable at placement point and no collisions?')
    print('PASS: joint feedback + human-confirmed physical lift/hold/place')
    if visual_only:
        print('Finger feedback not used for grasp verification')


def main():
    """Run the command line client."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['inventory', 'configure', 'teach', 'cycle'])
    parser.add_argument('robot', choices=['robot1', 'robot2'])
    parser.add_argument('--arm', nargs=5)
    parser.add_argument('--fingers', nargs=2)
    parser.add_argument('--open-at', nargs='+', choices=['min', 'max'], default=['max'])
    parser.add_argument('--visual-only', action='store_true')
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    args = parser.parse_args()
    path = args.workspace / 'config' / ('f05_' + args.robot + '.json')
    rclpy.init(args=[])
    client = ArmClient(args.robot)
    try:
        client.ready()
        if args.command == 'inventory':
            print(json.dumps(client.inventory, indent=2))
            print('Actual:', client.actual)
            return
        client.exclusive()
        if args.command == 'configure':
            if path.exists():
                raise RuntimeError(f'{path} exists; back it up before recalibrating')
            arms, fingers, devices = select_devices(
                client.inventory, args.arm, args.fingers)
            opened, closed = endpoints(fingers, devices, args.open_at)
            print('Arm:', arms, 'Open:', opened, 'Closed:', closed)
            confirm('Is the initial arm posture clear and safe to use as stow?')
            client.refresh()
            profile = {'arms': arms, 'fingers': fingers, 'open_at': args.open_at,
                       'poses': {'stow': client.current(arms)}}
            save_profile(path, profile)
            print('Saved:', path)
            print('Verify open/close direction in teach mode before calibration.')
        else:
            client.load(path)
            if args.command == 'teach':
                teach(client, path)
            else:
                cycle(client, args.visual_only)
    except (RuntimeError, ValueError, KeyError, OSError, EOFError) as error:
        print('STOP:', error)
        print('No automatic release or retreat; inspect last actuator target.')
        raise SystemExit(1) from error
    finally:
        client.destroy_node()
        rclpy.shutdown()
