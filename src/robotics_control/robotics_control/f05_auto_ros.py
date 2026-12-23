"""Automatic sensor-driven pick/place using real model-based inverse kinematics."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import rclpy
from robotics_control.f05_grasp_geometry import (
    grasp_offset, validate_live_grasp, validate_pick_path,
)
from robotics_control.f05_kinematics import ArmModel
from robotics_control.f05_ros import ArmClient
from robotics_control.f05_vision import face_axes, fuse
from std_msgs.msg import String


class AutomaticArm(ArmClient):
    """Use existing measured joints and add live perception/model inputs."""

    def __init__(self, robot):
        """Subscribe to driver-exported model and recognition detections."""
        super().__init__(robot)
        self.urdf = None
        self.objects = {}
        self.vision_time = -1e10
        self.create_subscription(String, self.prefix + 'f05_urdf', self.on_model, 1)
        self.create_subscription(String, self.prefix + 'f05_objects', self.on_objects, 1)

    def on_model(self, msg):
        """Cache the actual exported robot model."""
        self.urdf = msg.data

    def on_objects(self, msg):
        """Cache perceived object centers in the base coordinate frame."""
        self.objects = fuse(json.loads(msg.data))
        self.vision_time = time.monotonic()

    def initialize(self):
        """Require model, state and recognition streams."""
        self.ready()
        end = time.monotonic() + 15
        while not self.urdf or time.monotonic() - self.vision_time > 1:
            self.spin()
            if time.monotonic() > end:
                raise RuntimeError('Missing model/recognition; launch f05_auto.launch.py')
        self.refresh()

    def model_ready(self):
        """Configure arm and finger commands directly from model geometry."""
        self.model = ArmModel(self.urdf, self.inventory)
        self.arms = self.model.arms
        self.fingers = self.model.fingers
        self.devices = {m['name']: m for m in self.inventory['motors'] if not m['wheel']}
        self.opened = dict(zip(self.fingers, self.model.open.tolist()))
        self.closed = dict(zip(self.fingers, self.model.closed.tolist()))

    def angles(self):
        """Get measured five-joint vector."""
        actual = self.current(self.arms)
        return np.array([actual[n] for n in self.arms])

    def finger_gap(self):
        """Return estimated clear aperture at current measured finger positions."""
        actual = self.current(self.fingers)
        return self.model.gap(self.angles(), np.array([actual[n] for n in self.fingers]))

    def move_arm(self, q):
        """Move and wait for measured joint convergence."""
        self.move(dict(zip(self.arms, q.tolist())), tolerance=0.012)

    def observe(self, uid, position=None, seconds=4, tolerance=0.035):
        """Require repeated fresh observations of the same physical cube."""
        end = time.monotonic() + seconds
        matched = 0
        last = -1e10
        while time.monotonic() < end:
            self.spin()
            self.exclusive()
            if self.vision_time == last or time.monotonic() - self.vision_time > 0.6:
                continue
            last = self.vision_time
            if (uid in self.objects and
                    (position is None or np.linalg.norm(
                        self.objects[uid][0] - position) < tolerance)):
                matched += 1
                if matched >= 3:
                    return self.objects[uid][0].copy()
            else:
                matched = 0
        raise RuntimeError(f'Cube {uid} not confirmed near {position}')

    def target(self, uid):
        """Choose the closest visible cube in front, or a requested object ID."""
        self.refresh()
        if time.monotonic() - self.vision_time > 1:
            raise RuntimeError('Recognition data is stale')
        if uid is None:
            candidates = [(uid, obj) for uid, obj in self.objects.items()
                          if 0.12 < obj[0][0] < 0.85 and abs(obj[0][1]) < 0.55]
            if not candidates:
                raise RuntimeError('No visible cube in front of robot; inspect cameras')
            uid, _ = min(candidates, key=lambda x: np.linalg.norm(x[1][0][:2]))
        if uid not in self.objects:
            raise RuntimeError(f'Cube ID {uid} is not visible')
        self.observe(uid)
        return uid, self.objects[uid]

    def diagnostics(self):
        """Report live model and perception, without actuator commands."""
        print('URDF root:', self.model.root)
        print('Arm motors:', self.arms)
        print('Finger motors:', self.fingers)
        print('TCP (palm frame):', self.model.tcp_local.round(4).tolist())
        print('Estimated max/min aperture (m):', self.model.max_gap, self.model.min_gap)
        print('Current TCP/base:', self.model.fk(self.angles())[0].round(4).tolist())
        print('Current finger gap (m):', self.finger_gap())
        for uid, (p, _) in self.objects.items():
            print('Cube', uid, 'base xyz (m):', p.round(4).tolist())

    def plan(self, uid, place, size, lift):
        """Plan the complete sequence before commanding any motor."""
        uid, (center, orientation) = self.target(uid)
        if self.model.max_gap < size + 0.003:
            raise RuntimeError(
                f'Max estimated gap {self.model.max_gap:.4f} m cannot fit {size:.4f} m cube')
        q0 = self.angles()
        destination = center.copy()
        if place is not None:
            destination[:2] = place
        # F05 placement is on the SAME known flat supporting surface.
        floor = center[2] - size / 2
        # F05_GEOMETRY_GRASP_V1: avoid proximal-jaw/cube interference.
        offset = grasp_offset(self.model, q0, size, orientation)
        grip = center + [0, 0, offset]
        place_grip = destination + [0, 0, offset]
        above = grip + [0, 0, lift]
        above_place = place_grip + [0, 0, lift]
        # Check visible obstacles near destination.
        for other, (p, _) in self.objects.items():
            if other != uid and np.linalg.norm(p[:2] - destination[:2]) < size * 1.7:
                raise RuntimeError(f'Placement occupied by visible cube {other}')
        failures = []
        for axis in face_axes(orientation):
            try:
                pre = self.model.solve(above, axis, q0)
                descent = self.model.waypoints(above, grip, axis, pre)
                ascent = list(reversed([pre] + descent[:-1]))
                transfer = self.model.waypoints(above, above_place, axis, pre)
                preplace = transfer[-1]
                lower = self.model.waypoints(above_place, place_grip, axis, preplace)
                retreat = list(reversed([preplace] + lower[:-1]))
                # Interpolate first motion from measured start to pregrasp.
                steps = max(1, int(np.ceil(np.max(np.abs(pre - q0)) / 0.20)))
                approach = list(np.linspace(q0, pre, steps + 1)[1:])
                # Check modeled open jaws, wrist and arm against the cube.
                validate_pick_path(self.model, q0, approach + descent,
                                   center, orientation, size)
                # Reject planned finger collisions with the support plane.
                for q in approach + descent + ascent + transfer + lower + retreat:
                    for link, t, dims in self.model.chosen:
                        box = self.model.tf(link, q, self.model.open) @ t
                        bottom = box[2, 3] - np.dot(np.abs(box[2, :3]), dims) / 2
                        if bottom < floor - 0.002:
                            raise ValueError('Planned finger pad intersects the surface')
                print('PLAN OK:', uid, 'pick', center.round(4), 'place',
                      destination.round(4), 'lift', lift, flush=True)
                return (uid, center, destination, approach, descent, ascent, transfer,
                        lower, retreat, lift)
            except ValueError as error:
                failures.append(str(error))
        raise RuntimeError('No feasible checked path: ' + '; '.join(failures))

    def follow(self, label, positions):
        """Execute all planned intermediate joint positions."""
        print(label, flush=True)
        for q in positions:
            self.move_arm(q)

    def execute(self, plan, size):
        """Execute and verify pick, five-second hold, transfer and placement."""
        uid, center, destination, approach, descent, ascent, transfer, lower, retreat, lift = plan
        self.exclusive()
        self.grip('open')
        self.follow('APPROACH', approach)
        self.observe(uid, center, tolerance=0.02)
        self.follow('DESCEND', descent)
        # Re-read the same visible cube and measured joints before closing.
        self.observe(uid, seconds=4)
        live_center, live_orientation = self.objects[uid]
        q = self.angles()
        f = np.array([self.current(self.fingers)[n] for n in self.fingers])
        validate_live_grasp(self.model, q, f, live_center, live_orientation, size)
        self.grip('close')
        self.refresh()
        gap = self.finger_gap()
        if not size - 0.017 < gap < size + 0.017:
            raise RuntimeError(f'GRASP FAILED: measured gap {gap:.4f} m')
        print('GRIP CANDIDATE: finger gap', gap, flush=True)
        self.follow('LIFT', ascent)
        lifted = center + [0, 0, lift]
        self.observe(uid, lifted)
        print('GRASP VERIFIED: same cube lifted', flush=True)
        start = time.monotonic()
        while time.monotonic() - start < 5:
            self.observe(uid, lifted, seconds=2.5)
            if self.finger_gap() < size - 0.017:
                raise RuntimeError('Grip lost during hold')
        self.follow('TRANSFER', transfer)
        self.observe(uid, destination + [0, 0, lift])
        self.follow('LOWER', lower)
        self.grip('open')
        self.follow('RETREAT', retreat)
        self.observe(uid, destination, tolerance=0.025)
        start = time.monotonic()
        while time.monotonic() - start < 2:
            self.observe(uid, destination, seconds=2, tolerance=0.025)
        print('PASS: cube lifted, held, transported and released at target', flush=True)


def main():
    """Run diagnostics, dry-run planning or autonomous cycle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['inspect', 'plan', 'cycle'])
    parser.add_argument('robot', choices=['robot1', 'robot2'])
    parser.add_argument('--cube-id', type=int)
    parser.add_argument('--place', type=float, nargs=2, metavar=('X', 'Y'))
    parser.add_argument('--size', type=float, default=0.06)
    parser.add_argument('--lift', type=float, default=0.10)
    parser.add_argument('--export', type=Path)
    args = parser.parse_args()
    if not 0.02 <= args.size <= 0.15 or not 0.07 <= args.lift <= 0.20:
        parser.error('Invalid cube size or lift height')
    if args.place and not np.all(np.isfinite(args.place)):
        parser.error('Invalid placement coordinates')
    rclpy.init(args=[])
    arm = AutomaticArm(args.robot)
    try:
        arm.initialize()
        if args.export:
            args.export.write_text(arm.urdf)
        arm.model_ready()
        arm.diagnostics()
        if args.command == 'inspect':
            return
        arm.exclusive()
        plan = arm.plan(args.cube_id, args.place, args.size, args.lift)
        if args.command == 'cycle':
            arm.execute(plan, args.size)
        else:
            print('DRY RUN ONLY: no motor commands sent')
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        print('BLOCKED:', exc)
        print('No automatic release on failure; pause simulation and inspect.')
        raise SystemExit(1) from exc
    finally:
        arm.destroy_node()
        rclpy.shutdown()
