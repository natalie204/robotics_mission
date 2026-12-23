"""Use measured end-effector acceptance at the final DESCEND waypoint."""
import argparse
from pathlib import Path
import time

import numpy as np
import rclpy
from robotics_control.f05_diagnostics import DiagnosticArm
from robotics_control.f05_precision_math import grasp_gate


class PrecisionArm(DiagnosticArm):
    """Keep strict original motion except for a checked final grasp endpoint."""

    def plan(self, uid, place, size, lift):
        """Keep requested cube width for the terminal grasp guard."""
        self.grasp_size = size
        return super().plan(uid, place, size, lift)

    def verify_endpoint(self, targets):
        """Check measured joints and live same-ID cube against grasp geometry."""
        now = time.monotonic()
        if now-self.last > 0.6 or now-self.vision_time > 0.6:
            return False, 'Stale joint or vision data'
        if self.cube_id not in self.objects:
            return False, 'Same cube not visible'
        try:
            q = np.array([targets[n] for n in self.arms])
            measured_q = self.angles()
            f = np.array(list(self.current(self.fingers).values()))
            p, _, _ = self.model.fk(q)
            actual, axis, separation = self.model.fk(measured_q)
            cube, rotation = self.objects[self.cube_id]
            # Conservative existing support estimate plus live cube-derived estimate.
            clearances = self.shape_clearances(measured_q, f)
            if not clearances:
                return False, 'No exported collision clearances'
            support = max(self.floor, float(cube[2] - self.grasp_size/2))
            clearance = min(row[3]-support for row in clearances)
            return grasp_gate(q-measured_q, p, actual, axis, separation, cube, rotation,
                              self.grasp_size, self.finger_gap(), clearance)
        except (ValueError, RuntimeError, KeyError) as exc:
            return False, str(exc)

    def move(self, targets, tolerance=0.025, timeout=30):
        """Use extended measured endpoint guard only at final DESCEND."""
        pieces = self.step_label.split('/')
        final_descent = (self.stage == 'DESCEND' and len(pieces) == 2
                         and pieces[0] == pieces[1] and set(targets) == set(self.arms))
        if not final_descent:
            return super().move(targets, tolerance, timeout)
        self.refresh()
        self.current(targets)
        initial = self.actual.copy()
        prior = initial.copy()
        start = time.monotonic()
        self.tracking(targets, tolerance, 0, 'COMMAND')
        self.send(targets)
        deadline = time.monotonic() + timeout
        last_sent = time.monotonic()
        report = last_sent + 2
        # Require a stable measured pose and both streams to update during dwell.
        stable_start = None
        stable_q = None
        stable_cube = None
        first_state = first_vision = None
        reason = 'Waiting for convergence'
        try:
            while time.monotonic() < deadline:
                self.spin()
                self.exclusive()
                now = time.monotonic()
                if now-self.last > 2:
                    raise RuntimeError('Motor feedback stopped')
                if now-last_sent > 0.5:
                    self.send(targets)
                    last_sent = now
                ok, reason = self.verify_endpoint(targets)
                if ok:
                    q = self.angles()
                    cube = self.objects[self.cube_id][0]
                    if (stable_start is None or
                            np.max(np.abs(q-stable_q)) > 0.002 or
                            np.linalg.norm(cube-stable_cube) > 0.002):
                        stable_start, stable_q, stable_cube = now, q.copy(), cube.copy()
                        first_state, first_vision = self.last, self.vision_time
                    if (now-stable_start >= 1.0 and self.last > first_state and
                            self.vision_time > first_vision):
                        self.tracking(targets, tolerance, now-start, 'TCP_ACCEPTED')
                        print('FINAL GRASP ENDPOINT VERIFIED:', reason, flush=True)
                        return
                else:
                    stable_start = None
                if now >= report:
                    self.tracking(targets, tolerance, now-start, 'PROGRESS')
                    print('  Cartesian endpoint check:', reason, flush=True)
                    prior = self.actual.copy()
                    report = now + 2
            raise RuntimeError('Final grasp endpoint not verified: ' + reason)
        except RuntimeError:
            self.tracking(targets, tolerance, time.monotonic()-start, 'FAILED', initial, prior)
            raise


def main():
    """Run precision-aware diagnostic cycle with identical CLI arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['inspect', 'plan', 'cycle'])
    parser.add_argument('robot', choices=['robot1', 'robot2'])
    parser.add_argument('--cube-id', type=int)
    parser.add_argument('--place', type=float, nargs=2)
    parser.add_argument('--size', type=float, default=0.06)
    parser.add_argument('--lift', type=float, default=0.10)
    parser.add_argument('--export', type=Path)
    args = parser.parse_args()
    if not 0.02 <= args.size <= 0.15 or not 0.07 <= args.lift <= 0.2:
        parser.error('Invalid cube size or lift height')
    if args.place and not np.all(np.isfinite(args.place)):
        parser.error('Invalid placement coordinates')
    rclpy.init(args=[])
    arm = PrecisionArm(args.robot)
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
            print('DRY RUN ONLY: no motor commands sent', flush=True)
    except (RuntimeError, ValueError, KeyError, OSError) as exc:
        print('BLOCKED:', exc, flush=True)
        print('No automatic release on failure; pause simulation and inspect.', flush=True)
        raise SystemExit(1) from exc
    finally:
        arm.destroy_node()
        rclpy.shutdown()
