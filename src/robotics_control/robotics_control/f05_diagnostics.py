"""Instrument the F05 automatic controller without changing its IK or tolerances."""
import argparse
import math
from pathlib import Path
import time

from geometry_msgs.msg import PointStamped, Vector3Stamped
import numpy as np
import rclpy
from robotics_control.f05_auto_ros import AutomaticArm
from robotics_control.f05_kinematics import origin, vector
from robotics_control.f05_math import reached
from scipy.spatial.transform import Rotation


def fmt(value, digits=6):
    """Format arrays compactly and consistently."""
    return np.array2string(np.asarray(value), precision=digits, suppress_small=True)


def joint_rows(names, targets, actual, limits, tolerance):
    """Compute signed and absolute per-joint errors; handle missing feedback."""
    rows = []
    for name in names:
        goal = float(targets[name])
        measured = float(actual.get(name, math.nan))
        error = goal - measured
        lo, hi = limits[name]['min'], limits[name]['max']
        status = ('MISSING' if not math.isfinite(measured) else
                  'OK' if abs(error) <= tolerance else 'NOT_REACHED')
        rows.append((name, goal, measured, error, lo, hi, status))
    return rows


class DiagnosticArm(AutomaticArm):
    """Add read-only geometry, IK and measured tracking diagnostics."""

    def __init__(self, robot):
        """Keep original ROS interfaces and subscribe to existing base sensors."""
        super().__init__(robot)
        self.gps = self.imu = None
        self.gps_time = self.imu_time = -math.inf
        self.create_subscription(PointStamped, self.prefix + 'gps_position', self.on_gps, 1)
        self.create_subscription(Vector3Stamped, self.prefix + 'imu_rpy', self.on_imu, 1)
        self.ik_records = []
        self.stage = 'GRIPPER'
        self.step_label = ''
        self.cube_id = None
        self.cube_center = None
        self.cube_rotation = None
        self.floor = None

    def on_gps(self, msg):
        """Cache direct world GPS reading."""
        self.gps = np.array([msg.point.x, msg.point.y, msg.point.z])
        self.gps_time = time.monotonic()

    def on_imu(self, msg):
        """Cache direct roll, pitch and yaw."""
        self.imu = np.array([msg.vector.x, msg.vector.y, msg.vector.z])
        self.imu_time = time.monotonic()

    def world_point(self, p):
        """Estimate world point assuming baseSlot GPS/IMU align with URDF root."""
        now = time.monotonic()
        if (self.gps is None or self.imu is None or
                now - min(self.gps_time, self.imu_time) > 1 or
                abs(self.gps_time - self.imu_time) > 0.3 or
                not np.all(np.isfinite(np.r_[self.gps, self.imu]))):
            return 'unavailable (stale/missing GPS or IMU)'
        return fmt(self.gps + Rotation.from_euler('xyz', self.imu).apply(p))

    def model_ready(self):
        """Instrument the existing solver and print its model inputs."""
        super().model_ready()
        original_solve = self.model.solve

        def traced(point, horizontal, seed):
            try:
                q = original_solve(point, horizontal, seed)
            except ValueError as exc:
                print('[IK REJECTED]', fmt(point), 'axis', fmt(horizontal), str(exc), flush=True)
                raise
            tcp, approach, separation = self.model.fk(q)
            down_angle = np.degrees(np.arccos(np.clip(-approach[2], -1, 1)))
            align = abs(np.dot(separation, horizontal) / np.linalg.norm(horizontal))
            sep_angle = np.degrees(np.arccos(np.clip(align, -1, 1)))
            record = {'q': q.copy(), 'request': np.array(point),
                      'axis': np.array(horizontal), 'fk': tcp.copy()}
            self.ik_records.append(record)
            print(f'[IK SOLUTION {len(self.ik_records):02d}] requested_xyz_m={fmt(point)}'
                  f' q_rad={fmt(q)} q_deg={fmt(np.degrees(q), 3)}', flush=True)
            print(f'  seed_rad={fmt(seed)} predicted_FK_xyz_m={fmt(tcp)}'
                  f' cartesian_residual_mm={1000*np.linalg.norm(tcp-point):.3f}', flush=True)
            print(f'  down_axis={fmt(approach)} down_err_deg={down_angle:.3f}'
                  f' separation_axis={fmt(separation)} alignment_err_deg={sep_angle:.3f}',
                  flush=True)
            return q

        self.model.solve = traced

    def arm_base(self):
        """Compute the arm1 axis pivot, not the robot root origin."""
        joint = self.model.joints[self.model.mapping[self.arms[0]]]
        parent = joint.find('parent').get('link')
        parent_tf = self.model.tf(parent, self.angles(), self.model.open)
        return parent_tf @ origin(joint.find('origin'))

    def diagnostics(self):
        """Print original diagnostics plus URDF chain geometry and base sensors."""
        self.refresh()
        super().diagnostics()
        print('--- GEOMETRY / SENSOR FRAMES ---', flush=True)
        print('Root frame:', self.model.root, 'robot:', self.robot, flush=True)
        print('GPS raw world xyz m:', self.gps, 'IMU raw rpy rad:', self.imu, flush=True)
        base = self.arm_base()
        print('Arm1 pivot in robot base xyz m:', fmt(base[:3, 3]), flush=True)
        print('Arm1 pivot estimated world xyz m:', self.world_point(base[:3, 3]), flush=True)
        print('Arm joints and URDF local origins/axes:', flush=True)
        for name in self.arms:
            jname = self.model.mapping[name]
            joint = self.model.joints[jname]
            frame, axis, kind = self.model.prepared[jname]
            rpy = Rotation.from_matrix(frame[:3, :3]).as_euler('xyz')
            print(f'  {name}: {joint.find("parent").get("link")} -> '
                  f'{joint.find("child").get("link")} {kind}'
                  f' xyz_m={fmt(frame[:3, 3])} rpy_rad={fmt(rpy)} axis={fmt(axis)}'
                  f' limits_rad=[{self.devices[name]["min"]:.6f},'
                  f' {self.devices[name]["max"]:.6f}]', flush=True)
        for index, (link, t, dims) in enumerate(self.model.chosen, 1):
            print(f'  Selected pad {index}: {link} local_xyz_m={fmt(t[:3, 3])}'
                  f' box_size_m={fmt(dims)}', flush=True)
        for uid, (p, _) in self.objects.items():
            print(f'  Cube {uid} in robot base xyz_m={fmt(p)}'
                  f' relative_to_arm1_pivot_m={fmt(p-base[:3, 3])}'
                  f' world_est_m={self.world_point(p)}', flush=True)

    def target(self, uid):
        """Log selected cube and arm-root coordinates."""
        uid, obj = super().target(uid)
        self.cube_id = uid
        self.cube_center, self.cube_rotation = obj[0].copy(), obj[1].copy()
        return uid, obj

    def plan(self, uid, place, size, lift):
        """Print the selected waypoint sequence after original planning."""
        self.ik_records.clear()
        plan = super().plan(uid, place, size, lift)
        uid, center, dest, approach, descent, ascent, transfer, lower, retreat, _ = plan
        self.floor = float(center[2] - size / 2)
        print('--- SELECTED PLAN ---', flush=True)
        print('Target cube ID:', uid, 'center base xyz_m:', fmt(center),
              'destination base xyz_m:', fmt(dest), flush=True)
        print(f'Cube size_m={size:.6f} estimated support z_m={self.floor:.6f}'
              f' lift_m={lift:.6f}', flush=True)
        print('Cube rotation matrix in base:', fmt(self.cube_rotation), flush=True)
        if descent:
            trace = self.lookup(descent[-1])
            if trace:
                print('Desired GRASP TCP xyz_m:', fmt(trace['request']),
                      'offset from cube center_m:', fmt(trace['request']-center), flush=True)
        for label, sequence in [('APPROACH', approach), ('DESCEND', descent),
                                ('LIFT', ascent), ('TRANSFER', transfer),
                                ('LOWER', lower), ('RETREAT', retreat)]:
            for i, q in enumerate(sequence, 1):
                p, _, _ = self.model.fk(q)
                record = self.lookup(q)
                request = fmt(record['request']) if record else '(joint interpolation)'
                print(f'  {label} {i}/{len(sequence)}: requested_xyz_m={request}'
                      f' FK_xyz_m={fmt(p)} target_q_rad={fmt(q)}', flush=True)
        return plan

    def lookup(self, q):
        """Find the exact solver request associated with a joint vector."""
        for rec in reversed(self.ik_records):
            if np.allclose(rec['q'], q, rtol=0, atol=1e-8):
                return rec
        return None

    def shape_clearances(self, q, f):
        """Estimate support-plane clearance from exported arm collision primitives."""
        if self.floor is None:
            return []
        chain = set(self.model.mapping.values())
        output = []
        for link, path in self.model.paths.items():
            if not any(j.get('name') in chain for j in path):
                continue
            try:
                pose = self.model.tf(link, q, f)
            except ValueError:
                continue
            for i, c in enumerate(self.model.links[link].findall('collision')):
                t = pose @ origin(c.find('origin'))
                box = c.find('geometry/box')
                sphere = c.find('geometry/sphere')
                cylinder = c.find('geometry/cylinder')
                if box is not None:
                    dz = np.dot(np.abs(t[2, :3]), vector(box.get('size'), [0, 0, 0])) / 2
                elif sphere is not None:
                    dz = float(sphere.get('radius'))
                elif cylinder is not None:
                    # URDF cylinders have their length along local Z.
                    axis_z = abs(t[2, 2])
                    dz = (float(cylinder.get('length')) / 2 * axis_z +
                          float(cylinder.get('radius')) * math.sqrt(max(0, 1-axis_z**2)))
                else:
                    continue
                bottom = t[2, 3] - dz
                output.append((float(bottom-self.floor), link, i, float(bottom)))
        return sorted(output)

    def print_geometry(self, targets):
        """Compare planned and measured model-based TCP and floor margins."""
        if set(targets) != set(self.arms):
            return
        q = np.array([targets[n] for n in self.arms])
        mask = all(n in self.actual and math.isfinite(self.actual[n]) for n in self.arms)
        if not mask:
            return
        measured = np.array([self.actual[n] for n in self.arms])
        plan, approach, _ = self.model.fk(q)
        measured_tcp, measured_axis, _ = self.model.fk(measured)
        trace = self.lookup(q)
        print(f'  FK planned TCP xyz_m={fmt(plan)} measured TCP xyz_m={fmt(measured_tcp)}'
              f' tracking_error_mm={1000*np.linalg.norm(plan-measured_tcp):.3f}', flush=True)
        print(f'  FK planned approach_axis={fmt(approach)} actual_axis={fmt(measured_axis)}',
              flush=True)
        if trace is not None:
            print(f'  IK target_xyz_m={fmt(trace["request"])}'
                  f' IK_residual_mm={1000*np.linalg.norm(plan-trace["request"]):.3f}'
                  f' actual_to_target_mm={1000*np.linalg.norm(measured_tcp-trace["request"]):.3f}',
                  flush=True)
        if all(n in self.actual and math.isfinite(self.actual[n]) for n in self.fingers):
            f = np.array([self.actual[n] for n in self.fingers])
            for label, values in [('PLANNED', q), ('MEASURED', measured)]:
                clearance = self.shape_clearances(values, f)
                for distance, link, idx, bottom in clearance[:5]:
                    print(f'  {label} clearance {link}[{idx}]'
                          f' bottom_z_m={bottom:.6f} surface_clearance_mm={distance*1000:.3f}',
                          flush=True)
        if self.cube_id in self.objects and time.monotonic() - self.vision_time < 1:
            p = self.objects[self.cube_id][0]
            print(f'  Cube live xyz_m={fmt(p)} world_est_m={self.world_point(p)}', flush=True)
        else:
            print('  Cube currently occluded or vision stale', flush=True)
        print('  GPS raw world xyz_m:', self.gps, 'IMU raw rpy_rad:', self.imu, flush=True)

    def tracking(self, targets, tolerance, elapsed, title, initial=None, prior=None):
        """Print a per-joint table with exact errors and limit margins."""
        names = list(targets)
        unit = 'rad' if set(names) <= set(self.arms) else 'm'
        age = time.monotonic() - self.last
        print(f'[{title}] {self.stage} {self.step_label} elapsed_s={elapsed:.2f}'
              f' state_age_s={age:.3f} tolerance_{unit}={tolerance:.6f}', flush=True)
        print(f'  joint           target_{unit:3}   actual_{unit:3}   error_{unit:3}'
              f'     abs_err      near_limit_{unit}  result', flush=True)
        rows = joint_rows(names, targets, self.actual, self.devices, tolerance)
        for name, goal, measured, error, lo, hi, status in rows:
            limit_margin = min(measured-lo, hi-measured)
            print(f'  {name:14s} {goal:+.7f} {measured:+.7f} {error:+.7f}'
                  f' {abs(error):.7f} {limit_margin:+.7f} {status}', flush=True)
            if unit == 'rad':
                print(f'    target_deg={math.degrees(goal):+.4f}'
                      f' actual_deg={math.degrees(measured):+.4f}'
                      f' abs_error_deg={math.degrees(abs(error)):.4f}'
                      f' limit_rad=[{lo:.6f}, {hi:.6f}]', flush=True)
            if initial is not None and prior is not None:
                start = initial.get(name, math.nan)
                recent = prior.get(name, math.nan)
                print(f'    start={start:+.7f} moved={measured-start:+.7f}'
                      f' recent_motion={measured-recent:+.7f}', flush=True)
        if title == 'FAILED':
            failed = [row for row in rows if row[-1] != 'OK']
            if failed:
                worst = max(failed, key=lambda x: abs(x[3])
                            if math.isfinite(x[3]) else math.inf)
                print('  FAILED_JOINTS:', ', '.join(x[0] for x in failed),
                      f' WORST_JOINT={worst[0]} abs_error_{unit}={abs(worst[3]):.7f}',
                      flush=True)
            else:
                print('  All last measured errors within tolerance; check freshness/stability.',
                      flush=True)
        self.print_geometry(targets)

    def move(self, targets, tolerance=0.025, timeout=30):
        """Same F05 wait/send/tolerance behavior, with progress and failure traces."""
        self.refresh()
        self.current(targets)
        start = time.monotonic()
        initial = self.actual.copy()
        recent = initial.copy()
        recent_time = start
        periodic = start + 2.0
        self.tracking(targets, tolerance, 0.0, 'COMMAND')
        try:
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
                        self.tracking(targets, tolerance, now-start, 'REACHED')
                        return
                else:
                    stable = None
                if now >= periodic:
                    self.tracking(targets, tolerance, now-start, 'PROGRESS')
                    periodic = now + 2
                if now - recent_time >= 3:
                    recent = self.actual.copy()
                    recent_time = now
            raise RuntimeError(f'Joint timeout at {self.stage} {self.step_label}')
        except RuntimeError:
            self.tracking(targets, tolerance, time.monotonic()-start, 'FAILED',
                          initial, recent)
            raise

    def follow(self, label, positions):
        """Identify every executed waypoint before sending it."""
        self.stage = label
        print(f'--- {label}: {len(positions)} waypoints ---', flush=True)
        try:
            for i, q in enumerate(positions, 1):
                self.step_label = f'{i}/{len(positions)}'
                self.move_arm(q)
        finally:
            self.stage = 'GRIPPER'
            self.step_label = ''


def main():
    """Diagnostic CLI with identical arguments and autonomous cycle."""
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
    arm = DiagnosticArm(args.robot)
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
