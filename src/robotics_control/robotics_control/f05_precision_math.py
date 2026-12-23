"""Bounded measured-space acceptance for the last grasp approach only."""
import math

import numpy as np


def grasp_gate(q_error, planned, measured, approach, separation, cube, rotation,
               size, gap, clearance):
    """Require joint, Cartesian, live cube alignment and clearance checks."""
    q_error, planned, measured, approach, separation, cube, rotation = [
        np.asarray(x, dtype=float) for x in
        (q_error, planned, measured, approach, separation, cube, rotation)]
    if not all(np.all(np.isfinite(x)) for x in
               (q_error, planned, measured, approach, separation, cube, rotation)):
        return False, 'Nonfinite measurement'
    if not all(math.isfinite(x) for x in (size, gap, clearance)):
        return False, 'Missing gap/clearance'
    joint_error = float(np.max(np.abs(q_error)))
    tcp_error = float(np.linalg.norm(planned-measured))
    if joint_error > 0.020 or tcp_error > 0.006:
        return False, f'tracking: joint={joint_error:.6f} rad, TCP={tcp_error*1000:.2f} mm'
    if np.linalg.norm(approach) < 1e-8 or np.linalg.norm(separation) < 1e-8:
        return False, 'Degenerate tool axes'
    approach = approach / np.linalg.norm(approach)
    separation = separation / np.linalg.norm(separation)
    if -approach[2] < math.cos(math.radians(3)):
        return False, 'Tool approach not vertical enough'
    if np.max(np.abs(rotation.T @ separation)) < math.cos(math.radians(5)):
        return False, 'Finger axis not aligned with cube face'
    # Project actual cube extent onto the measured finger-opening axis.
    width = size * float(np.sum(np.abs(rotation.T @ separation)))
    jaw_margin = (gap - width) / 2
    delta = measured - cube
    across = abs(float(np.dot(delta, separation)))
    if jaw_margin < 0.0015 or across > jaw_margin - 0.0015:
        return False, f'insufficient jaw clearance: margin={jaw_margin*1000:.2f} mm'
    side = np.array([-separation[1], separation[0], 0])
    if np.linalg.norm(side) < 1e-8:
        return False, 'Invalid horizontal jaw axis'
    side = side / np.linalg.norm(side)
    if abs(float(np.dot(delta, side))) > 0.006:
        return False, 'Live cube not centered transverse to jaw axis'
    if abs(delta[2]) > min(0.015, size/4):
        return False, f'vertical offset {delta[2]*1000:.2f} mm'
    if clearance < 0.003:
        return False, f'estimated surface clearance {clearance*1000:.2f} mm'
    return True, (f'joint={joint_error:.6f} rad TCP={tcp_error*1000:.2f} mm '
                  f'live_cube_delta_mm={(delta*1000).round(2).tolist()} '
                  f'jaw_margin_mm={jaw_margin*1000:.2f} '
                  f'surface_mm={clearance*1000:.2f}')
