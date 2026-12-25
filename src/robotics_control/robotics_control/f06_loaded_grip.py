"""Jaw-midpoint-relative monitoring after a camera-proven F06 probe lift."""
from dataclasses import dataclass
import time

import numpy as np
from robotics_control.f06_alignment import cube_turn, fresh, width_on
from robotics_control.f06_grip import ContactEvidence, candidate_bounds, obstruction


GAP_LIMIT = 0.0025
JAW_TRAVEL_LIMIT = 0.003
SLIP_LIMIT = 0.003
DEPTH_LIMIT = 0.0025
ROTATION_LIMIT = 6.0


@dataclass(frozen=True)
class JawObservation:
    """Measured pad geometry and cube pose in the measured jaw frame."""

    midpoint: np.ndarray
    shift: np.ndarray
    relative: np.ndarray
    rotation: np.ndarray
    gap: float
    width: float
    empty_gap: float
    fingers: np.ndarray


@dataclass(frozen=True)
class LoadedGripReference:
    """Frozen per-cube reference, created only after the verified probe."""

    uid: int
    evidence: ContactEvidence
    unloaded: JawObservation
    loaded: JawObservation


def normalized(v):
    """Return a unit vector or reject invalid geometry."""
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError('Degenerate measured jaw axis')
    return v/norm


def jaw_observation(model, q, f, center, rotation, size):
    """Compute actual distal-pad midpoint and cube pose relative to it."""
    q, f, center, rotation = [np.asarray(v, dtype=float)
                              for v in (q, f, center, rotation)]
    if not np.all(np.isfinite(np.r_[q, f, center, rotation.ravel(), size])):
        raise RuntimeError('Invalid jaw/cube feedback')
    if (q.shape != (5,) or f.shape != (2,) or center.shape != (3,) or
            rotation.shape != (3, 3) or size <= 0):
        raise RuntimeError('Unexpected jaw/cube measurement shape')
    if (np.max(np.abs(rotation.T @ rotation-np.eye(3))) > 0.015 or
            abs(np.linalg.det(rotation)-1) > 0.02):
        raise RuntimeError('Invalid camera orientation')
    tcp, down, nominal = model.fk(q)
    down = normalized(down)
    pads, separation = model.pad_frames(q, f)
    separation = normalized(separation)
    if np.dot(separation, nominal) < 0.98:
        raise RuntimeError('Measured jaw axis differs from modeled tool axis')
    # Preserve the physical opening direction, even if a small URDF rounding
    # error means the measured axes are not exactly orthogonal.
    sep = normalized(separation-down*np.dot(separation, down))
    side = normalized(np.cross(down, sep))
    basis = np.column_stack((sep, side, down))
    midpoint = np.mean(pads, axis=0)
    gap = float(model.gap(q, f))
    empty_gap = float(model.gap(q, model.closed))
    if not np.all(np.isfinite(np.r_[midpoint, basis.ravel(), gap, empty_gap])):
        raise RuntimeError('Invalid measured jaw geometry')
    return JawObservation(midpoint.copy(), basis.T @ (midpoint-tcp),
                          basis.T @ (center-midpoint), basis.T @ rotation,
                          gap, width_on(rotation, sep, size), empty_gap, f.copy())


def observe_snapshot(model, s, size):
    """Convert a paired snapshot into the measured jaw coordinate frame."""
    return jaw_observation(model, s.q, s.f, s.center, s.rotation, size)


def validate_observation(evidence, unloaded, reference, current):
    """Reject lost contact and actual slip without misreading differential motion."""
    if not isinstance(evidence, ContactEvidence):
        raise RuntimeError('Missing pre-lift contact evidence')
    # After loading, individual commands are not independent contact gauges:
    # the rigid cube can shift both pads sideways while their spacing stays fixed.
    residual = obstruction(current.fingers, evidence.command, evidence.direction)
    original_residual = obstruction(evidence.measured, evidence.command, evidence.direction)
    minimum_total = max(0.0015, 0.55*float(np.sum(original_residual)))
    if (not np.all(np.isfinite(np.r_[residual, original_residual])) or
            np.min(residual) < -0.0004 or np.sum(residual) < minimum_total):
        raise RuntimeError(f'CONTACT LOST: total obstruction_mm={np.sum(residual)*1000:.3f}')
    lo, hi = candidate_bounds(current.width, current.empty_gap)
    if (not lo <= current.gap <= hi or
            abs(current.gap-evidence.gap) > GAP_LIMIT or
            abs(current.gap-reference.gap) > GAP_LIMIT):
        raise RuntimeError(f'CONTACT LOST: model gap changed to {current.gap*1000:.3f} mm')
    if (abs(current.width-evidence.width) > 0.004 or
            abs(current.width-reference.width) > 0.004):
        raise RuntimeError('SLIP: projected cube width changed')
    # Bound how far the actual jaw center may translate from BOTH immutable
    # anchors. Never recenter the reference on each subsequent frame.
    for anchor in (unloaded, reference):
        travel = current.shift-anchor.shift
        if abs(travel[0]) > JAW_TRAVEL_LIMIT or np.linalg.norm(travel[1:]) > 0.0015:
            raise RuntimeError(f'SLIP: jaw travel outside bound {travel*1000} mm')
        slip = current.relative-anchor.relative
        if np.linalg.norm(slip) > SLIP_LIMIT or abs(slip[2]) > DEPTH_LIMIT:
            raise RuntimeError(f'SLIP: cube moved relative to measured jaws {slip*1000} mm')
        if cube_turn(anchor.rotation, current.rotation) > ROTATION_LIMIT:
            raise RuntimeError('SLIP: cube rotated relative to measured jaws')
    return current.relative-reference.relative, residual


def validate_loaded(model, q, f, center, rotation, size, reference, uid):
    """Check a live same-ID loaded observation against the frozen probe reference."""
    if not isinstance(reference, LoadedGripReference) or reference.uid != uid:
        raise RuntimeError('Missing or mismatched loaded grip reference')
    current = jaw_observation(model, q, f, center, rotation, size)
    slip, residual = validate_observation(reference.evidence, reference.unloaded,
                                          reference.loaded, current)
    return current, slip, residual


def log_loaded(label, obs, slip, residual):
    """Distinguish model gap, differential jaw motion and genuine cube slip."""
    print(f'{label}: model_gap_mm={obs.gap*1000:.3f}'
          f' fingers_mm={(obs.fingers*1000).round(3).tolist()}'
          f' jaw_center_shift_mm={(obs.shift*1000).round(3).tolist()}'
          f' cube_to_jaw_mm={(obs.relative*1000).round(3).tolist()}'
          f' compensated_slip_mm={(slip*1000).round(3).tolist()}'
          f' total_obstruction_mm={np.sum(residual)*1000:.3f}', flush=True)


def world_z(s, point):
    """Transform a model base point to calibrated world height."""
    return float((s.frame[0]+s.frame[1] @ point)[2])


def check_rise(model, before, previous, current, obs, before_jaw, previous_jaw):
    """Require the cube to follow BOTH accumulated and incremental jaw rise."""
    cube_rise = float(current.world[2]-before.world[2])
    cube_step = float(current.world[2]-previous.world[2])
    jaw_rise = world_z(current, obs.midpoint)-world_z(before, before_jaw.midpoint)
    jaw_step = world_z(current, obs.midpoint)-world_z(previous, previous_jaw.midpoint)
    tcp_rise = world_z(current, model.fk(current.q)[0])-world_z(before, model.fk(before.q)[0])
    print(f'  world_rise_mm={cube_rise*1000:.2f} tcp_rise_mm={tcp_rise*1000:.2f}'
          f' measured_jaw_rise_mm={jaw_rise*1000:.2f}', flush=True)
    if (abs(cube_rise-jaw_rise) > 0.006 or abs(cube_step-jaw_step) > 0.006 or
            jaw_step < 0.010 or cube_step < 0.008 or
            cube_turn(before.world_rotation, current.world_rotation) > ROTATION_LIMIT):
        raise RuntimeError('LIFT REJECTED: same cube did not follow measured jaws')


def probe_and_reference(arm, uid, size, before, evidence):
    """After first lift command, require three good samples before freezing reference."""
    unloaded = observe_snapshot(arm.model, before, size)
    observations = []
    s = before
    for _ in range(3):
        s = fresh(arm, uid)
        obs = observe_snapshot(arm.model, s, size)
        slip, residual = validate_observation(evidence, unloaded, unloaded, obs)
        log_loaded('PROBE LIFT MEASURED', obs, slip, residual)
        check_rise(arm.model, before, before, s, obs, unloaded, unloaded)
        observations.append(obs)
    # The reference cannot be created if the probe is unstable or sliding.
    gaps = np.array([o.gap for o in observations])
    relative = np.array([o.relative for o in observations])
    if (np.ptp(gaps) > 0.001 or
            np.max(np.linalg.norm(relative-relative[0], axis=1)) > 0.0015):
        raise RuntimeError('PROBE LIFT REJECTED: contact/compensated pose not stable')
    # Use the last real sample (not a synthetic mixture of motor/vision states).
    loaded = observations[-1]
    ref = LoadedGripReference(uid, evidence, unloaded, loaded)
    print(f'LOADED GRIP REFERENCE: cube_id={uid}'
          f' fingers_mm={(loaded.fingers*1000).round(3).tolist()}'
          f' model_gap_mm={loaded.gap*1000:.3f}'
          f' cube_to_jaw_mm={(loaded.relative*1000).round(3).tolist()}'
          ' verified_with_three_fresh_samples', flush=True)
    return s, ref


def verify_loaded_lift_step(arm, uid, size, before, previous, reference):
    """Verify every remaining elevation step against the frozen probe reference."""
    before_jaw = observe_snapshot(arm.model, before, size)
    previous_jaw = observe_snapshot(arm.model, previous, size)
    for _ in range(3):
        s = fresh(arm, uid)
        obs, slip, residual = validate_loaded(arm.model, s.q, s.f, s.center, s.rotation,
                                               size, reference, uid)
        log_loaded('LIFT MEASURED', obs, slip, residual)
        check_rise(arm.model, before, previous, s, obs, before_jaw, previous_jaw)
    return s


def verify_loaded_hold(arm, uid, size, final, reference, seconds=5):
    """Require fresh monitored hold without rebasing on the final lift pose."""
    end = time.monotonic()+seconds
    count = 0
    s = final
    while time.monotonic() < end:
        s = fresh(arm, uid)
        obs, slip, residual = validate_loaded(arm.model, s.q, s.f, s.center, s.rotation,
                                               size, reference, uid)
        if (np.max(np.abs(s.q-final.q)) > 0.025 or
                np.linalg.norm(s.world-final.world) > 0.010):
            raise RuntimeError('HOLD REJECTED: arm or held cube moved in world frame')
        count += 1
        if count == 1:
            log_loaded('HOLD MEASURED', obs, slip, residual)
    if count < 3:
        raise RuntimeError('Insufficient fresh hold feedback')
    print(f'HOLD VERIFIED: {count} fresh observations; frozen loaded reference retained',
          flush=True)
    return s


def validate_carry_payload(payload, joints, objects, joint_time, vision_time, now):
    """Pure transport guard; require a real same-ID observation and fresh joints."""
    if (now-joint_time > 0.8 or now-vision_time > 0.8 or
            abs(joint_time-vision_time) > 0.5):
        raise RuntimeError('Payload monitor: stale/unpaired joints or camera')
    uid = payload['uid']
    if uid not in objects:
        raise RuntimeError(f'Payload monitor: cube {uid} not visible')
    model = payload['model']
    q = np.array([joints[n] for n in model.arms])
    f = np.array([joints[n] for n in model.fingers])
    if not np.all(np.isfinite(q)) or np.max(np.abs(q-payload['q'])) > 0.035:
        raise RuntimeError('Payload monitor: arm posture changed')
    point, rotation = objects[uid]
    return validate_loaded(model, q, f, point, rotation, payload['size'],
                           payload['loaded_grip'], uid)
