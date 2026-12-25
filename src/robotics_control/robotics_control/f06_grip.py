"""Incremental, sensor-gated F06 gripping before any lift command."""
from dataclasses import dataclass
import math
import time

import numpy as np


def closure_steps(opened, closed, current, open_gap, closed_gap, width):
    """Plan bounded incremental finger targets, with a small contact preload."""
    opened, closed, current = [np.asarray(v, dtype=float)
                               for v in (opened, closed, current)]
    if not np.all(np.isfinite(np.r_[opened, closed, current, open_gap, closed_gap, width])):
        raise ValueError('Nonfinite gripper geometry')
    # The final command is intentionally ~10 mm narrower than the visible cube.
    # A true contact should prevent the measured jaws from reaching that target.
    goal_gap = width-0.010
    if not closed_gap+0.001 <= goal_gap < open_gap-0.002:
        raise ValueError('Insufficient model aperture for verified closure')
    ratio = (open_gap-goal_gap)/(open_gap-closed_gap)
    target = opened+ratio*(closed-opened)
    lo, hi = np.minimum(opened, closed), np.maximum(opened, closed)
    current = np.clip(current, lo, hi)
    direction = np.sign(closed-opened)
    if np.any((target-current)*direction < -0.001):
        raise ValueError('Gripper was not fully opened before closure')
    count = max(1, math.ceil(np.max(np.abs(target-current))/0.0015))
    return list(np.linspace(current, target, count+1)[1:])


def contact_check(measured, command, opened, closed, gap, width, cube_delta, shift):
    """Require bilateral mechanical obstruction, geometry and same-cube stability."""
    measured, command, opened, closed, cube_delta = [
        np.asarray(v, dtype=float) for v in
        (measured, command, opened, closed, cube_delta)]
    if not np.all(np.isfinite(np.r_[measured, command, opened, closed,
                                    gap, width, cube_delta, shift])):
        return False, 'Nonfinite grip feedback'
    # Positive means the finger is held back toward its opening direction.
    obstruction = (measured-command)*np.sign(opened-closed)
    if shift > 0.012:
        return False, f'Cube moved {shift*1000:.1f} mm during closing'
    if abs(gap-width) > 0.006:
        return False, f'Gap {gap*1000:.2f} mm does not match width {width*1000:.2f} mm'
    if np.min(obstruction) < 0.001:
        return False, ('Finger contact not confirmed; obstruction_mm='
                       + str((obstruction*1000).round(3).tolist()))
    if abs(cube_delta[0]) > 0.006 or abs(cube_delta[1]) > 0.010:
        return False, 'Cube not centered between contact pads'
    return True, ('both-finger obstruction_mm='
                  + str((obstruction*1000).round(3).tolist()))


def sample(arm, uid, reference, command, label):
    """Read fresh measurements and log actual aperture and cube position."""
    if time.monotonic()-arm.last > 0.6 or time.monotonic()-arm.vision_time > 0.6:
        raise RuntimeError('Gripper/camera telemetry stale')
    if uid not in arm.objects:
        raise RuntimeError(f'Cube {uid} not visible during closing')
    f = np.array([arm.current(arm.fingers)[name] for name in arm.fingers])
    q = arm.angles()
    tcp, approach, sep = arm.model.fk(q)
    if -approach[2] < math.cos(math.radians(3)):
        raise RuntimeError('Grasp axis no longer vertical')
    cube, rotation = arm.objects[uid]
    side = np.cross(approach, sep)
    side /= np.linalg.norm(side)
    displacement = cube-tcp
    delta = np.array([np.dot(displacement, sep), np.dot(displacement, side),
                      displacement[2]])
    shift = float(np.linalg.norm(cube-reference))
    gap = arm.model.gap(q, f)
    width = float(arm.grip_size*np.sum(np.abs(rotation.T @ sep)))
    print(f'{label}: modeled_aperture_mm={gap*1000:.3f}'
          f' cube_projected_width_mm={width*1000:.3f}', flush=True)
    for i, name in enumerate(arm.fingers):
        print(f'  {name}: target_m={command[i]:.6f} measured_m={f[i]:.6f}',
              flush=True)
    print(f'  cube_id={uid} cube_base_xyz_m={cube.round(6).tolist()}'
          f' tcp_base_xyz_m={tcp.round(6).tolist()}'
          f' cube_shift_mm={shift*1000:.2f}'
          f' cube_offset_in_jaw_mm={(delta*1000).round(2).tolist()}', flush=True)
    return f, q, gap, width, delta, shift


def fresh_sample(arm, uid, reference, command, label, previous_state, previous_vision,
                 delay=0.25, timeout=4.0):
    """Wait for distinct post-command state and vision samples."""
    start = time.monotonic()
    while time.monotonic()-start < timeout:
        arm.spin()
        arm.exclusive()
        now = time.monotonic()
        if (now-start >= delay and arm.last > previous_state
                and arm.vision_time > previous_vision and
                now-arm.last <= 0.6 and now-arm.vision_time <= 0.6
                and uid in arm.objects):
            return sample(arm, uid, reference, command, label)
    # Report last available raw motor readings, even if recognition is lost.
    try:
        f = np.array([arm.current(arm.fingers)[name] for name in arm.fingers])
        gap = arm.model.gap(arm.angles(), f)
        print(f'GRIP LAST READINGS: modeled_aperture_mm={gap*1000:.3f}', flush=True)
        for i, name in enumerate(arm.fingers):
            print(f'  {name}: target_m={command[i]:.6f} measured_m={f[i]:.6f}',
                  flush=True)
    except (RuntimeError, ValueError, KeyError) as exc:
        print('GRIP LAST READINGS unavailable:', exc, flush=True)
    raise RuntimeError('No fresh paired finger/cube feedback; lift forbidden')


# The exported distal-pad model is used for collision-free opening/alignment.
# Its inferred inner aperture is not assumed to be a calibrated contact sensor.
# The additional 12 mm candidate window is *not* enough to approve contact.
MAX_GAP_DEFICIT = 0.012
CHALLENGE_STEP = 0.0008
MIN_OBSTRUCTION = 0.00075


@dataclass(frozen=True)
class ContactEvidence:
    """Local reference created only after a stable two-target obstruction test."""

    command: np.ndarray
    measured: np.ndarray
    direction: np.ndarray
    gap: float
    width: float


def candidate_bounds(width, empty_gap):
    """Bound the model discrepancy and require distance from empty closure."""
    return max(empty_gap+0.012, width-min(MAX_GAP_DEFICIT, width*0.20)), width+0.006


def obstruction(measured, command, direction):
    """Positive residual means the motor is held back toward opening."""
    return (np.asarray(measured)-np.asarray(command))*np.asarray(direction)


def contact_candidate(data, command, opened, closed, empty_gap):
    """Only symmetric, centered and distinctly nonempty closure is a candidate."""
    f, q, gap, width, delta, shift = data
    direction = np.sign(opened-closed)
    residual = obstruction(f, command, direction)
    if not np.all(np.isfinite(np.r_[f, q, gap, width, delta, shift, residual])):
        return False, 'Nonfinite contact sample'
    if np.any(np.abs(opened-closed) < 1e-8):
        return False, 'Degenerate finger motion range'
    lo, hi = candidate_bounds(width, empty_gap)
    if not lo <= gap <= hi:
        return False, f'Model gap outside contact candidate range [{lo*1000:.2f},{hi*1000:.2f}] mm'
    if shift > 0.005 or abs(delta[0]) > 0.004 or abs(delta[1]) > 0.005:
        return False, 'Cube displaced from the aligned grasp'
    travel = (f-closed)/(opened-closed)
    if abs(travel[0]-travel[1]) > 0.12:
        return False, 'Asymmetric finger positions'
    if np.min(residual) < MIN_OBSTRUCTION:
        return False, 'No stable bilateral obstruction: '+str((residual*1000).round(3))
    return True, 'bilateral residual_mm='+str((residual*1000).round(3))


def validate_challenge(first, first_target, second, second_target, opened, closed, empty_gap):
    """Verify that both actual fingers resist a distinct, tighter command."""
    for data, command in ((first, first_target), (second, second_target)):
        ok, reason = contact_candidate(data, command, opened, closed, empty_gap)
        if not ok:
            return False, reason
    direction = np.sign(opened-closed)
    commanded = (first_target-second_target)*direction
    measured = np.abs(second[0]-first[0])
    residual = obstruction(second[0], second_target, direction)
    if np.min(commanded) < CHALLENGE_STEP-1e-6:
        return False, 'Challenge did not command a distinct closing displacement'
    if np.any(measured > commanded*0.72) or np.any(measured > 0.00065):
        return False, 'Fingers followed the challenge target; contact unproven'
    if np.min(residual) < 0.0012:
        return False, 'Challenge did not establish sufficient bilateral obstruction'
    reason = (f'command_step_mm={(commanded*1000).round(3).tolist()} '
              f'measured_step_mm={(measured*1000).round(3).tolist()} '
              f'obstruction_mm={(residual*1000).round(3).tolist()}')
    return True, reason


def held_contact(evidence, measured, gap):
    """Track the original finger plateau; do not treat a model bias as calibration."""
    if not isinstance(evidence, ContactEvidence):
        return False, 'Missing per-pick contact evidence'
    f = np.asarray(measured)
    if not np.all(np.isfinite(np.r_[f, gap, evidence.measured, evidence.gap,
                                    evidence.command, evidence.direction])):
        return False, 'Nonfinite held-contact feedback'
    if (abs(gap-evidence.gap) > 0.0025 or
            np.max(np.abs(f-evidence.measured)) > 0.0015):
        return False, 'Finger plateau or model gap changed'
    if np.min(obstruction(f, evidence.command, evidence.direction)) < MIN_OBSTRUCTION:
        return False, 'One or both fingers no longer obstructed'
    return True, 'original bilateral contact retained'


def verified_contact(evidence, measured, gap, width, delta, shift):
    """Combine the per-pick contact baseline and the still-centered same cube."""
    ok, reason = held_contact(evidence, measured, gap)
    if not ok:
        return False, reason
    if not np.all(np.isfinite(np.r_[width, delta, shift])):
        return False, 'Nonfinite cube feedback'
    if abs(width-evidence.width) > 0.004:
        return False, 'Projected width changed after contact'
    if shift > 0.008 or abs(delta[0]) > 0.005 or abs(delta[1]) > 0.006:
        return False, 'Cube displaced relative to grasp'
    return True, reason


def settled_contact_sample(arm, uid, reference, command, q0, empty_gap, guard,
                           label, dwell=0.45, timeout=5.0):
    """Require several distinct motor/vision samples at one fixed target."""
    end = time.monotonic()+timeout
    stable_since = None
    stable_f = None
    count = 0
    while time.monotonic() < end:
        data = fresh_sample(arm, uid, reference, command, label, arm.last,
                            arm.vision_time, delay=0.12,
                            timeout=max(0.3, min(2, end-time.monotonic())))
        if guard is not None:
            guard('closing', data)
        f, q, gap, width, delta, shift = data
        if not np.all(np.isfinite(np.r_[f, q, gap, width, delta, shift])):
            raise RuntimeError('GRIP REJECTED: invalid closure feedback')
        if shift > 0.005 or np.max(np.abs(q-q0)) > 0.025:
            raise RuntimeError('GRIP REJECTED: cube/arm moved; no lift')
        lo, _ = candidate_bounds(width, empty_gap)
        if gap < lo:
            raise RuntimeError(f'GRIP REJECTED: model gap {gap*1000:.2f} mm below '
                               f'bounded contact window {lo*1000:.2f} mm; no lift')
        now = time.monotonic()
        if stable_f is None or np.max(np.abs(f-stable_f)) > 0.0003:
            stable_f, stable_since, count = f.copy(), now, 1
        else:
            count += 1
        if count >= 3 and now-stable_since >= dwell:
            return data
    raise RuntimeError('GRIP REJECTED: finger positions did not settle; no lift')


def close_verified(arm, uid, size, reference, guard=None):
    """Close gradually and prove stable bilateral obstruction before a probe."""
    arm.grip_size = size
    arm.refresh()
    opened = np.asarray(arm.model.open)
    closed = np.asarray(arm.model.closed)
    observed = fresh_sample(arm, uid, reference, opened, 'GRIP BEFORE CLOSE',
                            arm.last, arm.vision_time, delay=0)
    if guard is not None:
        guard('before', observed)
    f0, q0, gap, width, _, shift = observed
    if shift > 0.005 or gap-width < 0.002:
        raise RuntimeError('GRIP REJECTED: opening or alignment changed; no lift')
    empty_gap = arm.model.gap(q0, closed)
    steps = closure_steps(opened, closed, f0, arm.model.gap(q0, opened),
                          empty_gap, width)
    print(f'GRIP ADAPTIVE CONTROL: {len(steps)} bounded approach targets', flush=True)
    reason = 'No stable two-finger contact'
    for i, command in enumerate(steps, 1):
        arm.send(dict(zip(arm.fingers, command.tolist())))
        data = settled_contact_sample(arm, uid, reference, command, q0, empty_gap,
                                      guard, f'GRIP STEP {i}/{len(steps)}')
        ok, reason = contact_candidate(data, command, opened, closed, empty_gap)
        print(f'GRIP CONTACT CHECK: {reason}', flush=True)
        if not ok:
            continue
        # A first obstruction alone can be tracking lag. Request only ONE extra
        # sub-millimeter closing challenge, then require a measured plateau.
        direction = np.sign(opened-closed)
        challenge = command-CHALLENGE_STEP*direction
        if (np.any((challenge-closed)*direction < 0.001) or
                arm.model.gap(q0, challenge) < empty_gap+0.010):
            raise RuntimeError('GRIP REJECTED: challenge exceeds safe command bound')
        print(f'GRIP CONTACT CANDIDATE: model_gap_mm={data[2]*1000:.3f}'
              f' projected_width_mm={data[3]*1000:.3f}'
              f' model_residual_mm={(data[3]-data[2])*1000:.3f}', flush=True)
        arm.send(dict(zip(arm.fingers, challenge.tolist())))
        second = settled_contact_sample(arm, uid, reference, challenge, q0,
                                        empty_gap, guard, 'GRIP CONTACT CHALLENGE',
                                        dwell=0.8)
        valid, reason = validate_challenge(data, command, second, challenge,
                                           opened, closed, empty_gap)
        if not valid:
            raise RuntimeError('GRIP REJECTED: '+reason+'; no lift')
        f, _, contact_gap, contact_width, _, _ = second
        evidence = ContactEvidence(challenge.copy(), f.copy(), direction.copy(),
                                   float(contact_gap), float(contact_width))
        print('GRASP VERIFIED BEFORE LIFT: stable contact candidate; '+reason, flush=True)
        print(f'GRIP CONTACT REFERENCE: model_gap_mm={contact_gap*1000:.3f}'
              f' observed_width_mm={contact_width*1000:.3f}; physical probe required',
              flush=True)
        return evidence
    raise RuntimeError('GRIP REJECTED: '+reason+'; no lift')
