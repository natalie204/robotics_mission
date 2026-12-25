"""Side approach version of the F06 contact loop using original evidence types."""
import time

import numpy as np
from robotics_control.f06_grip import (
    CHALLENGE_STEP, ContactEvidence, candidate_bounds, closure_steps, contact_candidate,
    MIN_OBSTRUCTION, validate_challenge,
)


def sample(arm, uid, reference, command, label):
    """Read fresh measurements and log actual aperture and cube position."""
    if time.monotonic()-arm.last > 0.6 or time.monotonic()-arm.vision_time > 0.6:
        raise RuntimeError('Gripper/camera telemetry stale')
    if uid not in arm.objects:
        raise RuntimeError(f'Cube {uid} not visible during closing')
    f = np.array([arm.current(arm.fingers)[name] for name in arm.fingers])
    q = arm.angles()
    tcp, approach, sep = arm.model.fk(q)
    if approach[0] < .997 or abs(approach[2]) > .035:
        raise RuntimeError('F13 grasp axis no longer horizontal')
    cube, rotation = arm.objects[uid]
    side = np.cross(approach, sep)
    side /= np.linalg.norm(side)
    displacement = cube-tcp
    delta = np.array([np.dot(displacement, sep), np.dot(displacement, side),
                      np.dot(displacement, approach)])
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


def corrected_target(model, q0, opened, closed, f0, empty_gap, width0,
                     command, data, widths):
    """F13 only. Recompute the same final preload from a stable, narrower projection."""
    if len(widths) < 3:
        return None
    f, q, gap, width, delta, shift = data
    values = np.asarray(widths[-3:], dtype=float)
    if not np.all(np.isfinite(np.r_[f, q, gap, width, delta, shift, values, width0, command])):
        return None
    live = float(np.median(values))
    direction = np.sign(opened-closed)
    residual = (f-command)*direction
    lo, hi = candidate_bounds(width, empty_gap)
    if (np.ptp(values) > .00015 or not .0002 <= width0-live <= .001+1e-9
            or not lo+.0006 <= gap <= hi or shift > .002
            or np.max(np.abs(q-q0)) > .012 or abs(delta[0]) > .002
            or abs(delta[1]) > .003 or abs(delta[2]-.02165) > .003
            or np.min(residual) < .00030 or np.ptp(residual) > .00020):
        return None
    # Keep F06's original preload rule. Never change its thresholds or force a lift.
    new = closure_steps(opened, closed, f0, model.gap(q0, opened), empty_gap, live)[-1]
    extra = (command-new)*direction
    challenge = new-CHALLENGE_STEP*direction
    if (not np.isfinite(np.r_[new, challenge]).all() or np.min(extra) <= 0
            or np.max(extra) > .00050+1e-9
            or np.min(residual+extra) < MIN_OBSTRUCTION
            or np.min((challenge-closed)*direction) < .001
            or model.gap(q0, challenge) < empty_gap+.010):
        return None
    return new


def close_verified(arm, uid, size, reference, guard=None):
    """Close gradually and prove stable bilateral obstruction before a probe."""
    print('F13 SIDE GRIP V2 uid=', uid, flush=True)
    widths = []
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
        widths.append(float(data[3]))
        if (not ok and i == len(steps) and guard is not None
                and reason.startswith('No stable bilateral obstruction')):
            candidate = corrected_target(arm.model, q0, opened, closed, f0, empty_gap,
                                         width, command, data, widths)
            if candidate is not None:
                # Reject transient motor lag before issuing one bounded extra command.
                again = settled_contact_sample(arm, uid, reference, command, q0,
                                               empty_gap, guard, 'F13 WIDTH RECHECK')
                if (np.max(np.abs(again[0]-data[0])) > .00012
                        or abs(again[3]-data[3]) > .00010
                        or np.linalg.norm(again[4]-data[4]) > .00030):
                    raise RuntimeError('F13 unstable width or finger readings; no lift')
                candidate = corrected_target(arm.model, q0, opened, closed, f0, empty_gap,
                                             width, command, again, widths+[again[3]])
                if candidate is None:
                    raise RuntimeError('F13 width correction not confirmed; no lift')
                extra = np.abs(candidate-command)
                print(f'F13 WIDTH UPDATE uid={uid} initial_mm={width*1000:.3f}'
                      f' live_mm={again[3]*1000:.3f}'
                      f' extra_mm={(extra*1000).round(3).tolist()}'
                      f' target_mm={(candidate*1000).round(3).tolist()}', flush=True)
                command = candidate
                arm.send(dict(zip(arm.fingers, command.tolist())))
                data = settled_contact_sample(arm, uid, reference, command, q0,
                                              empty_gap, guard, 'F13 CORRECTED CONTACT')
                if (abs(data[3]-again[3]) > .00025 or data[5] > .002
                        or np.linalg.norm(data[4]-again[4]) > .0006
                        or np.any(np.abs(data[0]-again[0]) > extra*.70)):
                    raise RuntimeError('F13 corrected contact not stable; no lift')
                ok, reason = contact_candidate(data, command, opened, closed, empty_gap)
                print('F13 CORRECTED CHECK:', reason, flush=True)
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
