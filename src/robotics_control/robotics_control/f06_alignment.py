"""Bounded camera/FK/IK visual alignment for the stationary F06 pickup."""
from dataclasses import dataclass
import itertools
import math
import time

import numpy as np
from robotics_control.f05_grasp_geometry import (
    collision_shapes, cube_clearances, grasp_offset, validate_live_grasp,
)


MAX_ATTEMPTS = 3
DESCENT_STEP = 0.008
DRIFT_LIMIT = 0.0025
TURN_LIMIT = 4.0
MIN_MARGIN = 0.002
# A cube's 24 proper rotational symmetries; avoid treating relabeled faces as motion.
SYMMETRIES = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((-1, 1), repeat=3):
        matrix = np.eye(3)[:, perm] * signs
        if np.linalg.det(matrix) > 0.5:
            SYMMETRIES.append(matrix)


class Realign(ValueError):
    """Retryable pre-close alignment/geometry problem with valid feedback."""


@dataclass
class Snapshot:
    """One fresh paired observation in base and world frames."""

    q: np.ndarray
    f: np.ndarray
    center: np.ndarray
    rotation: np.ndarray
    world: np.ndarray
    world_rotation: np.ndarray
    frame: tuple


def width_on(rotation, axis, size):
    """Full oriented-cube projection on a unit direction, in meters."""
    return float(size * np.sum(np.abs(rotation.T @ axis)))


def angle_between(a, b):
    """Unsigned angle between unit axes; finger sides interchangeable."""
    return math.degrees(math.acos(float(np.clip(abs(np.dot(a, b)), 0, 1))))


def cube_turn(a, b):
    """Smallest rotation angle of a cube, ignoring its equivalent face labels."""
    best = max(np.trace(a.T @ b @ sym) for sym in SYMMETRIES)
    return math.degrees(math.acos(float(np.clip((best-1)/2, -1, 1))))


def horizontal(axis):
    """Normalize a horizontal projection."""
    out = np.array([axis[0], axis[1], 0.0])
    norm = np.linalg.norm(out)
    if norm < 1e-8:
        raise ValueError('No horizontal axis')
    return out/norm


def upright(rotation, degrees=8.0):
    """At least one cube face must be nearly parallel to the world support."""
    return float(np.max(np.abs(rotation[2, :]))) >= math.cos(math.radians(degrees))


def axes_for(rotation, size, gap, preferred, avoid=()):
    """Rank horizontal face-aligned directions by fit; prefer a new side on retry."""
    result = []
    for normal in rotation.T:
        if np.linalg.norm(normal[:2]) < 0.15:
            continue
        axis = horizontal(normal)
        for candidate in (axis, np.array([-axis[1], axis[0], 0.0])):
            if any(angle_between(candidate, old) < 1.0 for old in result):
                continue
            if gap - width_on(rotation, candidate, size) >= 2*MIN_MARGIN:
                result.append(candidate)
    # First prefer untried axes, then narrow projection, then little wrist motion.
    return sorted(result, key=lambda a: (
        any(angle_between(a, old) < 15 for old in avoid),
        width_on(rotation, a, size), angle_between(a, preferred)))


def capture(arm, uid):
    """Read current streams; do not spin or mutate motor targets."""
    now = time.monotonic()
    if (now-arm.last > 0.6 or now-arm.vision_time > 0.6 or
            abs(arm.last-arm.vision_time) > 0.5 or uid not in arm.objects):
        raise RuntimeError('ALIGN: missing fresh paired joint/camera feedback')
    center, rotation = arm.objects[uid]
    q = arm.angles()
    f = np.array([arm.current(arm.fingers)[name] for name in arm.fingers])
    frame, _ = arm.frame()
    if not np.all(np.isfinite(np.r_[q, f, center, rotation.ravel(),
                                    frame[0], frame[1].ravel()])):
        raise RuntimeError('ALIGN: nonfinite observation')
    if (np.max(np.abs(rotation.T @ rotation-np.eye(3))) > 0.015 or
            abs(np.linalg.det(rotation)-1) > 0.02):
        raise RuntimeError('ALIGN: invalid camera orientation')
    return Snapshot(q.copy(), f.copy(), center.copy(), rotation.copy(),
                    frame[0]+frame[1] @ center, frame[1] @ rotation,
                    (frame[0].copy(), frame[1].copy()))


def fresh(arm, uid, timeout=4.0):
    """Wait for new camera AND motor feedback, never use pre-motion samples."""
    previous = arm.last, arm.vision_time
    end = time.monotonic()+timeout
    while time.monotonic() < end:
        arm.spin()
        arm.exclusive()
        if arm.last <= previous[0] or arm.vision_time <= previous[1]:
            continue
        try:
            return capture(arm, uid)
        except RuntimeError:
            continue
    raise RuntimeError('ALIGN: timeout waiting for live same-cube feedback')


def movement(before, after):
    """World displacement and symmetry-aware rotation, separate from base pitch."""
    return (float(np.linalg.norm(after.world-before.world)),
            cube_turn(before.world_rotation, after.world_rotation))


def check_drift(before, after, distance=DRIFT_LIMIT, degrees=TURN_LIMIT):
    """Stop a descent at the first significant cube motion."""
    drift, turn = movement(before, after)
    if drift > distance or turn > degrees:
        raise Realign(f'cube moved {drift*1000:.2f} mm / rotated {turn:.2f} deg')


def settled(arm, uid, support=None, size=0.06, timeout=7.0):
    """Wait until a face is resting stably on the original support plane."""
    start = time.monotonic()
    reference = None
    count = 0
    since = start
    while time.monotonic()-start < timeout:
        s = fresh(arm, uid, timeout=min(3, max(0.3, timeout-(time.monotonic()-start))))
        bottom = s.world[2] - width_on(s.world_rotation, np.array([0., 0., 1.]), size)/2
        if not upright(s.world_rotation) or (support is not None and abs(bottom-support) > 0.004):
            reference, count = None, 0
            continue
        if reference is None or any(a > b for a, b in zip(movement(reference, s),
                                                         (0.0015, 2.0))):
            reference, count, since = s, 1, time.monotonic()
        else:
            count += 1
        if count >= 3 and time.monotonic()-since >= 0.35:
            return s
    raise RuntimeError('ALIGN: cube did not settle on a face; no grasp attempted')


def ensure_open(model, s):
    """Confirm real open positions before moving near the cube."""
    if np.max(np.abs(s.f-model.open)) > 0.0015:
        raise RuntimeError('ALIGN: fingers not fully open')


def log_pose(model, s, size, label):
    """Report measured versus projected geometry, including signed centering."""
    p, down, sep = model.fk(s.q)
    gap = model.gap(s.q, s.f)
    width = width_on(s.rotation, sep, size)
    across = float(np.dot(s.center-p, sep))
    side = float(np.dot(s.center-p, np.cross(down, sep)))
    print(f'{label}: gap_mm={gap*1000:.3f} width_mm={width*1000:.3f}'
          f' across_mm={across*1000:.3f} side_mm={side*1000:.3f}'
          f' allowed_across_mm={((gap-width)/2-0.001)*1000:.3f}', flush=True)
    print(f'  tcp_base_m={p.round(6).tolist()} cube_base_m={s.center.round(6).tolist()}'
          f' cube_world_m={s.world.round(6).tolist()}'
          f' fingers_m={s.f.round(6).tolist()} axis={sep.round(5).tolist()}', flush=True)
    print(f'  cube_rotation_base={s.rotation.round(5).tolist()}', flush=True)
    return p, down, sep, gap, width, across, side


def strict_ik(model, point, axis, seed):
    """Use F05 IK but require tighter modeled Cartesian/orientation residuals."""
    current = horizontal(model.fk(seed)[2])
    if np.dot(current, axis) < 0:
        axis = -axis
    yaw = math.atan2(np.cross(current, axis)[2], np.dot(current, axis))
    seeds = [seed.copy()]
    # arm5 rotates about the tool axis; a top-down wrist has reversed yaw.
    # A 90-degree face change can otherwise converge at the wrong wrist limit.
    if abs(yaw) > 0.02:
        for delta in (-yaw, -yaw+math.pi, -yaw-math.pi):
            candidate = seed.copy()
            candidate[4] += delta
            if model.lo[4]+1e-5 <= candidate[4] <= model.hi[4]-1e-5:
                seeds.append(candidate)
        seeds.sort(key=lambda q: abs(q[4]-seed[4]))
        if abs(yaw) > 0.1:
            seeds = seeds[1:]+seeds[:1]
    valid = []
    for initial in seeds:
        try:
            q = model.solve(point, axis, initial)
        except ValueError:
            continue
        p, down, sep = model.fk(q)
        if (np.linalg.norm(p-point) <= 0.0015 and
                -down[2] >= math.cos(math.radians(2)) and angle_between(sep, axis) <= 2):
            valid.append(q)
            if np.max(np.abs(q-seed)) <= max(0.25, abs(yaw)+0.15):
                return q
    if valid:
        return min(valid, key=lambda q: np.linalg.norm(q-seed))
    raise Realign('IK residual or orientation too large for narrow jaws')


def margins(model, q, f, s, size):
    """Modeled separation by collision primitive."""
    out = {(link, index): value for value, link, index in
           cube_clearances(model, q, f, s.center, s.rotation, size)}
    if not out:
        raise RuntimeError('ALIGN: no modeled collision geometry')
    return out


def support_clearance(model, q, f, frame, support):
    """Lowest modeled arm shape relative to the measured world support plane."""
    bottom = []
    for link, _, local, dims in collision_shapes(model):
        t = model.tf(link, q, f) @ local
        position = frame[0] + frame[1] @ t[:3, 3]
        rotation = frame[1] @ t[:3, :3]
        bottom.append(position[2]-np.dot(np.abs(rotation[2]), dims)/2-support)
    if not bottom:
        raise RuntimeError('ALIGN: missing support clearance geometry')
    return min(bottom)


def segment_check(model, start, end, s, size, support, retreat=False):
    """Check interpolated joint path; a retreat may only separate existing contact."""
    n = max(1, math.ceil(np.max(np.abs(end-start))/0.025))
    previous = margins(model, start, s.f, s, size)
    for q in np.linspace(start, end, n+1)[1:]:
        current = margins(model, q, s.f, s, size)
        if support_clearance(model, q, s.f, s.frame, support) < 0.003:
            raise Realign('modeled support clearance below 3 mm')
        for key, value in current.items():
            if retreat:
                # Permit an already intersecting model only while separating.
                required = min(MIN_MARGIN, previous[key])-0.00015
            else:
                required = MIN_MARGIN
            if value < required:
                raise Realign(f'path clearance {key} {value*1000:.2f} mm')
        previous = current


def step(arm, uid, target, reference, size, support, label, retreat=False):
    """Execute one small checked step with fresh vision before and after the motion."""
    s = fresh(arm, uid)
    ensure_open(arm.model, s)
    if not retreat:
        check_drift(reference, s)
    if np.max(np.abs(target-s.q)) > 0.25:
        raise Realign('joint branch change exceeds visual step bound')
    segment_check(arm.model, s.q, target, s, size, support, retreat=retreat)
    # The IK/path checks may take time. Refresh again before issuing a command.
    latest = fresh(arm, uid)
    ensure_open(arm.model, latest)
    if not retreat:
        check_drift(reference, latest)
    check_drift(s, latest, distance=0.001, degrees=1.5)
    if (np.max(np.abs(latest.q-s.q)) > 0.004 or
            np.linalg.norm(latest.center-s.center) > 0.0015):
        raise Realign('pose changed during path validation')
    # Use the existing diagnostic motion controller with tighter arm tolerance.
    arm.stage = label
    arm.step_label = ''
    try:
        arm.move(dict(zip(arm.arms, target.tolist())), tolerance=0.004, timeout=10)
    finally:
        arm.stage = 'GRIPPER'
        arm.step_label = ''
    after = fresh(arm, uid)
    ensure_open(arm.model, after)
    p = arm.model.fk(after.q)[0]
    goal = arm.model.fk(target)[0]
    if np.linalg.norm(p-goal) > 0.002:
        raise Realign('measured TCP did not track visual waypoint')
    if not retreat:
        check_drift(reference, after)
    return after


def retract(arm, uid, size, support):
    """Lift open jaws vertically without lateral motion or wrist rotation."""
    s = fresh(arm, uid)
    ensure_open(arm.model, s)
    p, down, sep = arm.model.fk(s.q)
    if -down[2] < math.cos(math.radians(3)):
        raise RuntimeError('ALIGN: unsafe retreat pose; inspect manually')
    axis = horizontal(sep)
    xy = p[:2].copy()
    top = s.center[2]+width_on(s.rotation, np.array([0., 0., 1.]), size)/2
    height = max(p[2], top+0.055)
    if height-p[2] > 0.15:
        raise RuntimeError('ALIGN: retreat distance too large')
    print('ALIGN RETRACT: open fingers; vertical retreat before replanning', flush=True)
    for _ in range(25):
        s = fresh(arm, uid)
        p = arm.model.fk(s.q)[0]
        if p[2] >= height-0.0015:
            if min(margins(arm.model, s.q, s.f, s, size).values()) < MIN_MARGIN:
                raise RuntimeError('ALIGN: cannot confirm safe retreat clearance')
            return
        target = np.r_[xy, min(height, p[2]+DESCENT_STEP)]
        q = strict_ik(arm.model, target, axis, s.q)
        step(arm, uid, q, s, size, support, 'ALIGN RETRACT STEP', retreat=True)
    raise RuntimeError('ALIGN: bounded retreat did not converge')


def endpoint(model, s, size, offset, axis):
    """Strict final alignment plus the original F05 collision and pad checks."""
    ensure_open(model, s)
    p, down, sep, gap, width, across, side = log_pose(model, s, size, 'ALIGN FINAL')
    target = s.center + [0, 0, offset]
    if (np.linalg.norm(p-target) > 0.0025 or
            abs(across) > min(0.002, (gap-width)/2-0.0015) or abs(side) > 0.0025 or
            angle_between(sep, axis) > 2 or not upright(s.world_rotation)):
        raise Realign('final live alignment outside the narrow grasp tolerance')
    validate_live_grasp(model, s.q, s.f, s.center, s.rotation, size)


def lift_plan(model, s, lift, size, support):
    """Rebuild vertical lift from the measured corrected grasp pose."""
    p, _, sep = model.fk(s.q)
    axis = horizontal(sep)
    q = s.q
    path = []
    for point in np.linspace(p, p+[0, 0, lift], max(2, math.ceil(lift/0.02))+1)[1:]:
        new = strict_ik(model, point, axis, q)
        if np.max(np.abs(new-q)) > 0.3:
            raise Realign('corrected lift IK branch change')
        for middle in np.linspace(q, new, max(1, math.ceil(np.max(np.abs(new-q))/0.025))+1):
            if support_clearance(model, middle, s.f, s.frame, support) < 0.003:
                raise Realign('corrected lift path too close to support')
        path.append(new)
        q = new
    return path


def align_and_descend(arm, uid, size, lift, initial_center):
    """Camera-closed-loop approach, retraction, correction and final grasp check."""
    model = arm.model
    start = settled(arm, uid, size=size)
    ensure_open(model, start)
    if np.linalg.norm(start.center-initial_center) > 0.035:
        raise RuntimeError('ALIGN: cube moved too far since initial approach')
    support = start.world[2]-width_on(start.world_rotation, np.array([0., 0., 1.]), size)/2
    avoid = []
    for attempt in range(1, MAX_ATTEMPTS+1):
        # If a cube was disturbed, wait at safe hover until it settles again.
        reference = settled(arm, uid, support, size)
        ensure_open(model, reference)
        if np.linalg.norm(reference.world-start.world) > 0.035:
            raise RuntimeError('ALIGN: cube outside bounded correction region')
        p, _, sep, gap, _, _, _ = log_pose(model, reference, size,
                                           f'ALIGN ATTEMPT {attempt}/{MAX_ATTEMPTS}')
        candidates = axes_for(reference.rotation, size, gap, horizontal(sep), avoid)
        if not candidates:
            raise RuntimeError('ALIGN: no horizontal jaw direction fits settled cube')
        axis = candidates[0]
        avoid.append(axis)
        print(f'ALIGN SELECT AXIS: {axis.round(5).tolist()}'
              f' predicted_width_mm={1000*width_on(reference.rotation, axis, size):.3f}',
              flush=True)
        try:
            # More proximal clearance than the F05 nominal pose, while retaining pad overlap.
            offset = grasp_offset(model, reference.q, size, reference.rotation, margin=0.008)
            target = reference.center+[0, 0, offset]
            hover = target+[0, 0, max(0.07, lift)]
            hover[2] = max(p[2], hover[2])
            q_hover = strict_ik(model, hover, axis, reference.q)
            if np.max(np.abs(q_hover-reference.q)) > 1.9:
                raise Realign('hover wrist/arm change too large')
            # Only rotate/recenter at hover, not between partially inserted fingers.
            steps = max(1, math.ceil(np.max(np.abs(q_hover-reference.q))/0.16))
            for q in np.linspace(reference.q, q_hover, steps+1)[1:]:
                step(arm, uid, q, reference, size, support, 'ALIGN HOVER')
            reference = settled(arm, uid, support, size)
            ensure_open(model, reference)
            if np.linalg.norm(reference.world-start.world) > 0.035:
                raise RuntimeError('ALIGN: cube outside bounded correction region')
            # Recompute after the hover motion; apply corrections before descent only.
            offset = grasp_offset(model, reference.q, size, reference.rotation, margin=0.008)
            target = reference.center+[0, 0, offset]
            p, _, sep = model.fk(reference.q)
            fit = model.gap(reference.q, reference.f)-width_on(reference.rotation, sep, size)
            if np.linalg.norm(p[:2]-target[:2]) > 0.002 or fit < 0.004:
                raise Realign('hover centering or orientation changed')
            for _ in range(40):
                s = fresh(arm, uid)
                check_drift(reference, s)
                ensure_open(model, s)
                p = model.fk(s.q)[0]
                if p[2]-target[2] <= 0.001:
                    endpoint(model, s, size, offset, axis)
                    path = lift_plan(model, s, lift, size, support)
                    final = fresh(arm, uid)
                    check_drift(s, final, distance=0.0015, degrees=2)
                    if np.max(np.abs(final.q-s.q)) > 0.004:
                        raise Realign('arm moved while planning corrected lift')
                    endpoint(model, final, size, offset, axis)
                    print('ALIGN VERIFIED BEFORE CLOSE', flush=True)
                    return final, path, offset, axis
                # Fixed XY/yaw through the narrow final approach; never chase a moving cube low.
                next_point = target.copy()
                next_point[2] = max(target[2], p[2]-DESCENT_STEP)
                q = strict_ik(model, next_point, axis, s.q)
                after = step(arm, uid, q, reference, size, support, 'ALIGN DESCEND STEP')
                log_pose(model, after, size, 'ALIGN DESCEND MEASURED')
            raise Realign('bounded descent did not converge')
        except ValueError as exc:
            print(f'ALIGN RETRY REQUIRED: {exc}', flush=True)
            # Retry only before closing and only via a checked vertical retreat.
            retract(arm, uid, size, support)
            if attempt == MAX_ATTEMPTS:
                raise RuntimeError('ALIGN: retry limit reached; no closing or lift') from exc
    raise RuntimeError('ALIGN: no valid approach')


def closing_guard(arm, uid, aligned, size, offset, axis, phase, data):
    """Recheck alignment at first closure and reject movement throughout closure."""
    s = capture(arm, uid)
    if phase == 'before':
        check_drift(aligned, s, distance=0.0015, degrees=2)
        endpoint(arm.model, s, size, offset, axis)
    else:
        check_drift(aligned, s, distance=0.005, degrees=TURN_LIMIT)
        if not upright(s.world_rotation):
            raise RuntimeError('GRIP REJECTED: tilted cube; no lift')
        _, _, _, _, delta, _ = data
        if abs(delta[0]) > 0.004 or abs(delta[1]) > 0.005:
            raise RuntimeError('GRIP REJECTED: cube moved off contact pads; no lift')


def confirm_closed(arm, uid, aligned, size, offset, axis, evidence):
    """Require the final contact evidence still holds immediately before lift."""
    from robotics_control.f06_grip import verified_contact

    s = fresh(arm, uid)
    p, down, sep, gap, width, across, side = log_pose(
        arm.model, s, size, 'GRIP PRE-LIFT RECHECK')
    check_drift(aligned, s, distance=0.005, degrees=TURN_LIMIT)
    aligned_p = arm.model.fk(aligned.q)[0]
    if (np.max(np.abs(s.q-aligned.q)) > 0.008 or
            np.linalg.norm(p-aligned_p) > 0.002 or
            angle_between(sep, axis) > 2 or -down[2] < math.cos(math.radians(3)) or
            abs(p[2] - s.center[2] - offset) > 0.005):
        raise RuntimeError('GRIP REJECTED: corrected pose changed; lift forbidden')
    ok, reason = verified_contact(evidence, s.f, gap, width,
                                  np.array([across, side, s.center[2]-p[2]]),
                                  np.linalg.norm(s.world-aligned.world))
    if not ok:
        raise RuntimeError('GRIP REJECTED: '+reason+'; lift forbidden')
    return s

