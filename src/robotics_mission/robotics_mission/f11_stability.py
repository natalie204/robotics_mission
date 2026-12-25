"""F11-only differential jaw travel checks after F06 has verified the lift."""
import math
import time

import numpy as np
from robotics_control.f06_alignment import cube_turn, fresh
from robotics_control.f06_grip import ContactEvidence, candidate_bounds, obstruction
from robotics_control.f06_loaded_grip import (
    DEPTH_LIMIT, GAP_LIMIT, JAW_TRAVEL_LIMIT, LoadedGripReference, ROTATION_LIMIT,
    SLIP_LIMIT, jaw_observation, log_loaded,
)
from robotics_control.f06_math import to_base


def details(label, ref, obs):
    """Report simultaneous signals and both anchor deltas in millimeters."""
    evidence = ref.evidence
    residual = obstruction(obs.fingers, evidence.command, evidence.direction)
    log_loaded(label, obs, obs.relative-ref.loaded.relative, residual)
    for name, anchor in (('unloaded', ref.unloaded), ('loaded', ref.loaded)):
        print(f'F11 ANCHOR {name} uid={ref.uid}'
              f' travel_mm={np.round((obs.shift-anchor.shift)*1000, 5)}'
              f' slip_mm={np.round((obs.relative-anchor.relative)*1000, 5)}'
              f' turn_deg={cube_turn(anchor.rotation, obs.rotation):.4f}'
              f' gap_delta_mm={(obs.gap-anchor.gap)*1000:.4f}'
              f' residual_mm={np.round(residual*1000, 4)}', flush=True)


def differential(ref, obs):
    """Only allow opposite-side travel supported by the original contact preload."""
    e = ref.evidence
    a = ref.loaded
    travel = obs.shift-a.shift
    if abs(travel[0]) <= JAW_TRAVEL_LIMIT:
        return False

    original = obstruction(e.measured, e.command, e.direction)
    live = obstruction(obs.fingers, e.command, e.direction)
    budget = float(np.sum(original))
    # With a symmetric finger command, each side may use at most half the
    # measured total obstruction before the other pad reaches its target.
    # This is an upper bound, not a claim about measured force.
    delta = obs.fingers-a.fingers
    expected = .5*(delta[1]-delta[0])
    if (not np.allclose(e.direction, [1., 1.]) or abs(e.command[0]-e.command[1]) > .0001
            or np.min(original) <= 0. or np.min(live) < 0.
            or abs(travel[0]) > min(.0036, budget)
            or obs.shift[0]*a.shift[0] >= 0
            or max(abs(obs.shift[0]), abs(a.shift[0])) > budget/2+.00005
            or delta[0]*delta[1] >= 0 or abs(expected-travel[0]) > .0001
            or abs(np.sum(live)-budget) > .00025
            or max(abs(obs.gap-a.gap), abs(obs.gap-e.gap)) > .00025
            or max(np.linalg.norm(obs.relative-k.relative)
                   for k in (ref.unloaded, a)) > .001
            or max(cube_turn(k.rotation, obs.rotation) for k in (ref.unloaded, a)) > 2.):
        raise RuntimeError(f'F11 jaw excursion unsupported: {travel*1000} mm, '
                           f'contact budget={budget*1000:.3f} mm')
    return True


def evaluate(ref, obs):
    """Apply F06 contact and slip guards before classifying jaw motion."""
    evidence = ref.evidence
    unloaded, reference, current = ref.unloaded, ref.loaded, obs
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
    for name, anchor in (('unloaded', unloaded), ('loaded', reference)):
        slip = current.relative-anchor.relative
        travel = current.shift-anchor.shift
        if not np.isfinite(np.r_[slip, travel]).all():
            raise RuntimeError('F11 invalid feedback')
        if np.linalg.norm(slip) > SLIP_LIMIT or abs(slip[2]) > DEPTH_LIMIT:
            raise RuntimeError(f'SLIP: cube relative to {name} jaws {slip*1000} mm')
        if cube_turn(anchor.rotation, current.rotation) > ROTATION_LIMIT:
            raise RuntimeError('SLIP: cube rotated relative to measured jaws')
        if np.linalg.norm(travel[1:]) > .0015:
            raise RuntimeError('SLIP: transverse jaw travel')
        if name == 'unloaded' and abs(travel[0]) > JAW_TRAVEL_LIMIT:
            raise RuntimeError('SLIP: travel outside original unloaded bound')
    return differential(ref, obs)


def checked(model, q, f, center, rotation, size, ref, uid):
    """Keep the original immutable reference and identify the same cube."""
    if not isinstance(ref, LoadedGripReference) or ref.uid != uid:
        raise RuntimeError('F11 missing or mismatched reference')
    obs = jaw_observation(model, q, f, center, rotation, size)
    try:
        extra = evaluate(ref, obs)
    except (ValueError, RuntimeError):
        details('F11 GRIP REJECTED', ref, obs)
        raise
    return obs, extra


def carry_check(nav, now):
    """Require paired feedback and the original loaded arm posture."""
    p = nav.payload
    uid, model = p['uid'], p['model']
    age = np.array([now-nav.joint_time, now-nav.vision_time])
    if (not np.isfinite(age).all() or np.max(age) > .55 or abs(age[0]-age[1]) > .30
            or uid not in nav.objects):
        raise RuntimeError(f'F11 stale/unpaired or missing cube {uid}, ages={age}')
    q = np.array([nav.joints[k] for k in model.arms])
    f = np.array([nav.joints[k] for k in model.fingers])
    if not np.isfinite(q).all() or np.max(abs(q-p['q'])) > .035:
        raise RuntimeError('F11 loaded arm posture changed')
    point, orientation = nav.objects[uid]
    return checked(model, q, f, point, orientation, p['size'], p['loaded_grip'], uid)


class Pause:
    """Stop once per excursion and require three new motor/camera pairs."""

    def __init__(self):
        """Keep a state separate from the immutable grip reference."""
        self.since = None
        self.approved = False
        self.count = 0

    def hold(self, extra, now, joint, vision, travel):
        """A repeated ROS sample cannot advance the counter."""
        if self.approved and abs(travel) < .0027:
            self.approved = False
        if self.since is None:
            if not extra or self.approved:
                return False
            self.since = now
            self.last = (joint, vision)
            self.count = 0
            print('F11 JAW PAUSE: stopping for 3 fresh pairs', flush=True)
            return True
        if now-self.since > 3.:
            raise RuntimeError('F11 grip recheck timeout')
        if (now-self.since >= .20 and joint > max(self.last[0], self.since+.12)
                and vision > max(self.last[1], self.since+.12) and abs(joint-vision) <= .15):
            self.last = (joint, vision)
            self.count += 1
        if self.count < 3:
            return True
        self.approved = abs(travel) >= .0027
        self.since = None
        print('F11 JAW RECHECK OK 3/3', flush=True)
        return False


def ramp(previous, demand, dt):
    """Slew the four loaded wheel commands together, including ordinary braking."""
    delta = np.asarray(demand)-previous
    limit = 1.5*min(max(dt, 0.), .10)
    return previous+delta*min(1., limit/max(float(np.max(abs(delta))), 1e-10))


def stationary_check(arm, payload):
    """Verify arrival and lowering, using the same two anchors as transport."""
    uid, ref = payload['uid'], payload['loaded_grip']
    for i in range(4):
        state = fresh(arm, uid)
        obs, extra = checked(arm.model, state.q, state.f, state.center, state.rotation,
                             payload['size'], ref, uid)
        if i == 0:
            details('F11 STATIONARY GRIP', ref, obs)
            if not extra:
                break
    return state


def place_at(self, payload, target):
    """Plan short stationary placement from the measured held position."""
    uid, size = payload['uid'], payload['size']
    state = stationary_check(self, payload)
    held, q0, f = state.center, state.q, state.f
    if np.max(np.abs(q0-payload['q'])) > 0.035:
        raise RuntimeError('Payload arm posture changed after navigation')
    frame, _ = self.frame()
    desired = to_base(target, frame)
    if np.linalg.norm(desired[:2]-held[:2]) > 0.10:
        raise RuntimeError('Arrival too far for this short stationary placement')
    for other, (p, _) in self.objects.items():
        if other != uid and np.linalg.norm(p[:2]-desired[:2]) < size*1.7:
            raise RuntimeError(f'Visible cube {other} occupies placement')
    tcp, approach, sep = self.model.fk(q0)
    if -approach[2] < math.cos(math.radians(3)):
        raise RuntimeError('Held arm is not in vertical grasp pose')
    axis = np.r_[sep[:2], 0.]
    axis /= np.linalg.norm(axis)
    offset = tcp-held
    final = desired+offset
    above = np.array([final[0], final[1], tcp[2]])
    if above[2]-final[2] < 0.05:
        raise RuntimeError('Insufficient height for placing on selected surface')
    sideways = self.model.waypoints(tcp, above, axis, q0, spacing=0.015)
    lower = self.model.waypoints(above, final, axis, sideways[-1], spacing=0.02)
    retreat = list(reversed([sideways[-1]]+lower[:-1]))
    floor = desired[2]-size/2
    # F05-style check for finger pads; payload bottom must not go below floor.
    for q in sideways+lower+retreat:
        p = self.model.fk(q)[0]
        if p[2]-offset[2]-size/2 < floor-0.008:
            raise RuntimeError('Planned payload penetrates support')
        for link, t, dims in self.model.chosen:
            box = self.model.tf(link, q, self.model.open) @ t
            bottom = box[2, 3]-np.dot(np.abs(box[2, :3]), dims)/2
            if bottom < floor-0.002:
                raise RuntimeError('Planned pad penetrates support')
    print('PLACE PLAN OK world=', target.round(4), 'local=', desired.round(4),
          flush=True)
    for q in sideways:
        self.follow('PLACE_ABOVE', [q])
        stationary_check(self, payload)
    for q in lower[:-1]:
        self.follow('PLACE_LOWER', [q])
        stationary_check(self, payload)
    # At setdown the support may take the load; require actual world target.
    self.follow('PLACE_LOWER', lower[-1:])
    # Do not release at an unverified location.
    self.verify_world(uid, target, tolerance=0.025, z_tolerance=0.010)
    self.grip('open')
    self.follow('PLACE_RETREAT', retreat)
    self.verify_world(uid, target, tolerance=0.035)
    end = time.monotonic()+2
    while time.monotonic() < end:
        self.verify_world(uid, target, seconds=2, tolerance=0.035)
    print('F11 SETDOWN: same cube transported and placed at world target', flush=True)
