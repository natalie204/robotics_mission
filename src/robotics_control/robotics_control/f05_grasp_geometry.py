"""Grasp height and interference checks using exported arm collision primitives."""
import math

import numpy as np
from robotics_control.f05_kinematics import origin, vector


def collision_shapes(model):
    """Yield arm-descendant bounding primitives as oriented boxes."""
    chain = set(model.mapping.values())
    for link, path in model.paths.items():
        if not any(j.get('name') in chain for j in path):
            continue
        for index, col in enumerate(model.links[link].findall('collision')):
            g = col.find('geometry')
            if g is None:
                continue
            box = g.find('box')
            cyl = g.find('cylinder')
            sphere = g.find('sphere')
            if box is not None:
                dims = vector(box.get('size'), [0, 0, 0])
            elif cyl is not None:
                radius, length = float(cyl.get('radius')), float(cyl.get('length'))
                dims = np.array([2*radius, 2*radius, length])
            elif sphere is not None:
                dims = np.full(3, 2*float(sphere.get('radius')))
            else:
                continue
            yield link, index, origin(col.find('origin')), dims


def grasp_offset(model, q, size, rotation, margin=0.005):
    """Derive a raised grasp TCP clearing the proximal jaws and palm."""
    palm = model.tf(model.palm, q, model.open)
    inv = np.linalg.inv(palm)
    forward = model.forward_local
    tcp = model.tcp_local
    half_z = size/2 * np.sum(np.abs(rotation[2, :]))
    offset = 0.0
    intervals = []
    print('--- GRIPPER GEOMETRY ---', flush=True)
    for i, boxes in enumerate(model.pads):
        for box in boxes:
            link, transform, dims = box
            t = inv @ model.tf(link, q, model.open) @ transform
            z = float(np.dot(t[:3, 3]-tcp, forward))
            extent = float(np.dot(np.abs(t[:3, :3].T @ forward), dims)/2)
            low, high = z-extent, z+extent
            if box is model.chosen[i]:
                intervals.append((low, high))
                offset = max(offset, high-half_z+margin)
                label = 'GRASP PAD'
            else:
                # The non-gripping proximal parts must stay above the cube.
                offset = max(offset, half_z+high+margin)
                label = 'PROXIMAL PART'
            print(f'  {link} {label}: tool_depth_mm=[{low*1000:.2f},'
                  f' {high*1000:.2f}]', flush=True)
    for link, _, transform, dims in collision_shapes(model):
        if link != model.palm:
            continue
        extent = (np.dot(transform[:3, 3]-tcp, forward) +
                  np.dot(np.abs(transform[:3, :3].T @ forward), dims)/2)
        offset = max(offset, half_z+extent+margin)
    # The raised pad must still overlap a substantial fraction of cube height.
    overlaps = [max(0, min(high, offset+half_z)-max(low, offset-half_z))
                for low, high in intervals]
    if len(overlaps) != 2 or min(overlaps) < max(0.010, size*0.20):
        raise ValueError('No valid raised grasp: too little fingertip overlap')
    if offset > half_z-0.006:
        raise ValueError('No valid raised grasp: proximal clearance requires excessive height')
    print(f'GEOMETRY GRASP: offset_z_mm={offset*1000:.3f},'
          f' min_pad_overlap_mm={min(overlaps)*1000:.3f},'
          f' nominal_clearance_mm={margin*1000:.1f}', flush=True)
    return float(offset)


def separation_margin(a_pos, a_rot, a_dims, b_pos, b_rot, b_dims):
    """Maximum separating-axis margin; positive means disjoint oriented boxes."""
    axes = list(a_rot.T) + list(b_rot.T)
    axes += [np.cross(a, b) for a in a_rot.T for b in b_rot.T]
    delta = b_pos-a_pos
    best = -math.inf
    for axis in axes:
        norm = np.linalg.norm(axis)
        if norm < 1e-8:
            continue
        axis = axis/norm
        ra = np.dot(np.abs(a_rot.T @ axis), a_dims)/2
        rb = np.dot(np.abs(b_rot.T @ axis), b_dims)/2
        best = max(best, float(abs(np.dot(delta, axis))-ra-rb))
    return best


def cube_clearances(model, q, f, center, rotation, size, skip_grasp_pads=False):
    """Check all modeled arm primitives against a cube as oriented boxes."""
    out = []
    dims_cube = np.full(3, size)
    for link, index, transform, dims in collision_shapes(model):
        if skip_grasp_pads and any(
                link == l and np.allclose(transform, t) and np.allclose(dims, s)
                for l, t, s in model.chosen):
            continue
        t = model.tf(link, q, f) @ transform
        gap = separation_margin(t[:3, 3], t[:3, :3], dims,
                                center, rotation, dims_cube)
        out.append((gap, link, index))
    return sorted(out)


def validate_pick_path(model, q0, waypoints, center, rotation, size):
    """Reject approximate swept open-jaw intersections before grasping."""
    previous = q0
    for i, q in enumerate(waypoints, 1):
        steps = max(1, int(np.ceil(np.max(np.abs(q-previous))/0.04)))
        for sample in np.linspace(previous, q, steps+1)[1:]:
            clearances = cube_clearances(model, sample, model.open, center, rotation, size)
            if clearances and clearances[0][0] < -0.0005:
                gap, link, index = clearances[0]
                raise ValueError(f'Cube interference at waypoint {i}: {link}[{index}]'
                                 f' overlap margin {-gap*1000:.2f} mm')
        previous = q
    print('GEOMETRY PATH OK: open gripper avoids modeled cube interference', flush=True)


def validate_live_grasp(model, q, f, center, rotation, size):
    """Verify all open-jaw parts and proximal parts during predicted closure."""
    p, approach, sep = model.fk(q)
    if -approach[2] < math.cos(math.radians(3)):
        raise ValueError('Live grasp tool is not vertical')
    width = size*float(np.sum(np.abs(rotation.T @ sep)))
    gap = model.gap(q, f)
    across = abs(float(np.dot(center-p, sep)))
    if gap-width < 0.002 or across > (gap-width)/2-0.001:
        raise ValueError('Live cube not centered inside open fingertip clearance')
    open_clear = cube_clearances(model, q, f, center, rotation, size)
    # Conservative check even at fully commanded closure (ignore contact pads).
    closed_clear = cube_clearances(model, q, model.closed, center, rotation, size,
                                   skip_grasp_pads=True)
    for label, clearances in [('OPEN', open_clear), ('PROXIMAL CLOSED', closed_clear)]:
        if not clearances:
            raise ValueError('Missing exported collision primitives')
        margin, link, index = clearances[0]
        if margin < 0.0005:
            raise ValueError(f'{label} interference: {link}[{index}]'
                             f' separating margin {margin*1000:.2f} mm')
        print(f'LIVE {label} nearest modeled clearance: {link}[{index}]'
              f' {margin*1000:.2f} mm', flush=True)
    # Verify contact pads remain within height of cube and transverse width.
    half_z = size/2*np.sum(np.abs(rotation[2, :]))
    for link, transform, dims in model.chosen:
        t = model.tf(link, q, f) @ transform
        extent_z = np.dot(np.abs(t[2, :3]), dims)/2
        overlap = min(t[2, 3]+extent_z, center[2]+half_z)-max(
            t[2, 3]-extent_z, center[2]-half_z)
        if overlap < max(0.010, size*0.20):
            raise ValueError('Live fingertip vertical overlap inadequate')
    lateral = np.cross(approach, sep)
    if abs(np.dot(center-p, lateral)) > 0.006:
        raise ValueError('Live cube too far laterally from contact pads')
    print('LIVE GRASP GEOMETRY VERIFIED', flush=True)
