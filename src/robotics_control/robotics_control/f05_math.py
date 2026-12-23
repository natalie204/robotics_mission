"""Validation helpers for the teach-and-repeat arm controller."""
import math
import re


def select_devices(inventory, arms=None, fingers=None):
    """Select exactly five arm and two finger motors from live inventory."""
    devices = {m['name']: m for m in inventory['motors'] if not m['wheel']}
    arms = arms or sorted(n for n in devices if re.fullmatch(r'arm[1-5]', n))
    fingers = fingers or sorted(n for n in devices if 'finger' in n.lower())
    if (len(arms) != 5 or len(fingers) != 2 or
            len(set(arms + fingers)) != 7):
        raise ValueError('Need 5 arm and 2 finger names; use explicit --arm/--fingers.')
    for name in arms + fingers:
        if name not in devices:
            raise ValueError(f'Unknown or wheel motor: {name}')
        m = devices[name]
        lo, hi = m['min'], m['max']
        if lo is None or hi is None or not (
                math.isfinite(lo) and math.isfinite(hi) and lo < hi):
            raise ValueError(f'Invalid limits for {name}: {lo}, {hi}')
        if name in arms and not m['position_sensor']:
            raise ValueError(f'Arm feedback unavailable: {name}')
    return list(arms), list(fingers), devices


def validate_targets(targets, devices):
    """Reject unknown, nonfinite or out-of-range commands."""
    if not targets:
        raise ValueError('Empty command')
    for name, value in targets.items():
        if name not in devices:
            raise ValueError(f'Unknown motor {name}')
        lo, hi = devices[name]['min'], devices[name]['max']
        if not math.isfinite(value) or not lo <= value <= hi:
            raise ValueError(f'{name}: {value} outside [{lo}, {hi}]')
    return targets


def endpoints(fingers, devices, open_at):
    """Derive open and closed targets using visually verified direction."""
    if len(open_at) == 1:
        open_at = open_at * len(fingers)
    if len(open_at) != len(fingers) or any(
            x not in ('min', 'max') for x in open_at):
        raise ValueError('Specify min/max for each finger')
    opened = {n: devices[n][d] for n, d in zip(fingers, open_at)}
    closed = {n: devices[n]['min' if d == 'max' else 'max']
              for n, d in zip(fingers, open_at)}
    return opened, closed


def reached(actual, target, tolerance):
    """Require every requested feedback value to be finite and in tolerance."""
    return all(n in actual and math.isfinite(actual[n]) and
               abs(actual[n] - v) <= tolerance for n, v in target.items())


def obstruction(actual, empty, opened, closed):
    """Detect finger displacement toward open relative to empty baseline."""
    if not all(n in actual and n in empty for n in opened):
        return False
    return all(math.isfinite(actual[n]) and math.isfinite(empty[n]) and
               (actual[n] - empty[n]) * (1 if opened[n] > closed[n] else -1)
               >= max(0.001, 0.08 * abs(opened[n] - closed[n]))
               for n in opened)
