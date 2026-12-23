"""Generate an isolated arm lab from the current F03/F04 world."""
import argparse
from pathlib import Path
import re


def place_cube(world, name, xyz):
    """Move one existing ColoredCube instance, retaining size and physics."""
    pattern = r'(?m)(\bDEF\s+' + re.escape(name) + r'\s+ColoredCube\s*\{)([^{}]*)(\})'
    match = re.search(pattern, world)
    if not match:
        raise ValueError(f'No simple DEF {name} ColoredCube instance found')
    body = match.group(2)
    numbers = ' '.join(f'{v:.6g}' for v in xyz)
    body, count = re.subn(r'(?m)(^\s*translation\s+)[^\n\r]+',
                         lambda m: m.group(1) + numbers, body, count=1)
    if count != 1:
        raise ValueError(f'{name} has no explicit translation')
    return world[:match.start(2)] + body + world[match.end(2):]


def main():
    """Copy the arena and place two test cubes at adjustable coordinates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--r1', nargs=3, type=float, default=[-2.08, 0, 0.03])
    parser.add_argument('--r2', nargs=3, type=float, default=[0.42, 0, 0.23])
    parser.add_argument('--cube-r1')
    parser.add_argument('--cube-r2')
    args = parser.parse_args()
    worlds = Path(__file__).resolve().parents[1] / 'src/robotics_simulation/worlds'
    world = (worlds / 'arena_robots.wbt').read_text()
    names = re.findall(r'\bDEF\s+(\w+)\s+ColoredCube\s*\{', world)
    if len(names) < 2:
        raise ValueError(f'Expected at least two named ColoredCube instances: {names}')
    first, second = args.cube_r1 or names[0], args.cube_r2 or names[1]
    if first == second:
        raise ValueError('Select two distinct cubes')
    for name, xyz in ((first, args.r1), (second, args.r2)):
        world = place_cube(world, name, xyz)
        print(name, 'translation', xyz)
    path = worlds / 'arm_lab.wbt'
    path.write_text(world)
    print('Generated:', path)
    print('Check both positions, supporting surface heights and clearances visually.')


if __name__ == '__main__':
    main()
