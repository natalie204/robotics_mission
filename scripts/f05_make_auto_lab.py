"""Generate isolated automatic-arm world, cube PROTO and launch resources."""
import argparse
from pathlib import Path
import re


CAMERAS_VRML = """
    Camera {
      translation 0.55 -0.55 0.72
      rotation 0 0.79 0.61 1.77
      name "f05_cam_a"
      width 480
      height 360
      fieldOfView 1.3
      recognition Recognition { maxRange 2 occlusion 2 }
    }
    Camera {
      translation 0.55 0.55 0.72
      rotation 0 0.79 -0.61 1.77
      name "f05_cam_b"
      width 480
      height 360
      fieldOfView 1.3
      recognition Recognition { maxRange 2 occlusion 2 }
    }
"""


def make_proto(text):
    """Preserve the original physical geometry; tag only recognition metadata."""
    clone, count = re.subn(r'\bPROTO\s+ColoredCube\b', 'PROTO F05AutoCube', text, count=1)
    if count != 1:
        raise ValueError('ColoredCube PROTO declaration not found')
    if re.search(r'\brecognitionColors\b', clone):
        clone, count = re.subn(r'\brecognitionColors\s*\[[^\]]*\]',
                               'recognitionColors [ 1 0 1 ]', clone, count=1)
        if count != 1:
            raise ValueError('Unexpected recognitionColors field in cube PROTO')
    else:
        clone, count = re.subn(r'\bSolid\s*\{', 'Solid {\n    recognitionColors [ 1 0 1 ]',
                               clone, count=1)
        if count != 1:
            raise ValueError('Root Solid not found')
    # Model label is recognition metadata and does not change rendering or physics.
    if re.search(r'\bmodel\s+("[^"]*"|IS\s+\w+)', clone):
        clone = re.sub(r'\bmodel\s+("[^"]*"|IS\s+\w+)', 'model "f05_cube"', clone, count=1)
    else:
        clone = re.sub(r'\bSolid\s*\{', 'Solid {\n    model "f05_cube"', clone, count=1)
    return clone


def make_world(source):
    """Add two virtual camera devices per bodySlot, without robot modifications."""
    source = source.replace('ColoredCube.proto', 'F05AutoCube.proto')
    source, count = re.subn(r'\bColoredCube(?=\s*\{)', 'F05AutoCube', source)
    if count < 2:
        raise ValueError('Expected at least two ColoredCube instances')
    if 'F05AutoCube.proto' not in source:
        raise ValueError('Cube EXTERNPROTO not found')
    source, count = re.subn(r'\bbodySlot\s*\[', lambda m: m.group(0) + CAMERAS_VRML, source)
    if count != 2:
        raise ValueError(f'Expected exactly two bodySlot fields, found {count}')
    return source


def resources(root):
    """Compute all isolated resource files before writing them."""
    sim = root / 'src/robotics_simulation'
    lab = sim / 'worlds/arm_lab.wbt'
    if not lab.is_file():
        raise ValueError('Generate arm_lab.wbt using scripts/f05_make_lab.py first')
    files = {
        sim / 'protos/F05AutoCube.proto': make_proto(
            (sim / 'protos/ColoredCube.proto').read_text()),
        sim / 'worlds/f05_auto_lab.wbt': make_world(lab.read_text()),
    }
    launch = (sim / 'launch/robot_integration.launch.py').read_text()
    if 'arena_robots.wbt' not in launch or "name + '.urdf'" not in launch:
        raise ValueError('Unexpected F03 launch format; inspect launch file')
    files[sim / 'launch/f05_auto.launch.py'] = launch.replace(
        'arena_robots.wbt', 'f05_auto_lab.wbt').replace("name + '.urdf'", "name + '_auto.urdf'")
    for name in ('robot1', 'robot2'):
        urdf = (sim / 'urdf' / (name + '.urdf')).read_text()
        old = 'robotics_control.youbot_driver.YoubotDriver'
        if urdf.count(old) != 1:
            raise ValueError(f'Unexpected driver plugin in {name}.urdf')
        files[sim / 'urdf' / (name + '_auto.urdf')] = urdf.replace(
            old, 'robotics_control.f05_auto_driver.AutoArmDriver')
    return files


def main():
    """Write all generated automatic lab resources."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    for path, data in resources(args.workspace).items():
        path.write_text(data)
        print('Generated:', path)


if __name__ == '__main__':
    main()
