"""Generate the F03 world without modifying the F02 reference world."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
WORLDS = ROOT / 'src/robotics_simulation/worlds'
SOURCE = WORLDS / 'arena.wbt'
OUTPUT = WORLDS / 'arena_robots.wbt'

PROTO = (
    'https://raw.githubusercontent.com/cyberbotics/webots/R2025a/'
    'projects/robots/kuka/youbot/protos/Youbot.proto'
)

CONTACTS = """
  contactProperties [
    ContactProperties {
      material1 "InteriorWheelMat"
      coulombFriction [ 0 2 0 ]
      frictionRotation -0.785398 0
      bounce 0
      forceDependentSlip [ 10 0 ]
    }
    ContactProperties {
      material1 "ExteriorWheelMat"
      coulombFriction [ 0 2 0 ]
      frictionRotation 0.785398 0
      bounce 0
      forceDependentSlip [ 10 0 ]
    }
  ]
"""


def robot(name, x, y, z, camera=False):
    camera_node = """
    Camera {
      translation 0.24 0 0.19
      rotation 0 1 0 0.65
      name "front_camera"
      width 320
      height 240
      fieldOfView 1.15
    }
""" if camera else ''
    return f"""
DEF {name.upper()} Youbot {{
  translation {x} {y} {z}
  rotation 0 0 1 0
  name "{name}"
  controller "<extern>"
  supervisor FALSE
  synchronization TRUE
  numberOfArms 1
  bodySlot [
    GPS {{ name "base_gps" }}
    InertialUnit {{ name "base_imu" }}
{camera_node}
  ]
}}
"""


def main():
    source = SOURCE.read_text(encoding='utf-8')
    if not source.startswith('#VRML_SIM R2025a utf8'):
        raise ValueError('Expected the F02 Webots R2025a world.')
    if re.search(r'\bDEF\s+ROBOT[12]\b', source):
        raise ValueError('F02 world already has ROBOT1/ROBOT2; inspect before regenerating.')
    if re.search(r'\bcontactProperties\s*\[', source):
        raise ValueError('Existing contactProperties: merge Mecanum settings manually.')
    source = source.replace(
        '#VRML_SIM R2025a utf8',
        f'#VRML_SIM R2025a utf8\n\nEXTERNPROTO "{PROTO}"',
        1,
    )
    source, count = re.subn(
        r'\bWorldInfo\s*\{', 'WorldInfo {' + CONTACTS, source, count=1
    )
    if count != 1:
        raise ValueError('Missing WorldInfo.')
    # The model's base origin is 0.12 m above its supporting surface.
    generated = (
        source.rstrip() + '\n'
        + robot('robot1', -2.5, 0, 0.12, camera=True)
        + robot('robot2', 0, 0, 0.32)
    )
    OUTPUT.write_text(generated, encoding='utf-8')
    print(f'Generated: {OUTPUT}')


if __name__ == '__main__':
    main()
