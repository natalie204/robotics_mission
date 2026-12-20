# robotictreehashset

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORLD = ROOT / 'src/robotics_simulation/worlds/arena.wbt'

COLORS = {
    'yellow': '1 1 0',
    'red': '1 0 0',
    'green': '0 1 0',
    'blue': '0 0 1',
}

PICKUP_ORDER = ['yellow', 'green', 'red', 'blue']
TARGET_ORDER = ['blue', 'green', 'yellow', 'red']

parts = ['''#VRML_SIM R2025a utf8

EXTERNPROTO "../protos/ColoredCube.proto"
EXTERNPROTO "../protos/ColorTile.proto"
EXTERNPROTO "../protos/TransferPlatform.proto"

WorldInfo {
  basicTimeStep 32
  coordinateSystem "ENU"
}

Viewpoint {
  orientation 1 0 0 0.35
  position 0 -3.2 10.5
}

Background {
  skyColor [ 0.75 0.80 0.88 ]
}

DirectionalLight {
  direction -0.3 0.2 -1
  intensity 1
  ambientIntensity 0.5
}
''']


def add_static_box(name, position, size, color,
                   collision=True):
    bounding = (
        f'boundingObject Box {{ size {size} }}'
        if collision else ''
    )

    parts.append(f'''
DEF {name.upper()} Solid {{
  translation {position}
  name "{name}"
  children [
    Shape {{
      appearance PBRAppearance {{
        baseColor {color}
        roughness 1
        metalness 0
      }}
      geometry Box {{
        size {size}
      }}
    }}
  ]
  {bounding}
}}
''')


# Floor: top surface at Z = 0.
add_static_box(
    'floor',
    '0 0 -0.05',
    '8 6 0.10',
    '0.82 0.82 0.82',
)

# Four boundary walls.
for name, pos, size in [
    ('wall_left', '-4.05 0 0.15', '0.10 6.2 0.30'),
    ('wall_right', '4.05 0 0.15', '0.10 6.2 0.30'),
    ('wall_top', '0 3.05 0.15', '8 0.10 0.30'),
    ('wall_bottom', '0 -3.05 0.15', '8 0.10 0.30'),
]:
    add_static_box(
        name, pos, size, '0.40 0.43 0.48'
    )

# Center dividing line.
add_static_box(
    'center_line',
    '0 0 0.001',
    '0.025 6 0.002',
    '0.02 0.02 0.02',
    collision=False,
)

# Elevated square platform.
parts.append('''
DEF TRANSFER_PLATFORM TransferPlatform {
  translation 0 0 0.10
  size 2.4 2.4 0.20
}
''')

# Four movable cubes in Section 1.
cube_positions = [
    (-3.0, 1.8),
    (-2.5, 1.8),
    (-2.0, 1.8),
    (-1.5, 1.8),
]

for (color, rgb), (x, y) in zip(
    COLORS.items(), cube_positions
):
    parts.append(f'''
DEF CUBE_{color.upper()} ColoredCube {{
  translation {x} {y} 0.03
  name "cube_{color}"
  color {rgb}
}}
''')

# Eight independent color tiles.
# First row: pickup order.
# Second row: target order.
for index, color in enumerate(
    PICKUP_ORDER + TARGET_ORDER
):
    row, col = divmod(index, 4)
    x = -3.3 + col * 0.38
    y = -1.6 - row * 0.38

    parts.append(f'''
DEF TILE_{index + 1:02d} ColorTile {{
  translation {x:.2f} {y:.2f} 0.001
  name "tile_{index + 1:02d}"
  color {COLORS[color]}
}}
''')

# Four destination zones in Section 2.
target_positions = {
    'yellow': (2.1, 1.8),
    'red': (3.2, 1.8),
    'green': (2.1, -1.8),
    'blue': (3.2, -1.8),
}

for color, (x, y) in target_positions.items():
    add_static_box(
        f'target_{color}',
        f'{x} {y} 0.001',
        '0.80 0.80 0.002',
        COLORS[color],
        collision=False,
    )

WORLD.parent.mkdir(parents=True, exist_ok=True)
WORLD.write_text('\n'.join(parts), encoding='utf-8')

print(f'World generated: {WORLD}')
