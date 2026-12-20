# F02 - Environment Design

## Coordinate System

ENU: X and Y are horizontal, Z is vertical.
The center line is located at X = 0.

## Dimensions

- Floor: 8 x 6 m
- Platform: 2.4 x 2.4 m
- Platform height: 0.20 m
- Cube size: 0.06 m
- Cube mass: 0.05 kg
- Color tile: 0.30 x 0.30 m
- Target zone: 0.80 x 0.80 m

## Initial Color Matrix

Pickup: Yellow, Green, Red, Blue
Target: Blue, Green, Yellow, Red

## Planned Robot Positions

Robot 1: (-2.5, 0), on the floor.
Robot 2: (0, 0), on the platform.

## Design Constraints

The platform width must be at least three
times the actual robot width.

Cube dimensions and platform height must be
validated against the selected gripper and arm.

Robot models will be integrated in F03.

## Generate Environment

    python3 scripts/generate_arena.py

## Open Environment

    ./scripts/open_arena.sh

## Automated Tests

    python3 src/robotics_simulation/test/test_environment.py
