# F06 — Mobile manipulation integration

Requires successful F04 calibration of each robot and successful geometry-corrected
F05 physical pick/lift/place. Reuses `f05_auto_lab.wbt`, F04 Navigator,
F05 URDF/recognition, IK/geometry and driver topics. No separate Navigator or
arm CLI should run concurrently. Reset lab before the initial test; arm joints
must be upright (the zero starting position), not in the last F05 pose.

Launch:

    ros2 launch robotics_simulation f05_auto.launch.py

From a second sourced terminal at workspace root:

    python3 scripts/f06_mobile.py inspect robot1
    python3 scripts/f06_mobile.py approach robot1 --stage 0.20
    # reset lab for cycle
    python3 scripts/f06_mobile.py cycle robot1 --stage 0.20 --drop -2.08 -0.30

Test robot2 on its platform after reset:

    python3 scripts/f06_mobile.py inspect robot2
    python3 scripts/f06_mobile.py approach robot2 --stage 0.15
    # reset lab
    python3 scripts/f06_mobile.py cycle robot2 --stage 0.15 --drop 0.42 -0.25

The drop is WORLD XY in meters, at the same surface height as the source cube.
Examples assume original F05 lab spawn/cube locations. The program does not
read cube positions from the world file. The optional stage detour exercises
base motion before reacquisition. The nominal pickup offset is 0.42 m in front
of the base; feasibility must be checked by actual F05 IK at arrival.

F06 moves at fixed heading and only on short direct F04-safe segments.
No center crossing, no platform exchange, no colored-zone mission. Cargo
envelope is estimated from exported collision shapes; limit 0.48 m. Wheel
commands are scaled to 45% of F04 during carrying. While navigating, monitor
measured arm joints, finger aperture, same cube ID/relative center and sensor
freshness. Stop on failure; no automatic release. While manipulating, the
navigator is destroyed so no wheel publisher conflicts with F05.
The final placement point is recalculated from measured base and held-cube
pose. Verify cube in world frame before release and again after retreat.

This is a supervised simulator laboratory integration, not full collision
avoidance or production-grade mobile manipulation. F04 limits are static;
intermediate arm movement, momentum, contacts and hidden obstacles still need
observation. Keep test lanes and drop point clear, avoid the other robot.
Camera occlusion can cause a conservative stop. Do not retry from a loaded
or non-initial arm state; pause, inspect, return the cube safely, then reset.
