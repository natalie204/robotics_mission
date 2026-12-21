# F04 - Localization and Navigation

Run from the root of ~/robotics_ws with the Jazzy and workspace environments sourced.
Requires the completed F03 world and driver, Python NumPy, and real-time Webots mode.
No edits are made to F03 world, driver, URDF or launch.

## Start

    ./scripts/build.sh
    source install/setup.bash
    python3 src/robotics_control/test/test_f04_math.py
    ros2 launch robotics_simulation robot_integration.launch.py

While Webots is running, calibrate each robot from its original spawn (arms stowed).
Stop the navigator and all other raw wheel publishers first.

    python3 scripts/f04_nav.py calibrate robot1
    python3 scripts/f04_nav.py calibrate robot2

The calibration measures 16 signed wheel pulses at two orientations and fits
a 3x4 wheel-to-body matrix. It validates rank and the IMU yaw sign; the offset
is anchored at spawn rotation zero. The effective response includes real-time
simulation speed and friction, so recalibrate when those or the model change.
The files config/f04_robot1.json and config/f04_robot2.json are measurements,
not defaults. Monitor both robots during calibration and stop if unstable.

Start both navigation ROS nodes in a second terminal:

    python3 scripts/f04_nav.py navigate both

Run the goal client in another terminal:

    python3 scripts/f04_nav.py goal robot1 -2.5 -0.5 0
    python3 scripts/f04_nav.py goal robot2 0.3 0.2 0.3

Goals are world XY in meters, angle in radians from +X, counterclockwise.
The goal client waits for the matching status and checks arrival tolerance.

## ROS interfaces (each namespaced by robot name)

- pose: geometry_msgs/PoseStamped, world-frame localized x/y and yaw quaternion.
- goal_pose: geometry_msgs/PoseStamped, world frame with planar unit quaternion.
- cmd_vel: geometry_msgs/Twist, body-frame vx, vy in m/s and wz in rad/s.
- nav_status: std_msgs/String, JSON state, reason, goal ID, pose, active goal.
- nav_cancel: std_msgs/Empty, stops active navigation.
- wheel_velocity_cmd: F03 raw motor interface, exclusive to navigator during F04.

## Limits

Navigation uses GPS/IMU directly, not SLAM or sensor fusion. It avoids static
inflated rectangles in the known F02 world. R1 center is limited to ±3.5 m X
and ±2.5 m Y, avoiding platform ±1.68 m and initial cube-row exclusion.
R2 center is limited to ±0.65 m on both axes. Goal tolerance 0.03 m, yaw
0.06 rad; both held for 0.5 seconds. Stops on stale sensors, unsafe prediction,
bad goal, tilt, bad elevation, competing publishers or command expiry.
These are conservative software guards, not guarantees against all collisions:
the raw F03 wheel interface can bypass them, and arm overhang, relocated cubes,
and dynamic obstacles are not modeled. Keep arms stowed. Physical grasp interlock
for crossing the center line will be added with the manipulation mission.
Adjust known geometry if it differs from the original F02 specification.

## Acceptance

Reset the F03 simulation to the starting poses after calibration, then restart
navigation. From a separate sourced terminal, run:

    python3 scripts/f04_nav.py test

Checks 5 R1 goals including a direct cross-arena request around the platform,
3 R2 goals, rejection of a goal outside R2's permitted zone and rejection of
R1's goal on the platform. Observe actual paths and no collisions.
Separately verify cmd_vel forward, strafe and rotate, cancel, expiry after
stopping commands, and a safe stop if simulation telemetry ceases.
The offline tests use an ideal plant, not Webots physics.
