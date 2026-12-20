# F03 — Robot Integration

## Model and scope

Two Webots KUKA youBots, initially one arm each. The F02 arena is
preserved; generate arena_robots.wbt with scripts/generate_robot_arena.py.
Robot names are robot1 and robot2, and each has a WebotsController
process with a shared Python plugin. No Supervisor control is used.

Initial base origin positions (ENU): robot1 (-2.5, 0, 0.12);
robot2 (0, 0, 0.32), i.e. 0.12 m above the 0.20 m platform.
These are initial estimates to validate in Webots.

The wheel contact properties follow the documented Mecanum setup.
Model is pinned to Webots R2025a; Webots may download its PROTO/assets.

## Topics

Each robot publishes gps_position (PointStamped; world ENU),
imu_rpy (Vector3Stamped; radians), motor_states (JointState), and
device_inventory (String JSON). Robot1 also publishes camera/image_raw
(Image, bgra8). Timestamps use the ROS wall clock in this smoke test.

Each robot subscribes to wheel_velocity_cmd (Float64MultiArray; four
rad/s values, ordered as wheel_order in device_inventory) and
joint_position_cmd (JointState; named non-wheel motors with bounded
positions in rad or m). Wheels are limited to 2 rad/s and stop if
commands cease for 0.5 simulation seconds. No cmd_vel kinematics yet.

## Build and launch

    python3 scripts/generate_robot_arena.py
    ./scripts/build.sh
    source install/setup.bash
    ros2 launch robotics_simulation robot_integration.launch.py

## Acceptance

1. Both models render, settle on their supporting surfaces and remain
   stable. Confirm platform side >= three times the widest robot.
2. Run scripts/test_robot_integration.py after sourcing the workspace.
3. Inspect device_inventory for every arm/finger motor and its limits.
4. Command each robot independently using slow, short wheel pulses
   (especially robot2 on the platform). Observe the other stays still.
5. Command one small valid arm joint step and one valid finger step for
   each robot. Compare motor_states before and after.
6. View robot1 camera image with rqt_image_view; validate sensor mounting.
7. Measure the actual gripper opening against the 0.06 m cube and
   check ground/platform reach in a manual mechanical fit test.
   Resize cubes or revise the hardware before implementing F05 if needed.

F03 is not a full manipulation or localization implementation.
Full grasp, IK, camera calibration, dual-cube carrier and transfer
will be tested in their own features.
