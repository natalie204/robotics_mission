# F05 — Arm & Gripper Control

F05 uses the existing F03 JointState position command and feedback interfaces,
with no changes to the F04 navigation code. Both bases must be stationary;
stop navigators and raw wheel command publishers. The test lab uses real
ColoredCube physics and leaves the original arena unchanged.

1. Generate a lab: `python3 scripts/f05_make_lab.py`. The two default cube
   centers are provisional and based on the original spawn points and surface
   heights (0 and 0.20 m). Check the actual geometry and use --r1/--r2 X Y Z
   to adjust if needed. The cube dimensions are preserved. Do not edit the
   original arena or resize cubes to claim successful grasping.
2. Build/source as usual and launch `ros2 launch robotics_simulation arm_lab.launch.py`.
3. With the simulation RUNNING, run `python3 scripts/f05_arm.py inventory robot1`
   and similarly for robot2. Require five arm motors with position feedback,
   two finger motors with finite limits. If auto-discovery fails, configure
   with --arm NAME1 ... NAME5 and --fingers NAME1 NAME2.
4. Configure with `python3 scripts/f05_arm.py configure robot1 --open-at max`.
   Confirm the actual initial pose is clear; this records stow. In teach mode,
   test open/close in empty space. If reversed, back up config/f05_robot1.json
   and configure again with --open-at min (or two per-finger directions).
5. `python3 scripts/f05_arm.py teach robot1`: use show, open, close,
   jog arm2 0.1 (example only; actual motor names and direction may differ),
   save POSE and goto POSE. Jog increments max 0.25 rad; prefer 0.05–0.10.
   Run empty with the fingers clear to store closed baseline if both sensors
   exist. Teach pregrasp (above/clear of cube), grasp (fingers around it),
   lift (above surface), and retain stow. Rehearse all transitions slowly
   without the cube in the path. Do not command a collision or force a jam.
6. Align cube in lab, then `python3 scripts/f05_arm.py cycle robot1`.
   If no finger feedback, use --visual-only: joint feedback is still required,
   finger obstruction is not checked. Human confirmations are mandatory.
   Cycle returns the cube to the same pickup location, holds lifted pose for
   5 wall-clock seconds while checking live state, and requires visual
   confirmation of lift/hold/place. Finger displacement is a proxy only.
7. Repeat configuration, teaching and cycle independently for robot2.
   Save profiles under config/ as separate files. Re-teach if fixture or
   robot geometry changes. Do not run navigation concurrently.

Failure halts the sequence without automatic retreat or opening the gripper.
Webots F03 motor targets persist; pause Webots if needed and recover manually.
This is a supervised teach-and-repeat controller, not inverse kinematics or
collision planning. Actual cube aperture, contact and motor feedback need
validation in Webots. If the stock gripper cannot fit the specified cube,
record the mismatch and review gripper geometry before modifying hardware.
