# F15 | Cargo tray on both YouBots

The F15 launch has a dedicated world. Two of the four existing F05 cubes start
2 mm above separate trays. Each cube is a free 60 mm Solid. The tray is a
fixed 80 g child of the base with a physical floor and four rails. No runtime
pose writes or Supervisor are used. One cube fits in each tray. A second cube
will require the gripper in a later feature.

The chosen center in base_link is (35, 124, 38) mm. The floor is 8 mm thick.
The 72 mm square opening gives a nominal 6 mm per side. The walls extend
12 mm above the floor. The sensor is a simulated downward recognition camera
mounted to the base. Its readings are relative to the moving robot.

Build robotics_mission and robotics_simulation. Source the workspace, close
any separate simulation, and run from robotics_ws in the following order.

1. python3 src/robotics_mission/test/test_f15.py -v
2. python3 scripts/f15.py static
3. python3 scripts/f15.py drive
4. Optionally repeat drive with --fast.

Both launches check the actual URDF, the numerical IK for the terminal 50 mm
of an open-finger descent, and arm clearance from the tray and the nominal
cube at eleven samples. This is a geometric test. It sends no arm commands
and does not certify the full path from stow, self-collision, or grasping.

The drive test uses each saved F04 matrix, pose feedback, and wheel slew
limits. It drives both robots on separate surfaces around a 280 by 220 mm
rectangle with a 0.21 rad turn and a return to the original heading.
The same cargo ID must stay in view. Measured projection has 1.5 mm contact
tolerance, center height tolerance 4 mm, tilt limit 5 degrees. A missing
sample stream, competing wheel or joint controllers, or unsafe base pose
ends the test. Results are sampled after settling of the simulation at launch.
Pass requires both robots, an additional stationary interval and cleanup.
Keep the F15 FAILURE BEFORE SHUTDOWN line if interrupted.
Use python3 scripts/f15.py cleanup --sid NUMBER only for a closed F15 session
using the SID printed by that launch. The F14 runner remains available.
