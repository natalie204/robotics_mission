# F16 | Automatic tray loading and unloading

Run from the root of robotics_ws after building robotics_mission and
robotics_simulation and sourcing install/setup.bash. Stop other launches.
F15 remains available in its own world. The new fixtures use the same tray,
free F05 cubes, synchronized robot-relative recognition cameras and the
previously saved wheel and yaw calibrations. Both bases stay stationary.

Run python3 scripts/f16.py MODE ROBOT with robot1 or robot2. Modes are:

* plan — load-world camera scan and sampled full loading IK path. No motor targets.
* load — pick one cube at the front support and stow it in the tray.
* unload — separate preloaded world, pick from the tray and set down in front.
* cycle — load, release, stow, reacquire the same ID and unload it to the
  original measured world point in a single launch.

For each run, only the selected arm moves. Start at normal speed and optionally
repeat with --fast. Confirm PASS F16 for the requested mode and robot plus
F16 CLEANUP VERIFIED. Check the first F16 FAILURE BEFORE SHUTDOWN on failure.
Do not start a competing controller. Use cleanup --sid NUMBER for a closed F16
session only. On failure the program sends no recovery release.

The solver uses a positive X face normal and a curved wrist path. It checks
sampled arm and payload clearance against floor, base, rear plate, wheel
envelopes and physical pocket. It does not certify continuous self-collision
or arbitrary workspaces. Joint feedback, independent tray checks with the
arm stowed, F06 contact and lift probes, and F11 grip checks gate progress.
This stage tests one free cube per selected arm. Matrix ordering and mobile
transport with a second cube belong to later features.
