# F10 platform placement

Run from the root of a built, sourced Jazzy workspace with Webots closed.
Use one command per simulation. The runner reuses F09 worlds, cameras, drivers,
case selector and cleanup. Do not start a separate driver or controller.

| Command | Acceptance |
| --- | --- |
| python3 scripts/f10.py plan | Matrix and nominal deck IK from the live URDF, no motion |
| python3 scripts/f10.py routes | Empty scan, four jobs and collision-checked base segments |
| python3 scripts/f10.py first | First requested cube placed, released and observed after stow |
| python3 scripts/f10.py run | Four different IDs placed in matrix order in one simulation |
| python3 scripts/f10.py run --case 1 | Repeat with another matrix |

Robot 1 travels facing south. At each pickup it backs out to y=2.39,
traverses the aisle and approaches y=1.757 from the north, still holding the cube.
The platform is centered at the origin with side 2.4 m and top at 0.20 m.
Slots have x = -0.95, -0.82, -0.69, -0.56 m and y = 1.135 m.
The assignment follows pickup order. These are temporary positions for the
independent F10 lab. Robot 2 remains parked. No final delivery is claimed.
The ROS topic /robot1/f10/status publishes PLACED events with ID, order,
color, destination color and measured world coordinates.

At the dock, F10 uses the measured grasp offset and exported URDF to roll the
wrist as needed, pitch the gripper from vertical to horizontal and lower the
cube with lateral jaws. The path samples arm boxes and projected cube corners.
Static clearance is a model check. It cannot certify friction, dynamic contacts,
camera occlusion or actual grip retention. Observe the first trial.
Release requires three same-ID checks at the slot. Post-release checks require
a level face, 17 mm horizontal and -3 to +4 mm height limits after withdrawal
and stowing, for at least 1.5 s. A failure stops progression. The runner exits
the world after the test. Capture the line F10 FAILURE BEFORE SHUTDOWN and
the preceding poses if a stage fails. No automatic release on a rejected grip.

Use the F09 cleanup command only for an identified closed F09/F10 driver
session if automatic cleanup fails. Driver aborts during shutdown remain
a separate known issue. No changes were made to previous feature code.
