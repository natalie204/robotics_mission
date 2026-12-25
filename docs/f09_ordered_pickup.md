# F09 ordered pickup

Start in robotics_ws with a sourced Jazzy workspace. Use one real-time Webots simulation at a time.
The CLI opens the selected world, waits for both drivers, executes one test and closes the launch.
Do not run F04, F05, F06 or F08 clients at the same time. Keep the F04 robot1 calibration measured at heading zero.

| Command | Expected result |
| --- | --- |
| python3 src/robotics_mission/test/test_f09.py | Offline unit tests |
| python3 scripts/f09.py plan | Five stable frames, four ordered cube/zone pairs, no movement |
| python3 scripts/f09.py scan | Empty drive around west end of row and stable ID/color map |
| python3 scripts/f09.py approach | Camera recheck at the first cube and IK feasibility, no lift |
| python3 scripts/f09.py first | One physical 10 cm lift, loaded hold, return and stow |
| python3 scripts/f09.py run | Four distinct verified lifts in requested order |
| python3 scripts/f09.py run --case 1 | Fresh world, different matrix, red first for the original case 1 |

Cases 0 through 5 reuse the F08 test layouts. No case label enters the planner. Six worlds use
F05AutoCube, the unmodified F08 front camera, F05 recognition cameras and an F09 driver.
Identification uses F07 on the RGB pixels inside each recognition box. F05 recognition supplies
the object ID, orientation and position. All cubes have the same recognition marker.
ROS publishes /robot1/f09_cubes, /robot1/color_sequence (once), /robot1/f09/status (events).
The runner calls F08 directly at the starting pose. It does not require an external matrix reader.

Only the calibrated F02 floor and row are supported. The installer checks the layout before
creating the Git branch. Keep the floor clear and do not relocate the cubes outside the strip.
The robot stays facing south with the arm stowed during navigation. F04 calibration, pose and
wheel allocation are reused. The F09 local controller keeps the F04 wall and platform guards,
and uses a 0.395 m row margin for the stowed empty base. F04 keeps its original 0.48 m margin.
This is a static lab route. Supervise the first run and pause Webots if clearance is insufficient.
The measured cube center determines the final station. Three observations confirm color and ID.
F06 supplies visual alignment, adaptive contact, probe lift, slip detection and a five-second hold.
The same ID must rise 88 to 118 mm without lateral drift beyond 25 mm. Each cube goes back to its
source so the four pickups can be validated independently. Only then is the task recorded.
Robot2 stays on the platform. Delivery, handoff and two-cube transport are outside F09.

For a failed test, keep the first BLOCKED message and preceding sensor traces. The runner
shuts the lab down on exit, including failed tests, without attempting a blind gripper release.
If an F09 launch was interrupted, close Webots and use python3 scripts/f09.py cleanup --sid NUMBER
with the SID printed by this runner. Recovery refuses a live camera or active session leader.
