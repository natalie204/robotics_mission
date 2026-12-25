# F11 robot2 platform transfer

Start in a sourced Jazzy robotics_ws. Close other simulations. One command
opens one F11 test world and shuts it down after the test. Robot1 reads the
matrix from the real camera and stays parked. The F11 world starts with the
four physical cubes in F10 order at the F10 deck slots. Each initial world
is generated from the corresponding F09 tiles when installing the lab.
The robot2 controller gets the order from the camera plan within the test
process and independently checks color and ID on /robot2/f11_cubes.
This isolates the transfer. Online handoff and acknowledgments are deferred
to F12. Changing the matrix after installation without matching the deck
fixture should cause a rejection.

| Command | Expected result |
| --- | --- |
| python3 scripts/f11.py calibrate | Only if config/f04_robot2.json is missing. F04 calibration motion at center |
| python3 scripts/f11.py plan | Live robot2 IK and four paths, no wheel or arm commands |
| python3 scripts/f11.py scan | Empty turn and initial inventory of four cubes |
| python3 scripts/f11.py approach | First cube reconfirmed and pickup checked, no closing |
| python3 scripts/f11.py first | One real lift, carry and confirmed same-ID placement |
| python3 scripts/f11.py run | Four transfers and final inventory of all outgoing IDs |
| python3 scripts/f11.py run --case 1 | Repeat with another matrix and matching fixture |

F11 alone uses a dedicated straight corridor on the 2.4 m square deck.
The base starts at the center facing east. It turns north empty, stays
north, retreats to y=0.43 before lateral motion, and never turns loaded.
The base has a 0.34 m modeled radius and 0.02 m extra edge allowance.
The arm reaches to the side for the outermost inlet. The outlets are
x=0.46, 0.58, 0.70, 0.82 with y=1.135 and cube center z=0.23.
These are staging points, not the four final colored zones.
The model is specific to the measured YouBot configuration. Watch the
first Webots test near the edge. Grip, calibration, vision or pose
errors halt the run. Keep the first F11 FAILURE BEFORE SHUTDOWN line.
A TRANSFERRED event is published on /robot2/f11/status only after release,
stow and camera verification. No Supervisor edits or object teleportation.
