# F05 v2 — automatic sensor-driven pick and place

No taught joint angles or manually saved poses are used. F03/F04 and the old
F05 world/controller are unchanged. The new launch extends the existing
driver, exports the simulator's robot URDF and adds two simulated recognition
cameras to each robot. It tags an isolated clone of the cube PROTO for
camera recognition but retains physical size, appearance and physics.
Webots Recognition is simulated ground-truth smart-camera data, not a
real-image-trained object detector. It reports camera-relative object centers
and object orientation; object coordinates are not read from the world file.

## Run

Install the Python dependencies via Ubuntu packages:
    sudo apt install python3-numpy python3-scipy

From the workspace (run the old lab generator first if arm_lab.wbt is missing):
    python3 scripts/f05_make_auto_lab.py
    ./scripts/build.sh
    source install/setup.bash
    ros2 launch robotics_simulation f05_auto.launch.py

Stop F04 navigation and all other wheel or joint publishers. Keep simulation
running (not paused). In a second sourced terminal:
    python3 scripts/f05_auto.py inspect robot1 --export /tmp/robot1_f05.urdf
    python3 scripts/f05_auto.py plan robot1
    python3 scripts/f05_auto.py cycle robot1

The no-placement default picks, lifts, holds and returns the same cube to
its original center. A different destination is specified with
    python3 scripts/f05_auto.py plan robot1 --place 0.42 0.12
    python3 scripts/f05_auto.py cycle robot1 --place 0.42 0.12
Coordinates X/Y are relative to the robot base in meters, and the placement is
on the same flat supporting surface as the source cube. Choose a clear point
within reach. No assumption is made that this arbitrary example is reachable.
Cycle recomputes the plan using current recognition data. --cube-id selects a
visible object; without it the closest visible cube in front is used.
--size defaults to 0.06 m (check against the actual unchanged cube dimensions).
--lift defaults to 0.10 m. Repeat for robot2 in its own local frame.

## Acceptance and limitations

* inspect: five arm + two finger motors with position feedback; actual model
  chain, inferred TCP and aperture, and visible cube center(s).
* plan: bounded numerical IK for top-down grasp with cube-face alignment;
  Cartesian waypoints and floor clearance checks for selected finger pads.
  No motor commands during plan.
* cycle: open, approach, descend, close, validate measured gap, lift, confirm
  same cube ID displaced vertically, hold five wall-clock seconds while
  checking vision and finger gap, move above destination, lower, release,
  retreat and confirm same object stable near the destination.
  Stops without automatic release on failures.
* No hardcoded model-specific joint lengths or target angles; TCP is inferred
  approximately from exported finger bounding boxes. If Webots omits the
  fingertip collision boxes, the URDF joint names differ, the model's sensor
  fields are missing, or the real aperture is too small, inspect/plan blocks
  and reports the reason. Export /tmp/robot1_f05.urdf and provide the output
  for model-specific adaptation. Never resize the required cube to pass.
* Virtual body cameras use defined extrinsics; their transforms must be
  checked against actual model in Webots. Occlusion can prevent confirming
  a successful grip; no pass is reported if verification is unavailable.
* This is supervised simulation testing with an automatic cycle, NOT complete
  collision planning or a general robot-safe manipulation stack. It checks
  joint limits, continuity, pad-floor clearance and visible target occupancy,
  not all link/self collisions or hidden obstacles. Keep lab clear and watch
  the first cycle; pause if anything collides. It has not been validated in
  the user's Windows/WSL Webots installation.
