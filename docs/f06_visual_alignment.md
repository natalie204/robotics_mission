# F06 — Visual alignment, verified grasp and measured lift

Prerequisites: merged F05 geometry fix, F06 setup and F06 verified grip fix.
This patch changes only F06. F04 navigation, F05 model, cameras and ROS messages
are reused unchanged. The source checks refuse unknown controller versions.

The December 24 log reported open aperture 71.000 mm, projected cube width
73.723 mm and centering budget -2.361 mm after descent. This is a geometric
impossibility along the original tool separation direction, not a sensor
motor-position timeout. Camera pose changed during the descent; the log
alone cannot distinguish physical collision from recognition artifact.

## Sequence
1. Keep the known F05 initial hover/approach.
2. Wait for fresh paired joint and same-ID recognition measurements and a
   stable cube face on the original support. Use F04 GPS/IMU to detect actual
   world displacement, rather than confusing base pitch with cube motion.
3. Compute projected cube width for horizontal face-aligned jaw directions.
   Rank feasible directions by unused side on retry, width and wrist motion.
   Solve IK with the existing URDF model; wrist-specific seeds avoid an
   alternative-axis joint-limit local minimum.
4. Recenter/rotate while at hover, use a geometric raised grasp with 8 mm
   modeled proximal clearance, and descend in steps of at most 8 mm.
   Check interpolated model collision geometry and support clearance; read
   new joints and recognition before and after each step.
5. On displacement greater than 2.5 mm or symmetry-aware turn greater than 4
   degrees, or a retryable alignment/path error, retreat vertically with open
   fingers if the modeled path permits, wait until cube settles, and replan.
   No sideways movement between inserted fingertips. Maximum three attempts.
   Loss of feedback, unsafe retreat or unstable tilted cube stops the cycle.
6. Final measured TCP/cube alignment plus original F05 geometric validation;
   construct a new lift path from the corrected measured joints.
7. Only then call the verified incremental closing controller. The live guard
   rechecks geometry immediately before closing and monitors motion during
   closure. Require both fingers to be obstructed, matching estimated aperture
   and stable same-ID cube for at least 0.8 seconds. Recheck before lifting.
   No automatic release on failure after closing.
8. First lift step is the measured probe (about 20 mm for the default 100 mm
   lift); compare cube world rise to TCP rise and same-ID cube/TCP relation.
   Verify each next lift step and require final full rise, then use the existing
   F06 stationary hold, transport and placement logic.

Thresholds are conservative lab parameters, not hardware safety guarantees.
The support/collision checks are approximate exported URDF geometry, not Webots
contact simulation or global collision avoidance. Grip evidence is derived
from position measurements and camera observations, not force sensing. The
new logic is stepwise visual feedback, not a continuous velocity servo.
The current camera fusion does not guarantee visibility during occlusion.
If the cube does not settle on a face or no checked retreat exists, reset the
lab instead of forcing a grasp.

## Install/test

    python3 /mnt/c/Users/Natalie/Downloads/f06_visual_alignment_fix.py
    source /opt/ros/jazzy/setup.bash
    ./scripts/build.sh
    source install/setup.bash
    python3 src/robotics_control/test/test_f06_alignment.py
    python3 src/robotics_control/test/test_f06_grip.py

Reset Webots and launch the same F05 automatic lab in one terminal:

    ros2 launch robotics_simulation f05_auto.launch.py

In the second sourced terminal at workspace root:

    python3 scripts/f06_mobile.py cycle robot1 --stage 0.20 --drop -2.08 -0.30

Expected order: ALIGN ATTEMPT, ALIGN SELECT AXIS, ALIGN DESCEND MEASURED,
LIVE GRASP GEOMETRY VERIFIED, ALIGN VERIFIED BEFORE CLOSE,
GRIP BEFORE CLOSE, GRASP VERIFIED BEFORE LIFT, GRIP PRE-LIFT RECHECK,
PROBE LIFT VERIFIED, PICK VERIFIED, then existing transport/placement.

On failure retain the complete log and inspect the scene. The controller does
not automatically release a possibly held cube.
