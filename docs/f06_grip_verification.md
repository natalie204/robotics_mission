# F06 verified gripper closure

The F06 pick sequence now closes progressively (maximum 1.5 mm target change
per finger per step), logging measured positions, estimated aperture, projected
cube width, cube identity and displacement. It commands a gap about 10 mm
smaller than the projected cube width, not the fully closed empty gap. The
final command is held by the existing F03 driver.

Before LIFT the program requires fresh camera/joint feedback, both fingers
measured at least 1 mm back from their commanded closing positions, estimated
aperture within 6 mm of the projected cube width, same cube ID near the contact
pads (<=12 mm shift and within lateral gates), stable arm posture and contact
observations for 0.8 s. These are geometric/contact proxies, not direct force
measurements; the original camera/world-height test after LIFT is mandatory
proof of physical lifting. On failure it stops without automatically opening
or moving the base.

Reset the lab to the initial state before running again. Do not retry with a
loaded or lowered arm. No additional launch is needed. If the camera is
occluded or the cube moves, the test may block conservatively. Do not relax
thresholds without reviewing the log.
