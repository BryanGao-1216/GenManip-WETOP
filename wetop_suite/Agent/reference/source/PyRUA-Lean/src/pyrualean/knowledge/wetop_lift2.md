# Operating the WET-OP Lift2/R5a

The worker supplies the task instruction at reset. Read robo.task and robo.state(). The observation reports measured joint angles in radians and a wrist pose and two finger sliders per arm. Positions are metres from the midpoint of the shoulder mounts. Positive x points forward, positive y to the robot’s left and positive z up. Wrist quaternions use wxyz order. The nominal finger-pad midpoint is 0.158 m along local wrist x. Each slider moves from 0 m closed to 0.044 m open.

Use overlook, top, left and right for the four RGB views. The last two are wrist cameras on the online worker. Request fresh frames after motion. Tool pixel coordinates are native [row, column]. Segmentation boxes use [xmin, ymin, xmax, ymax]. A text match can select another instance. Check the mask in another view or select an instance with a pixel. Metric localization requires a matching camera profile. Read camera_meta() for the active capability. Tabletop silhouette estimates can fail under occlusion or once an object is lifted.

move_to(xyz, arm=...) targets the finger-pad midpoint. xyz is absolute in the shared frame. Optional pitch, yaw and roll are degrees. Omitted angles preserve the current orientation. Inspect the approach of both fingers and choose intermediate positions in free space. IK checks reachability. The motion controller checks the finger sweep against the other hand, the calibrated tabletop and visible objects held by the other hand. set_gripper() reports measured opening. Object motion during a small, reversible displacement gives evidence of contact. After a motion inspect the new tick, wrist poses and RGBs. home() moves the selected arm to its observed reset joint angles.

The platform scores the final episode. A model finish is its own assessment. Operations return dictionaries. Use state()["wrists"]["left"] or state()["wrists"]["right"] for the individual hands. Only the active frame is readable through the live robot interface.

With the policy enabled, propose_pi05(instruction) produces a candidate and a preview of 50 native joint targets. execute_prefix(candidate, count) advances 1–50 targets. Any new proposal replaces the old one. Executing or moving a hand invalidates the previous proposal. Check the measured state before choosing the next action.

The WET-OP planner offers use_skill for the current task rubric or body guidance, and describe_tools for optional methods. The full adapter reference is available with pyrualean api --robot wetop_lift2.
