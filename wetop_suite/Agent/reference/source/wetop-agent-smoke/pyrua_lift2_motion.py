"""Cartesian tools for the Lift2 using its R5a URDF and the worker's joint readback."""

from pathlib import Path
import warnings
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from online_pour_policy import BASE, SLIDER
from probe import ARMS, FINGERS, PARTITION, hold_action
from pyrua_lift2_collision import MotionClearance, WAYPOINT_ANGLE, WAYPOINT_DISTANCE, loaded_jaw, path_review, single_view_warning


URDF = Path(__file__).resolve().parents[1] / "GenManip/saved/assets/miscs/curobo/R5a/R5a.urdf"
TIP = np.array([0.158, 0.0, 0.0])
POS_TOL = 0.008
ANGLE_TOL = np.deg2rad(5)


class Lift2Motion:
    def __init__(self, backend, urdf=URDF, *, grasp_guard=True):
        self.backend = backend
        self.tilt_servo = self.visual_servo = None
        self.relative_pour = None
        self.compact_transit = False
        self.clearance = MotionClearance(self)
        self.grasps = None
        if backend.sight is not None and not getattr(backend.sight, "locate_only", False):
            from pyrua_lift2_pour import TiltServo
            from pyrua_lift2_servo import VisualServo

            self.tilt_servo = TiltServo(self)
            self.visual_servo = VisualServo(self)
            if grasp_guard:
                from pyrua_grasp_guard import GraspGuard
                self.grasps = GraspGuard(backend)
        self.start = backend.frame.joints.copy() if backend.frame.tick == 0 else None
        self.finger_targets = backend.frame.fingers.copy()
        self.chain = []
        limits = []
        robot = ET.parse(urdf).getroot()
        for i in range(1, 7):
            joint = robot.find(f"joint[@name='joint{i}']")
            origin, limit = joint.find("origin"), joint.find("limit")
            xyz = np.fromstring(origin.attrib["xyz"], sep=" ")
            rot = Rotation.from_euler("xyz", np.fromstring(origin.attrib["rpy"], sep=" "))
            axis = np.fromstring(joint.find("axis").attrib["xyz"], sep=" ")
            self.chain.append((xyz, rot, axis))
            limits.append([float(limit.attrib[key]) for key in ("lower", "upper")])
        self.limits = np.array(limits).T
        self.check_kinematics()

    def forward(self, joints, arm):
        pos, rot = BASE[arm].copy(), Rotation.identity()
        for angle, (xyz, origin, axis) in zip(joints, self.chain, strict=True):
            pos += rot.apply(xyz)
            rot = rot * origin * Rotation.from_rotvec(axis * angle)
        return pos + rot.apply(TIP), rot

    def check_kinematics(self):
        frame = self.backend.frame
        for joints, arm in zip(frame.joints.reshape(2, 6), ARMS, strict=True):
            tip, rot = self.forward(joints, arm)
            obs = frame.wrists[arm]
            measured_rot = Rotation.from_quat(obs["quaternion_wxyz"], scalar_first=True)
            if (
                np.linalg.norm(tip - obs["tip_midpoint_nominal"]) > 0.002
                or (rot.inv() * measured_rot).magnitude() > 0.01
            ):
                raise ValueError(f"{arm} wrist readback disagrees with the configured R5a URDF")

    def joint_command(self):
        frame = self.backend.frame
        cmd = np.empty(16)
        for i, targets in enumerate(frame.joints.reshape(2, 6)):
            cmd[PARTITION[i]] = targets
            cmd[FINGERS[i]] = self.finger_targets[2 * i : 2 * i + 2]
        return cmd

    def joint_packet(self, target):
        frame = self.backend.frame
        start = self.joint_command()
        # Keep the commanded squeeze on fingers that were already loaded.
        for i in range(2):
            if not np.array_equal(target[FINGERS[i]], self.finger_targets[2 * i : 2 * i + 2]):
                start[FINGERS[i]] = frame.fingers[2 * i : 2 * i + 2]
        distance = np.abs(target - start)
        speed = np.array(([0.035] * 6 + [0.0025] * 2) * 2)
        ramp = max(1, int(np.ceil(np.max(distance / speed))))
        return [
            hold_action(start + (target - start) * min(1.0, (i + 1) / ramp)) for i in range(ramp + 10)
        ]

    def _transit_tail(self, target, mode):
        """Number of repeated motor targets to defer until a measured-position check."""
        if not self.compact_transit or mode not in ("move_to", "pour_relative"):
            return 0
        phase = getattr(self.relative_pour, "phase", None)
        if phase in ("pouring", "recovering"):
            return 0
        held = []
        for i, arm in enumerate(ARMS):
            fingers = self.finger_targets[2*i:2*i+2]
            if not np.array_equal(target[FINGERS[i]], fingers):
                return 0
            held.append(loaded_jaw(self.backend.frame.wrists[arm]["sliders_m"], fingers))
        placing = phase in ("recovered", "complete")
        if not (all(held) or (placing and any(held))):
            return 0
        joints = self.backend.frame.joints.reshape(2, 6)
        if max(np.max(np.abs(target[part] - joints[i])) for i, part in enumerate(PARTITION)) < .009:
            return 0
        return 6 if placing else 8

    def send(self, target, mode, review=None):
        commands = self.joint_packet(target)
        tail = self._transit_tail(target, mode)
        first = len(commands) - tail
        def send_packet(packet, review):
            if review is None:
                return self.backend.guarded_advance(packet, mode)
            return self.backend.guarded_advance(packet, mode, review=review)

        result = send_packet(commands[:first], review)
        if (tail and result["executed"] == first and result.get("measured") is not None
                and not any(result.get(k) for k in ("episode_ended", "grasp_invalidated", "collision", "reason"))):
            joints = self.backend.frame.joints.reshape(2, 6)
            if any(np.max(np.abs(joints[i] - target[part])) > .012 for i, part in enumerate(PARTITION)):
                result = send_packet(commands[first:], result.get("path_review", review))
                result["executed"] += first
        if result["executed"]:
            last = commands[result["executed"] - 1]["action"]
            self.finger_targets = np.r_[last[FINGERS[0]], last[FINGERS[1]]]
        return result

    def inverse(self, tip, rot, arm, seed):
        def error(joints):
            p, r = self.forward(joints, arm)
            return np.r_[p - tip, 0.12 * (rot.inv() * r).as_rotvec()]

        guess = np.clip(seed, *self.limits)
        answer = least_squares(
            error, guess, bounds=tuple(self.limits), max_nfev=90, ftol=1e-10, xtol=1e-10, gtol=1e-10
        )
        residual = error(answer.x)
        if np.linalg.norm(residual[:3]) <= 0.0025 and np.linalg.norm(residual[3:]) <= 0.12 * np.deg2rad(
            2
        ):
            return answer.x
        return None

    def approach_grasp(self, description, xyz, arm="right", pitch=None, yaw=None, roll=None, template=None):
        if self.grasps is None:
            raise ValueError("approach_grasp is unavailable in this run")
        if not isinstance(description, str) or not 0 < len(description.strip()) <= 160:
            raise ValueError("Name the visible grasp target or part")
        if template is not None and (not isinstance(template, str) or not 0 < len(template) <= 160):
            raise ValueError("Supply a static CAD template ID or omit template")
        return self.move_to(
            xyz, arm, -1, pitch, yaw, roll, "auto", grasp=description.strip(), template=template
        )

    def move_to(
        self,
        xyz,
        arm="right",
        gripper=0,
        pitch=None,
        yaw=None,
        roll=None,
        path="auto",
        *,
        grasp=None,
        template=None,
    ):
        if arm not in ARMS:
            raise ValueError("Choose left or right arm")
        xyz = np.asarray(xyz, dtype=float)
        paths = ("auto", "line", "contact") if self.grasps else ("auto", "line")
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or path not in paths:
            raise ValueError(f"Supply a finite TCP xyz in metres and a path from {paths}")
        if type(gripper) is not int or gripper not in (-1, 0, 1):
            raise ValueError("gripper must be OPEN=-1, KEEP=0 or CLOSE=1")
        pose = self.backend.frame.wrists[arm]
        current = Rotation.from_quat(pose["quaternion_wxyz"], scalar_first=True)
        target = current
        if any(v is not None for v in (pitch, yaw, roll)):
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Gimbal lock detected.*", category=UserWarning)
                angles = current.as_euler("ZYX", degrees=True)
            angles = [old if new is None else float(new) for old, new in zip(angles, (yaw, pitch, roll))]
            if not np.isfinite(angles).all():
                raise ValueError("Angles must be finite degrees")
            target = Rotation.from_euler("ZYX", angles, degrees=True)
        pending = self.grasps.active(arm) if self.grasps else None
        if grasp:
            return self.guarded_approach(arm, xyz, target, path, grasp, template)
        if pending and gripper == 1:
            if np.linalg.norm(xyz - pose["tip_midpoint_nominal"]) > 0.002 or (
                target * current.inv()
            ).magnitude() > np.deg2rad(1):
                return self.grasps.stop(arm, "close_at_stationary_grasp_pose")
            return self.set_gripper(arm, 1)
        if pending:
            pending.ready = False
            pending.reason = "grasp_pose_changed"
        result = self.move_pose(xyz, arm, gripper, target, "move_to")
        if (
            path == "auto"
            and gripper == 0
            and pending is None
            and not single_view_warning(result)
            and not result.get("path_review")
            and result.get("reason") == "swept_path_conflict"
            and result.get("executed") == 0
        ):
            via = self.clearance.raised_crossing(arm, xyz, target, result)
            if via:
                other = ARMS[1 - ARMS.index(arm)]
                with self.clearance.watch_stationary_load(other) as watch:
                    raised = self.move_pose(via[-1], arm, 0, current, "move_to", via=via)
                frame = self.backend.frame
                measured = frame.tick == self.backend.tick and raised.get("reason") != "no_final_readback"
                actual = frame.wrists[arm]["tip_midpoint_nominal"] if measured else None
                error = float(np.linalg.norm(xyz - actual)) if measured else None
                horizontal_error = float(np.linalg.norm(xyz[:2] - actual[:2])) if measured else None
                extra_height = float(actual[2] - xyz[2]) if measured else None
                reached = bool(raised.get("reached") and measured and error <= POS_TOL)
                result = dict(raised, reached=reached, reached_xy=bool(measured and horizontal_error <= POS_TOL),
                              target_xyz=xyz.tolist(), position_error_m=error,
                              clearance_path=dict(waypoints_xyz=[p.tolist() for p in via],
                                                  obstacle=result["collision"], actual_xyz=actual,
                                                  horizontal_error_m=horizontal_error,
                                                  height_above_requested_m=extra_height,
                                                  occluded_ticks=watch.occluded_ticks))
                if raised.get("reached") and measured and not reached:
                    result.update(reason="at_clearance_height",
                                  next_action="The requested XY was reached at the reported height. Inspect the views "
                                              "and continue from this pose, or request a separate descent if needed.")
        if self.grasps and pending and result["reached"]:
            old_distance = np.linalg.norm(pose["tip_midpoint_nominal"] - pending.goal)
            if np.linalg.norm(xyz - pending.goal) > max(2 * SLIDER, old_distance):
                self.grasps.pending.pop(arm, None)
        return result

    def guarded_approach(self, arm, xyz, target, path, description, template):
        from pyrua_grasp_guard import plan_approach

        attempt = self.grasps.begin(arm, description, xyz, template)
        if attempt.shape is None:
            return self.grasps.stop(arm, "need_fresh_target_geometry")
        if attempt.shape.distance(xyz) > attempt.shape.error:
            return self.grasps.stop(arm, "grasp_point_outside_target")
        wrist = self.backend.frame.wrists[arm]
        points, report = plan_approach(attempt.shape, wrist, xyz, target, self.backend.sight.rig.table_z)
        if not points or (path == "line" and len(points) > 1):
            return self.grasps.stop(arm, report.get("reason", "use_pregrasp"), grasp_path=report)
        result = self.move_pose(xyz, arm, -1, target, "move_to", via=points, attempt=attempt)
        attempt.ready = result["reached"]
        attempt.reason = result["reason"]
        return {**result, "grasp_path": report}

    def align_openings(self, max_steps=12, toward_xy=None):
        return self.visual_servo.align(max_steps, toward_xy)

    def reobserve_part(self, **args):
        from pyrua_lift2_active_view import reobserve_part
        return reobserve_part(self, **args)

    def align_two_view(self, **args):
        from pyrua_lift2_active_view import align_two_view
        return align_two_view(self, **args)

    def place_stable(self, arm, opening=1., max_steps=18):
        return self.visual_servo.place(arm, opening, max_steps)

    def tilt_step(self, delta_deg=3., toward_xy=None, clearance_m=None):
        return self.tilt_servo.step(delta_deg, toward_xy, clearance_m)

    def pour_relative(self, **args):
        if self.relative_pour is None:
            from pyrua_relative_pour import RelativePour
            self.relative_pour = RelativePour(self)
        return self.relative_pour.call(**args)

    def move_pose(self, xyz, arm, gripper, target, mode, *, via=None, attempt=None):
        i = ARMS.index(arm)
        self.check_kinematics()
        pose = self.backend.frame.wrists[arm]
        origin = np.asarray(pose["tip_midpoint_nominal"])
        current = Rotation.from_quat(pose["quaternion_wxyz"], scalar_first=True)
        data = self.backend.sight
        if data is not None and data.rig is not None and xyz[2] < data.rig.table_z:
            raise ValueError("Requested TCP lies below the calibrated table plane")
        direct = mode in ("move_to", "pour_relative") and via is None and attempt is None
        screen_options = {"request_review": True} if direct else {}
        conflict = self.clearance.cartesian(
            arm, via if via is not None else (xyz,), target, gripper, **screen_options
        )
        review = (
            path_review(conflict, self.backend.tick) if direct and single_view_warning(conflict) else None
        )
        if conflict and review is None:
            return {**conflict, "tick": self.backend.tick, "executed": 0, "arm": arm}
        distance = np.linalg.norm(xyz - origin)
        if distance > 2 * sum(np.linalg.norm(offset) for offset, _, _ in self.chain) + 2 * np.linalg.norm(
            TIP
        ):
            return {"reached": False, "reason": "outside_arm_reach", "tick": self.backend.tick}
        # Solve the whole path before any command, including the intermediate wrist poses.
        seed = self.backend.frame.joints.reshape(2, 6)[i]
        path_joints = []
        for end in via if via is not None else (xyz,):
            turn = (target * current.inv()).as_rotvec()
            distance = np.linalg.norm(end - origin)
            steps = max(1, int(np.ceil(max(distance / WAYPOINT_DISTANCE, np.linalg.norm(turn) / WAYPOINT_ANGLE))))
            for n in range(steps):
                dest = origin + (end - origin) * (n + 1) / steps
                near = attempt is not None and attempt.shape.distance(dest) < SLIDER
                count = max(1, int(np.ceil(distance / steps / 0.005))) if near else 1
                for j in range(1, count + 1):
                    f = (n + j / count) / steps
                    p = origin + (end - origin) * f
                    r = Rotation.from_rotvec(turn * f) * current
                    q = self.inverse(p, r, arm, seed)
                    if q is None:
                        return {
                            "reached": False,
                            "reason": "no_continuous_ik",
                            "waypoint": len(path_joints) + 1,
                            "tick": self.backend.tick,
                            "executed": 0,
                        }
                    path_joints.append((p, r, q, near))
                    seed = q
            origin, current = end, target
        start_tick = self.backend.tick
        if attempt and min(pose["sliders_m"]) < SLIDER - 0.001:
            opened = self._set_gripper(arm, -1)
            if not opened["reached"] or opened.get("episode_ended"):
                return {**opened, "reached": False, "reason": "could_not_open_for_approach"}
        if gripper and data.rims is not None:
            self.backend.sight.rims.command_gripper(
                start_tick, arm, self.backend.frame.wrists[arm], SLIDER if gripper == -1 else 0.0
            )
        for p, r, q, near in path_joints:
            if self.backend.tick != start_tick:
                conflict = self.clearance.cartesian(arm, (p,), r, gripper, **screen_options)
                if direct and single_view_warning(conflict):
                    if review is None:
                        review = path_review(conflict, self.backend.tick)
                elif conflict:
                    return {
                        **conflict,
                        "tick": self.backend.tick,
                        "executed": self.backend.tick - start_tick,
                        "arm": arm,
                    }
            if near:
                check = self.grasps.review(arm, closing=False, next_pose=(p, r))
                if check:
                    return {**check, "executed": self.backend.tick - start_tick}
            command = self.joint_command()
            command[PARTITION[i]] = q
            if gripper:
                command[FINGERS[i]] = SLIDER if gripper == -1 else 0.0
            ack = self.send(command, mode, review) if review is not None else self.send(command, mode)
            review = ack.get("path_review", review)
            if ack.get("collision") or ack.get("reason") == "reobserve_held_payload":
                actual = self.backend.frame.wrists[arm]
                remaining = xyz - np.asarray(actual["tip_midpoint_nominal"])
                angle = (
                    target.inv() * Rotation.from_quat(actual["quaternion_wxyz"], scalar_first=True)
                ).magnitude()
                return {
                    **ack,
                    "executed": self.backend.tick - start_tick,
                    "arm": arm,
                    "reached": False,
                    "target_xyz": xyz.tolist(),
                    "remaining_xyz_m": remaining.tolist(),
                    "measured_wrist": actual,
                    "position_error_m": float(np.linalg.norm(remaining)),
                    "angle_error_deg": float(np.degrees(angle)),
                }
            if ack.get("grasp_invalidated"):
                return {
                    **ack,
                    "executed": self.backend.tick - start_tick,
                    "arm": arm,
                    "reached": False,
                    "reason": "relocalize_after_grasp_change",
                }
            if ack["measured"] is None:
                return {**ack, "reached": False, "reason": "no_final_readback"}
            pose = self.backend.frame.wrists[arm]
            err = float(np.linalg.norm(p - pose["tip_midpoint_nominal"]))
            angle = (r.inv() * Rotation.from_quat(pose["quaternion_wxyz"], scalar_first=True)).magnitude()
            if err > POS_TOL or angle > ANGLE_TOL or ack["episode_ended"]:
                break
        end_err = float(np.linalg.norm(xyz - pose["tip_midpoint_nominal"]))
        end_angle = (
            target.inv() * Rotation.from_quat(pose["quaternion_wxyz"], scalar_first=True)
        ).magnitude()
        reached = bool(end_err <= POS_TOL and end_angle <= ANGLE_TOL and not ack["episode_ended"])
        return {
            "reached": reached,
            "reason": "reached" if reached else "tracking_or_episode_limit",
            "tick": self.backend.tick,
            "executed": self.backend.tick - start_tick,
            "arm": arm,
            "target_xyz": xyz.tolist(),
            "position_error_m": end_err,
            "angle_error_deg": float(np.rad2deg(end_angle)),
            "measured": pose,
            **({"path_review": review} if review is not None else {}),
        }

    def set_gripper(self, arm, gripper, opening=None):
        if arm not in ARMS or type(gripper) is not int or gripper not in (-1, 1):
            raise ValueError("Choose left or right arm and OPEN=-1 or CLOSE=1")
        pending = self.grasps.active(arm) if self.grasps else None
        wrist = self.backend.frame.wrists[arm]
        narrowing = gripper == 1 or (
            opening is not None and float(opening) * SLIDER < max(wrist["sliders_m"]) - 0.0002
        )
        if pending and narrowing:
            check = self.grasps.review(arm, closing=True)
            if check:
                return check
        result = self._set_gripper(arm, gripper, opening)
        if pending and narrowing and pending.preclose:
            result["preclose"] = pending.preclose
        if pending and narrowing and result.get("executed"):
            self.grasps.pending.pop(arm, None)
        return result

    def _set_gripper(self, arm, gripper, opening=None):
        i = ARMS.index(arm)
        if type(gripper) is not int or gripper not in (-1, 1):
            raise ValueError("Choose OPEN=-1 or CLOSE=1")
        if opening is not None and (gripper != -1 or not 0 < float(opening) <= 1):
            raise ValueError("For a normalized aperture call robo.set_opening(arm, fraction). "
                             "The explicit set_gripper form takes robo.OPEN (-1) with opening in (0,1].")
        fraction = (1.0 if opening is None else float(opening)) if gripper == -1 else 0.0
        start_tick = self.backend.tick
        tracker = self.backend.sight.rims
        if tracker is not None:
            tracker.command_gripper(start_tick,arm,self.backend.frame.wrists[arm],SLIDER*fraction)
        previous = self.backend.frame.fingers.reshape(2, 2)[i]
        stalled = 0
        reason = "settle_budget"
        for _ in range(8):
            target = self.joint_command()
            target[FINGERS[i]] = SLIDER * fraction
            ack = self.send(target, "set_gripper")
            if ack.get("collision"):
                return {**ack, "executed": self.backend.tick - start_tick, "arm": arm}
            if ack.get("grasp_invalidated"):
                return {**ack, "executed": self.backend.tick-start_tick, "arm": arm, "reached": False,
                        "reason": "relocalize_after_grasp_change"}
            if ack["measured"] is None or ack["episode_ended"]:
                reason = "episode_ended"
                break
            now = self.backend.frame.fingers.reshape(2, 2)[i]
            if np.max(np.abs(now - SLIDER * fraction)) < 0.001:
                reason = "target_opening"
                break
            stalled = stalled + 1 if np.max(np.abs(now - previous)) < 0.0002 else 0
            if stalled >= 2:
                reason = "opening_stopped_short"
                break
            previous = now
        pose = self.backend.frame.wrists[arm] if ack["measured"] is not None else None
        return {
            "tick": self.backend.tick,
            "executed": self.backend.tick - start_tick,
            "episode_ended": ack["episode_ended"],
            "arm": arm,
            "commanded_opening": fraction,
            "reached": (None if pose is None else bool(
                np.max(np.abs(np.asarray(pose["sliders_m"]) - SLIDER * fraction)) < 0.001)),
            "measured": pose,
            "reason": reason,
            "holding": None,
            "note": "Object attachment is unverified from finger opening alone.",
        }

    def home(self, arm="both"):
        if self.start is None:
            raise ValueError("Home requires an observed episode reset")
        indices = range(2) if arm == "both" else [ARMS.index(arm)]
        command = self.joint_command()
        for i in indices:
            command[PARTITION[i]] = self.start.reshape(2, 6)[i]
        ack = self.send(command, "home")
        reached = ack["measured"] is not None and not ack.get("collision") and not ack.get("grasp_invalidated") and all(
            np.max(np.abs((self.backend.frame.joints - self.start).reshape(2, 6)[i])) < 0.025
            for i in indices
        )
        if reached and self.grasps:
            for i in indices:
                self.grasps.pending.pop(ARMS[i],None)
        return {**ack, "reached": bool(reached)}
