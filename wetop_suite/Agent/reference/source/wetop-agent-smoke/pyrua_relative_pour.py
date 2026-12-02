"""Replay human opening geometry in two currently observed Lift2 grasps."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from online_pour_policy import BASE
from probe import ARMS, FINGERS, PARTITION, hold_action
from pyrua_lift2_collision import loaded_jaw
from pyrua_lift2_grasp import tip_pose
from pyrua_lift2_multiview import fit_center, neck_axis


import pour_profile as demo
ROLES = ("source", "receiver")
HEIGHT = {"source": .149, "receiver": .27724}
POS_TOL = .004
ANGLE_TOL = np.deg2rad(3.)
PHYSICS_HZ = 120
XY_RESERVE = .030
Z_RESERVE = .020
TURN_RESERVE_DEG = 5.


@contextmanager
def replay_without_clearance(backend):
    """Scope a trajectory clearance ablation to one call on a local physics worker."""
    client = backend.client
    worker = getattr(client, "client", client)
    if not hasattr(worker, "case"):
        raise ValueError("This experiment requires the local Isaac worker")
    original = backend.motion.clearance
    backend.motion.clearance = None
    try:
        yield
    finally:
        backend.motion.clearance = original


def between(a, b):
    """Shortest rotation between two outward normals, including the opposite direction."""
    a, b = demo.unit(a), demo.unit(b)
    cross = np.cross(a, b)
    length = np.linalg.norm(cross)
    dot = np.clip(a @ b, -1., 1.)
    if length < 1e-8:
        if dot > 0:
            return Rotation.identity()
        cross = np.cross(a, np.eye(3)[np.argmin(np.abs(a))])
        return Rotation.from_rotvec(np.pi * demo.unit(cross))
    return Rotation.from_rotvec(cross * (np.arctan2(length, dot) / length))


@dataclass
class Grip:
    arm: str
    offset: np.ndarray
    axis: np.ndarray
    sliders: np.ndarray
    generation: int
    observed_tick: int
    evidence: str
    uncertainty: float

    def opening(self, frame):
        tip, rot = tip_pose(frame.wrists[self.arm])
        return tip + rot.apply(self.offset), rot.apply(self.axis)


class RelativePour:
    def __init__(self, motion, *, local_unguarded_playback=False):
        self.motion = motion
        self.backend = motion.backend
        self.local_unguarded_playback = local_unguarded_playback
        self.tape = demo.MouthTrajectory()
        self.reference_entry = self.tape.reference_entry.copy()
        self.return_start = self.tape.return_start
        self.end = float(self.tape.seconds[-1])
        self.episode = None
        self.last_tick = -1
        self.grips = {}
        self.pending_loss = {}
        self.config = None
        self.fresh_receiver_after = None
        self._rewind()

    def _rewind(self):
        self.phase = "registration"
        self.time = 0.
        self.entry = self.source_mount = self.return_offset = None
        self.receiver_entry_wrist = None
        self.entry_workspace = "current"
        self.entry_preview = None
        self.workspace_check = None
        self.center_tip_y = None
        self.last_stop = None

    @property
    def frame(self):
        return self.backend.frame

    def _grasp(self, arm):
        i = ARMS.index(arm)
        sliders = np.array(self.frame.wrists[arm]["sliders_m"])
        squeeze = self.motion.finger_targets[2*i:2*i+2]
        hand = self.backend.sight.rims.hands[arm]
        return sliders, squeeze, hand.confirm_after

    def observe_grippers(self, tick, wrists, joint_targets):
        """An intervening policy action can release and reclose before the next tool call."""
        events = []
        for role, grip in list(self.grips.items()):
            i = ARMS.index(grip.arm)
            sliders = np.asarray(wrists[grip.arm]["sliders_m"])
            commands = joint_targets[:, FINGERS[i]]
            if (np.max(np.abs(sliders - grip.sliders)) > .003 or not loaded_jaw(sliders, commands[-1])
                    or np.any(grip.sliders - commands <= .0015)):
                del self.grips[role]
                self.pending_loss[role] = "grasp_changed"
                events.append(dict(tick=tick, arm=grip.arm, event="opening_registration_lost"))
        if events:
            self._rewind()
        return events

    def _observed(self, role, arm, report):
        sight = self.backend.sight
        item = report.get(role, {})
        if item.get("status") == "measured" and item.get("center_xyz") is not None:
            return item["center_xyz"], item["normal_xyz"], item["uncertainty_m"], "track_rims"
        body = getattr(sight.vessels.get(arm), "report", None) or {}
        if body.get("tick") == self.frame.tick and body.get("grasp_verified"):
            mouth = body.get("mouth", {})
            if mouth.get("views") and body.get("base", {}).get("views") and body.get("axis_xyz") is not None:
                return mouth["center_xyz"], body["axis_xyz"], mouth["uncertainty_m"], "track_vessel"
        return None

    def _pixels(self, role, hints, config):
        if not isinstance(hints, dict) or set(hints) not in ({"mouth", "base"}, {"mouth", "neck"}):
            raise ValueError("Supply mouth and base or mouth and neck, using native [row,column] in calibrated views")
        sight = self.backend.sight
        if sight.rig is None:
            return None, "camera_rig_unavailable"
        views = sight.rig.views(self.frame)
        accepts = None
        if config is not None:
            prompt = config[1 if role == "source" else 2]
            accepts = lambda name, rc: sight.accepts_hint(self.frame, prompt, name, rc)
        mouth = fit_center(views, hints["mouth"], accepts)
        if "neck" in hints:
            if mouth["center_xyz"] is None:
                return None, "mouth_" + mouth["reason"]
            if mouth["uncertainty_m"] > .015:
                return None, "mouth_depth_uncertain"
            axis, reason = neck_axis(views, hints["mouth"], hints["neck"], mouth, accepts)
            if reason:
                return None, reason
            return (mouth["center_xyz"], axis, mouth["uncertainty_m"], "stereo_mouth_and_neck_directions"), None
        base = fit_center(views, hints["base"], accepts)
        if base["center_xyz"] is None:
            return None, "base_" + base["reason"]
        if mouth["center_xyz"] is None:
            if len(hints["mouth"]) != 1 or mouth["rejected_views"]:
                return None, "mouth_" + mouth["reason"]
            # At entry a held, upright vessel can show its mouth in just one view.
            # A triangulated base and the CAD height constrain that bearing. Both
            # positive-depth roots are tested; accept only an unambiguous upper end.
            camera, rc = next(iter(hints["mouth"].items()))
            view = views[camera]
            ray = demo.unit(view.rays(*rc))
            base_xyz = np.asarray(base["center_xyz"])
            offset = view.pos - base_xyz
            along = float(offset @ ray)
            disc = along**2 - float(offset @ offset) + HEIGHT[role]**2
            if disc <= 0:
                return None, "mouth_ray_misses_cad_height"
            candidates = []
            for depth in (-along-np.sqrt(disc), -along+np.sqrt(disc)):
                if depth > .015:
                    pos = view.pos + depth*ray
                    candidates.append((pos, demo.unit(pos-base_xyz), depth))
            possible = [c for c in candidates if c[1][2] > 0.]
            if len(possible) != 1 or possible[0][1][2] < np.cos(np.deg2rad(50)):
                return None, "mouth_height_has_ambiguous_or_nonupright_solution"
            pos, axis, depth = possible[0]
            pixel_m = depth/min(view.fx, view.fy)
            error = (base["uncertainty_m"] + 2*pixel_m) / max(1e-6, abs(axis @ ray))
            if error > .015:
                return None, "mouth_depth_uncertain_from_base"
            return (pos, axis, error, "stereo_base_cad_height_and_mouth_bearing"), None
        axis = np.subtract(mouth["center_xyz"], base["center_xyz"])
        uncertainty = max(mouth["uncertainty_m"], base["uncertainty_m"])
        if uncertainty > .015 or abs(np.linalg.norm(axis) - HEIGHT[role]) > .022 + uncertainty:
            return None, "mouth_and_base_do_not_resolve_expected_vessel_geometry"
        return (mouth["center_xyz"], demo.unit(axis), uncertainty, "two_view_mouth_and_base"), None

    def _check(self, source_arm, *, refresh=False):
        frame = self.frame
        rims = self.backend.sight.rims
        config = rims.config if rims.config and rims.config[0] == frame.episode else None
        changed = (frame.episode != self.episode or frame.tick < self.last_tick or
                   (self.config is not None and config is not None and self.config != config))
        if changed:
            self.grips.clear()
            self.pending_loss.clear()
            self.fresh_receiver_after = None
            self._rewind()
            self.config = None
        self.episode, self.last_tick = frame.episode, frame.tick
        if config is not None:
            self.config = config
        if source_arm is not None:
            arm = source_arm
        elif config:
            arm = config[3]
        elif "source" in self.grips:
            arm = self.grips["source"].arm
        elif "receiver" in self.grips:
            arm = next(a for a in ARMS if a != self.grips["receiver"].arm)
        else:
            arm = "left"
        if arm not in ARMS or (config and arm != config[3]):
            raise ValueError("source_arm must match the configured track_rims source")
        arms = dict(source=arm, receiver=next(a for a in ARMS if a != arm))
        report = rims.refresh(frame) if refresh and config else (rims.report or {})
        if not config or report.get("tick") != frame.tick:
            report = {}
        lost, self.pending_loss = self.pending_loss, {}
        for role, grip in list(self.grips.items()):
            sliders, squeeze, generation = self._grasp(grip.arm)
            seen = self._observed(role, grip.arm, report)
            if (grip.arm != arms[role] or not loaded_jaw(sliders, squeeze) or generation != grip.generation
                    or np.max(np.abs(sliders - grip.sliders)) > .003):
                lost[role] = "grasp_changed"
            elif seen:
                pos, normal = grip.opening(frame)
                if (np.linalg.norm(pos - seen[0]) > max(.009, 2*(grip.uncertainty + seen[2]))
                        or between(normal, seen[1]).magnitude() > np.deg2rad(12)):
                    lost[role] = "visible_opening_disagrees_with_grasp"
            if role in lost:
                del self.grips[role]
                self._rewind()
        if lost and self.fresh_receiver_after is not None:
            self.grips.pop("receiver", None)
            lost.setdefault("receiver", "remeasure_centered_receiver_in_current_rgb")
        return arms, report, lost

    def _register(self, arms, report, landmarks):
        issues = {}
        for role, arm in arms.items():
            if role in self.grips and role not in landmarks:
                continue
            sliders, squeeze, generation = self._grasp(arm)
            if not loaded_jaw(sliders, squeeze):
                issues[role] = "two_loaded_fingers_required"
                continue
            observation = self._observed(role, arm, report)
            seen = self.frame.tick
            fresh_required = role == "receiver" and self.fresh_receiver_after is not None
            if role in landmarks:
                observation, reason = self._pixels(role, landmarks[role], self.config)
                if reason:
                    issues[role] = reason
                    continue
            elif observation is None and self.config and not fresh_required:
                hand = self.backend.sight.rims.hands[arm]
                anchor = getattr(hand, "anchor", None)
                prediction = anchor.predict(self.frame.wrists[arm], self.frame.tick) if anchor else None
                if prediction and anchor.seen > hand.confirm_after and report.get(role, {}).get("status") == "wrist_predicted":
                    observation = (prediction["center_xyz"], prediction["normal_xyz"],
                                   prediction["uncertainty_m"], "verified_rgb_grasp_anchor")
                    seen = anchor.seen
            if observation is None or (fresh_required and seen < self.fresh_receiver_after):
                issues[role] = ("remeasure_centered_receiver_in_current_rgb" if fresh_required
                                else "need_current_track_rims_or_two_view_mouth_and_base")
                continue
            center, normal, uncertainty, evidence = observation
            tip, rot = tip_pose(self.frame.wrists[arm])
            offset = rot.inv().apply(center-tip)
            if (not np.isfinite(uncertainty) or uncertainty > .015 or
                    np.linalg.norm(offset) > HEIGHT[role] + .045):
                issues[role] = "opening_uncertain_or_outside_held_vessel"
                continue
            axis = rot.inv().apply(demo.unit(normal))
            previous = self.grips.get(role)
            if previous:
                if (np.linalg.norm(previous.offset-offset) <= max(.009, 2*(previous.uncertainty+uncertainty))
                        and between(previous.axis, axis).magnitude() <= np.deg2rad(12)):
                    # Do not shift the trajectory's frame under an active pour.
                    previous.observed_tick = seen
                    continue
                self._rewind()
            self.grips[role] = Grip(arm, offset, axis,
                                    sliders.copy(), generation, seen,
                                    evidence, float(uncertainty))
            if fresh_required:
                self.fresh_receiver_after = None
        if len(self.grips) == 2 and self.phase == "registration":
            self.phase = "aligning"
        return issues

    def _entry_anchor(self):
        src = self.grips["source"].opening(self.frame)[0]
        dst, normal = self.grips["receiver"].opening(self.frame)
        ref = self.reference_entry
        heading = normal[:2] if np.linalg.norm(normal[:2]) > np.sin(np.deg2rad(8)) else (src - dst)[:2]
        ref_heading = ref[:2, 2]
        yaw = (np.arctan2(heading[1], heading[0]) - np.arctan2(ref_heading[1], ref_heading[0])
               if np.linalg.norm(heading) > .001 else 0.)
        anchor = np.eye(4)
        anchor[:3, 3] = dst
        anchor[:3, :3] = Rotation.from_euler("z", yaw).as_matrix() @ ref[:3, :3]
        return anchor

    def _receiver(self):
        pos, normal = self.grips["receiver"].opening(self.frame)
        return demo.mouth_frame(pos, normal, self.entry[:3, 0])

    def _relative(self, time):
        rel = self.tape.relative_at(time)
        if self.return_offset:
            start, end, xyz, turn = self.return_offset
            weight = np.clip((end-time)/(end-start), 0., 1.)
            rel[:3, 3] += weight * xyz
            rel[:3, :3] = Rotation.from_rotvec(turn * weight).as_matrix() @ rel[:3, :3]
        return rel

    def _errors(self, role, target):
        pos, normal = self.grips[role].opening(self.frame)
        return np.linalg.norm(pos-target[:3, 3]), between(normal, target[:3, 2]).magnitude()

    def _align(self):
        if self.entry is None:
            self.entry = self._entry_anchor()
        if self.workspace_check is None:
            checked = self._preview_stroke(self.entry)
            if not checked["reachable"]:
                return {"reason": "entry_lacks_pour_workspace", "workspace_preflight": checked,
                        "next_action": "Use align_fast to test alternative pouring directions."}
            self.workspace_check = checked
        for role in ("receiver", "source"):
            target = self.entry if role == "receiver" else self._receiver() @ self.tape.relative[0]
            d, a = self._errors(role, target)
            if d <= POS_TOL and a <= ANGLE_TOL:
                continue
            grip = self.grips[role]
            pos, normal = grip.opening(self.frame)
            _, rot = tip_pose(self.frame.wrists[grip.arm])
            fraction = min(1., .018/max(d, 1e-9), np.deg2rad(8)/max(a, 1e-9))
            dest_rot = Rotation.from_rotvec(between(normal, target[:3, 2]).as_rotvec()*fraction) * rot
            dest_tip = pos + (target[:3, 3]-pos)*fraction - dest_rot.apply(grip.offset)
            ack = self.motion.move_pose(dest_tip, grip.arm, 0, dest_rot, "pour_relative")
            return {**ack, "aligning_role": role}
        grip = self.grips["source"]
        _, rot = tip_pose(self.frame.wrists[grip.arm])
        current, normal = grip.opening(self.frame)
        gauge = demo.mouth_frame(current, normal, self._receiver()[:3, 0])
        self.source_mount = rot.inv() * Rotation.from_matrix(gauge[:3, :3])
        self.phase = "ready"
        return {}

    def _align_demo(self):
        """Rigidly relocate both registered grasps into the demonstration workspace."""
        if self.phase == "aligning":
            result = self._align()
            if self.phase != "ready":
                return result
        if self.phase == "ready":
            if self.entry_workspace == "demonstration":
                return {}
            measured = self._receiver()
            _, right = tip_pose(self.frame.wrists[self.grips["receiver"].arm])
            rotation = Rotation.from_matrix(self.reference_entry[:3, :3] @ measured[:3, :3].T)
            receiver_wrist = rotation * right
            # The two hands already have a usable relative entry. Check both complete
            # relocation paths before moving either hand away from it.
            for role, target, wrist in reversed(self._relocation_goals(self.reference_entry, receiver_wrist)):
                if not self._relocation_reachable(role, target[:3, 3], wrist):
                    return {"reason": "demo_relocation_unreachable", "blocked_arm": self.grips[role].arm,
                            "blocked_role": role, "available_operation": "align_fast"}
            checked = self._preview_stroke(self.reference_entry, self.source_mount, receiver_wrist)
            if not checked["reachable"]:
                return {"reason": "demo_relocation_unreachable", "workspace_preflight": checked,
                        "available_operation": "align_fast"}
            self.receiver_entry_wrist = receiver_wrist
            self.entry_preview = None
            self.workspace_check = checked
            self.entry = self.reference_entry.copy()
            self.phase = "relocating"
        if self.phase != "relocating":
            return {"reason": "entry_can_only_change_before_playback"}
        # Move the flask out to the new entry before bringing the receiver below it.
        # Keep the held objects' twist relative to the entry frame as well as their normals.
        for role, target, orientation in self._relocation_goals(self.entry, self.receiver_entry_wrist):
            grip = self.grips[role]
            center, _ = grip.opening(self.frame)
            _, wrist = tip_pose(self.frame.wrists[grip.arm])
            shift = target[:3,3] - center
            turn = (orientation * wrist.inv()).as_rotvec()
            distance, angle = np.linalg.norm(shift), np.linalg.norm(turn)
            if distance <= POS_TOL and angle <= ANGLE_TOL:
                continue
            fraction = min(1., .018/max(distance, 1e-9), np.deg2rad(8)/max(angle, 1e-9))
            next_wrist = Rotation.from_rotvec(fraction * turn) * wrist
            tip = center + fraction*shift - next_wrist.apply(grip.offset)
            ack = self.motion.move_pose(tip, grip.arm, 0, next_wrist, "pour_relative")
            return {**ack, "relocating_role": role}
        self.phase = "ready"
        self.entry_workspace = "demonstration"
        return {}

    def _relocation_goals(self, entry, receiver_wrist):
        source = entry @ self.tape.relative[0]
        return (("source", source, Rotation.from_matrix(source[:3, :3]) * self.source_mount.inv()),
                ("receiver", entry, receiver_wrist))

    def _relocation_reachable(self, role, destination, orientation):
        return self._entry_joints(role, destination, orientation) is not None

    def _entry_joints(self, role, destination, orientation):
        grip = self.grips[role]
        center, _ = grip.opening(self.frame)
        _, wrist = tip_pose(self.frame.wrists[grip.arm])
        shift = destination - center
        turn = (orientation * wrist.inv()).as_rotvec()
        count = max(1, int(np.ceil(max(np.linalg.norm(shift) / .018, np.linalg.norm(turn) / np.deg2rad(7)))))
        joints = self.frame.joints.reshape(2, 6)[ARMS.index(grip.arm)]
        for index in range(1, count + 1):
            fraction = index / count
            target_wrist = Rotation.from_rotvec(fraction * turn) * wrist
            tip = center + fraction * shift - target_wrist.apply(grip.offset)
            joints = self.motion.inverse(tip, target_wrist, grip.arm, joints)
            if joints is None:
                return None
        return joints

    def _correction_reserve(self, grip, goal, wrist, seed):
        # Shift or rotate around the registered mouth; offsets here are expressed
        # in shoulder-midpoint axes. Each check starts on the nominal IK branch.
        for index, axis in enumerate(np.eye(3)):
            for sign in (-1, 1):
                shift = sign * (Z_RESERVE if index == 2 else XY_RESERVE) * axis
                tip = goal[:3, 3] + shift - wrist.apply(grip.offset)
                if self.motion.inverse(tip, wrist, grip.arm, seed) is None:
                    return {"axis": "xyz"[index], "translation_mm": round(1000*shift[index])}
                angle = sign * TURN_RESERVE_DEG
                rotation = Rotation.from_rotvec(np.deg2rad(angle)*axis) * wrist
                tip = goal[:3, 3] - rotation.apply(grip.offset)
                if self.motion.inverse(tip, rotation, grip.arm, seed) is None:
                    return {"axis": "xyz"[index], "wrist_deg": angle}
        return None

    def _preview_stroke(self, entry, mount=None, receiver_wrist=None):
        # Whole-stroke reach plus Cartesian corrections. The gripper-to-rim
        # transforms come from current RGB; no simulator object poses are used.
        source = entry @ self.tape.relative[0]
        def wrist_at_entry(role, goal):
            grip = self.grips[role]
            _, normal = grip.opening(self.frame)
            _, wrist = tip_pose(self.frame.wrists[grip.arm])
            return between(normal, goal[:3, 2]) * wrist

        if receiver_wrist is None:
            receiver_wrist = wrist_at_entry("receiver", entry)
        if self._entry_joints("receiver", entry[:3, 3], receiver_wrist) is None:
            return {"reachable": False, "segment": "receiver_entry"}
        source_wrist = (wrist_at_entry("source", source) if mount is None
                        else Rotation.from_matrix(source[:3, :3]) * mount.inv())
        joints = self._entry_joints("source", source[:3, 3], source_wrist)
        if joints is None:
            return {"reachable": False, "segment": "source_entry"}
        grip = self.grips["source"]
        if mount is None:
            gauge = demo.mouth_frame(source[:3, 3], source[:3, 2], entry[:3, 0])
            mount = source_wrist.inv() * Rotation.from_matrix(gauge[:3, :3])
        goals = entry @ self.tape.relative
        wrists = Rotation.from_matrix(goals[:, :3, :3]) * mount.inv()
        tips = goals[:, :3, 3] - wrists.apply(grip.offset)
        # Reject unsuitable headings early. Then verify every recorded knot on
        # one continuous branch, including the return and the final sample.
        probes = np.unique(np.searchsorted(self.tape.seconds, np.r_[np.arange(0., self.end, 2.), self.end]))
        coarse = joints
        for i in probes:
            coarse = self.motion.inverse(tips[i], wrists[i], grip.arm, coarse)
            failure = {"reachable": False, "reference_s": round(float(self.tape.seconds[i]),2)}
            if coarse is None:
                return {**failure, "segment": "stroke"}
            correction = self._correction_reserve(grip, goals[i], wrists[i], coarse)
            if correction:
                return {**failure, "segment": "wrist_correction", **correction}
        for i in range(len(tips)):
            following = self.motion.inverse(tips[i], wrists[i], grip.arm, joints)
            if following is None or np.max(np.abs(following-joints)) > .35:
                return {"reachable": False, "segment": "continuous_stroke",
                        "reference_s": round(float(self.tape.seconds[i]),2)}
            joints = following
        return {"reachable": True, "checked_reference_poses": len(tips), "reserve_poses": len(probes),
                "horizontal_reserve_mm": round(1000*XY_RESERVE), "vertical_reserve_mm": round(1000*Z_RESERVE),
                "wrist_reserve_deg": TURN_RESERVE_DEG}

    def _center_receiver(self):
        grip = self.grips["receiver"]
        # The asymmetric demo has a right-hand receiver. With a mirrored
        # grasp the full IK test still certifies the selected transfer.
        if grip.arm != "right":
            return None
        tip, wrist = tip_pose(self.frame.wrists[grip.arm])
        center, _ = grip.opening(self.frame)
        shoulder_y = BASE[grip.arm][1]
        side = np.sign(shoulder_y)
        outer = max(side*center[1], side*tip[1])
        if self.center_tip_y is None:
            # The inner half of each shoulder's lateral reach is the shared
            # corridor. Aim further inside so RGB noise will not trigger a loop.
            if outer <= .5*abs(shoulder_y):
                return None
            shift = side * (abs(shoulder_y)/3 - outer)
            if not self._relocation_reachable("receiver", center + [0.,shift,0.], wrist):
                return {"reason": "receiver_center_path_unreachable",
                        "next_action": "Reposition the held receiver toward the shoulder midpoint, then register again."}
            self._rewind()
            self.center_tip_y = tip[1]+shift
            self.phase = "centering"
        remaining = self.center_tip_y-tip[1]
        target_y = self.center_tip_y
        ack = {}
        if abs(remaining)>POS_TOL:
            target = tip + [0., np.clip(remaining,-.018,.018), 0.]
            ack = self.motion.move_pose(target, grip.arm, 0, wrist, "pour_relative")
            current_tip, _ = tip_pose(self.frame.wrists[grip.arm])
            remaining = target_y-current_tip[1]
            if abs(current_tip[1]-tip[1]) > .001:
                self.fresh_receiver_after = self.frame.tick
            if self.center_tip_y is None:
                self.grips.pop("receiver", None)
                self.fresh_receiver_after = self.frame.tick
                return {**ack, "registration_needed": {"receiver":"remeasure_centered_receiver_in_current_rgb"}}
        info = {"arm": grip.arm, "target_tip_y_m": float(target_y), "remaining_mm": round(1000*abs(remaining),2)}
        if self.center_tip_y is not None and abs(remaining)<=POS_TOL:
            self.grips.pop("receiver", None)
            self._rewind()
            self.fresh_receiver_after = self.frame.tick
            return {**ack, "receiver_centering": info,
                    "registration_needed": {"receiver":"remeasure_centered_receiver_in_current_rgb"},
                    "next_action": "Call register with fresh receiver mouth and axis observations at this pose."}
        return {**ack, "receiver_centering": info}

    def _align_fast(self):
        if self.phase not in ("aligning", "ready"):
            return {"reason": "entry_can_only_change_before_playback"}
        if self.entry_preview is None:
            anchor = self._entry_anchor()
            attempts = []
            # Rotate the tilt plane about gravity while keeping the registered
            # receiver mouth at the same position. Try the smallest change first.
            for yaw in (0, -30, 30, -60, 60, -90, 90, -120, 120, -150, 150, 180):
                candidate = anchor.copy()
                candidate[:3, :3] = Rotation.from_euler("z", yaw, degrees=True).as_matrix() @ anchor[:3, :3]
                checked = self._preview_stroke(candidate)
                attempts.append({"yaw_offset_deg": yaw, **checked})
                if checked["reachable"]:
                    self.entry, self.source_mount = candidate, None
                    self.entry_workspace, self.phase = "current", "aligning"
                    self.entry_preview = {"yaw_offset_deg": yaw, "candidates": attempts}
                    self.workspace_check = checked
                    break
            else:
                return {"reason": "no_reachable_current_workspace_stroke", "checked_entries": attempts}
        return self._align() if self.phase == "aligning" else {}

    def _start_return(self):
        # Match the measured tilt to the return stroke. Blend the measured discrepancy
        # away on that stroke so the switch itself never commands a pose jump.
        receiver = self._receiver()
        grip = self.grips["source"]
        pos, wrist = tip_pose(self.frame.wrists[grip.arm])
        source = np.eye(4)
        source[:3, 3] = pos + wrist.apply(grip.offset)
        source[:3, :3] = (wrist * self.source_mount).as_matrix()
        actual = np.linalg.solve(receiver, source)
        if (self.time < float(self.tape.seconds[self.return_start]) and
                between(source[:3, 2], (receiver @ self.tape.relative[-1])[:3, 2]).magnitude() <= ANGLE_TOL):
            self.phase = "recovered"
            return
        tail = self.tape.relative[self.return_start:]
        angles = np.arccos(np.clip(tail[:, :3, 2] @ actual[:3, 2], -1., 1.))
        costs = angles + 1.5*np.linalg.norm(tail[:, :3, 3] - actual[:3, 3], axis=1)
        index = min(self.return_start + int(np.argmin(costs)), len(self.tape.seconds)-2)
        self.time = float(self.tape.seconds[index])
        matched = self.tape.relative[index]
        turn = Rotation.from_matrix(actual[:3, :3] @ matched[:3, :3].T).as_rotvec()
        self.return_offset = (self.time, self.end, actual[:3, 3]-matched[:3, 3], turn)
        self.phase = "recovering"

    def _packet(self, limit, speed):
        grip = self.grips["source"]
        i = ARMS.index(grip.arm)
        receiver = self._receiver()
        current = receiver @ self._relative(self.time)
        d, a = self._errors("source", current)
        # Settle the last commanded point before advancing the demonstration clock.
        settle = d > .009 or a > np.deg2rad(6) or self.time >= self.end
        previous = self.frame.joints.reshape(2, 6)[i]
        command = self.motion.joint_command()
        last = self.backend.sent_joint_target
        if last is not None and last[:2] == (self.frame.episode, self.frame.tick):
            j = 1-i
            command[PARTITION[j]] = last[2][PARTITION[j]]
        packets, times, time = [], [], self.time
        for _ in range(limit):
            # At speed=8 each native command samples one 15 Hz demonstration frame.
            following = time if settle else min(self.end, time + speed/PHYSICS_HZ)
            target = receiver @ self._relative(following)
            rot = Rotation.from_matrix(target[:3, :3]) * self.source_mount.inv()
            tip = target[:3, 3] - rot.apply(grip.offset)
            joints = self.motion.inverse(tip, rot, grip.arm, previous)
            if joints is None:
                return packets, times, "no_continuous_ik"
            delta = joints - previous
            fraction = min(1., .035 / max(1e-12, np.max(np.abs(delta))))
            previous = previous + fraction*delta
            time += fraction*(following-time)
            command[PARTITION[i]] = previous
            packets.append(hold_action(command))
            times.append(time)
            if time >= self.end and not settle:
                break
        return packets, times, None

    def _invalidate_from_receipt(self, ack):
        if ack.get("grasp_invalidated"):
            for event in ack["grasp_invalidated"]:
                for role, grip in list(self.grips.items()):
                    if grip.arm == event.get("arm"):
                        del self.grips[role]
            self._rewind()

    def _hold(self, steps):
        last = self.backend.sent_joint_target
        if last is None or last[:2] != (self.frame.episode, self.frame.tick):
            return {"reason": "no_current_acknowledged_joint_target"}
        command = hold_action(last[2])
        ack = self.backend.guarded_advance([command] * steps, "pour_relative")
        self._invalidate_from_receipt(ack)
        if not ack.get("episode_ended"):
            _, _, lost = self._check(None)
            if lost:
                ack["registration_needed"] = lost
        return ack

    def _drive(self, steps, speed):
        used = 0
        while used < steps:
            if self.time >= self.end:
                d, a = self._errors("source", self._receiver() @ self._relative(self.end))
                if d <= POS_TOL and a <= ANGLE_TOL:
                    self.phase = "recovered" if self.phase == "recovering" else "complete"
                    break
            limit = min(5 - self.frame.tick % 5, steps-used)
            packets, times, reason = self._packet(limit, speed)
            if not packets:
                return {"executed": used, "reason": reason}
            ack = self.backend.guarded_advance(packets, "pour_relative")
            n = ack["executed"]
            used += n
            if n:
                self.time = times[n-1]
            self._invalidate_from_receipt(ack)
            if (ack.get("episode_ended") or ack.get("reason") or ack.get("collision")
                    or ack.get("grasp_invalidated") or n != len(packets)):
                return {**ack, "executed": used}
            _, _, lost = self._check(None)
            if lost:
                return {"executed": used, "registration_needed": lost}
            if reason:
                return {"executed": used, "reason": reason}
        return {"executed": used}

    def _report(self, **extra):
        out = dict(tick=self.frame.tick, executed=0, phase=self.phase, reference_s=self.time,
                   entry_workspace=self.entry_workspace,
                   duration_s=self.end, grips={r: dict(arm=g.arm, tick=g.observed_tick,
                   evidence=g.evidence, uncertainty_m=g.uncertainty) for r, g in self.grips.items()})
        if self.last_stop is not None:
            out["last_stop"] = dict(self.last_stop)
        if self.entry_preview is not None:
            out["entry_yaw_offset_deg"] = self.entry_preview["yaw_offset_deg"]
        if self.workspace_check is not None:
            out["workspace_preflight"] = self.workspace_check
        if self.fresh_receiver_after is not None:
            out["receiver_rgb_required_since_tick"] = self.fresh_receiver_after
        if self.entry is not None and len(self.grips) == 2:
            target = self._receiver() @ self._relative(self.time)
            for role, dest in (("source", target), ("receiver", self.entry)):
                d, a = self._errors(role, dest)
                out[role+"_error"] = {"center_mm": round(1000*d, 2), "normal_deg": round(np.rad2deg(a), 2)}
        return {**out, **extra}

    def _after_motion(self, result):
        reason = result.get("reason")
        if reason and reason != "reached":
            self.last_stop = dict(tick=self.frame.tick, reference_s=self.time, reason=reason)
            if result.get("collision"):
                for key in ("pair", "views", "minimum_m", "margin_m"):
                    if key in result["collision"]:
                        self.last_stop[key] = result["collision"][key]
        elif result.get("executed") or self.phase in ("ready", "recovered", "complete"):
            self.last_stop = None
        return self._report(**result)

    def call(self, operation="status", steps=60, speed=8., source_arm=None, landmarks=None, tick=None):
        if operation not in ("status", "register", "align", "align_fast", "align_demo", "advance", "hold", "recover", "reset"):
            raise ValueError("Use status, register, align, align_fast, align_demo, advance, hold, recover or reset")
        if type(steps) is not int or not 1 <= steps <= 120:
            raise ValueError("steps must be 1..120 physical steps per playback call")
        if type(speed) not in (int, float) or not np.isfinite(speed) or not .25 <= speed <= 16.:
            raise ValueError("speed must be between 0.25 and 16 times demonstration speed")
        if landmarks is not None and (operation != "register" or not isinstance(landmarks, dict)
                or set(landmarks)-set(ROLES) or type(tick) is not int or tick != self.frame.tick):
            raise ValueError("Register current-frame RGB landmarks with their exact tick and role")
        if operation in ("align", "align_fast", "align_demo", "advance", "hold", "recover") and tick is not None and (
                type(tick) is not int or tick != self.frame.tick):
            raise ValueError("Stale motion tick; read current status before submitting another movement")
        if operation == "reset":
            self.grips.clear()
            self.pending_loss.clear()
            self.config = None
            self._rewind()
            return self._report()
        arms, report, lost = self._check(source_arm, refresh=True)
        if lost:
            return self._report(registration_needed=lost)
        if operation == "register":
            issues = self._register(arms, report, landmarks or {})
            return self._report(registration_needed=issues)
        if operation == "status" or self.phase in ("complete", "recovered"):
            return self._report()
        if len(self.grips) != 2:
            return self._report(reason="register_both_held_openings")
        if self.phase in ("aligning","ready","centering") and operation in ("align","align_fast","align_demo","advance"):
            center = self._center_receiver()
            if center is not None:
                if not center.get("episode_ended"):
                    _, _, lost = self._check(source_arm)
                    if lost:
                        if self.fresh_receiver_after is not None:
                            self.grips.pop("receiver", None)
                            lost.setdefault("receiver", "remeasure_centered_receiver_in_current_rgb")
                        center.setdefault("registration_needed", {}).update(lost)
                return self._after_motion(center)
        if operation in ("align_demo", "align_fast") or (operation == "align" and self.phase == "aligning"):
            align = {"align_demo": self._align_demo, "align_fast": self._align_fast, "align": self._align}
            result = align[operation]()
            if not result.get("episode_ended"):
                _, _, lost = self._check(source_arm)
                if lost:
                    result["registration_needed"] = lost
            return self._after_motion(result)
        if operation == "align":
            return self._report()
        if self.phase in ("aligning", "relocating", "centering"):
            return self._report(reason="align_to_demonstrated_entry_first")
        if operation == "recover" and self.phase != "recovering":
            self._start_return()
            if self.phase == "recovered":
                self.last_stop = None
                return self._report(reason="already_at_return_attitude")
        elif operation == "advance" and self.phase == "ready":
            # An intervening model or policy command may have moved a registered
            # grasp since the last align. Compare the measured openings again.
            source_error = self._errors("source", self._receiver() @ self.tape.relative[0])
            receiver_error = self._errors("receiver", self.entry)
            source = self.grips["source"]
            tip, normal = source.opening(self.frame)
            actual_wrist = tip_pose(self.frame.wrists[source.arm])[1]
            opening = demo.mouth_frame(tip, normal, self._receiver()[:3, 0])
            actual_mount = actual_wrist.inv() * Rotation.from_matrix(opening[:3, :3])
            mount_change = (actual_mount.inv() * self.source_mount).magnitude()
            if (self.workspace_check is None or mount_change > ANGLE_TOL or any(d>POS_TOL or a>ANGLE_TOL
                                                    for d,a in (source_error, receiver_error))):
                self._rewind()
                self.phase = "aligning"
                return self._report(reason="entry_changed_repeat_workspace_preflight")
            self.phase = "pouring"
        scope = replay_without_clearance(self.backend) if self.local_unguarded_playback else nullcontext()
        with scope:
            result = self._hold(steps) if operation == "hold" else self._drive(steps, speed)
        return self._after_motion(result)
