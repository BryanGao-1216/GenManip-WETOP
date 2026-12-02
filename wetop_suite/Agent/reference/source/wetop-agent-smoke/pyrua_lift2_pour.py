"""Observe a visible blue/cyan stream and keep its source over a measured receiving opening."""

from itertools import combinations

import cv2
from httpx import TransportError
import numpy as np
from scipy.spatial.transform import Rotation

from pyrua_lift2_rims import Ring, UP, basis, project, unit, wrist
from pyrua_lift2_collision import finger_sweep, hand_pose
from pyrua_lift2_pour_path import ReceiverWall, landing_window, template_profile


def stream_trace(rgb, view, lip, landing, radius):
    """Find a narrow, continuous colour trace from the outlet towards the opening in this RGB."""
    uv, depth = project(view, np.stack((lip, landing)))
    if np.min(depth) <= 0.02:
        return False, None
    along = uv[1] - uv[0]
    length = np.linalg.norm(along)
    if length < 5:
        return False, None
    normal = unit(np.array([-along[1], along[0]]))
    px_per_m = np.sqrt(view.fx * view.fy) / depth.mean()
    half = max(5, int(np.ceil(1.6 * radius * px_per_m)))
    offsets = np.arange(-half, half + 1)
    fractions = np.linspace(0.14, 0.98, 8)
    pixels = uv[0] + fractions[:, None, None] * along + offsets[None, :, None] * normal
    x, y = np.rint(pixels).astype(int).transpose(2, 0, 1)
    if x.min() < 0 or x.max() >= rgb.shape[1] or y.min() < 0 or y.max() >= rgb.shape[0]:
        return False, None
    hsv = cv2.cvtColor(rgb[y, x], cv2.COLOR_RGB2HSV)
    colored = (hsv[:, :, 0] >= 76) & (hsv[:, :, 0] <= 137) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 45)
    positions, widths, bands = [], [], []
    last = 0.0
    for i, row in enumerate(colored):
        breaks = np.flatnonzero(np.diff(np.r_[False, row, False].astype(int))).reshape(-1, 2)
        runs = [
            (offsets[start:stop].mean(), stop - start)
            for start, stop in breaks
            if start > 0 and stop < len(row) and stop - start <= max(4, 0.95 * radius * px_per_m)
        ]
        if not runs:
            continue
        xoff, width = min(runs, key=lambda r: abs(r[0] - last))
        if abs(xoff - last) > max(3, half * (0.46 if positions else 0.65)):
            continue
        bands.append(i)
        positions.append(xoff)
        widths.append(width)
        last = xoff
    if len(bands) < 5 or bands[0] > 1 or bands[-1] < 6 or max(np.diff(bands)) > 2:
        return True, None
    slope, intercept = np.polyfit(fractions[bands], positions, 1)
    residual = np.abs(np.asarray(positions) - (slope * fractions[bands] + intercept))
    if residual.max() > 2.2:
        return True, None
    endpoints = [uv[0] + intercept * normal, uv[1] + (intercept + slope) * normal]
    rays = [view.rays(p[1], p[0]) for p in endpoints]
    plane_normal = unit(np.cross(*rays))
    return True, (plane_normal, view.pos, float(np.median(widths) / px_per_m / 2), float(1 / px_per_m))


def measure_stream(frame, views, lip, landing, receiver):
    visible, planes = [], {}
    for name, view in views.items():
        observable, plane = stream_trace(frame.images[name], view, lip, landing, receiver.radius)
        if observable:
            visible.append(name)
        if plane is not None:
            planes[name] = plane

    def stereo(names):
        return any(
            np.linalg.norm(np.cross(unit(views[a].pos - landing), unit(views[b].pos - landing))) > 0.2
            for a, b in combinations(names, 2)
        )

    info = {
        "status": "not_seen" if stereo(visible) and not planes else "unresolved",
        "inspectable_views": visible,
        "trace_views": list(planes),
    }
    if not stereo(planes):
        return info
    # Intersect each back-projected image line with the real tilted receiving plane.
    plane_basis = basis(receiver.normal)
    normals = np.array([line[0] for line in planes.values()])
    mat = normals @ plane_basis.T
    if np.linalg.svd(mat, compute_uv=False)[-1] < 0.22:
        return info
    b = np.array([n @ (origin - receiver.center) for n, origin, _, _ in planes.values()])
    xy = np.linalg.lstsq(mat, b, rcond=None)[0]
    err = max(abs(mat @ xy - b))
    scale = max(line[3] for line in planes.values())
    xyz = receiver.center + xy @ plane_basis
    if (
        err > 2 * scale
        or np.linalg.norm(xyz - landing) > 2 * receiver.radius
        or max(abs(n @ (lip - o)) for n, o, _, _ in planes.values()) > receiver.radius * 0.75
    ):
        return info
    info.update(
        status="observed",
        impact_xyz=xyz.tolist(),
        offset_m=float(np.linalg.norm(xy)),
        half_width_m=max(line[2] for line in planes.values()),
        uncertainty_m=float((scale + err) / np.linalg.svd(mat, compute_uv=False)[-1]),
    )
    return info


def pour_direction(src, dst, toward_xy=None):
    lean = src.normal[:2]
    if toward_xy is not None:
        direction = np.asarray(toward_xy, dtype=float)
        if (
            direction.shape != (2,)
            or not np.isfinite(direction).all()
            or np.linalg.norm(direction) < 1e-8
        ):
            raise ValueError("toward_xy is a finite nonzero pouring direction in the shoulder frame")
    else:
        direction = lean if np.linalg.norm(lean) > 0.08 else (dst.center - src.center)[:2]
    return unit(np.r_[direction, 0.0])


def geometry(src, dst, toward):
    lip = src.low_edge(toward)
    gap = (lip - dst.center) @ dst.normal
    impact = lip - UP * gap / dst.normal[2]
    # Minimum normal clearance over the entire source rim, including its high-side sweep.
    clearance = (src.center - dst.center) @ dst.normal - src.radius * np.linalg.norm(
        np.cross(src.normal, dst.normal)
    )
    return lip, impact, float(clearance)


def alignment(frame, views, rings):
    src, dst = rings["source"], rings["receiver"]
    if dst.normal[2] < 0.4:
        return {"alignment_status": "receiver_too_steep"}
    toward = pour_direction(src, dst)
    lip, impact, clearance = geometry(src, dst, toward)
    flow = (
        measure_stream(frame, views, lip, impact, dst)
        if lip[2] > impact[2]
        else {"status": "unresolved", "inspectable_views": [], "trace_views": []}
    )
    return {
        "alignment_status": "measured",
        "low_lip_xyz": lip.tolist(),
        "gravity_impact_xyz": impact.tolist(),
        "gravity_offset_m": float(np.linalg.norm(impact - dst.center)),
        "rim_clearance_m": clearance,
        "stream": flow,
    }


def turn_target(tip, rotation, source, toward, angle):
    """Pivot about the low pouring edge, including its migration as the vessel rolls."""
    delta = Rotation.from_rotvec(np.cross(UP, toward) * np.deg2rad(angle))
    turned = Ring(tip + delta.apply(source.center-tip), delta.apply(source.normal), source.radius)
    return tip + source.low_edge(toward) - turned.low_edge(toward), delta * rotation


def check_finger_path(frame, arm, dst, reading, description, tip, rotation):
    other = "right" if arm == "left" else "left"
    receiver = ReceiverWall(dst, reading["receiver"]["uncertainty_m"], wrist(frame, other)[0],
                            template_profile(description))
    start = hand_pose(frame.wrists[arm])
    return finger_sweep(receiver, start, (tip, rotation, start[2]))


def next_turn_clearance(frame, arm, src, dst, reading, description, toward):
    tip, rotation = wrist(frame, arm)
    tip, rotation = turn_target(tip, rotation, src, toward, 3.)
    return check_finger_path(frame, arm, dst, reading, description, tip, rotation)


def pour_window(frame, rings, reading, description):
    src, dst = rings["source"], rings["receiver"]
    toward = pour_direction(src, dst)
    window = landing_window(reading, dst, reading["gravity_impact_xyz"], reading["rim_clearance_m"])
    if np.linalg.norm(toward) < .9:
        return {**window, "decision": "choose_pouring_direction"}
    fingers = next_turn_clearance(frame, reading["source_arm"], src, dst, reading, description, toward)
    if fingers["status"] == "blocked":
        decision = "withdraw_or_change_approach"
    elif fingers["status"] == "retreat":
        decision = "only_clearance_increasing_motion_reobserve"
    elif (reading["alignment_status"] != "measured" or window["effective_radius_m"] <= 0
          or frame.wrists[reading["source_arm"]]["gripper_opening"] > .95
          or any(reading[n].get("grasp_state") == "relocalize" for n in ("source", "receiver"))):
        decision = "reobserve"
    elif not window["height_ok"]:
        decision = "adjust_height"
    elif window["inside"]:
        decision = "start_small_tilt"
    else:
        decision = "move_landing_point_inside"
    return {**window, "next_turn_deg": 3., "finger_sweep": fingers, "decision": decision}


class TiltServo:
    def __init__(self, motion):
        self.motion = motion
        self.backend = motion.backend
        self.undo = None
        self.flow_seen = False
        self.continuity = None

    def step(self, delta_deg=3.0, toward_xy=None, clearance_m=None):
        if (
            isinstance(delta_deg, bool)
            or not isinstance(delta_deg, (float, int))
            or not np.isfinite(delta_deg)
            or abs(delta_deg) > 5
        ):
            raise ValueError("delta_deg must be between -5 and 5; zero aligns without tilting")
        if clearance_m is not None and (
            isinstance(clearance_m, bool)
            or not isinstance(clearance_m, (float, int))
            or not np.isfinite(clearance_m)
            or not 0.004 <= clearance_m <= 0.10
        ):
            raise ValueError("clearance_m must be between 0.004 and 0.10 m")
        backend = self.backend
        tracker = backend.sight.rims
        start = backend.tick

        def observe():
            try:
                return tracker.refresh(backend.frame)
            except (OSError, RuntimeError, TransportError) as exc:
                return {
                    "ready": False,
                    "status": "vision_unavailable",
                    "detail": type(exc).__name__,
                    "tick": backend.tick,
                }

        reading = observe()
        track_key = (tracker.config, tracker.revision)
        same_episode = tracker.config is not None and tracker.config[0] == backend.frame.episode
        if not same_episode or self.continuity != (track_key, start):
            self.undo = None
            self.flow_seen = False

        def finish(status, **fields):
            self.continuity = (track_key, backend.tick)
            before = {
                key: reading[key]
                for key in ("status", "gravity_offset_m", "rim_clearance_m", "stream")
                if key in reading
            }
            for role in ("source", "receiver"):
                if role in reading:
                    before[role + "_status"] = reading[role].get("status")
            return dict(
                status=status,
                from_tick=start,
                tick=backend.tick,
                executed=backend.tick - start,
                before=before,
                **fields,
            )

        def undo(reason):
            if (self.undo is None or self.undo[0] != (track_key, backend.tick) or backend.closed
                    or (tracker.config, tracker.revision) != track_key):
                return finish("held", reason=reason)
            _, arm, old_tip, old_rot = self.undo
            self.undo = None
            back = self.motion.move_pose(old_tip, arm, 0, old_rot, "tilt_backoff")
            post = None if backend.closed else observe()
            status = (
                "episode_ended"
                if backend.closed
                else ("backed_off" if back["reached"] else "motion_incomplete")
            )
            return finish(status, reason=reason, recovery=back, after=post)

        from_gripper = reading.get("alignment_status") == "wrist_prediction"
        if not reading["ready"] or (not from_gripper and reading.get("alignment_status") != "measured"):
            return undo(reading["status"] if not reading["ready"] else reading["alignment_status"])
        if any(reading[role].get("grasp_state") == "relocalize" or
               (from_gripper and "anchor_tick" not in reading[role]) for role in ("source", "receiver")):
            return finish("held", reason="verify_grasp_and_relocalize")
        src, dst = tracker.rings["source"], tracker.rings["receiver"]
        arm = reading["source_arm"]
        tip, rot = wrist(backend.frame, arm)
        if backend.frame.wrists[arm]["gripper_opening"] > 0.95:
            return finish("held", reason="source_gripper_open")
        toward = pour_direction(src, dst, toward_xy)
        if np.linalg.norm(toward) < 0.9:
            return finish("held", reason="supply_toward_xy")
        if np.linalg.norm(src.normal[:2]) > 0.20 and np.dot(unit(src.normal[:2]), toward[:2]) < 0.65:
            return finish("held", reason="pour_direction_disagrees_with_source_lean")
        lip, predicted, clearance = geometry(src, dst, toward)
        error = reading["source"]["uncertainty_m"] + reading["receiver"]["uncertainty_m"]
        usable = reading["receiver"]["usable_radius_m"]
        window = landing_window(reading, dst, predicted, clearance, clearance_m)
        desired = window["nominal_height_m"]
        flow = reading["stream"]
        observed = flow["status"] == "observed"
        if from_gripper:
            # Occlusion permits only a short translation. Require both rims in RGB for pouring.
            if self.flow_seen or self.undo is not None or observed or src.normal[2] < 0.75 or delta_deg < 0:
                return undo("reobserve_before_tilting")
            if error >= usable or clearance < -error:
                return finish("held", reason="reobserve_clearance_or_aperture")
            shift = np.zeros(3)
            if clearance < error + 0.004:
                shift[2] = (error + 0.004 - clearance) / dst.normal[2]
            else:
                shift[:2] = window["horizontal_correction_m"]
            if np.linalg.norm(shift[:2]) < .001 and not window["height_ok"] and clearance >= error + .004:
                shift[2] = (desired - clearance) / dst.normal[2]
            length = np.linalg.norm(shift)
            if length < 0.001:
                return finish("held", reason="aligned_reobserve_before_tilting")
            shift *= min(1.0, 0.003 / length)
            result = self.motion.move_pose(tip + shift, arm, 0, rot, "wrist_align")
            post = None if backend.closed else observe()
            if result.get("collision"):
                return finish("held", reason=result["reason"], motion=result, after=post)
            if result.get("grasp_invalidated"):
                return finish("held", reason="relocalize_after_grasp_change", motion=result, after=post)
            return finish("wrist_align" if result["reached"] else "motion_incomplete", delta_deg=0.0,
                          translation_m=shift.tolist(), motion=result, after=post)
        if src.normal[2] > 0.9 and not observed:
            self.flow_seen = False
        self.flow_seen |= observed
        margin = window["usable_margin_m"]
        if window["effective_radius_m"] <= 0 and not observed:
            return undo("localization_uncertainty_exceeds_aperture")
        if np.linalg.norm((lip - dst.center)[:2]) > max(0.10, 5 * dst.radius) or abs(clearance) > 0.14:
            return finish("held", reason="preposition_above_receiver", rim_clearance_m=clearance)
        if clearance < -error:
            return finish("held", reason="source_rim_below_opening_reposition")
        unknown_flow = not observed and (
            self.flow_seen or (src.normal[2] < 0.65 and flow["status"] == "unresolved")
        )
        action = float(delta_deg)
        mode = "tilt" if action > 0 else ("reduce_tilt" if action < 0 else "align")
        if (unknown_flow or (observed and margin < 0)) and action >= 0:
            if self.undo is not None:
                return undo("stream_lost_or_at_edge")
            # A newly acquired, already tilted bottle can be returned towards vertical using its current geometry.
            action = -min(3.0, float(np.degrees(np.arccos(np.clip(src.normal[2], -1, 1)))))
            mode = "reduce_tilt"
        elif action > 0 and (not window["inside"] or not window["height_ok"]):
            action, mode = 0.0, "align"
        if action < 0:
            action = max(action, -float(np.degrees(np.arccos(np.clip(src.normal[2], -1, 1)))))
        delta = Rotation.from_rotvec(np.cross(UP, toward) * np.deg2rad(action))
        target_tip, target_rotation = turn_target(tip, rot, src, toward, action)
        shift_xy = np.asarray(window["horizontal_correction_m"])
        if clearance < error:
            shift_xy = np.zeros(2)
        shift_xy = shift_xy * min(1.0, 0.007 / max(np.linalg.norm(shift_xy), 1e-12))
        height_change = 0. if window["height_ok"] else desired - clearance
        shift_z = np.clip((height_change - shift_xy @ dst.normal[:2]) / dst.normal[2], -.006, .006)
        new_tip = target_tip + np.r_[shift_xy, shift_z]
        if not action and np.linalg.norm(new_tip-tip) < .0001 and window["inside"] and window["height_ok"]:
            fingers = next_turn_clearance(backend.frame, arm, src, dst, reading, tracker.config[2], toward)
            return finish("aligned" if fingers["status"] == "clear" else "held",
                          reason="within_landing_area" if fingers["status"] == "clear" else "fingers_approach_receiver",
                          finger_sweep=fingers)
        # Check the predicted rim sweep at the intermediate and final wrist orientations.
        for fraction in (0.5, 1.0):
            partial = Rotation.from_rotvec(delta.as_rotvec() * fraction)
            swept = Ring(
                tip + (new_tip - tip) * fraction + partial.apply(src.center - tip),
                partial.apply(src.normal),
                src.radius,
            )
            if geometry(swept, dst, toward)[2] < min(clearance, error) - 0.0005:
                return finish("held", reason="insufficient_rim_clearance")
        fingers = check_finger_path(backend.frame, arm, dst, reading, tracker.config[2], new_tip, target_rotation)
        if fingers["status"] == "blocked":
            return finish("held", reason="fingers_approach_receiver", pour_path=fingers,
                          next_action="Withdraw towards the last clear pose and change height or approach.")
        previous_undo = self.undo
        self.undo = None
        result = self.motion.move_pose(new_tip, arm, 0, target_rotation, "tilt_step")
        if result.get("collision"):
            return finish("held", reason=result["reason"], motion=result)
        if backend.closed:
            return finish("episode_ended", motion=result)
        if result.get("grasp_invalidated"):
            return finish("held", reason="relocalize_after_grasp_change", motion=result, after=observe())
        if action > 0 and backend.tick > start:
            self.undo = ((track_key, backend.tick), arm, tip, rot)
        elif action == 0 and previous_undo is not None and self.flow_seen:
            _, old_arm, old_tip, old_rot = previous_undo
            if old_arm == arm and np.linalg.norm(new_tip - old_tip) < 0.020:
                self.undo = ((track_key, backend.tick), arm, old_tip, old_rot)
        post = observe()
        if not result["reached"]:
            if self.undo is not None:
                return {**undo("incomplete_tilt"), "motion": result, "trigger": post}
            return finish("motion_incomplete", motion=result, after=post)
        if action > 0:
            reason = None
            if not post["ready"] or post.get("alignment_status") != "measured":
                reason = "rim_lost_after_tilt"
            else:
                next_flow = post["stream"]
                self.flow_seen |= next_flow["status"] == "observed"
                if next_flow["status"] == "observed":
                    remaining = (
                        post["receiver"]["usable_radius_m"]
                        - next_flow["offset_m"]
                        - next_flow["half_width_m"]
                        - next_flow["uncertainty_m"]
                        - post["receiver"]["uncertainty_m"]
                        - post["source"]["uncertainty_m"]
                    )
                    if remaining < 0:
                        reason = "stream_at_edge_after_tilt"
                elif self.flow_seen or (
                    tracker.rings["source"].normal[2] < 0.65 and next_flow["status"] == "unresolved"
                ):
                    reason = "stream_unresolved_after_tilt"
                elif (
                    post["gravity_offset_m"]
                    + post["source"]["uncertainty_m"]
                    + post["receiver"]["uncertainty_m"]
                    > post["receiver"]["usable_radius_m"]
                ):
                    reason = "alignment_lost_after_tilt"
                if (
                    post["rim_clearance_m"]
                    < post["source"]["uncertainty_m"] + post["receiver"]["uncertainty_m"]
                ):
                    reason = "rim_clearance_lost_after_tilt"
            if reason:
                return {**undo(reason), "motion": result, "trigger": post}
        elif self.undo is not None and (
            not post["ready"] or post.get("stream", {}).get("status") != "observed"
        ):
            return {**undo("flow_lost_during_correction"), "motion": result, "trigger": post}
        return finish(mode, delta_deg=action, margin_before_m=float(margin), motion=result, after=post)
