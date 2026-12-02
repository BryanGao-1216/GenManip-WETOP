"""Wrist-camera viewpoint selection and single-step RGB visual alignment."""
from itertools import product

import numpy as np

from probe import ARMS, PARTITION
from pyrua_lift2_grasp import tip_pose
from pyrua_lift2_collision import loaded_jaw
from pyrua_lift2_motion import TIP
from pyrua_lift2_multiview import native_point, part_centers, reprojection


def grip_evidence(motion, arm):
    frame = motion.backend.frame
    wrist = frame.wrists[arm]
    sliders = np.asarray(wrist["sliders_m"])
    command = motion.finger_targets.reshape(2, 2)[ARMS.index(arm)]
    # A fully closed empty hand has a small mechanical stop offset on this robot.
    squeezed = loaded_jaw(sliders, command)
    hand = motion.backend.sight.rims.hands[arm]
    body = motion.backend.sight.vessels[arm]
    occupied = (squeezed or hand.anchor is not None or body.held is not None or body.carried
                or (motion.grasps is not None and motion.grasps.active(arm) is not None))
    return squeezed, bool(occupied)


def wrist_view(motion, arm, joints, point):
    k, mount, _, (width, height) = motion.backend.sight.rig.cameras[arm]
    tip, rotation = motion.forward(joints, arm)
    camera = tip + rotation.apply(mount[:3, 3] - TIP)
    local = (rotation.inv().apply(point - camera)) @ mount[:3, :3]
    rowcol = None
    if local[2] > .025:
        rowcol = np.array([k[1, 1] * local[1] / local[2] + k[1, 2],
                           k[0, 0] * local[0] / local[2] + k[0, 2]])
    return tip, camera, rowcol, np.array([height, width])


def plan_view(motion, arm, point, reference):
    frame, rig = motion.backend.frame, motion.backend.sight.rig
    i = ARMS.index(arm)
    seed = frame.joints.reshape(2, 6)[i]
    other_tip = np.asarray(frame.wrists[ARMS[1-i]]["tip_midpoint_nominal"])
    start, _, _, _ = wrist_view(motion, arm, seed, point)
    separation = np.linalg.norm(start - point)
    away = point - reference
    if np.linalg.norm(away) < .02:
        return None
    away /= np.linalg.norm(away)
    best = None
    # Shoulder pan and the two wrist axes give a swept set of viewpoints with the
    # elbow near its observed configuration. A small elbow adjustment widens coverage.
    for yaw, elbow, pitch, roll in product((0., -.32, .32, -.62, .62), (0., -.25, .25),
                                          (0., -.35, .35, -.70, .70, -1.0, 1.0), (0., -.30, .30)):
        delta = np.array([yaw, 0., elbow, 0., pitch, roll])
        q = seed + delta
        if np.max(np.abs(delta)) < .05 or np.any(q < motion.limits[0]) or np.any(q > motion.limits[1]):
            continue
        tip, cam, rc, size = wrist_view(motion, arm, q, point)
        if rc is None or np.any(rc < .12 * size) or np.any(rc > .88 * size):
            continue
        bearing = point - cam
        sine = np.linalg.norm(np.cross(away, bearing / np.linalg.norm(bearing)))
        if sine < np.sin(np.deg2rad(15)):
            continue
        score = (np.linalg.norm((rc / size - .5) * 2) + .30 * np.linalg.norm(delta)
                 + .18 * (1 - sine) + .6 * np.linalg.norm(tip - start))
        if best is not None and score >= best[0]:
            continue
        # Check the interpolated finger pad and camera positions against the table,
        # selected part and the stationary hand. Never advance towards a nearby part.
        safe = True
        for t in np.linspace(0, 1, 9):
            pad, camera, _, _ = wrist_view(motion, arm, seed + t * delta, point)
            if (min(pad[2], camera[2]) < rig.table_z + .022 or
                np.linalg.norm(pad - other_tip) < .105 or
                np.linalg.norm(pad - point) < max(.045, min(.10, separation - .001))):
                safe = False
                break
        if safe:
            best = score, q, rc, float(sine)
    return best


def reobserve_part(motion, part, tick, xyz=None, camera="overlook", point_rc=None,
                   height_m=None, arm=None, execute=True):
    backend = motion.backend
    frame, rig = backend.frame, backend.sight.rig
    report = dict(tick=frame.tick, executed=0, part=part)
    if type(tick) is not int or tick != frame.tick:
        return {**report, "reason": "stale_observation"}
    if rig is None or not isinstance(part, str) or not part.strip():
        return {**report, "reason": "need_calibration_and_part_description"}
    views = rig.views(frame)
    if camera not in views or arm not in (*ARMS, None) or type(execute) is not bool:
        raise ValueError("Select a calibrated reference camera and a left or right observing arm")
    if xyz is None:
        if not native_point(views[camera], point_rc) or height_m is None:
            return {**report, "reason": "supply_approximate_xyz_or_pixel_and_height_above_table_m"}
        height = float(height_m)
        if not np.isfinite(height) or height < 0:
            raise ValueError("Expected finite height above the table")
        level = rig.table_z + height
        xy, ok = views[camera].on_plane(*point_rc, level)
        if not ok:
            return {**report, "reason": "reference_ray_misses_search_plane"}
        xyz = [*xy, level]
    point = np.asarray(xyz, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Expected a finite shoulder-frame search position")
    available = [a for a in ARMS if a != camera and (arm is None or arm == a) and a in rig.cameras
                 and rig.cameras[a][2] == a + "_wrist" and not grip_evidence(motion, a)[1]]
    if not available:
        return {**report, "reason": "no_free_independent_wrist_camera"}
    motion.check_kinematics()
    choices = [(a, plan_view(motion, a, point, views[camera].pos)) for a in available]
    choices = [(a, p) for a, p in choices if p is not None]
    if not choices:
        return {**report, "reason": "no_clear_view_in_local_joint_search"}
    arm, (_, joints, rc, sine) = min(choices, key=lambda pair: pair[1][0])
    original, visible = reprojection(views[arm], point)
    report.update(arm=arm, reference_camera=camera, search_xyz=point.tolist(),
                  before_in_frame=visible, before_rc=original.round(1).tolist(),
                  predicted_rc=rc.round(1).tolist(), parallax_deg=float(np.degrees(np.arcsin(min(1., sine)))),
                  status="view_planned", reason="search_projection_only")
    if execute:
        start = frame.tick
        command = motion.joint_command()
        command[PARTITION[ARMS.index(arm)]] = joints
        ack = motion.send(command, "reobserve_part")
        report.update(tick=backend.tick, executed=backend.tick - start)
        if ack.get("collision") or ack.get("grasp_invalidated"):
            return {**report, **ack, "status": "stopped"}
        if ack.get("measured") is None or ack.get("episode_ended"):
            return {**report, "status": "stopped", "reason": "no_current_observation_or_episode_ended"}
        pixel, visible = reprojection(rig.views(backend.frame)[arm], point)
        report.update(status="inspect_current_rgb" if visible else "reobserve", projected_rc=pixel.round(1).tolist(),
                      in_frame=visible, reason="select_part_in_new_images")
    return report


def align_two_view(motion, source, receiver, hints, tick, source_arm="left", execute=False):
    backend = motion.backend
    frame = backend.frame
    result = dict(tick=frame.tick, executed=0, status="reobserve")
    if execute:
        result["ready_to_tilt"] = False
    if type(tick) is not int or tick != frame.tick:
        return {**result, "reason": "stale_observation"}
    if source_arm not in ARMS or type(execute) is not bool:
        raise ValueError("Choose a left or right moving arm and a boolean execute flag")
    if backend.sight.rig is None:
        return {**result, "reason": "missing_calibration"}
    gripper = source == "gripper"
    descriptions = {"receiver": receiver} if gripper else {"source": source, "receiver": receiver}
    centers = part_centers(backend.sight, frame, descriptions, hints)
    result["centers"] = centers
    if execute and not gripper:
        rims = backend.sight.rims
        reading = rims.report or {}
        if (reading.get("tick") == tick and reading.get("ready") and "gravity_impact_xyz" in reading
                and set(rims.rings) == {"source", "receiver"}
                and rims.config == (frame.episode, source, receiver, source_arm)):
            from pyrua_lift2_pour import pour_window
            window = pour_window(frame, rims.rings, reading, receiver)
            for role, fit in centers.items():
                if fit["center_xyz"] is not None:
                    discrepancy = np.linalg.norm(np.asarray(fit["center_xyz"])-rims.rings[role].center)
                    if discrepancy > fit["uncertainty_m"] + reading[role]["uncertainty_m"]:
                        return {**result, "reason": "clicks_disagree_with_current_rims"}
            result.update(pour_window=window, status=window["decision"])
            if not all(grip_evidence(motion, a)[0] for a in ARMS):
                return {**result, "status": "reobserve", "reason": "need_two_measured_grip_loads"}
            if window["decision"] in ("adjust_height", "move_landing_point_inside"):
                return {**result, **motion.align_openings(max_steps=1)}
            return {**result, "reason": "use_landing_and_finger_clearance",
                    "ready_to_tilt": window["decision"] == "start_small_tilt"}
    if any(fit["center_xyz"] is None for fit in centers.values()):
        return {**result, "reason": "insufficient_independent_views"}
    wrist = frame.wrists[source_arm]
    tip, rotation = tip_pose(wrist)
    origin = tip if gripper else np.array(centers["source"]["center_xyz"])
    target = np.array(centers["receiver"]["center_xyz"])
    offset = target - origin
    distance = float(np.linalg.norm(offset[:2]))
    uncertainty = sum(c["uncertainty_m"] for c in centers.values())
    result.update(status="coarse_estimate", frame="shoulder_midpoint", target_minus_source_xyz_m=offset.tolist(),
                  horizontal_offset_m=distance,
                  source_height_above_target_m=float(-offset[2]), uncertainty_m=uncertainty)
    if not execute:
        return result
    other = ARMS[1 - ARMS.index(source_arm)]
    if gripper:
        if wrist["gripper_opening"] < .8 or grip_evidence(motion, source_arm)[1]:
            return {**result, "reason": "open_free_gripper_required"}
    elif not all(grip_evidence(motion, a)[0] for a in (source_arm, other)):
        return {**result, "reason": "need_two_measured_grip_loads"}
    # At low clearance, stop outside the part, including geometric uncertainty.
    stop = max(.003, uncertainty)
    if not gripper:
        from pyrua_lift2_pour_path import template_profile
        profiles = [template_profile(part) for part in (source, receiver)]
        if all(profiles):
            stop = uncertainty + sum(min(p["radii_m"][0], p["radii_m"][-1]) for p in profiles)
    if -offset[2] < uncertainty + (.035 if gripper else .055):
        stop = max(stop, (.035 if gripper else .065) + uncertainty)
    length = min(.003, distance - stop)
    if length < .001:
        return {**result, "reason": "at_coarse_standoff_inspect_clearance"}
    step = np.r_[offset[:2] * length / distance, 0.]
    ack = motion.move_pose(tip + step, source_arm, 0, rotation, "align_two_view")
    if ack.get("collision"):
        return {**result, **ack, "status": "reobserve"}
    actual = tip_pose(backend.frame.wrists[source_arm])[0] - tip
    tracked = bool(ack.get("reached") and np.linalg.norm(actual - step) <= .0015 and
                   np.dot(actual, step) >= .4 * length ** 2)
    return {**result, "status": "reobserve", "reason": "fresh_pixels_required" if tracked else "step_not_verified",
            "tick": backend.tick, "executed": ack.get("executed", 0), "command_m": step.tolist(),
            "measured_tcp_change_m": actual.tolist(), "motion_verified": tracked}
