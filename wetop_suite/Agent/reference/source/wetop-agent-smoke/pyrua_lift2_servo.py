"""Closed-loop small translations and measured placement, using live body/hand observations."""
import numpy as np
from scipy.spatial.transform import Rotation

from pyrua_lift2_pour import geometry, next_turn_clearance, pour_direction
from pyrua_lift2_pour_path import landing_window
from pyrua_lift2_rims import UP, unit, wrist


def step_vector(vector, limit=.003):
    return vector * min(1., limit / max(1e-12, np.linalg.norm(vector)))


def support(read):
    if read.get("status") != "tracked":
        return "need_mouth_and_base"
    if read["tilt_deg"] > 4.0:
        return "vessel_tilted"
    if any(read[n].get("inferred_from") or len(read[n]["views"]) < 2
           or read[n]["uncertainty_m"] > .006 for n in ("mouth", "base")):
        return "uncertain_support"
    gap = read["base_gap_m"]
    # The tracked contour sits above the contact face. The rest reference is measured
    # visually at initialization; an uncalibrated foot must meet a tighter plane test.
    tolerance = .003 if read["rest_reference"] else .002
    if not -tolerance <= gap <= tolerance:
        return "base_above_table" if gap > 0 else "base_below_estimated_plane"
    return None


def stationary(a, b):
    return (b["tick"] > a["tick"] and
            all(np.linalg.norm(np.subtract(a[n]["center_xyz"], b[n]["center_xyz"])) <= .0025
                for n in ("mouth", "base")) and
            np.dot(a["axis_xyz"], b["axis_xyz"]) >= np.cos(np.deg2rad(1.5)))


class VisualServo:
    def __init__(self, motion):
        self.motion = motion
        self.backend = motion.backend
        self.event_sink = None

    def log(self, operation, **fields):
        if self.event_sink:
            self.event_sink(dict(operation=operation, tick=self.backend.tick, **fields))

    def align(self, max_steps=12, toward_xy=None):
        if type(max_steps) is not int or not 1 <= max_steps <= 32:
            raise ValueError("max_steps must be 1..32")
        b = self.backend
        rims = b.sight.rims
        start = b.tick
        steps = 0
        offset = clearance = None
        def finish(status, reason=None):
            result = dict(from_tick=start, tick=b.tick, status=status, reason=reason, steps=steps,
                          executed=b.tick-start, gravity_offset_m=offset, rim_clearance_m=clearance)
            self.log("align_openings", **{k:v for k,v in result.items() if k!="tick"})
            return result
        while not b.closed:
            reading = rims.refresh(b.frame)
            if not reading.get("ready") or reading.get("alignment_status") not in ("measured", "wrist_prediction"):
                return finish("held", reading.get("status", "reobserve"))
            if any("anchor_tick" not in reading[n] or reading[n].get("grasp_state") == "relocalize"
                   for n in ("source", "receiver")):
                return finish("held", "verify_both_grasps")
            src, dst = rims.rings["source"], rims.rings["receiver"]
            arm = reading["source_arm"]
            if dst.normal[2] < .4:
                return finish("held", "reposition_before_alignment")
            toward = pour_direction(src, dst, toward_xy)
            if np.linalg.norm(toward) < .9:
                return finish("held", "supply_toward_xy")
            lip, hit, clearance = geometry(src, dst, toward)
            window = landing_window(reading, dst, hit, clearance)
            offset = window["offset_m"]
            error = reading["source"]["uncertainty_m"] + reading["receiver"]["uncertainty_m"]
            if window["effective_radius_m"] <= 0 or clearance < -error:
                return finish("held", "uncertain_aperture_or_intersecting_rims")
            if np.linalg.norm((lip-dst.center)[:2]) > .14 or abs(clearance) > .14:
                return finish("held", "preposition_above_receiver")
            desired = window["nominal_height_m"]
            xy = np.asarray(window["horizontal_correction_m"])
            ok_xy, ok_z = window["inside"], window["height_ok"]
            if ok_xy and ok_z:
                description = rims.config[2] if getattr(rims, "config", None) else ""
                sweep = next_turn_clearance(b.frame, arm, src, dst, reading, description, toward)
                if sweep["status"] != "clear":
                    return {**finish("held", "fingers_approach_receiver"), "pour_path": sweep,
                            "next_action": "Withdraw or change the approach before turning."}
                return finish("aligned" if reading["alignment_status"] == "measured" else
                              "aligned_reobserve_before_tilt")
            if src.normal[2] < .65:
                return finish("held", "reduce_tilt_before_translation")
            if steps >= max_steps:
                return finish("step_budget", "refresh_and_continue")
            if clearance < error+.003:
                delta = np.r_[0., 0., (desired-clearance)/dst.normal[2]]
            elif not ok_xy:
                # Follow the inclined receiving plane only as far as the usable aperture.
                delta = np.r_[xy, -xy @ dst.normal[:2]/dst.normal[2]]
            else:
                delta = np.r_[0., 0., (desired-clearance)/dst.normal[2]]
            delta = step_vector(delta)
            tip, rot = wrist(b.frame, arm)
            move = self.motion.move_pose(tip+delta, arm, 0, rot, "align_openings")
            if move.get("collision"):
                return {**finish("held", move["reason"]), "collision": move["collision"],
                        "next_action": move["next_action"]}
            self.log("align_translation", arm=arm, delta_m=delta.tolist(), before_offset_m=offset,
                     before_clearance_m=clearance, reason=move.get("reason"))
            steps += 1
            if move.get("grasp_invalidated") or not move.get("reached"):
                return finish("held", move.get("reason", "motion_incomplete"))
            if not b.closed:
                actual, _ = wrist(b.frame, arm)
                if np.dot(actual-tip, unit(delta)) < min(.0004,.35*np.linalg.norm(delta)):
                    return finish("held", "insufficient_measured_wrist_motion")
        return finish("episode_ended")

    def place(self, arm, opening=1.0, max_steps=18):
        b = self.backend
        if arm not in ("left","right") or type(max_steps) is not int or not 1 <= max_steps <= 40:
            raise ValueError("Choose one arm and a step budget in 1..40")
        if isinstance(opening,bool) or not isinstance(opening,(float,int)) or not 0 < opening <= 1:
            raise ValueError("opening must be a normalized target in (0,1]")
        body = b.sight.vessels[arm]
        start = b.tick
        opened = []
        def finish(status, reason):
            result = dict(status=status, reason=reason, from_tick=start, tick=b.tick, executed=b.tick-start,
                          arm=arm, reached=status in ("released","partially_open"), opening_stages=opened,
                          measured=b.frame.wrists[arm])
            self.log("place_stable", arm=arm, status=status, reason=reason, opening_stages=opened)
            return result
        if not body.prompt or body.episode != b.frame.episode:
            return finish("held","call_track_vessel_with_mouth_and_base")
        def observe():
            return body.observe(b.sight,b.frame,body.prompt,reacquire=False)
        for _ in range(max_steps+1):
            if b.closed:
                return finish("episode_ended","episode_ended")
            r = observe()
            reason = support(r)
            if not reason:
                break
            if r.get("status") != "tracked" or reason not in ("vessel_tilted","base_above_table"):
                return finish("held",reason)
            if _ == max_steps or r["base_gap_m"] > .085 or r["tilt_deg"] > 45:
                return finish("held","bring_vessel_near_table_and_upright")
            tip, rot = wrist(b.frame,arm)
            normal = np.asarray(r["axis_xyz"])
            if reason == "vessel_tilted":
                axis = unit(np.cross(normal, UP))
                turn = Rotation.from_rotvec(axis*np.deg2rad(min(2.,r["tilt_deg"])))
                base = np.array(r["base"]["center_xyz"])
                target = base+turn.apply(tip-base)
            else:
                turn = Rotation.identity()
                target = tip - UP * min(.003, max(0.,r["base_gap_m"]))
            move = self.motion.move_pose(target,arm,0,turn*rot,"place_stable")
            self.log("place_adjust",arm=arm,reason=reason,tilt_deg=r["tilt_deg"],gap_m=r["base_gap_m"])
            if not move.get("reached") or move.get("grasp_invalidated"):
                return finish("held",move.get("reason","motion_incomplete"))
        # Multiple independent physics observations are required before the first opening command.
        reference = r
        for _ in range(2):
            ack = self.motion.send(self.motion.joint_command(),"verify_support")
            if ack.get("collision"):
                return {**finish("held", ack["reason"]), "collision": ack["collision"]}
            if b.closed or ack.get("grasp_invalidated"):
                return finish("held","episode_or_grasp_changed")
            r = observe()
            if support(r) or not stationary(reference,r):
                return finish("held",support(r) or "base_or_mouth_still_moving")
        initial = float(b.frame.wrists[arm]["gripper_opening"])
        if opening <= initial+.005:
            return finish("held","requested_opening_already_reached")
        # Recheck both endpoints with no wrist prior after every partial unload.
        stages = np.linspace(initial, opening, int(np.ceil((opening-initial)/.12))+1)[1:]
        body.carried = True
        for stage in stages:
            ans = self.motion._set_gripper(arm,-1,float(stage))
            if ans.get("collision"):
                return {**finish("held", ans["reason"]), "collision": ans["collision"]}
            opened.append(float(stage))
            if b.closed:
                return finish("episode_ended","episode_ended")
            r = observe()
            bad = support(r)
            if bad or not stationary(reference,r) or not ans.get("reached"):
                self.motion._set_gripper(arm,-1,max(.001,initial))
                return finish("reclosed",bad or "vessel_moved_or_jaw_stalled")
            self.log("supported_opening",arm=arm,fraction=float(stage),gap_m=r["base_gap_m"],tilt_deg=r["tilt_deg"])
        if opening >= .99:
            body.carried = False
            return finish("released","stable_through_full_opening")
        return finish("partially_open","stable_through_requested_opening")
