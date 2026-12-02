"""Swept-finger checks and fresh, per-hand grasp confirmation for Cartesian tools."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from online_pour_policy import SLIDER
from pyrua_grasp_target import from_silhouettes, from_track, profile_for
from pyrua_lift2_instances import instance_name
from pyrua_lift2_grasp import tip_pose
from pyrua_lift2_collision import SWEEP_ALLOWANCE, pads

def sweep(shape, start, end, table):
    """Minimum target clearance per finger, plus lowest clearance to the support plane."""
    p0, r0, s0 = start
    p1, r1, s1 = end
    turn = (r1 * r0.inv()).as_rotvec()
    travel = np.linalg.norm(p1 - p0) + np.linalg.norm(turn) * 0.16 + np.max(np.abs(s1 - s0))
    samples = max(1, int(np.ceil(travel / 0.003)))
    gaps = np.full(3, np.inf)
    for u in np.linspace(0, 1, samples + 1):
        rot = Rotation.from_rotvec(u * turn) * r0
        tcp = p0 + u * (p1 - p0)
        opening = s0 + u * (s1 - s0)
        for j, mesh in enumerate(pads()):
            offset = [0, (1 if j == 0 else -1) * opening[j], 0]
            points = rot.apply(mesh + offset) + tcp
            gaps[j] = min(gaps[j], float(shape.distance(points).min()))
            gaps[2] = min(gaps[2], points[:, 2].min() - table)
    return gaps


def assess(shape, gaps):
    ok = bool(min(gaps[:2]) > shape.error + SWEEP_ALLOWANCE and gaps[2] > SWEEP_ALLOWANCE)
    return {
        "clear": ok,
        "finger_clearance_m": np.round(gaps[:2], 5).tolist(),
        "table_clearance_m": round(float(gaps[2]), 5),
        "margin_m": round(shape.error + SWEEP_ALLOWANCE, 5),
        "limiting_finger": ("link7", "link8")[int(np.argmin(gaps[:2]))],
    }


def plan_approach(shape, wrist, goal, rotation, table):
    tcp, current = tip_pose(wrist)
    open_sliders = np.full(2, SLIDER)
    start = tcp, current, open_sliders
    end = goal, rotation, open_sliders
    opening = sweep(shape, (tcp, current, np.asarray(wrist["sliders_m"])), start, table)
    opening_check = assess(shape, opening)
    if not opening_check["clear"]:
        return [], {"reason": "opening_path_blocked", "opening": opening_check}
    direct = assess(shape, np.minimum(opening, sweep(shape, start, end, table)))
    report = {"source": shape.source, "checked": ["target", "table"], "direct": direct}
    if direct["clear"]:
        return [goal], report
    # The target pad midpoint determines orientation. Move backwards along the
    # fingers until lateral alignment can take place outside the target.
    forward = rotation.apply([1.0, 0, 0])
    distance = max(2 * SLIDER, 3 * (shape.error + SWEEP_ALLOWANCE))
    for scale in (1.0, 1.5, 2.0):
        pre = goal - forward * distance * scale
        stage = pre, rotation, open_sliders
        clearance = assess(
            shape,
            np.minimum.reduce([opening, sweep(shape, start, stage, table), sweep(shape, stage, end, table)]),
        )
        if clearance["clear"]:
            report.update(pregrasp_xyz=pre.tolist(), via_pregrasp=clearance)
            return [pre, goal], report
    return [], {**report, "reason": "no_clear_finger_path"}


@dataclass
class GraspAttempt:
    episode: str
    description: str
    goal: np.ndarray
    template: str | None
    tracked: bool
    shape: object = None
    ready: bool = False
    reason: str = "approach_incomplete"
    preclose: dict | None = None


class GraspGuard:
    def __init__(self, backend):
        self.backend = backend
        self.pending = {}

    def active(self, arm):
        a = self.pending.get(arm)
        return a if a and a.episode == self.backend.frame.episode else None

    def prefix_conflict(self, action, finger_targets):
        from probe import ARMS, FINGERS, PARTITION

        action = np.asarray(action)
        for index, arm in enumerate(ARMS):
            if not self.active(arm):
                continue
            joints = self.backend.frame.joints.reshape(2, 6)[index]
            if (
                np.max(abs(action[PARTITION[index]] - joints)) > 0.001
                or np.max(abs(action[FINGERS[index]] - finger_targets[2 * index : 2 * index + 2])) > 0.0002
            ):
                return arm
        return None

    def begin(self, arm, description, goal, template):
        body = self.backend.sight.vessels.get(arm)
        tracked = bool(
            body
            and body.episode == self.backend.frame.episode
            and body.prompt
            and instance_name(body.prompt) == instance_name(description)
        )
        # A verified axis anchors a matched CAD template. Other targets use their
        # calibrated silhouettes, including parts of non-vessel instruments.
        a = GraspAttempt(
            self.backend.frame.episode,
            body.prompt if tracked else description,
            goal.copy(),
            template,
            tracked,
        )
        self.pending[arm] = a
        a.shape = self.observe(arm, a)
        return a

    def observe(self, arm, a):
        sight, frame = self.backend.sight, self.backend.frame
        if a.tracked:
            body = sight.vessels[arm]
            if body.prompt != a.description or body.episode != frame.episode:
                return None
            reading = sight.track_vessel(frame, a.description, arm)
            if (
                reading.get("tick") != frame.tick
                or reading.get("carried")
            ):
                return None
            if reading.get("status") != "tracked":
                regions = sight.instance_regions(frame, a.description)
                if (regions and regions["status"] == "located" and reading.get("status") in
                        ("need_mouth_and_base_hints", "insufficient_contour_evidence")):
                    return from_silhouettes(sight, frame, a.description, a.goal)
                return None
            shape = from_track(reading, a.description, a.template)
            if shape is not None or profile_for(a.description, a.template, reading.get("length_m", 0), 0.005):
                return shape
        return from_silhouettes(sight, frame, a.description, a.goal)

    def stop(self, arm, reason, **data):
        a = self.active(arm)
        if a:
            a.ready, a.reason = False, reason
            a.preclose = None
            if reason == "need_fresh_target_geometry":
                regions = self.backend.sight.instance_regions(self.backend.frame, a.description)
                if regions is not None:
                    data["instance_regions"] = regions
                    data["next_observation"] = ("Inspect the graspable section from another angle. "
                                                "Its occupied volume needs independent visible boundaries.")
        return {
            "arm": arm,
            "reached": False,
            "reason": reason,
            "executed": 0,
            "tick": self.backend.tick,
            "episode_ended": self.backend.closed,
            **data,
        }

    def review(self, arm, *, closing, next_pose=None):
        a = self.active(arm)
        if a is None:
            return None
        if closing and not a.ready:
            return self.stop(arm, a.reason)
        shape = self.observe(arm, a)
        if shape is None or a.shape is None or shape.source != a.shape.source:
            return self.stop(arm, "need_fresh_target_geometry")
        drift = np.linalg.norm(shape.anchors - a.shape.anchors, axis=1).max()
        if drift > shape.error + a.shape.error:
            return self.stop(arm, "target_moved", movement_m=round(float(drift), 5))
        wrist = self.backend.frame.wrists[arm]
        tcp, rot = tip_pose(wrist)
        sliders = np.asarray(wrist["sliders_m"])
        if next_pose is not None:
            gaps = sweep(
                shape, (tcp, rot, sliders), (*next_pose, np.full(2, SLIDER)), self.backend.sight.rig.table_z
            )
            clearance = assess(shape, gaps)
            if not clearance["clear"]:
                return self.stop(arm, "next_finger_path_blocked", clearance=clearance)
        if closing:
            pads_xyz = tcp + rot.apply([[0, sliders[0], 0], [0, -sliders[1], 0]])
            gaps = shape.distance(pads_xyz)
            errors = shape.uncertainty_at(pads_xyz)
            if np.linalg.norm(tcp - a.goal) > 0.008 or shape.distance(tcp) > 0 or np.any(gaps <= errors):
                return self.stop(
                    arm,
                    "target_not_between_fingers",
                    pad_clearance_m=gaps.round(5).tolist(),
                    uncertainty_m=errors.round(5).tolist(),
                )
            a.preclose = {
                "tick": self.backend.tick,
                "source": shape.source,
                "target": a.description,
                "pad_clearance_m": gaps.round(5).tolist(),
                "uncertainty_m": errors.round(5).tolist(),
                "max_landmark_displacement_m": round(float(drift), 5),
            }
        return None
