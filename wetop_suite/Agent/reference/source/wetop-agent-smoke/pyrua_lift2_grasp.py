"""Per-grasp mouth landmarks from calibrated RGB and measured Lift2 joints."""
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation


def tip_pose(wrist):
    return np.asarray(wrist["tip_midpoint_nominal"]), Rotation.from_quat(
        wrist["quaternion_wxyz"], scalar_first=True
    )


@dataclass
class MouthAnchor:
    center_local: np.ndarray
    normal_local: np.ndarray
    radius: float
    usable_radius: float
    error: float
    sliders: np.ndarray
    command: np.ndarray
    tick: int
    seen: int
    travel: float = 0.

    def geometry(self, wrist):
        tip, rot = tip_pose(wrist)
        return tip + rot.apply(self.center_local), rot.apply(self.normal_local)

    def predict(self, wrist, tick):
        age = tick - self.seen
        # Accumulate travel rather than just comparing endpoints after an out-and-back move.
        if not 0 <= age <= 120 or self.travel > 0.075:
            return None
        center, normal = self.geometry(wrist)
        return dict(status="wrist_predicted", center_xyz=center.tolist(), normal_xyz=normal.tolist(),
                    radius_m=self.radius, usable_radius_m=self.usable_radius,
                    uncertainty_m=self.error + 0.001 + 0.035 * self.travel + age * 0.000012,
                    anchor_tick=self.tick, last_visual_tick=self.seen, travel_m=self.travel)


class GraspMemory:
    def __init__(self):
        self.anchor = None
        self.before_lift = None
        self.load_start = self.previous_pose = None
        self.loaded_motion = False
        self.target = None
        self.steady_sliders = self.steady_since = None
        self.confirm_after = -1
        self.invalid_reason = None

    def invalidate(self, tick, reason):
        self.anchor = self.load_start = self.previous_pose = None
        self.before_lift = None
        self.steady_sliders = self.steady_since = None
        self.loaded_motion = False
        self.confirm_after = tick
        self.invalid_reason = reason

    def pads_steady(self, tick):
        return self.steady_since is not None and tick-self.steady_since >= 10

    def observe(self, tick, wrist, target_m):
        sliders = np.asarray(wrist["sliders_m"])
        tip, rot = tip_pose(wrist)
        self.target = np.asarray(target_m)
        if self.steady_sliders is None or np.max(np.abs(sliders-self.steady_sliders)) > .0005:
            self.steady_sliders = sliders.copy()
            self.steady_since = tick
        # Averages can hide one pad unloading. Compare individual measured sliders in metres.
        if self.anchor is not None and np.max(np.abs(sliders - self.anchor.sliders)) > 0.003:
            self.invalidate(tick, "finger_opening_changed")
            return self.invalid_reason
        if self.anchor is not None and self.previous_pose is not None:
            last_tip, last_rot = self.previous_pose
            self.anchor.travel += float(np.linalg.norm(tip - last_tip) +
                                        np.linalg.norm(self.anchor.center_local) * (rot * last_rot.inv()).magnitude())
        self.previous_pose = (tip, rot)
        # A squeeze stopped by a load followed by a short wrist motion is corroborated
        # by the independent visual measurement before an opening may be attached.
        loaded = (0.025 < wrist["gripper_opening"] < 0.95 and
                  np.mean(sliders - self.target) > 0.0015)
        if not loaded:
            self.load_start = None
            self.loaded_motion = False
        elif self.load_start is None:
            self.load_start = (tick, tip, rot, sliders)
        else:
            start, previous_tip, previous_rot, previous_sliders = self.load_start
            if np.max(np.abs(sliders - previous_sliders)) > 0.002:
                self.load_start = (tick, tip, rot, sliders)
                self.loaded_motion = False
            elif tick - start >= 10 and (np.linalg.norm(tip - previous_tip) >= 0.006 or
                                         (rot * previous_rot.inv()).magnitude() >= np.deg2rad(5)):
                self.loaded_motion = True
        return None

    def trial_pose(self, tick, wrist):
        """Where to look for a mouth after a loaded test move, before a grasp is verified."""
        if self.anchor is not None or not self.loaded_motion or self.load_start is None or self.before_lift is None:
            return None
        seen, old_tip, old_rot, ring, _ = self.before_lift
        if not 0 < tick - seen <= 120 or tick <= self.confirm_after or np.linalg.norm(ring.center - old_tip) > .25:
            return None
        tip, rot = tip_pose(wrist)
        turn = rot * old_rot.inv()
        center = tip + turn.apply(ring.center - old_tip)
        if np.linalg.norm(center - ring.center) < .006:
            return None
        return center, turn.apply(ring.normal)

    def register(self, tick, wrist, ring, reading):
        if self.anchor is not None:
            center, normal = self.anchor.geometry(wrist)
            if (np.linalg.norm(center - ring.center) > max(0.006, self.anchor.error + reading["uncertainty_m"])
                    or normal @ ring.normal < np.cos(np.deg2rad(20))):
                self.invalidate(tick, "vision_disagrees_with_grasp")
                return self.invalid_reason
            self.anchor.seen = tick
            self.anchor.travel = 0.
            return None
        fit = set(reading.get("fit_views", ()))
        if len(fit) < 2 or not set(reading.get("check_views", ())) - fit or reading.get("axis_from_wrist"):
            return None
        tip, rot = tip_pose(wrist)
        current = (tick, tip.copy(), rot, ring, reading["uncertainty_m"])
        if (self.before_lift is None or self.load_start is None
                or tick - self.before_lift[0] > 120):
            self.before_lift = current
            return None
        trial = self.trial_pose(tick, wrist)
        if trial is None or np.linalg.norm(ring.center - tip) > .25:
            return None
        # A squeeze and wrist motion can also happen alongside an object left on the table.
        # Compare independently fitted world-space rims before and after the trial lift.
        _, _, _, old_ring, old_error = self.before_lift
        expected, expected_normal = trial
        error = max(.003, old_error + reading["uncertainty_m"])
        if np.linalg.norm(expected - old_ring.center) < max(.006, error):
            return None
        follow_error = np.linalg.norm(ring.center - expected)
        if (follow_error > error or follow_error + error >= np.linalg.norm(ring.center - old_ring.center)
                or ring.normal @ expected_normal < np.cos(np.deg2rad(20))):
            self.before_lift = current
            return None
        self.anchor = MouthAnchor(rot.inv().apply(ring.center - tip), rot.inv().apply(ring.normal),
                                  ring.radius, reading["usable_radius_m"], reading["uncertainty_m"],
                                  np.asarray(wrist["sliders_m"]).copy(), self.target.copy(), tick, tick)
        self.invalid_reason = None
        return "anchored"
