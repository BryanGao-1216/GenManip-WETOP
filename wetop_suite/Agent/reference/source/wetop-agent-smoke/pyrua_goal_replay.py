"""Replay saved tool calls only while their recorded motion and feedback still match."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from pyrua_lift2_motion import ANGLE_TOL, POS_TOL


# These two methods account for all physical steps in the supported recordings.
MOTIONS = {"move_to", "set_gripper"}
OBSERVATIONS = {"locate", "track_rims", "track_vessel", "back_project"}


def rows(path):
    with path.open() as stream:
        yield from map(json.loads, stream)


def outcome(reply):
    keys = ("reason", "reached", "status", "ready")
    result = {key: reply[key] for key in keys if key in reply}
    # A single SAM silhouette can set found=True even when the tool explicitly
    # rejects its identity and returns no usable 3-D point.
    if "found" in reply and not (reply.get("status") == "reobserve" and reply.get("center_xyz") is None):
        result["found"] = reply["found"]
    if reply.get("collision"):
        result["collision_pair"] = reply["collision"].get("pair")
    return result


def wrist_changes(expected, actual):
    changed = {}
    for arm in ("left", "right"):
        before, now = expected[arm], actual[arm]
        delta = np.subtract(now["tip_midpoint_nominal"], before["tip_midpoint_nominal"])
        rotation = Rotation.from_quat([np.roll(w["quaternion_wxyz"], -1) for w in (before, now)])
        angle = (rotation[0].inv() * rotation[1]).magnitude()
        slider = float(np.abs(np.subtract(now["sliders_m"], before["sliders_m"])).max())
        values = np.r_[delta, angle, slider]
        if not np.isfinite(values).all():
            raise ValueError("Invalid wrist readback")
        # Use the motion controller's pose tolerances and its 1 mm jaw settling tolerance.
        if np.linalg.norm(delta) > POS_TOL or angle > ANGLE_TOL or slider > .001:
            changed[arm] = dict(delta_xyz_mm=(delta * 1000).round(2).tolist(),
                                rotation_error_deg=round(float(np.degrees(angle)), 2),
                                max_slider_error_mm=round(slider * 1000, 2))
    return changed


def differences(expected_reply, actual_reply, expected_wrists, actual_wrists):
    changes = {}
    old, current = outcome(expected_reply), outcome(actual_reply)
    if old != current:
        changes["outcome"] = {"recorded": old, "current": current}
    for name in ("center_xyz", "xyz"):
        old_point, new_point = expected_reply.get(name), actual_reply.get(name)
        if old_point is None and new_point is None:
            continue
        if old_point is None or new_point is None or not np.linalg.norm(np.subtract(old_point, new_point)) <= POS_TOL:
            changes[name] = {"recorded": old_point, "current": new_point}
    wrists = wrist_changes(expected_wrists, actual_wrists)
    if wrists:
        changes["wrists"] = wrists
    return changes


class RecordedGoals:
    def __init__(self, folder):
        self.folder = Path(folder).resolve(strict=True)
        self.receipt = json.loads((self.folder / "receipt.json").read_text())
        self.calls = list(rows(self.folder / "primitives.jsonl"))
        if not self.calls or any(r["tool"] not in MOTIONS | OBSERVATIONS for r in self.calls):
            raise ValueError("Recording contains calls outside the offline replay adapter")
        if self.receipt.get("pi05_calls") or self.receipt.get("stage") != "scored":
            raise ValueError("Expected a scored recording whose actions are all represented by its tool calls")
        with (self.folder / "frames.jsonl").open() as stream:
            reset = json.loads(next(stream))
        if reset["tick"] != 0:
            raise ValueError("Missing reset wrist readback")
        self.wrists = {0: reset["wrists"]}
        ticks = {r["tick"] for r in self.calls}
        cursor = 0
        for ack in rows(self.folder / "actions.jsonl"):
            if ack["event"] != "ack":
                continue
            if ack["start_tick"] != cursor:
                raise ValueError("Discontinuous action acknowledgements")
            cursor += ack["executed"]
            hold_for_score = ack["mode"] == "hold" and ack["start_tick"] >= self.calls[-1]["tick"]
            if ack["executed"] and ack["mode"] not in MOTIONS and not hold_for_score:
                raise ValueError(f"Unrepresented control mode before the end of replay: {ack['mode']}")
            if cursor in ticks and ack.get("observed_tick") == cursor and ack.get("measured_end"):
                self.wrists[cursor] = ack["measured_end"]
        cursor = 0
        for r in self.calls:
            if r["tick"] - cursor != r["result"].get("executed", 0) or r["tick"] not in self.wrists:
                raise ValueError("Missing physical steps or wrist readback for a recorded tool call")
            cursor = r["tick"]

    def run(self, backend):
        if backend.frame.episode != self.receipt["episode"] or backend.tick != 0:
            raise ValueError("Replay requires the same episode at reset")
        if backend.frame.tick != backend.tick:
            raise ValueError("Unsynchronized reset")
        changes = wrist_changes(self.wrists[0], backend.frame.wrists)
        if changes:
            return self.report(0, backend.tick, {"wrists": changes})
        for index, call in enumerate(self.calls, 1):
            feedback = backend.execute_tool(call["tool"], dict(call["arguments"]))
            if backend.frame.tick != backend.tick:
                return self.report(index, backend.tick, {"readback": "unsynchronized"})
            changes = differences(call["result"], feedback, self.wrists[call["tick"]], backend.frame.wrists)
            if backend.closed and index < len(self.calls):
                changes["worker"] = "closed_before_next_call"
            if changes:
                return self.report(index, backend.tick, changes)
        return self.report(len(self.calls), backend.tick, {})

    def report(self, issued, tick, changes):
        following = self.calls[issued] if issued < len(self.calls) else None
        return dict(status="replan_required" if changes else "matched", source=str(self.folder),
                    calls_executed=issued, total_calls=len(self.calls), live_tick=tick,
                    source_tick=self.calls[issued - 1]["tick"] if issued else 0, differences=changes,
                    next_archived_call=({"index": issued + 1, "tool": following["tool"],
                                         "arguments": following["arguments"]} if following else None),
                    planner_api_calls=0)
