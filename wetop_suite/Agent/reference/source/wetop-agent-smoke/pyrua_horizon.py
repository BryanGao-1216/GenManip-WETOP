"""Resume a local mouth-trajectory trial from its acknowledged native commands and observable conversation."""
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation


def read_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


class PourExtension:
    def __init__(self, source, horizon):
        self.source = Path(source).resolve(strict=True)
        self.receipt = json.loads((self.source / "receipt.json").read_text())
        terminal = json.loads((self.source / "local-result.json").read_text())
        endpoint = terminal["episode_result"]
        self.tick = endpoint["episode_steps"]
        if (endpoint["termination_reason"] != "step_limit" or horizon is None or horizon <= self.tick
                or self.receipt.get("stage") != "scored" or self.receipt.get("privileged_observation")
                or self.receipt.get("prior_context_items") or self.receipt.get("pi05_calls")
                or self.receipt.get("provider") != "api.buycode.tech"):
            raise ValueError("Expected a longer requested horizon and a matching local RGB step-limit recording")
        self.calls = read_lines(self.source / "primitives.jsonl")
        self.decisions = read_lines(self.source / "decisions.jsonl")
        self.pour = [r for r in self.calls if r["tool"] == "pour_relative"]
        if (not self.pour or self.pour[-1]["result"]["phase"] != "pouring"
                or self.pour[-1]["result"]["entry_workspace"] != "current" or self.calls[-1]["tick"] != self.tick):
            raise ValueError("This resume adapter restores an active pour aligned in the current receiver workspace")
        self.packets = []
        actions = read_lines(self.source / "actions.jsonl")
        cursor = 0
        for req, ack in zip(actions[::2], actions[1::2], strict=True):
            count = ack["executed"]
            if (req["event"] != "request" or ack["event"] != "ack" or req["mode"] != ack["mode"]
                    or req["start_tick"] != cursor or ack["start_tick"] != cursor
                    or not 0 < count <= len(req["commands"]) or cursor + count != ack["observed_tick"]):
                raise ValueError("Cannot reconstruct a discontinuous action journal")
            self.packets.append((req["mode"], req["commands"][:count]))
            cursor += count
        if cursor != self.tick or self.decisions[-1]["to_tick"] != self.tick:
            raise ValueError("Missing commands or planner decision at the checkpoint")
        self.cursor = 0

    def _advance_to(self, backend, tick):
        while backend.tick < tick:
            mode, commands = self.packets[self.cursor]
            if len(commands) > tick - backend.tick:
                raise ValueError("Physical packet crosses an archived tool boundary")
            ack = backend.advance(commands, mode)
            if ack["episode_ended"] or ack["executed"] != len(commands):
                raise RuntimeError(f"Restore interrupted at {backend.tick}: {ack.get('reason')}")
            self.cursor += 1

    def restore(self, backend, sample, folder):
        from eval_artifacts import write_json
        from pyrua_goal_replay import wrist_changes
        from pyrua_lift2_motion import SLIDER
        from pyrua_relative_pour import PHYSICS_HZ, RelativePour

        pour = backend.motion.relative_pour
        if pour is None:
            pour = backend.motion.relative_pour = RelativePour(backend.motion)
        resets = [i for i, row in enumerate(self.calls) if row["tool"] == "pour_relative"
                  and row["arguments"]["operation"] == "reset"]
        start = resets[-1] if resets else 0
        for index, row in enumerate(self.calls):
            before = backend.tick
            end, name, args, original = row["tick"], row["tool"], row["arguments"], row["result"]
            if end - before != original.get("executed", 0):
                raise ValueError("Missing archived tool motion")
            operation = args.get("operation")
            active = name == "pour_relative" and index >= start
            if name in ("locate", "track_rims", "track_vessel", "track_held_part"):
                getattr(backend.sight, name)(backend.frame, **args)
            if name == "set_gripper" and end > before:
                arm = args["arm"]
                fraction = (args.get("opening") or 1.) if args["gripper"] == -1 else 0.
                backend.sight.rims.command_gripper(before, arm, backend.frame.wrists[arm], SLIDER * fraction)
            if active:
                if operation in ("reset", "register", "status"):
                    feedback = pour.call(**args)
                    if set(feedback["grips"]) != set(original["grips"]):
                        raise RuntimeError(f"Registered RGB openings differ at step {before}")
                elif operation == "align":
                    if pour.entry is None:
                        pour.entry = pour._entry_anchor()
                    if original["phase"] == "ready":
                        # The archived ready acknowledgement did not issue a motion.
                        with patch.object(backend.motion, "move_pose", side_effect=RuntimeError("Alignment drift on restore")):
                            feedback = pour.call(**args)
                        if feedback["phase"] != "ready":
                            raise RuntimeError("Could not reproduce the trajectory entry from the current wrist poses")
                elif operation != "advance":
                    raise ValueError(f"Unsupported active trajectory operation in this archive: {operation}")
            self._advance_to(backend, end)
            if active and operation == "advance" and end > before:
                increment = (end-before)*args["speed"]/PHYSICS_HZ
                if (pour.phase not in ("ready", "pouring") or original["phase"] != "pouring"
                        or abs(pour.time + increment - original["reference_s"]) > 1e-5):
                    raise ValueError("Inconsistent trajectory clock in the archived acknowledgement")
                pour.phase, pour.time = "pouring", original["reference_s"]

        if backend.tick != self.tick or self.cursor != len(self.packets):
            raise RuntimeError("Incomplete native replay")
        current = pour.call("status")
        expected = self.pour[-1]["result"]
        wrist_ref = read_lines(self.source / "frames.jsonl")[-1]["wrists"]
        wrists = wrist_changes(wrist_ref, backend.frame.wrists)
        delta_wrist = {arm: float(1000*np.linalg.norm(np.subtract(
            wrist_ref[arm]["tip_midpoint_nominal"], backend.frame.wrists[arm]["tip_midpoint_nominal"]))) for arm in wrist_ref}
        before = json.loads((self.source / "final-liquid.json").read_text())
        after = sample()
        counts = ("inside_flask", "inside_cylinder_only", "outside_both")
        geometry = {}
        for name, original in before["vessel_poses"].items():
            actual = after["vessel_poses"][name]
            qa,qb = (Rotation.from_quat(v["quaternion_wxyz"], scalar_first=True) for v in (original,actual))
            geometry[name] = dict(position_mm=float(1000*np.linalg.norm(np.subtract(
                original["position"], actual["position"]))), rotation_deg=float(np.degrees((qa.inv()*qb).magnitude())))
        matching_tool = (current["phase"] == expected["phase"] and current["reference_s"] == expected["reference_s"]
                         and set(current["grips"]) == set(expected["grips"])
                         and all(abs(current[k]["center_mm"] - expected[k]["center_mm"]) <= 2
                                 and abs(current[k]["normal_deg"] - expected[k]["normal_deg"]) <= 1
                                 for k in ("source_error","receiver_error")))
        report = dict(from_run=str(self.source), native_packets=self.cursor, native_commands=backend.tick,
                      physics_step=backend.tick, wrist_tip_difference_mm=delta_wrist, wrist_mismatches=wrists,
                      vessel_pose_difference=geometry, original_liquid={k:before[k] for k in counts},
                      reproduced_liquid={k:after[k] for k in counts}, original_phase=expected["phase"],
                      reproduced_phase=current["phase"], trajectory_reference_s=current["reference_s"],
                      reproduced_tool_errors={k:current.get(k) for k in ("source_error","receiver_error")},
                      tool_matched=matching_tool, planner_decisions_restored=len(self.decisions),
                      external_requests_during_prefix=0)
        write_json(folder / "checkpoint-verification.json", report)
        if (wrists or not matching_tool or any(g["position_mm"] > 3 or g["rotation_deg"] > 2 for g in geometry.values())):
            raise RuntimeError("Native action replay diverged; see checkpoint-verification.json")
        return current

    def restore_history(self, planner, public_status, horizon):
        # Previous response IDs used store=False. Rebuild only the original observable exchanges.
        for idx, row in enumerate(self.decisions, 1):
            call_id = f"call_local_resume_{idx}"
            output = row["feedback"]
            if idx == len(self.decisions):
                # The 3500-step evaluator scored its own terminal action. It is a live, partial action here.
                public = {k:public_status[k] for k in ("tick", "phase", "reference_s", "entry_workspace",
                         "duration_s", "source_error", "receiver_error")}
                public.update(executed=self.pour[-1]["result"]["executed"], episode_ended=False)
                output = {"stdout": str(public), "stderr": ""}
            planner.history.extend([
                {"role":"user", "content":json.dumps(row["observation"])},
                {"type":"function_call","call_id":call_id,"name":row["tool"],"arguments":row["arguments"]},
                {"type":"function_call_output","call_id":call_id,"output":json.dumps(output,ensure_ascii=False)},
            ])
        planner.turn = self.decisions[-1]["turn"]
        planner.instructions = (self.source / "instructions.txt").read_text() + (
            f"\n\nThis same local episode has been extended to {horizon} physical steps. "
            f"The last command was acknowledged through step {self.tick}. Continue making decisions from the live views and tool state.")

