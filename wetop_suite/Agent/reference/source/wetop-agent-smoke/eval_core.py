"""Native Lift2 action conversion and TokenHub vision decisions for the local WET-OP case."""
import base64
import itertools
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from probe import ARMS, FINGERS, PARTITION, Case, camera_frames

from tokenhub_response import MODEL, complete
SUBSTEPS = 15
HORIZON = 3500


def to_rotation(quat):
    return Rotation.from_quat(quat, scalar_first=True)


class EvalCase(Case):
    """One GenManip episode, with one adapter tick spanning up to 15 physics ticks."""

    max_translation_m = .045
    max_rotation_rad = .30

    def __init__(self, env, cfg):
        super().__init__(env, cfg)
        self.sim_steps = 0
        self.failure = None
        self.terminal_result = None
        self.decision_history = deque(maxlen=6)
        self.gripper_goals = [self.grip(i) for i in range(2)]
        self.video = None

    def base_frame(self, index):
        frame = (self.embodiment.robot_base_left, self.embodiment.robot_base_right)[index]
        position, quat = frame.get_world_pose()
        return np.asarray(position), to_rotation(quat)

    def eef(self):
        local = super().eef()
        out = {}
        for i, name in enumerate(ARMS):
            p, r = self.base_frame(i)
            pose = local[name]
            out[name] = {
                "position": (p + r.apply(pose["position"])).tolist(),
                "quaternion_wxyz": (r * to_rotation(pose["quaternion_wxyz"])).as_quat(scalar_first=True).tolist(),
                "gripper_opening": self.grip(i),
            }
        return out

    def solve(self, targets):
        measured = self.joints().copy()
        there = self.eef()
        goal = measured.copy()
        diagnostics = {}
        grippers = list(self.gripper_goals)
        for i, name in enumerate(ARMS):
            entry = targets[name]
            pos = np.asarray(entry["position"], dtype=float)
            quat = np.asarray(entry["quaternion_wxyz"], dtype=float)
            if pos.shape != (3,) or quat.shape != (4,) or not np.isfinite(np.r_[pos, quat]).all():
                raise ValueError(f"{name} target must be a finite pose")
            if abs(np.linalg.norm(quat) - 1) > 1e-3:
                raise ValueError(f"{name} quaternion must have unit length")
            current = there[name]
            distance = np.linalg.norm(pos - current["position"])
            rotation = (to_rotation(quat) * to_rotation(current["quaternion_wxyz"]).inv()).magnitude()
            change = float(entry.get("gripper", grippers[i]))
            if not 0 <= change <= 1:
                raise ValueError(f"{name} gripper command must be in [0, 1]")
            if distance > .052 or rotation > .355:
                raise ValueError(f"{name} waypoint must be within 5 cm and 0.35 rad")
            if distance > 1e-5 or rotation > 1e-5:
                origin, base = self.base_frame(i)
                local_p = base.inv().apply(pos - origin)
                local_q = (base.inv() * to_rotation(quat)).as_quat(scalar_first=True)
                plan = (self.embodiment.left_planner, self.embodiment.right_planner)[i]
                result = plan.ik_single(np.r_[local_p, local_q], measured[PARTITION[i]])
                if result is None or not np.isfinite(result).all():
                    diagnostics[name] = "ik_unreachable"
                else:
                    goal[PARTITION[i]] = result[:6]
                    diagnostics[name] = "ik_solved"
            else:
                diagnostics[name] = "pose_held"
            goal[FINGERS[i]] = .044 * change
            grippers[i] = change
        return goal, grippers, diagnostics

    def _physics(self, target, observe):
        base_q = np.asarray(self.embodiment.robot.get_joint_positions())[self.embodiment.base_dof_indices].copy()
        base_q[2] = np.rad2deg(base_q[2])
        record = self.video is not None and self.video.due(self.sim_steps + 1)
        obs, score, done, info = self.env.step(
            {"action": target.tolist(), "control_type": "joint_position", "is_rel": False,
             "base_motion": base_q.tolist(), "base_is_rel": False},
            skip_obs=not observe, skip_render=not (observe or record),
        )
        self.sim_steps += 1
        self.score = float(score) if score is not None else self.score
        if info.get("termination_reason"):
            self.failure = info["termination_reason"]
        self.done = bool(done)
        if getattr(self, "physics_observer", None) is not None:
            self.physics_observer()
        if obs is not None:
            self.obs = obs
            self.frames = camera_frames(obs)
        if self.video is not None and (record or self.done):
            if obs is not None:
                frames = self.frames
            else:
                from genmanip.utils.usd_utils import get_eval_camera_data

                if not (observe or record):
                    self.env.scene.world.render()
                frames = {
                    name: data["rgb"] for name, data in
                    get_eval_camera_data(self.env.scene.camera_list).items()
                }
            self.video.capture(self.sim_steps, frames)

    def advance(self, goal, grippers, diagnostics):
        start = self.joints()
        ramp = (start + (goal - start) * ((i + 1) / SUBSTEPS) for i in range(SUBSTEPS))
        self.advance_joint_sequence(ramp, grippers)
        return diagnostics

    def advance_joint_sequence(self, sequence, grippers, *, record_targets=False):
        if self.done:
            raise RuntimeError("Episode has terminated")
        sent = []
        count = min(SUBSTEPS, self.env.num_steps - self.env._step_cnt)
        limits = np.array([.025] * 6 + [.002] * 2 + [.025] * 6 + [.002] * 2)
        for i, proposed in enumerate(itertools.islice(sequence, count)):
            measured = self.joints()
            target = measured + np.clip(proposed - measured, -limits, limits)
            self._physics(target, observe=i == SUBSTEPS - 1)
            if record_targets:
                sent.append(target.tolist())
            if self.done:
                break
        self.steps += 1
        self.gripper_goals = grippers
        if self.done or self.sim_steps % SUBSTEPS:
            self.refresh()
        return sent

    def refresh(self):
        self.env.scene.world.render()
        self.obs = self.env.get_obs()
        self.frames = camera_frames(self.obs)

    def hold_to_terminal(self):
        target = self.joints().copy()
        while not self.done:
            self._physics(target, observe=False)
            if self.sim_steps % 420 == 0:
                print(f"Native hold after planner stop: {self.sim_steps}/{self.env.num_steps}", flush=True)

    def terminal(self, reason):
        if self.terminal_result is not None:
            return self.terminal_result
        final = self.env.post_episode_process({})
        if final is None:
            raise RuntimeError("No GenManip terminal result was returned")
        payload = final["finalize_payload"]
        score = float(final["score"])
        self.terminal_result = {
            "score": score, "task_success": bool(score >= 1 - 1e-6 and not self.failure),
            "completed": self.done, "termination": self.failure or reason,
            "native_steps": self.sim_steps, "adapter_ticks": self.steps,
            "native_metric_score": payload.get("metric_score"),
        }
        return self.terminal_result

    def calibration(self, name):
        cam = self.env.scene.camera_list[name]
        t, q = cam.get_world_pose(camera_axes="ros")
        transform = np.eye(4)
        transform[:3, :3] = to_rotation(q).as_matrix()
        transform[:3, 3] = t
        return np.asarray(cam.get_intrinsics_matrix()), transform


SYSTEM = """
You are operating the two-arm Lift2/R5a in an Isaac Sim laboratory manipulation benchmark. Each
turn has four live views, in the stated order, and measured flange poses in world XYZ metres.
Complete the given task through short visual-feedback motions. For each arm use a world-frame
translation of at most %g cm in norm and a world-frame rotation vector of at most %g radians.
The gripper number is an absolute normalized opening (0 closed, 1 open); null retains the
previous command. Hold the other arm still when needed. World +Z points up. Work above the
surfaces, align the fingers to the vessel before closing, and return objects upright. The tool
control point is the flange, so keep the finger offset visible in the different cameras in mind.
Ground actions in these frames. Calibration matrices refer to +x right, +y down, +z outward
from the camera. Do not guess inaccessible targets; retreat or try another approach when needed.
Reply as one plain JSON object, without markdown, with keys left, right, reason, stop. Each arm
is {"d":[dx,dy,dz],"r":[rx,ry,rz],"g":null}. Reason is one brief English sentence. Set stop
true only when done or when further progress is no longer possible. The simulator evaluates success.
""".strip()


class TokenHub:
    def __init__(self, key, audit):
        self.key = key
        self.audit = Path(audit)
        self.calls = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0}

    def request(self, case, retry_note=""):
        gate = getattr(case, "gate", None)
        captions = list(case.frames)
        content = [{"type": "input_text", "text": json.dumps({
            "task": case.instruction, "physics_steps": case.sim_steps, "horizon": case.env.num_steps,
            "eef": case.eef(), "gripper_goals": case.gripper_goals, "image_order": captions,
            "camera_calibration": {name: [a.round(5).tolist() for a in case.calibration(name)] for name in captions},
            "recent": list(case.decision_history), "feedback": retry_note,
        }, separators=(",", ":"))}]
        for name in captions:
            frame = case.obs[f"video.{name}_view"]["data"]
            content.append({"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(frame).decode("ascii")})
        instructions = SYSTEM % (case.max_translation_m * 100, case.max_rotation_rad)
        if gate is not None:
            from action_gate import GUIDANCE
            instructions += GUIDANCE
            content.append({"type": "input_text", "text": "Previous applied gate state: " + json.dumps(gate.last)})
            for arm, trial in gate.trials.items():
                for view, frame in trial["images"].items():
                    content.extend([{"type": "input_text", "text": f"Before test lift, {arm}, {view}, step {trial['step']}"},
                                    {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(frame).decode("ascii")}])
        action, usage = self.complete(instructions, content)
        with self.audit.open("a") as out:
            out.write(json.dumps({"request": self.calls, "physics_step": case.sim_steps,
                                  "usage": usage, "action": action}, ensure_ascii=False) + "\n")
        return action

    def complete(self, instructions, content, max_output_tokens=1500):
        return complete(self, instructions, content, max_output_tokens)


def targets_from_decision(case, decision):
    if not isinstance(decision.get("reason"), str) or not isinstance(decision.get("stop"), bool):
        raise ValueError("Response needs a reason and boolean stop")
    current = case.eef()
    targets = {}
    for i, name in enumerate(ARMS):
        part = decision[name]
        d = np.asarray(part["d"], dtype=float)
        r = np.asarray(part["r"], dtype=float)
        if d.shape != (3,) or r.shape != (3,) or not np.isfinite(np.r_[d, r]).all():
            raise ValueError("A pose delta must have two finite 3-vectors")
        d *= min(1.0, case.max_translation_m / max(np.linalg.norm(d), 1e-9))
        r *= min(1.0, case.max_rotation_rad / max(np.linalg.norm(r), 1e-9))
        g = case.gripper_goals[i] if part["g"] is None else float(part["g"])
        if not math.isfinite(g) or not 0 <= g <= 1:
            raise ValueError("Gripper must be within [0,1]")
        orientation = Rotation.from_rotvec(r) * to_rotation(current[name]["quaternion_wxyz"])
        targets[name] = {"position": (np.asarray(current[name]["position"]) + d).tolist(),
                         "quaternion_wxyz": orientation.as_quat(scalar_first=True).tolist(),
                         "gripper": g}
    return targets
