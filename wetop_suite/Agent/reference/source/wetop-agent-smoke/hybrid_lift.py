"""Run native Lift2 joint proposals or GPT corrections on the same observation."""
import base64
import json
import socket
from contextlib import ExitStack

import numpy as np
from buycode_smoke import BuyCode
from eval_artifacts import write_json
from eval_core import SUBSTEPS, to_rotation
from exploration import append
from probe import ARMS, PARTITION
from wetop_cameras import CAMERAS, POLICY_CAMERAS


STUDENT_TASK = ("Use the left arm to pick up the conical flask containing the blue liquid, "
                "lift it upright and hold it steady without spilling.")
REVIEW = """
You are reviewing a local pi0.5 policy's next left-arm joint trajectory. Each preview entry
is its commanded LEFT flange motion from the present pose in world metres and world rotation
vector radians, with normalized finger opening g. These are predictions from robot kinematics.
Review the candidate against the images, task and observed motion. Use mode "accept" to execute
the proposed joint sequence directly if it is a reasonable next move. Use mode "edit" to
replace the sequence with your own left-arm d,r,g command for this interval if a correction is
needed. Include "mode" alongside "reason" and "stop". On accept, omit left and right. On edit
provide the left command; the right arm is parked. Set stop using the usual task criterion.
"""


def stationary():
    return {"d": [0., 0., 0.], "r": [0., 0., 0.], "g": None}


def arm_candidate(case, chunk, index, q0, current):
    """Fit a policy arm trajectory to the same wrist-motion envelope used for a GPT edit."""
    goal = np.asarray(chunk[:, 6*index:6*index+6], dtype=float)
    fingers = np.clip(chunk[:, 12+2*index:14+2*index], 0., .044)
    origin, base = case.base_frame(index)
    planner = (case.embodiment.left_planner, case.embodiment.right_planner)[index]
    rot0 = to_rotation(current["quaternion_wxyz"])
    scale = 1.
    for _ in range(10):
        joints = q0 + scale * (goal - q0)
        moves = []
        for q, finger in zip(joints, fingers, strict=True):
            p, quat = planner.fk_single(q)
            d = origin + base.apply(p) - current["position"]
            r = (base * to_rotation(quat) * rot0.inv()).as_rotvec()
            moves.append(dict(d=d.tolist(), r=r.tolist(), g=float(finger.mean()/.044)))
        translation = max(np.linalg.norm(m["d"]) for m in moves)
        rotation = max(np.linalg.norm(m["r"]) for m in moves)
        ratio = min(1., case.max_translation_m/max(translation, 1e-9),
                    case.max_rotation_rad/max(rotation, 1e-9))
        if ratio >= 1. - 1e-6:
            break
        scale *= .995 * ratio
    else:
        raise ValueError("Could not fit pi0.5 joint chunk into the configured wrist limits")
    return np.column_stack((joints, fingers)), moves, float(scale)


class Lift2Proposals:
    """One seeded local OpenPI rollout and its audited joint-space execution."""

    def __init__(self, folder, address, parked):
        self.folder = folder
        self.address = address
        self.parked = parked
        self.step = None
        self.counts = {"accept": 0, "edit": 0, "stop": 0}
        self.proposals = 0

    def __enter__(self):
        with ExitStack() as resources:
            sock = resources.enter_context(socket.socket(socket.AF_UNIX))
            sock.settimeout(600)
            sock.connect(str(self.address))
            self.stream = resources.enter_context(sock.makefile("rwb"))
            self.identity = json.loads(self.stream.readline())
            write_json(self.folder / "pi05_identity.json", self.identity)
            self.resources = resources.pop_all()
        return self

    def __exit__(self, *_):
        self.resources.close()

    def request_chunk(self, step, state, images, prompt):
        packet = dict(step=step, state=state, images=images, prompt=prompt)
        self.stream.write(json.dumps(packet).encode() + b"\n")
        self.stream.flush()
        reply = json.loads(self.stream.readline())
        chunk = np.asarray(reply["actions"], dtype=float)
        if (reply["step"] != step or reply["index"] != self.proposals
                or chunk.shape != (50, 16) or not np.isfinite(chunk).all()):
            raise RuntimeError("Stale or malformed pi0.5 proposal")
        self.proposals += 1
        return chunk, reply

    def predict_frame(self, frame, instruction):
        state = np.r_[frame.joints, frame.fingers].tolist()
        images = {view: base64.b64encode(frame.png(view)).decode("ascii") for view in frame.policy_views()}
        chunk, _ = self.request_chunk(frame.tick, state, images, instruction)
        return chunk

    def propose(self, case):
        if self.step == case.sim_steps:
            return
        native = case.joints()
        state = np.r_[native[:6], native[8:14], native[6:8], native[14:16]].tolist()
        images = {view: base64.b64encode(case.obs[f"video.{CAMERAS[view]}_view"]["data"]).decode("ascii")
                  for view in POLICY_CAMERAS}
        prompt = case.env.instruction if self.parked is None else STUDENT_TASK
        chunk, reply = self.request_chunk(case.sim_steps, state, images, prompt)
        n = min(SUBSTEPS, case.env.num_steps - case.sim_steps)
        wrists = case.eef()
        arms = ARMS if self.parked is None else ("left",)
        self.arm_moves = {}
        scales, preview, commands = {}, {}, []
        for i, name in enumerate(arms):
            targets, moves, scales[name] = arm_candidate(case, chunk[:n], i, native[PARTITION[i]], wrists[name])
            commands.append(targets)
            self.arm_moves[name] = moves
            preview[name] = [dict(tick=j+1, **{k:np.round(v,5).tolist() for k,v in move.items()})
                             for j,move in enumerate(moves)]
        if self.parked is not None:
            commands.append(np.tile(self.parked, (n, 1)))
        self.sequence = np.column_stack(commands)
        self.moves = self.arm_moves["left"]
        self.step = case.sim_steps
        self.preview = dict(physics_steps=n, first_waypoints_of_chunk=n, total_chunk_length=len(chunk),
                            joint_motion_scale=scales if len(arms) == 2 else round(scales["left"], 5), **preview)
        append(self.folder / "pi05_proposals.jsonl",
               dict(step=self.step, proposal=reply["index"], seconds=reply["seconds"],
                    images=list(images), prompt=prompt, state=state, chunk=reply["actions"],
                    native_joint_targets=self.sequence.tolist(), review=self.preview))

    def execute_accepted(self, case):
        grippers = list(case.gripper_goals)
        for i, name in enumerate(self.arm_moves):
            grippers[i] = self.arm_moves[name][-1]["g"]
        sent = case.advance_joint_sequence(self.sequence, grippers, record_targets=True)
        append(self.folder / "pi05_executed.jsonl",
               dict(start=self.step, end=case.sim_steps, proposal=self.proposals-1,
                    native_servo_targets=sent))
        return {arm: "pi05_native_joint_sequence" if arm in self.arm_moves else "parked_at_initial_joints"
                for arm in ARMS}


class HybridBuyCode(Lift2Proposals, BuyCode):
    record_inputs = True

    def __init__(self, key, folder, effort, address, parked):
        BuyCode.__init__(self, key, folder / "decisions.jsonl", effort=effort)
        Lift2Proposals.__init__(self, folder, address, parked)

    def complete(self, instructions, content, max_output_tokens=3500):
        review = {"type": "input_text", "text": json.dumps({"pi05_proposal": self.preview})}
        return super().complete(instructions + "\n" + REVIEW, [*content, review], max_output_tokens)

    def request(self, case, retry_note=""):
        self.propose(case)
        raw = super().request(case, retry_note)
        mode = raw.get("mode")
        if mode not in ("accept", "edit"):
            raise ValueError("Hybrid decision requires an accept or edit mode")
        if raw.get("stop") is True:
            left = stationary()
        elif mode == "accept":
            left = self.moves[-1]
        else:
            left = raw["left"]
        return dict(mode=mode, left=left, right=stationary(), reason=raw["reason"], stop=raw["stop"])

