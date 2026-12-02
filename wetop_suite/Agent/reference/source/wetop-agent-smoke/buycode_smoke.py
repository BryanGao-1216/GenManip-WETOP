"""Compare two BuyCode actions on one observation and execute the skill condition."""
import hashlib
import base64
import json
import subprocess
from pathlib import Path

import numpy as np
from eval_artifacts import write_json
from eval_core import ARMS, TokenHub, targets_from_decision
from exploration import append, vessel_poses
from tokenhub_response import complete

SKILL_INTRO = "\nReference notes from earlier trials. Use only if applicable to this frame.\n"
RESET_INSTRUCTION = (" You are continuing the same conversation after an operator scene reset. "
                     "Use past observations and your actions as experience. Control the scene in the final user message.")


def prompt_key(title="请输入 BuyCode API Key（WET-OP 四相机对照测试）"):
    dialog = subprocess.run(["zenity", "--password", "--title=" + title],
                            stdout=subprocess.PIPE, text=True)
    key = dialog.stdout.strip()
    if dialog.returncode or not key or not all(33 <= ord(char) <= 126 for char in key):
        raise ValueError("API key entry was cancelled or empty/invalid")
    return key


def save_inputs(folder, call, instructions, content):
    packet = json.loads(content[0]["text"])
    step = packet["physics_steps"]
    paths = {}
    image_dir = folder / "input_frames" / f"{step:04d}"
    image_dir.mkdir(parents=True, exist_ok=True)
    extra = {}
    images = [item for item in content[1:] if item["type"] == "input_image"]
    for item in (item for item in content[1:] if item["type"] == "input_text"):
        extra.update(json.loads(item["text"]))
    for name, item in zip(packet["image_order"], images, strict=True):
        path = image_dir / f"{name}.jpg"
        if not path.exists():
            path.write_bytes(base64.b64decode(item["image_url"].split(",", 1)[1], validate=True))
        paths[name] = str(path.relative_to(folder))
    row = dict(request=call, step=step, instructions=instructions, observation=packet, images=paths, **extra)
    append(folder / "model_inputs.jsonl", row)
    return row


class BuyCode(TokenHub):
    record_inputs = False

    def __init__(self, key, audit, *, effort="medium", skill="", timeout_s=95, retry_history=None):
        super().__init__(key, audit)
        self.effort = effort
        self.skill = skill
        self.timeout_s = timeout_s
        self.grasp_state = None
        self.tactile = None
        self.retry_history = retry_history

    def complete(self, instructions, content, max_output_tokens=3500):
        if getattr(self, "rgb_sam", None) is not None:
            from sam3_rgb import GUIDANCE
            content = self.rgb_sam.prepare_request(content)
            instructions += GUIDANCE
        if self.grasp_state is not None:
            content = [*content, {"type": "input_text", "text": json.dumps({"simulator_ground_truth": self.grasp_state}, separators=(",", ":"), allow_nan=False)}]
            instructions += " Current simulator_ground_truth measurements are available alongside the camera views."
        if self.tactile is not None:
            content = [*content, {"type": "input_text", "text": json.dumps({"tactile": self.tactile}, separators=(",", ":"), allow_nan=False)}]
            instructions += (" Each hand has two virtual whole-finger normal load sensors called link7 and link8. "
                             "now_N is the load on the latest physics step and peak_N is the peak since the last observation, "
                             "in newtons estimated from contact impulse per physics timestep. loaded_steps counts steps "
                             "with contact in this interval. At step zero no sample has been taken. Any surface can register.")
        # Hash the actual serialized user input to verify that both conditions match.
        self.input_hash = hashlib.sha256(json.dumps(content).encode()).hexdigest()
        self.image_count = sum(item["type"] == "input_image" for item in content)
        if self.image_count != 4:
            raise ValueError("Expected four camera images")
        instructions += (" Explain the visual basis for this action and name one observable "
                         "check to make after it, in the reason field.")
        if self.skill:
            instructions += SKILL_INTRO + self.skill
        if self.retry_history is not None:
            instructions += RESET_INSTRUCTION
        previous = ()
        if self.grasp_state is not None or self.tactile is not None or self.record_inputs:
            self.last_model_input = save_inputs(self.audit.parent, self.calls + 1, instructions, content)
        if self.retry_history is not None:
            previous = self.retry_history.before_request(self.calls + 1, self.last_model_input["step"])
        return complete(self, instructions, content, max_output_tokens, self.effort, host="api.buycode.tech",
                        model="gpt-6-astra", proxy=("127.0.0.1", 7897),
                        extra_headers={"x-openai-actor-authorization": "local-image-extension"}, timeout_s=self.timeout_s,
                        previous_messages=previous)


def run(case, key, folder):
    planner = BuyCode(key, folder / "decisions.jsonl")
    skill = (Path.home() / ".codex/skills/wetop-lift2-body/SKILL.md").read_text()
    trials = {}
    for name, planner.skill in (("baseline", ""), ("with_skill", skill)):
        action = planner.request(case)
        targets = targets_from_decision(case, action)
        for arm in ARMS:
            part = action[arm]
            for field, limit in (("d", .045), ("r", .30)):
                vector = part[field]
                if any(type(v) not in (float, int) for v in vector) or np.linalg.norm(vector) > limit + 1e-8:
                    raise ValueError(f"{name}: {arm}.{field} exceeds the action contract")
            if part["g"] is not None and type(part["g"]) not in (float, int):
                raise ValueError(f"{name}: invalid gripper value")
        trials[name] = dict(action=action, input_sha256=planner.input_hash, images=planner.image_count)
    if trials["baseline"]["input_sha256"] != trials["with_skill"]["input_sha256"]:
        raise RuntimeError("Paired inputs differ")
    before, vessels_before = case.eef(), vessel_poses(case)
    diagnostics = []
    if not action["stop"]:
        for _ in range(4):
            goal, grippers, feedback = case.solve(targets)
            case.advance(goal, grippers, feedback)
            diagnostics.append(feedback)
            if case.done:
                break
    from PIL import Image
    (folder / "after").mkdir()
    for view, frame in case.frames.items():
        Image.fromarray(frame).save(folder / "after" / f"{view}.png")
    result = dict(model="gpt-6-astra", effort="medium", images=list(case.frames), trials=trials,
                  skill_sha256=hashlib.sha256(skill.encode()).hexdigest(), steps=case.sim_steps,
                  before=before, after=case.eef(), vessels_before=vessels_before, vessels_after=vessel_poses(case),
                  ik=diagnostics, usage=planner.usage)
    write_json(folder / "comparison.json", result)
    return result
