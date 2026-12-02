"""Compare the upstream Embo-Harness EEF controllers on Lift2 using OpenAI Platform."""
import base64
import hashlib
import http.client
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from buycode_smoke import prompt_key, save_inputs
from buycode_transport import BUYCODE_HOST, BUYCODE_MODEL, BuyCodeAccessError, response as buycode_response
from eval_artifacts import write_json
from eval_core import HORIZON, SUBSTEPS, to_rotation
from exploration import append
from hybrid_lift import Lift2Proposals, stationary
from probe import ARMS


MODEL = "gpt-6.2-astra"
HOST = "api.openai.com"
FORMATS = ("eef_delta", "eef_destination")
EXECUTOR = Path(__file__).resolve().parents[1] / "Embo-Harness/src/agent/executor.py"
OPENPI = Path(__file__).resolve().parents[1] / "openpi"
BASE_PROMPT = """The observation contains four synchronized fixed RGB cameras and both measured flange poses.
Positions use world XYZ metres, +Z up. Quaternions use wxyz. Camera intrinsics and camera-to-world
matrices use optical +x right, +y down and +z forward. Each nominal fingertip midpoint is
0.15757 m along its flange's local +X. The tool controls the flange.
gripper_opening is an absolute continuous command, 0 closed and 1 open; null keeps the previous
command. Each decision advances up to 15 physics steps (0.125 s), at most 11.25 mm translation
and 0.075 rad rotation. Observe the effects and choose the next action. The current four views
and measurements are already attached. observe can reread this same state without advancing time.
The local pi0.5 policy proposes a sequence at each observation. For each commanded arm its preview
gives world displacement d (m) and world rotation vector r (rad) from the current measured
flange, and continuous opening g at each tick. The final world pose is also provided.
Use accept_pi05 to execute that candidate directly, or act to replace it with your command.
Use finish when done or when further progress is no longer possible.
The simulator scores the task. Give a brief visual reason and the effect you intend to check."""
FORMAT_PROMPTS = {
    "eef_delta": "Choose a short world-frame translation delta and world-frame rotation vector in radians from the current measured flange pose for this interval.",
    "eef_destination": "Choose the absolute world position and wxyz orientation you ultimately want the flange to reach for the current maneuver. It may be farther than one interval. The controller moves only a velocity-limited prefix toward it and then reobserves. Update the destination if needed.",
}


class PlatformAccessError(Exception):
    """Failures that retries with the same request and credential cannot resolve."""


def load_executor():
    spec = importlib.util.spec_from_file_location("wetop_upstream_embo_executor", EXECUTOR)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def function(name, description, properties):
    return dict(type="function", name=name, description=description, strict=True,
                parameters=dict(type="object", properties=properties, required=list(properties),
                                additionalProperties=False))


def toolset(executor, mode, bimanual=False):
    fields = executor.action_schema(mode, adaptive_action_chunk=False)["properties"]
    fields.pop("gripper")
    fields["gripper_opening"] = {"type": ["number", "null"], "minimum": 0, "maximum": 1}
    if bimanual:
        arm = {"anyOf": [dict(type="object", properties=fields, required=list(fields), additionalProperties=False),
                         {"type":"null"}]}
        fields = {name:arm for name in ARMS}
    fields["reason"] = {"type": "string"}
    controlled = "both arms together" if bimanual else "the left arm"
    return [function("act", FORMAT_PROMPTS[mode], fields),
            function("accept_pi05", f"Execute the proposed joint sequence for {controlled}.", {"reason":{"type":"string"}}),
            function("finish", "Stop choosing motions and hold the robot at its measured pose.", {"reason":{"type":"string"}}),
            function("observe", "Read the four already supplied camera views and robot state again, advancing zero steps.", {})]


def bounded_vector(executor, value, name, limit):
    vector = executor.finite_vector(value, 3, name)
    return (vector * min(1., limit/max(np.linalg.norm(vector), 1e-12))).tolist()


def make_prefix(executor, mode, raw, wrist, last_opening, *, dt, max_m, max_rad, steps):
    if raw is None:
        # A null arm argument holds its measured flange and retains its current gripper command.
        raw = (dict(delta_position=[0.,0.,0.], delta_rotation=[0.,0.,0.]) if mode == "eef_delta"
               else dict(position=wrist["position"], quaternion=wrist["quaternion_wxyz"]))
        raw["gripper_opening"] = None
    args = dict(raw)
    g = args.pop("gripper_opening")
    g = last_opening if g is None else g
    if type(g) not in (int, float) or not np.isfinite(g) or not 0 <= g <= 1:
        raise ValueError("Invalid continuous gripper opening")
    current = dict(position=wrist["position"], quaternion=wrist["quaternion_wxyz"])
    # Upstream's last column is binary. Its Cartesian interpolation is independent of this
    # column. Use the actual continuous Lift2 command for every executed frame below.
    args["gripper"] = int(g < .5)
    if mode == "eef_delta":
        args["delta_position"] = bounded_vector(executor, args["delta_position"], "delta_position", max_m)
        args["delta_rotation"] = bounded_vector(executor, args["delta_rotation"], "delta_rotation", max_rad)
        args["steps"] = SUBSTEPS
        resolved, frames = executor.prepare_actions(current, args, action_format=mode)
    else:
        dest = executor.finite_vector(args["position"], 3, "position")
        if np.linalg.norm(dest-current["position"]) > 10:
            raise ValueError("Destination outside the robot-scale workspace; positions are in metres")
        resolved, frames = executor.prepare_eef_destination_actions(
            current, args, control_dt=dt, action_chunk_size=SUBSTEPS,
            translation_speed=max_m/(SUBSTEPS*dt), rotation_speed=max_rad/(SUBSTEPS*dt),
            remaining_steps=steps)
    frames = frames[:steps].copy()
    length = len(frames)
    # Hold a reached target for the rest of this observation interval in both conditions.
    if length < min(steps, SUBSTEPS):
        frames = np.concatenate([frames, np.repeat(frames[-1:], min(steps, SUBSTEPS)-length, axis=0)])
    frames[:, 7] = g
    end = frames[-1]
    d = end[:3].astype(float) - current["position"]
    r = (to_rotation(end[3:7]) * to_rotation(current["quaternion"]).inv()).as_rotvec()
    if np.linalg.norm(d) > max_m + 2e-6 or np.linalg.norm(r) > max_rad + 2e-6:
        raise RuntimeError("Embo prefix exceeds the common motion limits")
    return frames, dict(position=resolved["position"], quaternion_wxyz=resolved["quaternion"],
                        gripper_opening=g, target_steps=resolved["steps"], moving_prefix_steps=length), dict(
                        d=d.tolist(), r=r.tolist(), g=g)


class EmboPlatform(Lift2Proposals):
    def __init__(self, key, folder, effort, mode, address, parked, retry_history=None, provider="platform"):
        super().__init__(folder, address, parked)
        self.key, self.folder, self.effort, self.mode = key, folder, effort, mode
        self.buycode = provider == "buycode"
        self.skill = ""
        self.calls = 0
        self.usage = {"input_tokens":0, "output_tokens":0, "reasoning_tokens":0}
        self.executor = load_executor()
        self.bimanual = parked is None
        self.arms = ARMS if self.bimanual else ("left",)
        self.tools = toolset(self.executor, mode, self.bimanual)
        self.retry_history = retry_history
        archived = bool(retry_history and retry_history.manifest)
        if retry_history is not None:
            attempt_schema = {"type":"integer", "minimum":0}
            attempts = "Attempt 0 is the current run, 1 is the first archived run."
            if not archived:
                attempt_schema["maximum"] = 0
                attempts = "Use attempt 0 for the current run."
            self.tools.append(function("recall", "Look up a historical decision's original four RGB views, robot measurements "
                                       f"and full pi0.5 forecast. {attempts} This advances zero physics steps.", {"attempt":attempt_schema,
                                                                            "step":{"type":"integer","minimum":0}}))
        embodiment = ("Operate both Lift2/R5a arms to perform the entire given task. The left and right "
                      "arguments are independent simultaneous flange commands. A null arm holds its current "
                      "pose and gripper command." if self.bimanual else
                      "Operate the left Lift2/R5a arm to perform the given task. The right arm is parked.")
        self.instructions = "\n".join((embodiment, BASE_PROMPT, FORMAT_PROMPTS[mode]))
        if archived:
            self.instructions += ("\nYou retain the previous attempt and the complete chronology of this new attempt. "
                                  "The latest four full-resolution images are the current scene. Learn from the outcomes of "
                                  "earlier commands and compare the observed wrist, finger and object motion over time. "
                                  "You may recall a previous observation before choosing the next motion.")
        elif retry_history is not None:
            self.instructions += ("\nYou have the operator demonstration and the chronology of this attempt. "
                                  "The latest four images show the current scene. You may recall an earlier "
                                  "observation from this attempt to check the effect of a command.")
        reminder = os.environ.get("WETOP_EMBO_PROMPT_REMINDER", "").strip()
        if reminder:
            self.instructions += "\n" + reminder
        self.frames = None
        self.metadata = dict(provider="BuyCode" if self.buycode else "OpenAI Platform",
                             endpoint=f"https://{BUYCODE_HOST if self.buycode else HOST}/v1/responses",
                             model=BUYCODE_MODEL if self.buycode else MODEL, reasoning_effort=effort, action_format=mode, tools=self.tools,
                             instructions=self.instructions, executor_sha256=hashlib.sha256(EXECUTOR.read_bytes()).hexdigest(),
                             control_frame="world flange xyz/wxyz", gripper="continuous opening 0 closed, 1 open",
                             controlled_arms=self.arms, replay_history=archived,
                             skill=False, privileged_policy_inputs=False, pi05=True)
        write_json(folder / "policy.json", self.metadata)

    def _response(self, messages, tools, step):
        self.calls += 1
        payload = dict(include=["reasoning.encrypted_content"], instructions=self.instructions, input=messages,
                       tools=tools, tool_choice="required", parallel_tool_calls=False, max_output_tokens=6500)
        if self.buycode:
            doc = buycode_response(self.key,payload,self.folder/"api_events.jsonl","control",
                                   request=self.calls,step=step,retries=0)
            self._count_usage(doc.get("usage") or {})
            return doc
        payload.update(model=MODEL, reasoning={"effort":self.effort}, store=False)
        transport = http.client.HTTPSConnection(HOST, timeout=180)
        try:
            transport.request("POST", "/v1/responses", json.dumps(payload, allow_nan=False),
                              {"Content-Type":"application/json", "Authorization":"Bearer "+self.key})
            response = transport.getresponse()
            status = response.status
            request_id = response.getheader("x-request-id")
            data = response.read()
        except http.client.HTTPException as exc:
            raise OSError(f"OpenAI transport error: {type(exc).__name__}") from exc
        finally:
            transport.close()
        try:
            doc = json.loads(data)
        except (UnicodeError, ValueError):
            doc = {}
        if status != 200:
            err = doc.get("error") or {}
            code = str(err.get("code") or err.get("type") or "unknown")[:90]
            detail = ""
            if status in (400, 422):
                detail = str(err.get("message", "")).replace(self.key, "[redacted]")[:400]
            append(self.folder / "api_events.jsonl", dict(request=self.calls, step=step, http=status,
                                                          code=code, detail=detail, request_id=request_id))
            failure = f"OpenAI Platform HTTP {status} ({code})"
            if status in (400,401,402,403,404,422) or code in ("insufficient_quota", "billing_hard_limit_reached"):
                raise PlatformAccessError(failure)
            raise RuntimeError(failure)
        usage = doc.get("usage") or {}
        self._count_usage(usage)
        append(self.folder / "api_events.jsonl", dict(request=self.calls, step=step, http=status,
               request_id=request_id, response_id=doc.get("id"), served_model=doc.get("model"),
               status=doc.get("status"), usage=usage))
        if doc.get("status") != "completed":
            raise RuntimeError(f"OpenAI response status {doc.get('status')}")
        return doc

    def _count_usage(self, usage):
        self.usage["input_tokens"] += int(usage.get("input_tokens") or 0)
        self.usage["output_tokens"] += int(usage.get("output_tokens") or 0)
        self.usage["reasoning_tokens"] += int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)

    def request(self, case, retry_note=""):
        self.propose(case)
        captions = list(case.frames)
        if len(captions) != 4:
            raise ValueError("Expected four views")
        eef = case.eef()
        packet = dict(task=case.instruction, physics_steps=case.sim_steps, horizon=case.env.num_steps,
                      eef=eef, gripper_goals=case.gripper_goals, image_order=captions,
                      camera_calibration={name:[a.round(5).tolist() for a in case.calibration(name)] for name in captions},
                      recent=list(case.decision_history), feedback=retry_note)
        content=[{"type":"input_text","text":json.dumps(packet, separators=(",",":"), allow_nan=False)}]
        for name in captions:
            jpeg=case.obs[f"video.{name}_view"]["data"]
            content.append({"type":"input_image","image_url":"data:image/jpeg;base64,"+base64.b64encode(jpeg).decode("ascii")})
        ends = {arm:self.arm_moves[arm][-1] for arm in self.arms}
        goal_poses = {}
        for arm, end in ends.items():
            wrist = eef[arm]
            orientation = Rotation.from_rotvec(end["r"]) * to_rotation(wrist["quaternion_wxyz"])
            goal_poses[arm] = dict(final_world_position=(np.asarray(wrist["position"])+end["d"]).tolist(),
                                   final_world_quaternion_wxyz=orientation.as_quat(scalar_first=True).tolist())
        proposal = dict(self.preview)
        proposal.update({"final_world_poses":goal_poses} if self.bimanual else goal_poses["left"])
        content.append({"type":"input_text", "text":json.dumps({"pi05_proposal":proposal}, allow_nan=False)})
        followup = []
        available = self.tools
        while True:
            self.last_model_input = save_inputs(self.folder, self.calls+1, self.instructions, content)
            history = self.retry_history.before_request(self.calls+1,case.sim_steps) if self.retry_history else []
            messages = [*history, {"role":"user","content":content}, *followup]
            doc = self._response(messages, available, case.sim_steps)
            calls = [o for o in doc["output"] if o["type"]=="function_call"]
            if len(calls) != 1:
                raise ValueError("Expected one robot tool invocation")
            call = calls[0]
            name, args = call["name"], json.loads(call["arguments"])
            append(self.folder / "tools.jsonl", dict(step=case.sim_steps, request=self.calls, tool=name, arguments=args))
            if name in ("observe","recall") and available is self.tools:
                followup.extend(doc["output"])
                answer = "The attached four images and robot measurements are current. Zero physics steps elapsed."
                if name == "recall":
                    answer = f"Historical observation for attempt {args['attempt']}, step {args['step']} follows. Zero physics steps elapsed."
                followup.append({"type":"function_call_output", "call_id":call["call_id"],"output":answer})
                if name == "recall":
                    followup.append({"role":"user","content":self.retry_history.recall(args["attempt"],args["step"])})
                available = [tool for tool in self.tools if tool["name"] not in ("observe","recall")]
                continue
            if name == "finish":
                self.frames = None
                return dict(mode="stop", left=stationary(), right=stationary(), reason=args["reason"], stop=True)
            if name == "accept_pi05":
                self.frames = None
                return dict(mode="accept", proposal=self.proposals-1, left=ends["left"], right=ends.get("right",stationary()),
                            reason=args["reason"], stop=False)
            if name != "act":
                raise ValueError("Unrecognized robot tool")
            self.frames, goals, action = {}, {}, {"right":stationary()}
            reason = args["reason"]
            commands = args if self.bimanual else {"left":{k:v for k,v in args.items() if k != "reason"}}
            for i, arm in enumerate(self.arms):
                self.frames[arm], goals[arm], action[arm] = make_prefix(
                    self.executor, self.mode, commands[arm], eef[arm], case.gripper_goals[i],
                    dt=case.dt, max_m=case.max_translation_m, max_rad=case.max_rotation_rad,
                    steps=case.env.num_steps-case.sim_steps)
            frames = {arm:value.tolist() for arm,value in self.frames.items()}
            append(self.folder / "prefixes.jsonl", dict(step=case.sim_steps, request=self.calls,
                target=goals if self.bimanual else goals["left"], frames=frames if self.bimanual else frames["left"]))
            return dict(**action, reason=reason, stop=False, mode="edit", proposal=self.proposals-1, model_command=args)

    def execute(self, case, targets, parked):
        states = {arm:[] for arm in self.arms}
        def joint_waypoints():
            for i in range(len(self.frames["left"])):
                goals = targets.copy()
                for arm in self.arms:
                    frame = self.frames[arm][i]
                    goals[arm] = dict(position=frame[:3], quaternion_wxyz=frame[3:7], gripper=float(frame[7]))
                joints, _, info = case.solve(goals)
                if parked is not None:
                    joints[8:] = parked
                for arm in self.arms:
                    states[arm].append(info[arm])
                yield joints
        start = case.sim_steps
        grippers = [float(self.frames[arm][-1,7]) if arm in self.frames else case.gripper_goals[i]
                    for i, arm in enumerate(ARMS)]
        applied = case.advance_joint_sequence(joint_waypoints(), grippers, record_targets=True)
        append(self.folder / "servo.jsonl", dict(step=start, end=case.sim_steps, sent=applied,
                                                 **{arm+"_ik":result for arm,result in states.items()}))
        feedback = {arm:states[arm][-1] if arm in states else "parked_at_initial_joints" for arm in ARMS}
        counts = {arm:result.count("ik_unreachable") for arm,result in states.items()}
        feedback["ik_unreachable_frames"] = counts if self.bimanual else counts["left"]
        return feedback


@contextmanager
def local_policy(checkpoint, logfile):
    # Both conditions load fresh weights, including a fresh seed-0 policy RNG.
    env = {name:os.environ[name] for name in ("HOME", "PATH", "LANG", "LC_ALL", "TMPDIR") if name in os.environ}
    env.update(PYTHONPATH=os.pathsep.join(map(str, (OPENPI/"src", OPENPI/"packages/openpi-client/src"))),
               OPENPI_DATA_HOME=os.environ["OPENPI_DATA_HOME"],
               JAX_PLATFORMS="cpu", PYTHONDONTWRITEBYTECODE="1", HF_HUB_OFFLINE="1", PYTHONUNBUFFERED="1")
    with tempfile.TemporaryDirectory(prefix="wetop-embo-") as tmp, logfile.open("x") as log:
        address = Path(tmp)/"pi05.sock"
        cmd = [os.environ["WETOP_OPENPI_PYTHON"], "-B", str(Path(__file__).with_name("lift2_pi05.py")),
               "--checkpoint", str(checkpoint), "--socket", str(address)]
        child = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            start = time.monotonic()
            while not address.is_socket():
                if child.poll() is not None:
                    raise RuntimeError(f"Local pi0.5 exited with status {child.returncode}; see {logfile.name}")
                if time.monotonic() - start > 420:
                    raise TimeoutError(f"Local pi0.5 startup timed out; see {logfile.name}")
                time.sleep(1)
            yield address
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def run_pair(folder, reference, checkpoint, launch_worker, *, task="lift", retry_from=None,
             provider="platform", demonstration_frames=None, demonstration_study=None, single_format=None):
    folder.mkdir(parents=True, exist_ok=False)
    pour = task == "pour"
    condition = "pour_visual" if pour else "left_lift_short"
    title = "双臂完整倒液" if pour else "左手抓瓶"
    buycode = provider == "buycode"
    name = "BuyCode" if buycode else "OpenAI Platform"
    report = dict(task="WET-OP Task 01 seed 000 " + ("full two-arm pour" if pour else "left-arm flask pickup"), source=name,
                  model=BUYCODE_MODEL if buycode else MODEL, reasoning_effort="high", horizon=HORIZON, checkpoint=str(checkpoint),
                  reference=str(reference), previous_attempt=str(retry_from) if retry_from else None, results={})
    write_json(folder / "comparison.json", report)
    try:
        runs = f"{single_format} 单轮 high" if single_format else "两组 high"
        key = prompt_key(f"{name} API Key · {'四路示范学习 + ' if demonstration_frames else ''}WET-OP {title} · {runs}")
        if demonstration_frames is not None:
            from demo_multiview import study
            demonstration_study = study(demonstration_frames, key, folder/"demonstration")
        if demonstration_study is not None:
            from retry_history import load_demonstration_review
            review = load_demonstration_review(demonstration_study)
            report["demonstration"] = dict(path=str(demonstration_study),
                                           **{k:v for k,v in review.items() if k != "study"})
            write_json(folder/"comparison.json",report)
        for mode in ((single_format,) if single_format else FORMATS):
            with local_policy(checkpoint, folder/f"{mode}-pi05.log") as address:
                result = launch_worker(folder/mode, "gpt_as_policy", "episode", key=key, reference=reference,
                                       buycode=condition, embo_format=mode, pi05_socket=address, retry_from=retry_from,
                                       embo_provider=provider, demonstration_study=demonstration_study)
            report["results"][mode] = result
            write_json(folder / "comparison.json", report)
            if not result.get("completed"):
                return 1
            if retry_from is None:
                reference = folder/mode/"initial/check.json"
    except (ValueError, OSError, RuntimeError, BuyCodeAccessError) as exc:
        report["error"] = str(exc)
        write_json(folder / "comparison.json", report)
        raise
    return 0
