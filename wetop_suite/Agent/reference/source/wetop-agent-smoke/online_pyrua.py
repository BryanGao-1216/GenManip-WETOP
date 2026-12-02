"""Run a platform-assigned Lift2 episode with runtime-generated PyRUA code."""
import argparse
import json
import os
import select
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import cv2
import numpy as np
import requests

from genmanip_client import eval_client
from online_hold import WORKER, configure_sdk, measured_hold
from online_pour import (CAPTURE_TICKS, new_private_task, plain, platform_login, record_frame, render,
                         wait_endpoint, write)
from online_pour_policy import append, measured
from pyrualean.prompt import TaskCard
from pyrualean.robots import get_adapter
from pyrua_programs import IsolatedArm, methods
from pyrua_responses import (AstraCells, BuyCodeCells, DEFAULT_BUDGET_S, DEFAULT_TURNS,
                             check_budget_options, planner_instructions)
from pyrua_wetop import Frame, Lift2Backend, POLICY_CAMERAS, VIEWS
from wetop_cameras import CAMERAS


class RecordingWorker:
    def __init__(self, client, folder, obs, save, *, local=False):
        self.client, self.folder, self.save = client, folder, save
        self.local = local
        self.obs = obs
        self.tick = self.last_rgb_tick = int(obs["timestep"])
        self.episode = obs["episode_id"]
        self.last_command = measured_hold(obs)
        self.terminal = None
        self.mode = "pi05"
        record_frame(folder, obs)

    @property
    def step_count(self):
        return self.client.step_count

    def step_chunk(self, packet):
        if self.terminal is not None:
            raise RuntimeError("The assigned episode has ended")
        offset = 0
        while offset < len(packet):
            before = self.tick
            native_before = self.client.step_count
            group = packet[offset:offset + CAPTURE_TICKS - (before % CAPTURE_TICKS)]
            append(self.folder / "actions.jsonl", dict(event="request", start_tick=before, mode=self.mode,
                   worker=WORKER, commands=[entry[WORKER] for entry in group]))
            rows, done = self.client.step_chunk(group)
            worker = rows[WORKER]
            executed = int(self.client.step_count - native_before)
            if not 0 <= executed <= len(group) or worker.get("lock_lost"):
                raise RuntimeError("Worker lock or executed step count is invalid")
            self.tick += executed
            obs = worker.get("obs")
            same = bool(obs and obs.get("episode_id") == self.episode)
            switched = bool(obs and obs.get("episode_id") and not same)
            if same:
                if int(obs["timestep"]) != self.tick:
                    raise RuntimeError("Worker acknowledgement and observation tick differ")
                self.obs = obs
                if self.tick % CAPTURE_TICKS == 0 and self.last_rgb_tick < self.tick:
                    record_frame(self.folder, obs)
                    self.last_rgb_tick = self.tick
            if executed:
                self.last_command = group[executed - 1][WORKER]
            result = plain(worker.get("episode_result"))
            append(self.folder / "actions.jsonl", dict(event="ack", mode=self.mode, start_tick=before,
                   executed=executed, observed_tick=self.tick if same else None,
                   measured_end=measured(obs) if same else None, episode_result=result, suite_done=bool(done)))
            if done or switched or result is not None or (worker.get("metric") is not None and obs is None):
                if same and self.last_rgb_tick < self.tick:
                    record_frame(self.folder, obs)
                    self.last_rgb_tick = self.tick
                self.terminal = dict(episode=self.episode, ticks_executed=self.tick,
                    last_image_tick=self.last_rgb_tick, suite_done=bool(done),
                    source="WET-OP local validation" if self.local else "WET-OP online worker",
                    worker_switched_episode=switched, metric=plain(worker.get("metric")), episode_result=result)
                name = "local" if self.local else "official"
                write(self.folder / f"{name}-result.json", self.terminal)
                self.save(stage=name+"_terminal", tick=self.tick, **{name+"_terminal":True},
                          last_image_tick=self.last_rgb_tick, episode_result=result)
                break
            if not same or executed != len(group):
                raise RuntimeError("Missing same-episode worker readback")
            offset += executed
            self.save(stage="holding_for_score" if self.mode == "hold" else "executing_"+self.mode,
                      tick=self.tick, last_image_tick=self.last_rgb_tick)
        return rows, done

    def finish_with_hold(self):
        self.mode = "hold"
        while self.terminal is None:
            self.step_chunk([{WORKER: self.last_command}] * 50)


class LoggedPolicy(Lift2Backend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.sight is not None and self.sight.rims is not None:
            self.sight.rims.event_sink = lambda event: append(self.client.folder / "grasp-events.jsonl", event)
            for vessel in self.sight.vessels.values():
                vessel.event_sink = lambda event: append(self.client.folder / "visp-tracks.jsonl", event)
            self.motion.visual_servo.event_sink = lambda event: append(self.client.folder / "visual-servo.jsonl", event)

    def execute_tool(self, name, args):
        if name == "propose_pi05":
            self.client.save(stage="pi05_inference", tick=self.tick, subgoal=str(args["instruction"])[:420])
        result = super().execute_tool(name, args)
        if name == "propose_pi05":
            append(self.client.folder / "proposals.jsonl", dict(tick=self.tick, instruction=args["instruction"],
                   **{key: val for key, val in result.items() if key != "tick"}, native_commands=self.commands))
        elif name in ("locate","segment","back_project","camera_meta","track_rims","track_vessel","track_held_part","move_to","approach_grasp",
                      "tilt_step","align_openings","place_stable","set_gripper","home","reobserve_part","align_two_view","pour_relative"):
            append(self.client.folder / "primitives.jsonl", dict(tick=self.tick, tool=name, arguments=args, result=result))
        return result


def connect(endpoint, task_id, token):
    client = eval_client.EvalClient(endpoint, worker_ids=[WORKER], run_id=task_id, token=token,
                  save_result=False, save_process=False, verbose=False, request_timeout=30,
                  recovery_timeout=240, step_timeout=100, reset_timeout=360)
    try:
        cap = requests.get(endpoint + "/request_protocol", headers=client._build_headers(),
                           params=client._build_params(), timeout=30, allow_redirects=False)
        if cap.status_code in (404, 405):
            def direct(operation, payload, timeout):
                return requests.post(endpoint + "/" + operation, data=payload, headers=client._build_headers(),
                                     params=client._build_params(), timeout=timeout, allow_redirects=False)
            client._post_operation = direct
            return client, "legacy single dispatch"
        cap.raise_for_status()
        return client, "genmanip-replay-v1"
    except BaseException:
        client.close()
        raise


def unstarted_task(receipt_path):
    previous = json.loads(receipt_path.read_text())
    task_id = previous.get("task_id")
    if not isinstance(task_id, str) or not task_id or previous.get("benchmark") != "wet_op_bench_test":
        raise ValueError("Expected a WET-OP test receipt with an assigned task ID")
    if previous.get("private") is not True or previous.get("stage") != "interrupted":
        raise ValueError("Expected an interrupted private evaluation receipt")
    if (previous.get("official_terminal") or previous.get("tick", 0) > 0
            or (receipt_path.parent / "actions.jsonl").exists()):
        raise ValueError("The previous run already sent an action or received a terminal result")
    return previous


def request_worker(platform, name, resume_from, save):
    if resume_from is None:
        save(stage="creating_private_task")
        return new_private_task(platform, name)

    previous = json.loads(resume_from.read_text())
    task_id = previous["task_id"]
    if previous.get("private") is True:
        previous = unstarted_task(resume_from)
        model_name = previous["name"]
    else:
        if (previous.get("benchmark") != "wet_op_bench_test" or str(previous.get("is_public")) != "0"
                or previous.get("stage") != "hold_confirmed" or not previous.get("task_stopped")
                or previous.get("next_timestep") != 1):
            raise ValueError("Expected the local receipt for a stopped one-step private WET-OP test")
        model_name = previous["model_name"]
    save(stage="resuming_private_task", requested_task_id=task_id, previous_model_name=model_name,
         previous_receipt=str(resume_from), previous_tick=previous.get("next_timestep", 0), fresh_reset_required=True)
    # The token's list view can be filtered by the web gateway. The user-specified task ID
    # in the receipt is authoritative; the official re-execution route enforces ownership.
    try:
        listing = platform._post("/api/v1/benchmark/onlineEvaluation/taskList",
                                 {"page_num": 1, "page_size": 100, "submitter": "", "sso_uid": ""})["data"]
    except RuntimeError as exc:
        if "Request failed" not in str(exc):
            raise
        listing = {}
    row = next((r for r in listing.get("list", []) if r.get("task_id") == task_id), None)
    if row:
        status = str(row.get("status") or "").strip()
        save(prior_platform_status=status)
        if str(row.get("is_public", 0)) not in ("0", "False", "false"):
            raise RuntimeError("The selected platform record is no longer private")
        if status.lower() in ("评测中", "运行中", "评测成功", "已完成", "running", "completed", "success"):
            raise RuntimeError("Selected record is already active or completed: " + status)
    response = platform.create_task(task_id=task_id, model_name=model_name, model_type="VLA",
            benchmark_set=previous["benchmark"], submitter_name=previous.get("submitter_name", "test"),
            submitter_homepage=previous.get("submitter_homepage", "test"), is_public=0)
    returned = (response.get("data") or {}).get("task_id")
    if returned is not None and returned != task_id:
        raise RuntimeError("The resume operation did not acknowledge the specified task ID")
    return task_id


def reserve_worker(platform, name, resume_from, save, folder):
    mode = "resume" if resume_from else "create"
    delay = 900
    attempt = 0
    while True:
        attempt += 1
        save(submission_mode=mode, submission_attempt=attempt)
        try:
            task_id = request_worker(platform, name, resume_from, save)
        except RuntimeError as exc:
            if not str(exc).startswith("API error -10008:"):
                raise
            now = int(time.time())
            append(folder / "submission.jsonl", dict(event=mode + "_capacity_refused", attempt=attempt,
                   name=name, code=-10008, at_unix=now, next_retry_unix=now + delay))
            save(stage="waiting_for_platform_capacity", capacity_code=-10008, next_retry_unix=now + delay)
            deadline = time.monotonic() + delay
            if sys.stdin.isatty() and select.select([sys.stdin], [], [], delay)[0] and sys.stdin.readline():
                append(folder / "submission.jsonl", dict(event="retry_requested", at_unix=int(time.time())))
            else:
                time.sleep(max(0, deadline - time.monotonic()))
            delay = min(delay * 2, 3600)
            continue
        if not isinstance(task_id, str) or not task_id.strip():
            raise RuntimeError("Platform did not supply a task ID")
        append(folder / "submission.jsonl", dict(event=mode + "_accepted", attempt=attempt, task_id=task_id,
                                                  name=name, at_unix=int(time.time())))
        save(task_id=task_id, capacity_code=None, next_retry_unix=None)
        return task_id


def reset_frame(obs):
    frame = Frame.from_online(obs)
    if frame.tick != 0 or not isinstance(frame.episode, str) or not frame.episode.strip():
        raise ValueError("Expected the reset observation of an assigned episode")
    if not isinstance(frame.task, str) or not frame.task.strip():
        raise ValueError("The worker supplied no task instruction")
    for name, rgb in frame.images.items():
        if min(rgb.shape[:2]) < 32 or np.std(rgb) < 1:
            raise ValueError(f"Missing or constant reset RGB for {name}")
    return frame


def save_card(frame, folder, metadata):
    initial = folder / "initial"
    initial.mkdir()
    images = {}
    for name in VIEWS:
        image_path = initial / (name + ".png")
        image_path.write_bytes(frame.png(name))
        images[name] = str(image_path.resolve())
    seed = str(metadata.get("seed", frame.episode.rsplit("/", 1)[-1]))
    raw_limit = metadata.get("max_episode_steps") or metadata.get("num_steps")
    card = TaskCard(robot="wetop_lift2", suite=metadata.get("benchmark", "wet_op_bench_test"),
                    task=metadata.get("task_name") or frame.episode, seed=int(seed) if seed.isdecimal() else None,
                    task_language=frame.task, object_names=[], images=images,
                    max_env_steps=int(raw_limit) if raw_limit else None,
                    facts={"worker episode": frame.episode, "reset wrist state": frame.wrists,
                           "camera sources": frame.camera_sources or {}})
    (folder / "card.json").write_text(card.to_json() + "\n", encoding="utf-8")
    return card


class SavedProgram:
    """Run one supplied policy through the same isolated arm used by generated programs."""
    key = ""
    attempts = 0
    turn = 1
    usage = {}

    def __init__(self, backend, folder, source, primitives, budget_s):
        self.backend, self.folder, self.source = backend, folder, source
        self.stop_reason = None
        robot = get_adapter("wetop_lift2").robot_cls(backend)
        self.toolkit = IsolatedArm(robot, primitives=primitives, arm="program", workspace=folder / "program",
                                   program_timeout_s=budget_s, images="on-demand", feedback="pure")
        self.feedback = None

    def act(self):
        before = self.backend.tick
        try:
            self.feedback = self.toolkit.execute_tool("run_program", {"code": self.source}).result
        finally:
            self.toolkit.close()
        failed = "error" in self.feedback or "exception" in self.feedback
        self.stop_reason = "program_error" if failed else "program_returned"
        append(self.folder / "decisions.jsonl", dict(turn=1, from_tick=before, to_tick=self.backend.tick,
               tool="run_program", feedback=self.feedback))
        return None


def save_result(folder, receipt, planner, recorder, policy_time):
    terminal = recorder.terminal if recorder else None
    episode = (terminal or {}).get("episode_result") or {}
    try:
        sr = float(episode["sr"])
    except (KeyError, TypeError, ValueError):
        sr = None
    if sr not in (0, 1):
        sr = None
    ledger = planner.toolkit.robo._ledger if planner else ()
    stage = receipt.get("stage")
    calls = len(ledger)
    stateful = sum(record.stateful for record in ledger.records) if planner else 0
    if receipt["arm"] == "offline_replay" and (folder / "primitives.jsonl").is_file():
        from pyrua_goal_replay import MOTIONS, rows
        for call in rows(folder / "primitives.jsonl"):
            calls += 1
            stateful += int(call["tool"] in MOTIONS)
    status = "scored" if sr is not None else "unscored" if terminal else "interrupted"
    if stage == "replan_required" and sr is None:
        status = "replan_required"
    reason = receipt.get("error") if stage == "interrupted" else receipt.get("planner_stop_reason")
    usage = planner.usage if planner else {}
    result = dict(schema="pyrualean-episode-v2", system="pyrualean", backend="wetop_lift2",
                  suite=receipt["benchmark"], task=episode.get("task_name") or receipt.get("episode"),
                  seed=episode.get("seed", receipt.get("seed")), arm=receipt["arm"], status=status, reason=reason,
                  task_language=receipt.get("instruction"), environment_success=bool(sr) if sr is not None else None,
                  score=episode.get("score"), finish=receipt.get("planner_finish"),
                  env_steps=recorder.tick if recorder else None, calls=calls, stateful_calls=stateful,
                  tool_turns=len(planner.toolkit.turns) if planner else 0, policy_wall_s=policy_time,
                  generation={**usage, "cached_input_tokens": usage.get("cached_tokens"),
                              "total_tokens": usage.get("input_tokens", 0) + usage.get("output_tokens", 0)} if usage else None,
                  notes=[] if sr is not None else ["The worker supplied no episode success flag."])
    write(folder / "result.json", result)


def run(folder, checkpoint, resume_from=None, *, attached_receipt=None, provider="openai",
        primitives="hybrid", arm="program", calibration=None, max_turns=DEFAULT_TURNS,
        budget_s=DEFAULT_BUDGET_S, program=None, expected_task=None, planner_note=None, skill_on_demand=True):
    check_budget_options(max_turns, budget_s)
    IsolatedArm.check_runtime()
    if resume_from and attached_receipt:
        raise ValueError("Choose one existing WET-OP task")
    assigned = unstarted_task(attached_receipt) if attached_receipt else None
    planner_class = {"openai": AstraCells, "buycode": BuyCodeCells}[provider] if program is None else None
    from pyrua_lift2_sight import CameraRig, Lift2Sight
    rig = CameraRig.read(calibration, worker_cameras=True) if calibration else None
    sight = Lift2Sight(rig, locate_only=primitives == "pi05")
    if primitives != "pi05":
        capabilities = sight.client.info().capabilities
        if not {"text_segmentation","point_segmentation"}.issubset(capabilities):
            raise ValueError("The local geometry backend needs text and point segmentation")
    folder.mkdir(parents=True, exist_ok=False)
    for view in VIEWS:
        (folder / "rgb" / view).mkdir(parents=True)
    configure_sdk()
    cv2.setNumThreads(1)
    os.environ["GENMANIP_RESULT_DIR"] = str(folder)
    name = assigned["name"] if assigned else "PyRUA-Lift2-" + primitives + "-" + uuid.uuid4().hex[:8]
    receipt = dict(name=name, benchmark="wet_op_bench_test", private=True, workers=[WORKER],
                   model=planner_class.model if planner_class else None, provider=planner_class.host if planner_class else None,
                   api="/v1/responses" if planner_class else None, effort="high" if planner_class else None,
                   max_turns=max_turns, budget_s=budget_s, expected_task=expected_task, skill_on_demand=True,
                   checkpoint=str(checkpoint) if primitives != "geometry" else None, primitives=primitives,
                   arm=arm, camera_names=dict(CAMERAS), camera_profile=str(calibration) if calibration else None,
                   capture_ticks=CAPTURE_TICKS, toolset=["python" if arm=="cells" else "run_program", "finish"],
                   pi05_camera_mapping=POLICY_CAMERAS if primitives != "geometry" else None)

    def save(**items):
        receipt.update(items)
        write(folder / "receipt.json", receipt)

    planner = platform = client = endpoint = task_id = recorder = None
    policy_started = policy_time = None
    token = key = ""
    try:
        if assigned:
            mode = "连接已分配的平台 ID"
            save(stage="awaiting_platform_token", submission_mode="attach", task_id=assigned["task_id"],
                 assigned_receipt=str(attached_receipt))
        else:
            mode = "恢复已有 ID" if resume_from else "平台创建全新 ID"
            save(stage="awaiting_platform_token", submission_mode="resume" if resume_from else "create")
        token, platform = platform_login("InternVerse 平台 Token · PyRUA Lift2 · " + mode)
        task_id = assigned["task_id"] if assigned else reserve_worker(platform, name, resume_from, save, folder)
        if planner_class:
            save(stage=planner_class.key_stage, task_id=task_id)
            key = planner_class.read_key()
        policy = None
        if primitives != "geometry":
            from lift2_pi05 import load_policy
            save(stage="restoring_pi05")
            policy, identity = load_policy(checkpoint)
            save(manifest_sha256=identity["manifest_sha256"], norm_sha256=identity["norm_sha256"],
                 pi05_backend=identity["backend"])
        save(stage="waiting_for_endpoint", task_id=task_id)
        try:
            endpoint = wait_endpoint(platform, task_id)
        except RuntimeError as exc:
            if not assigned or not str(exc).startswith("API error -10002:"):
                raise
            save(attached_ready_error=str(exc)[:240])
            reserve_worker(platform, name, attached_receipt, save, folder)
            endpoint = wait_endpoint(platform, task_id)
        save(stage="connecting", worker_ready=True, endpoint_host=urlsplit(endpoint).hostname)
        client, transport = connect(endpoint, task_id, token)
        save(stage="resetting", transport=transport)
        obs = client.reset()[WORKER]["obs"]
        initial = reset_frame(obs)
        if sight is not None and sight.rig is not None:
            sight.rig.views(initial)
        if expected_task and expected_task not in initial.episode.split("/"):
            save(stage="unexpected_assignment", episode=initial.episode, instruction=initial.task, tick=initial.tick)
            raise ValueError(f"Requested {expected_task}, worker assigned {initial.episode}")
        save_card(initial, folder, obs)
        recorder = RecordingWorker(client, folder, obs, save)
        backend = LoggedPolicy(initial, policy, client=recorder, worker=WORKER, sight=sight,
                               grasp_guard="approach_grasp" in methods(primitives))
        save(stage="started", episode=initial.episode, tick=0, instruction=initial.task, robot=obs["robot_id"],
             cameras={v:list(initial.images[v].shape[1::-1]) for v in VIEWS}, initial_state=initial.measured())
        if planner_class:
            planner = planner_class(backend, folder, key, save, primitives=primitives, arm=arm,
                                    max_turns=max_turns, budget_s=budget_s, skill_on_demand=skill_on_demand)
            instructions = planner.instructions
            save(toolset=[tool["name"] for tool in planner.tools])
        else:
            planner = SavedProgram(backend, folder, program, primitives, budget_s)
            instructions = planner_instructions(primitives, arm, episode=initial.episode)
        if planner_note:
            instructions += "\n\n" + planner_note
            if planner_class:
                planner.instructions = instructions
        (folder / "instructions.txt").write_text(instructions, encoding="utf-8")
        policy_started = time.monotonic()
        finish = planner.act()
        policy_time = time.monotonic() - policy_started
        save(planner_finish=finish, planner_stop_reason=planner.stop_reason)
        if recorder.terminal is None:
            if backend.closed or (finish is None and planner.stop_reason is None):
                raise RuntimeError("Worker stopped without a confirmed action state or an episode result")
            save(stage="holding_for_score", finish_tick=recorder.tick, planner_finish=finish)
            recorder.finish_with_hold()
        save(stage="scored", tick=recorder.tick, planner_finish=finish,
             pi05_calls=backend.serial, planner_turns=planner.turn)
    except (Exception, SystemExit, KeyboardInterrupt) as exc:
        msg = str(exc)
        for secret in (token, key, planner.key if planner else ""):
            if secret:
                msg = msg.replace(secret, "[redacted]")
        save(stage="interrupted", failed_stage=receipt.get("stage"), error_type=type(exc).__name__, error=msg[:460])
        print(msg[:460], flush=True)
    finally:
        if policy_started is not None and policy_time is None:
            policy_time = time.monotonic() - policy_started
        if client:
            try:
                client.close()
                save(worker_closed=True)
            except Exception:
                save(worker_closed=False)
        if endpoint and platform:
            for attempt in range(3):
                try:
                    platform.stop(endpoint, task_id)
                    save(task_stopped=True)
                    break
                except Exception:
                    if attempt == 2:
                        save(task_stopped=False)
                    else:
                        time.sleep(3)
        if platform:
            platform.session.close()
        if sight is not None:
            sight.client.close()
        if planner:
            save(api_attempts=planner.attempts, usage=planner.usage)
        save_result(folder, receipt, planner, recorder, policy_time)
        save(video_streams=len(render(folder)))
    return 0 if (receipt.get("official_terminal") and receipt.get("stage") == "scored"
                 and receipt.get("planner_stop_reason") != "program_error") else 1


def dispatch(command, argv):
    parser = argparse.ArgumentParser(prog=f"pyrualean {command} --robot wetop_lift2", description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", help="New run directory (or use --out)")
    parser.add_argument("--out", type=Path)
    if command in ("card", "run"):
        parser.add_argument("--recording", type=Path, required=command == "card",
                            help="Read the four reset images and measurements from a local recording")
    if command == "run":
        parser.add_argument("--policy", type=Path, required=True, help="Python file defining run(robo)")
    if command == "play":
        parser.add_argument("--arm", choices=("cells", "program"), default="program")
        parser.add_argument("--provider", choices=("buycode", "openai"), default="buycode")
        parser.add_argument("--max-turns", type=int, default=DEFAULT_TURNS)
        parser.add_argument("--expect-task", help="Required task-name component in the worker's episode ID")
        parser.add_argument("--planner-note", help="Additional instructions for this evaluation only")
        parser.add_argument("--on-demand-skill",action="store_true",default=True,help="Let the planner request task and body skills")
    if command in ("run", "play"):
        parser.add_argument("--budget-s", type=float, default=DEFAULT_BUDGET_S)
        parser.add_argument("--checkpoint", type=Path, default=Path("step-16000"))
        parser.add_argument("--primitives", choices=("hybrid", "hybrid-direct", "geometry", "pi05", "full", "no-vla"),
                            help="Live worker tools. full=hybrid and no-vla=geometry.")
        parser.add_argument("--camera-profile", type=Path, help="Calibration for the active camera rig")
        group = parser.add_mutually_exclusive_group()
        group.add_argument("--resume-hold-receipt", type=Path)
        group.add_argument("--assigned-receipt", type=Path)
    args = parser.parse_args(argv)
    if bool(args.output) == bool(args.out):
        parser.error("Specify one output directory using OUTPUT or --out")
    folder = (args.output or args.out).resolve()
    source = args.policy.read_text(encoding="utf-8") if command == "run" else None
    if source is not None and not 0 < len(source) <= 65536:
        parser.error("A policy must contain 1–65536 characters")
    if getattr(args, "recording", None):
        metadata = json.loads((args.recording / "receipt.json").read_text())
        frame = Frame.from_recording(args.recording)
        if command == "run":
            if args.primitives or args.camera_profile or args.resume_hold_receipt or args.assigned_receipt:
                parser.error("A recorded observation supports state, image, artifact and show")
            check_budget_options(1, args.budget_s)
            IsolatedArm.check_runtime()
        folder.mkdir(parents=True, exist_ok=False)
        save_card(frame, folder, metadata)
        if command == "card":
            print(folder / "card.json")
            return 0
        policy = SavedProgram(Lift2Backend(frame, None), folder, source, "observe", args.budget_s)
        policy.act()
        write(folder / "replay-result.json", {"mode": "recorded observation", "official_score": None,
                                            "feedback": policy.feedback, "stop_reason": policy.stop_reason})
        print(folder / "replay-result.json")
        return int(policy.stop_reason == "program_error")
    primitives = {"full": "hybrid", "no-vla": "geometry"}.get(args.primitives, args.primitives or "hybrid")
    return run(folder, args.checkpoint.resolve(), args.resume_hold_receipt, attached_receipt=args.assigned_receipt,
               provider=getattr(args, "provider", "buycode"), primitives=primitives, arm=getattr(args, "arm", "program"),
               calibration=args.camera_profile, max_turns=getattr(args, "max_turns", 1), budget_s=args.budget_s,
               program=source, expected_task=getattr(args, "expect_task", None),
               planner_note=getattr(args, "planner_note", None), skill_on_demand=getattr(args,"on_demand_skill",True))


if __name__ == "__main__":
    sys.exit(dispatch("play", sys.argv[1:]))
