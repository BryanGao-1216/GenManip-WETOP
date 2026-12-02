"""Isolated, hold-only compatibility probe for two agent tool stacks."""

import argparse
import importlib.util
import io
import json
import sys
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml
from PIL import Image
from wetop_cameras import NATIVE_SIZES

ARMS = ("left", "right")
PARTITION = slice(0, 6), slice(8, 14)
FINGERS = slice(6, 8), slice(14, 16)
GPT_SOURCE = Path("robodojo/robodojo_server/gpt_only_client.py")
POSITION_TOLERANCE = 1e-6


def prepared_case(repo, task_id="task_01_pour_flask_to_cylinder"):
    task_dir = repo / "configs/tasks/scientific_experiments" / task_id
    source = task_dir / "validation/mixed/mixed_1.yml"
    if not source.is_file():
        raise FileNotFoundError(f"Local validation configuration is missing for {task_id}: {source}")
    cfg = yaml.safe_load(source.read_text())["evaluation_configs"][0]
    if task_id not in cfg["task_name"].split("/"):
        raise ValueError(f"Requested {task_id}, configuration assigns {cfg['task_name']}")
    local_scene = cfg["usd_name"].removesuffix("/scene") + "/scene_local_material"
    if (repo / "saved/assets" / (local_scene + ".usda")).is_file():
        cfg["usd_name"] = local_scene
    cameras = cfg["domain_randomization"]["cameras"]
    requested = repo / cameras["config_path"]
    if not requested.is_file() and requested.name == "fixed_camera_lift2_scientific_experiments.yml":
        cameras["config_path"] = str(Path(__file__).resolve().with_name("lift2_validation_cameras.yml"))
    cfg["rendering_dt"] = 1 / round(1 / cfg["rendering_dt"])
    return cfg


def camera_frames(obs):
    frames = {}
    for key, value in obs.items():
        if not key.startswith("video.") or not isinstance(value, dict) or value.get("type") != "jpeg_bytes":
            continue
        name = key.removeprefix("video.").removesuffix("_view")
        with Image.open(io.BytesIO(value["data"])) as image:
            frame = np.asarray(image.convert("RGB")).copy()
        if frame.shape[1::-1] != NATIVE_SIZES.get(name):
            raise ValueError(f"Invalid frame for {name}: {frame.shape}")
        frames[name] = frame
    if set(frames) != set(NATIVE_SIZES):
        raise ValueError(f"Expected 4 camera images, got {list(frames)}")
    return {name: frames[name] for name in NATIVE_SIZES}


def hold_action(targets):
    """Use measured absolute joint and finger positions and zero relative base motion."""
    targets = np.asarray(targets, dtype=float)
    if targets.shape != (16,) or not np.isfinite(targets).all():
        raise ValueError("Expected 16 finite Lift2 joint and finger positions")
    return {"action": targets.tolist(), "control_type": "joint_position", "is_rel": False,
            "base_motion": [0., 0., 0.], "base_is_rel": True}


class Case:
    def __init__(self, env, cfg):
        self.env = env
        self.obs, self.info = env.reset("000", cfg)
        self.frames = camera_frames(self.obs)
        self.embodiment = env.scene.robot_list[0]
        self.id = uuid.uuid4().hex
        self.steps = 0
        self.done = False
        self.score = None
        self.instruction = env.instruction
        self.dt = cfg["physics_dt"]
        if self.joints().shape != (16,):
            raise ValueError("Lift2/R5a requires sixteen arm and finger targets")

    def joints(self):
        return np.asarray(self.embodiment.robot.get_joint_positions())[self.embodiment.default_dof_indices]

    def eef(self):
        poses = self.embodiment.fk_single(self.embodiment.robot.get_joint_positions())
        return {name: {"position": position.tolist(), "quaternion_wxyz": quaternion.tolist()}
                for name, (position, quaternion) in zip(ARMS, poses)}

    def grip(self, arm):
        return float(np.clip(np.mean(self.joints()[FINGERS[arm]]) / 0.044, 0.0, 1.0))

    def step(self, targets):
        if self.done or self.steps >= 1:
            raise ValueError("This probe allows one hold per reset")
        if not np.allclose(targets, self.joints(), atol=POSITION_TOLERANCE, rtol=0):
            raise ValueError("This probe accepts measured joint and finger targets only")
        before = self.env.scene.world.current_time_step_index
        obs, score, done, details = self.env.step(hold_action(targets))
        after = self.env.scene.world.current_time_step_index
        if after != before + 1 and not (before == after == 0 and self.env._step_cnt == 1):
            raise RuntimeError(f"Expected one native step, world counter {before} -> {after}, info {details}")
        self.steps = int(self.env._step_cnt)
        self.done = bool(done)
        self.score = float(score) if score is not None else None
        if self.steps != 1 or details.get("termination_reason"):
            raise RuntimeError(f"Simulator reprised an invalid control state: {details}")
        self.obs = obs
        self.frames = camera_frames(obs)


def exercise_uni(case, output, planner=None):
    from uni_robot_agent import Session, SessionConfig
    from uni_robot_agent.artifacts.store import ArtifactStore
    from uni_robot_agent.integrations import _INTEGRATION_REGISTRY, load_integration
    from uni_robot_agent.integrations.gripper import CLEAN_TOOLS, DIRECT_TOOLS, build_gripper_spec, create_session
    from uni_robot_agent.integrations.robolab.environment.executor import MainThreadExecutor
    from uni_robot_agent.services.environment.contracts import (
        ArmCommand, ArmControlCapabilities, ArmDescription, ArmState, CameraDescription, EnvironmentDescription,
        EnvironmentState, EpisodeInfo, Pose, RequestRejected, StepReceipt,
    )
    from uni_robot_agent.services.environment.routes import build_router
    from uni_robot_agent.services.environment.service import EnvironmentService
    from uni_robot_agent.services.environment.snapshots import CameraFrame, CapturedObservation
    from uni_robot_agent.services.hosting import HttpServer, create_app

    try:
        load_integration("wetop")
    except ValueError as error:
        stock = str(error)
    else:
        raise RuntimeError("Expected WET-OP to be absent in this installation")

    owner = MainThreadExecutor()
    evaluation = planner is not None
    if evaluation:
        from eval_core import SUBSTEPS, targets_from_decision, to_rotation
    stride = SUBSTEPS if evaluation else 1
    max_ticks = (case.env.num_steps + stride - 1) // stride if evaluation else 1
    description = EnvironmentDescription(
        arms=[ArmDescription(name=name, control_frame=f"lift2_{name}_curobo",
                             grasp_site_description="Lift2 control flange",
                             rotation_radius_m=0.0,
                             joint_names=[f"{name}_joint_{i + 1}" for i in range(6)],
                             control=ArmControlCapabilities(commands=["pose"],
                                 rotation="full" if evaluation else "fixed",
                                 gripper="continuous" if evaluation else "fixed"))
              for name in ARMS],
        cameras=[CameraDescription(name=name, has_depth=False, has_calibration=False) for name in case.frames],
        control_frequency_hz=1 / (case.dt * stride), max_episode_steps=max_ticks,
        observation_interval_steps=1 if evaluation else 5,
    )

    class HoldBackend:
        def read_state(self):
            return owner.run(self.state)

        def state(self):
            joints, poses = case.joints(), case.eef()
            return EnvironmentState(state_version=case.steps, native_steps=case.steps,
                                    ended=case.done or case.steps >= max_ticks,
                                    arms={name: ArmState(
                                        joints=joints[PARTITION[i]].tolist(),
                                        control_pose=Pose(position=poses[name]["position"],
                                                          quaternion=poses[name]["quaternion_wxyz"]),
                                        gripper=case.grip(i),
                                        gripper_command=case.gripper_goals[i] if evaluation else case.grip(i))
                                          for i, name in enumerate(ARMS)})

        def capture(self, cameras=None, *, high_resolution=False):
            return owner.run(lambda: CapturedObservation(
                case.id, case.steps, time.time(), self.state().model_dump(mode="json"),
                {name: CameraFrame(case.frames[name]) for name in cameras or case.frames}))

        def step_pose(self, command):
            def run():
                if set(command.arms) != set(ARMS):
                    raise RequestRejected("Only complete two-arm holds are available")
                measured = self.state()
                if evaluation:
                    targets = case.eef()
                    for name, goal in command.arms.items():
                        if not isinstance(goal, ArmCommand):
                            raise RequestRejected("WET-OP accepts complete dual-arm pose commands")
                        targets[name] = {"position": list(goal.pose.position),
                                         "quaternion_wxyz": list(goal.pose.quaternion), "gripper": goal.gripper}
                    native, g, diagnostics = case.solve(targets)
                    case.advance(native, g, diagnostics)
                    return StepReceipt(accepted=True, state=self.state(), diagnostics={
                        "executed_steps": 1, "native_physics_steps": case.sim_steps, "ik": diagnostics})
                for i, name in enumerate(ARMS):
                    goal, start = command.arms[name], measured.arms[name]
                    if (not isinstance(goal, ArmCommand)
                            or not np.allclose(goal.pose.position, start.control_pose.position,
                                               atol=POSITION_TOLERANCE, rtol=0)
                            or abs(np.dot(goal.pose.quaternion, start.control_pose.quaternion)) < 1 - POSITION_TOLERANCE
                            or abs(goal.gripper - case.grip(i)) > POSITION_TOLERANCE):
                        raise RequestRejected("Only measured end-effector poses and unchanged grippers are supported")
                case.step(case.joints().copy())
                return StepReceipt(accepted=True, state=self.state(), diagnostics={"executed_steps": 1})
            try:
                return owner.run(run)
            except Exception:
                traceback.print_exc()
                raise

        def finish(self, reason, status=None):
            if evaluation:
                return owner.run(lambda: case.terminal_result or {
                    "reason": reason, "claimed_status": status, "task_success": None,
                    "native_steps": case.sim_steps, "failure_category": "evaluation_interrupted"})
            return {"reason": reason, "claimed_status": status, "task_success": None, "native_steps": case.steps,
                    "failure_category": "compatibility_probe", "native_result": {"last_score": case.score}}

        def close(self):
            pass

    info = EpisodeInfo(episode_id=case.id, task=case.instruction, integration="wetop",
                       environment=description, metadata={"seed": "000"})
    service = EnvironmentService(HoldBackend(), info, ArtifactStore(output / "uni-service"))
    service.initialize()
    server = HttpServer(create_app(build_router(service)))
    def spec():
        return build_gripper_spec(name="wetop", create_session=create_session,
                                  tool_profiles={"clean": CLEAN_TOOLS, "direct": DIRECT_TOOLS})
    _INTEGRATION_REGISTRY["wetop"] = SimpleNamespace(get_integration_spec=spec)

    def agent_tools():
        config = SessionConfig(integration="wetop", env_url=server.url, no_sam3=True,
                               tool_profile="direct" if evaluation else "clean",
                               output_dir=output / "uni-agent", telemetry="off",
                               save_exchanges=False, tool_return_mode="immediate")
        with Session(config) as session:
            captured = session.tools.call("capture_scene", timeout=30)
            assert captured.success and len(captured.images) == 4, captured.to_dict()
            if evaluation:
                reason = "native_terminal"
                feedback = ""
                while not owner.run(lambda: case.done):
                    decision, targets = owner.run(lambda: get_decision(case, planner, feedback))
                    if decision["stop"]:
                        owner.run(case.hold_to_terminal)
                        reason = "planner_stop_then_native_hold"
                        break
                    arguments = {"targets": [
                        {"arm": name, "pose": entry["position"] + to_rotation(entry["quaternion_wxyz"]).as_euler("xyz").tolist(),
                         "gripper": entry["gripper"]}
                        for name, entry in targets.items()], "max_steps": 5}
                    before = owner.run(lambda: case.sim_steps)
                    reply = session.tools.call("move", arguments, timeout=120)
                    data = reply.to_dict()
                    feedback = str(reply.error or data.get("feedback", {}).get("stop_reason", ""))
                    if data.get("execution_uncertain"):
                        raise RuntimeError("uni-robot-agent reported an unacknowledged action")
                    if owner.run(lambda: case.sim_steps) == before:
                        held = session.tools.call("hold", {"steps": 1}, timeout=120)
                        if not held.success or owner.run(lambda: case.sim_steps) == before:
                            raise RuntimeError(f"Both move and hold returned no execution: {feedback}")
                    owner.run(lambda: record_decision(case, decision, feedback, "uni_robot_agent"))
                return owner.run(lambda: case.terminal(reason))
            held = session.tools.call("hold", {"steps": 1}, timeout=30)
            if not held.success or case.steps != 1:
                env = session._assembly.integration_session.episode.env
                identity = env.pending_request_id
                receipt = env.request_status(identity) if identity else None
                raise RuntimeError(f"Hold failed: {held.to_dict()}, receipt={receipt}")
            return {"stock_integration": stock, "tools": ["capture_scene", "hold"], "cameras": len(captured.images),
                    "native_steps": case.steps, "action_width": 16, "score": case.score}

    try:
        server.start_background()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(agent_tools)
            while not future.done():
                owner.pump()
            return future.result()
    finally:
        _INTEGRATION_REGISTRY.pop("wetop", None)
        server.stop()
        service.close()
        owner.close()


def get_decision(case, planner, feedback, *, max_attempts=3, retry_backoff_s=0):
    from eval_core import targets_from_decision
    for attempt in range(1, max_attempts + 1):
        try:
            decision = planner.request(case, feedback)
            targets = targets_from_decision(case, decision)
            if getattr(case, "gate", None) is not None:
                targets = case.gate.apply(case, decision, targets)
            return decision, targets
        except (ValueError, KeyError, TypeError) as error:
            feedback = f"Invalid previous response: {type(error).__name__}. Return the exact JSON schema."
            if attempt == max_attempts:
                raise RuntimeError(f"No executable API decision after {attempt} attempts: {type(error).__name__}") from error
        except (TimeoutError, OSError, RuntimeError) as error:
            if any(f"HTTP {status}" in str(error) for status in (400, 401, 402, 403, 404)):
                raise
            print(f"Inference attempt {attempt} at step {case.sim_steps} failed: {type(error).__name__} {error}", flush=True)
            if attempt == max_attempts:
                raise RuntimeError(f"Inference interrupted at step {case.sim_steps} after {attempt} attempts: {error}") from error
            delay = min(60, retry_backoff_s * 2 ** (attempt - 1)) if retry_backoff_s else 2
            time.sleep(delay)


def record_decision(case, decision, feedback, name):
    case.decision_history.append({"step": case.sim_steps, "decision": decision, "feedback": feedback})
    print(f"{name}: {case.sim_steps}/{case.env.num_steps} physics steps, score={case.score}", flush=True)


def exercise_gpt(case, output, planner=None):
    from hybrid_rollout.robodojo.robodojo_server.validation import angles
    evaluation = planner is not None
    if evaluation:
        from eval_core import SUBSTEPS, to_rotation
    max_ticks = (case.env.num_steps + SUBSTEPS - 1) // SUBSTEPS if evaluation else 1

    # Isolate the three X5-width assumptions in a scratch copy of the real Direct client.
    original = GPT_SOURCE.read_text()
    assert original.count("reshape(-1, 14)") == 2 and original.count("action_dim=14") == 1
    patched = original.replace("reshape(-1, 14)", "reshape(-1, self.native_action_dim)")
    patched = patched.replace("action_dim=14", "action_dim=self.native_action_dim")
    file = output / "gpt_only_client_lift2.py"
    file.write_text(patched)
    qualified_name = "hybrid_rollout.robodojo.robodojo_server._wetop_probe"
    spec = importlib.util.spec_from_file_location(qualified_name, file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class HoldRpc:
        def request(self, op, **payload):
            if op == "metadata":
                return {"task": "wetop_task_01", "instruction": case.instruction,
                        "max_episode_steps": max_ticks, "control_dt": case.dt * (SUBSTEPS if evaluation else 1)}
            if op == "reset":
                return {"episode_id": case.id, "step_id": case.steps, "metadata": {}}
            if payload.get("episode_id") != case.id or payload.get("step_id") != case.steps:
                raise ValueError("Stale WET-OP request")
            if op in ("begin_combination", "switch_control_source", "record_codex_decision"):
                return {"step_id": case.steps, "status": "recorded_locally"}
            if op == "teacher_observation":
                return {"states": case.joints().copy(), **case.frames,
                        "instruction": case.instruction, "remaining_steps": max_ticks - case.steps}
            if op == "eef_joint_target":
                if evaluation:
                    current, targets = case.eef(), {}
                    for i, name in enumerate(ARMS):
                        pose = payload["targets"][name]
                        old = current[name]
                        delta = np.array(pose["position"]) - old["position"]
                        delta *= min(1., .048 / max(float(np.linalg.norm(delta)), 1e-9))
                        rotation = (to_rotation(pose["quaternion_wxyz"])
                                    * to_rotation(old["quaternion_wxyz"]).inv()).as_rotvec()
                        rotation *= min(1., .33 / max(float(np.linalg.norm(rotation)), 1e-9))
                        from scipy.spatial.transform import Rotation
                        quat = Rotation.from_rotvec(rotation) * to_rotation(old["quaternion_wxyz"])
                        g = case.gripper_goals[i]
                        if (g < .5) != pose["gripper_closed"]:
                            g = 0. if pose["gripper_closed"] else 1.
                        targets[name] = {"position": (np.asarray(old["position"]) + delta).tolist(),
                                         "quaternion_wxyz": quat.as_quat(scalar_first=True).tolist(), "gripper": g}
                    action, self.grippers, self.ik = case.solve(targets)
                    return {"action": action, "diagnostics": self.ik}
                for name, pose in case.eef().items():
                    assert np.allclose(pose["position"], payload["targets"][name]["position"])
                    assert np.allclose(pose["quaternion_wxyz"], payload["targets"][name]["quaternion_wxyz"])
                    assert payload["targets"][name]["gripper_closed"] == (case.grip(ARMS.index(name)) < .5)
                # Exact hold uses measured native joints, bypassing inverse kinematics.
                return {"action": case.joints().copy(), "diagnostics": {"mode": "measured_joint_hold"}}
            if op == "chunk_step":
                actions = payload["actions"]
                assert actions.shape == (1, 16)
                if evaluation:
                    case.advance(actions[0], self.grippers, self.ik)
                else:
                    case.step(actions[0])
                success = bool(case.done and case.score is not None and case.score >= 1. - 1e-6
                               and not getattr(case, "failure", None))
                return {"step_id": case.steps,
                        "steps": [{"executed_action": actions[0], "obs": {"states": case.joints()},
                                   "valid": True, "terminated": success, "truncated": case.done and not success,
                                   "success": success}]}
            if op == "finish_pilot":
                if evaluation:
                    score = case.terminal(payload["reason"])
                    return {**score, "terminated": score["task_success"],
                            "truncated": case.done and not score["task_success"], "success": score["task_success"]}
                return {"terminated": False, "truncated": False, "success": False, "native_steps": case.steps}
            raise ValueError(f"Unsupported operation: {op}")

    class Lift2Tools(module.GPTOnlyTools):
        profile = "wetop_lift2_local_hold"
        camera_keys = tuple(case.frames)
        observation_keys = (*camera_keys, "states")
        native_action_dim = 16

        def current_eef(self):
            return {name: angles(dict(pose, gripper_closed=case.grip(i) < .5))
                    for i, (name, pose) in enumerate(case.eef().items())}

        def gripper_history(self, executed):
            return [{name: bool(np.mean(row[FINGERS[i]]) < .022) for i, name in enumerate(ARMS)}
                    for row in executed]

    controller = output / "gpt-agent"
    controller.mkdir()
    tools = Lift2Tools(controller, "wetop_task_01", rpc_factory=lambda *a, **k: HoldRpc(),
                      max_decisions=0 if evaluation else 1)
    arguments = tools.next_call().copy()
    assert arguments.pop("tool") == "robodojo_start"
    packet = tools.start(**arguments)
    if evaluation:
        feedback = ""
        while not case.done:
            decision, goals = get_decision(case, planner, feedback)
            if decision["stop"]:
                case.hold_to_terminal()
                tools.finish("planner_stop_then_native_hold")
                break
            targets = {name: {"position": goal["position"], "quaternion_wxyz": goal["quaternion_wxyz"],
                              "gripper_closed": goal["gripper"] < .5} for name, goal in goals.items()}
            arguments = tools.next_call().copy()
            arguments.pop("tool")
            arguments["response"] = {"mode": "eef", "steps": 5, "request_id": packet["request_id"],
                                     "target": targets, "reason": "Apply the bounded model pose targets."}
            packet = tools.act(**arguments)
            feedback = str(getattr(tools.sim, "ik", {}))
            record_decision(case, decision, feedback, "gpt_as_policy")
        return case.terminal("native_terminal")
    targets = {name: {key: pose[key] for key in ("position", "quaternion_wxyz", "gripper_closed")}
               for name, pose in packet["current_eef"].items()}
    arguments = tools.next_call().copy()
    assert arguments.pop("tool") == "robodojo_act"
    arguments["response"] = {"mode": "eef", "steps": 1, "request_id": packet["request_id"],
                             "target": targets, "reason": "Hold both measured poses for one simulator tick."}
    result = tools.act(**arguments)
    assert result["step_id"] == 1 and tools.counters["gpt_eef_steps"] == 1 and case.steps == 1
    return {"stock_action_width": 14, "action_width": 16, "tools": ["robodojo_start", "robodojo_act"],
            "cameras": len(packet["images"]), "native_steps": case.steps, "score": case.score,
            "eef_hold_uses_measured_joints": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--project", choices=("both", "uni_robot_agent", "gpt_as_policy"), default="both")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=False)
    result_path = options.output / "result.json"
    repo = Path.cwd()
    cfg = prepared_case(repo)
    from isaacsim import SimulationApp
    app = SimulationApp({"headless": True, "multi_gpu": False, "active_gpu": 0, "physics_gpu": 0})
    report = {"seed": "000", "simulator": "Isaac Sim 5.1", "camera_calibration": "Lift2 mounted RGB",
              "planner": "deterministic local hold", "full_task_evaluated": False}
    try:
        import carb
        from pxr import PhysxSchema
        from genmanip.core.evaluator.env import IsaacEvalEnvRay
        from genmanip.utils.standalone.file_utils import load_default_config
        carb.settings.get_settings().set_int("/app/runLoops/main/rateLimitFrequency", 120)
        for key in list(cfg["physics_scene_config"]):
            if not hasattr(PhysxSchema.PhysxSceneAPI, f"Create{key}Attr"):
                cfg["physics_scene_config"].pop(key)
        paths = load_default_config(str(repo), "default.json")
        paths["EVAL_RESULT_DIR"] = str(options.output / "native")
        args = SimpleNamespace(num_steps=None, run_id="agent-smoke", save_process=False,
                               episode_recorder_save_every=0, without_render=False,
                               random_randomization=False, is_relative_action=False)
        env = IsaacEvalEnvRay(args, app, paths, str(repo), benchmark_id="wetop-agent-smoke")
        for name, run in (("uni_robot_agent", exercise_uni), ("gpt_as_policy", exercise_gpt)):
            if options.project not in ("both", name):
                continue
            try:
                print(f"Starting {name}", flush=True)
                case = Case(env, cfg)
                report[name] = run(case, options.output)
            except Exception as error:
                report[name] = {"error": f"{type(error).__name__}: {error}"}
                traceback.print_exc()
            finally:
                result_path.write_text(json.dumps(report, indent=2) + "\n")
    finally:
        app.close()


if __name__ == "__main__":
    main()
