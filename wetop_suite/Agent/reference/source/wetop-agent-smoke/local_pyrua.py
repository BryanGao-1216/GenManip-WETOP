"""Run one runtime-generated PyRUA program episode in the local WET-OP validator."""
import argparse
from contextlib import ExitStack
import json
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace


def local_instructions(primitives, args, episode):
    from pyrua_responses import planner_instructions

    instructions = planner_instructions(primitives, "program", episode=episode, local_validation=True,
                                        skill_on_demand=args.on_demand_skill).replace(
        "The platform supplies the official score.", "The local WET-OP evaluator scores the task.")
    capabilities = ("Local SAM3 is available." if args.no_vla else
                    "Local SAM3 and the step-16000 pi0.5 policy are available.")
    parts = [instructions, capabilities]
    if args.planner_note:
        parts.append(args.planner_note)
    return "\n\n".join(parts)


def main(replay_type=None, *, planner_factory=None, key_reader=None):
    from probe import prepared_case
    from wetop_task_context import CARDS, FLASK_TRANSFER
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--task", choices=sorted(p.stem for p in CARDS.glob("task_*.md")),
                     help="WET-OP task ID. The corresponding local validation scene must be installed.")
    cli.add_argument("--approx-stopper", action="store_true", help="Build the local diagnostic stopper fixture")
    cli.add_argument("--verify-stopper", action="store_true", help="Qualify the diagnostic fixture without a policy")
    cli.add_argument("--checkpoint", type=Path, default=Path("step-16000"))
    cli.add_argument("--num-steps", type=int, help="Override this local run's physical-step horizon")
    cli.add_argument("--compact-transit", action="store_true",
                     help="Finish loaded transport waypoints early when measured joints have settled")
    cli.add_argument("--planner-note", help="Additional instructions for this local episode")
    cli.add_argument("--live-four-views", action="store_true",
                     help="Include the four current RGB views on every planner decision, even at a stationary tick")
    cli.add_argument("--on-demand-skill", action="store_true", default=True,
                     help="Let the planner choose tools and request the task or Lift2 body skill through use_skill")
    cli.add_argument("--match-reset", type=Path, help="Check the initial scene against a prior reset before inference")
    cli.add_argument("--record-pour-physics", action="store_true",
                     help="Record native vessel contacts and particle trajectories for local post-episode analysis")
    cli.add_argument("--unguarded-pour-playback", action="store_true",
                     help="Use the local tested clearance setting for pour_relative advance, hold and recover.")
    cli.add_argument("--no-vla", action="store_true",
                     help="Remove the pi0.5 tools and skip loading the policy, keeping the selected motion tools")
    motion = cli.add_mutually_exclusive_group()
    motion.add_argument("--locate-only", action="store_true",
                        help="Use the migrated RGB locate with basic arm/gripper commands and pi0.5")
    motion.add_argument("--no-grasp-guard", action="store_true",
                        help="Use direct approach and closure (default for the local pouring task)")
    motion.add_argument("--grasp-guard", dest="no_grasp_guard", action="store_false",
                        help="Use guarded approach and closure (default for other tasks)")
    cli.set_defaults(no_grasp_guard=None)
    cli.add_argument("--reuse-demo-review", type=Path,
                     help="Use the already completed BuyCode study of the supplied demonstration sample")
    context = cli.add_mutually_exclusive_group()
    context.add_argument("--demo-sample", type=Path,
                         help="Study a prepared, time-aligned four-camera demonstration before the live reset")
    context.add_argument("--continue-from", type=Path,
                         help="Carry a completed local program conversation through a fresh scene reset")
    context.add_argument("--extend-from", type=Path,
                         help="Restore an active local pour at its former step limit, then resume its planner")
    context.add_argument("--replay-goals", type=Path,
                         help="Replay recorded tool goals offline until the tool result or wrist state diverges")
    args = cli.parse_args()
    if args.num_steps is not None and args.num_steps < 1:
        cli.error("--num-steps must be positive")
    extension = None
    if args.extend_from:
        from pyrua_horizon import PourExtension
        extension = PourExtension(args.extend_from, args.num_steps)
        args.match_reset = extension.source / "reset-liquid/check.json"
        args.task = args.task or extension.receipt["task_id"]
    replay = None
    if args.replay_goals:
        from pyrua_goal_replay import RecordedGoals
        replay = (replay_type or RecordedGoals)(args.replay_goals)
        if args.verify_stopper or args.planner_note:
            cli.error("A goal replay uses its recorded episode and commands")
        args.task = args.task or replay.receipt.get("task_id")
        profile = replay.receipt["primitives"].removesuffix("-no-vla")
        if profile not in {"hybrid-direct", "hybrid", "locate-only"}:
            cli.error("This recorded motion profile cannot be restored")
        args.locate_only, args.no_grasp_guard = profile == "locate-only", profile == "hybrid-direct"
        args.no_vla = True
    args.task = args.task or FLASK_TRANSFER
    if args.no_grasp_guard is None:
        args.no_grasp_guard = args.task == FLASK_TRANSFER and not args.locate_only
    if args.reuse_demo_review and not args.demo_sample:
        cli.error("--reuse-demo-review requires the matching --demo-sample")
    repo = Path.cwd()
    fixture = args.approx_stopper or args.verify_stopper
    if fixture:
        import stopper_fixture
        if args.task != stopper_fixture.TASK or args.demo_sample or args.continue_from or args.match_reset:
            cli.error("Select the stopper task without pouring data or prior history for the local fixture")
    try:
        cfg = stopper_fixture.configure(repo) if fixture else prepared_case(repo, args.task)
    except (FileNotFoundError, ValueError) as exc:
        cli.error(str(exc))
    flask_transfer = args.task == FLASK_TRANSFER
    if not flask_transfer and (args.demo_sample or args.match_reset or args.record_pour_physics or args.unguarded_pour_playback):
        cli.error("The supplied pouring demonstration and liquid reset comparison belong to the flask-transfer task")
    if flask_transfer and args.no_grasp_guard and not (replay or args.match_reset or args.continue_from or args.demo_sample):
        args.match_reset = Path(__file__).with_name("lift2_pour_seed000_reset.json")
    folder = args.output.resolve()
    checkpoint = None if args.no_vla else args.checkpoint.resolve(strict=True)
    primitives = "locate-only" if args.locate_only else "hybrid"
    if args.no_grasp_guard:
        primitives = "hybrid-direct"
    if args.no_vla:
        primitives += "-no-vla"
    if extension:
        old = extension.receipt
        previous_unguarded_playback = old.get("pour_playback_clearance", True) is False
        if (old["task_id"] != args.task or old["primitives"] != primitives
                or old["checkpoint"] != (str(checkpoint) if checkpoint else None)
                or old["live_four_views"] != args.live_four_views
                or previous_unguarded_playback != args.unguarded_pour_playback
                or not (args.record_pour_physics and args.on_demand_skill)):
            cli.error("The continuation requires the original task, robot, perception and playback configuration")
    folder.mkdir(parents=True, exist_ok=False)

    from buycode_smoke import prompt_key
    from eval_artifacts import write_json

    receipt = dict(benchmark="wetop_local_approximation" if fixture else "wet_op_bench_validation", workers=["0"], local=True, arm="program",
                   primitives=primitives, checkpoint=str(checkpoint) if checkpoint else None, effort="high",
                   task_id=args.task, rubric_delivery="on_demand")
    if replay:
        receipt.update(arm="offline_replay", source_recording=str(replay.folder), external_model_requests=0,
                       pi05_calls=0, effort=None)

    def save(**items):
        receipt.update(items)
        write_json(folder / "receipt.json", receipt)

    app = planner = recorder = None
    key = ""
    policy_time = None
    prior_context = []
    try:
        if args.demo_sample:
            from demo_multiview import POUR_FOCUS, VIEWS, digest, live_study_context, study
            sample = args.demo_sample.resolve(strict=True)
            index = json.loads((sample / "alignment.json").read_text())
            source = Path(index["source"])
            expected_names = {"episode_000000.parquet", *(view + ".mp4" for view in VIEWS)}
            if set(index["source_sha256"]) != expected_names or any(
                digest(source / name) != sha for name, sha in index["source_sha256"].items()
            ):
                raise ValueError("Source trajectory or videos no longer match the sampled demonstration")
            save(demonstration_source=str(source), demonstration_sample=str(sample))
        if args.continue_from:
            from retry_history import pyrua_reset_context
            previous = args.continue_from.resolve(strict=True)
            prior_context, manifest = pyrua_reset_context(previous, folder / "context")
            save(continued_from=str(previous), previous_turns=sum(a["turns"] for a in manifest["attempts"]),
                 retained_study=manifest["demonstration"], context_manifest="context/manifest.json")
        if extension:
            save(extended_from=str(extension.source), checkpoint_tick=extension.tick,
                 standard_horizon=cfg["num_steps"], extension_horizon=args.num_steps)
        if not args.verify_stopper and not (replay or extension):
            save(stage="awaiting_buycode_key")
            title = f"BuyCode Key · 本地 WET-OP · {args.task} · PyRUA / high"
            key = (key_reader or prompt_key)(title)
        if args.demo_sample:
            save(stage="studying_demonstration", demonstration_samples=len(index["frame_indices"]))
            if args.reuse_demo_review:
                from demo_multiview import reuse_study
                original = args.reuse_demo_review.resolve(strict=True)
                study_path = reuse_study(original, index, folder / "demonstration", focus=POUR_FOCUS)
                save(demonstration_study_origin=str(original))
            else:
                study_path = study(sample, key, folder / "demonstration", focus=POUR_FOCUS)
            prior_context = live_study_context(study_path)
            reviewed = json.loads(study_path.read_text())
            save(demonstration_reviewed=True, demonstration_response_id=reviewed["response_id"],
                 demonstration_reference_frames=reviewed["reference_image"]["frames"])
        save(stage="starting_local_isaac")
        from isaacsim import SimulationApp
        sys.argv = sys.argv[:1]
        app = SimulationApp(dict(headless=True, multi_gpu=False, active_gpu=0, physics_gpu=0))

        import carb
        import cv2
        from pxr import PhysxSchema
        from genmanip.core.evaluator.env import IsaacEvalEnvRay
        from genmanip.utils.standalone.file_utils import load_default_config, load_dict_from_pkl
        from eval_artifacts import check_initial_liquid, measure_liquid, record_flask_motion
        from eval_core import EvalCase
        from online_pour import CAPTURE_TICKS, render
        from online_pour_policy import append
        from online_pyrua import LoggedPolicy, RecordingWorker, reset_frame, save_card, save_result
        from pyrua_programs import IsolatedArm, methods
        from pyrua_responses import BuyCodeCells, DEFAULT_TURNS, DEFAULT_BUDGET_S
        from pyrua_lift2_sight import CameraRig, Lift2Sight
        from verify_pyrua_geometry import CAMERAS, LocalWorker, local_calibration
        from vessel_contacts import log_vessel_contacts

        if not replay:
            IsolatedArm.check_runtime()
        cv2.setNumThreads(1)
        task = cfg["task_name"]
        for field in list(cfg["physics_scene_config"]):
            if not hasattr(PhysxSchema.PhysxSceneAPI, f"Create{field}Attr"):
                del cfg["physics_scene_config"][field]
        paths = load_default_config(str(repo), "default.json")
        paths["EVAL_RESULT_DIR"] = str(folder / "native")
        if fixture:
            stopper_fixture.create_scene(repo, folder / "fixture", cfg, paths)
        carb.settings.get_settings().set_int("/app/runLoops/main/rateLimitFrequency", 120)
        opts = SimpleNamespace(num_steps=args.num_steps or cfg["num_steps"], run_id="local-pyrua", save_process=False,
                               episode_recorder_save_every=0, without_render=False,
                               random_randomization=False, is_relative_action=False)
        for view in CAMERAS:
            (folder / "rgb" / view).mkdir(parents=True)
        if replay:
            if (replay.receipt.get("camera_names") != dict(CAMERAS) or replay.receipt.get("horizon") != opts.num_steps
                    or replay.receipt.get("benchmark") != receipt["benchmark"]):
                raise ValueError("Local replay configuration differs from the recording")
        else:
            save(model=BuyCodeCells.model, provider=BuyCodeCells.host, api="/v1/responses",
                 max_turns=DEFAULT_TURNS, budget_s=DEFAULT_BUDGET_S)
        save(stage="resetting", camera_names=CAMERAS,
             camera_config=cfg["domain_randomization"]["cameras"]["config_path"],
             capture_ticks=CAPTURE_TICKS, physics_hz=round(1/cfg["physics_dt"]), horizon=opts.num_steps)
        with ExitStack() as setup:
            if args.record_pour_physics:
                from vessel_contacts import prearm_vessel_reports, verify_vessel_reports
                vessels = ("conical_flask", "graduated_cylinder")
                setup.enter_context(prearm_vessel_reports(vessels))
            env = IsaacEvalEnvRay(opts, app, paths, str(repo), benchmark_id="wetop-local-pyrua")
            case = EvalCase(env, cfg)
        if args.record_pour_physics:
            save(contact_report_bodies=verify_vessel_reports(case, vessels), contact_reporting_since_tick=0)
        if args.verify_stopper:
            from stopper_observer import qualify
            qualify(case, folder)
            save(stage="fixture_verified", qualification="fixture-qualification.json")
            return 0
        if flask_transfer:
            source = Path(paths["TASKS_DIR"]) / case.info["task"] / case.info["seed"] / "meta_info.pkl"
            task_data = load_dict_from_pkl(str(source))["task_data"]
            initial_liquid = check_initial_liquid(case, task_data, folder / "reset-liquid")
            if replay or args.continue_from or args.match_reset:
                from eval_artifacts import require_matching_start
                reference = (replay.folder / "reset-liquid/check.json" if replay else
                             args.match_reset or (previous / "reset-liquid/check.json"))
                require_matching_start(json.loads(reference.read_text()), initial_liquid)
                save(reset_matched_previous=True)
        worker = LocalWorker(case)
        obs = worker.observation(case.obs)
        first = reset_frame(obs)
        profile, _ = local_calibration(case, first)
        save_card(first, folder, dict(benchmark=receipt["benchmark"], task_name=task,
                                      seed=case.info["seed"], num_steps=env.num_steps))
        write_json(folder / "local-camera-rig.json", profile)
        recorder = RecordingWorker(worker, folder, obs, save, local=True)
        available = methods(primitives)
        save(stage="configuring_controller", tick=0, episode=first.episode, instruction=first.task,
             robot=obs["robot_id"], seed=case.info["seed"], initial_state=first.measured(),
             available_methods=list(available))
        with ExitStack() as stack:
            sight = Lift2Sight(CameraRig(profile), locate_only=args.locate_only)
            stack.callback(sight.client.close)
            sam_capabilities = sorted(sight.client.info().capabilities)
            if not {"text_segmentation", "point_segmentation"}.issubset(sam_capabilities):
                raise RuntimeError("SAM3 did not advertise the required visual capabilities")
            sight.rig.views(first)
            predict_frame = None
            if checkpoint is not None:
                from embo_platform import local_policy
                from hybrid_lift import Lift2Proposals
                save(stage="restoring_pi05")
                address = stack.enter_context(local_policy(checkpoint, folder / "pi05.log"))
                pi = stack.enter_context(Lift2Proposals(folder, address, None))
                if Path(pi.identity["checkpoint"]).resolve() != checkpoint:
                    raise ValueError("Local policy restored a different checkpoint")
                save(pi05_backend=pi.identity["backend"], manifest_sha256=pi.identity["manifest_sha256"])
                predict_frame = pi.predict_frame

            backend = LoggedPolicy(first, None, client=recorder, sight=sight, policy_predict=predict_frame,
                                   grasp_guard="approach_grasp" in available)
            backend.motion.compact_transit = args.compact_transit
            save(compact_transit=args.compact_transit)
            if args.unguarded_pour_playback:
                from pyrua_relative_pour import RelativePour
                backend.motion.relative_pour = RelativePour(backend.motion, local_unguarded_playback=True)
                save(pour_playback_clearance=False)
            if fixture:
                from stopper_observer import observe_stopper
                stack.enter_context(observe_stopper(case, folder, backend.motion.clearance))
            if flask_transfer:
                stack.enter_context(log_vessel_contacts(case, folder / "vessel-contacts.jsonl",
                                                       report_objects=args.record_pour_physics))
                stack.enter_context(record_flask_motion(case, folder / "vessel-motion.jsonl", record_cylinder=True))

                def sample_liquid():
                    reading = measure_liquid(case, task_data, count_overlap=True)
                    append(folder / "liquid-audit.jsonl", reading)
                    return reading

                sample_liquid()
                record_pose = case.physics_observer

                def audit():
                    record_pose()
                    if case.sim_steps % 120 == 0:
                        sample_liquid()

                case.physics_observer = audit
                if args.record_pour_physics:
                    from eval_artifacts import record_particle_positions
                    stack.enter_context(record_particle_positions(case, task_data, folder / "particle-positions.npy"))
            save(stage="started", sam_capabilities=sam_capabilities, sam_client_enabled=True,
                 grasp_guard_enabled=backend.motion.grasps is not None,
                 vessel_tracking_enabled=sight.rims is not None,
                 visual_servo_enabled=backend.motion.visual_servo is not None,
                 locate_implementation=f"{sight.locate.__module__}.{sight.locate.__qualname__}")
            if replay:
                report = replay.run(backend)
                write_json(folder / "goal-replay.json", report)
                save(planner_stop_reason=report["status"], archived_calls_executed=report["calls_executed"],
                     planner_last_tick=backend.tick)
                if report["status"] == "replan_required":
                    # Freeze the local scene at the divergence. Holding to the horizon would manufacture a result.
                    save(stage="replan_required", tick=backend.tick)
                    return 0
            else:
                if extension:
                    save(stage="restoring_native_prefix")
                    checkpoint_status = extension.restore(backend, sample_liquid, folder)
                    save(stage="awaiting_buycode_key", tick=backend.tick, checkpoint_verified=True)
                    key = prompt_key(f"BuyCode Key · WET-OP · 从第 {backend.tick} 步续跑至 {opts.num_steps} 步")
                instructions = local_instructions(primitives, args, first.episode)
                planner = (planner_factory or BuyCodeCells)(backend, folder, key, save, primitives=primitives, arm="program",
                                       skill_on_demand=args.on_demand_skill, local_validation=True,
                                       live_four_views=args.live_four_views, physics_horizon=opts.num_steps)
                planner.prior_context = prior_context
                planner.instructions = instructions
                if extension:
                    extension.restore_history(planner, checkpoint_status, opts.num_steps)
                    save(restored_planner_turns=planner.turn, first_live_tick=backend.tick)
                (folder / "instructions.txt").write_text(planner.instructions)
                save(toolset=[tool["name"] for tool in planner.tools], prior_context_items=len(prior_context),
                     live_four_views=args.live_four_views)
                start = time.monotonic()
                try:
                    finish = planner.act()
                finally:
                    policy_time = time.monotonic() - start
                save(planner_finish=finish, planner_stop_reason=planner.stop_reason, planner_last_tick=backend.tick,
                     pi05_calls=backend.serial, planner_turns=planner.turn)
            if recorder.terminal is None:
                if backend.closed or (planner and finish is None and planner.stop_reason is None):
                    raise RuntimeError("No confirmed state from which to complete local scoring")
                save(stage="holding_for_score", finish_tick=recorder.tick)
                recorder.finish_with_hold()
            if flask_transfer:
                write_json(folder / "final-liquid.json", sample_liquid())
            save(stage="scored", tick=recorder.tick)
    except BaseException as exc:
        message = str(exc)
        trace = traceback.format_exc()
        for secret in (key, getattr(planner, "key", "")):
            if secret:
                message, trace = message.replace(secret, "[redacted]"), trace.replace(secret, "[redacted]")
        save(stage="interrupted", failed_stage=receipt.get("stage"), error=message[:600],
             error_type=type(exc).__name__)
        (folder / "error.txt").write_text(trace)
    finally:
        try:
            if recorder is not None:
                if planner is not None:
                    save(api_attempts=planner.attempts, planner_turns=planner.turn, usage=planner.usage)
                save_result(folder, receipt, planner, recorder, policy_time)
                save(video_streams=len(render(folder)))
        finally:
            if app is not None:
                app.close()
    return 0 if receipt.get("local_terminal") and receipt.get("stage") == "scored" else 1


if __name__ == "__main__":
    sys.exit(main())
