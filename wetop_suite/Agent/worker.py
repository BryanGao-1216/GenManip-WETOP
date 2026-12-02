"""Run the pour-2463-v2 controller against one live WET-OP scene."""

import json
import os
import sys
import time
import traceback
from contextlib import ExitStack
from multiprocessing.connection import Connection
from pathlib import Path
from types import SimpleNamespace

from .settings import CONTROLLER, REFERENCE, ROOT, SOURCE
from .wire import AGENT_HZ, VIEWS, receive_message, receive_observation, send_message


class LocalWorker:
    def __init__(self, conn, episode):
        self.conn = conn
        self.episode = episode
        self.step_count = 0

    def step_chunk(self, packet):
        commands = [entry["0"] for entry in packet]
        if not all(
            c["control_type"] == "joint_position"
            and c["is_rel"] is False
            and c["base_is_rel"] is True
            and c["base_motion"] == [0.0, 0.0, 0.0]
            for c in commands
        ):
            raise ValueError("Only the reference worker's absolute Lift2 joint drive is supported")
        send_message(
            self.conn, {"op": "step", "start": self.step_count, "targets": [c["action"] for c in commands]}
        )
        obs, result = receive_observation(self.conn)
        executed = obs["timestep"] - self.step_count
        if (
            obs["episode_id"] != self.episode
            or not 0 < executed <= len(commands)
            or (result is None and executed != len(commands))
        ):
            raise RuntimeError("Invalid acknowledgement from the WET-OP simulator")
        self.step_count = obs["timestep"]
        return {"0": {"obs": obs, "episode_result": result}}, result is not None


def run(conn, config, initial):
    # Import only the suite's existing provider transport. All robot, planning and
    # perception modules below come from the unmodified reference tree.
    sys.path.insert(0, str(ROOT.parent / "tools"))
    import buycode_transport as transport

    sys.path.pop(0)
    sys.path[:0] = list(
        map(
            str,
            (
                CONTROLLER,
                CONTROLLER / ".online-client",
                SOURCE / "PyRUA-Lean/src",
                SOURCE / "uni-robot-agent",
                SOURCE / "GenManip",
            ),
        )
    )

    import cv2
    from embo_platform import local_policy
    from hybrid_lift import Lift2Proposals
    from local_pyrua import local_instructions
    from online_pour import render, write
    from online_pyrua import (
        LoggedPolicy,
        RecordingWorker,
        reset_frame,
        save_card,
        save_result,
    )
    from pyrua_lift2_sight import CameraRig, Lift2Sight
    from pyrua_programs import IsolatedArm, methods
    from pyrua_relative_pour import RelativePour
    from pyrua_responses import BuyCodeCells
    from uni_robot_agent.services.perception.client import PerceptionClient

    class SuitePlanner(BuyCodeCells):
        def response(self, payload):
            content = {k: v for k, v in payload.items() if k not in ("model", "reasoning", "store")}
            self.attempts += 1
            try:
                doc = transport.response(
                    self.key,
                    content,
                    self.folder / "api-events.jsonl",
                    "pyrua_program",
                    request=self.turn,
                    step=self.backend.tick,
                    timeout_s=min(210, self.remaining()),
                )
            except transport.BuyCodeAccessError as error:
                if error.code in {"context_length_exceeded", "context_window_exceeded"}:
                    raise OverflowError("BuyCode context window") from error
                raise
            self.count_usage(doc.get("usage") or {})
            return doc

    cv2.setNumThreads(1)
    folder = Path(config["output"])
    version = json.loads((REFERENCE / "config/version.json").read_text())
    pour = config["task"] == "task_01_pour_flask_to_cylinder"
    profile = "hybrid-direct" if pour else "hybrid"
    receipt = {
        "benchmark": "wetop_suite",
        "reference": version["version"],
        "arm": "program",
        "primitives": profile,
        "seed": config["seed"],
        "task_id": config["task"],
        "model": BuyCodeCells.model,
        "provider": BuyCodeCells.host,
        "effort": "high",
        "physics_hz": AGENT_HZ,
        "horizon": config["horizon"],
        "live_four_views": True,
        "rubric_delivery": "on_demand",
    }

    def save(**updates):
        receipt.update(updates)
        write(folder / "receipt.json", receipt)

    save(stage="starting_controller")
    first = reset_frame(initial)
    for view in VIEWS:
        (folder / "rgb" / view).mkdir(parents=True)
    save_card(
        first,
        folder,
        {
            "benchmark": receipt["benchmark"],
            "task_name": config["task"],
            "seed": config["seed"],
            "num_steps": config["horizon"],
        },
    )
    save(
        episode=first.episode,
        instruction=first.task,
        camera_names=first.camera_sources,
        robot=initial["robot_id"],
    )
    write(folder / "local-camera-rig.json", config["profile"])
    recorder = RecordingWorker(LocalWorker(conn, first.episode), folder, initial, save, local=True)
    IsolatedArm.check_runtime()
    with ExitStack() as resources:
        client = PerceptionClient(config["sam3_url"], timeout_s=60)
        resources.callback(client.close)
        sight = Lift2Sight(CameraRig(config["profile"]), client=client)
        caps = client.info()
        if not {"point_segmentation", "text_segmentation"}.issubset(caps.capabilities):
            raise RuntimeError("SAM3 text and point segmentation are required")
        sight.rig.views(first)
        checkpoint = Path(os.environ["WETOP_CHECKPOINT"]).resolve()
        save(stage="restoring_pi05", checkpoint=str(checkpoint), sam3_model=caps.model)
        bundle = os.environ.get("WETOP_MODEL_BUNDLE")
        if bundle:
            from .bundle_policy import local_bundle

            identity, predict = resources.enter_context(local_bundle(Path(bundle), folder))
            write(folder / "pi05_identity.json", identity)
        else:
            address = resources.enter_context(local_policy(checkpoint, folder / "pi05.log"))
            pi = resources.enter_context(Lift2Proposals(folder, address, None))
            identity, predict = pi.identity, pi.predict_frame
            pins = json.loads((REFERENCE / "config/model-hashes.json").read_text())["checkpoint"]
            if (
                identity["manifest_sha256"] != pins["params/manifest.ocdbt"]
                or identity["norm_sha256"] != pins["assets/lift2/norm_stats.json"]
            ):
                raise RuntimeError(
                    "Bare checkpoint differs from step-16000. For a supplied model bundle, pass its root."
                )
        if Path(identity["checkpoint"]).resolve() != checkpoint:
            raise RuntimeError("OpenPI loaded a different checkpoint than the one requested")
        backend = LoggedPolicy(
            first,
            None,
            client=recorder,
            sight=sight,
            policy_predict=predict,
            grasp_guard="approach_grasp" in methods(profile),
        )
        backend.motion.compact_transit = True
        if pour:
            backend.motion.relative_pour = RelativePour(backend.motion, local_unguarded_playback=True)
        planner = SuitePlanner(
            backend,
            folder,
            config["key"],
            save,
            primitives=profile,
            arm="program",
            skill_on_demand=True,
            local_validation=True,
            live_four_views=True,
            physics_horizon=config["horizon"],
        )
        note = version["planner_note"] if pour and config["horizon"] == 3500 else None
        planner.instructions = local_instructions(
            profile, SimpleNamespace(on_demand_skill=True, no_vla=False, planner_note=note), first.episode
        )
        if bundle:
            planner.instructions = planner.instructions.replace("step-16000 pi0.5", "Lift2 pi0.5")
        (folder / "instructions.txt").write_text(planner.instructions)
        save(
            stage="running",
            toolset=[tool["name"] for tool in planner.tools],
            available_methods=list(methods(profile)),
            pi05_backend=identity["backend"],
            manifest_sha256=identity["manifest_sha256"],
            pi05_cameras=identity["camera_map"],
            model_bundle=bundle,
        )
        start = time.monotonic()
        if config["smoke"]:
            try:
                mask = backend.execute_tool(
                    "segment",
                    {"text_prompt": config["segment_prompt"], "camera": "overlook", "min_score": 0.0},
                )
                candidate = backend.execute_tool("propose_pi05", {"instruction": "Hold both arms still."})
                phase = backend.execute_tool("pour_relative", {"operation": "status"})["phase"]
                if (
                    mask["status"] != "matched"
                    or not mask.get("area_px")
                    or candidate["horizon"] != 50
                    or phase != "registration"
                ):
                    raise RuntimeError(
                        f"Reference smoke failed: SAM3={mask['status']}, horizon={candidate['horizon']}, pour={phase}"
                    )
                save(
                    smoke={
                        "sam3_mask_area_px": mask["area_px"],
                        "pi05_horizon": candidate["horizon"],
                        "pour_phase": phase,
                        "buycode_requests": 0,
                    }
                )
                finish = {"status": "local_smoke"}
            finally:
                planner.toolkit.close()
        else:
            finish = planner.act()
        save(
            planner_finish=finish,
            planner_stop_reason=planner.stop_reason,
            planner_turns=planner.turn,
            pi05_calls=backend.serial,
            api_attempts=planner.attempts,
            usage=planner.usage,
        )
        if recorder.terminal is None:
            if backend.closed:
                raise RuntimeError("Worker state unconfirmed before final scoring")
            recorder.finish_with_hold()
        save(stage="smoke_complete" if config["smoke"] else "scored", tick=recorder.tick)
        save_result(folder, receipt, planner, recorder, time.monotonic() - start)
        save(video_streams=len(render(folder)))
        send_message(
            conn,
            {
                "op": "finished",
                "tick": recorder.tick,
                "report": {
                    "reference": receipt["reference"],
                    "task_id": config["task"],
                    "model": receipt["model"],
                    "pi05_calls": backend.serial,
                    "api_attempts": planner.attempts,
                    "agent_steps": recorder.tick,
                    "video_streams": receipt["video_streams"],
                    **receipt.get("smoke", {}),
                },
            },
        )


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        options = receive_message(channel)
        try:
            initial, _ = receive_observation(channel)
            run(channel, options, initial)
        except Exception as exc:
            secret = options.get("key")
            message = f"{type(exc).__name__}: {exc}"
            details = traceback.format_exc()
            if secret:
                message, details = (
                    message.replace(secret, "[redacted]"),
                    details.replace(secret, "[redacted]"),
                )
            print(details, file=sys.stderr, flush=True)
            send_message(
                channel,
                {"op": "error", "message": message, "account_error": getattr(exc, "account_error", False)},
            )
            sys.exit(1)
