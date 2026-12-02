#!/usr/bin/env python3
"""Run independent, contact-monitored Isaac Sim episodes for a local task selection."""

import argparse
import importlib
import json
import traceback
from contextlib import ExitStack
from pathlib import Path

from agent_location import load_settings
from buycode_transport import BuyCodeAccessError, read_key
from capture import preload_aws_sdk


def selection(value):
    if not isinstance(value, dict) or not value:
        raise ValueError(
            "tasks must map task IDs (1..20), or just all, to positive episode counts"
        )
    result = {}
    for key, count in value.items():
        if type(count) is not int or count <= 0:
            raise ValueError(f"Invalid episode count for {key!r}: {count!r}")
        if key == "all" and len(value) == 1:
            return {n: count for n in range(1, 21)}
        if (
            not isinstance(key, str)
            or not key.isascii()
            or not key.isdecimal()
            or int(key) not in range(1, 21)
        ):
            raise ValueError(f"Unknown task ID: {key!r}")
        n = int(key)
        if n in result:
            raise ValueError(f"Duplicate task: {key}")
        result[n] = count
    return result


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"Duplicate field: {key}")
        result[key] = value
    return result


def write_summary(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def main(argv=None, *, astra_cli=False):
    parser = argparse.ArgumentParser(description=__doc__)
    selection_args = parser.add_mutually_exclusive_group()
    selection_args.add_argument(
        "--config", type=Path, help="JSON task/episode schedule"
    )
    selection_args.add_argument(
        "--task",
        metavar="ID|all",
        help="Run one episode for a task (1..20) or all tasks",
    )
    package = Path(__file__).resolve().parent.parent
    default_suite = (
        package
        if (package / "tasks").is_dir()
        else package.parent / "saved/wetop_suite"
    )
    parser.add_argument("--suite", type=Path, default=default_suite)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    settings = load_settings()
    settings.add_arguments(parser)
    if astra_cli:
        parser.add_argument(
            "action",
            choices=("run", "smoke"),
            help="Full reference Agent rollout or one local SAM3/OpenPI smoke test",
        )
        parser.add_argument("output", type=Path)
        parser.set_defaults(policy="astra", reference_drives=False, reset_check=False)
    else:
        parser.set_defaults(action=None)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument(
            "--reset-check",
            action="store_true",
            help="Measure a one-second PhysX reset",
        )
        parser.add_argument(
            "--policy",
            metavar="astra|expert|MODULE:FACTORY",
            help="Default: full Astra/PyRUA agent. Use expert or an episode factory(task_id, seed) explicitly.",
        )
        parser.add_argument(
            "--reference-drives",
            action="store_true",
            help="Replay the original open-loop joint reference",
        )
    args = parser.parse_args(argv)
    if args.policy is None and not (args.reset_check or args.reference_drives):
        args.policy = "astra"
    astra = args.policy == "astra"
    external = bool(args.policy and args.policy not in ("astra", "expert"))
    smoke = args.action == "smoke"
    try:
        if args.task is not None or (astra_cli and args.config is None):
            schedule = selection({args.task or "1": 1})
        else:
            config_path = args.config or Path(__file__).with_name("benchmark.json")
            config = json.loads(
                config_path.read_text(), object_pairs_hook=unique_object
            )
            schedule = selection(config["tasks"])
        for task in schedule:
            folder = args.suite / f"tasks/task_{task:02}"
            for name in (
                "scene.usdc",
                "task.json",
                "actions.json",
                "joint_reference.json",
                "frames.jsonl",
            ):
                if not (folder / name).is_file():
                    raise ValueError(f"Missing {folder / name}")
        if args.gpu < 0 or args.seed < 0:
            raise ValueError("gpu and seed must be nonnegative")
        if args.reference_drives and (args.policy or args.reset_check):
            raise ValueError("--reference-drives requires a standalone rollout")
        if args.policy and args.reset_check:
            raise ValueError("--policy requires a rollout")
        if external and len(args.policy.split(":")) != 2:
            raise ValueError(
                "Use --policy astra, --policy expert or --policy module:factory"
            )
        if args.output.exists():
            raise ValueError(f"Choose a new output directory: {args.output}")
        runtime = settings.policy_settings(args) if astra else None
        if astra and not args.sam3_url:
            settings.sam3_command(args, args.gpu)
        key = read_key() if astra and not smoke else None
        args.output.mkdir(parents=True, exist_ok=False)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        parser.error(str(exc))

    from physics_probe import close_simulation, simulate

    episodes = []
    summary = {
        "tasks": schedule,
        "base_seed": args.seed,
        "gpu": args.gpu,
        "policy": None
        if args.reset_check
        else args.policy
        or ("reference_joint_drives" if args.reference_drives else "physx_expert"),
        "mode": "pyrua_smoke"
        if smoke
        else "pyrua_rollout"
        if astra
        else "physx_reset"
        if args.reset_check
        else "physx_rigid_motion",
        "episodes": episodes,
        "by_task": {},
    }
    exit_code = 1
    services = ExitStack()
    app = None
    try:
        sam3_url = (
            services.enter_context(settings.sam3_service(args, args.output))
            if astra
            else None
        )
        preload_aws_sdk()
        from isaacsim import SimulationApp

        app = SimulationApp(
            {
                "headless": True,
                "active_gpu": args.gpu,
                "physics_gpu": args.gpu,
                "multi_gpu": False,
                "extra_args": [
                    "--/plugins/carb.tasking.plugin/threadCount=4",
                    "--/persistent/physics/numThreads=1",
                ],
            }
        )
        import numpy as np
        from omni.isaac.core import World

        from Agent import suite as agent_module

        factory = None
        if external:
            module, symbol = args.policy.split(":")
            factory = getattr(importlib.import_module(module), symbol)
        for task, count in schedule.items():
            folder = (args.suite / f"tasks/task_{task:02}").resolve()
            completed = 0
            for episode in range(count):
                seed = int(
                    np.random.SeedSequence([args.seed, task, episode]).generate_state(
                        1
                    )[0]
                )
                dest = args.output / f"task_{task:02}/episode_{episode:04}"
                dest.mkdir(parents=True)
                entry = {
                    "task": task,
                    "episode": episode,
                    "seed": seed,
                    "report": str(
                        (dest / ("smoke.json" if smoke else "probe.json")).relative_to(
                            args.output
                        )
                    ),
                }
                stop_batch = False
                try:
                    if World.instance() is not None:
                        World.instance().stop()
                        World.clear_instance()
                    policy = factory(task, seed) if factory else None
                    if factory and not callable(policy):
                        raise TypeError("Policy factory must return a callable")
                    agent = None
                    if astra:
                        metadata = json.loads((folder / "task.json").read_text())
                        agent = agent_module.SuiteAgent(
                            metadata, seed, dest, key, runtime, sam3_url, smoke=smoke
                        )
                    simulate(
                        app,
                        folder,
                        dest,
                        policy=policy,
                        agent=agent,
                        reset_only=args.reset_check,
                        reference_drives=args.reference_drives,
                    )
                    probe = json.loads((args.output / entry["report"]).read_text())
                    entry["passed"] = probe["execution_passed"]
                except Exception as exc:
                    stop_batch = (
                        isinstance(exc, (BuyCodeAccessError, agent_module.AgentError))
                        and exc.account_error
                    )
                    entry.update(passed=False, error=f"{type(exc).__name__}: {exc}")
                    write_summary(dest / "error.json", entry)
                    entry["report"] = str(
                        (dest / "error.json").relative_to(args.output)
                    )
                episodes.append(entry)
                completed += int(entry["passed"])
                summary["by_task"][f"{task:02}"] = {
                    "requested": count,
                    "completed": episode + 1,
                    "passed": completed,
                    "success_rate": completed / (episode + 1),
                }
                write_summary(args.output / "summary.json", summary)
                print(
                    f"Task {task:02} episode {episode + 1}/{count}: {entry}", flush=True
                )
                if stop_batch:
                    return exit_code
        exit_code = 0 if all(row["passed"] for row in episodes) else 2
    except Exception:
        traceback.print_exc()
    finally:
        services.close()
        if app is not None:
            close_simulation(app, exit_code)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
