"""Exercise every wet reset and compare an aligned versus missed open stopcock."""

import argparse
import copy
import json
from pathlib import Path


def controls(suite):
    from liquid_physics import wet
    from liquid_replay import first_reference, solve

    results = {}
    for folder in sorted((suite / "tasks").glob("task_*")):
        initial = first_reference(folder)
        if not wet(initial):
            continue
        for case in (
            ("still", "catch", "miss") if folder.name == "task_10" else ("still",)
        ):
            poses = copy.deepcopy(initial["poses"])
            if case == "miss":
                poses["flask"][0][0] += 0.14
            times = [0, 2] if case == "still" else [0, 0.6, 0.95, 2.8, 3.1, 3.8]
            angles = [0, 0, 75, 75, 0, 0]
            rows = [
                {
                    "timestamp": t,
                    "poses": poses,
                    "instrument_joints": {"burette/Valve": angle}
                    if "burette" in poses
                    else {},
                }
                for t, angle in zip(times, angles)
            ]
            run = solve(folder, rows, measured=True)
            run["trajectory"] = "controlled_rigid_fixture"
            if case == "still":
                passed = all(
                    run["final_particles_by_source"][name][name] == count
                    for name, count in run["initial_particles"].items()
                )
            else:
                counts = run["final_particles_by_source"]["burette"]
                catch = counts["flask"] / sum(counts.values())
                outside = counts["outside"] / sum(counts.values())
                passed = (
                    catch >= 0.99 if case == "catch" else outside >= 0.99 and catch == 0
                )
            run["passed"] = passed
            results[folder.name + "/" + case] = run
            print(folder.name, case, passed, run["final_ml"], flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--gpu", default=0, type=int)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Choose a new report file: {args.output}")
    from capture import preload_aws_sdk

    preload_aws_sdk()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": True,
            "active_gpu": args.gpu,
            "physics_gpu": args.gpu,
            "multi_gpu": False,
        }
    )
    status = 1
    try:
        runs = controls(args.suite.resolve())
        args.output.parent.mkdir(exist_ok=True, parents=True)
        args.output.write_text(json.dumps(runs, indent=2, allow_nan=False) + "\n")
        status = 0 if runs and all(r["passed"] for r in runs.values()) else 2
    except Exception:
        import traceback

        traceback.print_exc()
    finally:
        from physics_probe import close_simulation

        close_simulation(app, status)


if __name__ == "__main__":
    main()
