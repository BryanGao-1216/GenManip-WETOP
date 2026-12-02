#!/usr/bin/env python3
"""Launch the portable WET-OP pour-2463-v2 evaluation on Linux."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
GEN = SOURCE / "GenManip"
CTRL = SOURCE / "wetop-agent-smoke"
CONFIG = ROOT / "config"


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def setting(name, *, directory=False, executable=False):
    value = os.environ.get(name)
    if not value:
        raise ValueError(f"Set {name} as described in README.md")
    # Preserve the venv interpreter path even when its binary is a symlink.
    path = Path(value).expanduser().absolute()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"{name} points to a missing path: {path}")
    if executable and not os.access(path, os.X_OK):
        raise ValueError(f"{name} is not executable: {path}")
    return path


def check_archive():
    lines = (ROOT / "SHA256SUMS").read_text().splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        if digest(ROOT / name) != expected:
            raise ValueError(f"Package file changed: {name}")


def environment():
    env = os.environ.copy()
    paths = (GEN, CTRL / ".online-client", CTRL, SOURCE / "PyRUA-Lean/src", SOURCE / "uni-robot-agent")
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", HF_HUB_OFFLINE="1")
    jpeg = env.get("WETOP_JPEG_LIB")
    if jpeg:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, (str(setting("WETOP_JPEG_LIB", directory=True)),
                                                               env.get("LD_LIBRARY_PATH"))))
    for name, default in (("VK_ICD_FILENAMES", "/usr/share/vulkan/icd.d/nvidia_icd.json"),
                          ("__EGL_VENDOR_LIBRARY_FILENAMES", "/usr/share/glvnd/egl_vendor.d/10_nvidia.json")):
        if Path(default).is_file():
            env.setdefault(name, default)
    return env


def check_models():
    pins = read(CONFIG / "model-hashes.json")
    for group, location in (("checkpoint", "WETOP_CHECKPOINT"), ("openpi_cache", "OPENPI_DATA_HOME")):
        root = setting(location, directory=True)
        for name, expected in pins[group].items():
            if digest(root / name) != expected:
                raise ValueError(f"{group} file differs from pour-2463-v2: {name}")
    if digest(setting("WETOP_SAM3_CHECKPOINT")) != pins["sam3"]["sam3.pt"]:
        raise ValueError("The SAM3 checkpoint differs from pour-2463-v2")


def check_environments():
    report = read(CONFIG / "environment.json")
    probe = ("import importlib.metadata as m,json,platform,sys; names=json.loads(sys.argv[1]); "
             "print(json.dumps([platform.python_version(),{n:m.version(n) for n in names}]))")
    for name, var in (("isaac","WETOP_ISAAC_PYTHON"), ("openpi","WETOP_OPENPI_PYTHON"), ("sam3","WETOP_SAM3_PYTHON")):
        pin = report[name]
        raw = subprocess.check_output([str(setting(var, executable=True)), "-I", "-B", "-c", probe,
                                       json.dumps(list(pin["packages"]))], text=True)
        version, packages = json.loads(raw)
        different = [f"{key}={packages[key]} (reference {v})" for key,v in pin["packages"].items()
                     if packages[key] != v]
        if version != pin["python"] or different:
            raise ValueError(f"{name}: Python {version} (reference {pin['python']}), package differences {different}")


def check_controller(config):
    from local_pyrua import local_instructions
    from probe import prepared_case
    from pyrua_programs import IsolatedArm, methods
    from pyrua_relative_pour import demo
    from pyrua_lift2_motion import URDF
    from pyrua_lift2_visp import NATIVE
    from pyrua_responses import BuyCodeCells, specialist_tools
    from sam3_rgb import MESH_DIR
    from wetop_task_context import use_skill

    primitive, episode = config["primitives"], config["episode"]
    allowed = methods(primitive)
    opts = SimpleNamespace(on_demand_skill=True, no_vla=False, planner_note=config["planner_note"])
    prompt = local_instructions(primitive, opts, episode)
    if hashlib.sha256(prompt.encode()).hexdigest() != config["planner_instructions_sha256"]:
        raise ValueError("Unexpected public planner instructions")
    if fingerprint(list(allowed)) != config["method_names_sha256"]:
        raise ValueError("Unexpected tool surface")
    for name, expected in config["skill_sha256"].items():
        skill = use_skill(name, episode=episode, local_validation=True, available_methods=allowed)
        if fingerprint(skill) != expected:
            raise ValueError(f"Skill mismatch: {name}")
    for name, expected in config["tool_description_sha256"].items():
        if fingerprint(specialist_tools(allowed, name)) != expected:
            raise ValueError(f"Tool description mismatch: {name}")
    if (BuyCodeCells.model, BuyCodeCells.host) != (config["model"], config["provider"]):
        raise ValueError("Unexpected paid planner configuration")
    case = prepared_case(GEN, "task_01_pour_flask_to_cylinder")
    if case["num_steps"] != 3500 or round(1 / case["physics_dt"]) != 120:
        raise ValueError("Unexpected validation scene timing")
    for asset in (URDF, MESH_DIR / "link7.STL", MESH_DIR / "link8.STL", demo.DEFAULT_TAPE):
        if not asset.is_file() or not asset.resolve().is_relative_to(SOURCE):
            raise ValueError(f"The packaged robot or tool asset is missing: {asset}")
    curve = demo.MouthTrajectory()
    if len(curve.seconds) != 1265 or not (0 < curve.return_start < len(curve.seconds)):
        raise ValueError("Unexpected opening-motion profile")
    subprocess.run([str(NATIVE)], input=b"", check=True, timeout=6,
                   env={"LC_ALL": "C", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
    IsolatedArm.check_runtime()


def check_start(folder, config, instructions):
    state = read(folder / "receipt.json")
    rig = read(folder / "local-camera-rig.json")
    identity = read(folder / "pi05_identity.json")
    checkpoint = read(CONFIG / "model-hashes.json")["checkpoint"]
    checks = [state["seed"] == config["seed"], state["robot"] == config["robot"],
              state["camera_names"] == config["camera_names"], state["reset_matched_previous"],
              fingerprint(state["initial_state"]) == config["initial_state_sha256"],
              fingerprint(rig) == config["camera_rig_sha256"],
              hashlib.sha256(instructions.encode()).hexdigest() == config["planner_instructions_sha256"],
              identity["manifest_sha256"] == checkpoint["params/manifest.ocdbt"],
              identity["norm_sha256"] == checkpoint["assets/lift2/norm_stats.json"]]
    if not all(checks):
        raise ValueError(f"The simulated reset, policy or prompt differs from the packaged reference: {checks}")


def native_worker(mode, folder=None):
    import local_pyrua
    config = read(CONFIG / "version.json")
    check_controller(config)
    if mode == "verify":
        print("Verified the packaged configuration, tools, skills and isolated program runtime.")
        return 0
    original = local_pyrua.local_instructions
    def instructions(*args, **kwargs):
        text = original(*args, **kwargs)
        check_start(folder, config, text)
        return text
    local_pyrua.local_instructions = instructions
    args = list(config["cli"])
    options = {}
    if mode == "smoke":
        from pyrua_responses import BuyCodeCells
        class LocalSmoke(BuyCodeCells):
            def _act(self):
                backend = self.backend
                # A connectivity check inspects the raw segmentation and records its confidence.
                mask = backend.execute_tool("segment", dict(text_prompt="graduated cylinder", camera="overlook",
                                                            min_score=0.0))
                candidate = backend.execute_tool("propose_pi05", dict(instruction="Hold both arms still."))
                status = backend.execute_tool("pour_relative", dict(operation="status"))
                if mask.get("status") != "matched" or mask.get("area_px", 0) <= 0:
                    raise RuntimeError("SAM3 did not identify the receiving cylinder at the fixed reset")
                if candidate["horizon"] != 50 or status["phase"] != "registration" or self.attempts:
                    raise RuntimeError("Local tool smoke test failed")
                check = dict(cameras=sorted(backend.frame.images), sam3_image_size=mask["size_wh"],
                             sam3_mask_area_px=mask["area_px"], sam3_score=mask["score"],
                             pi05_horizon=candidate["horizon"], pour_phase=status["phase"], buycode_requests=0)
                (folder/"smoke.json").write_text(json.dumps(check, indent=2)+"\n")
                return dict(status="local_smoke", summary="Native evaluator will hold the measured pose for one step.")
        args[args.index("--num-steps")+1] = "1"
        options.update(planner_factory=LocalSmoke, key_reader=lambda title: "")
    sys.argv = [str(CTRL / "local_pyrua.py"), str(folder), *args,
                "--checkpoint", str(setting("WETOP_CHECKPOINT", directory=True)),
                "--match-reset", str(CONFIG / "reset.json"), "--planner-note", config["planner_note"]]
    return local_pyrua.main(**options)


def main():
    if len(sys.argv) >= 3 and sys.argv[1] == "_worker":
        return native_worker(sys.argv[2], Path(sys.argv[3]) if len(sys.argv)>3 else None)
    cli = argparse.ArgumentParser(description=__doc__)
    subs = cli.add_subparsers(dest="action", required=True)
    subs.add_parser("verify", help="verify package integrity, model fingerprints and runtime configuration")
    subs.add_parser("sam3", help="start the local segmentation service in the foreground")
    for command in ("run","smoke"):
        sub = subs.add_parser(command)
        sub.add_argument("output", type=Path, help="new output directory")
    args = cli.parse_args()
    if args.action == "sam3":
        exe = str(setting("WETOP_SAM3_PYTHON", executable=True))
        env = os.environ.copy()
        env.update(PYTHONPATH=str(SOURCE / "uni-robot-agent"), PYTHONDONTWRITEBYTECODE="1",
                   HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1")
        os.execve(exe, [exe,"-B","-m","uni_robot_agent.services.perception.server","--checkpoint",
                        str(setting("WETOP_SAM3_CHECKPOINT")),"--host","127.0.0.1","--port","18762"], env)
    check_archive()
    if args.action == "verify":
        check_models()
        check_environments()
    cmd = [str(setting("WETOP_ISAAC_PYTHON", executable=True)), "-B", str(Path(__file__).resolve()),
           "_worker", args.action]
    env = environment()
    if args.action in ("run","smoke"):
        folder = args.output.expanduser().resolve()
        if folder.exists():
            cli.error("Choose a new output directory")
        env.update(WETOP_CHECKPOINT=str(setting("WETOP_CHECKPOINT", directory=True)),
                   WETOP_OPENPI_PYTHON=str(setting("WETOP_OPENPI_PYTHON", executable=True)),
                   OPENPI_DATA_HOME=str(setting("OPENPI_DATA_HOME", directory=True)))
        cmd.append(str(folder))
    subprocess.run(cmd, cwd=GEN, env=env, check=True)
    if args.action in ("run","smoke"):
        receipt = read(folder/"receipt.json")
        if receipt.get("stage") != "scored" or not receipt.get("local_terminal") or receipt.get("video_streams") != 4:
            raise RuntimeError(f"Incomplete native run. See {folder/'receipt.json'}")
        if args.action == "smoke" and (receipt["episode_result"]["episode_steps"] != 1 or receipt["api_attempts"] != 0):
            raise RuntimeError("Unexpected smoke test result")
        print(json.dumps(receipt["episode_result"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
