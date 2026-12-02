"""Resolve server-specific files without importing Isaac or a model runtime."""

import argparse
import json
import os
import socket
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
REFERENCE = ROOT / "reference"
SOURCE = REFERENCE / "source"
CONTROLLER = SOURCE / "wetop-agent-smoke"
CARDS = SOURCE / "wetop-task-rubric/references"


def add_arguments(parser):
    group = parser.add_argument_group("pour-2463-v2 agent")
    group.add_argument(
        "--sam3-url",
        default=os.environ.get("WETOP_SAM3_URL"),
        help="use an already running SAM3 server instead of starting one",
    )
    for option, variable, description in (
        ("--checkpoint", "WETOP_CHECKPOINT", "Lift2 inference bundle or reference Orbax checkpoint"),
        ("--openpi-python", "WETOP_OPENPI_PYTHON", "OpenPI Python 3.11 executable"),
        ("--openpi-data-home", "OPENPI_DATA_HOME", "tokenizer cache (bundle default: cache/)"),
        ("--sam3-checkpoint", "WETOP_SAM3_CHECKPOINT", "SAM3 checkpoint for the local service"),
        ("--sam3-python", "WETOP_SAM3_PYTHON", "SAM3 Python 3.11 executable"),
        (
            "--agent-python",
            "WETOP_AGENT_PYTHON",
            "PyRUA controller Python (defaults to the SAM3 interpreter)",
        ),
    ):
        group.add_argument(
            option,
            dest=variable,
            default=os.environ.get(variable),
            metavar="PATH",
            help=f"{description} ({variable})",
        )


def required_path(options, name, *, directory=False, executable=False):
    value = getattr(options, name)
    if not value:
        raise ValueError(f"Set {name} or pass the corresponding path shown in --help")
    # Resolving symlinks on a venv interpreter loses its site-packages.
    path = Path(value).expanduser().absolute()
    if not (path.is_dir() if directory else path.is_file()):
        raise ValueError(f"{name}: missing {path}")
    if executable and not os.access(path, os.X_OK):
        raise ValueError(f"{name}: not executable: {path}")
    return str(path)


def check_weight_files(checkpoint):
    shards = sorted((checkpoint / "params").glob("ocdbt.process_*/d/*"))
    if not shards:
        raise ValueError(f"No Orbax weight shards under {checkpoint}/params/ocdbt.process_*/d/")
    manifest = checkpoint / "SHA256SUMS"
    if manifest.is_file():
        # Check presence only. sha256sum -c is available for a full download integrity audit.
        for line in manifest.read_text().splitlines():
            _, name = line.split(maxsplit=1)
            relative = Path(name.lstrip("*"))
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"Invalid checkpoint manifest path: {relative}")
            listed = checkpoint / relative
            if not listed.is_file() or listed.stat().st_size == 0:
                raise ValueError(f"Missing or empty checkpoint file: {listed}")
    for shard in shards:
        if not shard.is_file() or shard.stat().st_size == 0:
            raise ValueError(f"Missing or empty Orbax weight shard: {shard}")
        if shard.stat().st_size < 1024 and shard.read_bytes().startswith(
            b"version https://git-lfs.github.com/spec/"
        ):
            raise ValueError(f"Weight shard is a Git LFS pointer. Download the model data: {shard}")


def policy_settings(options):
    selected = Path(required_path(options, "WETOP_CHECKPOINT", directory=True)).resolve()
    bundle = selected.parent if selected.name == "checkpoint" else selected
    bundled = (bundle / "checkpoint/params").is_dir() and (bundle / "infer.py").is_file()
    checkpoint = bundle / "checkpoint" if bundled else selected
    if bundled:
        if not (bundle / "adapter.py").is_file():
            raise ValueError(f"Missing Lift2 adapter: {bundle / 'adapter.py'}")
        if not options.OPENPI_DATA_HOME:
            options.OPENPI_DATA_HOME = str(bundle / "cache")
        if not options.WETOP_OPENPI_PYTHON:
            options.WETOP_OPENPI_PYTHON = str(bundle / "openpi/.venv/bin/python")
    check_weight_files(checkpoint)
    cache = required_path(options, "OPENPI_DATA_HOME", directory=True)
    for path in (
        checkpoint / "params/manifest.ocdbt",
        checkpoint / "assets/lift2/norm_stats.json",
        Path(cache) / "big_vision/paligemma_tokenizer.model",
    ):
        if not path.is_file():
            raise ValueError(f"Missing model file: {path}")
    agent = "WETOP_AGENT_PYTHON" if options.WETOP_AGENT_PYTHON else "WETOP_SAM3_PYTHON"
    settings = {
        "WETOP_CHECKPOINT": str(checkpoint),
        "OPENPI_DATA_HOME": cache,
        "WETOP_OPENPI_PYTHON": required_path(options, "WETOP_OPENPI_PYTHON", executable=True),
        "WETOP_AGENT_PYTHON": required_path(options, agent, executable=True),
    }
    if bundled:
        settings["WETOP_MODEL_BUNDLE"] = str(bundle)
    return settings


def task_card(task):
    task = int(task)
    if not 1 <= task <= 20:
        raise ValueError(f"Unknown WET-OP task {task}")
    prefix = f"task_{task:02d}_" if task <= 14 else f"task_z{task - 14}_"
    matches = list(CARDS.glob(prefix + "*.md"))
    if len(matches) != 1:
        raise ValueError(f"Expected one reference rubric matching {prefix}")
    return matches[0].stem


def sam3_command(options, gpu, port=18762):
    executable = required_path(options, "WETOP_SAM3_PYTHON", executable=True)
    checkpoint = required_path(options, "WETOP_SAM3_CHECKPOINT")
    env = dict(
        os.environ,
        PYTHONPATH=str(SOURCE / "uni-robot-agent"),
        PYTHONNOUSERSITE="1",
        HF_HUB_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("BUYCODE_API_KEY", None)
    return [
        executable,
        "-B",
        "-m",
        "uni_robot_agent.services.perception.server",
        "--checkpoint",
        checkpoint,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--cuda-device",
        str(gpu),
    ], env


def check_service(url):
    with build_opener(ProxyHandler({})).open(url.rstrip("/") + "/info", timeout=3) as response:
        info = json.load(response)
    if (
        info.get("service") != "perception"
        or info.get("model") != "sam3"
        or info.get("protocol_version") != 2
        or not {"text_segmentation", "point_segmentation"}.issubset(info.get("capabilities", []))
    ):
        raise ValueError(f"Incompatible SAM3 service at {url}")


@contextmanager
def sam3_service(options, output):
    if options.sam3_url:
        check_service(options.sam3_url)
        yield options.sam3_url.rstrip("/")
        return
    # A separate port lets independent evaluations load different checkpoints.
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    cmd, env = sam3_command(options, options.gpu, port)
    url = f"http://127.0.0.1:{port}"
    log_path = output / "sam3.log"
    with log_path.open("x") as log:
        proc = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            until = time.monotonic() + 420
            while proc.poll() is None and time.monotonic() < until:
                try:
                    check_service(url)
                    break
                except (OSError, URLError):
                    time.sleep(0.5)
            else:
                raise RuntimeError(f"SAM3 failed to start; see {log_path}")
            yield url
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start the reference SAM3 service")
    parser.add_argument("action", choices=["sam3"])
    parser.add_argument("--gpu", type=int, default=0)
    add_arguments(parser)
    args = parser.parse_args()
    try:
        cmd, env = sam3_command(args, args.gpu)
    except ValueError as error:
        parser.error(str(error))
    os.execve(cmd[0], cmd, env)
