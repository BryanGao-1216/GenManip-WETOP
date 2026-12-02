"""Local OpenPI process using the adapter and policy supplied with a Lift2 inference bundle."""

import copy
import hashlib
import os
import socket
import subprocess
import sys
import traceback
from contextlib import ExitStack, contextmanager
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

from .wire import (
    VIEWS,
    receive_message,
    receive_observation,
    send_message,
    send_observation,
)


def camera_names(mapping):
    slots = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
    if set(mapping) != set(slots):
        raise ValueError(f"Unknown Lift2 OpenPI camera slots: {mapping}")
    fields = [mapping[slot] for slot in slots]
    views = [field.removeprefix("video.").removesuffix("_camera_view") for field in fields]
    if (
        len(set(views)) != 3
        or not set(views).issubset(VIEWS)
        or fields != [f"video.{v}_camera_view" for v in views]
    ):
        raise ValueError(f"Unknown Lift2 camera sources: {mapping}")
    return views


@contextmanager
def local_bundle(bundle, folder):
    env = {
        k: os.environ[k]
        for k in ("HOME", "PATH", "LANG", "LC_ALL", "TMPDIR", "OPENPI_DATA_HOME")
        if k in os.environ
    }
    env.update(JAX_PLATFORMS="cpu", HF_HUB_OFFLINE="1", PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1")
    with ExitStack() as stack:
        host, child = socket.socketpair()
        with host, child:
            conn = stack.enter_context(Connection(host.detach()))
            log = stack.enter_context((folder / "pi05.log").open("x"))
            proc = subprocess.Popen(
                [
                    os.environ["WETOP_OPENPI_PYTHON"],
                    "-B",
                    "-m",
                    "Agent.bundle_policy",
                    str(bundle),
                    str(child.fileno()),
                ],
                pass_fds=(child.fileno(),),
                env=env,
                cwd=Path(__file__).resolve().parent.parent,
                stdout=log,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )

        def stop():
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        stack.callback(stop)

        def reply(timeout):
            if not conn.poll(timeout):
                raise TimeoutError(f"OpenPI timed out; see {folder / 'pi05.log'}")
            try:
                data = receive_message(conn)
            except EOFError as exc:
                raise RuntimeError(f"OpenPI exited; see {folder / 'pi05.log'}") from exc
            if "error" in data:
                raise RuntimeError(data["error"])
            return data

        identity = reply(600)
        views = camera_names(identity["camera_map"])

        def predict(frame, instruction):
            state = {
                "state.joints": frame.joints.tolist(),
                "state.gripper": frame.fingers.tolist(),
                "instruction": instruction,
                "timestep": frame.tick,
            }
            send_observation(conn, state, {v + "_camera": frame.images[v] for v in views}, views=views)
            result = reply(600)
            actions = np.asarray(result["actions"], dtype=float)
            if result["tick"] != frame.tick or actions.shape != (50, 16) or not np.isfinite(actions).all():
                raise ValueError("Invalid Lift2 proposal for the current observation")
            return actions

        yield identity, predict


def serve(conn, bundle):
    # The bundle's infer.py constructs its own transforms, normalizer and token length.
    sys.path[:0] = list(
        map(
            str,
            (
                bundle,
                bundle / "openpi/src",
                bundle / "openpi/packages/openpi-client/src",
                bundle / "vendor/lerobot",
            ),
        )
    )
    cache = os.environ["OPENPI_DATA_HOME"]
    import adapter
    import infer
    import jax

    os.environ["OPENPI_DATA_HOME"] = cache
    views = camera_names(adapter.CAMERAS)
    checkpoint = bundle / "checkpoint"

    def sha(path):
        return hashlib.sha256((checkpoint / path).read_bytes()).hexdigest()

    policy = infer.load_policy()
    warmup = {
        "state.joints": np.zeros(12, np.float32),
        "state.gripper": np.zeros(4, np.float32),
        "instruction": "Hold both arms still.",
        **{name: np.zeros((480, 640, 3), np.uint8) for name in adapter.CAMERAS.values()},
    }
    infer.predict(copy.copy(policy), warmup)
    send_message(
        conn,
        {
            "checkpoint": str(checkpoint),
            "backend": str(jax.devices()[0]),
            "camera_map": adapter.CAMERAS,
            "manifest_sha256": sha("params/manifest.ocdbt"),
            "norm_sha256": sha("assets/lift2/norm_stats.json"),
            "bundle": str(bundle),
            "action_horizon": 50,
            "action_dim": 16,
        },
    )
    while True:
        try:
            obs, _ = receive_observation(conn, views=views)
        except EOFError:
            return
        actions, _ = infer.predict(policy, obs)
        send_message(conn, {"tick": obs["timestep"], "actions": actions.tolist()})


if __name__ == "__main__":
    with Connection(int(sys.argv[2])) as channel:
        try:
            serve(channel, Path(sys.argv[1]))
        except Exception as exc:
            traceback.print_exc()
            send_message(channel, {"error": f"{type(exc).__name__}: {exc}"})
            sys.exit(1)
