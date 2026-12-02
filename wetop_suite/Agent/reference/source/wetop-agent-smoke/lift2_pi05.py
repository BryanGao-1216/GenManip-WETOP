"""Serve one local OpenPI Lift2 rollout over a private Unix socket."""
import argparse
import base64
import copy
import hashlib
import io
import json
from pathlib import Path
import socket
import time

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from openpi import transforms
from openpi.models import model, pi0_config, tokenizer
from openpi.policies.policy import Policy
from openpi.shared import normalize
from wetop_cameras import POLICY_CAMERAS as CAMERAS


def load_policy(checkpoint):
    assets = checkpoint / "assets" / "lift2"
    norms = normalize.load(assets)
    if set(norms) != {"state", "actions"} or any(v.mean.shape != (16,) for v in norms.values()):
        raise ValueError("Expected the 16-D Lift2 normalizer for state and actions")
    cfg = pi0_config.Pi0Config(pi05=True, action_horizon=50)
    params = model.restore_params(checkpoint / "params", dtype=jnp.bfloat16)
    net = cfg.load(params)
    policy = Policy(net, transforms=[
        transforms.Normalize(norms, use_quantiles=True),
        transforms.ResizeImages(224, 224),
        transforms.TokenizePrompt(tokenizer.PaligemmaTokenizer(cfg.max_token_len),
                                  discrete_state_input=cfg.discrete_state_input),
        transforms.PadStatesAndActions(cfg.action_dim),
    ], output_transforms=[transforms.Unnormalize(norms, use_quantiles=True),
                          transforms.AbsoluteActions(transforms.make_bool_mask(12, -4))])
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    metadata = dict(checkpoint=str(checkpoint), backend=str(jax.devices()[0]),
                    manifest_sha256=digest(checkpoint / "params" / "manifest.ocdbt"),
                    norm_sha256=digest(assets / "norm_stats.json"), action_horizon=cfg.action_horizon,
                    pi05_seed=0, camera_map=CAMERAS, action_dim=16,
                    layout="left6_rad right6_rad left2_m right2_m; absolute output",
                    quantile_norm=True, restored_delta_joint_dims=12)
    return policy, metadata


def observation(state, images, prompt, *, camera_map=CAMERAS):
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (16,) or not np.isfinite(state).all() or set(images) != set(camera_map):
        raise ValueError("Invalid Lift2 observation")
    return dict(state=state, image={dst: images[src] for src, dst in camera_map.items()},
                image_mask={dst: np.True_ for dst in camera_map.values()}, prompt=prompt)


def predict(policy, obs):
    chunk = np.asarray(policy.infer(obs)["actions"])[:, :16]
    if chunk.shape != (50, 16) or not np.isfinite(chunk).all():
        raise ValueError(f"Invalid policy output {chunk.shape}")
    return chunk


def serve(checkpoint, address):
    policy, meta = load_policy(checkpoint)
    print(json.dumps(meta), flush=True)
    # Compile on synthetic data without advancing the rollout policy's RNG.
    warmup = observation(np.zeros(16), {c: np.zeros((480, 640, 3), np.uint8) for c in CAMERAS},
                         "Pick up the flask.")
    start = time.monotonic()
    predict(copy.copy(policy), warmup)
    print(f"Synthetic warm-up passed in {time.monotonic()-start:.1f}s", flush=True)
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(address))
        address.chmod(0o600)
        listener.listen(1)
        try:
            connection, _ = listener.accept()
            with connection, connection.makefile("rwb") as stream:
                def send(packet):
                    stream.write(json.dumps(packet, allow_nan=False).encode() + b"\n")
                    stream.flush()
                send(meta)
                for index, line in enumerate(stream):
                    req = json.loads(line)
                    images = {}
                    for camera, encoded in req["images"].items():
                        with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as im:
                            images[camera] = np.array(im.convert("RGB"))
                    tic = time.monotonic()
                    chunk = predict(policy, observation(req["state"], images, req["prompt"]))
                    elapsed = time.monotonic() - tic
                    send(dict(index=index, step=req["step"], actions=chunk.tolist(), seconds=elapsed))
                    print(f"step {req['step']} proposal {index} in {elapsed:.2f}s", flush=True)
        finally:
            address.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--socket", type=Path, required=True)
    args = parser.parse_args()
    serve(args.checkpoint.resolve(), args.socket)
