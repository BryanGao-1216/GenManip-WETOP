"""Private, synchronous IPC between the Isaac and PyRUA Python environments."""

import json

import numpy as np

VIEWS = ("overlook", "top", "left", "right")
AGENT_HZ = 120


def send_message(conn, message):
    conn.send_bytes(json.dumps(message, allow_nan=False).encode())


def receive_message(conn):
    return json.loads(conn.recv_bytes(1024 * 1024))


def send_observation(conn, state, images, result=None, *, views=VIEWS):
    shapes = []
    for view in views:
        image = images[view + "_camera"]
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError(f"Invalid RGB from {view}")
        shapes.append(image.shape)
    send_message(conn, {"state": state, "shapes": shapes, "result": result})
    for view in views:
        conn.send_bytes(np.ascontiguousarray(images[view + "_camera"]).data.cast("B"))


def receive_observation(conn, *, views=VIEWS):
    packet = receive_message(conn)
    obs = packet["state"]
    for view, shape in zip(views, packet["shapes"], strict=True):
        h, w, channels = shape
        if not (0 < h <= 4096 and 0 < w <= 4096 and channels == 3):
            raise ValueError(f"Invalid RGB dimensions for {view}: {shape}")
        raw = conn.recv_bytes(h * w * channels)
        obs[f"video.{view}_camera_view"] = np.frombuffer(raw, np.uint8).reshape(shape)
    return obs, packet["result"]
