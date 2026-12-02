"""Check the Astra wire contract and tool feedback without a paid request or Kit."""

import base64
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from astra_policy import VIEWS, AstraPolicy
from buycode_transport import (
    BUYCODE_HOST,
    BuyCodeAccessError,
    completed_response,
    response,
)
from tasks import NAMES, recipe


class Reply(io.BytesIO):
    def __init__(self, data, content_type="text/event-stream", status=200):
        super().__init__(data)
        self.status = status
        self.headers = {"Content-Type": content_type, "x-request-id": "req-test"}

    def getheader(self, name, default=None):
        return self.headers.get(name, default)


def tool_stream(call_id, name, args):
    items = [
        {"type": "reasoning", "encrypted_content": "opaque", "summary": []},
        {
            "type": "function_call",
            "name": name,
            "call_id": call_id,
            "arguments": json.dumps(args),
        },
    ]
    events = [
        {"type": "response.output_item.done", "item": item, "output_index": i}
        for i, item in enumerate(items)
    ]
    events.append(
        {
            "type": "response.completed",
            "response": {"status": "completed", "output": []},
        }
    )
    return Reply(
        b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
    )


class AstraTest(unittest.TestCase):
    def test_all_tasks_use_the_reference_request_and_close_the_loop(self):
        images = {
            view + "_camera": np.full((12, 16, 3), i * 50, np.uint8)
            for i, view in enumerate(VIEWS)
        }
        state = {
            "frame": 0,
            "physics_step": 0,
            "joint_position": [0.0] * 16,
            "base_xy_m": [0.0, 0.0],
        }
        targets = [0.01] * 18
        with (
            TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"WETOP_BUYCODE_PROXY": "http://127.0.0.1:7897"}),
        ):
            for n, title in enumerate(NAMES, 1):
                with (
                    self.subTest(task=n),
                    patch("buycode_transport.http.client.HTTPSConnection") as connect,
                ):
                    _, _, checks = recipe(n)
                    metadata = {
                        "task": f"{n:02}",
                        "title": title,
                        "frames": 4,
                        "checks": [
                            {"metric": key, "range": [low, high]}
                            for key, low, high in checks
                        ],
                    }
                    policy = AstraPolicy(metadata, n, Path(tmp), "test-key")
                    camera = Mock(return_value=images)
                    conn = connect.return_value
                    conn.getresponse.side_effect = [
                        tool_stream(
                            "cmd",
                            "set_joint_targets",
                            {"targets": targets, "hold_frames": 2},
                        ),
                        tool_stream(
                            "end", "finish", {"status": "stuck", "summary": "test"}
                        ),
                    ]
                    self.assertEqual(policy.action(state, camera), targets)
                    self.assertEqual(
                        policy.action(dict(state, frame=1), camera), targets
                    )
                    self.assertEqual(
                        policy.action(dict(state, frame=2, physics_step=32), camera),
                        [0.0] * 18,
                    )
                    self.assertEqual(
                        policy.action(dict(state, frame=3), camera), [0.0] * 18
                    )
                    self.assertEqual(camera.call_count, 2)
                    self.assertEqual(conn.request.call_count, 2)
                    connect.assert_called_with("127.0.0.1", 7897, timeout=210)
                    conn.set_tunnel.assert_called_with(BUYCODE_HOST, 443)
                    method, path, body, headers = conn.request.call_args.args
                    self.assertEqual((method, path), ("POST", "/v1/responses"))
                    self.assertEqual(headers["Authorization"], "Bearer test-key")
                    self.assertEqual(headers["Accept"], "text/event-stream")
                    packet = json.loads(body)
                    for key, value in {
                        "model": "gpt-6-astra",
                        "reasoning": {"effort": "high"},
                        "stream": True,
                        "store": False,
                        "parallel_tool_calls": False,
                        "include": ["reasoning.encrypted_content"],
                        "tool_choice": "required",
                    }.items():
                        self.assertEqual(packet[key], value)
                    history = packet["input"][:-1]
                    self.assertEqual(history[1]["encrypted_content"], "opaque")
                    self.assertEqual(history[-1]["call_id"], "cmd")
                    self.assertEqual(history[-1]["type"], "function_call_output")
                    self.assertNotIn("data:image", json.dumps(history))
                    content = packet["input"][-1]["content"]
                    state_sent = json.loads(content[0]["text"])
                    self.assertEqual(state_sent["task"]["id"], f"{n:02}")
                    self.assertEqual(
                        state_sent["task"]["goals"],
                        {key: [lo, hi] for key, lo, hi in checks},
                    )
                    self.assertEqual(state_sent["physics_step"], 32)
                    self.assertEqual(len(content), 9)
                    for i, view in enumerate(VIEWS):
                        self.assertIn(view, content[1 + 2 * i]["text"])
                        picture = content[2 + 2 * i]
                        self.assertEqual(picture["detail"], "high")
                        jpeg = base64.b64decode(
                            picture["image_url"].split(",")[1], validate=True
                        )
                        with Image.open(io.BytesIO(jpeg)) as img:
                            self.assertEqual((img.format, img.size), ("JPEG", (16, 12)))
                            self.assertEqual(img.getpixel((0, 0))[0], i * 50)
            self.assertNotIn("test-key", (Path(tmp) / "api-events.jsonl").read_text())

    def test_invalid_command_does_not_advance_the_robot(self):
        policy = AstraPolicy(
            {"task": "01", "title": "pour", "frames": 4, "checks": []}, 1, None, None
        )
        for targets, hold in [
            ([0] * 17, 1),
            ([True] * 16, 1),
            ([float("inf")] * 16, 1),
            ([0] * 16, 0),
        ]:
            with self.subTest(hold=hold), self.assertRaises(ValueError):
                policy.apply(
                    "set_joint_targets",
                    {"targets": targets, "hold_frames": hold},
                    {"frame": 0},
                )
            self.assertIsNone(policy.targets)
            self.assertEqual(policy.next_frame, 0)

    def test_incomplete_stream_and_access_errors(self):
        with self.assertRaises(RuntimeError):
            completed_response(Reply(b'data: {"type":"response.incomplete"}\n'))
        with (
            TemporaryDirectory() as tmp,
            patch("buycode_transport.connection") as connect,
        ):
            audit = Path(tmp) / "api-events.jsonl"
            connect.return_value.getresponse.return_value = Reply(
                b'{"error":{"code":"denied"}}', "application/json", 401
            )
            with self.assertRaisesRegex(BuyCodeAccessError, "401"):
                response("test-key", {}, audit, "test")
            connect.assert_called_once()
            self.assertEqual(json.loads(audit.read_bytes())["code"], "denied")
        reply = {"status": "completed", "output": [{"type": "function_call"}]}
        self.assertEqual(
            completed_response(Reply(json.dumps(reply).encode(), "application/json")),
            reply,
        )

    def test_invalid_arguments_are_reported_before_the_next_command(self):
        metadata = {"task": "14", "title": "weighing", "frames": 4, "checks": []}
        state = {
            "frame": 0,
            "physics_step": 0,
            "joint_position": [0.0] * 16,
            "base_xy_m": [0.0, 0.0],
        }
        images = {
            view + "_camera": np.zeros((4, 4, 3), dtype=np.uint8) for view in VIEWS
        }
        with (
            TemporaryDirectory() as tmp,
            patch("buycode_transport.connection") as connect,
        ):
            conn = connect.return_value
            conn.getresponse.side_effect = [
                tool_stream(
                    "invalid", "set_joint_targets", {"targets": [], "hold_frames": 1}
                ),
                tool_stream(
                    "valid",
                    "set_joint_targets",
                    {"targets": [0.01] * 16, "hold_frames": 1},
                ),
            ]
            policy = AstraPolicy(metadata, 1, Path(tmp), "test-key")
            camera = Mock(return_value=images)
            self.assertEqual(policy.action(state, camera), [0.01] * 16)
            camera.assert_called_once()
            packet = json.loads(conn.request.call_args.args[2])
            reply = packet["input"][-2]
            self.assertEqual(reply["call_id"], "invalid")
            self.assertIn("error", json.loads(reply["output"]))
            self.assertEqual(policy.next_frame, 1)


if __name__ == "__main__":
    unittest.main()
