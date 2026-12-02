"""Adapt the four live Lift2 views and the suite's joint drives to Astra Responses."""

import base64
import io
import json
import math
from collections import deque

from buycode_transport import BUYCODE_MODEL, BuyCodeAccessError, record, response

VIEWS = ("overlook", "top", "left", "right")
INSTRUCTIONS = (
    "Operate the simulated Lift2 robot to meet the current task goals. Use one tool per "
    "decision. Camera order is base overview, head, left wrist, right wrist. Pose positions "
    "are in world metres and quaternions are WXYZ. set_joint_targets takes absolute values "
    "in the same order as joint_position: left arm six radians, left two finger openings "
    "in metres, right arm six radians, right two finger openings in metres. Closed fingers "
    "are 0 m, fully open is 0.044 m. Optionally append both world X,Y base targets in metres. "
    "hold_frames counts observation frames. The next observation contains the measured result. "
    "Use finish with the evidence for your conclusion. The simulator scores the physical outcome."
)
TOOLS = [
    {
        "type": "function",
        "name": "set_joint_targets",
        "strict": False,
        "description": "Apply an absolute Lift2 joint target and hold it for the requested observation frames.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["targets", "hold_frames"],
            "properties": {
                "targets": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 16,
                    "maxItems": 18,
                    "description": "Exactly 16 arm/finger targets or 18 including both base targets.",
                },
                "hold_frames": {"type": "integer", "minimum": 1},
            },
        },
    },
    {
        "type": "function",
        "name": "finish",
        "strict": False,
        "description": "End planning and hold the measured pose for the rest of the evaluation.",
        "parameters": {
            "type": "object",
            "additionalProperties": False,
            "required": ["status", "summary"],
            "properties": {
                "status": {"type": "string", "enum": ["success", "stuck", "failure"]},
                "summary": {"type": "string"},
            },
        },
    },
]


def observation_content(state_text, images):
    from PIL import Image

    content = [{"type": "input_text", "text": state_text}]
    for view in VIEWS:
        image = Image.fromarray(images[view + "_camera"])
        data = io.BytesIO()
        image.save(data, format="JPEG", quality=90)
        content.extend(
            [
                {
                    "type": "input_text",
                    "text": f"{view} camera, {image.width}x{image.height}",
                },
                {
                    "type": "input_image",
                    "detail": "high",
                    "image_url": "data:image/jpeg;base64,"
                    + base64.b64encode(data.getvalue()).decode("ascii"),
                },
            ]
        )
    return content


class AstraPolicy:
    def __init__(self, metadata, seed, output, key, *, smoke=False):
        self.task = {
            "id": metadata["task"],
            "title": metadata["title"],
            "seed": seed,
            "goals": {check["metric"]: check["range"] for check in metadata["checks"]},
        }
        self.frames = metadata["frames"]
        self.output = output
        self.key = key
        self.smoke = smoke
        self.requests = 0
        self.next_frame = 0
        self.targets = None
        self.finish = None
        # Each entry is a complete observation, model output and matching tool replies.
        self.history = deque(maxlen=8)

    def apply(self, name, args, state):
        if not isinstance(args, dict):
            raise TypeError("Tool arguments must be an object")
        if name == "finish":
            if (
                set(args) != {"status", "summary"}
                or args["status"] not in ("success", "stuck", "failure")
                or not isinstance(args["summary"], str)
            ):
                raise ValueError(
                    "finish requires status (success, stuck or failure) and a summary string"
                )
            self.finish = args
            self.targets = [*state["joint_position"], *state["base_xy_m"]]
            self.next_frame = self.frames
            return {"holding_until_end": True}
        if name != "set_joint_targets" or set(args) != {"targets", "hold_frames"}:
            raise ValueError(
                "Use set_joint_targets(targets, hold_frames) or finish(status, summary)"
            )
        targets, hold = args["targets"], args["hold_frames"]
        if (
            not isinstance(targets, list)
            or len(targets) not in (16, 18)
            or not all(type(x) in (int, float) and math.isfinite(x) for x in targets)
        ):
            raise ValueError("targets must contain 16 or 18 finite numbers")
        if type(hold) is not int or hold < 1:
            raise ValueError("hold_frames must be a positive integer")
        self.targets = targets
        self.next_frame = min(state["frame"] + hold, self.frames)
        return {
            "target_accepted": True,
            "hold_frames": self.next_frame - state["frame"],
        }

    def action(self, state, read_images):
        if state["frame"] < self.next_frame:
            return self.targets
        state_text = json.dumps(
            {
                "task": self.task,
                "remaining_frames": self.frames - state["frame"],
                **state,
            },
            ensure_ascii=False,
            allow_nan=False,
        )
        observation = {
            "role": "user",
            "content": observation_content(state_text, read_images()),
        }
        for _ in range(3):
            payload = {
                "instructions": INSTRUCTIONS,
                "input": [item for turn in self.history for item in turn]
                + [observation],
                "tools": TOOLS,
                "tool_choice": "required",
                "parallel_tool_calls": False,
                "include": ["reasoning.encrypted_content"],
                "max_output_tokens": 8192,
            }
            if self.smoke:
                calls = [
                    {
                        "type": "function_call",
                        "call_id": "local_smoke",
                        "name": "set_joint_targets",
                        "arguments": json.dumps(
                            {"targets": state["joint_position"], "hold_frames": 1}
                        ),
                    }
                ]
                output = calls
            else:
                self.requests += 1
                try:
                    doc = response(
                        self.key,
                        payload,
                        self.output / "api-events.jsonl",
                        "wetop_suite",
                        request=self.requests,
                        step=state["physics_step"],
                    )
                except BuyCodeAccessError as exc:
                    if not self.history or exc.code not in (
                        "context_length_exceeded",
                        "context_window_exceeded",
                    ):
                        raise
                    self.history.clear()
                    continue
                output = doc["output"]
                calls = [item for item in output if item.get("type") == "function_call"]
                if any(not call.get("call_id") for call in calls):
                    raise RuntimeError(
                        "BuyCode returned a function call without a call_id"
                    )
            turn = [{"role": "user", "content": state_text}, *output]
            for call in calls:
                try:
                    if len(calls) != 1:
                        raise ValueError("Submit one tool call per decision")
                    feedback = self.apply(
                        call["name"], json.loads(call["arguments"]), state
                    )
                except (TypeError, ValueError, OverflowError) as exc:
                    feedback = {"error": str(exc)}
                record(
                    self.output / "decisions.jsonl",
                    {
                        "frame": state["frame"],
                        "physics_step": state["physics_step"],
                        "cameras": VIEWS,
                        "tool": call["name"],
                        "arguments": call["arguments"],
                        "feedback": feedback,
                    },
                )
                turn.append(
                    {
                        "type": "function_call_output",
                        "call_id": call["call_id"],
                        "output": json.dumps(feedback, ensure_ascii=False),
                    }
                )
            if not calls:
                turn.append(
                    {"role": "user", "content": "Use one of the supplied functions."}
                )
            self.history.append(turn)
            if state["frame"] < self.next_frame:
                return self.targets
        raise RuntimeError("Astra returned no valid robot command in three decisions")

    def report(self):
        return {
            "model": BUYCODE_MODEL,
            "requests": self.requests,
            "cameras": list(VIEWS),
            "planner_finish": self.finish,
        }
