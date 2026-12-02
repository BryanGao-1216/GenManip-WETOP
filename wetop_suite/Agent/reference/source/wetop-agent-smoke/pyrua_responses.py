"""Responses planner for runtime-generated PyRUA cells and programs on a Lift2 worker."""
import base64
import http.client
import io
import inspect
import json
import math
import re
import socket
import time

from PIL import Image, ImageDraw
from pyrualean.arms import ArmResult
from pyrualean.robots import get_adapter
from pyrua_programs import IsolatedArm, methods
from pyrua_rgb_motion import inspect_motion

from buycode_transport import BUYCODE_HOST, BUYCODE_MODEL, BuyCodeAccessError, response as buycode_response
from online_pour_policy import append
from pyrua_wetop import VIEWS
from wetop_cameras import camera_label
from wetop_asset_parts import ASSET_TOOL, lookup_asset_parts
from wetop_task_context import SKILL_TOOL, use_skill


MODEL = "gpt-6.2-astra"
HOST = "api.openai.com"
DEFAULT_TURNS = 128
DEFAULT_BUDGET_S = 7200
PROGRAM_TIMEOUT_S = 240
REGION_TOOL = {
    "type": "function", "name": "inspect_region", "strict": False,
    "description": ("Magnify a rectangular region of a current RGB camera to inspect any object, "
                    "part or display. Return the source pixel bounds. Advances zero physics steps."),
    "parameters": {"type": "object", "required": ["camera", "box_xyxy"], "additionalProperties": False,
                   "properties": {"camera": {"type": "string", "enum": list(VIEWS)},
                                  "box_xyxy": {"type": "array", "items": {"type": "integer"},
                                               "minItems": 4, "maxItems": 4,
                                               "description": "Native [left, top, right, bottom] pixels with exclusive right and bottom bounds."}}},
}


MOTION_TOOL = {
    "type": "function", "name": "inspect_motion", "strict": False,
    "description": ("Inspect the past second of native RGB around a target. Give current native xyxy boxes "
                    "around the same reference part in one or more cameras. Up to two clear views are shown "
                    "in sync, with surrounding context. Aligned crops follow the reference, raw crops lost "
                    "registration. Advances zero physics steps."),
    "parameters": {"type": "object", "required": ["regions"], "additionalProperties": False,
                   "properties": {"regions": {"type": "object", "minProperties": 1, "additionalProperties": False,
                       "properties": {name: REGION_TOOL["parameters"]["properties"]["box_xyxy"] for name in VIEWS}}}},
}


class PlannerBudget(Exception):
    """Stop requesting decisions and preserve the last acknowledged robot state."""


def check_budget_options(max_turns, budget_s):
    if type(max_turns) is not int or max_turns < 1 or not math.isfinite(budget_s) or budget_s <= 0:
        raise ValueError("Decision count and time budget must be positive and finite")


SPECIALIST_GROUPS = get_adapter("wetop_lift2").robot_cls._optional_tool_groups


def method_reference(name):
    method = getattr(get_adapter("wetop_lift2").robot_cls, name)
    signature = inspect.signature(method)
    signature = signature.replace(parameters=list(signature.parameters.values())[1:])
    description = inspect.getdoc(method).splitlines()[0]
    return f"robo.{name}{signature} — {description}"


def specialist_tools(available, group):
    if group not in SPECIALIST_GROUPS:
        raise ValueError("Choose a listed tool group")
    names = [n for n in SPECIALIST_GROUPS[group] if n in available]
    if not names:
        raise ValueError("This tool group is unavailable in the current profile")
    result = {"group": group, "methods": [method_reference(n) for n in names]}
    if group == "active_vision" and "track_held_part" in names:
        result["usage"] = ("track_held_part registers one named feature per holding arm, even before grasp. "
                           "Each hand acquires its feature independently from RGB as the wrists move. "
                           "Action feedback includes wrist-projected positions, uncertainty and last visual ticks. "
                           "Slip or reopening requires fresh observations for that hand. left_to_right is the "
                           "right feature minus the left in shoulder coordinates (+x forward). Its fore_aft "
                           "direction is unresolved when the estimated interval includes zero.")
    if group == "vessel_transfer":
        result["usage"] = ("track_rims includes temporal RGB evidence in landing: outlet activity, landing "
                           "range, receiver gain and spill with supporting cameras and ticks. Image-plane "
                           "directions refer to the named view. Inspect ambiguous evidence with inspect_motion. "
                           "track_rims reports where a visible stream crosses the receiving plane, including "
                           "its width and localization uncertainty. Before a stream is resolved, the projected "
                           "opening gives the range of horizontal displacement from the outlet that could enter. "
                           "The vertical projection assumes zero horizontal exit speed. An off-centre "
                           "landing can be sufficient. Check fill in live RGB. align_openings and tilt_step "
                           "also check finger clearance. place_stable verifies support before releasing.")
        if "pour_relative" in names:
            result["usage"] += (" For the flask-to-cylinder transfer, pour_relative replays the two opening "
                                "centers and outward normals from the human demonstration in your current grasps. "
                                "After gripping both, use track_rims and pour_relative('register'). If an opening "
                                "is unresolved, pass landmarks={role:{'mouth':{camera:[row,col],...},"
                                "'base':{camera:[row,col],...}}} from current calibrated views with tick. "
                                "Mark each base in at least two views. An upright vessel can use one visible "
                                "mouth bearing if CAD height gives a unique, well-conditioned upper end. "
                                "When the base is hidden, give 'mouth' and 'neck' in two independent cameras: "
                                "mark the rim centre and a point farther down the visible neck centreline in "
                                "each. The neck marks can be at different heights. "
                                "Each hand can register independently. Each 'align' call makes at most one "
                                "18 mm / 8 degree opening correction in the current workspace. "
                                "Use 'align_fast' to check both approaches, every pour/return waypoint and "
                                "room for wrist corrections. If the right-hand receiver is too far out, "
                                "each call carries it up to 18 mm toward the shoulder midpoint. When asked "
                                "to remeasure, register its mouth and axis in current RGB; then repeat "
                                "'align_fast' until ready. Inspect any interrupted carry before continuing. "
                                "A move to the optional absolute demo workspace costs extra physical steps. "
                                "If requested with 'align_demo', both arm paths are checked before relocation. "
                                "On demo_relocation_unreachable both registrations are retained; 'align_fast' "
                                "checks a current-workspace stroke. After a long carry compare the mouth and neck "
                                "in the holding wrist's RGB with the registered grasp. A vessel can rotate against "
                                "closed fingers. If it shifted, use fresh RGB landmarks to register it again "
                                "before advancing. Playback speed can be varied between calls. "
                                "'advance' runs a bounded chunk (steps=1..120, default 60, speed=8 or 1 for "
                                "recorded timing). One second of reference motion takes at least 120/speed "
                                "physical steps. You can use speed=12 during approach, then slow down or hold "
                                "as liquid starts moving. Reserve time for lowering, release and settling. "
                                "'hold' keeps both acknowledged wrist and gripper targets fixed "
                                "and freezes reference_s for 1..120 physical steps at 120 Hz. Repeat for longer holds, "
                                "then use 'advance' to resume from the same reference time. "
                                "Inspect current RGB/flow between chunks. Call 'recover' "
                                "to start the return early and repeat to phase='recovered'. 'complete' means "
                                "the recorded motion ended. 'status' retains the last interrupted step and clearance "
                                "evidence; inspect before retrying or starting recovery. Re-register after slip. "
                                "'status' and 'reset' send no motion.")
    return result


def planner_instructions(primitives="hybrid", arm="program", *, episode="", local_validation=False,
                         skill_on_demand=True):
    """Legacy episode options remain accepted. The shared prompt depends only on enabled methods and arm."""
    available = methods(primitives)
    specialist = {method for group in SPECIALIST_GROUPS.values() for method in group}
    reference = [method_reference(name) for name in available if name not in specialist]
    knowledge = ("Choose actions from the current worker instruction and observation. Positions are metres "
                 "from the shoulder midpoint (+x forward, +y robot-left, +z up), wrist quaternions are wxyz. "
                 "Finger sliders span 0 to 0.044 m. Native RGB points are [row, column], boxes are xyxy. "
                 "Overlook is the base overview, top is the head camera. The left and right wrist cameras move "
                 "with their hands. Reselect pixels after camera motion. use_skill provides operating guidance "
                 "and the current task rubric on request.")
    if "locate" in available:
        knowledge += " locate uses calibrated RGB and SAM3 to estimate the observed position and its support."
    if "move_to" in available:
        knowledge += (" move_to targets the finger-pad midpoint. Omitted angles preserve the measured wrist "
                      "orientation. Angles are absolute ZYX degrees. Read executed steps and measured state.")
    if "track_vessel" in available:
        knowledge += (" Use inspect_region for a closer view, inspect_motion for synchronized recent local RGB "
                      "and lookup_asset_parts for static CAD information. "
                      "describe_tools returns optional method signatures and operating details on request.")
    if arm == "cells":
        contract = ("Submit top-level Python statements in the python tool. End the cell after its final "
                    "statement. A return statement is valid only inside a function. Variables, imports "
                    "and helper functions persist across cells.")
    elif arm == "program":
        contract = ("Submit Python source in run_program. Define run(robo). Return from that function when "
                    "the program is done. Each revision starts a new Python namespace.")
    else:
        raise ValueError(f"Unknown PyRUA arm: {arm}")
    instructions = "\n\n".join((contract,
        "Generate concise Python for the assigned task and current observation. The robot object robo is already "
        "bound. math and NumPy (np) are available. Robot results are dictionaries. print() sends feedback. robo.image(camera) returns a "
        "native RGB array. robo.show(camera) sends the view to the planner. After motion the planner receives "
        "all four current views. An exception may follow a partially executed action: check the new tick and "
        "state before revising. Send finish as a separate tool call with status "
        "success, stuck or failure and supporting observations. "
        "The platform supplies the official score.",
        "Available methods in this run:\n" + "\n".join(reference), knowledge.strip()))
    return instructions


def jpeg_item(image):
    data = io.BytesIO()
    image.save(data, format="JPEG", quality=90)
    return {"type": "input_image", "detail": "high",
            "image_url": "data:image/jpeg;base64," + base64.b64encode(data.getvalue()).decode("ascii")}


def inspect_region(frame, camera, box_xyxy):
    if not isinstance(camera, str) or camera not in frame.images:
        raise ValueError("Choose a camera in the current observation")
    if not isinstance(box_xyxy, list) or len(box_xyxy) != 4 or any(type(v) is not int for v in box_xyxy):
        raise ValueError("box_xyxy requires four native integer pixel coordinates")
    x0, y0, x1, y1 = box_xyxy
    height, width = frame.images[camera].shape[:2]
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Choose a nonempty region inside the {width} x {height} source image")
    source = frame.images[camera][y0:y1, x0:x1]
    scale = min(8, 640 / (x1-x0), 480 / (y1-y0))
    size = (max(1, round((x1-x0)*scale)), max(1, round((y1-y0)*scale)))
    crop = Image.fromarray(source).resize(size, Image.Resampling.NEAREST)
    report = {"tick": frame.tick, "camera": camera, "source_size_wh": [width, height],
              "box_xyxy": box_xyxy, "crop_size_wh": list(size)}
    label = (f"Tick {frame.tick}, {camera}. Enlarged RGB. Native columns [{x0}, {x1}) "
             f"and rows [{y0}, {y1}) span the entire crop shown at {size[0]} x {size[1]}. "
             "Use native row, column coordinates for point segmentation.")
    return report, [{"type": "input_text", "text": label}, jpeg_item(crop)]


def rim_review_sheet(frame, regions):
    """Label each zoom with its native pixel bounds so the next code cell can refine a mouth hint."""
    names = list(frame.images)
    tile, header = 156, 30
    sheet = Image.new("RGB", (tile*len(names), 2*(tile+header)), "white")
    draw = ImageDraw.Draw(sheet)
    for i, role in enumerate(("source","receiver")):
        for j, cam in enumerate(names):
            region = regions[role].get(cam)
            if region is None:
                continue
            row,col,side = region
            image = Image.fromarray(frame.images[cam])
            side = min(side, *image.size)
            x = max(0, min(image.width-side, col-side//2))
            y = max(0, min(image.height-side, row-side//2))
            pos = (j*tile, i*(tile+header))
            crop = image.crop((x,y,x+side,y+side)).resize((tile,tile),Image.Resampling.LANCZOS)
            draw.text(pos, f"{role} / {cam}\nr {y}-{y+side-1} c {x}-{x+side-1}", fill="black")
            sheet.paste(crop, (pos[0],pos[1]+header))
    return sheet


def image_items(frame, views, sight=None):
    items = []
    for view in views:
        rgb = frame.images[view]
        mask = sight.latest_masks.get(view) if sight and sight.frame_id == (frame.episode,frame.tick) else None
        mount = camera_label(getattr(frame, "camera_sources", None), view)
        label = f"tick {frame.tick}, {view} camera ({mount}), native size {rgb.shape[1]}x{rgb.shape[0]}"
        if mask is not None:
            import cv2
            contours, _ = cv2.findContours(mask.astype("uint8"),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            rgb = rgb.copy()
            cv2.drawContours(rgb,contours,-1,(70,255,90),max(2,rgb.shape[1]//400))
            selected = getattr(sight, "latest_prompt", None) or "point selection"
            label += f", green outline = current SAM3 silhouette ({selected})"
        image = Image.fromarray(rgb)
        image.thumbnail((640, 480), Image.Resampling.LANCZOS)
        if image.size != (rgb.shape[1], rgb.shape[0]):
            label += (f", preview {image.width}x{image.height}. For native (row, column) tool inputs "
                      f"multiply preview coordinates by ({rgb.shape[0]/image.height:g}, {rgb.shape[1]/image.width:g}).")
        items.append({"type": "input_text", "text": label})
        items.append(jpeg_item(image))
    tracker = getattr(sight, "rims", None)
    if tracker and tracker.review_pending and tracker.frame_key == (frame.episode,frame.tick):
        sheet = rim_review_sheet(frame, tracker.report["review_regions_rc_side"])
        items.append({"type":"input_text","text":f"tick {frame.tick}. Magnified RGB search regions. "
                      "Labels give native inclusive row and column ranges. Mark only visible mouth rims."})
        items.append(jpeg_item(sheet))
        tracker.review_pending = False
    return items


def official_request(key, method, path, payload=None, request_key=None, timeout_s=240):
    conn = http.client.HTTPSConnection(HOST, timeout=timeout_s)
    try:
        headers = {"Authorization": "Bearer " + key, "Content-Type": "application/json"}
        if request_key:
            headers["Idempotency-Key"] = request_key
        conn.request(method, path, None if payload is None else json.dumps(payload, allow_nan=False), headers)
        response = conn.getresponse()
        raw = response.read()
        try:
            doc = json.loads(raw)
        except ValueError:
            doc = {}
        return response.status, doc, response.getheader("x-request-id"), response.getheader("Retry-After")
    finally:
        conn.close()


def read_api_key():
    from buycode_smoke import prompt_key

    while True:
        key = prompt_key("OpenAI Platform Key · PyRUA WET-OP · Astra high")
        for attempt in range(4):
            try:
                status, doc, _, _ = official_request(key, "GET", "/v1/models/" + MODEL)
            except (OSError, http.client.HTTPException):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
                continue
            if status == 200 and doc.get("id") == MODEL:
                return key
            if status == 401:
                print(f"OpenAI model access HTTP {status}, reopening the OpenAI key dialog", flush=True)
                break
            if status >= 500 and attempt < 3:
                time.sleep(2 ** attempt)
                continue
            # Some scoped keys can create responses without permission to list models.
            if status in (403, 404):
                return key
            raise RuntimeError(f"OpenAI model lookup HTTP {status}")


class PlanningArm(IsolatedArm):
    """Expose read-only references through the same interface for both planner runtimes."""

    def __init__(self, *args, local_validation=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.local_validation = local_validation
        self.inspection_enabled = "track_vessel" in self.allowed

    def get_tools_spec(self):
        tools = super().get_tools_spec()
        references = [SKILL_TOOL]
        if self.inspection_enabled:
            groups = [group for group, names in SPECIALIST_GROUPS.items() if any(n in self.allowed for n in names)]
            references.extend([ASSET_TOOL, REGION_TOOL, MOTION_TOOL, {
                "name": "describe_tools", "description": "Read optional robot methods for one operation.",
                "parameters": {"type": "object", "properties": {"group": {"type": "string", "enum": groups}},
                               "required": ["group"], "additionalProperties": False}}])
        return tools + [{"name": t["name"], "description": t["description"], "input_schema": t["parameters"]}
                        for t in references]

    def execute_tool(self, name, args):
        frame = self.robo._backend.frame
        if name == "use_skill" and set(args) == {"name"}:
            return ArmResult(use_skill(args["name"], episode=frame.episode, local_validation=self.local_validation,
                                       available_methods=self.allowed))
        if self.inspection_enabled and name == "describe_tools" and set(args) == {"group"}:
            return ArmResult(specialist_tools(self.allowed, args["group"]))
        if self.inspection_enabled and name == "lookup_asset_parts":
            return ArmResult(lookup_asset_parts(**args))
        if self.inspection_enabled and name == "inspect_motion":
            report, sheets = inspect_motion(self.robo._backend.rgb_history, frame, **args)
            images = []
            for sheet in sheets:
                out = io.BytesIO()
                sheet.save(out, format="PNG")
                images.append(out.getvalue())
            return ArmResult(report, images)
        if self.inspection_enabled and name == "inspect_region":
            report, items = inspect_region(frame, **args)
            data = base64.b64decode(items[-1]["image_url"].split(",", 1)[1])
            png = io.BytesIO()
            with Image.open(io.BytesIO(data)) as crop:
                crop.save(png, format="PNG")
            return ArmResult(report, [png.getvalue()])
        return super().execute_tool(name, args)


class AstraCells:
    model, host = MODEL, HOST
    key_stage = "awaiting_openai_key"
    read_key = staticmethod(read_api_key)

    def __init__(self, backend, folder, key, save, *, primitives="hybrid", arm="program",
                 max_turns=DEFAULT_TURNS, budget_s=DEFAULT_BUDGET_S, skill_on_demand=True, local_validation=False,
                 live_four_views=False, physics_horizon=None):
        check_budget_options(max_turns, budget_s)
        self.backend, self.folder, self.key, self.save = backend, folder, key, save
        self.arm, self.max_turns, self.budget_s = arm, max_turns, budget_s
        self.live_four_views = live_four_views
        self.physics_horizon = physics_horizon
        self.main_tool = "python" if arm == "cells" else "run_program"
        self.instructions = planner_instructions(primitives, arm, episode=backend.frame.episode,
                                                 local_validation=local_validation, skill_on_demand=skill_on_demand)
        self.deadline = self.stop_reason = None
        robot_cls = get_adapter("wetop_lift2").robot_cls
        robot = robot_cls(backend, primitives="full" if "propose_pi05" in methods(primitives) else "no-vla")
        self.toolkit = PlanningArm(robot, primitives=primitives, arm=arm, workspace=folder / arm,
                                  local_validation=local_validation,
                                  images="on-demand", feedback="pure", program_timeout_s=PROGRAM_TIMEOUT_S,
                                  max_turns=max_turns)
        self.tools = [{"type": "function", "name": tool["name"], "description": tool["description"],
                       "parameters": tool["input_schema"], "strict": False}
                      for tool in self.toolkit.get_tools_spec()]
        self.inspection_enabled = self.toolkit.inspection_enabled
        if arm == "program":
            main = next(tool for tool in self.tools if tool["name"] == self.main_tool)
            main["description"] = "Run a Python program defining run(robo) on this Lift2 worker."
            main["parameters"] = {"type":"object","properties":{"code":{"type":"string"}},
                                  "required":["code"],"additionalProperties":False}
        self.prior_context = []
        self.history = []
        self.turn = self.attempts = 0
        self.usage = {"input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "cached_tokens": 0}
        self.context_revision = 0

    def remaining(self):
        seconds = self.deadline - time.monotonic()
        if seconds <= 0:
            raise PlannerBudget("wall_time_budget")
        return seconds

    def wait_retry(self, seconds):
        time.sleep(min(seconds, self.remaining()))

    def shorten_history(self):
        """Retain complete recent model/tool exchanges, including their accompanying reasoning items."""
        if not self.history:
            raise OverflowError("The current instruction and observation exceed the provider context")
        starts = [i for i, item in enumerate(self.history) if item.get("role") == "user"
                  and str(item.get("content", "")).startswith('{"task":')]
        cutoff = starts[(len(starts) + 1) // 2] if len(starts) > 1 else len(self.history)
        del self.history[:cutoff]
        self.context_revision += 1
        self.save(context_revisions=self.context_revision)

    def count_usage(self, usage):
        self.usage["input_tokens"] += int(usage.get("input_tokens") or 0)
        self.usage["output_tokens"] += int(usage.get("output_tokens") or 0)
        self.usage["reasoning_tokens"] += int((usage.get("output_tokens_details") or {}).get("reasoning_tokens") or 0)
        self.usage["cached_tokens"] += int((usage.get("input_tokens_details") or {}).get("cached_tokens") or 0)

    def response(self, payload):
        run_name = self.folder.name
        for attempt in range(6):
            timeout = min(240, self.remaining())
            self.attempts += 1
            try:
                status, doc, request_id, retry = official_request(self.key, "POST", "/v1/responses",
                    payload, f"{run_name}-{self.turn}-{self.context_revision}", timeout_s=timeout)
            except (OSError, http.client.HTTPException, socket.timeout) as exc:
                status, doc, request_id, retry = 0, {"error": {"code": type(exc).__name__}}, None, None
            err = doc.get("error") or {}
            code = str(err.get("code") or err.get("type") or "")[:80]
            code = code if re.fullmatch(r"[\w.-]*", code) else "provider_error"
            usage = doc.get("usage") or {}
            self.count_usage(usage)
            append(self.folder / "api-events.jsonl", dict(turn=self.turn, tick=self.backend.tick, http=status,
                   request_id=request_id, response_id=doc.get("id"), model=doc.get("model"),
                   status=doc.get("status"), usage=usage, error_code=code))
            if status == 200 and doc.get("status") in ("completed", "incomplete"):
                return doc
            if code in ("context_length_exceeded", "context_window_exceeded"):
                raise OverflowError("OpenAI context window")
            if status in (401, 402, 403) or code in ("insufficient_quota", "billing_hard_limit_reached"):
                self.save(stage="awaiting_replacement_openai_key", api_http=status, api_error_code=code)
                self.key = read_api_key()
                continue
            if status in (0, 408, 409, 429, 500, 502, 503, 504) and attempt < 5:
                delay = float(retry) if retry and retry.isdigit() else 2 ** attempt
                self.wait_retry(min(60, max(1, delay)))
                continue
            detail = str(err.get("message") or "")[:220].replace(self.key, "[redacted]")
            raise RuntimeError(f"OpenAI HTTP {status} {code}: {detail}")
        raise RuntimeError("OpenAI retries exhausted")

    def act(self):
        self.toolkit.deadline = self.deadline = time.monotonic() + self.budget_s
        try:
            finish = self._act()
            self.stop_reason = "planner_finish" if finish is not None else "worker_stopped"
            return finish
        except PlannerBudget as exc:
            self.stop_reason = str(exc)
            self.save(stage="planner_budget_exhausted", planner_stop_reason=self.stop_reason, tick=self.backend.tick)
            return None
        finally:
            self.toolkit.close()

    def _act(self):
        requested = VIEWS
        region_images = []
        while not self.backend.closed and self.toolkit.finish is None:
            self.remaining()
            if self.turn >= self.max_turns:
                raise PlannerBudget("decision_budget")
            self.turn += 1
            tick = self.backend.tick
            state = {"task": self.backend.frame.task, **self.backend.frame.measured()}
            if self.physics_horizon is not None:
                state["remaining_physics_steps"] = max(0, self.physics_horizon - tick)
            views = list(VIEWS if self.live_four_views else requested)
            observation = {"role": "user", "content": [{"type": "input_text", "text": json.dumps(state)},
                               *image_items(self.backend.frame, views, self.backend.sight), *region_images]}
            region_images = []
            self.save(stage="model_inference", planner_turn=self.turn, tick=tick, pi05_calls=self.backend.serial)
            payload = {"model": self.model, "reasoning": {"effort": "high"}, "instructions": self.instructions,
                       "input": [*self.prior_context, *self.history, observation], "tools": self.tools, "tool_choice": "required",
                       "parallel_tool_calls": False, "store": False, "include": ["reasoning.encrypted_content"],
                       "max_output_tokens": 8192}
            while True:
                self.remaining()
                try:
                    doc = self.response(payload)
                    break
                except OverflowError:
                    self.shorten_history()
                    payload["input"] = [*self.prior_context, *self.history, observation]
            self.remaining()
            # Keep the observation text and prior model/tool items in chronological order. Only
            # the fresh RGBs are retransmitted. Historical native frames stay in the video log.
            self.history.append({"role": "user", "content": observation["content"][0]["text"]})
            requested = []
            calls = [out for out in doc.get("output", []) if out.get("type") == "function_call"]
            if not calls:
                self.history.append({"role":"user","content":f"Use the {self.main_tool} or finish function now."})
                requested = VIEWS
                continue
            self.history.extend(doc["output"])
            for call in calls:
                if self.backend.closed or self.toolkit.finish is not None:
                    break
                self.remaining()
                try:
                    if len(calls) > 1:
                        raise ValueError("Submit a single tool call per decision")
                    args = json.loads(call["arguments"])
                    if not isinstance(args, dict):
                        raise ValueError("Supply a JSON object as tool arguments")
                    if call["name"] == "use_skill" or (
                        self.inspection_enabled and call["name"] in ("describe_tools", "lookup_asset_parts")
                    ):
                        output = self.toolkit.execute_tool(call["name"], args).result
                        requested = list(VIEWS)
                    elif call["name"] == "inspect_region" and self.inspection_enabled:
                        output, region_images = inspect_region(self.backend.frame, **args)
                        requested = [args["camera"]]
                    elif self.inspection_enabled and call["name"] == "inspect_motion":
                        output, sheets = inspect_motion(self.backend.rgb_history, self.backend.frame, **args)
                        region_images = [jpeg_item(sheet) for sheet in sheets]
                        requested = output["selected_views"]
                    elif call["name"] == self.main_tool:
                        if set(args) != {"code"}:
                            raise ValueError("Supply code as the only argument")
                        if not isinstance(args["code"], str):
                            raise ValueError("Supply Python source as a string")
                        output = self.toolkit.execute_tool(call["name"], args).result
                    elif call["name"] == "finish":
                        if args.get("status") not in ("success", "stuck", "failure"):
                            raise ValueError("finish status must be success, stuck or failure")
                        output = self.toolkit.execute_tool(call["name"], args).result
                    else:
                        raise ValueError("Unknown robot tool")
                except (ValueError, SyntaxError, TypeError, AttributeError) as exc:
                    output = {"error": str(exc)[:500]}
                requested.extend(v for v in output.get("images", []) if v in VIEWS and v not in requested)
                append(self.folder / "decisions.jsonl", dict(turn=self.turn, from_tick=tick, to_tick=self.backend.tick,
                       observation=state, input_cameras=views, tool=call["name"], arguments=call["arguments"], feedback=output))
                self.history.append({"type": "function_call_output", "call_id": call["call_id"],
                                     "output": json.dumps(output, ensure_ascii=False, default=str)})
            if self.backend.tick != tick:
                requested = list(VIEWS)
                region_images = []
            self.save(stage="after_cell", tick=self.backend.tick, planner_turn=self.turn,
                      pi05_calls=self.backend.serial, api_attempts=self.attempts, usage=self.usage)
        return self.toolkit.finish


class BuyCodeCells(AstraCells):
    model, host = BUYCODE_MODEL, BUYCODE_HOST
    key_stage = "awaiting_buycode_key"

    @staticmethod
    def read_key():
        from buycode_smoke import prompt_key
        return prompt_key("BuyCode Key · PyRUA WET-OP · gpt-6-astra high")

    def response(self, payload):
        # The existing streaming transport sets the model, high effort and store=False.
        content = {k: v for k, v in payload.items() if k not in ("model", "reasoning", "store")}
        for attempt in range(5):
            timeout = min(210, self.remaining())
            self.attempts += 1
            try:
                doc = buycode_response(self.key, content, self.folder / "api-events.jsonl", "pyrua_cells",
                                       request=self.turn, step=self.backend.tick, retries=0, timeout_s=timeout)
            except BuyCodeAccessError as exc:
                message = str(exc)
                if "context_length_exceeded" in message or "context_window_exceeded" in message:
                    raise OverflowError("BuyCode context window") from exc
                if attempt == 4 or not message.startswith(("BuyCode HTTP 401", "BuyCode HTTP 402", "BuyCode HTTP 403")):
                    raise
                self.save(stage="awaiting_replacement_buycode_key", api_error=message[:180])
                self.key = self.read_key()
                continue
            except RuntimeError:
                if attempt == 4:
                    raise
                self.wait_retry(2 ** (attempt + 1))
                continue
            self.count_usage(doc.get("usage") or {})
            return doc
