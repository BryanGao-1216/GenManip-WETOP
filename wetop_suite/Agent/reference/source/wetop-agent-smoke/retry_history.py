"""Replay actual BuyCode conversations across a verified scene reset."""
import base64
import hashlib
import io
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw

from buycode_smoke import RESET_INSTRUCTION, SKILL_INTRO
from eval_artifacts import write_json
from wetop_cameras import LEGACY_CAMERAS, camera_order
from exploration import append


def compact_json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def load_demonstration_review(path):
    path = Path(path)
    record = json.loads(path.read_text())
    study = record["study"]
    if (not study.get("context_note") or not study.get("observations") or not study.get("rules")
            or not isinstance(study.get("limits"), list)):
        raise ValueError("The demonstration study is missing its notes or supporting evidence")
    digest = hashlib.sha256(compact_json(study).encode()).hexdigest()
    result = {"model": record["model"], "effort": record["effort"], "source_frames": record["source_frames"],
              "sha256": digest, "study": study}
    if "reference_image" in record:
        ref = record["reference_image"]
        image_path = (path.parent/ref["file"]).resolve(strict=True)
        if hashlib.sha256(image_path.read_bytes()).hexdigest() != ref["sha256"]:
            raise ValueError("Demonstration reference image has changed")
        result["reference_image"] = dict(file=str(image_path),sha256=ref["sha256"])
    return result


def demonstration_message(review):
    return {"role": "user", "content": (
        "Before this attempt you studied an external operator demonstration. These are your own recorded "
        "observations and reusable notes from that study. The frame numbers, poses, openings and times "
        "refer to the demonstration. Use the current scene to choose each action and verify the result.\n"
        + compact_json(review["study"]))}


def image_part(data):
    return {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")}


def contact_sheet(folder, rows, *, sam3=False):
    width, height = (208, 98) if sam3 else (144, 108)
    left, header = 48, 18
    canvas = Image.new("RGB", (left + 4 * width, header + len(rows) * height), "#171717")
    labels = ImageDraw.Draw(canvas)
    views = camera_order(rows[0]["images"])
    for col, name in enumerate(views):
        labels.text((left + col * width + 2, 2), name, fill="white")
    for n, row in enumerate(rows):
        y = header + height * n
        labels.text((3, y + 3), str(row["step"]), fill="white")
        for col, name in enumerate(views):
            with Image.open(folder / row["images"][name]) as img:
                canvas.paste(img.convert("RGB").resize((width, height), Image.Resampling.LANCZOS), (left + col * width, y))
    encoded = io.BytesIO()
    canvas.save(encoded, format="JPEG", quality=80)
    return encoded.getvalue()


def pyrua_reset_context(previous, archive):
    """Reconstruct the observable program conversation, across local PyRUA resets."""
    from demo_multiview import live_study_context
    from pyrua_wetop import recorded_wrists

    def read(path):
        return json.loads(path.read_text())

    def lines(path):
        return [json.loads(line) for line in path.read_text().splitlines()]

    # Older journals include Python reprs and JSON in stdout or returned values.
    endpoint_readout = re.compile(
        r"""["'](?:local_)?vessel_endpoint_truth["']\s*:\s*\{|["']source["']\s*:\s*["']simulator_vessel_endpoints["']"""
    )

    def contains_endpoints(value):
        if isinstance(value, dict):
            if ("vessel_endpoint_truth" in value or "local_vessel_endpoint_truth" in value
                    or value.get("source") == "simulator_vessel_endpoints"):
                return True
            return any(contains_endpoints(v) for v in value.values())
        if isinstance(value, list):
            return any(contains_endpoints(v) for v in value)
        return isinstance(value, str) and endpoint_readout.search(value) is not None

    episodes = {}
    walk = previous.resolve(strict=True)
    while walk not in episodes:
        receipt = read(walk / "receipt.json")
        if not (receipt.get("local_terminal") and receipt.get("robot") == "manip/lift2/R5a"
                and receipt.get("arm") == "program" and receipt.get("provider") == "api.buycode.tech"):
            raise ValueError("Expected a finished local BuyCode PyRUA program episode")
        message = f"{walk.name} contains simulator vessel ground truth. Its separate demonstration review can be reused."
        if (receipt.get("privileged_observation") or receipt.get("primitives") == "truth-locate"
                or contains_endpoints(receipt.get("initial_state"))):
            raise ValueError(message)
        turns = lines(walk / "decisions.jsonl")
        if contains_endpoints(turns):
            raise ValueError(message)
        episodes[walk] = (receipt, turns)
        parent = receipt.get("continued_from")
        if not parent:
            break
        walk = Path(parent).resolve(strict=True)
    else:
        raise ValueError("Circular PyRUA episode history")
    chain = list(reversed(episodes))
    archive.mkdir()
    study_path = next((d / "demonstration/buycode-study.json" for d in chain
                       if (d / "demonstration/buycode-study.json").is_file()), None)
    messages = live_study_context(study_path) if study_path else []
    manifest = {"demonstration":str(study_path) if study_path else None, "attempts":[]}
    for number, source in enumerate(chain, 1):
        receipt, turns = episodes[source]
        log = source / "decisions.jsonl"
        frames = {r["tick"]:r for r in lines(source / "frames.jsonl")}
        wrists = {r["observed_tick"]:r["measured_end"] for r in lines(source / "actions.jsonl")
                  if r["event"] == "ack" and r.get("observed_tick") is not None}
        wrists[0] = receipt["initial_state"]["wrists"]
        messages.append({"role":"user","content":f"Previous live attempt {number}. The following turns are historical."})
        choices = []
        for row in turns:
            tick = row["from_tick"]
            if "observation" in row:
                state = {k: v for k, v in row["observation"].items()
                         if k in ("task", "tick", "wrists", "joints_rad")}
            else:
                state = {"task":receipt["instruction"], "tick":tick, "wrists":wrists[tick]}
                if tick in frames:
                    state["joints_rad"] = frames[tick]["joints"]
            if "wrists" in state:
                state["wrists"] = recorded_wrists(state["wrists"])
            messages.extend((
                {"role":"user","content":compact_json(state)},
                {"role":"assistant","content":compact_json({"tool":row["tool"],"arguments":json.loads(row["arguments"])})},
                {"role":"user","content":compact_json({"historical_tool_result":row["feedback"],"end_tick":row["to_tick"]})}
            ))
            for t in (tick,row["to_tick"]):
                frame_tick = min(frames,key=lambda x:abs(x-t))
                if frame_tick not in choices:
                    choices.append(frame_tick)
        sheet_names = []
        for i in range(0,len(choices),6):
            selected = choices[i:i+6]
            pictures = [{"step":t,"images":{native:frames[t]["files"][view]
                for view,native in receipt["camera_names"].items()}} for t in selected]
            jpg = contact_sheet(source,pictures)
            name = f"attempt-{number}-views-{i//6+1}.jpg"
            (archive / name).write_bytes(jpg)
            sheet_names.append(name)
            cameras = camera_order(pictures[0]["images"])
            description = " These historical front and side cameras were fixed external views." if cameras == LEGACY_CAMERAS else ""
            messages.append({"role":"user","content":[{"type":"input_text","text":
                f"Recorded RGB for previous attempt {number}, nearest saved camera ticks {selected}, "
                f"camera columns {', '.join(cameras)}.{description}"},image_part(jpg)]})
        manifest["attempts"].append(dict(source=str(source),turns=len(turns),frames=choices,sheets=sheet_names,
            decisions_sha256=hashlib.sha256(log.read_bytes()).hexdigest(),finish=receipt.get("planner_finish")))
    messages.append({"role":"user","content":(
        "The operator reports that the previous attempt failed and has reset the same scene for another try. "
        "Your demonstration study, previous programs, tool feedback and historical images above carry over. "
        "The earlier finish closes that attempt only. All prior candidate IDs are expired; infer fresh "
        "robot and vessel poses from the new live observation. Account for the failure when planning, "
        "including what your measured gripper and carried vessel did as you tilted and changed commands.")})
    write_json(archive / "manifest.json", manifest)
    return messages, manifest


def compact_observation(row):
    obs = row["observation"]
    wrist = []
    for arm in ("left", "right"):
        pose = obs["eef"][arm]
        wrist.append([round(x, 5) for x in (*pose["position"], *pose["quaternion_wxyz"], pose["gripper_opening"])])
    state = {"step": row["step"], "wrist": wrist, "gripper_goals": obs["gripper_goals"]}
    if "tactile" in row:
        fingers = row["tactile"]["fingers"]
        state["touch"] = [[fingers[a][f][k] for k in ("now_N", "peak_N", "loaded_steps")]
                          for a in ("left", "right") for f in ("link7", "link8")]
    state["feedback"] = obs["feedback"]
    return state


SAM_HISTORY_FORMAT = (
    "Historical SAM rows are arrays [physics_step, wrists, gripper_goals, last_IK, actual_wrist_delta_mm, "
    "cylinder, flask]. Left then right wrist=[world XYZ mm, qw,qx,qy,qz times 10000, opening times 1000]. "
    "Each object=[accepted_views bitmap, visible XYZ bounds in world mm, left hand, right hand]. View bits "
    "1, 2, 4, 8 correspond to the four labelled columns of the recorded contact sheets. Each hand=[link7 distance mm, link8 distance mm, "
    "at-tip-height world delta XYZ mm, closing offset mm, section width mm]. Missing measurements are null. "
    "Historical numbers are rounded; they are visual estimates. The actions and reasons are your recorded "
    "responses. Four-view thumbnails are in step order; each shows the original camera and its annotated zoom."
)


def sam_history_observation(row):
    obs = row["observation"]
    wrists = []
    arms = ("left", "right")
    for arm in arms:
        pose = obs["eef"][arm]
        wrists.append([*[round(v*1000, 1) for v in pose["position"]],
                       *[round(v*10000) for v in pose["quaternion_wxyz"]], round(pose["gripper_opening"]*1000)])
    previous = obs["recent"][-1]["feedback"] if obs["recent"] else {}
    # An inference retry can overwrite the plain feedback field; recorded measured feedback is in recent.
    ik = previous.get("ik", {})
    deltas = previous.get("measured_wrist_delta_mm", {})
    record = [row["step"], wrists, obs["gripper_goals"], [ik.get(a) for a in arms], [deltas.get(a) for a in arms]]
    for name in ("cylinder", "flask"):
        obj = row["rgb_sam3"][name]
        bitmap = sum(1 << i for i, cam in enumerate(camera_order(row["images"])) if cam in obj["support_views"])
        geom = obj["geometry"]
        values = [bitmap, None, None, None]
        if geom is not None:
            values[1] = [round(v*1000) for pt in geom["visible_bounds_world_m"] for v in pt]
            for i, arm in enumerate(arms, 2):
                hand = geom["hands"][arm]
                section = hand.get("tip_slice")
                values[i] = [*map(round, hand["finger_surface_distance_mm"])]
                if section:
                    values[i] += [*map(round, section["delta_world_mm"]), round(section["closing_offset_mm"]),
                                  round(section["section_width_mm"])]
        record.append(values)
    return record


def observation_message(row):
    data = sam_history_observation(row) if "rgb_sam3" in row else compact_observation(row)
    if "pi05_proposal" in row:
        proposal = row["pi05_proposal"]
        data["pi05_last_tick"] = {arm:proposal[arm][-1] for arm in ("left","right")}
    return {"role": "user", "content": compact_json(data)}


def response_message(action):
    if action.get("mode") == "edit" and "model_command" in action:
        action = {"tool":"act","arguments":action["model_command"]}
    return {"role": "assistant", "content": compact_json(action)}


def indexed_turn(row, action, include_reason):
    # Only measurements and commands previously visible to the model go into this index.
    line = [row["step"]]
    for arm in ("left","right"):
        wrist = row["observation"]["eef"][arm]
        line.extend([round(x*1000) for x in wrist["position"]])
        line.append(round(wrist["gripper_opening"]*100))
    line.append(action.get("mode","pending") if action else "pending")
    if include_reason and action:
        line.append(action["reason"])
    return line


INDEX_DESCRIPTION = ("Each indexed row is [physics step, measured left world X/Y/Z mm and opening percent, "
                     "right X/Y/Z mm and opening percent, decision mode, occasional original intention]. "
                     "Look up any listed step with recall for the four original camera views, complete measured state, "
                     "pi0.5 proposal and issued action. A pending entry has no executed action.")


def sheet_message(data, title):
    return {"role": "user", "content": [{"type": "input_text", "text": title}, image_part(data)]}


def check_visual_inputs(rows, *, skill="", sam3=False):
    allowed = {"request", "step", "instructions", "observation", "images"}
    if sam3:
        allowed.add("rgb_sam3")
    sensors = {"task", "physics_steps", "horizon", "eef", "gripper_goals", "image_order", "camera_calibration", "recent", "feedback"}
    for row in rows:
        if set(row) != allowed or set(row["observation"]) != sensors:
            raise ValueError("Unexpected input in the vision-only conversation")
        views = camera_order(row["images"])
        if set(row["observation"]["image_order"]) != set(views):
            raise ValueError("Historical images do not match their observation labels")
        if sam3:
            if set(row["rgb_sam3"]) != {"cylinder", "flask"}:
                raise ValueError("Invalid SAM objects")
            for obj in row["rgb_sam3"].values():
                if set(obj) != {"views", "support_views", "geometry"} or set(obj["views"]) != set(views):
                    raise ValueError("Invalid visual SAM observation")
        prompt = row["instructions"].removesuffix(RESET_INSTRUCTION)
        _, marker, notes = prompt.partition(SKILL_INTRO)
        if bool(marker) != bool(skill) or notes != skill:
            raise ValueError("The vision-only prompt does not match the expected body skill")


class RetryHistory:
    rows_per_sheet = 8

    def __init__(self, source, folder, *, for_reset=True, visual_only=False, visual_skill="", sam3=False,
                 demonstration_study=None, embo=False, indexed=False):
        self.folder = folder
        self.visual_only = visual_only
        self.visual_skill = visual_skill
        self.sam3 = sam3
        self.embo = embo
        self.indexed = indexed
        self.indexed_live = []
        self.action_lookup = {0:{}}
        self.recall_rows = {0:{}}
        self.archive = folder / "context"
        self.archive.mkdir()
        self.messages = []
        self.pending = []
        self.live_count = 0
        self.manifest = []
        self.demonstration = None
        lineage = []
        source = Path(source).resolve() if source is not None else None
        while source is not None:
            if source in lineage:
                raise ValueError("Cycle in scene reset history")
            lineage.append(source)
            manifest = source / "context/manifest.json"
            parent = json.loads(manifest.read_text())["previous_episode"] if manifest.exists() else None
            source = Path(parent) if parent is not None else None
        for n, prior in enumerate(reversed(lineage), 1):
            self._add_prior_episode(prior, n, allow_success=not for_reset and prior == lineage[0])
        if demonstration_study is not None:
            review = load_demonstration_review(demonstration_study)
            self.messages.append(demonstration_message(review))
            if "reference_image" in review:
                self.messages.append(sheet_message(Path(review["reference_image"]["file"]).read_bytes(),
                    "Original four-view demonstration landmarks, time order across rows; f denotes the demonstration frame."))
            write_json(self.archive / "demonstration.json", review)
            self.demonstration = {k: v for k, v in review.items() if k != "study"}
        if for_reset and lineage:
            self.messages.append({"role": "user", "content": (
                "The operator has now reset the WET-OP scene to the same initial condition. Attempt the full task again. "
                "Retain your previous experience. Only frames and readings in the new attempt describe the current scene. "
                "The current physics step restarts at zero.")})
        write_json(self.archive / "manifest.json", dict(previous_episode=str(lineage[0]) if lineage else None, prior_episodes=self.manifest,
                   store=False, current_attempt_images="four current RGB + SAM panels" if sam3 else "four original JPEGs on each decision",
                   **({"older_images":"four-camera contact sheets for every decision; original images available by recall",
                       "historical_pi05":"both endpoint forecasts in the chronology; complete preview available by recall",
                       "transmission":"all prior and current decision turns replayed on every request"} if embo and not indexed else {}),
                   **({"older_images":"spaced four-camera thumbnails; original images at every indexed step available by recall",
                       "historical_pi05":"every full candidate and action available by recall",
                       "transmission":"all prior and current decisions indexed; public wrist measurements and selected intentions, with full detail on recall"} if indexed and lineage else {}),
                   **({"older_images":"preceding observations of the current episode",
                       "transmission":"demonstration and current episode only"} if indexed and not lineage else {}),
                   **({"demonstration_study": self.demonstration} if self.demonstration else {}),
                   **({"sam3_history": SAM_HISTORY_FORMAT, "older_images": "labelled four-camera contact sheets",
                       "transmission": "historical input and assistant messages replayed with every request"} if sam3 else {})))

    def _add_prior_episode(self, prior, n, *, allow_success=False):
        prior_study = prior / "context/demonstration.json"
        if prior_study.is_file():
            self.messages.append(demonstration_message(load_demonstration_review(prior_study)))
        rows = [json.loads(line) for line in (prior / "model_inputs.jsonl").read_text().splitlines()]
        if self.embo:
            result = json.loads((prior / "result.json").read_text())
            policy = json.loads((prior / "policy.json").read_text())
            expected = {"request","step","instructions","observation","images","pi05_proposal"}
            public = {"task","physics_steps","horizon","eef","gripper_goals","image_order","camera_calibration","recent","feedback"}
            if (policy.get("controlled_arms") != ["left","right"] or policy.get("skill") is not False
                    or policy.get("privileged_policy_inputs") is not False or result.get("condition") != "pour_visual"
                    or not all(set(row) == expected and set(row["observation"]) == public and
                               set(row["observation"]["image_order"]) == set(camera_order(row["images"])) and {"left","right"} <= row["pi05_proposal"].keys()
                               for row in rows)):
                raise ValueError("Expected a four-view, two-arm Embo pouring history using public observations")
        elif self.visual_only:
            result = json.loads((prior / "result.json").read_text())
            condition = "pour_sam3_skill" if self.sam3 else ("pour_visual_skill" if self.visual_skill else "pour_visual")
            if not (result.get("condition") == condition and result.get("body_skill_used") is bool(self.visual_skill)
                    and result.get("completed") and isinstance(result.get("task_success"), bool)
                    and (allow_success or not result["task_success"])):
                raise ValueError("Unexpected vision-only source episode or outcome")
            check_visual_inputs(rows, skill=self.visual_skill, sam3=self.sam3)
        action_file = "actions.jsonl" if self.visual_only or self.embo else "decisions.jsonl"
        action_rows = list(map(json.loads, (prior / action_file).read_text().splitlines()))
        actions = {r["request"]: r["action"] for r in action_rows}
        # One observation per decision step. Preserve the latest unanswered observation at the reset boundary.
        turns = {r["step"]: r for r in rows if r["request"] in actions}
        turns.setdefault(rows[-1]["step"], rows[-1])
        rows = list(turns.values())
        first, last = rows[0], rows[-1]
        if self.embo:
            self.recall_rows[n] = {row["step"]:(prior,row) for row in rows}
        if self.indexed:
            self.action_lookup[n] = {row["step"]:actions[row["request"]] for row in rows if row["request"] in actions}
            timeline = [indexed_turn(row, actions.get(row["request"]), i%12 == 0 or i == len(rows)-1)
                        for i,row in enumerate(rows)]
            self.messages.append({"role":"user","content":f"Archived run {n}, {policy['action_format']}. "
                                  + INDEX_DESCRIPTION + "\n" + compact_json(timeline)})
            selected = sorted({round(i*(len(rows)-1)/7) for i in range(8)})
            sheet = contact_sheet(prior,[rows[i] for i in selected])
            (self.archive/f"prior-{n}-landmarks.jpg").write_bytes(sheet)
            self.messages.append(sheet_message(sheet,f"Original view thumbnails of archived run {n}; rows labelled by physics step."))
            self.messages.append(sheet_message((prior/"terminal.jpg").read_bytes(),f"Last recorded four-camera view of archived run {n}."))
            self.manifest.append(dict(source=str(prior),observations=len(rows),assistant_actions=len(self.action_lookup[n]),
                                 last_step=last["step"],original_view_count=4*len(rows),archive_sheets=1))
            return
        description = f"Archived attempt {n}. The original task was: " + first["observation"]["task"]
        description += (" " + SAM_HISTORY_FORMAT if self.sam3 else
                        " Each historical observation gives wrist=[left,right], each [x,y,z,qw,qx,qy,qz,opening].")
        if "tactile" in first:
            description += " touch=[left.link7,left.link8,right.link7,right.link8], each [now_N,peak_N,loaded_steps]."
        description += " A subsequent assistant message is the real action issued. The images are timestamped in physics steps."
        if self.embo:
            description += (f" This previous run used {policy['action_format']}. Coordinates of historical actions use that "
                            "format. pi05_last_tick is the forecast displacement, rotation and opening for each arm. "
                            f"Use recall with attempt {n} and a listed decision step for its original views and full proposal.")
        self.messages.append({"role": "user", "content": description})
        for offset in range(0, len(rows), self.rows_per_sheet):
            batch = rows[offset:offset + self.rows_per_sheet]
            sheet = contact_sheet(prior, batch, sam3=self.sam3)
            name = f"prior-{n}-{batch[0]['step']:04d}-{batch[-1]['step']:04d}.jpg"
            (self.archive / name).write_bytes(sheet)
            self.messages.append(sheet_message(sheet, f"Earlier attempt {n} camera archive for the following rows."))
            for row in batch:
                if row is last:
                    content = [{"type": "input_text", "text": "Last saved observation of this attempt, original resolution. " +
                                compact_json(row["observation"])}]
                    content.extend(image_part((prior / row["images"][view]).read_bytes()) for view in row["observation"]["image_order"])
                    if "tactile" in row:
                        content.append({"type": "input_text", "text": compact_json({"tactile": row["tactile"]})})
                    if self.sam3:
                        content.append({"type": "input_text", "text": compact_json({"rgb_sam3": row["rgb_sam3"]})})
                    if self.embo:
                        content.append({"type":"input_text","text":compact_json({"pi05_proposal":row["pi05_proposal"]})})
                    self.messages.append({"role":"user", "content":content})
                else:
                    self.messages.append(observation_message(row))
                if row["request"] in actions:
                    self.messages.append(response_message(actions[row["request"]]))
        if self.embo:
            last_action = action_rows[-1]["end"]
            label = (f"Last recorded four-camera frame of archived attempt {n}. Its last executed action ended "
                     f"at step {last_action['step']}. Measured wrists after the action: {compact_json(last_action['wrists'])}. "
                     "The simulator will be reset before the new run.")
            self.messages.append(sheet_message((prior / "terminal.jpg").read_bytes(), label))
        elif self.visual_only:
            outcome = "passed" if result["task_success"] else "did not pass"
            self.messages.append(sheet_message((prior / "terminal.jpg").read_bytes(),
                                 f"Final four-camera observation of attempt {n}. The complete task {outcome}."))
        self.manifest.append(dict(source=str(prior), observations=len(rows), assistant_actions=sum(r["request"] in actions for r in rows),
                                  last_step=last["step"], original_view_count=4*len(rows),
                                  archive_sheets=(len(rows)+self.rows_per_sheet-1)//self.rows_per_sheet))

    def before_request(self, request, step):
        prefix = list(self.messages)
        if self.indexed_live:
            prefix.append({"role":"user","content":"Chronology so far in CURRENT attempt (recall attempt 0). "
                           + INDEX_DESCRIPTION + "\n" + compact_json(self.indexed_live)})
        if self.pending:
            prefix.append(sheet_message(contact_sheet(self.folder, self.pending, sam3=self.sam3),
                           "Images from the preceding steps of the CURRENT attempt; row labels are physics steps."))
        count = sum(r["assistant_actions"] for r in self.manifest)+self.live_count
        append(self.archive / "requests.jsonl", dict(request=request, step=step,
               **({"indexed_assistant_turns":count} if self.indexed else {"carried_assistant_turns":count}), current_attempt_actions=self.live_count,
               prior_messages=len(prefix),
               **({"demonstration_sha256": self.demonstration["sha256"]} if self.demonstration else {})))
        return prefix

    def recall(self, attempt, step):
        indices = self.recall_rows.get(attempt, {})
        record = indices.get(step)
        if record is None:
            return [{"type":"input_text","text":f"No saved observation at attempt {attempt}, step {step}. Available steps: {sorted(indices)}."}]
        folder, row = record
        info = {"recorded_attempt":attempt, "recorded_step":step, "observation":row["observation"],
                "pi05_proposal":row["pi05_proposal"]}
        if self.indexed:
            info["issued_action"] = self.action_lookup[attempt].get(step)
        content = [{"type":"input_text","text":"Historical observation. Current physics is unchanged. "+compact_json(info)}]
        content.extend(image_part((folder/row["images"][view]).read_bytes()) for view in row["observation"]["image_order"])
        return content

    def remember(self, row, action):
        if self.embo:
            self.recall_rows[0][row["step"]] = (self.folder,row)
        if self.indexed:
            self.action_lookup[0][row["step"]] = action
            self.indexed_live.append(indexed_turn(row,action,self.live_count%12 == 0))
            self.live_count += 1
            self.pending.append({"step":row["step"], "images":row["images"]})
            self.pending = self.pending[-4:]
            return
        self.messages.extend((observation_message(row), response_message(action)))
        self.live_count += 1
        self.pending.append({"step":row["step"], "images":row["images"]})
        if len(self.pending) == self.rows_per_sheet:
            self.messages.append(sheet_message(contact_sheet(self.folder, self.pending, sam3=self.sam3),
                                 "Images from these steps of the CURRENT attempt; row labels are physics steps."))
            self.pending.clear()
