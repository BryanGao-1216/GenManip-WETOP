"""PyRUA code cells and local OpenPI proposals for a WET-OP Lift2/R5a worker."""
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from pyrualean.wetop_lift2 import WetopRobot

from probe import ARMS, FINGERS, PARTITION, hold_action
from pyrua_programs import LOCATE_AND_MOTION, VLA
from pyrua_rgb_motion import RGBHistory
from wetop_cameras import CAMERAS, LEGACY_CAMERAS, POLICY_CAMERAS, camera_order, recorded_camera_sources


VIEWS = WetopRobot.CAMERAS
# Per-arm hardware limits in R5a.urdf: six revolute joints in rad, two sliders in m.
ARM_MIN = [-2.094, -.1, -.1, -1.671, -1.671, -2.094, 0., 0.]
ARM_MAX = [3.1416, 3.665, 3.24, 1.671, 1.671, 2.094, .044, .044]


def recorded_wrists(wrists):
    """Read the same proprioception fields from a journal that a live worker supplies."""
    fields = ("position", "quaternion_wxyz", "tip_midpoint_nominal", "sliders_m", "gripper_opening")
    return {arm: {k: v for k, v in wrists[arm].items() if k in fields} for arm in ARMS}


def recorded_images(directory, files, receipt):
    order = camera_order(files)
    sources = recorded_camera_sources(receipt)
    if order in (tuple(CAMERAS.values()), LEGACY_CAMERAS):
        physical = dict(zip(VIEWS, order, strict=True))
        if sources and sources != physical:
            raise ValueError("Recording camera names disagree with the saved sensor keys")
        sources = physical
    images = {}
    for view, key in zip(VIEWS, order, strict=True):
        with Image.open(directory / files[key]) as image:
            images[view] = np.asarray(image.convert("RGB"))
    return images, sources


@dataclass
class Frame:
    episode: str
    tick: int
    task: str
    joints: np.ndarray
    fingers: np.ndarray
    wrists: dict
    images: dict
    camera_sources: dict | None = None

    @classmethod
    def from_online(cls, obs):
        from online_pour_policy import frame, measured

        if obs["robot_id"] != "manip/lift2/R5a":
            raise ValueError(f"Expected a Lift2/R5a worker, got {obs['robot_id']}")
        return cls(obs["episode_id"], int(obs["timestep"]), obs["instruction"],
                   np.asarray(obs["state.joints"]).reshape(12),
                   np.asarray(obs["state.gripper"]).reshape(4), measured(obs),
                   {view: frame(obs, view) for view in VIEWS}, dict(CAMERAS))

    @classmethod
    def from_recording(cls, directory, tick=0):
        directory = Path(directory)
        receipt = json.loads((directory / "receipt.json").read_text())
        if receipt["robot"] != "manip/lift2/R5a":
            raise ValueError(f"Expected a Lift2/R5a recording, got {receipt['robot']}")
        with (directory / "frames.jsonl").open() as rows:
            row = next((row for row in map(json.loads, rows) if row["tick"] == tick), None)
        if row is None:
            raise ValueError(f"No recorded frame at tick {tick}")
        images, sources = recorded_images(directory, row["files"], receipt)
        wrists = recorded_wrists(row["wrists"])
        fingers = [wrists[arm]["sliders_m"] for arm in ARMS]
        return cls(receipt["episode"], tick, receipt["instruction"], np.asarray(row["joints"]).reshape(12),
                   np.asarray(fingers).reshape(4), wrists, images, sources)

    def policy_views(self):
        if any((self.camera_sources or {}).get(v) != CAMERAS[v] for v in POLICY_CAMERAS):
            raise ValueError("pi0.5 requires the base overview and verified left/right wrist cameras. "
                             f"Recorded camera sources: {self.camera_sources}")
        return {view: self.images[view] for view in POLICY_CAMERAS}

    def policy_input(self, instruction):
        from lift2_pi05 import observation

        return observation(np.r_[self.joints, self.fingers],
                           self.policy_views(),
                           instruction, camera_map=POLICY_CAMERAS)

    def measured(self):
        return {"tick": self.tick, "joints_rad": self.joints.tolist(), "wrists": self.wrists}

    def png(self, view):
        data = io.BytesIO()
        Image.fromarray(self.images[view]).save(data, format="PNG")
        return data.getvalue()


def native_commands(chunk):
    """Convert absolute OpenPI outputs [L6,R6,L2,R2] to native [L6,L2,R6,R2]."""
    chunk = np.asarray(chunk, dtype=float)
    if chunk.shape != (50, 16) or not np.isfinite(chunk).all():
        raise ValueError("Expected 50 finite absolute 16-D targets")
    native = np.empty_like(chunk)
    for i in range(2):
        native[:, PARTITION[i]] = chunk[:, i * 6:(i + 1) * 6]
        native[:, FINGERS[i]] = chunk[:, 12 + i * 2:14 + i * 2]
    bounded = np.clip(native, ARM_MIN * 2, ARM_MAX * 2)
    return [hold_action(row) for row in bounded], int(np.count_nonzero(native != bounded))


class Lift2Backend:
    def __init__(self, frame, policy, *, client=None, worker="0", sight=None, policy_predict=None,
                 grasp_guard=True):
        self.frame = frame
        self.policy = policy
        self.policy_predict = policy_predict
        self.client = client
        self.worker = worker
        self.tick = frame.tick
        self.closed = False
        self.episode_result = None
        self.serial = 0
        self.last_finger_targets = None
        self.sent_joint_target = None
        self.commands = []
        self.sight = sight
        self.rgb_history = RGBHistory()
        if getattr(frame, "images", None):
            self.rgb_history.append(frame.episode, frame.tick, frame.images)
        if sight is not None and hasattr(sight, "rgb_history"):
            sight.rgb_history = self.rgb_history
        self.motion = None
        if sight is not None:
            from pyrua_lift2_motion import Lift2Motion
            self.motion = Lift2Motion(self, grasp_guard=grasp_guard)

    def cancel(self):
        self.closed = True

    def solved(self):
        return bool(self.episode_result and self.episode_result.get("sr") == 1)

    def env_steps(self):
        return self.tick

    def _check_frame(self, step):
        if self.frame.tick != self.tick or step not in (-1, self.frame.tick):
            raise ValueError("No RGB or joint readback for that tick")

    def artifact(self, name, step=-1):
        self._check_frame(step)
        return self.frame.png(name)

    def execute_tool(self, name, args):
        if name == "view_env_state":
            self._check_frame(args["step"])
            return self.frame.measured()
        if self.closed:
            raise RuntimeError("This worker episode is closed")
        if getattr(self.sight, "locate_only", False) and name not in LOCATE_AND_MOTION + VLA:
            raise ValueError(f"{name} is unavailable in the locate-only run")
        if name in ("locate", "segment", "back_project", "camera_meta", "track_rims", "track_vessel", "track_held_part"):
            if self.sight is None:
                raise ValueError("RGB geometry was not enabled")
            return getattr(self.sight, name)(self.frame, **args)
        if name in ("move_to", "approach_grasp", "set_gripper", "home", "tilt_step", "align_openings",
                    "place_stable", "reobserve_part", "align_two_view", "pour_relative"):
            read_only = name == "pour_relative" and args.get("operation", "status") in ("status", "register", "reset")
            if self.motion is None or self.sight is None or (self.client is None and not read_only):
                raise ValueError("Direct motion requires a connected worker with Lift2 geometry enabled")
            return self.with_part_observations(getattr(self.motion, name)(**args))
        if name == "propose_pi05":
            if self.policy is None and self.policy_predict is None:
                raise ValueError("No pi0.5 policy is loaded")
            instruction = args["instruction"].strip()
            if not instruction:
                raise ValueError("Give pi0.5 the current subgoal")
            if self.policy_predict is None:
                from lift2_pi05 import predict
                chunk = predict(self.policy, self.frame.policy_input(instruction))
            else:
                chunk = self.policy_predict(self.frame, instruction)
            self.commands, clipped = native_commands(chunk)
            self.serial += 1
            preview = [{"step": step, "target": np.round(self.commands[step - 1]["action"], 6).tolist()}
                       for step in (1, 5, 15, 25, 35, 50)]
            return {"candidate": self.serial, "tick": self.tick, "horizon": len(self.commands),
                    "limit_clipped_fields": clipped, "preview": preview}
        if name != "execute_prefix":
            raise ValueError(f"Unknown Lift2 tool {name}")
        if self.client is None:
            raise RuntimeError("A recording supports observation and proposals only")
        candidate, count = args["candidate"], args["count"]
        if type(candidate) is not int or candidate != self.serial or not self.commands:
            raise ValueError("The candidate has expired or was superseded")
        if type(count) is not int or not 1 <= count <= len(self.commands):
            raise ValueError("Prefix length must be an integer in the proposed horizon")
        selected = self.commands[:count]
        if self.motion is None and self.sight is None:
            # A policy-only live worker still provides the joints needed for the finger CAD check.
            from pyrua_lift2_motion import Lift2Motion
            self.motion = Lift2Motion(self, grasp_guard=False)
        if self.motion is not None:
            for idx, cmd in enumerate(selected):
                guard = self.motion.grasps
                arm = guard.prefix_conflict(cmd["action"], self.motion.finger_targets) if guard else None
                if arm is not None:
                    if not idx:
                        self.commands = []
                        return {
                            "tick": self.tick,
                            "executed": 0,
                            "reason": "complete_guarded_grasp_first",
                            "arm": arm,
                            "episode_ended": False,
                            "measured": self.frame.measured(),
                        }
                    selected = selected[:idx]
                    break
        result = self.guarded_advance(selected, "pi05")
        if self.motion is not None and result["executed"]:
            last = selected[result["executed"] - 1]["action"]
            self.motion.finger_targets = np.r_[last[FINGERS[0]], last[FINGERS[1]]]
        return self.with_part_observations(result)

    def with_part_observations(self, result):
        tracker = getattr(self.sight, "held_parts", None)
        if tracker is not None and not self.closed:
            feedback = tracker.feedback(self.frame, reacquire=True)
            if feedback["parts"]:
                return {**result, "held_parts": feedback}
        return result

    def guarded_advance(self, commands, mode, *, review=None):
        """Include the exact joint-space sweep for both arms before sending a direct or policy command."""
        clearance = getattr(self.motion, "clearance", None)
        if clearance is None:
            return self.advance(commands, mode)
        from pyrua_lift2_collision import path_review, single_view_warning

        if review is not None:
            return self.advance(commands, mode, review=review)
        options = {"request_review": True} if mode in ("move_to", "pi05", "pour_relative") else {}
        permitted, stop = clearance.prefix(commands, **options)
        if mode in ("move_to", "pi05", "pour_relative") and single_view_warning(stop):
            return self.advance(commands, mode, review=path_review(stop, self.tick))
        if not permitted:
            self.commands = []
            return {
                **stop,
                "tick": self.tick,
                "executed": 0,
                "episode_ended": False,
                "measured": self.frame.measured(),
            }
        result = self.advance(commands[:permitted], mode)
        if (
            stop
            and result["executed"] == permitted
            and not result["episode_ended"]
            and not result.get("grasp_invalidated")
            and not result.get("collision")
        ):
            result.update(stop)
        return result

    def advance(self, commands, mode, *, review=None):
        if self.closed or self.client is None or not commands:
            raise RuntimeError("Motion requires an active worker and a nonempty command sequence")
        count = len(commands)
        self.commands = []
        if hasattr(self.client, "mode"):
            self.client.mode = mode
        # A failed transport may already have moved the arms. Further motion needs a fresh sync.
        self.closed = True
        tracker = getattr(self.sight, "rims", None)
        bodies = getattr(self.sight, "vessels", {})
        start = self.tick
        alerts, tracking_events = [], []
        clearance = getattr(self.motion, "clearance", None)
        conflict = None
        ended = False
        same = True
        while self.tick - start < count:
            offset = self.tick - start
            # A loaded jaw can open and close again inside one Cartesian waypoint.
            size = (
                min(count - offset, 5 - self.tick % 5)
                if self.motion is not None or tracker is not None
                else count
            )
            group = commands[offset : offset + size]
            if review is not None:
                permitted, conflict = clearance.reviewed_prefix(group, review)
                if not permitted:
                    break
                group, size = group[:permitted], permitted
            elif offset and clearance is not None:
                options = {"request_review": True} if mode in ("move_to", "pi05", "pour_relative") else {}
                permitted, conflict = clearance.prefix(group, **options)
                from pyrua_lift2_collision import path_review, single_view_warning

                if mode in ("move_to", "pi05", "pour_relative") and single_view_warning(conflict):
                    review = path_review(conflict, self.tick)
                    permitted, conflict = clearance.reviewed_prefix(group, review)
                if not permitted:
                    break
                group, size = group[:permitted], permitted
            if tracker is not None and mode == "pi05":
                for i, arm in enumerate(ARMS):
                    hand = tracker.hands[arm]
                    body = bodies.get(arm)
                    if hand.anchor is not None or (body is not None and body.held is not None):
                        targets = np.array([c["action"][FINGERS[i]] for c in group])
                        if hand.target is not None and np.any(np.abs(targets-hand.target) > 1.e-5):
                            tracker.command_gripper(self.tick,arm,self.frame.wrists[arm],targets)
            before = self.client.step_count
            rows, done = self.client.step_chunk([{self.worker: cmd} for cmd in group])
            executed = int(self.client.step_count - before)
            worker = rows[self.worker]
            if worker.get("lock_lost") or not 0 <= executed <= size:
                raise RuntimeError("Missing worker lock or invalid step acknowledgement")
            self.tick += executed
            if executed:
                self.sent_joint_target = (
                    self.frame.episode,
                    self.tick,
                    np.asarray(group[executed - 1]["action"]),
                )
            obs = worker.get("obs")
            same = bool(obs and obs.get("episode_id") == self.frame.episode)
            self.episode_result = worker.get("episode_result")
            ended = bool(done or (obs and not same) or self.episode_result is not None
                         or (worker.get("metric") is not None and obs is None))
            if not ended and (not same or executed != size):
                raise RuntimeError("Missing complete same-episode readback")
            if same:
                if int(obs["timestep"]) != self.tick:
                    raise RuntimeError("Worker readback disagrees with the acknowledged tick")
                if executed:
                    from online_pour_policy import measured
                    from pyrua_lift2_collision import loaded_jaw
                    wrists = measured(obs)
                    target = np.asarray(group[executed-1]["action"])
                    sliders = np.asarray([target[part] for part in FINGERS])
                    previous = self.last_finger_targets
                    if previous is None and self.motion is not None:
                        previous = self.motion.finger_targets.reshape(2, 2)
                    if previous is not None:
                        for i, arm in enumerate(ARMS):
                            old = np.asarray(self.frame.wrists[arm]["sliders_m"])
                            steady = all(np.allclose(np.asarray(c["action"])[FINGERS[i]], previous[i], atol=1e-5)
                                         for c in group[:executed])
                            if (steady and loaded_jaw(old, previous[i])
                                    and np.max(np.abs(wrists[arm]["sliders_m"] - old)) > .003):
                                alerts.append(dict(tick=self.tick, arm=arm, event="finger_opening_changed"))
                    self.last_finger_targets = sliders
                    if self.motion is not None:
                        self.motion.finger_targets = sliders.ravel()
                    pouring = getattr(self.motion, "relative_pour", None)
                    if pouring is not None and pouring.grips:
                        batch = np.asarray([cmd["action"] for cmd in group[:executed]])
                        losses = pouring.observe_grippers(self.tick, wrists, batch)
                        tracking_events.extend(losses)
                        if mode == "pour_relative":
                            alerts.extend(losses)
                    if tracker is not None:
                        events = tracker.observe_grippers(self.frame.episode, self.tick, wrists, dict(zip(ARMS, sliders)))
                        tracking_events.extend(events)
                        if mode in {"tilt_step", "tilt_backoff", "align_openings", "wrist_align", "place_stable", "verify_support", "pour_relative"}:
                            alerts.extend(e for e in events if e not in alerts)
                due = [v for v in bodies.values() if v.prompt and v.due(self.tick, tracker.hands[v.arm])]
                if tracker is not None and executed and not ended:
                    for body in bodies.values():
                        if body.held is not None and body not in due:
                            body.predict_from_wrist(self.frame.episode,self.tick,wrists[body.arm],
                                                    tracker.hands[body.arm],self.sight.rig.table_z)
                if ended or alerts or self.motion is not None or self.tick - start == count or due:
                    self.frame = Frame.from_online(obs)
                    self.rgb_history.append(self.frame.episode, self.tick, self.frame.images)
                    if not ended:
                        if executed and getattr(clearance, "observe", None) is not None:
                            clearance.scene()  # Observe release on the acknowledged frame, including the last packet.
                        parts = getattr(self.sight, "held_parts", None)
                        if parts is not None and executed:
                            commands_used = np.asarray([c["action"] for c in group[:executed]])
                            parts.capture(self.frame, np.stack([commands_used[:, part] for part in FINGERS], axis=1))
                        for vessel in due:
                            vessel.observe(self.sight, self.frame, vessel.prompt, reacquire=False)
                elif executed and self.tick % 5 == 0:
                    self.rgb_history.append(self.frame.episode, self.tick,
                        {view: obs[f"video.{view}_camera_view"] for view in VIEWS})
            if ended or alerts or conflict:
                break
        self.closed = ended
        result = {"tick": self.tick, "executed": self.tick-start, "episode_ended": ended,
                  "episode_result": self.episode_result, "measured": self.frame.measured() if same else None}
        if review is not None:
            result["path_review"] = review
        if tracking_events:
            result["tracking_events"] = tracking_events
        if alerts:
            result.update(grasp_invalidated=alerts, reason="relocalize_after_grasp_change")
        elif conflict and not ended:
            result.update(conflict)
        return result


def run_astra(backend, out_dir, *, api_key, effort="high", max_turns=128, budget_s=3600, transport=None):
    """Run PyRUA's stock OpenAI planner on this backend. An injected transport can test the wire offline."""
    from pyrua_responses import PlanningArm, planner_instructions
    from pyrualean.openai_runtime import run_openai_agent

    out_dir = Path(out_dir)
    if backend.sight is None:
        primitives = "pi05"
    else:
        primitives = "geometry" if backend.policy is None else "hybrid"
    toolkit = PlanningArm(WetopRobot(backend), primitives=primitives, arm="cells", workspace=out_dir / "cells",
                          images="on-demand", feedback="pure", max_turns=max_turns, program_timeout_s=budget_s)
    initial = out_dir / "initial"
    initial.mkdir(exist_ok=True)
    paths = []
    for view in VIEWS:
        path = initial / f"{view}.png"
        path.write_bytes(backend.frame.png(view))
        paths.append(path)
    mode = "Connected worker." if backend.client is not None else "Recorded observation. Only inspect or propose."
    prompt = "\n\n".join((backend.frame.task, mode, planner_instructions(primitives, "cells")))
    try:
        return run_openai_agent(prompt, paths, toolkit, model="gpt-6.2-astra",
                                base_url="https://api.openai.com/v1", api_key=api_key,
                                max_turns=max_turns, budget_s=budget_s, out_dir=out_dir, max_tokens=None,
                                extra_body={"reasoning_effort": effort, "parallel_tool_calls": False, "store": False},
                                should_stop=lambda: backend.closed, transport=transport)
    finally:
        toolkit.close()
