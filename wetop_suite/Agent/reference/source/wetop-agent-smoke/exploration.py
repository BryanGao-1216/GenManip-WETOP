"""Autonomous WET-OP embodiment exploration with an evidence-linked notebook."""
import base64
import json
import time
import numpy as np

from tokenhub_response import complete
from eval_artifacts import EpisodeVideo, measure_liquid, write_json
from eval_core import ARMS, MODEL, targets_from_decision, to_rotation

INSTRUCTIONS = """You are the explorer operating a simulated dual-arm Lift2. You have one continuous
35000-physics-step session to learn your own body and interaction with tabletop vessels.
Design your own experiments, including reversals, failed attempts, recovery and different grasps.
Learn from images, measured arm displacement, gripper motion, and IK reports. Change approach when
repeated probes fail. Explore object interaction as well as free-space kinematics. Test your claims.
Choose up to 8 successive relative waypoints for one experiment. Shorten batches around contact.
The origin for each action is the measured wrist at the start of that waypoint. World +z up,
translations in mm, world rotation vectors in degrees, normalized absolute opening 0 closed,
1 open, null maintains the previous goal. Each waypoint lasts 60 physics steps (0.5 simulated
seconds), 45 mm and 17 deg maximum. Ask for movements and observations throughout the session.
The four cameras are static; pose is the flange, not fingertip. Return JSON with experiment (specific
hypothesis), notebook (compact cumulative record of what you have actually learned plus unresolved
questions, cite step numbers and keep earlier discoveries), actions (array of objects each with
left and right arrays [dx,dy,dz,rx,ry,rz,opening]). At least one arm should move or operate its
fingers per waypoint. You will read back actual results before the next experiment."""
SUMMARY = """You are the same robot explorer. Using the supplied record of your own experiments,
draft a short reusable Chinese skill for operating the simulated Lift2 on this task. Return JSON
with title and markdown (body in Chinese). Anchor each empirical claim to observed steps.
Distinguish commanded and measured outcomes, visual judgments, negative results, and uncertainty.
Give actionable guidance for free-space motion, tool orientation, gripping and recovering.
Do not claim successful transfer or grasp without evidence. Explain what remains unverified."""


def append(path, data):
    with path.open("a") as f:
        f.write(json.dumps(data, ensure_ascii=False) + "\n")


def arm_command(part):
    if not isinstance(part, list) or len(part) != 7:
        raise ValueError("Use seven entries per arm")
    motion = np.asarray(part[:6], dtype=float)
    if not np.isfinite(motion).all():
        raise ValueError("Motion must be finite")
    g = None if part[6] is None else float(part[6])
    if g is not None and not 0 <= g <= 1:
        raise ValueError("Invalid gripper opening")
    return {"d": (motion[:3] / 1000).tolist(), "r": np.deg2rad(motion[3:]).tolist(), "g": g}


def ask(planner, prompt, content, validate):
    for attempt in range(6):
        try:
            answer, usage = complete(planner, prompt, content, max_output_tokens=6500, effort="medium")
            validate(answer)
            return answer, usage
        except (ValueError, TypeError, KeyError, OSError, RuntimeError) as exc:
            if any(f"HTTP {code}" in str(exc) for code in (400, 401, 402, 403, 404)) or attempt == 5:
                raise
            if isinstance(exc, (ValueError, TypeError, KeyError)):
                content = [*content, {"type":"input_text","text":"Correct the JSON schema: "+str(exc)[:180]}]
            time.sleep(min(20, 2 ** attempt))


def validate_batch(batch):
    if not all(isinstance(batch[k], str) and batch[k].strip() for k in ("experiment","notebook")):
        raise ValueError("Missing experiment or notebook")
    if not 1 <= len(batch["actions"]) <= 8:
        raise ValueError("Use 1 to 8 waypoints")
    for row in batch["actions"]:
        parts = [arm_command(row[a]) for a in ARMS]
        if all(not any(p["d"] + p["r"]) and p["g"] is None for p in parts):
            raise ValueError("Use an active arm or finger command")


def vessel_poses(case):
    return {name: [np.asarray(v).tolist() for v in case.env.scene.object_list[name].get_world_pose()]
            for name in ("conical_flask", "graduated_cylinder")}


def explore(case, planner, folder, task_data):
    notebook, recent, history = "", [], []
    video = EpisodeVideo(folder / "exploration.mp4", case.dt, fps=10)
    with video:
        case.video = video
        video.capture(0,case.frames)
        while case.sim_steps < case.env.num_steps and not case.done:
            names = list(case.frames)
            context = dict(step=case.sim_steps, wrist=case.eef(), cameras=names,
                           calibration={n:[a.round(5).tolist() for a in case.calibration(n)] for n in names},
                           notebook=notebook, last_measured=recent)
            content = [{"type":"input_text","text":json.dumps(context)}]
            for n in names:
                data = base64.b64encode(case.obs[f"video.{n}_view"]["data"]).decode("ascii")
                content.append({"type":"input_image","image_url":"data:image/jpeg;base64,"+data})
            batch, usage = ask(planner, INSTRUCTIONS, content, validate_batch)
            start = case.sim_steps
            append(planner.audit, dict(step=start, request=planner.calls, reasoning_effort="medium", usage=usage, batch=batch))
            notebook = batch["notebook"]
            recent = []
            for action in batch["actions"]:
                before = case.eef()
                begin = case.sim_steps
                decision = {a:arm_command(action[a]) for a in ARMS}
                targets = targets_from_decision(case, dict(**decision, reason=batch['experiment'],stop=False))
                diag = []
                vessels_before = vessel_poses(case)
                for tick in range(4):
                    try:
                        goal, grippers, feedback = case.solve(targets)
                    except ValueError as exc:
                        if not tick or "waypoint must be within" not in str(exc):
                            raise
                        diag.append({a: "waypoint_drift_reobserve" for a in ARMS})
                        break
                    case.advance(goal, grippers, feedback)
                    diag.append(feedback)
                    if case.done: break
                after = case.eef()
                result = {a:dict(mm=np.round(1000*(np.array(after[a]['position'])-before[a]['position']),1).tolist(),
                                 rot_deg=np.round(np.rad2deg((to_rotation(after[a]['quaternion_wxyz']) *
                                     to_rotation(before[a]['quaternion_wxyz']).inv()).as_rotvec()),1).tolist(),
                                 opening=round(after[a]['gripper_opening'],3),ik=diag[-1][a]) for a in ARMS}
                recent.append(dict(start=begin,end=case.sim_steps,command=action,result=result))
                append(folder/"actions.jsonl", dict(**recent[-1],before=before,after=after,targets=targets,
                                                    vessels_before=vessels_before,vessels_after=vessel_poses(case),ik=diag))
                if case.done or "waypoint_drift_reobserve" in diag[-1].values(): break
            history.append(dict(start=start,end=case.sim_steps,experiment=batch['experiment'],notebook=notebook,
                                sample=recent[-1]))
            print(f"Exploration {start} -> {case.sim_steps}: {batch['experiment']}",flush=True)
    if case.sim_steps != 35000 or case.env._step_cnt != 35000:
        raise RuntimeError(f"Exploration stopped at {case.sim_steps} / {case.env._step_cnt}: {case.failure}")
    physical = dict(steps=case.sim_steps,batches=len(history),control_ticks=case.steps,
                    physics_dt=case.dt,final_liquid=measure_liquid(case,task_data),model=MODEL,reasoning_effort="medium")
    write_json(folder/"physical-result.json",physical)
    # The explorer receives only information observed by the robot. Privileged vessel poses are local audit data.
    idx = sorted(set(np.linspace(0,len(history)-1,min(25,len(history)),dtype=int)))
    summary_input = dict(units="mm, degrees, normalized opening",experiments=[{'start':v['start'],'end':v['end'],'experiment':v['experiment']} for v in history],
                         notebooks=[history[i] for i in idx],last_measured=recent)
    def validate_skill(value):
        if not isinstance(value.get('markdown'),str) or len(value['markdown'])<100:
            raise ValueError("Return the Chinese skill body in markdown")
    draft, usage = ask(planner,SUMMARY,[{"type":"input_text","text":json.dumps(summary_input,ensure_ascii=False)}],validate_skill)
    write_json(folder/"explorer-summary.json",dict(**draft,usage=usage,reasoning_effort="medium"))
    return dict(**physical,completed=True,sim_control_ticks=case.steps,waypoints_executed=sum(1 for _ in (folder/"actions.jsonl").open()),
                video_file=video.path.name,video_frames=video.frames)
