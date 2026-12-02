"""Exercise the PyRUA perception and motion interfaces on the real local validation simulator."""

import argparse
import ast
import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from wetop_cameras import CAMERAS


class LocalWorker:
    def __init__(self, case):
        self.case = case
        self.step_count = 0
        self.mode = "reset"
        self.episode = f"{case.info['task']}/{case.info['seed']}"

    def observation(self, obs):
        from probe import camera_frames

        def decode(value):
            if isinstance(value, list):
                return [decode(v) for v in value]
            if isinstance(value, dict) and value.get("type") in ("numpy_array", "tensor"):
                shape = value["shape"]
                if isinstance(shape, str):
                    shape = ast.literal_eval(shape)
                return np.frombuffer(base64.b64decode(value["data"]), dtype=value["dtype"]).reshape(shape)
            return value

        images = camera_frames(obs)
        return {
            **{k: decode(obs[k]) for k in ("state.joints", "state.gripper", "state.ee_pose", "state.base")
               if k in obs},
            "robot_id": "manip/lift2/R5a",
            "episode_id": self.episode,
            "instruction": self.case.instruction,
            "timestep": self.step_count,
            **{f"video.{name}_camera_view": images[key] for name, key in CAMERAS.items()},
        }

    def step_chunk(self, packet):
        for idx, command in enumerate(packet):
            last = idx == len(packet) - 1
            obs, score, done, info = self.case.env.step(
                command["0"], skip_obs=not last, skip_render=not last
            )
            self.step_count += 1
            self.case.sim_steps = self.step_count
            observer = getattr(self.case, "physics_observer", None)
            if observer is not None:
                observer()
            if done:
                if info.get("error"):
                    raise RuntimeError(str(info["error"]))
                if obs is None:
                    self.case.env.scene.world.render()
                    obs = self.case.env.get_obs()
                final = self.case.env.post_episode_process(info)
                if not final or final["score"] is None:
                    raise RuntimeError("Local evaluator closed without an episode score")
                score = float(final["score"])
                sr = int(abs(score - 1.0) < 1e-6)
                metric = final["finalize_payload"]
                result = dict(score=score, sr=sr, task_name=self.case.info["task"],
                              seed=self.case.info["seed"], episode_steps=metric["episode_steps"],
                              metric_score=metric["metric_score"], termination_reason=info.get(
                                  "termination_reason", "goal_reached" if sr else "step_limit"))
                return {"0": {"episode_result": result, "obs": self.observation(obs)}}, True
        return {"0": {"obs": self.observation(obs)}}, False


def local_calibration(case, frame):
    from pxr import Usd, UsdGeom
    left, orientation = case.base_frame(0)
    right, right_rot = case.base_frame(1)
    if (orientation.inv() * right_rot).magnitude() > 1e-5:
        raise ValueError("The two Lift2 mount frames have different orientations")
    world_from_common = np.eye(4)
    world_from_common[:3, :3] = orientation.as_matrix()
    world_from_common[:3, 3] = (left + right) / 2
    common_from_world = np.linalg.inv(world_from_common)
    scene = case.env.scene
    stage = scene.scene_xform.prim.GetStage()
    # Read the worktop bound from the calibration fixture in the local USD.
    table = next(
        p
        for p in stage.Traverse()
        if p.GetName() == "table"
        and (str(p.GetPath()).startswith(f"/World/{scene.uuid}/") or str(p.GetPath()) == "/World/table")
    )
    bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
    surface = bbox.ComputeWorldBound(table).ComputeAlignedRange().GetMax()[2]
    profile = {
        "frame": "shoulder_midpoint",
        "table_z_m": float((common_from_world @ [0, 0, surface, 1])[2]),
        "cameras": {},
        "source": "Lift2 RGB sensors mounted on base, head and both link6 wrist flanges",
        "common_from_world": common_from_world.tolist(),
    }
    for name, key in CAMERAS.items():
        k, optical = case.calibration(key)
        mount = common_from_world @ optical
        parent = "shoulder_midpoint"
        if name in ("left", "right"):
            link = "fl" if name == "left" else "fr"
            camera_path = scene.camera_list[key].prim_path
            if f"/{link}/link6/" not in camera_path:
                raise ValueError(f"{key} is not attached to the {name} wrist: {camera_path}")
            parent = name + "_wrist"
            wrist = frame.wrists[name]
            common_from_wrist = np.eye(4)
            common_from_wrist[:3, :3] = Rotation.from_quat(wrist["quaternion_wxyz"], scalar_first=True).as_matrix()
            common_from_wrist[:3, 3] = wrist["position"]
            mount = np.linalg.solve(common_from_wrist, mount)
        profile["cameras"][name] = {
            "parent": parent,
            "K": k.tolist(),
            "parent_from_optical": mount.tolist(),
            "size_wh": list(frame.images[name].shape[1::-1]),
        }
    return profile, common_from_world


def verify_cameras(case, folder):
    """Move each wrist independently and compare live public calibration to the sensor pose."""
    import cv2
    from pyrua_lift2_sight import CameraRig, Lift2Sight
    from pyrua_wetop import Frame, Lift2Backend

    worker = LocalWorker(case)
    initial = Frame.from_online(worker.observation(case.obs))
    profile, common_from_world = local_calibration(case, initial)
    (folder / "local-camera-rig.json").write_text(json.dumps(profile, indent=2))
    sight = Lift2Sight(CameraRig(profile), client=object(), locate_only=True)
    backend = Lift2Backend(initial, None, client=worker, sight=sight)
    report = {"passed": False, "stages": {}}
    previous = None
    for arm in (None, "left", "right"):
        stage = f"move-{arm}" if arm else "initial"
        if arm:
            before = backend.frame.wrists[arm]
            target = np.asarray(before["tip_midpoint_nominal"]) + [0.015, 0, 0.045]
            roll = Rotation.from_quat(before["quaternion_wxyz"], scalar_first=True).as_euler("ZYX", degrees=True)[2]
            moved = backend.motion.move_to(target, arm, roll=float(roll) + (12 if arm == "left" else -12))
            if not moved["reached"]:
                raise RuntimeError(f"{stage} did not reach the verification pose: {moved['reason']}")
        frame = backend.frame
        (folder / stage).mkdir()
        readings = {}
        for view, key in CAMERAS.items():
            rgb = frame.images[view]
            Image.fromarray(rgb).save(folder / stage / f"{view}.png")
            actual = common_from_world @ case.calibration(key)[1]
            meta = sight.camera_meta(frame, view)
            prediction = np.asarray(meta["common_from_optical"])
            delta = np.linalg.solve(actual, prediction)
            row = {"camera_prim": case.env.scene.camera_list[key].prim_path,
                   "tick": frame.tick, "size_wh": list(rgb.shape[1::-1]),
                   "sensor_pose": actual.tolist(), "translation_error_mm": float(1000*np.linalg.norm(delta[:3, 3])),
                   "rotation_error_deg": float(np.rad2deg(Rotation.from_matrix(delta[:3, :3]).magnitude()))}
            if previous:
                last_pose = np.array(previous[view]["sensor_pose"])
                row["sensor_travel_mm"] = float(np.linalg.norm(actual[:3, 3]-last_pose[:3, 3])*1000)
                old = previous_frame.images[view]
                row["image_change_mean_8bit"] = float(cv2.absdiff(old, rgb).mean())
            readings[view] = row
        report["stages"][stage] = readings
        (folder / stage / "state.json").write_text(json.dumps(frame.measured()))
        (folder / "verification.json").write_text(json.dumps(report, indent=2))
        for view, row in readings.items():
            if row["translation_error_mm"] > 1 or row["rotation_error_deg"] > 0.3:
                raise RuntimeError(f"{stage}/{view}: pose from camera_meta disagrees with the sensor: {row}")
            if arm and view == arm and (row["sensor_travel_mm"] < 25 or row["image_change_mean_8bit"] < 1):
                raise RuntimeError(f"{stage}/{view}: the wrist view did not follow the commanded hand")
            if arm and view != arm and row["sensor_travel_mm"] > 2:
                raise RuntimeError(f"{stage}/{view}: unexpected sensor motion")
        previous, previous_frame = readings, frame
    report["passed"] = True
    (folder / "verification.json").write_text(json.dumps(report, indent=2))
    return True


def verify(case, folder, cylinder_pixel=None):
    from pyrualean.arms import ArmToolkit
    from pyrua_lift2_sight import CameraRig, Lift2Sight
    from pyrua_wetop import Frame, Lift2Backend, WetopRobot

    client = LocalWorker(case)
    frame = Frame.from_online(client.observation(case.obs))
    profile, common_from_world = local_calibration(case, frame)
    for name in CAMERAS:
        Image.fromarray(frame.images[name]).save(folder / f"{name}.png")
    (folder / "local-camera-rig.json").write_text(json.dumps(profile, indent=2))
    sight = Lift2Sight(CameraRig(profile))
    backend = Lift2Backend(frame, None, client=client, sight=sight)
    robo = WetopRobot(backend)
    report = {
        "rig": profile["source"],
        "planner": "scripted PyRUA primitives; no model API",
        "observations": {},
    }

    def save():
        (folder / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False))

    queries = [
        ("Erlenmeyer flask", "conical_flask", None),
        ("graduated cylinder", "graduated_cylinder", None),
    ]
    if cylinder_pixel is not None:
        queries.append(("graduated cylinder", "graduated_cylinder", cylinder_pixel))
    for prompt, name, point in queries:
        measurement = robo.locate(prompt, point_rc=point)
        item = {"measurement": measurement, "primary_point_rc": point}
        if measurement["center_xyz"] is not None:
            # Object pose is evaluator-only and is read after the estimate, never supplied to locate().
            truth = case.env.scene.object_list[name].get_world_pose()[0]
            gt = (common_from_world @ np.r_[truth, 1.0])[:3]
            item["reference_origin_xyz"] = gt.tolist()
            item["horizontal_error_to_object_origin_m"] = float(
                np.linalg.norm(gt[:2] - measurement["center_xyz"][:2])
            )
        label = name + ("_point_prompt" if point else "")
        report["observations"][label] = item
        for cam, mask in sight.latest_masks.items():
            if mask is not None:
                Image.fromarray(np.uint8(mask) * 255).save(folder / f"{label}-{cam}-mask.png")
        save()
    api = ArmToolkit(robo, arm="cells", workspace=folder / "cells", images="on-demand", feedback="pure")
    checks = [
        ("open_left", "print(robo.set_gripper('left',robo.OPEN))"),
        (
            "move_left",
            "p = robo.state()['wrists']['left']['tip_midpoint_nominal']\n"
            "print(robo.move_to([p[0], p[1], p[2]+.015], arm='left'))",
        ),
        ("close_left", "print(robo.set_gripper('left',robo.CLOSE))"),
        ("home_left", "print(robo.home('left'))"),
    ]
    report["actions"] = {}
    for name, code in checks:
        before = backend.frame.measured()
        fb = api.execute_tool("python", {"code": code}).result
        if fb.get("exception") or fb.get("error"):
            raise RuntimeError(str(fb))
        after = backend.frame.measured()
        delta = {
            a: (
                np.array(after["wrists"][a]["tip_midpoint_nominal"])
                - before["wrists"][a]["tip_midpoint_nominal"]
            ).tolist()
            for a in ("left", "right")
        }
        report["actions"][name] = {
            "from_tick": before["tick"],
            "to_tick": after["tick"],
            "displacement_m": delta,
            "result": ast.literal_eval(fb["stdout"].strip()),
        }
        save()
    actions = report["actions"]
    report["motion_passed"] = bool(
        actions["move_left"]["result"]["reached"]
        and actions["move_left"]["displacement_m"]["left"][2] > 0.01
        and max(np.linalg.norm(a["displacement_m"]["right"]) for a in actions.values()) < 0.003
        and actions["open_left"]["result"]["measured"]["gripper_opening"] > 0.85
        and actions["close_left"]["result"]["measured"]["gripper_opening"] < 0.15
        and actions["home_left"]["result"]["reached"]
    )
    save()
    # A real perception-to-action test. Stop above the measured body. Do not use
    # evaluator object poses to choose the target or to qualify a grasp.
    result = robo.locate("Erlenmeyer flask")
    hover = {"location": result, "executed": False}
    if result["center_xyz"] is not None:
        tip = backend.frame.wrists["left"]["tip_midpoint_nominal"]
        height = max(tip[2], result["top_z"] + 0.07)
        above = robo.move_to([tip[0], tip[1], height], arm="left")
        hover["raise"] = above
        if above["reached"]:
            tip_target = [*result["center_xyz"][:2], height]
            before_right = np.array(backend.frame.wrists["right"]["tip_midpoint_nominal"])
            reached = robo.move_to(tip_target, arm="left")
            hover.update(
                executed=True,
                target=tip_target,
                move=reached,
                right_tcp_displacement_m=float(
                    np.linalg.norm(backend.frame.wrists["right"]["tip_midpoint_nominal"] - before_right)
                ),
            )
    report["locate_to_hover"] = hover
    report["passed"] = bool(report["motion_passed"] and hover["executed"] and hover["move"]["reached"])
    save()
    sight.client.close()
    return report["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--camera-check", action="store_true", help="Verify the four mounted RGB cameras through independent wrist motions")
    parser.add_argument(
        "--cylinder-pixel",
        type=int,
        nargs=2,
        metavar=("ROW", "COL"),
        help="Optional manually marked pixel in the local overview to test point guidance",
    )
    options = parser.parse_args()
    folder = options.output.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    from isaacsim import SimulationApp

    sys.argv = sys.argv[:1]
    app = SimulationApp(
        {"headless": True, "multi_gpu": False, "active_gpu": 0, "physics_gpu": 0}
    )
    try:
        from pxr import PhysxSchema
        from genmanip.core.evaluator.env import IsaacEvalEnvRay
        from genmanip.utils.standalone.file_utils import load_default_config
        from eval_core import EvalCase
        from probe import prepared_case

        repo = Path.cwd()
        cfg = prepared_case(repo)
        for key in list(cfg["physics_scene_config"]):
            if not hasattr(PhysxSchema.PhysxSceneAPI, f"Create{key}Attr"):
                del cfg["physics_scene_config"][key]
        paths = load_default_config(str(repo), "default.json")
        paths["EVAL_RESULT_DIR"] = str(folder / "native")
        args = SimpleNamespace(
            num_steps=3500,
            run_id="pyrua-geometry-smoke",
            save_process=False,
            episode_recorder_save_every=0,
            without_render=False,
            random_randomization=False,
            is_relative_action=False,
        )
        env = IsaacEvalEnvRay(args, app, paths, str(repo), benchmark_id="wetop-local-pyrua")
        case = EvalCase(env, cfg)
        passed = verify_cameras(case, folder) if options.camera_check else verify(case, folder, options.cylinder_pixel)
    except Exception:
        import traceback

        (folder / "error.txt").write_text(traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        app.close()
    sys.exit(0 if passed else 1)
