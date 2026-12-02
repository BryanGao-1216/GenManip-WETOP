#!/usr/bin/env python3
"""Collect or replay one WET-OP Task 01 episode using Isaac Sim 4.1."""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
TASK = "scientific_experiments/task_01_pour_flask_to_cylinder"
TASK_CONFIG = Path("configs/tasks") / TASK / "validation/mixed/mixed_1.yml"
INITIAL_STATE = Path("saved/tasks") / f"{TASK}/validation_mixed_1/000/meta_info.pkl"
CAMERAS = ("top_camera", "left_camera", "right_camera", "overlook_camera")
RESOLUTION = (640, 480)


def preflight(validation):
    """Check the public payload before loading its trusted initial-state pickle."""
    manifest = validation / "manifest.jsonl"
    entries = [
        json.loads(line) for line in manifest.read_text().splitlines() if line.strip()
    ]
    checked = {}
    for entry in entries:
        relative = Path(entry["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid manifest path: {relative}")
        if ".cache" in relative.parts:
            continue
        path = validation / relative
        with path.open("rb") as file:
            digest = hashlib.sha256()
            for block in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(block)
        if (
            path.stat().st_size != entry["size"]
            or digest.hexdigest() != entry["sha256"]
        ):
            raise ValueError(f"Public payload failed verification: {path}")
        checked[relative] = digest.hexdigest()
    for required in (TASK_CONFIG, INITIAL_STATE, Path("runtime_dependencies.json")):
        if required not in checked:
            raise ValueError(f"Missing required manifest entry: {required}")
    print(f"Verified {len(checked)} public payload files in {validation}", flush=True)
    return checked


def stage_runtime(output, validation):
    """Give GenManip its expected paths and keep generated caches in the run."""
    runtime = output / "runtime"
    assets = runtime / "saved/assets"
    assets.mkdir(parents=True)
    (runtime / "assets").symlink_to(REPO / "assets", target_is_directory=True)
    (runtime / "configs").symlink_to(REPO / "configs", target_is_directory=True)
    for name in ("scene_usds", "robot_usds", "miscs", "_dependencies"):
        (assets / name).symlink_to(
            validation / "saved/assets" / name, target_is_directory=True
        )
    return runtime


def write_json(path, data):
    path.write_text(
        json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


def run(args, output, validation, hashes):
    # Kit needs the Torch and Pydantic imports before its plugins load.
    import numpy as np
    import pydantic  # noqa: F401
    import torch
    import yaml

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wetop_suite"))
    from camera_rig import RIG, genmanip_cameras
    from capture import preload_aws_sdk

    preload_aws_sdk()
    from isaacsim import SimulationApp

    from controller import (
        CYLINDER,
        FLASK,
        PHYSICS_HZ,
        TCP_OFFSET,
        UP,
        VIDEO_FPS,
        MotionFailure,
        PourController,
        liquid_summary,
        rotation,
    )

    sys.path.insert(0, str(REPO))
    runtime = stage_runtime(output, validation)
    rgb_interval = PHYSICS_HZ // VIDEO_FPS
    config_path = output / "cameras.yaml"
    raw_config = yaml.safe_load((validation / TASK_CONFIG).read_text())[
        "evaluation_configs"
    ][0]
    camera_setting = raw_config["domain_randomization"]["cameras"]
    relative_config = Path(camera_setting["config_path"])
    camera_source = args.camera_config or next(
        (
            path
            for path in (validation / relative_config, REPO / relative_config)
            if path.is_file()
        ),
        None,
    )
    if camera_source is not None:
        supplied = yaml.safe_load(camera_source.read_text())
        cameras = {name: supplied[name] for name in CAMERAS if name in supplied}
    else:
        cameras = genmanip_cameras()
    if set(cameras) != set(CAMERAS) or any(
        tuple(c["resolution"]) != RESOLUTION for c in cameras.values()
    ):
        raise ValueError(f"Camera YAML must define {CAMERAS} at {RESOLUTION}")
    config_path.write_text(yaml.safe_dump(cameras, sort_keys=False))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    report = {
        "status": "initializing",
        "mode": "replay" if args.replay else "smoke" if args.smoke else "collect",
        "task": TASK,
        "layout": "public_validation/000",
        "initial_state_sha256": hashes[INITIAL_STATE],
        "source_config_sha256": hashes[TASK_CONFIG],
        "seed": args.seed,
        "camera_layout": (
            RIG["id"] if camera_source is None else str(camera_source.resolve())
        ),
        "physics_hz": PHYSICS_HZ,
        "rgb_fps": VIDEO_FPS,
        "sample_interval_ticks": rgb_interval,
    }
    write_json(output / "report.json", report)
    app = SimulationApp({"headless": not args.gui})
    try:
        app._carb_settings.set("/physics/cooking/ujitsoCollisionCooking", False)
        import genmanip.extensions.metrics  # noqa: F401
        from genmanip.core.scene.scene import Scene
        from genmanip.core.scene.scene_config import SceneConfig
        from genmanip.demogen.recoder.render_recorder import RenderRecorder
        from genmanip.utils.loader.domain_randomization import (
            apply_material_overrides,
            reset_scene,
        )
        from genmanip.utils.loader.scene import recovery_scene
        from genmanip.utils.standalone.file_utils import (
            load_default_config,
            load_dict_from_pkl,
        )
        from genmanip.utils.standalone.version_utils import process_archived_config
        from genmanip.utils.usd_utils import get_src, remove_colliders
        from omni.isaac.core.prims import XFormPrim
        from pxr import UsdGeom

        class Episode:
            def __init__(self, scene, recorder):
                self.scene = scene
                self.recorder = recorder
                self.robot = scene.robot_list[0]
                self.objects = {
                    name: scene.object_list[name] for name in (CYLINDER, FLASK)
                }
                self.links = {}
                for arm in ("left", "right"):
                    base = getattr(self.robot, f"robot_base_{arm}")
                    self.links[arm] = XFormPrim(
                        base.prim_path.rsplit("/", 1)[0] + "/link6"
                    )
                self.particle_prim = scene.world.stage.GetPrimAtPath(
                    f"/World/{scene.uuid}/ParticleSet"
                )
                if not self.particle_prim.IsValid():
                    raise RuntimeError("Scene is missing ParticleSet")
                self.initial_count = len(self.particles())
                initial_count_expected = sum(
                    len(state["points"])
                    for state in task_data["initial_particle_states"].values()
                )
                if self.initial_count != initial_count_expected:
                    raise RuntimeError(
                        f"Expected {initial_count_expected} restored particles, found {self.initial_count}"
                    )
                self.home = {name: self.object_pose(name) for name in self.objects}
                self.target = self.robot.robot.get_joint_positions()[
                    self.robot.default_dof_indices
                ].copy()
                self.commands = []
                self.phases = []
                self.phase = "initial_hold"
                self.goal = None

            def arm_slice(self, arm):
                width = self.robot.arm_dof_num + self.robot.gripper_dof_num
                start = 0 if arm == "left" else width
                return slice(start, start + self.robot.arm_dof_num)

            def set_gripper(self, arm, closed):
                start = self.arm_slice(arm).stop
                self.target[start : start + self.robot.gripper_dof_num] = (
                    self.robot.gripper_close if closed else self.robot.gripper_open
                )

            def arm_pose(self, arm):
                pos, quat = self.links[arm].get_world_pose()
                return np.asarray(pos), rotation(quat)

            def object_pose(self, name):
                pos, quat = self.objects[name].get_world_pose()
                return np.asarray(pos), rotation(quat)

            def particles(self):
                points = np.asarray(self.particle_prim.GetAttribute("points").Get())
                if (
                    points.ndim != 2
                    or points.shape[1] != 3
                    or not np.isfinite(points).all()
                ):
                    raise MotionFailure("Invalid liquid particle state")
                matrix = np.asarray(
                    UsdGeom.XformCache().GetLocalToWorldTransform(self.particle_prim)
                )
                return points @ matrix[:3, :3] + matrix[3, :3]

            def liquid(self):
                return liquid_summary(
                    self.particles(),
                    self.object_pose(CYLINDER),
                    self.object_pose(FLASK),
                    self.initial_count,
                )

            def hold(self, seconds):
                for _ in range(math.ceil(seconds * PHYSICS_HZ)):
                    self.step()

            def step(self):
                if not app.is_running():
                    raise MotionFailure("Isaac Sim closed during the episode")
                tick = len(self.commands)
                if tick % rgb_interval == 0:
                    # Sample observations at t immediately before applying action[t].
                    self.scene.world.render()
                    self.record(tick)
                self.robot.robot_view.set_joint_position_targets(
                    self.target, joint_indices=self.robot.default_dof_indices
                )
                self.scene.step(render=False)
                self.commands.append(self.target.copy())
                self.phases.append(self.phase)

            def record(self, tick):
                objects = {}
                for name, obj in self.objects.items():
                    pos, quat = obj.get_world_pose()
                    objects[name] = {
                        "position": pos,
                        "orientation": quat,
                        "scale": obj.get_local_scale(),
                    }
                for name, camera in self.scene.camera_list.items():
                    image = get_src(camera, "rgb")
                    if (
                        image is None
                        or image.shape != (RESOLUTION[1], RESOLUTION[0], 3)
                        or image.dtype != np.uint8
                    ):
                        raise RuntimeError(
                            f"Invalid RGB from {name} at physics tick {tick}"
                        )
                actual = self.robot.robot.get_joint_positions()
                velocity = self.robot.robot.get_joint_velocities()
                if not np.isfinite(actual).all() or not np.isfinite(velocity).all():
                    raise MotionFailure("Robot joint state is non-finite")
                points = self.particles()
                closed = self.target[self.robot.default_gripper_dof_indices].reshape(
                    2, -1
                )
                self.recorder.load_dynamic_info(
                    objects,
                    self.target.copy(),
                    actual,
                    velocity,
                    (closed.max(axis=1) < 0.005).astype(np.float32),
                    name=self.phase,
                )
                self.recorder.add_scalar_data("wetop/physics_tick", tick)
                self.recorder.add_scalar_data(
                    "wetop/particles_world", points.astype(np.float32)
                )
                self.recorder.add_scalar_data(
                    "wetop/liquid",
                    liquid_summary(
                        points,
                        self.object_pose(CYLINDER),
                        self.object_pose(FLASK),
                        self.initial_count,
                    ),
                )

            def vessels(self):
                result = {}
                for name, axis in ((CYLINDER, [0, 1, 0]), (FLASK, UP)):
                    pos, rot = self.object_pose(name)
                    tilt = math.degrees(math.acos(np.clip(rot.apply(axis) @ UP, -1, 1)))
                    result[name] = {
                        "position": pos.tolist(),
                        "tilt_deg": tilt,
                        "height_above_initial_m": float(pos[2] - self.home[name][0][2]),
                    }
                return result

        data = load_dict_from_pkl(str(validation / INITIAL_STATE))
        task_data = data["task_data"]
        task_data["camera_data"] = cameras
        camera_setting["config_path"] = str(config_path)
        scene_config = SceneConfig(**process_archived_config(raw_config))
        defaults = load_default_config(str(runtime), "__None__.json")
        scene = Scene(scene_config)
        scene.initialize(
            defaults,
            physics_dt=1 / PHYSICS_HZ,
            rendering_dt=1 / PHYSICS_HZ,
            only_color_rep_for_camera=True,
        )
        scene.post_initialize(skip_warmup=True)
        if not math.isclose(scene.world.get_physics_dt(), 1 / PHYSICS_HZ, rel_tol=1e-5):
            raise RuntimeError(
                f"Unexpected physics step: {scene.world.get_physics_dt()}"
            )
        reset_scene(scene)
        recovery_scene(scene, task_data, scene_config.task_name, defaults)
        apply_material_overrides(scene.world.stage, scene_config)
        if "defaultGroundPlane" in scene.object_list:
            remove_colliders(scene.object_list["defaultGroundPlane"].prim_path)
        robot = scene.robot_list[0]
        robot.robot_view.set_joint_position_targets(robot.robot.get_joint_positions())
        for _ in range(scene_config.warmup_steps):
            scene.world.step(render=False)
        for _ in range(12):
            scene.world.render()
            if all(
                (frame := get_src(camera, "rgb")) is not None and frame.any()
                for camera in scene.camera_list.values()
            ):
                break
        else:
            raise RuntimeError(
                "Four nonblank camera frames were not available after warmup"
            )
        scene.build_metrics_manager(task_data["goal"], skip_steps=10, succ_cnts=50)

        tcp_config = [
            {
                "parent_prim_path": f"lift2/lift2/{link}/link6",
                "name": "wetop_tcp",
                "position": [TCP_OFFSET, 0.0, 0.0],
                "orientation": [1.0, 0.0, 0.0, 0.0],
            }
            for link in ("fl", "fr")
        ]
        recorder = RenderRecorder(
            scene.camera_list,
            robot,
            task_data["instruction"],
            log_dir=str(output / "recording"),
            name="000",
            task_data=task_data,
            tcp_config=tcp_config,
            record_depth=False,
            max_size=1,
        )
        try:
            episode = Episode(scene, recorder)
            report["initial_liquid"] = episode.liquid()
            report["initial_vessels"] = episode.vessels()
            failure = None
            try:
                if args.replay:
                    with np.load(args.replay, allow_pickle=False) as trace:
                        targets = trace["targets"]
                        phases = trace["phases"]
                        if (
                            int(trace["physics_hz"]) != PHYSICS_HZ
                            or int(trace["seed"]) != args.seed
                            or str(trace["initial_state_sha256"])
                            != hashes[INITIAL_STATE]
                            or targets.ndim != 2
                            or targets.shape != (len(phases), len(episode.target))
                            or not len(targets)
                            or not np.isfinite(targets).all()
                        ):
                            raise ValueError(
                                "Replay is incompatible with the current Task 01 state, seed or control rate"
                            )
                        for target, phase in zip(targets, phases):
                            episode.target = target
                            episode.phase = str(phase)
                            episode.step()
                elif args.smoke:
                    episode.hold(2.0)
                else:
                    PourController(episode).run(args.target_fill)
            except MotionFailure as exc:
                failure = str(exc)

            if episode.commands:
                np.savez_compressed(
                    output / "replay.npz",
                    targets=np.asarray(episode.commands),
                    phases=np.asarray(episode.phases),
                    physics_hz=PHYSICS_HZ,
                    seed=args.seed,
                    initial_state_sha256=hashes[INITIAL_STATE],
                )
            if recorder.log_num_steps:
                recorder.save(task_name=TASK)

            liquid = episode.liquid()
            vessels = episode.vessels()
            score = float(scene.metric_manager.calc_overall_score())
            checks = {
                "motion_completed": failure is None,
                "official_goal_completed": score >= 1.0 - 1e-6,
                "estimated_fill_in_range": 0.10
                <= liquid["estimated_fill_fraction"]
                <= 0.60,
                "outside_particles_within_tolerance": liquid[
                    "outside_particle_fraction"
                ]
                <= 0.02,
                "vessels_upright_at_table_height": all(
                    v["tilt_deg"] <= 10 and abs(v["height_above_initial_m"]) <= 0.018
                    for v in vessels.values()
                ),
            }
            passed = all(checks.values())
            report.update(
                status=(
                    "smoke_ok"
                    if args.smoke and not failure
                    else "passed" if passed else "failed"
                ),
                failure=failure,
                last_phase=episode.phase,
                last_goal=episode.goal,
                physics_ticks=len(episode.commands),
                video_frames=recorder.log_num_steps,
                official_metric_score=score,
                official_metric_components=scene.metric_manager.metric_score,
                final_liquid=liquid,
                final_vessels=vessels,
                checks=checks,
            )
        finally:
            recorder.release(trim=False)
    except Exception as exc:
        report.update(status="error", failure=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        write_json(output / "report.json", report)
        app.close()
    print(f"{report['status']}: {output / 'report.json'}", flush=True)
    return 0 if report["status"] in {"passed", "smoke_ok"} else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation", type=Path, default=REPO.parent / "WETOP-Bench-Validation"
    )
    parser.add_argument("--output", type=Path, help="New directory for this run")
    parser.add_argument(
        "--camera-config",
        type=Path,
        help="Optional YAML with original four camera calibration entries",
    )
    parser.add_argument(
        "--gui", action="store_true", help="Show Isaac Sim instead of running headless"
    )
    parser.add_argument(
        "--seed", type=int, default=0, help="Random seed, with public layout 000 fixed"
    )
    parser.add_argument(
        "--target-fill",
        type=float,
        default=0.30,
        help="Estimated cylinder fill at which to stop pouring",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="Verify assets without importing Isaac Sim",
    )
    mode.add_argument(
        "--smoke", action="store_true", help="Record a two-second stationary episode"
    )
    mode.add_argument(
        "--replay", type=Path, help="Execute targets from an earlier replay.npz"
    )
    args = parser.parse_args()
    if not 0.10 <= args.target_fill <= 0.60 or not 0 <= args.seed < 2**32:
        parser.error("--target-fill must be in [0.10, 0.60] and --seed in [0, 2**32)")
    if not args.preflight and not args.output:
        parser.error("--output is required for smoke, replay and collection")
    validation = args.validation.resolve()
    hashes = preflight(validation)
    if args.preflight:
        return 0
    if sys.platform != "linux":
        parser.error(
            "collection requires Linux with Isaac Sim 4.1 and an NVIDIA GPU; local asset verification uses --preflight"
        )
    output = args.output.resolve()
    if output == validation or validation in output.parents:
        parser.error("choose an output outside the public validation package")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    return run(args, output, validation, hashes)


if __name__ == "__main__":
    raise SystemExit(main())
