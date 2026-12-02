"""Validate WET-OP Task 01 starts and record its native camera frames."""

import json
from contextlib import contextmanager
import subprocess

import numpy as np
from PIL import Image
from scipy.spatial import ConvexHull
from wetop_cameras import CAMERAS as MOUNTED_CAMERAS, camera_order

CAMERAS = tuple(MOUNTED_CAMERAS.values())

HULL_TOLERANCE_M = 0.001
START_POSITION_TOLERANCE_M = 0.002
VIDEO_FPS = 30


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


@contextmanager
def record_flask_motion(case, path, *, record_cylinder=False):
    """Independent local referee samples; these fields never enter a policy observation."""
    flask = case.env.scene.object_list["conical_flask"]
    cylinder = case.env.scene.object_list["graduated_cylinder"] if record_cylinder else None
    previous = getattr(case, "physics_observer", None)
    with path.open("x", buffering=1) as out:
        def record():
            if previous is not None:
                previous()
            p, q = flask.get_world_pose()
            joints = case.joints()
            row = dict(step=case.sim_steps, position=np.asarray(p).tolist(), quaternion_wxyz=np.asarray(q).tolist(),
                       left_fingers_m=joints[6:8].tolist())
            if cylinder is not None:
                cp, cq = cylinder.get_world_pose()
                row.update(cylinder_position=np.asarray(cp).tolist(), cylinder_quaternion_wxyz=np.asarray(cq).tolist(),
                           right_fingers_m=joints[14:16].tolist())
            out.write(json.dumps(row) + "\n")
        record()
        case.physics_observer = record
        try:
            yield
        finally:
            case.physics_observer = previous


@contextmanager
def record_particle_positions(case, task_data, path):
    """Save world-space particles for post-episode scoring, outside the controller."""
    from pxr import UsdGeom

    transfer = task_data["goal"][1][0][0]
    scene = case.env.scene
    prim = scene.world.stage.GetPrimAtPath(transfer["cf_liquid_mesh_prim_path"])
    attr = prim.GetAttribute("points")
    count = len(attr.Get())
    horizon = case.env.num_steps
    positions = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(horizon + 1, count, 3))
    previous = case.physics_observer
    last = -1

    def record():
        nonlocal last
        if case.sim_steps != last + 1:
            raise RuntimeError("Non-contiguous native liquid readback")
        local = np.asarray(attr.Get(), dtype=np.float64)
        matrix = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
        positions[case.sim_steps] = local @ matrix[:3, :3] + matrix[3, :3]
        last = case.sim_steps

    def observe():
        if previous is not None:
            previous()
        record()

    record()
    case.physics_observer = observe
    try:
        yield
    finally:
        case.physics_observer = previous
        positions.flush()


def measure_liquid(case, task_data, *, count_overlap=False):
    from pxr import UsdGeom

    from genmanip.extensions.metrics.default.sr_based_genmanip_relationship import (
        SRBasedGenmanipRelationship,
        is_point_in_convex_hull_fast,
    )

    # Use the task's own fluid prim and vessel geometry, as its transfer metric does.
    scene = case.env.scene
    transfer = task_data["goal"][1][0][0]
    vessel_ids = (transfer["conical_flask_uid"], transfer["graduated_cylinder_uid"])
    particle_path = transfer["cf_liquid_mesh_prim_path"]
    reference = next(
        state["points"] for state in task_data["initial_particle_states"].values()
        if state["prim_path"] == particle_path
    )
    prim = scene.world.stage.GetPrimAtPath(particle_path)
    local_points = prim.GetAttribute("points").Get()
    if local_points is None or len(local_points) == 0:
        raise RuntimeError(f"No liquid points at {particle_path}.")

    transform = UsdGeom.XformCache().GetLocalToWorldTransform(prim)
    particles = np.array([transform.Transform(point) for point in local_points], dtype=float)
    if particles.shape[1:] != (3,) or not np.isfinite(particles).all():
        raise RuntimeError("The simulator returned invalid liquid point positions.")
    geometry = SRBasedGenmanipRelationship.get_target_pc_list(scene, vessel_ids)
    if set(geometry) != set(vessel_ids):
        raise RuntimeError("Could not read the geometry of both vessels.")

    masks = {
        name: is_point_in_convex_hull_fast(
            particles, ConvexHull(geometry[name]), tolerance=HULL_TOLERANCE_M,
        )
        for name in vessel_ids
    }
    inside = {name: int(mask.sum()) for name, mask in masks.items()}
    flask, cylinder = vessel_ids
    result = {
        "physics_step": case.sim_steps,
        "seed": case.info["seed"],
        "particle_prim": particle_path,
        "particle_count": len(particles),
        "expected_particle_count": len(reference),
        "inside_flask": inside[flask],
        "inside_cylinder": inside[cylinder],
        "outside_flask": len(particles) - inside[flask],
        "hull_tolerance_m": HULL_TOLERANCE_M,
        "liquid_centroid_m": particles.mean(axis=0).tolist(),
        "liquid_bounds_m": [particles.min(axis=0).tolist(), particles.max(axis=0).tolist()],
        "vessel_poses": {
            name: {
                "position": np.asarray(position).tolist(),
                "quaternion_wxyz": np.asarray(quaternion).tolist(),
            }
            for name in vessel_ids
            for position, quaternion in [scene.object_list[name].get_world_pose()]
        },
    }
    if count_overlap:
        result["inside_cylinder_only"] = int(np.count_nonzero(masks[cylinder] & ~masks[flask]))
        result["outside_both"] = int(np.count_nonzero(~(masks[cylinder] | masks[flask])))
    return result


def check_initial_liquid(case, task_data, folder):
    if case.sim_steps != 0 or case.env._step_cnt != 0:
        raise RuntimeError("The liquid check must precede the first physics step.")

    folder.mkdir()
    for name, frame in case.frames.items():
        Image.fromarray(frame).save(folder / f"{name}.png")

    result = measure_liquid(case, task_data)
    count = result["particle_count"]
    result["passed"] = (
        count == result["expected_particle_count"] == result["inside_flask"] and result["inside_cylinder"] == 0
    )
    write_json(folder / "check.json", result)
    print(f"Initial liquid check: {result['inside_flask']}/{count} in flask, passed={result['passed']}", flush=True)
    if not result["passed"]:
        raise RuntimeError(f"Liquid start failed verification. See {folder / 'check.json'}.")
    return result


def require_matching_start(reference, candidate):
    for field in ("seed", "physics_step", "particle_count", "inside_flask", "inside_cylinder"):
        if reference[field] != candidate[field]:
            raise RuntimeError(f"Initial states differ in {field}.")
    for field in ("liquid_centroid_m", "liquid_bounds_m"):
        if not np.allclose(reference[field], candidate[field], rtol=0,
                           atol=START_POSITION_TOLERANCE_M):
            raise RuntimeError(f"Initial states differ in {field}.")
    for name, pose in reference["vessel_poses"].items():
        other = candidate["vessel_poses"][name]
        if not np.allclose(pose["position"], other["position"], rtol=0,
                           atol=START_POSITION_TOLERANCE_M):
            raise RuntimeError(f"Initial {name} positions differ.")
        if abs(np.dot(pose["quaternion_wxyz"], other["quaternion_wxyz"])) < 0.99999:
            raise RuntimeError(f"Initial {name} orientations differ.")


class EpisodeVideo:
    """Stream a 2-by-2 camera view onto a fixed simulated-time video timeline."""

    def __init__(self, path, physics_dt, fps=VIDEO_FPS):
        self.fps = fps
        self.path = path
        self.partial_path = path.with_suffix(".partial.mp4")
        self.stride = round(1 / (physics_dt * self.fps))
        if self.stride < 1 or abs(self.stride * physics_dt * self.fps - 1) > 1e-6:
            raise ValueError("The physics rate must support the requested frame rate.")
        self.frames = 0
        self.views = CAMERAS
        self.last_step = None
        self.canvas = np.empty((960, 1280, 3), dtype=np.uint8)

    def __enter__(self):
        self.encoder = subprocess.Popen(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-n",
                "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", "1280x960",
                "-framerate", str(self.fps), "-i", "pipe:0", "-an",
                "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-threads", "2",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.partial_path),
            ],
            stdin=subprocess.PIPE,
        )
        return self

    def due(self, step):
        return step % self.stride == 0

    def capture(self, step, frames):
        views = camera_order(frames)
        if self.frames and views != self.views:
            raise ValueError("Camera set changed during recording")
        self.views = views
        for i, name in enumerate(views):
            y, x = (i // 2) * 480, (i % 2) * 640
            frame = frames[name]
            if frame is None or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
                raise ValueError(f"Cannot record the {name} frame at physics step {step}.")
            if frame.shape[:2] != (480, 640):
                if frame.shape[:2] != (960, 1280):
                    raise ValueError(f"Unexpected {name} image dimensions: {frame.shape}")
                frame = np.asarray(Image.fromarray(frame).resize((640, 480), Image.Resampling.BOX))
            self.canvas[y:y + 480, x:x + 640] = frame
        self.encoder.stdin.write(memoryview(self.canvas).cast("B"))
        self.frames += 1
        self.last_step = step

    def __exit__(self, exception_type, exception, tb):
        try:
            self.encoder.stdin.close()
        finally:
            try:
                status = self.encoder.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.encoder.kill()
                self.encoder.wait()
                raise
        if status:
            if exception_type is None:
                raise RuntimeError(f"Video encoder exited with status {status}.")
        elif self.frames and exception_type is None:
            self.partial_path.replace(self.path)

    def summary(self):
        return {
            "file": self.path.name,
            "fps": self.fps,
            "frame_count": self.frames,
            "physics_stride": self.stride,
            "first_physics_step": 0,
            "last_physics_step": self.last_step,
            "cameras": list(self.views),
        }
