#!/usr/bin/env python3
"""Capture four synchronized RGB videos from a WET-OP kinematic reference."""

import argparse
import json
import shutil
import subprocess
import sys
import traceback
from contextlib import ExitStack
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

from camera_rig import RESOLUTION, RIG, apply_reference_lift, mount_cameras

WIDTH, HEIGHT = RESOLUTION
FIRST_FRAME_ATTEMPTS = 20


def preload_aws_sdk():
    # Keep the environment's AWS packages together before Kit adds pip_prebundle.
    # Replicator imports its S3 backend even when all output is local.
    if find_spec("boto3") is None:
        return
    try:
        import_module("boto3.s3.transfer")
    except ImportError as exc:
        raise RuntimeError(
            "The active Python environment could not load its AWS SDK before Isaac Sim. "
            "Run 'python -m pip check' to find incompatible boto3, botocore, or s3transfer dependencies."
        ) from exc


def cameras_for(stage, metadata):
    for camera in metadata["cameras"]:
        prim = stage.GetPrimAtPath(camera)
        if not prim or prim.GetTypeName() != "Camera":
            raise ValueError(f"Missing camera: {camera}")
        yield camera, camera.rsplit("/", 1)[1].removeprefix("WETOP_")


def encoder(ffmpeg, output, fps):
    command = [
        ffmpeg,
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "19",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output),
    ]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def verify_video(ffmpeg, video, expected_frames):
    # Decode every frame. A readable MP4 header alone can hide a truncated stream.
    result = subprocess.run(
        [
            ffmpeg,
            "-nostdin",
            "-v",
            "error",
            "-xerror",
            "-progress",
            "pipe:1",
            "-i",
            str(video),
            "-map",
            "0:v:0",
            "-vsync",
            "0",
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    progress = dict(
        line.split("=", 1) for line in result.stdout.splitlines() if "=" in line
    )
    decoded = progress.get("frame", "").strip()
    if decoded != str(expected_frames):
        raise RuntimeError(
            f"{video.name}: decoded {decoded or 'unknown'} frames, expected {expected_frames}"
        )


def attach_rgb_cameras(rep, stage, metadata, resources):
    sources = {}
    for camera, name in cameras_for(stage, metadata):
        product = rep.create.render_product(camera, (WIDTH, HEIGHT))
        resources.callback(product.destroy)
        annotator = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        annotator.attach([product])
        # detach() uses the string paths saved by attach().
        resources.callback(annotator.detach)
        sources[name] = (product, annotator)
    return sources


def read_rgb(sources, frame, render):
    import numpy as np

    # Replicator can return empty data just after attaching a render product.
    # Hold frame zero until all cameras are ready together.
    attempts = FIRST_FRAME_ATTEMPTS if frame == 0 else 1
    for attempt in range(attempts):
        render()
        images = {}
        missing = []
        for name, (_, annotator) in sources.items():
            data = annotator.get_data()
            if isinstance(data, dict):
                data = data.get("data")
            image = np.asarray(data) if data is not None else None
            if image is None or image.size == 0:
                missing.append(name)
                continue
            if (
                image.shape not in {(HEIGHT, WIDTH, 3), (HEIGHT, WIDTH, 4)}
                or image.dtype != np.uint8
            ):
                raise RuntimeError(
                    f"Invalid RGB from {name} at frame {frame}: {image.shape} {image.dtype}"
                )
            images[name] = np.ascontiguousarray(image[:, :, :3])
        if not missing:
            return images
        if frame == 0 and attempt == 0:
            print(f"Waiting for first RGB from {', '.join(missing)}", flush=True)
    raise RuntimeError(
        f"Empty RGB at frame {frame} from {', '.join(missing)} after {attempts} render step(s)"
    )


def read_camera_frame(app, rep, timeline, sources, frame, fps):
    def render():
        timeline.set_current_time(frame / fps)
        app.update()
        rep.orchestrator.step(rt_subframes=2, delta_time=0.0, pause_timeline=True)

    return read_rgb(sources, frame, render)


def reference_for_capture(folder, metadata, count, resources):
    from liquid_replay import (
        compose_reference,
        first_reference,
        read_rows,
        reference_key,
        solve,
    )
    from liquid_physics import wet
    from pxr import Sdf

    if not wet(first_reference(folder)):
        return folder / "reference.usda", []
    directory = folder / "liquid"
    mesh = directory / "liquid_surface.usdc"
    counts = directory / "liquid.jsonl.gz"
    layer = Sdf.Layer.FindOrOpen(str(mesh)) if mesh.is_file() else None
    key = reference_key(folder)
    cached = layer and layer.customLayerData.get("wetop:referenceKey") == key
    temp = Path(resources.enter_context(TemporaryDirectory(prefix="wetop-liquid-")))
    if cached and counts.is_file():
        history = read_rows(counts)
        if len(history) != metadata["frames"]:
            raise ValueError(f"Incomplete packaged liquid recording for {folder.name}")
        reference = folder / "reference.usda"
        root_layer = Sdf.Layer.FindOrOpen(str(reference))
        if "liquid/liquid_surface.usdc" in root_layer.subLayerPaths:
            return reference, history[:count]
    else:
        rows = read_rows(folder / "frames.jsonl")[:count]
        mesh = temp / "liquid_surface.usdc"
        solve(folder, rows, surface_path=mesh, output=temp)
        history = read_rows(temp / "liquid.jsonl")
    scene = temp / "liquid_reference.usda"
    compose_reference(folder, mesh, scene, metadata["fps"], count - 1)
    return scene, history[:count]


def _record_task(app, folder, output, ffmpeg, limit, resources):
    import omni.replicator.core as rep
    import omni.timeline
    import omni.usd
    from pxr import Usd

    metadata = json.loads((folder / "task.json").read_text())
    fps = metadata["fps"]
    count = min(limit, metadata["frames"]) if limit else metadata["frames"]
    context = omni.usd.get_context()
    selected, liquids = reference_for_capture(folder, metadata, count, resources)
    context.open_stage(str(selected))
    stage = context.get_stage()
    if not stage or not stage.GetPrimAtPath("/World/Objects"):
        raise RuntimeError(f"Could not open reference stage at {folder}")
    if metadata.get("camera_rig") != RIG["id"]:
        # Older bundles can use the corrected rig without modifying their USD files.
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            apply_reference_lift(stage)
            metadata["cameras"] = mount_cameras(stage, metadata.get("camera_overrides"))
        metadata["camera_rig"] = RIG["id"]
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    for _ in range(6):
        app.update()

    rep.orchestrator.set_capture_on_play(False)
    output.mkdir()
    image_sources = attach_rgb_cameras(rep, stage, metadata, resources)
    processes = {}
    success = False
    try:
        print(
            f"{folder.name}: waiting for RGB from {', '.join(image_sources)}",
            flush=True,
        )
        for frame in range(count):
            images = read_camera_frame(app, rep, timeline, image_sources, frame, fps)
            if frame == 0:
                print(
                    f"{folder.name}: first RGB ready on all {len(images)} cameras; "
                    f"encoding {count} frames with {ffmpeg}",
                    flush=True,
                )
                for name in images:
                    processes[name] = encoder(ffmpeg, output / f"{name}.mp4", fps)
            for name, image in images.items():
                try:
                    processes[name].stdin.write(memoryview(image))
                except BrokenPipeError as exc:
                    raise RuntimeError(
                        f"FFmpeg closed the input for {name} at frame {frame}"
                    ) from exc
        rep.orchestrator.wait_until_complete()
        success = True
    finally:
        encoder_errors = []
        for name, process in processes.items():
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
            code = process.wait()
            if code != 0:
                encoder_errors.append(f"{name} (exit {code})")
        if success and encoder_errors:
            raise RuntimeError(f"FFmpeg failed for {encoder_errors}")
    for name in processes:
        verify_video(ffmpeg, output / f"{name}.mp4", count)
    with (
        (folder / "frames.jsonl").open() as source,
        (output / "frames.jsonl").open("w") as target,
    ):
        for i in range(count):
            line = next(source)
            if liquids:
                row = json.loads(line)
                row["reference_ml"] = row["ml"]
                row["reference_stream"] = row.pop("stream", None)
                row["liquid"] = liquids[i]
                row["ml"] = {**row["ml"], **liquids[i]["ml"]}
                line = json.dumps(row, allow_nan=False) + "\n"
            target.write(line)
    report = {
        "task": metadata["task"],
        "fps": fps,
        "frames": count,
        "resolution": [WIDTH, HEIGHT],
        "mode": "kinematic_reference",
        "cameras": list(image_sources),
        "camera_rig": metadata["camera_rig"],
        "camera_prim_paths": metadata["cameras"],
        "camera_overrides": metadata.get("camera_overrides", {}),
    }
    if liquids:
        report["liquid"] = {
            "engine": "PhysX GPU PBD",
            "surface": "isosurface",
            "final_ml": liquids[-1]["ml"],
        }
    (output / "capture.json").write_text(json.dumps(report, indent=2) + "\n")
    return count


def capture_task(app, folder, output, ffmpeg, limit):
    if output.exists():
        raise FileExistsError(output)
    with ExitStack() as resources:
        temp = resources.enter_context(
            TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-")
        )
        pending = Path(temp) / output.name
        count = _record_task(app, folder, pending, ffmpeg, limit, resources)
        # Publish the verified files before releasing Kit's render products.
        pending.rename(output)
        print(f"Captured {count} frames per camera for {folder.name}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--task",
        type=int,
        choices=range(1, 21),
        action="append",
        help="Repeat for multiple tasks. Default is every task built.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Capture the first N frames to test the recording setup",
    )
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        parser.error("FFmpeg with libx264 is required")
    suite = args.suite.resolve()
    built = json.loads((suite / "index.json").read_text())
    available = {int(item["task"]) for item in built}
    tasks = sorted(set(args.task or available))
    if set(tasks) - available:
        parser.error(f"Tasks not built: {sorted(set(tasks) - available)}")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Choose a new output directory: {output}")
    preload_aws_sdk()
    from isaacsim import SimulationApp

    app = SimulationApp(
        {
            "headless": not args.gui,
            "renderer": "RayTracedLighting",
            "active_gpu": args.gpu,
            "physics_gpu": args.gpu,
            "multi_gpu": False,
            "fast_shutdown": True,
        }
    )
    try:
        import_module("omni.replicator.core")
        output.mkdir(parents=True)
        for n in tasks:
            name = f"task_{n:02d}"
            capture_task(app, suite / "tasks" / name, output / name, ffmpeg, args.limit)
    except Exception:
        # Kit shutdown may terminate the process before Python prints a pending exception.
        print("WET-OP capture failed:", file=sys.stderr, flush=True)
        traceback.print_exc()
        sys.stderr.flush()
        app.app.post_quit(1)
        raise SystemExit(1) from None
    finally:
        app.close()


if __name__ == "__main__":
    main()
