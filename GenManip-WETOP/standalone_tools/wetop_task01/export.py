#!/usr/bin/env python3
"""Export a Task 01 recording to a local LeRobot v2.1 dataset and read it back."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from collect import CAMERAS, RESOLUTION


def export(run, output, diagnostic):
    report = json.loads((run / "report.json").read_text())
    status = report["status"]
    if status != "passed" and not (diagnostic and status in {"smoke_ok", "failed"}):
        raise ValueError(
            f"Run status {status!r} is ineligible for export. Use --diagnostic for smoke or failed recordings."
        )
    source = run / "recording"
    if (
        not (source / "meta_info.pkl").is_file()
        or not (source / "lmdb/data.mdb").is_file()
    ):
        raise FileNotFoundError(f"Missing a complete LMDB recording at {source}")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from genmanip2lerobot import add_single_episode_to_dataset, create_dataset
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    repo_id = "wetop/task01-demo" if status == "passed" else "wetop/task01-diagnostic"
    with TemporaryDirectory(prefix=".wetop-export-", dir=output.parent) as tmp:
        root = Path(tmp) / "dataset"
        dataset = create_dataset(
            repo_id=repo_id,
            root=root,
            robot_type="lift2",
            is_dual_arm=True,
            image_writer_processes=0,
        )
        try:
            add_single_episode_to_dataset(dataset, str(source), robot_type="lift2")
        finally:
            dataset.stop_image_writer()

        reader = LeRobotDataset(repo_id=repo_id, root=root, video_backend="pyav")
        if (
            len(reader) != report["video_frames"]
            or reader.num_episodes != 1
            or reader.fps != 15
        ):
            raise RuntimeError(
                "LeRobot readback did not match the recording frame, episode or clock metadata"
            )
        expected = {
            "state.joints": (12,),
            "action.joints": (12,),
            "state.gripper": (4,),
            "action.gripper": (4,),
            "state.ee_pose": (14,),
            "action.ee_pose": (14,),
            "state.base": (3,),
            "action.base": (3,),
        }
        expected.update(
            {
                f"video.{name}_view": (3, RESOLUTION[1], RESOLUTION[0])
                for name in CAMERAS
            }
        )
        for index in sorted({0, len(reader) // 2, len(reader) - 1}):
            sample = reader[index]
            for key, shape in expected.items():
                if (
                    tuple(sample[key].shape) != shape
                    or not sample[key].isfinite().all()
                ):
                    raise RuntimeError(
                        f"Invalid LeRobot feature {key} at frame {index}"
                    )

        # Document source status with the exported dataset, including when moved on its own.
        (root / "wetop_collection_report.json").write_bytes(
            (run / "report.json").read_bytes()
        )
        if output.exists():
            raise FileExistsError(output)
        root.rename(output)
    print(f"Verified {len(reader)} frames and four cameras in {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run", required=True, type=Path, help="Directory created by collect.py"
    )
    parser.add_argument(
        "--output", required=True, type=Path, help="New local LeRobot dataset directory"
    )
    parser.add_argument(
        "--diagnostic",
        action="store_true",
        help="Permit export of a smoke or failed recording",
    )
    args = parser.parse_args()
    export(args.run.resolve(), args.output.resolve(), args.diagnostic)


if __name__ == "__main__":
    main()
