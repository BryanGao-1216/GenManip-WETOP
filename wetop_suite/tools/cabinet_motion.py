"""Collision-checked mobile-base and right-arm transports through the open cabinet."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from robot import TCP, fk, load_urdf


def apply_routes(controller, metadata, actions, urdf, mounting):
    archive = Path(__file__).with_name("cabinet_paths.npz")
    base, basis = mounting
    chain = load_urdf(urdf)
    with np.load(archive, allow_pickle=False) as data:
        for index, (event, action) in enumerate(zip(metadata["events"], actions)):
            if action[0] != "move" or action[4] != "right":
                continue
            key = f"task_{metadata['task']}_{action[1]}"
            if key not in data:
                continue
            commands = data[key]
            first, last = event["first_frame"], event["last_frame"]
            through_tray = (
                len(commands) > last - first + 1
                and index + 1 < len(actions)
                and actions[index + 1][:2] == action[:2]
            )
            if through_tray:
                last = metadata["events"][index + 1]["last_frame"]
            if (
                commands.shape != (last - first + 1, 9)
                or not np.isfinite(commands).all()
            ):
                raise ValueError(f"Invalid cabinet transport {key}")
            if through_tray:
                # Keep the right-hand grasp from the rack to the tray.
                # Fold the free arm before the base passes the tray.
                park = np.array([0.8, 0.4, 0.5, 1.1, 0.0, 0.0])
                start = controller.plan[first - 1, 2:8].copy()
                for frame in range(first, last + 1):
                    w = min(1.0, (frame - first + 1) / 14.0)
                    w = w * w * (3 - 2 * w)
                    controller.plan[frame, 2:8] = (1 - w) * start + w * park
                controller.goal_jaw[first : last + 1, 0] = 0.044
                controller.calibrated[first : last + 1, 0] = True
            controller.plan[first : last + 1, :2] = commands[:, :2]
            controller.plan[first : last + 1, 8:] = commands[:, 2:8]
            controller.goal_jaw[first : last + 1, 1] = commands[:, -1]
            if action[2] == "oven":
                held = [
                    i
                    for i in range(first, last + 1)
                    if controller.states[i]["grasped_by"].get(action[1]) == "right"
                ]
                release = held[-1]
                # Let the light vessel settle on the wires while the wrist is stationary.
                controller.goal_jaw[release : release + 5, 1] = commands[-1, -1]
                controller.shelf_approach.update(range(release - 9, release + 5))
            controller.calibrated[first : last + 1, 1] = True
            for frame, row in enumerate(commands, first):
                end, rot = fk(chain, row[2:8])[-1]
                controller.goal_p[frame, 1] = (
                    base + basis @ (end + rot.apply(TCP)) + np.r_[row[:2], 0]
                )
                controller.goal_q[frame, 1] = (
                    Rotation.from_matrix(basis) * rot
                ).as_quat()
