"""Regression tests for scheduling and observed-state scoring without starting Kit."""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from benchmark import selection, unique_object
from cabinet_motion import apply_routes
from drive_demonstration import DriveDemonstration
from outcomes import task_outcomes
from tasks import recipe
from timeline import FPS, Timeline
from weighing import WeighingTimeline


class BenchmarkTest(unittest.TestCase):
    def test_task_counts(self):
        self.assertEqual(selection({"07": 2, "14": 5}), {7: 2, 14: 5})
        self.assertEqual(selection({"all": 3}), dict.fromkeys(range(1, 21), 3))
        for invalid in (
            {},
            {"all": 1, "1": 1},
            {"1": 0},
            {"1": True},
            {"1": 1.5},
            {"0": 1},
            {"21": 1},
            {"01": 1, "1": 2},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                selection(invalid)
        with self.assertRaises(ValueError):
            json.loads('{"14":2,"14":1}', object_pairs_hook=unique_object)

    def test_calibrated_drive_commands_follow_the_recipe_clock(self):
        root = Path(__file__).parent
        initial = json.loads((root / "task14_reference.json").read_text())
        indices = {"left": list(range(8)), "right": list(range(8, 16))}
        robot = SimpleNamespace(
            dof_names=[f"joint{i}" for i in range(16)]
            + ["mobile_translate_y", "mobile_translate_x"],
            get_joint_positions=lambda: np.zeros(18),
        )
        with np.load(root / "drive_demonstrations.npz", allow_pickle=False) as data:
            for key, rows in data.items():
                number = key.removeprefix("task_")
                with self.subTest(task=number):
                    assets, actions, _ = recipe(int(number))
                    timeline = Timeline(assets, initial["initial_arms"])
                    for action in actions:
                        timeline.do(action)
                    timeline.finish()
                    policy = DriveDemonstration.load(
                        robot, indices, number, len(timeline.frames)
                    )
                    clock, samples = policy.timing(16)
                    np.testing.assert_array_equal(
                        clock[samples], np.arange(len(timeline.frames))
                    )
                    np.testing.assert_array_equal(
                        policy.step(clock[samples[-1]], None), rows[-1, 1:]
                    )
                    widths = rows[:, [7, 8, 15, 16]]
                    self.assertTrue(((0 <= widths) & (widths <= 0.044)).all())

    def test_oven_unloading_keeps_the_same_hand_to_the_tray(self):
        initial = json.loads(
            Path(__file__).with_name("task14_reference.json").read_text()
        )
        assets, actions, _ = recipe(11)
        timeline = Timeline(assets, initial["initial_arms"])
        for action in actions:
            timeline.do(action)
        timeline.finish()
        frames = len(timeline.frames)
        controller = SimpleNamespace(
            plan=np.zeros((frames, 14)),
            goal_p=np.zeros((frames, 2, 3)),
            goal_q=np.zeros((frames, 2, 4)),
            goal_jaw=np.zeros((frames, 2)),
            calibrated=np.zeros((frames, 2), dtype=bool),
            states=timeline.frames,
        )
        metadata = {"task": "11", "events": timeline.events}
        with (
            patch("cabinet_motion.load_urdf"),
            patch(
                "cabinet_motion.fk", return_value=[(np.zeros(3), Rotation.identity())]
            ),
        ):
            apply_routes(controller, metadata, actions, None, (np.zeros(3), np.eye(3)))
        for obj in ("beaker", "flask"):
            first, second = [
                event for event in timeline.events if event["phase"] == f"move/{obj}"
            ]
            with self.subTest(obj=obj):
                frames = slice(first["first_frame"], second["last_frame"] + 1)
                self.assertTrue(controller.calibrated[frames].all())
                np.testing.assert_array_equal(controller.goal_jaw[frames, 0], 0.044)
                self.assertLess(
                    controller.goal_jaw[first["last_frame"], 1],
                    controller.goal_jaw[second["last_frame"], 1],
                )

    def test_legacy_oven_door_tolerance_works_in_both_directions(self):
        states = [{"ml": {}, "poses": {"oven": [[0, 0, 0], [0, 0, 0, 1]]}}]
        metadata = {
            "fps": 15,
            "assets": {"oven": "oven"},
            "checks": [{"metric": "joint/oven/Door", "range": [0, 5]}],
        }
        actions = [["actuate", "oven", "Door", 0, "right", "handle"]]
        for angle in (-9, -4, 0, 4, 9):
            observed = [
                {
                    "object_poses": {
                        "oven": {"p_m": [0, 0, 0], "q_wxyz": [1, 0, 0, 0]}
                    },
                    "instrument_joints": {"oven/Door": angle},
                }
            ]
            with self.subTest(angle=angle):
                check = task_outcomes(metadata, actions, states, observed)[
                    "joint_abs/oven/Door"
                ]
                self.assertEqual(check["passed"], abs(angle) <= 5)

    def test_each_recipe_accepts_ideal_motion_and_rejects_an_idle_policy(self):
        initial = json.loads(
            Path(__file__).with_name("task14_reference.json").read_text()
        )
        for task in range(1, 21):
            with self.subTest(task=task):
                assets, actions, specs = recipe(task)
                model = WeighingTimeline if task in (14, 19) else Timeline
                timeline = model(assets, initial["initial_arms"])
                for action in actions:
                    timeline.do(action)
                timeline.finish()
                states = timeline.frames
                joints = {key for state in states for key in state["joints"]}
                observations = [
                    {
                        "object_poses": {
                            name: {"p_m": pos, "q_wxyz": np.roll(quat, 1)}
                            for name, (pos, quat) in state["poses"].items()
                        },
                        "instrument_joints": {
                            key: state["joints"].get(key, 0) for key in joints
                        },
                    }
                    for state in states
                ]
                metadata = {
                    "fps": FPS,
                    "assets": {k: v.kind for k, v in assets.items()},
                    "checks": [
                        {"metric": key, "range": [lo, hi]} for key, lo, hi in specs
                    ],
                }
                replay = task_outcomes(
                    metadata, actions, states, observations, legacy_pose_liquid=True
                )
                self.assertEqual([k for k, v in replay.items() if not v["passed"]], [])
                idle = task_outcomes(
                    metadata,
                    actions,
                    states,
                    [observations[0]] * len(states),
                    legacy_pose_liquid=True,
                )
                self.assertFalse(all(v["passed"] for v in idle.values()))


if __name__ == "__main__":
    unittest.main()
