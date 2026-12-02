"""Regression tests for scheduling and observed-state scoring without starting Kit."""

import json
import unittest
from pathlib import Path

import numpy as np
from benchmark import selection, unique_object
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
                replay = task_outcomes(metadata, actions, states, observations)
                self.assertEqual([k for k, v in replay.items() if not v["passed"]], [])
                idle = task_outcomes(
                    metadata, actions, states, [observations[0]] * len(states)
                )
                self.assertFalse(all(v["passed"] for v in idle.values()))


if __name__ == "__main__":
    unittest.main()
