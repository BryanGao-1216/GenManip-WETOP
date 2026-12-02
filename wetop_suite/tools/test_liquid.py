"""Particle accounting and benchmark scoring regressions. Run without starting Kit."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from liquid_physics import interior, vessel_counts
from outcomes import task_outcomes


class LiquidTests(unittest.TestCase):
    def test_tilted_glass_spill_mix_and_accounting(self):
        rotation = Rotation.from_euler("y", 73, degrees=True)
        origin = np.array([0.21, 0.06, 0.82])
        points = rotation.apply([[0, 0, 0.04], [0.08, 0, 0.04], [0, 0, 0.07]]) + origin
        profiles = {"glass": interior("cylinder"), "surrounding": interior("cylinder")}
        poses = dict.fromkeys(profiles, (origin, rotation.as_quat()))
        state = vessel_counts(
            points,
            {"a": slice(0, 2), "b": slice(2, 3)},
            profiles,
            poses,
            {"a": 0.05, "b": 0.2},
        )
        self.assertEqual(
            state["particles_by_source"]["a"],
            {"glass": 1, "outside": 1, "surrounding": 0},
        )
        self.assertAlmostEqual(state["ml"]["glass"], 0.25)
        self.assertAlmostEqual(sum(state["ml"].values()), 0.30)

    def test_identical_wrist_poses_give_different_scores_for_a_missed_pour(self):
        metrics = [
            {"metric": "fraction/flask/cylinder", "range": [0.34, 0.60]},
            {"metric": "retained/flask/cylinder", "range": [0.95, 1]},
        ]
        md = {
            "assets": {"flask": "flask", "cylinder": "cylinder"},
            "fps": 15,
            "checks": metrics,
        }
        initial = [{"ml": {"flask": 100, "cylinder": 0}}]
        obs = [
            {
                "object_poses": dict.fromkeys(
                    md["assets"], {"p_m": [0, 0, 0], "q_wxyz": [1, 0, 0, 0]}
                )
            }
        ]
        actions = [["pour", "flask", "cylinder", 0.36, "left", ""]]
        with self.assertRaisesRegex(ValueError, "particle observations"):
            task_outcomes(md, actions, initial, obs)
        for caught in [0, 36]:
            counts = {"flask": 64, "cylinder": caught, "outside": 36 - caught}
            checks = task_outcomes(
                md,
                actions,
                initial,
                obs,
                particle_state={"ml": counts, "particles_by_source": {"flask": counts}},
            )
            self.assertEqual(all(c["passed"] for c in checks.values()), caught == 36)

    def test_titration_records_volume_and_rejects_overshoot(self):
        md = {
            "assets": {"burette": "burette", "flask": "flask"},
            "fps": 15,
            "checks": [{"metric": "progress/flask", "range": [0.98, 1]}],
        }
        initial = [{"ml": {"burette": 30, "flask": 38}}]
        obs = [
            {
                "object_poses": dict.fromkeys(
                    md["assets"], {"p_m": [0, 0, 0], "q_wxyz": [1, 0, 0, 0]}
                )
            }
        ]
        for n in [72, 300]:
            counts = {"flask": n, "burette": 300 - n, "outside": 0}
            checks = task_outcomes(
                md,
                [["titrate", "burette", "flask", 7.2, []]],
                initial,
                obs,
                particle_state={"ml": {}, "particles_by_source": {"burette": counts}},
            )
            self.assertAlmostEqual(checks["delivered_ml/flask"]["value"], n / 10)
            self.assertEqual(checks["progress/flask"]["passed"], n == 72)


if __name__ == "__main__":
    unittest.main()
