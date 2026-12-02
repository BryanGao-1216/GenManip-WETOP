"""Contract tests for model bundle routing and the synchronous physics boundary."""

import argparse
import json
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from multiprocessing import Pipe
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from agent_location import load_settings

settings = load_settings()
from Agent import bundle_policy, suite, wire


class FullAgentTest(unittest.TestCase):
    def test_all_scenes_have_the_assigned_task_card(self):
        tasks = settings.ROOT.parent / "tasks"
        for number in range(1, 21):
            meta = json.loads((tasks / f"task_{number:02}/task.json").read_text())
            agent = suite.SuiteAgent(meta, 42, Path("."), None, {}, "http://localhost")
            prefix = f"task_{number:02}_" if number <= 14 else f"task_z{number - 14}_"
            with self.subTest(number=number):
                self.assertTrue(agent.task.startswith(prefix))
                self.assertIn(meta["title"], agent.instruction)
                self.assertIn(meta["checks"][0]["metric"], agent.instruction)
                self.assertTrue(agent.segment_prompt)

    def test_bundle_root_and_nested_checkpoint_resolve_to_the_same_files(self):
        with tempfile.TemporaryDirectory() as temp:
            bundle = Path(temp) / "my-release"
            for name in (
                "infer.py",
                "adapter.py",
                "checkpoint/params/manifest.ocdbt",
                "checkpoint/params/ocdbt.process_0/d/shard",
                "checkpoint/assets/lift2/norm_stats.json",
                "cache/big_vision/paligemma_tokenizer.model",
            ):
                path = bundle / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"fixture")
            for root in (bundle, bundle / "checkpoint"):
                parser = argparse.ArgumentParser()
                settings.add_arguments(parser)
                args = parser.parse_args(
                    [
                        "--checkpoint",
                        str(root),
                        "--openpi-python",
                        sys.executable,
                        "--agent-python",
                        sys.executable,
                    ]
                )
                args.OPENPI_DATA_HOME = None
                resolved = settings.policy_settings(args)
                self.assertEqual(resolved["WETOP_MODEL_BUNDLE"], str(bundle))
                self.assertEqual(resolved["WETOP_CHECKPOINT"], str(bundle / "checkpoint"))
                self.assertEqual(resolved["OPENPI_DATA_HOME"], str(bundle / "cache"))

            shard = bundle / "checkpoint/params/ocdbt.process_0/d/shard"
            shard.write_bytes(b"version https://git-lfs.github.com/spec/v1")
            with self.assertRaisesRegex(ValueError, "Git LFS pointer"):
                settings.policy_settings(args)
            shard.unlink()
            with self.assertRaisesRegex(ValueError, "No Orbax weight shards"):
                settings.policy_settings(args)

    def test_supplied_adapter_reads_head_and_wrists_and_returns_the_full_chunk(self):
        # Exercise IPC and the bundle's inference entry point with a tiny deterministic policy.
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.dict(
                "os.environ",
                {
                    "WETOP_OPENPI_PYTHON": sys.executable,
                    "OPENPI_DATA_HOME": temp,
                },
            ),
        ):
            folder = Path(temp)
            checkpoint = folder / "checkpoint"
            for name in ("params/manifest.ocdbt", "assets/lift2/norm_stats.json"):
                f = checkpoint / name
                f.parent.mkdir(parents=True)
                f.write_text("fixture")
            (folder / "jax.py").write_text("def devices(): return ['test-cpu']\n")
            (folder / "adapter.py").write_text(
                "CAMERAS = {'base_0_rgb': 'video.top_camera_view', 'left_wrist_0_rgb': "
                "'video.left_camera_view', 'right_wrist_0_rgb': 'video.right_camera_view'}\n"
            )
            (folder / "infer.py").write_text(
                "import numpy as np\ndef load_policy(): return object()\n"
                "def predict(policy, obs):\n"
                "    assert 'video.overlook_camera_view' not in obs\n"
                "    value = obs['video.top_camera_view'][0, 0, 0] + obs['state.joints'][0]\n"
                "    return np.full((50, 16), value), []\n"
            )
            frame = SimpleNamespace(
                tick=7,
                joints=np.arange(12) + 5,
                fingers=np.zeros(4),
                images={v: np.full((32, 48, 3), n, np.uint8) for n, v in enumerate(wire.VIEWS)},
            )
            with bundle_policy.local_bundle(folder, folder) as (identity, predict):
                self.assertEqual(identity["camera_map"]["base_0_rgb"], "video.top_camera_view")
                actions = predict(frame, "hold")
            self.assertEqual(actions.shape, (50, 16))
            np.testing.assert_array_equal(actions, np.full((50, 16), 6))

    def test_action_prefix_acknowledges_the_observation_at_its_last_tick(self):
        meta = {"task": "01", "title": "Transfer", "assets": {"flask": "flask"}, "checks": []}
        agent = suite.SuiteAgent(meta, 1, Path("."), None, {}, "http://localhost")
        with ExitStack() as peers:
            sim, planner = Pipe()
            peers.enter_context(sim)
            peers.enter_context(planner)
            agent.conn = sim
            agent.proc = Mock()
            agent.proc.wait.return_value = 0
            images = {v + "_camera": np.full((240, 320, 3), i, np.uint8) for i, v in enumerate(wire.VIEWS)}
            agent.sensors = Mock()
            agent.sensors.read.side_effect = lambda tick, *_: ({"timestep": tick}, images)
            records = []

            def control():
                wire.send_message(planner, {"op": "step", "start": 0, "targets": [[0.0] * 16, [0.1] * 16]})
                records.append(wire.receive_observation(planner))
                wire.send_message(planner, {"op": "step", "start": 2, "targets": [[0.2] * 16]})
                records.append(wire.receive_observation(planner))
                wire.send_message(planner, {"op": "finished", "tick": 3, "report": {"agent_steps": 3}})

            with ThreadPoolExecutor(max_workers=1) as pool:
                controller = pool.submit(control)
                for tick in range(3):
                    np.testing.assert_allclose(agent.action(tick), tick / 10)
                self.assertEqual(agent.finish(3, False, "contact_depth"), {"agent_steps": 3})
                controller.result(timeout=5)
            self.assertEqual([r[0]["timestep"] for r in records], [2, 3])
            self.assertIsNone(records[0][1])
            self.assertEqual(records[1][1]["sr"], 0)
            self.assertEqual(records[1][1]["termination_reason"], "contact_depth")
            for v in wire.VIEWS:
                np.testing.assert_array_equal(records[0][0][f"video.{v}_camera_view"], images[v + "_camera"])


if __name__ == "__main__":
    unittest.main()
