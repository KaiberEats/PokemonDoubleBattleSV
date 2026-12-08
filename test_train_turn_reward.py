import asyncio
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

import train_turn_reward as runner


class TurnRewardRunnerTests(unittest.IsolatedAsyncioTestCase):
    def mocks(self, stack, stage=None):
        agent = Mock()
        agent.save.side_effect = lambda path: Path(path).write_bytes(b"trained")
        stack.enter_context(patch.object(runner, "PPOAgent", return_value=agent))
        stack.enter_context(patch.object(runner, "load_teams", return_value={
            "team1": "fixed1", "team2": "fixed2", "team3": "fixed3",
            "team4": "fixed4", "team5": "fixed5"}))
        load = stack.enter_context(patch.object(runner, "load_existing_model", return_value=True))
        stage = stage or AsyncMock()
        stack.enter_context(patch.object(runner, "train_stage", stage))
        return agent, load, stage

    async def test_default_runs_maxdamage_uniformly_and_preserves_source(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            previous = Path.cwd()
            stack.callback(os.chdir, previous)
            os.chdir(directory)
            source = Path("models/tactical_39000.pt")
            source.parent.mkdir()
            source.write_bytes(b"starting-model")
            agent, load, stage = self.mocks(stack)
            await runner.main()
            output = Path("models/turn_reward.pt")
            self.assertEqual(source.read_bytes(), b"starting-model")
            self.assertEqual(output.read_bytes(), b"trained")
            stage.assert_awaited_once()
            self.assertEqual(stage.await_args.args[3], "maxdamage")
            self.assertEqual(stage.await_args.args[5], 5000)
            self.assertNotIn("team_schedule", stage.await_args.kwargs)
            self.assertIs(stage.await_args.kwargs["learner_class"], runner.TurnRewardPlayer)
            self.assertEqual(stage.await_args.kwargs["learner_kwargs"], {
                "reward_log_path": str(output.with_suffix(".rewards.jsonl"))})
            cfg = stage.await_args.args[1]
            self.assertEqual(cfg.parallel_battles, 20)
            self.assertEqual(cfg.checkpoint_every, 1000)
            self.assertEqual(cfg.update_every_episodes, 50)
            self.assertFalse(cfg.block_fake_out)
            self.assertEqual(load.call_args.args[1].model_path, str(source))
            agent.save.assert_called_once_with(str(output))
            manifest = json.loads(output.with_suffix(".run.json").read_text())
            self.assertTrue(manifest["completed"])
            self.assertEqual(manifest["completed_battles"], 5000)
            self.assertEqual(manifest["initial_sha256"], hashlib.sha256(b"starting-model").hexdigest())
            self.assertEqual(manifest["output_sha256"], hashlib.sha256(b"trained").hexdigest())
            self.assertEqual(manifest["reward"], runner.REWARD_CONFIG)
            self.assertFalse(manifest["opponent_block_fake_out"])
            self.assertIn("mirrors included", manifest["sampling"])
            self.assertEqual(len(manifest["teams"]), 5)

    async def test_failure_keeps_saved_update_and_incomplete_manifest(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
            source.write_bytes(b"base")

            async def fail_after_saved_update(*args, **kwargs):
                self.assertFalse(json.loads(output.with_suffix(".run.json").read_text())["completed"])
                output.write_bytes(b"last-successful-update")
                raise RuntimeError("simulated websocket failure")

            agent, _, _ = self.mocks(stack, AsyncMock(side_effect=fail_after_saved_update))
            with self.assertRaisesRegex(RuntimeError, "websocket"):
                await runner.main(load_model=str(source), save_model=str(output))
            self.assertEqual(source.read_bytes(), b"base")
            self.assertEqual(output.read_bytes(), b"last-successful-update")
            agent.save.assert_not_called()
            manifest = json.loads(output.with_suffix(".run.json").read_text())
            self.assertFalse(manifest["completed"])
            self.assertNotIn("completed_battles", manifest)
            self.assertEqual(manifest["error_type"], "RuntimeError")
            self.assertEqual(manifest["output_sha256"], hashlib.sha256(b"last-successful-update").hexdigest())
            self.assertFalse(list(Path(directory).glob("*.tmp")))

    async def test_cancellation_is_recorded_without_claiming_completion(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
            source.write_bytes(b"base")
            agent, _, _ = self.mocks(stack, AsyncMock(side_effect=asyncio.CancelledError()))
            with self.assertRaises(asyncio.CancelledError):
                await runner.main(load_model=str(source), save_model=str(output))
            manifest = json.loads(output.with_suffix(".run.json").read_text())
            self.assertFalse(manifest["completed"])
            self.assertEqual(manifest["error_type"], "CancelledError")
            self.assertIsNone(manifest["output_sha256"])
            self.assertFalse(output.exists())
            agent.save.assert_not_called()

    async def test_invalid_paths_counts_or_existing_output_never_create_agent(self):
        with TemporaryDirectory() as directory, patch.object(runner, "PPOAgent") as factory:
            source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
            source.write_bytes(b"base")
            for counts in (dict(parallel_battles=0), dict(battles=-1),
                           dict(parallel_battles=True), dict(battles=1.5),
                           dict(checkpoint_every=-1), dict(checkpoint_every=True)):
                with self.subTest(counts=counts), self.assertRaises(ValueError):
                    await runner.main(load_model=str(source), save_model=str(output), **counts)
            with self.assertRaises(FileNotFoundError):
                await runner.main(load_model=str(source.with_name("missing.pt")), save_model=str(output))
            with self.assertRaises(ValueError):
                await runner.main(load_model=str(source), save_model=str(source))
            for path in (output, output.with_suffix(".run.json"), output.with_suffix(".rewards.jsonl")):
                path.write_bytes(b"keep")
                with self.subTest(path=path), self.assertRaises(FileExistsError):
                    await runner.main(load_model=str(source), save_model=str(output))
                self.assertEqual(path.read_bytes(), b"keep")
                path.unlink()
            factory.assert_not_called()


class ManifestTests(unittest.TestCase):
    def test_failed_atomic_replace_preserves_previous_manifest(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "run.json"
            runner._write_manifest(path, {"completed": False})
            previous = path.read_bytes()
            with patch.object(runner.os, "replace", side_effect=OSError("denied")):
                with self.assertRaises(OSError):
                    runner._write_manifest(path, {"completed": True})
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_cli_defaults_and_alias(self):
        parser = runner.build_parser()
        args = parser.parse_args([])
        self.assertEqual((args.battles, args.parallel_battles, args.checkpoint_every), (5000, 20, 1000))
        self.assertEqual(args.load_model, "models/tactical_39000.pt")
        self.assertEqual(args.save_model, "models/turn_reward.pt")
        self.assertEqual(parser.parse_args(["--battles-per-opponent", "25"]).battles, 25)


if __name__ == "__main__":
    unittest.main()
