"""Training routes, provenance, and source-preservation checks without live battles."""

import asyncio
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

import train_selection_reward as runner


class SelectionRewardRunnerTests(unittest.IsolatedAsyncioTestCase):
    def mocks(self, stack, stage=None):
        agent = Mock()
        agent.save.side_effect = lambda path: Path(path).write_bytes(b"trained")
        factory = stack.enter_context(patch.object(runner, "PPOAgent", return_value=agent))
        stack.enter_context(patch.object(runner, "load_teams", return_value={
            f"team{i}": f"fixed{i}" for i in range(1, 6)}))
        load = stack.enter_context(patch.object(runner, "load_existing_model", return_value=True))
        stage = stage or AsyncMock()
        stack.enter_context(patch.object(runner, "train_stage", stage))
        return agent, load, stage, factory

    async def test_defaults_preserve_source_and_train_selection_against_original_maxdamage(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            previous = Path.cwd()
            stack.callback(os.chdir, previous)
            os.chdir(directory)
            source = Path(runner.DEFAULT_LOAD_MODEL)
            source.parent.mkdir()
            source.write_bytes(b"starting-model")
            records = [source.with_suffix(suffix) for suffix in
                       (".run.json", ".rewards.jsonl", ".selection.jsonl")]
            for path in records:
                path.write_bytes(b"preserved-original-record")
            agent, load, stage, _ = self.mocks(stack)
            await runner.main()
            output = Path(runner.DEFAULT_SAVE_MODEL)
            self.assertEqual(source.read_bytes(), b"starting-model")
            for path in records:
                self.assertEqual(path.read_bytes(), b"preserved-original-record")
            self.assertEqual(output.read_bytes(), b"trained")
            stage.assert_awaited_once()
            self.assertEqual(stage.await_args.args[3], "maxdamage")
            self.assertEqual(stage.await_args.args[5], 5000)
            self.assertNotIn("team_schedule", stage.await_args.kwargs)
            self.assertIs(stage.await_args.kwargs["learner_class"], runner.SelectionRewardPlayer)
            self.assertEqual(stage.await_args.kwargs["learner_kwargs"], {
                "reward_log_path": str(output.with_suffix(".rewards.jsonl")),
                "selection_log_path": str(output.with_suffix(".selection.jsonl"))})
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
            self.assertEqual(manifest["trainer"], "train_selection_reward")
            self.assertEqual(manifest["opponent"], "maxdamage")
            self.assertEqual(manifest["initial_sha256"], hashlib.sha256(b"starting-model").hexdigest())
            self.assertEqual(manifest["output_sha256"], hashlib.sha256(b"trained").hexdigest())
            self.assertEqual(manifest["reward"], runner.REWARD_CONFIG)
            self.assertEqual(manifest["selection_reward_config"], runner.SELECTION_REWARD_CONFIG)
            self.assertEqual(manifest["selection_log"], str(output.with_suffix(".selection.jsonl").resolve()))
            self.assertFalse(manifest["opponent_block_fake_out"])
            self.assertIn("mirrors included", manifest["sampling"])
            self.assertEqual(len(manifest["teams"]), 5)

    async def test_explicit_cli_settings_reach_shared_training_stage(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
            source.write_bytes(b"base")
            _, _, stage, _ = self.mocks(stack)
            await runner.main(load_model=str(source), save_model=str(output),
                              battles=20000, parallel_battles=5, checkpoint_every=0, seed=99)
            cfg = stage.await_args.args[1]
            self.assertEqual((cfg.parallel_battles, cfg.checkpoint_every, cfg.seed), (5, 0, 99))
            self.assertEqual(stage.await_args.args[5], 20000)

    async def test_failure_preserves_saved_update_and_records_incomplete_manifest(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
            source.write_bytes(b"base")

            async def fail_after_saved_update(*args, **kwargs):
                self.assertFalse(json.loads(output.with_suffix(".run.json").read_text())["completed"])
                output.write_bytes(b"last-successful-update")
                raise RuntimeError("simulated websocket failure")

            agent, _, _, _ = self.mocks(stack, AsyncMock(side_effect=fail_after_saved_update))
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

    async def test_cancellation_does_not_claim_completion_or_save_partial_policy(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
            source.write_bytes(b"base")
            agent, _, _, _ = self.mocks(stack, AsyncMock(side_effect=asyncio.CancelledError()))
            with self.assertRaises(asyncio.CancelledError):
                await runner.main(load_model=str(source), save_model=str(output))
            manifest = json.loads(output.with_suffix(".run.json").read_text())
            self.assertFalse(manifest["completed"])
            self.assertNotIn("completed_battles", manifest)
            self.assertEqual(manifest["error_type"], "CancelledError")
            self.assertIsNone(manifest["output_sha256"])
            self.assertEqual(source.read_bytes(), b"base")
            self.assertFalse(output.exists())
            agent.save.assert_not_called()

    async def test_invalid_counts_paths_and_existing_artifacts_never_create_agent(self):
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
            for suffix in (".pt", ".run.json", ".rewards.jsonl", ".selection.jsonl"):
                path = output.with_suffix(suffix)
                path.write_bytes(b"keep")
                with self.subTest(path=path), self.assertRaises(FileExistsError):
                    await runner.main(load_model=str(source), save_model=str(output))
                self.assertEqual(path.read_bytes(), b"keep")
                path.unlink()
            checkpoint = output.with_name("result_01000.pt")
            checkpoint.write_bytes(b"existing-checkpoint")
            with self.assertRaises(FileExistsError):
                await runner.main(load_model=str(source), save_model=str(output))
            self.assertEqual(checkpoint.read_bytes(), b"existing-checkpoint")
            factory.assert_not_called()

    async def test_source_companion_path_and_numbered_checkpoint_cannot_be_overwritten(self):
        with TemporaryDirectory() as directory, patch.object(runner, "PPOAgent") as factory:
            source = Path(directory) / "start.pt"
            source.write_bytes(b"base")
            for suffix in (".run.json", ".rewards.jsonl", ".selection.jsonl"):
                with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                    await runner.main(load_model=str(source), save_model=str(source.with_suffix(suffix)))
            # The output name differs, but a generated checkpoint would replace the source.
            checkpoint_source = Path(directory) / "branch_01000.pt"
            checkpoint_source.write_bytes(b"starting-checkpoint")
            with self.assertRaises(ValueError):
                await runner.main(load_model=str(checkpoint_source),
                                  save_model=str(Path(directory) / "branch.pt"))
            self.assertEqual(checkpoint_source.read_bytes(), b"starting-checkpoint")
            factory.assert_not_called()

    async def test_hardlink_alias_is_rejected_before_agent_creation(self):
        with TemporaryDirectory() as directory, patch.object(runner, "PPOAgent") as factory:
            source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
            source.write_bytes(b"base")
            try:
                os.link(source, output)
            except OSError as exc:
                self.skipTest(f"Hard links unavailable: {exc}")
            with self.assertRaises(ValueError):
                await runner.main(load_model=str(source), save_model=str(output))
            self.assertEqual(source.read_bytes(), b"base")
            factory.assert_not_called()

    async def test_symlink_alias_and_broken_output_symlink_are_rejected(self):
        with TemporaryDirectory() as directory, patch.object(runner, "PPOAgent") as factory:
            source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
            source.write_bytes(b"base")
            try:
                output.symlink_to(source)
            except OSError as exc:
                self.skipTest(f"Symbolic links unavailable: {exc}")
            with self.assertRaises(ValueError):
                await runner.main(load_model=str(source), save_model=str(output))
            output.unlink()
            output.symlink_to(Path(directory) / "missing.pt")
            with self.assertRaises(FileExistsError):
                await runner.main(load_model=str(source), save_model=str(output))
            self.assertEqual(source.read_bytes(), b"base")
            factory.assert_not_called()


class SelectionRewardCliTests(unittest.TestCase):
    def test_defaults_and_battle_count_alias(self):
        parser = runner.build_parser()
        args = parser.parse_args([])
        self.assertEqual((args.battles, args.parallel_battles, args.checkpoint_every), (5000, 20, 1000))
        self.assertEqual(args.load_model, "models/turn_reward_25000.pt")
        self.assertEqual(args.save_model, "models/selection_reward.pt")
        self.assertEqual(parser.parse_args(["--battles-per-opponent", "25"]).battles, 25)

    def test_runner_never_routes_to_nochange(self):
        source = Path(runner.__file__).read_text(encoding="utf-8")
        self.assertNotIn("train_nochange", source)
        self.assertNotIn("maxdamage_nochange", source)


if __name__ == "__main__":
    unittest.main()
