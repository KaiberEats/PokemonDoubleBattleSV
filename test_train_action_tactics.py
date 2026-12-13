"""Verify tactical branch provenance, strength routing, and source safety."""

import asyncio
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

import action_tactics
import train_action_tactics as runner
import train_selection_reward as shared


class ActionTacticsRunnerTests(unittest.IsolatedAsyncioTestCase):
    def mocks(self, stack, stage=None):
        agent = Mock()
        agent.save.side_effect = lambda path: Path(path).write_bytes(b"trained")
        factory = stack.enter_context(patch.object(shared, "PPOAgent", return_value=agent))
        stack.enter_context(patch.object(shared, "load_teams", return_value={
            f"team{i}": f"fixed{i}" for i in range(1, 6)}))
        load = stack.enter_context(patch.object(shared, "load_existing_model", return_value=True))
        stage = stage or AsyncMock()
        stack.enter_context(patch.object(shared, "train_stage", stage))
        return agent, load, stage, factory

    async def test_latest_model_forks_to_original_max_with_all_rewards_and_tactic_metadata(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            previous = Path.cwd()
            stack.callback(os.chdir, previous)
            os.chdir(directory)
            source = Path(runner.DEFAULT_LOAD_MODEL)
            source.parent.mkdir()
            source.write_bytes(b"base-55000")
            originals = [source.with_suffix(suffix) for suffix in
                         (".run.json", ".rewards.jsonl", ".selection.jsonl")]
            for path in originals:
                path.write_bytes(b"original-record")
            agent, load, stage, _ = self.mocks(stack)
            await runner.main()
            output = Path(runner.DEFAULT_SAVE_MODEL)
            self.assertEqual(source.read_bytes(), b"base-55000")
            self.assertTrue(all(path.read_bytes() == b"original-record" for path in originals))
            self.assertEqual(output.read_bytes(), b"trained")
            stage.assert_awaited_once()
            self.assertEqual(stage.await_args.args[3], "maxdamage")
            self.assertEqual(stage.await_args.args[5], 5000)
            self.assertIs(stage.await_args.kwargs["learner_class"], shared.SelectionRewardPlayer)
            self.assertNotIn("team_schedule", stage.await_args.kwargs)
            self.assertEqual(stage.await_args.kwargs["learner_kwargs"], {
                "reward_log_path": str(output.with_suffix(".rewards.jsonl")),
                "selection_log_path": str(output.with_suffix(".selection.jsonl"))})
            cfg = stage.await_args.args[1]
            self.assertEqual((cfg.parallel_battles, cfg.update_every_episodes,
                              cfg.checkpoint_every, cfg.seed), (20, 50, 1000, 42))
            self.assertEqual(cfg.action_tactics_strength, 1.)
            self.assertFalse(cfg.block_fake_out)
            self.assertEqual(load.call_args.args[1].model_path, str(source))
            self.assertEqual(load.call_args.args[1].action_tactics_strength, 1.)
            agent.save.assert_called_once_with(str(output))
            manifest = json.loads(output.with_suffix(".run.json").read_text())
            self.assertEqual(manifest["trainer"], "train_action_tactics")
            self.assertEqual(manifest["opponent"], "maxdamage")
            self.assertTrue(manifest["completed"])
            self.assertEqual(manifest["completed_battles"], 5000)
            self.assertEqual(manifest["initial_sha256"], hashlib.sha256(b"base-55000").hexdigest())
            self.assertEqual(manifest["output_sha256"], hashlib.sha256(b"trained").hexdigest())
            self.assertEqual(manifest["reward"], shared.REWARD_CONFIG)
            self.assertEqual(manifest["selection_reward_config"], shared.SELECTION_REWARD_CONFIG)
            self.assertEqual(manifest["action_tactics_strength"], 1.)
            self.assertEqual(manifest["observation_schema"], "strategy_updates_v1")
            self.assertEqual(manifest["action_tactics_version"], action_tactics.FEATURE_VERSION)
            tactics = manifest["action_tactics"]
            self.assertEqual(tactics["feature_version"], action_tactics.FEATURE_VERSION)
            self.assertEqual(tactics["feature_dim"], action_tactics.FEATURE_DIM)
            self.assertEqual(tactics["observation_dim"], action_tactics.ACTION_TACTICS_DIM)
            self.assertEqual(tactics["feature_names"], list(action_tactics.FEATURE_NAMES))
            self.assertEqual(tactics["prior_weights"], list(action_tactics.PRIOR_WEIGHTS))
            self.assertEqual(tactics["max_prior_abs"], action_tactics.MAX_PRIOR_ABS)
            self.assertFalse(manifest["block_fake_out"])
            self.assertFalse(manifest["opponent_block_fake_out"])
            self.assertIn("mirrors included", manifest["sampling"])

    async def test_zero_strength_is_a_supported_explicit_baseline(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            source, output = Path(directory) / "start.pt", Path(directory) / "baseline.pt"
            source.write_bytes(b"base")
            _, _, stage, _ = self.mocks(stack)
            await runner.main(load_model=str(source), save_model=str(output),
                              battles=20000, parallel_battles=5, checkpoint_every=0, seed=99,
                              action_tactics_strength=0)
            cfg = stage.await_args.args[1]
            self.assertEqual(cfg.action_tactics_strength, 0.)
            self.assertEqual((cfg.parallel_battles, cfg.checkpoint_every, cfg.seed), (5, 0, 99))
            self.assertEqual(stage.await_args.args[5], 20000)
            manifest = json.loads(output.with_suffix(".run.json").read_text())
            self.assertEqual(manifest["action_tactics_strength"], 0.)
            self.assertEqual(manifest["action_tactics"]["strength"], 0.)
            self.assertEqual(source.read_bytes(), b"base")

    async def test_invalid_strength_rejected_before_agent_or_output(self):
        with TemporaryDirectory() as directory, patch.object(shared, "PPOAgent") as factory:
            source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
            source.write_bytes(b"base")
            for strength in (-1., float("nan"), float("inf"), float("-inf"), True, "1", None):
                with self.subTest(strength=strength), self.assertRaisesRegex(ValueError, "finite nonnegative"):
                    await runner.main(load_model=str(source), save_model=str(output),
                                      action_tactics_strength=strength)
            factory.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()), [source])

    async def test_preflight_rejects_output_records_source_and_checkpoint_collision(self):
        with TemporaryDirectory() as directory, patch.object(shared, "PPOAgent") as factory:
            source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
            source.write_bytes(b"base")
            with self.assertRaises(ValueError):
                await runner.main(load_model=str(source), save_model=str(source))
            for suffix in (".run.json", ".rewards.jsonl", ".selection.jsonl"):
                with self.subTest(source_companion=suffix), self.assertRaises(ValueError):
                    await runner.main(load_model=str(source), save_model=str(source.with_suffix(suffix)))
            for path in (output, output.with_suffix(".run.json"),
                         output.with_suffix(".rewards.jsonl"), output.with_suffix(".selection.jsonl"),
                         output.with_name("result_01000.pt")):
                path.write_bytes(b"keep")
                with self.subTest(existing=path), self.assertRaises(FileExistsError):
                    await runner.main(load_model=str(source), save_model=str(output))
                self.assertEqual(path.read_bytes(), b"keep")
                path.unlink()
            checkpoint_source = Path(directory) / "branch_01000.pt"
            checkpoint_source.write_bytes(b"source-checkpoint")
            with self.assertRaises(ValueError):
                await runner.main(load_model=str(checkpoint_source),
                                  save_model=str(Path(directory) / "branch.pt"))
            self.assertEqual(checkpoint_source.read_bytes(), b"source-checkpoint")
            factory.assert_not_called()

    async def test_failure_and_cancel_record_incomplete_without_mutating_source(self):
        for error in (RuntimeError("simulated failure"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                with TemporaryDirectory() as directory, ExitStack() as stack:
                    source, output = Path(directory) / "start.pt", Path(directory) / "result.pt"
                    source.write_bytes(b"base")
                    agent, _, _, _ = self.mocks(stack, AsyncMock(side_effect=error))
                    with self.assertRaises(type(error)):
                        await runner.main(load_model=str(source), save_model=str(output))
                    manifest = json.loads(output.with_suffix(".run.json").read_text())
                    self.assertFalse(manifest["completed"])
                    self.assertNotIn("completed_battles", manifest)
                    self.assertEqual(manifest["trainer"], "train_action_tactics")
                    self.assertEqual(manifest["error_type"], type(error).__name__)
                    self.assertIsNone(manifest["output_sha256"])
                    self.assertEqual(source.read_bytes(), b"base")
                    agent.save.assert_not_called()

    async def test_wrapper_forwards_nondefault_settings_and_trainer_name(self):
        with patch.object(shared, "main", new_callable=AsyncMock) as delegated:
            await runner.main(parallel_battles=3, battles=75, load_model="start.pt",
                              save_model="branch.pt", checkpoint_every=25, seed=7,
                              action_tactics_strength=.25)
            delegated.assert_awaited_once_with(
                parallel_battles=3, battles=75, load_model="start.pt", save_model="branch.pt",
                checkpoint_every=25, seed=7, action_tactics_strength=.25,
                trainer_name="train_action_tactics")


class ActionTacticsCliTests(unittest.TestCase):
    def test_defaults_and_zero_strength_cli(self):
        args = runner.build_parser().parse_args([])
        self.assertEqual(args.load_model, "models/selection_reward_55000.pt")
        self.assertEqual(args.save_model, "models/action_tactics.pt")
        self.assertEqual((args.battles, args.parallel_battles, args.checkpoint_every), (5000, 20, 1000))
        self.assertEqual(args.action_tactics_strength, 1.)
        args = runner.build_parser().parse_args(["--tactics-strength", "0", "--battles", "20"])
        self.assertEqual((args.action_tactics_strength, args.battles), (0., 20))
        self.assertEqual(shared.build_parser().parse_args([]).action_tactics_strength, 1.)
        self.assertEqual(shared.build_parser().parse_args(["--tactics-strength", ".5"]).action_tactics_strength, .5)

    def test_no_nochange_dependency_or_extra_hard_bans(self):
        source = Path(runner.__file__).read_text(encoding="utf-8")
        self.assertNotIn("maxdamage_nochange", source)
        self.assertNotIn("train_nochange", source)


if __name__ == "__main__":
    unittest.main()
