import contextlib
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock, Mock, patch

from config import EVAL_FORMAT, PPOConfig, TEAM_PATH
import evaluate_nochange
from maxdamage_nochange import MaxDamageNoChangeDoublesPlayer
from team_loader import load_team


class NoChangeEvaluationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.error_log = self.directory / "evaluation_errors_test.jsonl"
        replacement = patch("evaluate_nochange.new_error_log_path", return_value=str(self.error_log))
        replacement.start()
        self.addCleanup(replacement.stop)
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)

    async def test_default_evaluates_latest_model_only_against_nochange_for_1000_games(self):
        checkpoint = b"frozen latest model"
        with patch("evaluate_nochange.DeterministicPPOAgent") as agent, \
                patch("evaluate_nochange.evaluate_against", new_callable=AsyncMock, return_value=[]) as play, \
                patch.object(Path, "read_bytes", autospec=True, return_value=checkpoint) as read_model:
            await evaluate_nochange.main()

        calls = play.await_args_list
        self.assertEqual(len(calls), 10)
        expected_pairs = list(combinations([f"team{i}" for i in range(1, 6)], 2))
        self.assertEqual([tuple(name for name, _ in c.args[4]) for c in calls], expected_pairs)
        self.assertEqual(sum(c.args[3] for c in calls), 1000)
        for call in calls:
            self.assertIs(call.args[0], agent.return_value)
            self.assertIs(call.args[1], MaxDamageNoChangeDoublesPlayer)
            self.assertEqual(call.args[2], "maxdamage_nochange")
            self.assertEqual(call.args[3], 100)
            for name, team in call.args[4]:
                self.assertEqual(team, load_team(TEAM_PATH.with_name(f"{name}.txt")))
        cfg = agent.call_args.args[0]
        expected_model = TEAM_PATH.parent / "models" / "turn_reward_25000.pt"
        self.assertEqual(cfg.model_path, str(expected_model))
        agent.return_value.load.assert_called_once_with(str(expected_model))
        agent.return_value.net.eval.assert_called_once_with()
        agent.return_value.update.assert_not_called()
        agent.return_value.save.assert_not_called()
        read_model.assert_called_once_with(expected_model)
        report = json.loads((self.error_log.with_suffix("") / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(report["model"], str(expected_model.resolve()))
        self.assertEqual(report["model_sha256"], hashlib.sha256(checkpoint).hexdigest())
        self.assertEqual(report["seed"], 42)
        self.assertFalse(report["block_fake_out"])
        self.assertFalse(report["opponent_block_fake_out"])

    async def test_overrides_and_result_metadata_are_preserved(self):
        model = self.directory / "custom.pt"
        model.write_bytes(b"custom checkpoint")

        async def completed_game(agent, opponent_type, mode, count, pair, cfg):
            self.assertEqual(cfg.seed, 81)
            self.assertTrue(cfg.block_fake_out)
            return [dict(opponent=mode, player1_team=pair[0][0],
                         player2_team=pair[1][0], result="win")]

        with patch("evaluate_nochange.DeterministicPPOAgent") as agent, \
                patch("evaluate_nochange.evaluate_against", new_callable=AsyncMock,
                      side_effect=completed_game) as play:
            await evaluate_nochange.main(2, model=model, block_fake_out=True, seed=81)

        self.assertTrue(all(c.args[3] == 2 for c in play.await_args_list))
        agent.return_value.load.assert_called_once_with(str(model))
        report = json.loads((self.error_log.with_suffix("") / "results.json").read_text(encoding="utf-8"))
        self.assertEqual(report["model"], str(model.resolve()))
        self.assertEqual(report["model_sha256"], hashlib.sha256(model.read_bytes()).hexdigest())
        self.assertEqual(report["seed"], 81)
        self.assertTrue(report["block_fake_out"])
        self.assertEqual(len(report["results"]), 10)
        self.assertEqual({r["opponent"] for r in report["results"]}, {"maxdamage_nochange"})

    async def test_shared_battle_runner_alternates_teams_and_keeps_public_action_logs(self):
        agent, ppo, opponent = Mock(), Mock(), Mock()
        ppo.n_finished_battles = ppo.n_won_battles = ppo.n_lost_battles = 0
        pair = tuple((f"team{i}", load_team(TEAM_PATH.with_name(f"team{i}.txt"))) for i in (1, 2))
        assignments = []

        async def play(player, other, cfg, *, battle_format):
            self.assertIs(player, ppo)
            self.assertIs(other, opponent)
            self.assertEqual(battle_format, EVAL_FORMAT)
            assignments.append((player.update_team.call_args.args[0],
                                other.update_team.call_args.args[0], player.action_log_dir.name))
            ppo.n_finished_battles += 1
            ppo.n_won_battles += 1

        cfg = PPOConfig(error_log_path=str(self.error_log))
        with patch("evaluate.PPODoublesPlayer", return_value=ppo) as factory, \
                patch("evaluate.run_training_battle", side_effect=play), \
                patch("evaluate.stop_players", new_callable=AsyncMock) as stop:
            other_factory = Mock(return_value=opponent)
            results = await evaluate_nochange.evaluate_against(
                agent, other_factory, "maxdamage_nochange", 4, pair, cfg
            )
        self.assertEqual(assignments, [
            (pair[0][1], pair[1][1], "p1_team1_vs_p2_team2"),
            (pair[1][1], pair[0][1], "p1_team2_vs_p2_team1"),
        ] * 2)
        self.assertEqual([r["player1_team"] for r in results], ["team1", "team2"] * 2)
        self.assertEqual({r["opponent"] for r in results}, {"maxdamage_nochange"})
        self.assertFalse(factory.call_args.kwargs["training"])
        self.assertIn("maxdamage_nochange", str(factory.call_args.kwargs["action_log_dir"]))
        stop.assert_awaited_once_with(ppo, opponent)
        agent.update.assert_not_called()
        agent.save.assert_not_called()

    async def test_nonpositive_count_fails_before_loading_model(self):
        with patch("evaluate_nochange.DeterministicPPOAgent") as factory:
            for count in (0, -1):
                with self.assertRaisesRegex(ValueError, "n_eval must be positive"):
                    await evaluate_nochange.main(count)
        factory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
