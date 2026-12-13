import contextlib
import io
import json
import tempfile
from collections import Counter
import unittest
from functools import partial
from itertools import combinations
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from config import EVAL_FORMAT, PPOConfig, TEAM_PATH
from evaluate import PPODoublesPlayer, evaluate_against, main, format_summary
from max_damage_player import MaxDamageDoublesPlayer
from team_loader import load_team


class EvaluationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.error_log = Path(directory.name) / 'training_errors.jsonl'
        self.model = Path(directory.name) / 'frozen.pt'
        self.model.write_bytes(b'frozen checkpoint')
        log = str(self.error_log)
        output = contextlib.redirect_stdout(io.StringIO())
        output.__enter__()
        self.addCleanup(output.__exit__, None, None, None)
        replacement = patch('evaluate.new_error_log_path', return_value=log)
        replacement.start()
        self.addCleanup(replacement.stop)

    def pair(self):
        return tuple((f'team{i}', load_team(TEAM_PATH.with_name(f'team{i}.txt'))) for i in (1, 2))

    async def test_default_schedule_has_3000_battles_and_two_modes(self):
        with patch('evaluate.DeterministicPPOAgent') as agent, patch('evaluate.evaluate_against', new_callable=AsyncMock, return_value=[]) as play:
            await main(model=self.model)
        calls = play.await_args_list
        self.assertEqual(len(calls), 30)
        self.assertEqual(sum(c.args[3] for c in calls), 3000)
        teams = [f'team{i}' for i in range(1, 6)]
        expected = list(combinations(teams, 2)) + [(team, team) for team in teams]
        for index, mode in enumerate(('maxdamage', 'selfplay')):
            group = calls[index*15:(index+1)*15]
            self.assertEqual([c.args[2] for c in group], [mode]*15)
            self.assertEqual([tuple(name for name, team in c.args[4]) for c in group], expected)
            for call in group:
                self.assertEqual(call.args[3], 100)
                self.assertIs(call.args[0], agent.return_value)
                for name, team in call.args[4]:
                    self.assertEqual(team, load_team(TEAM_PATH.with_name(f'{name}.txt')))
        self.assertIs(calls[0].args[1], MaxDamageDoublesPlayer)
        self.assertIs(calls[15].args[1].keywords['ppo_agent'], agent.return_value)
        self.assertFalse(calls[15].args[1].keywords['training'])
        agent.return_value.update.assert_not_called()
        agent.return_value.save.assert_not_called()

    async def test_default_report_has_2000_non_mirror_and_1000_mirror_results(self):
        async def completed_games(agent, opponent_type, mode, count, pair, cfg):
            return [dict(opponent=mode,
                         player1_team=pair[index % 2][0],
                         player2_team=pair[1 - index % 2][0],
                         result="win" if index % 2 == 0 else "loss")
                    for index in range(count)]

        with patch('evaluate.DeterministicPPOAgent'), patch(
                'evaluate.evaluate_against', new_callable=AsyncMock,
                side_effect=completed_games):
            await main(model=self.model)
        report = json.loads((self.error_log.with_suffix('') / 'results.json').read_text(encoding='utf-8'))
        self.assertTrue(report['include_mirrors'])
        self.assertEqual(report['battles_per_pair'], 100)
        self.assertEqual(report['non_mirror_pairs'], 10)
        self.assertEqual(report['mirror_pairs'], 5)
        rows = report['results']
        self.assertEqual(len(rows), 3000)
        counts = Counter((r['opponent'], r['player1_team'], r['player2_team']) for r in rows)
        for mode in ('maxdamage', 'selfplay'):
            for i in range(1, 6):
                for j in range(1, 6):
                    self.assertEqual(counts[mode, f'team{i}', f'team{j}'], 100 if i == j else 50)
        self.assertEqual(sum(r['player1_team'] == r['player2_team'] for r in rows), 1000)
        summary = format_summary(rows, [f'team{i}' for i in range(1, 6)], ['maxdamage', 'selfplay'])
        self.assertIn('Non-mirror', summary)
        self.assertIn('Mirror', summary)
        self.assertIn('50.0% (500/1000)', summary)
        self.assertIn('50.0% (250/500)', summary)
        self.assertIn('50.0% (750/1500)', summary)
        self.assertIn('50.0% (50/100)', summary)

    async def test_mirrors_can_be_disabled_for_previous_2000_battle_schedule(self):
        with patch('evaluate.DeterministicPPOAgent'), patch(
                'evaluate.evaluate_against', new_callable=AsyncMock, return_value=[]) as play:
            await main(model=self.model, include_mirrors=False)
        calls = play.await_args_list
        self.assertEqual(len(calls), 20)
        self.assertEqual(sum(c.args[3] for c in calls), 2000)
        expected = list(combinations([f'team{i}' for i in range(1, 6)], 2))
        for index, mode in enumerate(('maxdamage', 'selfplay')):
            self.assertEqual([tuple(name for name, _ in c.args[4])
                              for c in calls[index * 10:(index + 1) * 10]], expected)
        report = json.loads((self.error_log.with_suffix('') / 'results.json').read_text(encoding='utf-8'))
        self.assertFalse(report['include_mirrors'])
        self.assertEqual(report['mirror_pairs'], 0)
        self.assertEqual(report['non_mirror_pairs'], 10)

    async def test_mirror_runner_plays_exactly_100_games_with_same_team_log_paths(self):
        for mode in ('maxdamage', 'selfplay'):
            with self.subTest(mode=mode):
                ppo, opponent = Mock(), Mock()
                ppo.n_finished_battles = ppo.n_won_battles = ppo.n_lost_battles = 0
                team = self.pair()[0]
                pair = (team, team)
                log_dirs = []
                async def play(player, other, cfg, *, battle_format):
                    self.assertEqual(player.update_team.call_args.args[0], team[1])
                    self.assertEqual(other.update_team.call_args.args[0], team[1])
                    log_dirs.append(player.action_log_dir)
                    ppo.n_finished_battles += 1
                    if ppo.n_finished_battles % 2:
                        ppo.n_won_battles += 1
                    else:
                        ppo.n_lost_battles += 1
                cfg = PPOConfig(error_log_path=str(self.error_log))
                with patch('evaluate.PPODoublesPlayer', return_value=ppo), patch(
                        'evaluate.run_training_battle', side_effect=play) as run, patch(
                        'evaluate.stop_players', new_callable=AsyncMock) as stop:
                    rows = await evaluate_against(Mock(), Mock(return_value=opponent), mode, 100, pair, cfg)
                self.assertEqual(run.await_count, 100)
                self.assertEqual(len(rows), 100)
                self.assertEqual(Counter(r['result'] for r in rows), {'win': 50, 'loss': 50})
                self.assertTrue(all(r['player1_team'] == r['player2_team'] == 'team1' for r in rows))
                self.assertTrue(all(r['is_mirror'] for r in rows))
                expected_dir = self.error_log.with_suffix('') / mode / 'team1_vs_team1' / 'p1_team1_vs_p2_team1'
                self.assertEqual(log_dirs, [expected_dir] * 100)
                stop.assert_awaited_once_with(ppo, opponent)

    async def test_alternate_teams_and_logs_without_changing_player1_agent(self):
        agent, ppo, opponent = Mock(), Mock(), Mock()
        ppo.n_finished_battles = ppo.n_won_battles = ppo.n_lost_battles = 0
        pair = self.pair()
        assignments = []
        async def play(player, other, cfg, *, battle_format):
            self.assertIs(player, ppo)
            self.assertIs(other, opponent)
            self.assertEqual(battle_format, EVAL_FORMAT)
            assignments.append((player.update_team.call_args.args[0], other.update_team.call_args.args[0], player.action_log_dir.name))
            ppo.n_finished_battles += 1
        with patch('evaluate.PPODoublesPlayer', return_value=ppo) as factory, patch('evaluate.run_training_battle', side_effect=play) as run, patch('evaluate.stop_players', new_callable=AsyncMock) as stop:
            other_factory = Mock(return_value=opponent)
            results = await evaluate_against(agent, other_factory, 'random', 10, pair, PPOConfig())
        self.assertEqual(run.await_count, 10)
        self.assertEqual([r['player1_team'] for r in results], ['team1', 'team2'] * 5)
        self.assertTrue(all(r['result'] == 'draw' for r in results))
        self.assertTrue(all(not r['is_mirror'] for r in results))
        self.assertEqual(assignments, [(pair[0][1], pair[1][1], 'p1_team1_vs_p2_team2'), (pair[1][1], pair[0][1], 'p1_team2_vs_p2_team1')]*5)
        self.assertIs(factory.call_args.kwargs['ppo_agent'], agent)
        self.assertFalse(factory.call_args.kwargs['training'])
        self.assertEqual(other_factory.call_args.kwargs['team'], pair[1][1])
        stop.assert_awaited_once_with(ppo, opponent)
        agent.update.assert_not_called()
        agent.save.assert_not_called()

    async def test_selfplay_uses_same_frozen_agent_for_both_players(self):
        agent, ppo, opponent = Mock(), Mock(), Mock()
        ppo.n_finished_battles = ppo.n_won_battles = ppo.n_lost_battles = 0
        async def play(*args, **kwargs):
            ppo.n_finished_battles += 1
        with patch('evaluate.PPODoublesPlayer', side_effect=[ppo, opponent]) as factory, patch('evaluate.run_training_battle', side_effect=play), patch('evaluate.stop_players', new_callable=AsyncMock):
            await evaluate_against(agent, partial(factory, ppo_agent=agent, training=False), 'selfplay', 2, self.pair(), PPOConfig())
        for call in factory.call_args_list:
            self.assertIs(call.kwargs['ppo_agent'], agent)
            self.assertFalse(call.kwargs['training'])

    async def test_battle_protocol_is_saved_as_text(self):
        player = object.__new__(PPODoublesPlayer)
        messages = [['>battle-test-1'], ['', 'turn', '1'], ['', 'move', 'p1a: Pikachu', 'Thunderbolt', 'p2a: Eevee'], ['', 'request', 'private state'], ['', 'win', 'PPO']]
        with tempfile.TemporaryDirectory() as directory:
            player.action_log_dir = Path(directory) / 'random' / 'team1_vs_team2'
            with patch('evaluate.BasePPODoublesPlayer._handle_battle_message', new_callable=AsyncMock) as handle:
                await player._handle_battle_message(messages)
            handle.assert_awaited_once_with(messages)
            content = (player.action_log_dir / 'battle-test-1.txt').read_text(encoding='utf-8')
            self.assertIn('|move|p1a: Pikachu|Thunderbolt|p2a: Eevee', content)
            self.assertIn('|win|PPO', content)
            self.assertNotIn('private state', content)

    async def test_failure_closes_both_players(self):
        ppo, opponent = Mock(), Mock()
        with patch('evaluate.PPODoublesPlayer', return_value=ppo), patch('evaluate.run_training_battle', side_effect=RuntimeError('test failure')), patch('evaluate.stop_players', new_callable=AsyncMock) as stop:
            with self.assertRaisesRegex(RuntimeError, 'test failure'):
                await evaluate_against(Mock(), Mock(return_value=opponent), 'random', 1, self.pair(), PPOConfig())
        stop.assert_awaited_once_with(ppo, opponent)

    async def test_battle_count_override_and_validation(self):
        with patch('evaluate.DeterministicPPOAgent'), patch('evaluate.Path.write_text'), patch('evaluate.evaluate_against', new_callable=AsyncMock, return_value=[]) as play:
            await main(n_eval=2, model=self.model)
        self.assertTrue(all(c.args[3] == 2 for c in play.await_args_list))
        with self.assertRaises(ValueError):
            await main(n_eval=0)

    def test_summary_counts_draws_and_uses_weighted_totals(self):
        results = [dict(opponent='random', player1_team='team1', player2_team='team2', result=r)
                   for r in ('win', 'loss', 'draw')]
        results.append(dict(opponent='random', player1_team='team2', player2_team='team1', result='win'))
        summary = format_summary(results, ['team1', 'team2'], ['random', 'maxdamage', 'selfplay'])
        self.assertIn('33.3% (1/3)', summary)
        self.assertIn('100.0% (1/1)', summary)
        self.assertIn('50.0% (2/4)', summary)
        self.assertIn('Draws', summary)
        self.assertIn('--', summary)

    async def test_completed_battle_results_track_wins_losses_and_team_assignment(self):
        ppo, opponent = Mock(), Mock()
        ppo.n_finished_battles = ppo.n_won_battles = ppo.n_lost_battles = 0
        async def play(*args, **kwargs):
            ppo.n_finished_battles += 1
            if ppo.n_finished_battles == 1:
                ppo.n_won_battles += 1
            elif ppo.n_finished_battles == 2:
                ppo.n_lost_battles += 1
        with patch('evaluate.PPODoublesPlayer', return_value=ppo), patch('evaluate.run_training_battle', side_effect=play), patch('evaluate.stop_players', new_callable=AsyncMock):
            results = await evaluate_against(Mock(), Mock(return_value=opponent), 'random', 3, self.pair(), PPOConfig())
        self.assertEqual([r['result'] for r in results], ['win', 'loss', 'draw'])
        self.assertEqual([r['player1_team'] for r in results], ['team1', 'team2', 'team1'])


if __name__ == '__main__':
    unittest.main()
