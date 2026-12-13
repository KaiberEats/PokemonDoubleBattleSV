import json
import tempfile
import unittest
from pathlib import Path
from threading import RLock
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np

from players import PPODoublesPlayer
from ppo import RolloutBuffer
from selection_reward import (
    SELECTION_REWARD_CONFIG, SelectionRewardPlayer, score_selection_snapshot,
    validate_selection_coefficients,
)


def preview(names=None):
    names = names or ["a", "b", "c", "d", "e", "f"]
    return NS(battle_tag="selection-test", player_role="p1", turn=1,
              team={str(i): NS(species=name) for i, name in enumerate(names)},
              teampreview=True, teampreview_opponent_team=[], opponent_team={},
              finished=False, won=False, lost=False)


def forecast(names=None, opponents=None):
    names = names or ["a", "b", "c", "d", "e", "f"]
    opponents = opponents or ["x", "y", "z"]
    n, m = len(names), len(opponents)
    attack = np.arange(n*m, dtype=float).reshape(n, m) / max(1, n*m)
    return dict(own_species=list(names), opponent_species=list(opponents),
                features=np.zeros((6, 120)), attack=attack,
                defense=attack[::-1].copy(),
                lead=np.arange(n*n, dtype=float).reshape(n, n) / max(1, n*n),
                synergy=np.eye(n)*0.0 + np.arange(n*n).reshape(n, n)/max(1,n*n))


def make_player(directory, training=True):
    p = object.__new__(SelectionRewardPlayer)
    p.training = training
    p.ppo_agent = Mock()
    p.ppo_agent.act.return_value = (0, -1., .2)
    p.buffer = RolloutBuffer()
    for attr in ("_last_obs", "_last_action", "_last_logprob", "_last_value",
                 "_last_action_mask", "_selection_decisions", "_turn_rewards",
                 "_reward_protocol", "_selection_rewards"):
        setattr(p, attr, {})
    p._turn_reward_lock = RLock()
    p.reward_log_path = Path(directory) / "turn.rewards.jsonl"
    p.selection_log_path = Path(directory) / "selection.rewards.jsonl"
    return p


class SnapshotTests(unittest.TestCase):
    def test_small_bounded_centered_bonus_and_readonly_arrays(self):
        snapshot = score_selection_snapshot(preview(), forecast=forecast())
        self.assertLessEqual(float(np.abs(snapshot.bonuses).max()), .05)
        self.assertAlmostEqual(float(snapshot.bonuses.mean()), 0.)
        self.assertEqual(len(snapshot.orders), 360)
        for array in (snapshot.components, snapshot.baseline, snapshot.bonuses):
            self.assertFalse(array.flags.writeable)
            with self.assertRaises(ValueError):
                array.flat[0] = 10

    def test_bench_order_cannot_change_score(self):
        snapshot = score_selection_snapshot(preview(), forecast=forecast())
        for i, choice in enumerate(snapshot.orders):
            swapped = choice[:2] + tuple(reversed(choice[2:]))
            j = snapshot.orders.index(swapped)
            np.testing.assert_array_equal(snapshot.components[i], snapshot.components[j])
            self.assertEqual(snapshot.bonuses[i], snapshot.bonuses[j])

    def test_species_tuple_scores_survive_own_team_permutation(self):
        original = forecast()
        first = score_selection_snapshot(preview(), forecast=original)
        order = [5, 1, 0, 3, 2, 4]
        names = [original["own_species"][i] for i in order]
        shuffled = dict(original, own_species=names,
                        attack=original["attack"][order],
                        defense=original["defense"][order],
                        lead=original["lead"][np.ix_(order, order)],
                        synergy=original["synergy"][np.ix_(order, order)])
        second = score_selection_snapshot(preview(names), forecast=shuffled)
        scores = {tuple(first.own_species[i] for i in choice): first.bonuses[j]
                  for j, choice in enumerate(first.orders)}
        for j, choice in enumerate(second.orders):
            self.assertAlmostEqual(second.bonuses[j],
                scores[tuple(second.own_species[i] for i in choice)], places=12)

    def test_zero_unknown_forecasts_pay_nothing(self):
        data = forecast()
        for key in ("attack", "defense", "lead", "synergy"):
            data[key] = np.zeros_like(data[key])
        self.assertFalse(score_selection_snapshot(preview(), forecast=data).bonuses.any())
        # No observed opponent also cannot generate unsupported lead/synergy credit.
        data["opponent_species"] = []
        data["attack"] = data["defense"] = np.zeros((6, 0))
        self.assertFalse(score_selection_snapshot(preview(), forecast=data).bonuses.any())

    def test_real_engine_forecast_and_padded_small_preview(self):
        from poke_env.environment import Move, Pokemon
        from selection_forecasts import describe_selection
        names = ["pelipper", "archaludon", "ironhands", "landorustherian", "chienpao", "urshifurapidstrike"]
        b = preview(names)
        for member, move_id in zip(b.team.values(), ["hurricane", "electroshot", "wildcharge", "stompingtantrum", "iciclecrash", "surgingstrikes"]):
            member.level = 50
            member.moves = {move_id: Move(move_id, gen=9)}
            member.ability = "drizzle" if member.species == "pelipper" else ""
            member.item = ""
        b.teampreview_opponent_team = [Pokemon(species=name, gen=9)
            for name in ["incineroar", "rillaboom", "primarina"]]
        result = describe_selection(b)
        self.assertEqual(result["attack"].shape, (6, 6))
        snapshot = score_selection_snapshot(b)
        self.assertEqual(snapshot.components.shape, (360, 4))
        self.assertTrue(np.isfinite(snapshot.bonuses).all())
        self.assertLessEqual(float(np.abs(snapshot.bonuses).max()), .05)
        self.assertGreater(float(snapshot.components[:, 0].max()), 0.)

    def test_role_inputs_are_frozen_and_do_not_change_reward_coefficients(self):
        data = forecast()
        before = score_selection_snapshot(preview(), forecast=data)
        data['role_features'] = np.arange(48, dtype=float).reshape(6, 8) / 48.
        after = score_selection_snapshot(preview(), forecast=data)
        np.testing.assert_array_equal(before.bonuses, after.bonuses)
        np.testing.assert_array_equal(before.components, after.components)
        chosen = after.score(0)
        indices = chosen['order']
        np.testing.assert_allclose(chosen['role_forecasts']['lead'],
                                   data['role_features'][list(indices[:2]), :4].mean(axis=0))
        np.testing.assert_allclose(chosen['role_forecasts']['bench'],
                                   data['role_features'][list(indices[2:]), 4:].mean(axis=0))
        data['role_features'][:] = 0
        self.assertTrue(after.role_features.any())
        self.assertFalse(after.role_features.flags.writeable)
        data['role_features'] = np.zeros((6, 7))
        with self.assertRaisesRegex(ValueError, 'role_features'):
            score_selection_snapshot(preview(), forecast=data)

    def test_explicit_coefficients_change_only_bonus_and_keep_default_parity(self):
        data = forecast()
        original = dict(SELECTION_REWARD_CONFIG)
        default = score_selection_snapshot(preview(), forecast=data)
        explicit_default = score_selection_snapshot(preview(), forecast=data,
            coefficients=validate_selection_coefficients())
        np.testing.assert_array_equal(default.bonuses, explicit_default.bonuses)
        weights = dict(attack_coverage=0., defense_response=0., lead=.05, synergy=0.)
        changed = score_selection_snapshot(preview(), forecast=data, coefficients=weights)
        np.testing.assert_array_equal(changed.components, default.components)
        np.testing.assert_allclose(changed.bonuses,
            (changed.components[:, 2]-changed.baseline[2])*.05)
        self.assertFalse(np.array_equal(changed.bonuses, default.bonuses))
        self.assertLessEqual(float(np.abs(changed.bonuses).max()),.05)
        weights['lead'] = 0.
        self.assertEqual(changed.coefficients,(0.,0.,.05,0.))
        self.assertEqual(SELECTION_REWARD_CONFIG, original)

    def test_invalid_coefficient_mappings_are_rejected(self):
        base = validate_selection_coefficients()
        for candidate in ([], {}, dict(base, extra=.001), {'lead':.01}):
            with self.subTest(candidate=candidate), self.assertRaisesRegex(ValueError,'exactly'):
                validate_selection_coefficients(candidate)
        for value in (True, '0.01', None, float('nan'), float('inf'), -.001):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError,'finite nonnegative'):
                validate_selection_coefficients(dict(base, lead=value))
        with self.assertRaisesRegex(ValueError,'sum'):
            score_selection_snapshot(preview(),forecast=forecast(),coefficients=dict.fromkeys(base,.05))

    def test_bad_action_and_matrix_fail_clearly(self):
        snapshot = score_selection_snapshot(preview(), forecast=forecast())
        for action in (-1, 360, True, .5, "0"):
            with self.assertRaisesRegex(ValueError, "Invalid team-selection"):
                snapshot.score(action)
        data = forecast()
        data["attack"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            score_selection_snapshot(preview(), forecast=data)


class SelectionPlayerTests(unittest.TestCase):
    def choose(self, p, b, data=None):
        data = forecast() if data is None else data
        with patch("selection_reward.score_selection_snapshot",
                   return_value=score_selection_snapshot(b, forecast=data)), \
             patch.object(PPODoublesPlayer, "_observation", return_value="preview"), \
             patch("turn_reward.TurnRewardPlayer._configure_own"):
            return p.teampreview(b)

    def finish(self, p, b, terminal):
        b.finished, b.won, b.lost = True, terminal > 0, terminal < 0
        p.finalize_battle(b)

    def test_turn_feedback_unchanged_selection_only_bonus_once(self):
        for terminal in (1., -1., 0.):
            with tempfile.TemporaryDirectory() as directory:
                p, b = make_player(directory), preview()
                self.choose(p, b)
                bonus = p._selection_rewards[b.battle_tag][1]["bonus"]
                for attr, value in (("_last_obs", "move"), ("_last_action", 42),
                                    ("_last_logprob", 0), ("_last_value", 0),
                                    ("_last_action_mask", [True])):
                    getattr(p, attr)[b.battle_tag] = value
                state = p._state(b)
                state.last_decision = (1, "normal")
                row = dict(turn=1, reward=.12, applied=False)
                state.pending[1] = row
                state.turns.append(row)
                self.finish(p, b, terminal)
                self.assertEqual(p.buffer.actions, [42, 0])
                self.assertAlmostEqual(p.buffer.rewards[0], terminal + .12)
                self.assertAlmostEqual(p.buffer.rewards[1], terminal + bonus)
                if terminal:
                    self.assertEqual(p.buffer.rewards[1] > 0, terminal > 0)
                p.finalize_battle(b)
                self.assertEqual(len(p.buffer), 2)
                lines = p.selection_log_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), 1)
                log = json.loads(lines[0])
                self.assertAlmostEqual(log["bonus"], bonus)
                self.assertAlmostEqual(log["selection_reward"], terminal + bonus)
                self.assertFalse(p._selection_rewards)
                self.assertFalse(p._selection_decisions)

    def test_completed_log_records_bench_role_and_actual_outcome(self):
        with tempfile.TemporaryDirectory() as directory:
            p, b, data = make_player(directory), preview(), forecast()
            data['role_features'] = np.full((6, 8), .25)
            self.choose(p, b, data)
            data['role_features'][:] = 0
            self.finish(p, b, -1.)
            row = json.loads(p.selection_log_path.read_text(encoding='utf8'))
            self.assertEqual(row['outcome'], 'loss')
            self.assertEqual(row['lead_species'], row['selected_species'][:2])
            self.assertEqual(row['bench_species'], row['selected_species'][2:])
            self.assertEqual(row['role_forecasts']['lead'], [.25]*4)
            self.assertEqual(row['role_forecasts']['bench'], [.25]*4)
            self.assertEqual(sum(row['reward_coefficients'].values()), .05)
            self.assertEqual(row['selection_forecast_version'], 'selection_entry_roles_v1')

    def test_explicit_player_coefficients_route_to_frozen_snapshot_and_log(self):
        with tempfile.TemporaryDirectory() as directory:
            p, b, data = make_player(directory), preview(), forecast()
            p.selection_coefficients = dict(attack_coverage=0., defense_response=0., lead=.05, synergy=0.)
            with patch('selection_forecasts.describe_selection',return_value=data), \
                 patch.object(PPODoublesPlayer,'_observation',return_value='preview'), \
                 patch('turn_reward.TurnRewardPlayer._configure_own'):
                p.teampreview(b)
            snapshot = p._selection_rewards[b.battle_tag][0]
            p.selection_coefficients['lead'] = 0.
            self.finish(p,b,1.)
            row = json.loads(p.selection_log_path.read_text(encoding='utf8'))
            self.assertEqual(row['reward_coefficients'],
                             dict(attack_coverage=0., defense_response=0., lead=.05, synergy=0.))
            self.assertEqual(snapshot.coefficients,(0.,0.,.05,0.))
            self.assertAlmostEqual(row['bonus'],row['centered']['lead']*.05)

    def test_constructor_copies_explicit_coefficients_before_base_initialization(self):
        coefficients = dict(attack_coverage=.01, defense_response=.01, lead=.01, synergy=.01)
        with patch('turn_reward.TurnRewardPlayer.__init__',return_value=None):
            p = SelectionRewardPlayer(selection_log_path='unused.selection.jsonl',
                                      selection_coefficients=coefficients)
        coefficients['lead'] = 0.
        self.assertEqual(p.selection_coefficients['lead'],.01)

    def test_snapshot_does_not_rescore_future_information(self):
        with tempfile.TemporaryDirectory() as directory:
            p, b, data = make_player(directory), preview(), forecast()
            self.choose(p, b, data)
            bonus = p._selection_rewards[b.battle_tag][1]["bonus"]
            for key in ("attack", "defense", "lead", "synergy"):
                data[key][:] = 1
            b.team = {"new": NS(species="revealed")}
            b.opponent_team = {"new": NS(species="revealed")}
            with patch("selection_reward.score_selection_snapshot",
                       side_effect=AssertionError("rescore after preview")):
                self.finish(p, b, 1.)
            self.assertAlmostEqual(p.buffer.rewards[0], 1. + bonus)

    def test_preview_retry_replaces_chosen_action(self):
        with tempfile.TemporaryDirectory() as directory:
            p, b = make_player(directory), preview()
            p.ppo_agent.act.side_effect = [(0, -1., .2), (77, -2., .3)]
            self.choose(p, b)
            self.choose(p, b)
            chosen = p._selection_rewards[b.battle_tag][1]
            self.assertEqual(chosen["action"], 77)
            self.finish(p, b, 1.)
            self.assertEqual(p.buffer.actions, [77])
            self.assertAlmostEqual(p.buffer.rewards[0], 1.+chosen["bonus"])
            self.assertEqual(len(p.selection_log_path.read_text().splitlines()), 1)

    def test_training_false_no_payment_or_logstate(self):
        with tempfile.TemporaryDirectory() as directory:
            p, b = make_player(directory, training=False), preview()
            with patch.object(PPODoublesPlayer, "_observation", return_value="obs"), \
                 patch("selection_reward.score_selection_snapshot",
                       side_effect=AssertionError("no training forecast")):
                p.teampreview(b)
                self.finish(p, b, 1.)
            self.assertFalse(p._selection_rewards)
            self.assertFalse(p._turn_rewards)
            self.assertEqual(len(p.buffer), 0)
            self.assertFalse(p.selection_log_path.exists())

    def test_unfinished_battle_no_selection_bonus(self):
        with tempfile.TemporaryDirectory() as directory:
            p, b = make_player(directory), preview()
            self.choose(p, b)
            self.assertEqual(p.selection_reward(b, 0.), 0.)
            self.assertFalse(p.selection_log_path.exists())
            self.assertIn(b.battle_tag, p._selection_rewards)
            self.finish(p, b, 1.)
            self.assertTrue(p.selection_log_path.exists())

    def test_empty_candidate_and_completed_without_selection_clean_up(self):
        with tempfile.TemporaryDirectory() as directory:
            p, b = make_player(directory), preview()
            self.choose(p, b)
            p._selection_decisions.clear()
            self.finish(p, b, -1.)
            self.assertFalse(p._selection_rewards)
            self.assertFalse(p.selection_log_path.exists())


if __name__ == "__main__":
    unittest.main()
