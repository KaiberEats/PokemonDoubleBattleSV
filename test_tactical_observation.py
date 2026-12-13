import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch
from poke_env.data import GenData
from poke_env.environment import Move, Pokemon, PokemonType

from battle_predictions import damage_profiles
from config import (OBS_DIM, PRE_RICH_OBS_DIM, PRE_TACTICAL_OBS_DIM,
                    PRE_TACTICAL_LEGACY_OBS_DIM, TACTICAL_OFFSET, OWN_SET_OFFSET,
                    PPOConfig, LEGACY_OBS_DIM)
from ppo import PPOAgent
from rich_observation import (DYNAMIC_KEEP, DYNAMIC_DUPLICATES, DYNAMIC_MOVE_DIM,
                              LEGACY_DYNAMIC_MOVE_DIM, HISTORY_DIM, TIMER_DIM)
from state_encoder import embed_battle
from tactical_observation import (TACTICAL_DIM, MON_DIM, MONS_DIM, OUTGOING_DIM,
                                  THREAT_MOVE_DIM, describe_tactical, encode_tactical,
                                  public_teams, load_move_usage, selection_tactical_features)


def pokemon(species):
    data = GenData.from_gen(9).pokedex[species]
    types = tuple(PokemonType[name.upper()] for name in data['types'])
    return NS(species=species, base_stats=data['baseStats'], level=50,
              current_hp_fraction=1., max_hp=200, fainted=False, active=False,
              boosts={}, effects={}, status=None, item=None, ability=None,
              types=types, type_1=types[0], type_2=types[1] if len(types) > 1 else None,
              moves={}, stats={'atk': 999, 'def': 999, 'spe': 999})


def battle():
    own = [pokemon(name) for name in ('landorustherian', 'ironhands', 'amoonguss', 'fluttermane', 'incineroar', 'urshifurapidstrike')]
    opposing = [pokemon(name) for name in ('rillaboom', 'pelipper', 'archaludon', 'kingambit', 'maushold', 'urshifurapidstrike')]
    own[0].active = own[1].active = opposing[0].active = opposing[1].active = True
    return NS(team=dict(enumerate(own)), teampreview_opponent_team=list(opposing),
              opponent_team={'p2: r': opposing[0], 'p2: p': opposing[1]},
              active_pokemon=own[:2], opponent_active_pokemon=opposing[:2],
              available_moves=[[Move('earthquake', gen=9), Move('protect', gen=9)],
                               [Move('drainpunch', gen=9)]], available_switches=[own[2:4], own[2:4]],
              fields={}, weather={}, side_conditions={}, opponent_side_conditions={},
              teampreview=False, player_role='p1', turn=1, last_request={})


class TacticalObservationTests(unittest.TestCase):
    def setUp(self):
        names = ('landorustherian', 'ironhands', 'amoonguss', 'fluttermane', 'incineroar',
                 'urshifurapidstrike', 'rillaboom', 'pelipper', 'archaludon', 'kingambit', 'maushold')
        self.usage = {'schema_version': 1, 'source': {'month': '2024-08'}, 'pokemon': {
            species: {'moves': [{'id': 'tackle', 'usage_percent': 42.3},
                                 {'id': 'protect', 'usage_percent': 25.1}]} for species in names}}
        self.patcher = patch('tactical_observation.load_move_usage', return_value=self.usage)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_reveals_replace_preview_without_duplicates_and_keep_species_sort(self):
        b = battle()
        preview = pokemon('rillaboom')
        b.teampreview_opponent_team[0] = preview
        own, opponents = public_teams(b)
        self.assertEqual(len(opponents), 6)
        self.assertEqual([m.species for m in opponents], sorted(m.species for m in opponents))
        self.assertIs(next(m for m in opponents if m.species == 'rillaboom'), b.opponent_active_pokemon[0])
        self.assertEqual([m.species for m in own], [m.species for m in b.team.values()])

    def test_outgoing_all_six_targets_and_profile_order_match_engine(self):
        b = battle()
        records = describe_tactical(b)
        record = records['outgoing'][0][0]
        self.assertEqual(len(record['targets']), 6)
        slot = next(i for i, mon in enumerate(records['opponent']) if mon['species'] == 'archaludon')
        target = next(mon for mon in b.teampreview_opponent_team if mon.species == 'archaludon')
        expected = damage_profiles(b, b.active_pokemon[0], target, b.available_moves[0][0],
                                   defender_bench=True)
        np.testing.assert_allclose(record['targets'][slot]['damage_hp'], [p.hp for p in expected])
        self.assertGreater(expected[2].hp, expected[0].hp)
        self.assertLess(expected[1].hp, expected[0].hp)
        self.assertFalse(records['opponent'][slot]['selected'])
        self.assertFalse(records['opponent'][slot]['selection_known'])

    def test_spread_net_subtracts_friendly_damage_without_bench_total(self):
        b = battle()
        first = describe_tactical(b)['outgoing'][0][0]['spread_damage']
        self.assertTrue(all(value > 0 for value in first['ally_hp']))
        np.testing.assert_allclose(first['net_hp'], np.array(first['enemy_hp']) - first['ally_hp'])
        # Replacing a preview-only Pokemon cannot change actual spread totals.
        b.teampreview_opponent_team[-1] = pokemon('blissey')
        second = describe_tactical(b)['outgoing'][0][0]['spread_damage']
        np.testing.assert_array_equal(first['net_hp'], second['net_hp'])

    def test_expanding_force_dynamic_spread_uses_same_board_total_engine(self):
        b = battle()
        attacker = pokemon('armarouge')
        b.team[0] = attacker
        b.active_pokemon[0] = attacker
        b.available_moves[0] = [Move('expandingforce', gen=9)]
        self.assertFalse(describe_tactical(b)['outgoing'][0][0]['spread'])
        b.fields = {'psychicterrain': 1}
        record = describe_tactical(b)['outgoing'][0][0]
        self.assertTrue(record['spread'])
        self.assertTrue(all(value > 0 for value in record['spread_damage']['enemy_hp']))
        np.testing.assert_array_equal(record['spread_damage']['ally_hp'], [0, 0, 0, 0])

    def test_confirmed_selection_and_missing_usage_are_explicit(self):
        b = battle()
        b.available_switches = [[], []]
        b.last_request = {'side': {'pokemon': [{'details': name + ', L50'} for name in
                           ('Landorus-Therian', 'Iron Hands', 'Amoonguss', 'Flutter Mane')]}}
        self.usage['pokemon'].pop('rillaboom')
        records = describe_tactical(b)
        self.assertEqual([mon['selected'] for mon in records['own']], [True, True, True, True, False, False])
        self.assertTrue(all(mon['selection_known'] for mon in records['own']))
        self.assertIn('rillaboom', records['missing_usage_species'])
        index = next(i for i, mon in enumerate(records['opponent']) if mon['species'] == 'rillaboom')
        self.assertFalse(records['opponent'][index]['usage_covered'])
        self.assertEqual(records['incoming'][index], [])
        self.assertEqual(encode_tactical(records)[(6 + index + 1) * MON_DIM - 2], 0)

    def test_known_own_nature_and_ivs_preserved_but_same_species_opponent_unknown(self):
        b = battle()
        own_torkoal, opposing_torkoal = pokemon('torkoal'), pokemon('torkoal')
        b.team[0] = b.active_pokemon[0] = own_torkoal
        b.opponent_team = {'p2: t': opposing_torkoal}
        b.opponent_active_pokemon = [opposing_torkoal]
        b.teampreview_opponent_team = [opposing_torkoal]
        metadata = {'torkoal': {'nature': 'Quiet', 'ivs': {'spe': 0}}}
        records = describe_tactical(b, own_sets=metadata)
        self.assertEqual(records['own'][0]['speed'][0], 22)
        self.assertEqual(records['opponent'][0]['speed'][0], 40)
        self.assertTrue(records['own'][0]['nature_iv_known'])
        self.assertFalse(records['opponent'][0]['nature_iv_known'])
        self.assertEqual(own_torkoal.stats['spe'], 999)
        self.assertFalse(hasattr(own_torkoal, 'nature'))
        plain = describe_tactical(b)
        self.assertEqual(plain['own'][0]['speed'][0], 40)
        np.testing.assert_array_equal(records['own'][1]['speed'], plain['own'][1]['speed'])
        self.assertFalse(records['own'][1]['nature_iv_known'])
        encoded = embed_battle(b, own_sets=metadata)
        self.assertEqual(encoded[TACTICAL_OFFSET + MON_DIM - 1], 1)

    def test_opposing_private_nature_iv_and_untrusted_callbacks_are_ignored(self):
        b = battle()
        before = encode_tactical(describe_tactical(b))
        for mon in b.teampreview_opponent_team:
            mon.nature = 'Quiet'
            mon.ivs = {stat: 0 for stat in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')}
        np.testing.assert_array_equal(before, encode_tactical(describe_tactical(b)))
        def forbidden():
            self.fail('Arbitrary set callback must never be called')
        invalid = {'landorustherian': {'nature': forbidden, 'ivs': {'spe': 0}}}
        np.testing.assert_array_equal(before, encode_tactical(describe_tactical(b, own_sets=invalid)))
        np.testing.assert_array_equal(before, encode_tactical(describe_tactical(b, own_sets=forbidden)))

    def test_fainted_attackers_are_not_live_threats_or_available_moves(self):
        b = battle()
        b.active_pokemon[0].fainted = True
        b.opponent_active_pokemon[0].fainted = True
        records = describe_tactical(b)
        self.assertFalse(records['outgoing'][0][0]['present'])
        slot = next(i for i, mon in enumerate(records['opponent']) if mon['species'] == 'rillaboom')
        self.assertFalse(records['incoming'][slot][0]['present'])
        base = MONS_DIM + OUTGOING_DIM + slot * 10 * THREAT_MOVE_DIM
        encoded = encode_tactical(records)
        self.assertEqual(encoded[base], 0)
        self.assertFalse(encoded[base + 5:base + THREAT_MOVE_DIM].any())

    def test_status_moves_are_present_zero_damage_not_missing(self):
        records = describe_tactical(battle())
        status = records['outgoing'][0][1]
        self.assertTrue(status['present'])
        self.assertFalse(status['damaging'])
        self.assertTrue(all(value == 0 for target in status['targets'] for value in target['damage_hp']))
        features = encode_tactical(records)
        from tactical_observation import OUT_MOVE_DIM
        self.assertEqual(features[MONS_DIM + OUT_MOVE_DIM], 1)
        self.assertEqual(features[MONS_DIM + 2 * OUT_MOVE_DIM], 0)

    def test_incoming_top_usage_covers_all_own_bench_and_preserves_percent(self):
        records = describe_tactical(battle())
        self.assertEqual(len(records['incoming']), 6)
        first = records['incoming'][0][0]
        self.assertEqual(first['usage_percent'], 42.3)
        self.assertEqual(len(first['targets']), 6)
        features = encode_tactical(records)
        self.assertAlmostEqual(features[MONS_DIM + OUTGOING_DIM + 2], .423)
        self.assertGreater(first['targets'][5]['damage_hp'][0], 0)

    def test_speed_rank_trick_room_and_tailwind_are_distinct_from_priority(self):
        b = battle()
        normal = describe_tactical(b)
        b.fields = {'trickroom': 1}
        reverse = describe_tactical(b)
        np.testing.assert_array_equal(normal['speed_order'], -reverse['speed_order'])
        np.testing.assert_array_equal(normal['own'][0]['speed'], reverse['own'][0]['speed'])
        self.assertEqual(reverse['outgoing'][0][1]['priority'], 4)
        b.fields = {}
        b.side_conditions = {'tailwind': 1}
        windy = describe_tactical(b)
        np.testing.assert_array_equal(windy['own'][0]['speed'], 2 * np.array(normal['own'][0]['speed']))
        np.testing.assert_array_equal(windy['opponent'][0]['speed'], normal['opponent'][0]['speed'])

    def test_preview_unknown_hp_uses_full_hypothesis_and_never_mutates_public_mon(self):
        b = battle()
        preview = Pokemon(gen=9, species='rillaboom')
        self.assertEqual(preview.current_hp_fraction, 0)
        b.teampreview_opponent_team = [preview]
        b.opponent_team = {}
        b.opponent_active_pokemon = []
        records = describe_tactical(b)
        self.assertTrue(records['opponent'][0]['hp_full_assumed'])
        self.assertFalse(records['opponent'][0]['hp_known'])
        self.assertGreater(records['incoming'][0][0]['targets'][0]['damage_hp'][0], 0)
        self.assertEqual(preview.current_hp_fraction, 0)

    def test_private_actual_stats_and_move_sets_do_not_affect_public_forecasts(self):
        b = battle()
        before = encode_tactical(describe_tactical(b))
        for mon in b.teampreview_opponent_team:
            mon.stats = {'hp': 999, 'atk': 9999, 'def': 1, 'spe': 9999}
            mon.evs = {'atk': 252, 'def': 252}
            mon.moves = {'splash': Move('splash', gen=9)}
        np.testing.assert_array_equal(before, encode_tactical(describe_tactical(b)))

    def test_finite_shape_and_selection_permutation_alignment(self):
        b = battle()
        first = embed_battle(b)
        self.assertEqual(first.shape, (OBS_DIM,))
        self.assertEqual(len(first[TACTICAL_OFFSET:TACTICAL_OFFSET + TACTICAL_DIM]), TACTICAL_DIM)
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.isfinite(first).all())
        first_selection = selection_tactical_features(torch.tensor(first[TACTICAL_OFFSET:])[None])
        b.team = dict(enumerate(reversed(list(b.team.values()))))
        second = embed_battle(b)
        second_selection = selection_tactical_features(torch.tensor(second[TACTICAL_OFFSET:])[None])
        torch.testing.assert_close(first_selection.flip(1), second_selection)

    def test_old_rich_checkpoint_folds_duplicate_weights_preserves_battle_logits(self):
        agent = PPOAgent(PPOConfig(hidden_dim=16, action_tactics_strength=0.0))
        state = agent.net.state_dict()
        old_weight = torch.randn(16, PRE_TACTICAL_LEGACY_OBS_DIM)
        state['body.0.weight'] = old_weight
        state.pop('selection.tactical_encoder.weight')
        obs = embed_battle(battle())
        prefix = PRE_RICH_OBS_DIM + HISTORY_DIM + TIMER_DIM
        old_obs = np.zeros(PRE_TACTICAL_LEGACY_OBS_DIM, dtype=np.float32)
        old_obs[:prefix] = obs[:prefix]
        for slot in range(8):
            old_start = prefix + slot * LEGACY_DYNAMIC_MOVE_DIM
            new_start = prefix + slot * DYNAMIC_MOVE_DIM
            old_obs[old_start + np.array(DYNAMIC_KEEP)] = obs[new_start:new_start + DYNAMIC_MOVE_DIM]
            for removed, retained in DYNAMIC_DUPLICATES.items():
                old_obs[old_start + removed] = old_obs[old_start + retained]
        old_obs[prefix + 8 * LEGACY_DYNAMIC_MOVE_DIM:] = obs[OWN_SET_OFFSET:PRE_TACTICAL_OBS_DIM]
        with torch.no_grad():
            h = torch.tanh(torch.nn.functional.linear(torch.tensor(old_obs), old_weight,
                                                      state['body.0.bias'].cpu()))
            h = torch.tanh(torch.nn.functional.linear(h, state['body.2.weight'].cpu(), state['body.2.bias'].cpu()))
            expected = torch.nn.functional.linear(h, state['pi.weight'].cpu(), state['pi.bias'].cpu())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'old.pt'
            torch.save(state, path)
            agent.load(path)
        with torch.no_grad():
            actual = agent.net(torch.tensor(obs, device=agent.device)[None])[0][0].cpu()
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        self.assertEqual(agent.net.body[0].weight[:, TACTICAL_OFFSET:].count_nonzero(), 0)
        self.assertEqual(agent.net.selection.tactical_encoder.weight.count_nonzero(), 0)

    def test_duplicate_removal_is_exact_for_all_move_metadata(self):
        from rich_observation import static_move
        self.assertEqual(LEGACY_DYNAMIC_MOVE_DIM - DYNAMIC_MOVE_DIM, 5)
        for move_id, entry in GenData.from_gen(9).moves.items():
            values = static_move(move_id)
            np.testing.assert_array_equal(values[1:4], [entry.get('category') == kind for kind in ('Physical', 'Special', 'Status')])
            self.assertEqual(values[10], bool(entry.get('secondary') or entry.get('secondaries')))
            self.assertEqual(values[9], 'onTry' in entry or 'onTryHit' in entry)


if __name__ == '__main__':
    unittest.main()
