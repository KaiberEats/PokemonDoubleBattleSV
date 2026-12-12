import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from poke_env.environment import DoubleBattle, Move, Pokemon

import selection_forecasts as forecasts


def mon(species, moves=(), **kwargs):
    return NS(species=species, level=50, moves={name: Move(name, gen=9) for name in moves},
              item=kwargs.pop('item', ''), ability=kwargs.pop('ability', ''), **kwargs)


def preview(own, opposing):
    return NS(team=dict(enumerate(own)), teampreview=True,
              teampreview_opponent_team=opposing, opponent_team={},
              opponent_active_pokemon=[], fields={}, weather={})


class SelectionForecastTests(unittest.TestCase):
    def setUp(self):
        forecasts._describe_cached.cache_clear()
        self.usage = {'pokemon': {
            'garchomp': {'moves': [{'id': 'earthquake', 'usage_percent': 50.}]},
            'pelipper': {'moves': [{'id': 'hydropump', 'usage_percent': 90.}]},
            'gholdengo': {'moves': [{'id': 'makeitrain', 'usage_percent': 90.}]},
            'regieleki': {'moves': [{'id': 'thunderbolt', 'usage_percent': 90.}]}}}
        patcher = patch.object(forecasts, 'load_move_usage', return_value=self.usage)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_all_own_moves_forecast_all_opponents_and_known_immunities(self):
        b = preview([mon('ironhands', ('drainpunch', 'wildcharge'))],
                    [mon('gholdengo'), mon('pelipper')])
        record = forecasts.describe_selection(b)
        self.assertEqual(record['features'].shape, (6, 120))
        self.assertEqual(record['opponent_species'], ('gholdengo', 'pelipper'))
        np.testing.assert_array_equal(record['features'][0, :4], 0)
        self.assertEqual(record['features'][0, 4], 1)
        self.assertGreater(record['features'][0, 35], 0)
        self.assertGreater(record['attack'][0, 0], 0)
        values = record['features'][0, 5:9]
        self.assertGreater(values[2], values[0])
        self.assertLess(values[1], values[0])

    def test_private_opponent_fields_and_later_board_state_cannot_leak(self):
        b = preview([mon('ironhands', ('drainpunch', 'wildcharge'))], [mon('pelipper')])
        before = forecasts.describe_selection(b)
        for enemy in b.teampreview_opponent_team:
            enemy.item = 'assaultvest'
            enemy.ability = 'waterabsorb'
            enemy.moves = {'explosion': Move('explosion', gen=9)}
            enemy.nature = 'modest'
            enemy.ivs = dict(hp=0, atk=0, def_=0, spa=0, spd=0, spe=0)
            enemy.stats = {'hp': 999, 'def': 999}
            enemy.current_hp_fraction = .01
            enemy.fainted = True
        b.opponent_team = {'p2: secret': mon('blissey', ('seismictoss',))}
        b.opponent_active_pokemon = list(b.opponent_team.values())
        b.weather, b.fields = {'raindance': 5}, {'trickroom': 2, 'psychicterrain': 3}
        b.active_pokemon = list(b.team.values())
        b.team[0].boosts = {'atk': 6}
        b.team[0].current_hp_fraction = .01
        b.team[0].fainted = True
        after = forecasts.describe_selection(b)
        self.assertIs(before, after)
        np.testing.assert_array_equal(before['features'], after['features'])

    def test_opponent_attribute_access_limited_to_species_and_level(self):
        class PublicOnly:
            species, level = 'pelipper', 50
            def __getattr__(self, name):
                raise AssertionError('Private opponent attribute accessed: ' + name)
        b = preview([mon('ironhands', ('wildcharge',))], [PublicOnly()])
        self.assertGreater(forecasts.describe_selection(b)['attack'][0, 0], 0)

    def test_permuting_own_slots_reorders_rows_and_pair_matrices(self):
        own = [mon('pelipper', ('hydropump',), ability='drizzle'),
               mon('urshifurapidstrike', ('surgingstrikes',), ability='unseenfist'),
               mon('ironhands', ('wildcharge',))]
        opposing = [mon('gholdengo'), mon('garchomp')]
        before = forecasts.describe_selection(preview(own, opposing))
        permutation = [2, 0, 1]
        after = forecasts.describe_selection(preview([own[i] for i in permutation], list(reversed(opposing))))
        np.testing.assert_allclose(after['features'][:3], before['features'][permutation])
        for name in ('attack', 'defense'):
            np.testing.assert_allclose(after[name][:3], before[name][permutation])
        for name in ('lead', 'synergy'):
            np.testing.assert_allclose(after[name][:3, :3], before[name][np.ix_(permutation, permutation)])

    def test_no_known_attacks_or_threats_yields_no_free_defense_or_synergy(self):
        record = forecasts.describe_selection(preview(
            [mon('amoonguss', ('protect',)), mon('blissey', ('softboiled',))],
            [mon('magikarp')]))
        for name in ('attack', 'defense', 'lead', 'synergy'):
            self.assertFalse(record[name].any(), name)
        self.assertEqual(record['threats_known'], (False, False, False, False, False, False))

    def test_rain_partner_synergy_requires_actual_benefit(self):
        rain = mon('pelipper', ('hydropump',), ability='drizzle')
        water = mon('urshifurapidstrike', ('surgingstrikes',), ability='unseenfist')
        grass = mon('rillaboom', ('woodhammer',), ability='overgrow')
        opposing = [mon('gholdengo'), mon('garchomp')]
        useful = forecasts.describe_selection(preview([rain, water], opposing))
        irrelevant = forecasts.describe_selection(preview([rain, grass], opposing))
        self.assertGreater(useful['synergy'][0, 1], irrelevant['synergy'][0, 1])
        self.assertGreater(useful['synergy'][0, 1], 0)

    def test_trick_room_and_tailwind_only_reward_improved_partner_order(self):
        opposing = [mon('garchomp'), mon('pelipper')]
        slow = mon('ursalunabloodmoon', ('bloodmoon',))
        fast = mon('regieleki', ('thunderbolt',))
        room = mon('cresselia', ('trickroom',))
        slow_room = forecasts.describe_selection(preview([room, slow], opposing))
        fast_room = forecasts.describe_selection(preview([room, fast], opposing))
        self.assertGreater(slow_room['synergy'][0, 1], 0)
        self.assertEqual(fast_room['synergy'][0, 1], 0)
        wind = mon('tornadus', ('tailwind',))
        already_fast = forecasts.describe_selection(preview([wind, fast], opposing))
        self.assertEqual(already_fast['synergy'][0, 1], 0)

    def test_field_setter_on_bench_does_not_change_other_lead_pair(self):
        target = [mon('garchomp'), mon('gholdengo')]
        own = [mon('urshifurapidstrike', ('surgingstrikes',)),
               mon('ironhands', ('wildcharge',)), mon('pelipper', ('hydropump',), ability='drizzle')]
        with_setter = forecasts.describe_selection(preview(own, target))
        own[-1] = mon('pelipper', ('hydropump',))
        without_setter = forecasts.describe_selection(preview(own, target))
        self.assertAlmostEqual(with_setter['lead'][0, 1], without_setter['lead'][0, 1])
        np.testing.assert_array_equal(with_setter['features'][:2], without_setter['features'][:2])

    def test_friendly_spread_damage_reduces_lead_value(self):
        attacker = mon('garchomp', ('earthquake',))
        enemy = [mon('gholdengo'), mon('regieleki')]
        flying = forecasts.describe_selection(preview([attacker, mon('tornadus', ('protect',))], enemy))
        grounded = forecasts.describe_selection(preview([attacker, mon('pikachu', ('protect',))], enemy))
        self.assertGreater(flying['lead'][0, 1], grounded['lead'][0, 1])

    def test_own_nature_and_zero_ivs_affect_hypotheses_without_actual_evs(self):
        b = preview([mon('torkoal', ('eruption',))], [mon('garchomp')])
        plain = forecasts.describe_selection(b)
        own_sets = {'torkoal': {'nature': 'Modest', 'ivs': {stat: 31 for stat in forecasts._STATS}}}
        known = forecasts.describe_selection(b, own_sets=own_sets)
        self.assertGreater(known['features'][0, 0], plain['features'][0, 0])
        b.team[0].stats = {'spa': 999}
        b.team[0].evs = {'spa': 252}
        self.assertIs(known, forecasts.describe_selection(b, own_sets=own_sets))

    def test_arrays_are_readonly_and_encoded_vector_cannot_mutate_cache(self):
        record = forecasts.describe_selection(preview([mon('ironhands', ('wildcharge',))], [mon('pelipper')]))
        with self.assertRaises(ValueError):
            record['features'][0, 0] = 0
        with self.assertRaises(ValueError):
            record['features'].setflags(write=True)
        with self.assertRaises(TypeError):
            record['own_count'] = 42
        encoded = forecasts.encode_selection_forecasts(record)
        encoded[:] = 0
        self.assertTrue(record['features'].any())

    def test_finite_bounded_matrices_and_nonpreview_zero_features(self):
        b = preview([mon('ironhands', ('wildcharge',)), mon('amoonguss', ('spore',))],
                    [mon('gholdengo'), mon('pelipper')])
        record = forecasts.describe_selection(b)
        for name in ('features', 'attack', 'defense', 'lead', 'synergy'):
            self.assertTrue(np.isfinite(record[name]).all())
            self.assertTrue((record[name] >= 0).all())
            self.assertTrue((record[name] <= (2. if name == 'features' else 1.)).all())
        self.assertEqual(forecasts.selection_forecast_features(b).shape, (720,))
        b.teampreview = False
        self.assertFalse(forecasts.selection_forecast_features(b).any())

    def test_empty_and_unknown_species_do_not_make_up_utility(self):
        for b in (preview([], []), preview([mon('ironhands', ('wildcharge',))], []),
                  preview([mon('notarealspecies', ('wildcharge',))], [mon('pelipper')])):
            record = forecasts.describe_selection(b)
            for name in ('attack', 'defense', 'lead', 'synergy'):
                self.assertFalse(record[name].any(), name)
            self.assertTrue(np.isfinite(record['features']).all())

    def test_actual_poke_env_preview_request_populates_own_moves_item_ability(self):
        b = DoubleBattle('battle-preview-forecast-test', 'me', None, gen=9)
        b.parse_request({'teamPreview': True, 'maxTeamSize': 4,
            'side': {'id': 'p1', 'name': 'me', 'pokemon': [
                {'ident': 'p1: Iron Hands', 'details': 'Iron Hands, L50', 'condition': '200/200',
                 'active': False, 'item': 'assaultvest', 'baseAbility': 'quarkdrive',
                 'moves': ['drainpunch', 'wildcharge', 'fakeout', 'heavyslam']}]}})
        opponent = Pokemon(gen=9, species='pelipper')
        opponent._level = 50
        b._teampreview_opponent_team.add(opponent)
        record = forecasts.describe_selection(b)
        self.assertEqual(record['own_species'], ('ironhands',))
        self.assertGreater(record['features'][0, 0], 0)
        self.assertGreater(record['features'][0, 30], 0)
        own_snapshot = forecasts._snapshot(b, {})[0][0]
        self.assertEqual(own_snapshot[2], ('drainpunch', 'wildcharge', 'fakeout', 'heavyslam'))
        self.assertEqual(own_snapshot[3:5], ('assaultvest', 'quarkdrive'))


if __name__ == '__main__':
    unittest.main()
