import unittest
import json
from pathlib import Path
from types import SimpleNamespace
from poke_env.environment import Move, Pokemon, PokemonType
from battle_predictions import (damage_profiles, is_spread_move, move_priority, predict_damage, prediction_scope,
                                predict_speed, profile_stat,
                                spread_damage_profiles)


def mon(species, *, ability=None, item=None, hp=1.0, boosts=None):
    value = Pokemon(species=species, gen=9)
    value._level = 50
    if ability is not None:
        value._ability = ability
    if item is not None:
        value._item = item
    value._current_hp = int(100 * hp)
    value._max_hp = 100
    if boosts:
        value._boosts.update(boosts)
    return value


def board(ours=None, theirs=None):
    return SimpleNamespace(active_pokemon=ours or [], opponent_active_pokemon=theirs or [],
                           weather={}, fields={}, side_conditions={},
                           opponent_side_conditions={}, team={}, opponent_team={})


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.a = mon('landorustherian')
        self.t = mon('incineroar')
        self.b = board([self.a], [self.t])

    def damage(self, move='stompingtantrum', **kwargs):
        return predict_damage(self.b, self.a, self.t, Move(move, gen=9), **kwargs)

    def test_neutral_stat_profiles_and_hp_formula(self):
        self.assertEqual(profile_stat(self.a, 'atk', 0), 165)
        self.assertEqual(profile_stat(self.a, 'atk', 252), 197)
        self.assertEqual(profile_stat(self.a, 'hp', 0), 164)
        self.assertEqual(profile_stat(self.a, 'hp', 252), 196)

    def test_four_attack_defense_ev_combinations(self):
        values = damage_profiles(self.b, self.a, self.t, Move('stompingtantrum', gen=9))
        self.assertEqual(len(values), 4)
        self.assertGreater(values[2].hp, values[0].hp)
        self.assertLess(values[1].hp, values[0].hp)
        self.assertLess(values[1].fraction, values[0].fraction)

    def test_immunity_status_and_unsupported_are_distinct(self):
        self.t._ability = 'levitate'
        self.assertFalse(self.damage().effective)
        self.assertTrue(self.damage().supported)
        status = self.damage('protect')
        self.assertEqual(status.hp, 0)
        self.assertTrue(status.supported)
        self.t._ability = 'intimidate'
        conditional = self.damage('suckerpunch')
        self.assertGreater(conditional.hp, 0)
        self.assertFalse(conditional.supported)

    def test_bench_does_not_keep_boosts(self):
        self.a._boosts['atk'] = 6
        self.assertGreater(self.damage().hp, self.damage(attacker_bench=True).hp)
        self.t._boosts['def'] = 6
        self.assertLess(self.damage().hp, self.damage(defender_bench=True).hp)

    def test_correct_defender_side_screen(self):
        base = self.damage().hp
        self.b.side_conditions = {'reflect': 1}
        self.assertAlmostEqual(self.damage().hp, base)
        self.assertAlmostEqual(self.damage(defender_side='own').hp, base * 2 / 3)
        self.b.opponent_side_conditions = {'reflect': 1, 'auroraveil': 1}
        self.assertAlmostEqual(self.damage().hp, base * 2 / 3)

    def test_spread_count_includes_ally_and_net_subtracts_it(self):
        ally = mon('ironhands')
        other = mon('torkoal')
        self.b.active_pokemon.append(ally)
        self.b.opponent_active_pokemon.append(other)
        move = Move('earthquake', gen=9)
        value = spread_damage_profiles(self.b, self.a, move)
        self.assertEqual(len(value.per_target), 3)
        self.assertGreater(value.ally_hp, 0)
        self.assertAlmostEqual(value.net_hp, value.enemy_hp - value.ally_hp)
        single = predict_damage(self.b, self.a, self.t, move, spread_targets=1)
        self.assertAlmostEqual(value.per_target[0][2].hp, single.hp * .75)

    def test_foe_only_spread_has_no_ally_cost(self):
        self.b.active_pokemon.append(mon('ironhands'))
        self.b.opponent_active_pokemon.append(mon('torkoal'))
        value = spread_damage_profiles(self.b, self.a, Move('rockslide', gen=9))
        self.assertEqual(value.ally_hp, 0)
        self.assertEqual(len(value.per_target), 2)

    def test_rain_weatherball_and_known_absorption(self):
        self.b.weather = {'raindance': 1}
        value = self.damage('weatherball')
        self.assertEqual(value.move_type, 'water')
        self.assertEqual(value.power, 100)
        self.t._ability = 'stormdrain'
        self.assertEqual(self.damage('weatherball').hp, 0)

    def test_burn_guts_and_facade(self):
        base = self.damage('facade').hp
        self.a._status = 'brn'
        self.assertGreater(self.damage('facade').hp, base)
        ordinary = self.damage().hp
        self.a._ability = 'guts'
        self.assertGreater(self.damage().hp, ordinary * 2.8)
        self.assertAlmostEqual(self.damage().attacker_stat, profile_stat(self.a, 'atk', 0) * 1.5)

    def test_assault_vest_and_eviolite(self):
        base = self.damage('earthpower').hp
        self.t._item = 'assaultvest'
        self.assertLess(self.damage('earthpower').hp, base)
        physical = self.damage().hp
        self.t._item = 'eviolite'
        self.assertLess(self.damage().hp, physical)

    def test_ruin_and_friend_guard_apply_to_public_active_board(self):
        base = self.damage().hp
        self.b.active_pokemon.append(mon('chienpao'))
        self.assertGreater(self.damage().hp, base)
        base = self.damage().hp
        self.b.opponent_active_pokemon.append(mon('maushold', ability='friendguard'))
        self.assertAlmostEqual(self.damage().hp, base * .75)

    def test_speed_scarf_tailwind_paralysis_and_bench_reset(self):
        self.a._item = 'choicescarf'
        plain = predict_speed(self.b, self.a).value
        self.b.side_conditions = {'tailwind': 1}
        self.assertAlmostEqual(predict_speed(self.b, self.a).value, plain * 2, delta=1)
        self.a._boosts['spe'] = 2
        self.assertGreater(predict_speed(self.b, self.a).value, predict_speed(self.b, self.a, bench=True).value)
        self.b.side_conditions = {}
        self.a._boosts['spe'] = 0
        self.a._status = 'par'
        self.assertAlmostEqual(predict_speed(self.b, self.a).value, plain * .5, delta=1)

    def test_chlorophyll_and_trick_room_do_not_change_speed_value(self):
        plant = mon('lilliganthisui', ability='chlorophyll')
        base = predict_speed(self.b, plant).value
        self.b.weather = {'sunnyday': 1}
        self.assertEqual(predict_speed(self.b, plant).value, base * 2)
        self.b.fields = {'trickroom': 1}
        self.assertEqual(predict_speed(self.b, plant).value, base * 2)

    def test_consumed_booster_energy_uses_reported_stat_and_resets_on_bench(self):
        from poke_env.environment import Effect
        flutter = mon('fluttermane')
        flutter._effects[Effect.PROTOSYNTHESISSPE] = 1
        base = profile_stat(flutter, 'spe', 0)
        self.assertEqual(predict_speed(self.b, flutter).value, int(base * 1.5))
        self.assertEqual(predict_speed(self.b, flutter, bench=True).value, base)

    def test_grassy_glide_priority_and_psychic_terrain_block(self):
        self.a = mon('ironhands')
        self.b.active_pokemon = [self.a]
        self.b.fields = {'grassyterrain': 1}
        self.assertEqual(move_priority(self.b, self.a, Move('grassyglide', gen=9)), 1)
        self.b.fields = {'psychicterrain': 1}
        self.assertEqual(self.damage('aquajet').hp, 0)

    def test_guaranteed_critical_ignores_defense_boost_and_screens(self):
        self.a = mon('urshifurapidstrike')
        self.b.active_pokemon = [self.a]
        base = self.damage('surgingstrikes').hp
        self.t._boosts['def'] = 6
        self.b.opponent_side_conditions = {'reflect': 1}
        self.assertAlmostEqual(self.damage('surgingstrikes').hp, base)

    def test_liquid_voice_and_loaded_dice(self):
        self.a = mon('primarina', ability='liquidvoice')
        self.b.active_pokemon = [self.a]
        self.assertEqual(self.damage('hypervoice').move_type, 'water')
        self.a = mon('baxcalibur')
        self.b.active_pokemon = [self.a]
        ordinary = self.damage('iciclespear').hp
        self.a._item = 'loadeddice'
        self.assertAlmostEqual(self.damage('iciclespear').hp, ordinary * 4.5 / 3.1)

    def test_electroshot_in_rain_boosts_before_hit(self):
        self.a = mon('archaludon')
        self.b.active_pokemon = [self.a]
        self.b.weather = {'raindance': 1}
        value = self.damage('electroshot')
        self.assertEqual(value.attacker_stat, profile_stat(self.a, 'spa', 0) * 1.5)
        self.assertNotIn('charge_turn_required', value.reasons)
        self.assertTrue(value.supported)

    def test_tripleaxel_has_separate_hit_checks_and_full_hit_total(self):
        value = self.damage('tripleaxel')
        self.assertLess(value.hp, value.damage_on_hit * .9)
        self.assertGreater(value.hp, value.damage_on_hit * .9 ** 3)

    def test_conditional_order_speed_is_flagged(self):
        self.a._item = 'quickclaw'
        self.assertFalse(predict_speed(self.b, self.a).supported)

    def test_expanding_force_uses_actual_remaining_targets(self):
        self.a = mon('armarouge')
        self.b.active_pokemon = [self.a]
        self.b.fields = {'psychicterrain': 1}
        move = Move('expandingforce', gen=9)
        self.assertTrue(is_spread_move(self.b, self.a, move))
        single = self.damage('expandingforce')
        self.b.opponent_active_pokemon.append(mon('torkoal'))
        double = self.damage('expandingforce')
        self.assertAlmostEqual(double.hp, single.hp * .75)
        self.b.fields = {}
        self.assertFalse(is_spread_move(self.b, self.a, move))

    def test_fainted_attacker_has_no_future_damage(self):
        from poke_env.environment import Status
        self.a._status = Status.FNT
        self.a._current_hp = 0
        self.assertEqual(self.damage().hp, 0)
        self.assertFalse(self.damage().effective)

    def test_bench_booster_profile_invests_only_in_relevant_stat(self):
        flutter = mon('fluttermane', item='boosterenergy')
        base = profile_stat(flutter, 'spe', 252)
        self.assertEqual(predict_speed(self.b, flutter, ev=252, bench=True).value, int(base * 1.5))

    def test_snapshot_cache_does_not_survive_observation(self):
        @prediction_scope
        def estimate():
            return self.damage().hp
        original = estimate()
        self.t._boosts['def'] = 6
        self.assertLess(estimate(), original)

    def test_snapshot_keeps_temporary_objects_alive(self):
        @prediction_scope
        def estimate():
            values = []
            for n in range(20):
                temporary = SimpleNamespace(base_stats={'spe': n + 50}, level=50)
                values.append(profile_stat(temporary, 'spe', 0))
            return values
        self.assertEqual(estimate(), list(range(70, 90)))

    def test_explicit_own_nature_iv_metadata(self):
        original = mon('torkoal')
        known = SimpleNamespace(base_stats=original.base_stats, level=50,
                                ivs={'spe': 0}, nature='quiet')
        self.assertEqual(profile_stat(known, 'spe', 0), 22)
        self.assertEqual(profile_stat(known, 'spe', 252), 50)
        self.assertEqual(profile_stat(original, 'spe', 0), 40)
        self.assertEqual(profile_stat(original, 'spe', 252), 72)

    def assert_profiles_match_scalar(self, battle, attacker, target, move, **kwargs):
        @prediction_scope
        def compare():
            fast = damage_profiles(battle, attacker, target, move, **kwargs)
            scalar = [predict_damage(battle, attacker, target, move, attack_ev=a, defense_ev=d, **kwargs)
                      for a, d in ((0, 0), (0, 252), (252, 0), (252, 252))]
            for i, (actual, expected) in enumerate(zip(fast, scalar)):
                label = str((attacker.species, target.species, move.id, kwargs, i))
                self.assertAlmostEqual(actual.hp, expected.hp, delta=1e-8, msg=label)
                self.assertAlmostEqual(actual.fraction, expected.fraction, delta=1e-8, msg=label)
                self.assertAlmostEqual(actual.damage_on_hit, expected.damage_on_hit, delta=1e-8, msg=label)
                self.assertAlmostEqual(actual.attacker_stat, expected.attacker_stat, delta=1e-8, msg=label)
                self.assertAlmostEqual(actual.defender_stat, expected.defender_stat, delta=1e-8, msg=label)
                self.assertEqual((actual.effective, actual.supported, actual.reasons),
                                 (expected.effective, expected.supported, expected.reasons), label)
        compare()

    def test_fast_profiles_match_scalar_for_all_roster_usage_and_team_moves(self):
        from poke_env.teambuilder import ConstantTeambuilder
        from poke_env.environment import Status
        usage = json.loads(Path(__file__).with_name('data').joinpath('move_usage_gen9vgc2024regg_2024-08.txt').read_text(encoding='utf-8'))
        members = []
        for n in range(1, 6):
            members.extend(ConstantTeambuilder(Path(__file__).with_name('team' + str(n) + '.txt').read_text(encoding='utf-8')).team)
        for member in members:
            from poke_env.data import to_id_str
            species = to_id_str(member.species or member.nickname)
            attacker = mon(species, ability=member.ability, item=to_id_str(member.item or ''))
            moves = {row['id'] for row in usage['pokemon'][species]['moves']}
            moves.update(to_id_str(name) for name in member.moves)
            for scenario in range(3):
                defender = mon(('ironhands', 'fluttermane', 'gastrodon')[scenario],
                               ability=('quarkdrive', 'protosynthesis', 'stormdrain')[scenario],
                               item=('assaultvest', 'boosterenergy', 'sitrusberry')[scenario])
                ally = mon(('chienpao', 'chiyu', 'maushold')[scenario], ability=('swordofruin', 'beadsofruin', 'friendguard')[scenario])
                enemy_ally = mon('maushold', ability='friendguard')
                b = board([attacker, ally], [defender, enemy_ally])
                if scenario == 1:
                    b.weather = {'sunnyday': 1}
                    b.fields = {'psychicterrain': 1, 'trickroom': 1}
                    b.opponent_side_conditions = {'reflect': 1, 'lightscreen': 1}
                    attacker._boosts.update({'atk': -2, 'spa': -2, 'def': 2, 'spe': 1})
                    defender._boosts.update({'def': 3, 'spd': 3})
                elif scenario == 2:
                    b.weather = {'raindance': 1}
                    b.fields = {'grassyterrain': 1}
                    b.side_conditions = {'tailwind': 1}
                    attacker._status = Status.BRN
                for name in sorted(moves):
                    self.assert_profiles_match_scalar(b, attacker, defender, Move(name, gen=9),
                                                      attacker_bench=scenario == 2, defender_bench=scenario == 2)

    def test_fast_profiles_match_scalar_for_known_nature_iv(self):
        class Known:
            def __init__(self, original, nature, ivs):
                self.original, self.nature, self.ivs = original, nature, ivs
            def __getattr__(self, key):
                return getattr(self.original, key)
        a = Known(mon('torkoal', ability='drought', item='charcoal'), 'quiet', {'atk': 0, 'spe': 0})
        t = Known(mon('porygon2', item='eviolite'), 'sassy', {'atk': 0, 'spe': 0})
        b = board([a], [t])
        b.weather = {'sunnyday': 1}
        for move in ('eruption', 'earthpower', 'heatwave', 'bodypress', 'gyroball'):
            self.assert_profiles_match_scalar(b, a, t, Move(move, gen=9))

    def test_types_only_public_preview_uses_real_chart(self):
        original = mon('incineroar')
        target = SimpleNamespace(species='incineroar', base_stats=original.base_stats,
                                 types=(PokemonType.FIRE, PokemonType.DARK), level=50,
                                 current_hp_fraction=1, fainted=False, boosts={}, effects={})
        normal = SimpleNamespace(**{**vars(target), 'types': (PokemonType.NORMAL,)})
        weak = predict_damage(self.b, self.a, target, Move('stompingtantrum', gen=9))
        neutral = predict_damage(self.b, self.a, normal, Move('stompingtantrum', gen=9))
        self.assertAlmostEqual(weak.hp, neutral.hp * 2)
        target.types = (PokemonType.GHOST,)
        self.assertEqual(predict_damage(self.b, self.a, target, Move('tackle', gen=9)).hp, 0)

    def test_ordinary_profiles_only_run_scalar_once(self):
        from unittest.mock import patch
        with patch('battle_predictions.predict_damage', wraps=predict_damage) as scalar:
            values = damage_profiles(self.b, self.a, self.t, Move('stompingtantrum', gen=9))
        self.assertEqual(len(values), 4)
        self.assertEqual(scalar.call_count, 1)

    def test_fixed_damage_not_multiplied_by_stab_weather_or_screens(self):
        self.b.weather = {'raindance': 1}
        self.b.opponent_side_conditions = {'reflect': 1}
        self.assertEqual(self.damage('seismictoss').hp, 50)
        self.assertEqual(self.damage('superfang').damage_on_hit, int(profile_stat(self.t, 'hp', 0) / 2))


if __name__ == '__main__':
    unittest.main()
