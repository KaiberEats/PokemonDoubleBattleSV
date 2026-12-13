import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
from poke_env.data import to_id_str
from poke_env.environment import DoubleBattle, Move, Pokemon, PokemonType

import action_tactics as tactics
from action_mapper import TARGETS, action_to_order, legal_action_mask
from battle_predictions import damage_profiles


def mon(species, moves=(), *, ability=None, hp=1.):
    value = Pokemon(species=species, gen=9)
    value._level = 50
    value._current_hp, value._max_hp = int(100 * hp), 100
    value._active = True
    value._moves = {name: Move(name, gen=9) for name in moves}
    if ability is not None:
        value._ability = ability
    return value


def battle(own=None, opposing=None):
    own = own or [mon('ironhands', ('drainpunch', 'fakeout', 'wildcharge', 'protect')),
                  mon('landorustherian', ('earthquake', 'rockslide', 'stompingtantrum', 'protect'))]
    opposing = opposing or [mon('gholdengo'), mon('pelipper')]
    b = DoubleBattle('battle-action-tactics-test', 'me', None, gen=9)
    b._player_role = 'p1'
    b._active_pokemon = {'p1' + chr(97 + i): member for i, member in enumerate(own)}
    b._opponent_active_pokemon = {'p2' + chr(97 + i): member for i, member in enumerate(opposing)}
    b._team = {'p1: ' + member.species: member for member in own}
    b._opponent_team = {'p2: ' + member.species: member for member in opposing}
    b._available_moves = [list(member.moves.values()) for member in own]
    b._available_switches = [[], []]
    b._force_switch = [False, False]
    b._turn = 2
    return b


def move_action(index, target):
    return 1 + index * 5 + TARGETS.index(target)


def joint(left, right=0):
    return 27 * left + right


def feature(record, left, right, name):
    return record['features'][joint(left, right), tactics.FEATURE_NAMES.index(name)]


class ActionTacticsTests(unittest.TestCase):
    def setUp(self):
        tactics._CACHE.clear()

    def test_all_canonical_legal_targets_match_actual_sent_orders(self):
        b = battle()
        bench = [mon('amoonguss'), mon('fluttermane')]
        b._available_switches = [bench, bench]
        mask = legal_action_mask(b)
        record = tactics.describe_action_tactics(b)
        class Player:
            def choose_random_doubles_move(self, _):
                raise AssertionError('Legal candidate fell back to random')
        for action in np.flatnonzero(mask):
            order = action_to_order(Player(), b, int(action), action_mask=mask)
            for slot, (slot_action, sent) in enumerate(zip(divmod(int(action), 27), (order.first_order, order.second_order))):
                descriptor = record['slot_mapping'][slot][slot_action]
                self.assertTrue(descriptor['valid'])
                if descriptor['kind'] == 'move':
                    self.assertEqual(descriptor['move_id'], sent.order.id)
                    self.assertEqual(descriptor['target'], sent.move_target)
                    self.assertIs(sent.order, b.available_moves[slot][descriptor['move_index']])
                else:
                    self.assertEqual(descriptor['switch_species'], sent.order.species)
                    self.assertIs(sent.order, b.available_switches[slot][descriptor['switch_index']])

    def test_immunity_is_soft_evidence_and_does_not_change_legal_mask(self):
        b = battle()
        before = legal_action_mask(b).copy()
        record = tactics.describe_action_tactics(b)
        bad = move_action(0, 1)  # Iron Hands Drain Punch -> Gholdengo
        good = move_action(2, 2)  # Wild Charge -> Pelipper
        self.assertEqual(feature(record, bad, 0, 'known_immunity'), .5)
        self.assertGreater(feature(record, good, 0, 'enemy_damage'), 0)
        self.assertLess(tactics.soft_action_prior(record['features'])[joint(bad)],
                        tactics.soft_action_prior(record['features'])[joint(good)])
        np.testing.assert_array_equal(before, legal_action_mask(b))
        self.assertTrue(np.isfinite(tactics.soft_action_prior(record['features'])[before]).all())

    def test_known_levitate_moldbreaker_and_gravity_differ(self):
        b = battle([mon('haxorus', ('earthquake', 'earthpower')), mon('tornadus', ('protect',))],
                   [mon('bronzong', ability='levitate'), mon('pikachu')])
        action = move_action(1, 1)
        record = tactics.describe_action_tactics(b)
        self.assertEqual(feature(record, action, 0, 'known_immunity'), .5)
        b.active_pokemon[0]._ability = 'moldbreaker'
        broken = tactics.describe_action_tactics(b)
        self.assertEqual(feature(broken, action, 0, 'known_immunity'), 0)
        self.assertGreater(feature(broken, action, 0, 'enemy_damage'), 0)
        b.active_pokemon[0]._ability = ''
        b._fields = {'gravity': 1}
        gravity = tactics.describe_action_tactics(b)
        self.assertEqual(feature(gravity, action, 0, 'known_immunity'), 0)

    def test_reflect_reduces_actual_forecast(self):
        b = battle()
        action = move_action(2, 2)
        before = feature(tactics.describe_action_tactics(b), action, 0, 'enemy_damage')
        b._opponent_side_conditions = {'reflect': 1}
        after = feature(tactics.describe_action_tactics(b), action, 0, 'enemy_damage')
        self.assertLess(after, before)

    def test_known_conditions_status_and_unsupported_have_distinct_reasons(self):
        b = battle([mon('chienpao', ('suckerpunch', 'protect', 'fakeout')), mon('tornadus', ('tailwind',))],
                   [mon('pikachu'), mon('pelipper')])
        memory = NS(facts=lambda _: {'slots': [{'fake_out_eligible': False}, {}]}, repeats=lambda *a: False)
        record = tactics.describe_action_tactics(b, memory=memory)
        sucker = move_action(0, 1)
        self.assertGreater(feature(record, sucker, 0, 'unsupported'), 0)
        self.assertEqual(feature(record, sucker, 0, 'known_immunity'), 0)
        self.assertIn('unsupported:', record['reasons'][(0, sucker)][0]['reason'])
        fake = move_action(2, 1)
        self.assertEqual(feature(record, fake, 0, 'fake_out_condition'), .5)
        self.assertEqual(feature(record, fake, 0, 'enemy_damage'), 0)
        self.assertEqual(record['reasons'][(0, fake)][0]['reason'], 'known_condition_failure')
        protect = move_action(1, 0)
        self.assertEqual(feature(record, protect, 0, 'known_immunity'), 0)
        self.assertTrue(record['slot_mapping'][0][fake]['valid'])

    def test_memory_repeat_protect_risk_and_existing_tailwind(self):
        b = battle([mon('ironhands', ('drainpunch', 'protect')), mon('tornadus', ('tailwind',))])
        b._side_conditions = {'tailwind': 1}
        memory = NS(facts=lambda _: {'slots': [{'protect_streak': 2, 'protect_success_probability': 1/9}, {}]},
                    repeats=lambda battle, actor, move, target: move == 'drainpunch' and target.species == 'gholdengo')
        record = tactics.describe_action_tactics(b, memory=memory)
        self.assertEqual(feature(record, move_action(0, 1), 0, 'repeat_immunity'), .5)
        self.assertAlmostEqual(feature(record, move_action(1, 0), 0, 'protect_failure_risk'), 4/9)
        self.assertEqual(feature(record, 0, move_action(0, 0), 'redundant_tailwind'), .5)

    def test_known_revealed_field_removal_is_warning_and_hidden_moves_not_assumed(self):
        b = battle([mon('armarouge', ('expandingforce',)), mon('indeedeef', ('followme',))],
                   [mon('chienpao'), mon('pikachu')])
        b._fields = {'psychicterrain': 1}
        action = move_action(0, 1)
        self.assertEqual(feature(tactics.describe_action_tactics(b), action, 0, 'field_loss_risk'), 0)
        b.opponent_active_pokemon[0]._moves = {'icespinner': Move('icespinner', gen=9)}
        record = tactics.describe_action_tactics(b)
        self.assertGreater(feature(record, action, 0, 'field_loss_risk'), 0)
        b._fields = {}
        lost = tactics.describe_action_tactics(b)
        self.assertGreater(feature(lost, action, 0, 'known_immunity'), 0)

    def test_focus_attack_can_ko_where_split_cannot_and_overkill_is_separate(self):
        b = battle([mon('pikachu', ('seismictoss',)), mon('pikachu', ('seismictoss',))],
                   [mon('ironhands', hp=.3), mon('ironhands', hp=.3)])
        record = tactics.describe_action_tactics(b)
        focus = feature(record, move_action(0, 1), move_action(0, 1), 'enemy_ko')
        split = feature(record, move_action(0, 1), move_action(0, 2), 'enemy_ko')
        self.assertGreater(focus, split)
        self.assertGreater(feature(record, move_action(0, 1), move_action(0, 1), 'target_concentration'), 0)
        b.opponent_active_pokemon[0]._current_hp = 1
        tiny = tactics.describe_action_tactics(b)
        self.assertGreater(feature(tiny, move_action(0, 1), move_action(0, 1), 'overkill'),
                           feature(record, move_action(0, 1), move_action(0, 1), 'overkill'))

    def test_priority_speed_trick_room_and_disclosed_setup_stop(self):
        b = battle([mon('regieleki', ('thunderbolt', 'quickattack')), mon('tornadus', ('protect',))],
                   [mon('pikachu', ('trickroom',), hp=.01), mon('pelipper')])
        action = move_action(0, 1)
        normal = tactics.describe_action_tactics(b)
        self.assertGreater(feature(normal, action, 0, 'preemptive_ko'), 0)
        self.assertGreater(feature(normal, action, 0, 'setup_stop'), 0)
        b._fields = {'trickroom': 1}
        reverse = tactics.describe_action_tactics(b)
        self.assertEqual(feature(reverse, action, 0, 'preemptive_ko'), 0)
        # Priority is compared before reversed speed.
        self.assertGreater(feature(reverse, move_action(1, 1), 0, 'preemptive_ko'), 0)

    def test_spread_utility_subtracts_friendly_damage_but_not_immune_ally(self):
        attacker = mon('garchomp', ('earthquake',))
        b = battle([attacker, mon('pikachu', ('protect',))], [mon('gholdengo'), mon('ironhands')])
        action = move_action(0, 0)
        with_ally = tactics.describe_action_tactics(b)
        self.assertGreater(feature(with_ally, action, 0, 'ally_damage'), 0)
        b._active_pokemon['p1b'] = mon('tornadus', ('protect',))
        b._available_moves[1] = list(b.active_pokemon[1].moves.values())
        immune_ally = tactics.describe_action_tactics(b)
        self.assertEqual(feature(immune_ally, action, 0, 'ally_damage'), 0)
        self.assertGreater(feature(immune_ally, action, 0, 'spread_utility'), feature(with_ally, action, 0, 'spread_utility'))

    def test_damage_engine_is_not_called_per_joint_action_and_cache_reuses_record(self):
        b = battle()
        with patch.object(tactics, 'damage_profiles', wraps=damage_profiles) as call:
            first = tactics.describe_action_tactics(b)
            self.assertLess(call.call_count, 35)
            second = tactics.describe_action_tactics(b)
            self.assertIs(first, second)
        with self.assertRaises(ValueError):
            first['features'].setflags(write=True)

    def test_preview_and_forced_replacement_are_zero_and_strength_zero_is_baseline(self):
        b = battle()
        active = tactics.describe_action_tactics(b)
        self.assertEqual(tactics.encode_action_tactics(b).shape, (11664,))
        self.assertFalse(tactics.soft_action_prior(active['features'], strength=0).any())
        self.assertTrue(np.isfinite(active['features']).all())
        self.assertTrue((np.abs(active['features']) <= 1).all())
        b._teampreview = True
        self.assertFalse(tactics.encode_action_tactics(b).any())
        b._teampreview = False
        b._force_switch = [True, False]
        self.assertFalse(tactics.encode_action_tactics(b).any())


    def test_cache_invalidates_on_public_type_change_and_records_are_immutable(self):
        b = battle()
        first = tactics.describe_action_tactics(b)
        with self.assertRaises(TypeError):
            first['slot_mapping'][0][1]['target'] = 42
        with self.assertRaises(TypeError):
            first['features'] = None
        # Known public type change while turn/request identity stay unchanged.
        b.opponent_active_pokemon[0]._type_1 = PokemonType.NORMAL
        b.opponent_active_pokemon[0]._type_2 = None
        second = tactics.describe_action_tactics(b)
        self.assertIsNot(first, second)
        self.assertEqual(feature(second, move_action(0, 1), 0, 'known_immunity'), 0)

    def test_partial_spread_immunity_is_not_a_single_target_immunity_penalty(self):
        b = battle([mon('garchomp', ('earthquake',)), mon('tornadus', ('protect',))],
                   [mon('pelipper'), mon('pikachu')])
        record = tactics.describe_action_tactics(b)
        action = move_action(0, 0)
        self.assertEqual(feature(record, action, 0, 'known_immunity'), 0)
        self.assertGreater(feature(record, action, 0, 'enemy_damage'), 0)

    def test_unknown_predictions_do_not_masquerade_as_known_immunity(self):
        b = battle()
        with patch.object(tactics, 'damage_profiles', side_effect=ValueError('unsupported test calculation')):
            record = tactics.describe_action_tactics(b)
        action = move_action(0, 1)
        self.assertEqual(feature(record, action, 0, 'known_immunity'), 0)
        self.assertGreater(feature(record, action, 0, 'unsupported'), 0)
        self.assertEqual(record['reasons'][(0, action)][0]['reason'], 'unknown_prediction')

    def test_helpful_ally_pollen_puff_is_not_a_friendly_damage_penalty(self):
        b = battle([mon('amoonguss', ('pollenpuff',)), mon('ironhands', ('protect',))])
        record = tactics.describe_action_tactics(b)
        action = move_action(0, -2)
        self.assertEqual(feature(record, action, 0, 'ally_damage'), 0)
        self.assertEqual(record['reasons'][(0, action)][0]['reason'], 'helpful_ally_healing')

    def test_irrelevant_trick_room_is_not_a_terrain_loss_warning(self):
        b = battle([mon('armarouge', ('expandingforce',)), mon('indeedeef', ('followme',))],
                   [mon('chienpao', ('icespinner',)), mon('pikachu')])
        b._fields = {'trickroom': 1}
        record = tactics.describe_action_tactics(b)
        self.assertEqual(feature(record, move_action(0, 1), 0, 'field_loss_risk'), 0)


    def test_fully_immune_spread_attack_has_one_move_penalty_and_target_reasons(self):
        b = battle([mon('armarouge', ('expandingforce',)), mon('indeedeef', ('followme',))],
                   [mon('chiyu'), mon('incineroar')])
        b._fields = {'psychicterrain': 1}
        before = legal_action_mask(b).copy()
        record = tactics.describe_action_tactics(b)
        action = move_action(0, 1)
        self.assertEqual(feature(record, action, 0, 'known_immunity'), .5)
        self.assertEqual(feature(record, action, 0, 'enemy_damage'), 0)
        self.assertEqual([row['species'] for row in record['reasons'][(0, action)]],
                         ['chiyu', 'incineroar'])
        self.assertEqual([row['reason'] for row in record['reasons'][(0, action)]],
                         ['known_immunity', 'known_immunity'])
        self.assertLess(tactics.soft_action_prior(record['features'])[joint(action)], 0)
        np.testing.assert_array_equal(before, legal_action_mask(b))

    def test_two_fully_immune_attacks_keep_existing_joint_penalty_scale(self):
        b = battle([mon('armarouge', ('expandingforce',)), mon('indeedeef', ('psychic',))],
                   [mon('chiyu'), mon('incineroar')])
        b._fields = {'psychicterrain': 1}
        record = tactics.describe_action_tactics(b)
        self.assertEqual(feature(record, move_action(0, 1), move_action(0, 2),
                                 'known_immunity'), 1.)

    def test_spread_against_only_remaining_immune_enemy_is_penalized(self):
        b = battle([mon('armarouge', ('expandingforce',)), mon('indeedeef', ('followme',))],
                   [mon('chienpao'), mon('pikachu')])
        b._opponent_active_pokemon.pop('p2b')
        b._fields = {'psychicterrain': 1}
        record = tactics.describe_action_tactics(b)
        action = move_action(0, 1)
        self.assertEqual(feature(record, action, 0, 'known_immunity'), .5)
        self.assertEqual(len(record['reasons'][(0, action)]), 1)

    def test_mixed_spread_retains_target_immunity_reason_without_whole_move_penalty(self):
        b = battle([mon('armarouge', ('expandingforce',)), mon('indeedeef', ('followme',))],
                   [mon('chiyu'), mon('pikachu')])
        b._fields = {'psychicterrain': 1}
        memory = NS(facts=lambda _: {}, repeats=lambda *args: True)
        record = tactics.describe_action_tactics(b, memory=memory)
        action = move_action(0, 1)
        self.assertEqual(feature(record, action, 0, 'known_immunity'), 0)
        self.assertEqual(feature(record, action, 0, 'repeat_immunity'), 0)
        self.assertGreater(feature(record, action, 0, 'enemy_damage'), 0)
        self.assertEqual([row['reason'] for row in record['reasons'][(0, action)]],
                         ['known_immunity', 'damage'])

    def test_immune_ally_does_not_make_useful_enemy_spread_ineffective(self):
        b = battle([mon('garchomp', ('earthquake',)), mon('tornadus', ('protect',))],
                   [mon('gholdengo'), mon('ironhands')])
        memory = NS(facts=lambda _: {}, repeats=lambda *args: True)
        record = tactics.describe_action_tactics(b, memory=memory)
        action = move_action(0, 0)
        self.assertGreater(feature(record, action, 0, 'enemy_damage'), 0)
        self.assertEqual(feature(record, action, 0, 'ally_damage'), 0)
        self.assertEqual(feature(record, action, 0, 'known_immunity'), 0)
        self.assertEqual(feature(record, action, 0, 'repeat_immunity'), 0)

    def test_unknown_enemy_in_spread_is_not_proof_entire_attack_is_immune(self):
        b = battle([mon('armarouge', ('expandingforce',)), mon('indeedeef', ('followme',))],
                   [mon('chiyu'), mon('pikachu')])
        b._fields = {'psychicterrain': 1}
        def with_unknown(board, attacker, defender, move, **kwargs):
            if defender.species == 'pikachu':
                return (NS(fraction=0., supported=False, reasons=('unmodelled',)),) * 4
            return damage_profiles(board, attacker, defender, move, **kwargs)
        with patch.object(tactics, 'damage_profiles', side_effect=with_unknown):
            record = tactics.describe_action_tactics(b)
        action = move_action(0, 1)
        self.assertEqual(feature(record, action, 0, 'known_immunity'), 0)
        self.assertGreater(feature(record, action, 0, 'unsupported'), 0)
        self.assertEqual(record['reasons'][(0, action)][0]['reason'], 'known_immunity')
        self.assertTrue(record['reasons'][(0, action)][1]['reason'].startswith('unsupported:'))

    def test_zero_damage_protection_status_and_conditions_are_not_immunity(self):
        cases = [('hypervoice', True, False, 'known_protect_block'),
                 ('growl', False, False, 'status'),
                 ('fakeout', False, True, 'known_condition_failure')]
        zero = (NS(fraction=0., supported=True, reasons=()),) * 4
        for name, protected, condition_failed, expected_reason in cases:
            with self.subTest(move=name):
                tactics._CACHE.clear()
                b = battle([mon('pikachu', (name,)), mon('tornadus', ('protect',))],
                           [mon('pikachu'), mon('ironhands')])
                if protected:
                    for member in b.opponent_active_pokemon:
                        member._effects = {'protect': 1}
                memory = NS(facts=lambda _: {'slots': [{'fake_out_eligible': not condition_failed}, {}]},
                            repeats=lambda *args: True)
                with patch.object(tactics, 'damage_profiles', return_value=zero):
                    record = tactics.describe_action_tactics(b, memory=memory)
                action = move_action(0, 1) if condition_failed else move_action(0, 0)
                self.assertEqual(feature(record, action, 0, 'known_immunity'), 0)
                self.assertEqual(feature(record, action, 0, 'repeat_immunity'), 0)
                self.assertTrue(record['reasons'][(0, action)])
                self.assertTrue(all(row['reason'] == expected_reason
                                    for row in record['reasons'][(0, action)]))

    def test_spread_repeat_aggregates_without_last_target_overwriting_first(self):
        b = battle([mon('armarouge', ('expandingforce',)), mon('indeedeef', ('followme',))],
                   [mon('chiyu'), mon('incineroar')])
        b._fields = {'psychicterrain': 1}
        for remembered_species in ('chiyu', 'incineroar'):
            with self.subTest(remembered=remembered_species):
                tactics._CACHE.clear()
                memory = NS(facts=lambda _: {},
                            repeats=lambda battle, actor, move, target: target.species == remembered_species)
                record = tactics.describe_action_tactics(b, memory=memory)
                self.assertEqual(feature(record, move_action(0, 1), 0, 'repeat_immunity'), .5)

    def test_fully_immune_spread_repeat_from_real_public_protocol_memory(self):
        from decision_memory import DecisionMemory
        b = battle([mon('armarouge', ('expandingforce',)), mon('indeedeef', ('followme',))],
                   [mon('chiyu'), mon('incineroar')])
        b._fields = {'psychicterrain': 1}
        memory = DecisionMemory()
        lines = ('|switch|p1a: Armarouge|Armarouge, L50|100/100\n'
                 '|switch|p1b: Indeedee|Indeedee-F, L50|100/100\n'
                 '|switch|p2a: Chi-Yu|Chi-Yu, L50|100/100\n'
                 '|switch|p2b: Incineroar|Incineroar, L50|100/100\n'
                 '|-fieldstart|move: Psychic Terrain\n|turn|1\n'
                 '|move|p1a: Armarouge|Expanding Force|p2a: Chi-Yu|[spread]\n'
                 '|-immune|p2a: Chi-Yu\n|-immune|p2b: Incineroar\n|upkeep\n|turn|2')
        memory.record([line.split('|') for line in lines.splitlines()])
        record = tactics.describe_action_tactics(b, memory=memory)
        action = move_action(0, 1)
        self.assertEqual(feature(record, action, 0, 'known_immunity'), .5)
        self.assertEqual(feature(record, action, 0, 'repeat_immunity'), .5)


if __name__ == '__main__':
    unittest.main()
