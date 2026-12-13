import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch

from poke_env.environment import Move

from max_damage_player import MaxDamageDoublesPlayer
from maxdamage_nochange import MaxDamageNoChangeDoublesPlayer
from test_max_damage_player import FakeBattle, FakePokemon


class NoChangePlayerTests(unittest.TestCase):
    def player(self):
        player = object.__new__(MaxDamageNoChangeDoublesPlayer)
        player.record_training_error = Mock()
        return player

    def test_zero_damage_keeps_a_move_with_bench_available(self):
        battle = FakeBattle()
        with patch("max_damage_player.estimate_damage_score", return_value=0):
            order = self.player().choose_move(battle)
            original = object.__new__(MaxDamageDoublesPlayer).choose_move(battle)
        for slot, part in enumerate((order.first_order, order.second_order)):
            self.assertIn(part.order, battle.available_moves[slot])
        self.assertIn(original.first_order.order, battle.available_switches[0])
        self.assertTrue(battle.available_switches[0])

    def test_positive_damage_selection_is_unchanged(self):
        battle = FakeBattle()
        expected = object.__new__(MaxDamageDoublesPlayer).choose_move(battle)
        actual = self.player().choose_move(battle)
        for selected, original in ((actual.first_order, expected.first_order),
                                   (actual.second_order, expected.second_order)):
            self.assertIs(selected.order, original.order)
            self.assertEqual(selected.move_target, original.move_target)

    def test_pivot_moves_are_not_chosen_even_with_highest_score(self):
        battle = FakeBattle()
        battle.active_pokemon[1] = None
        pivots = [Move(name, gen=9) for name in
                  ("uturn", "voltswitch", "flipturn", "partingshot", "batonpass")]
        stay = Move("tackle", gen=9)
        battle.available_moves = [pivots + [stay], []]
        with patch("max_damage_player.estimate_damage_score", return_value=1) as score:
            order = self.player().choose_move(battle)
        self.assertIs(order.first_order.order, stay)
        self.assertTrue(all(call.args[2] is stay for call in score.call_args_list))
        self.assertEqual(battle.available_moves[0], pivots + [stay])
        for _ in range(10):
            fallback = self.player().choose_random_doubles_move(battle)
            self.assertIs(fallback.first_order.order, stay)

    def test_scoring_failure_fallback_does_not_switch_or_hit_ally(self):
        battle = FakeBattle()
        battle.get_possible_showdown_targets = lambda move, mon: [-2, -1, 1, 2]
        with patch("max_damage_player.estimate_damage_score", side_effect=ValueError("test")):
            order = self.player().choose_move(battle)
        for slot, part in enumerate((order.first_order, order.second_order)):
            self.assertIn(part.order, battle.available_moves[slot])
            self.assertGreater(part.move_target, 0)

    def test_ko_replacement_still_picks_healthiest(self):
        battle = FakeBattle()
        battle.active_pokemon[0].fainted = True
        battle.force_switch = [True, False]
        order = self.player().choose_move(battle)
        self.assertEqual(order.first_order.order.species, "bench-high")
        self.assertIsNone(order.second_order)

    def test_two_ko_replacements_never_pick_same_bench(self):
        battle = FakeBattle()
        battle.force_switch = [True, True]
        shared = [FakePokemon("healthy", hp=1), FakePokemon("other", hp=0.5)]
        battle.available_switches = [shared, shared]
        order = self.player().choose_move(battle)
        self.assertIs(order.first_order.order, shared[0])
        self.assertIs(order.second_order.order, shared[1])
        for _ in range(10):
            fallback = self.player().choose_random_doubles_move(battle)
            self.assertIsNot(fallback.first_order.order, fallback.second_order.order)

    def test_one_remaining_bench_is_not_duplicated(self):
        battle = FakeBattle()
        battle.force_switch = [True, True]
        shared = [FakePokemon("last-bench")]
        battle.available_switches = [shared, shared]
        order = self.player().choose_move(battle)
        self.assertIs(order.first_order.order, shared[0])
        self.assertIsNone(order.second_order)

    def test_server_forced_live_replacement_is_serviced(self):
        battle = FakeBattle()
        battle.force_switch = [False, True]
        order = self.player().choose_move(battle)
        self.assertIsNone(order.first_order)
        self.assertEqual(order.second_order.order.species, "bench-right")

    def test_support_and_struggle_remain_legal(self):
        for name in ("helpinghand", "struggle"):
            with self.subTest(move=name):
                battle = FakeBattle()
                battle.active_pokemon[1] = None
                move = Move(name, gen=9)
                battle.available_moves = [[move], []]
                battle.get_possible_showdown_targets = lambda move, mon: [-2] if move.id == "helpinghand" else [1]
                order = self.player().choose_move(battle)
                self.assertIs(order.first_order.order, move)

    def test_only_pivots_fails_explicitly_instead_of_switching_or_passing(self):
        battle = FakeBattle()
        battle.active_pokemon[1] = None
        battle.available_moves = [[Move("uturn", gen=9)], []]
        with self.assertRaisesRegex(ValueError, "No legal non-switching move"):
            self.player().choose_move(battle)


class NoChangeRetryTests(unittest.IsolatedAsyncioTestCase):
    async def test_retry_uses_policy_and_never_server_default(self):
        player = object.__new__(MaxDamageNoChangeDoublesPlayer)
        player._trying_again = threading.Event()
        player.ps_client = Mock(send_message=AsyncMock())
        player.choose_move = Mock(return_value=Mock(message="/choose move tackle 1, pass"))
        player.choose_default_move = Mock(side_effect=AssertionError("policy bypass"))
        battle = FakeBattle()
        battle.battle_tag = "battle-nochange-retry"
        await player._handle_battle_request(battle, maybe_default_order=True)
        player.choose_move.assert_called_once_with(battle)
        player.ps_client.send_message.assert_awaited_once_with(
            "/choose move tackle 1, pass", battle.battle_tag
        )
        self.assertTrue(player._trying_again.is_set())


if __name__ == "__main__":
    unittest.main()
