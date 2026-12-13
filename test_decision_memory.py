import json
import unittest
from types import SimpleNamespace as NS

from decision_memory import DecisionMemory


def record(memory, text):
    memory.record([line.split("|") for line in text.splitlines()])


def battle(turn=1):
    a, b = NS(species="ironhands"), NS(species="pelipper")
    x, y = NS(species="gholdengo"), NS(species="landorustherian")
    return NS(turn=turn, player_role="p1", active_pokemon=[a, b],
              opponent_active_pokemon=[x, y])


INITIAL = ("|switch|p1a: Hands|Iron Hands, L50|100/100\n"
           "|switch|p1b: Bird|Pelipper, L50|100/100\n"
           "|switch|p2a: Gold|Gholdengo, L50|100/100\n"
           "|switch|p2b: Land|Landorus-Therian, L50|100/100\n|turn|1")
IMMUNE = "|move|p1a: Hands|Drain Punch|p2a: Gold\n|-immune|p2a: Gold"


class DecisionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.memory, self.battle = DecisionMemory(), battle()
        record(self.memory, INITIAL)

    def test_fake_out_first_turn_only_and_switch_reentry(self):
        self.assertTrue(self.memory.facts(self.battle)["slots"][0]["fake_out_eligible"])
        record(self.memory, "|turn|2")
        self.battle.turn = 2
        self.assertFalse(self.memory.facts(self.battle)["slots"][0]["fake_out_eligible"])
        record(self.memory, "|switch|p1a: Other|Arcanine, L50|100/100\n|upkeep\n"
                            "|turn|3\n|switch|p1a: Hands|Iron Hands, L50|100/100\n"
                            "|upkeep\n|turn|4")
        self.battle.turn = 4
        self.assertTrue(self.memory.facts(self.battle)["slots"][0]["fake_out_eligible"])

    def test_forced_replacement_before_turn_marker_is_eligible_next_turn(self):
        record(self.memory, "|faint|p1a: Hands\n"
                            "|switch|p1a: New|Hariyama, L50|100/100")
        self.battle.active_pokemon[0] = NS(species="hariyama")
        self.assertFalse(self.memory.facts(self.battle)["slots"][0]["fake_out_eligible"])
        record(self.memory, "|turn|2")
        self.battle.turn = 2
        self.assertTrue(self.memory.facts(self.battle)["slots"][0]["fake_out_eligible"])

    def test_missing_history_is_unknown_not_false(self):
        facts = DecisionMemory().facts(self.battle)
        self.assertIsNone(facts["slots"][0]["fake_out_eligible"])
        self.assertIsNone(facts["slots"][0]["protect_success_probability"])
        json.dumps(facts)

    def test_successful_guards_follow_three_power_odds_and_cap(self):
        for turn in range(1, 10):
            record(self.memory, f"|turn|{turn}\n|move|p1a: Hands|Protect|p1a: Hands\n"
                                "|-singleturn|p1a: Hands|Protect\n|upkeep")
            self.battle.turn = turn + 1
            record(self.memory, f"|turn|{turn + 1}")
            facts = self.memory.facts(self.battle)["slots"][0]
            self.assertEqual(facts["protect_streak"], turn)
            self.assertAlmostEqual(facts["protect_success_probability"], 1/(3**min(turn, 6)))

    def test_shared_stall_counter_detect_and_endure(self):
        record(self.memory, "|move|p1a: Hands|Detect|p1a: Hands\n"
                            "|-singleturn|p1a: Hands|Protect\n|turn|2\n"
                            "|move|p1a: Hands|Endure|p1a: Hands\n"
                            "|-singleturn|p1a: Hands|move: Endure\n|turn|3")
        self.battle.turn = 3
        self.assertAlmostEqual(self.memory.facts(self.battle)["slots"][0]["protect_success_probability"], 1/9)

    def test_wide_and_quick_guard_raise_later_protect_counter(self):
        record(self.memory, "|move|p1a: Hands|Wide Guard|p1a: Hands\n"
                            "|-singleturn|p1a: Hands|Wide Guard\n|turn|2\n"
                            "|move|p1a: Hands|Quick Guard|p1a: Hands\n"
                            "|-singleturn|p1a: Hands|Quick Guard\n|turn|3")
        self.battle.turn = 3
        self.assertAlmostEqual(self.memory.facts(self.battle)["slots"][0]["protect_success_probability"], 1/9)

    def test_failure_non_guard_or_missing_turn_reset_guard_odds(self):
        for reset in ("|move|p1a: Hands|Protect|p1a: Hands\n|-fail|p1a: Hands",
                      "|move|p1a: Hands|Drain Punch|p2a: Gold",
                      "|cant|p1a: Hands|par"):
            memory = DecisionMemory()
            record(memory, INITIAL)
            record(memory, "|move|p1a: Hands|Protect|p1a: Hands\n"
                           "|-singleturn|p1a: Hands|Protect\n|turn|2\n"+reset+"\n|turn|3")
            self.battle.turn = 3
            self.assertEqual(memory.facts(self.battle)["slots"][0]["protect_success_probability"], 1.)
        self.memory = DecisionMemory()
        record(self.memory, INITIAL+"\n|move|p1a: Hands|Protect|p1a: Hands\n"
               "|-singleturn|p1a: Hands|Protect\n|turn|2\n|turn|3")
        self.assertEqual(self.memory.facts(self.battle)["slots"][0]["protect_success_probability"], 1.)

    def test_duplicate_switch_and_guard_confirmation_do_not_double_count(self):
        revision = self.memory.board_revision
        record(self.memory, INITIAL.splitlines()[0])
        self.assertEqual(revision, self.memory.board_revision)
        record(self.memory, "|move|p1a: Hands|Protect|p1a: Hands\n"
                            "|-singleturn|p1a: Hands|Protect\n"
                            "|-singleturn|p1a: Hands|Protect\n|turn|2")
        self.battle.turn = 2
        self.assertEqual(self.memory.facts(self.battle)["slots"][0]["protect_streak"], 1)

    def test_observed_immune_exact_actor_move_target_repeats_across_turns(self):
        record(self.memory, IMMUNE+"\n|upkeep\n|turn|2")
        self.battle.turn = 2
        self.assertTrue(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
        self.assertTrue(self.memory.repeats(self.battle, self.battle.active_pokemon[0],
                                           "drainpunch", self.battle.opponent_active_pokemon[0]))
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "wildcharge", "p2a: Gold"))
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2b: Land"))
        json.dumps(self.memory.facts(self.battle))

    def test_unknown_immunity_cannot_be_known_before_public_outcome(self):
        record(self.memory, "|move|p1a: Hands|Drain Punch|p2a: Gold")
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
        record(self.memory, "|-immune|p2a: Gold")
        self.assertTrue(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))

    def test_failure_or_protect_block_does_not_become_known_immunity(self):
        record(self.memory, "|move|p1a: Hands|Drain Punch|p2a: Gold\n"
                            "|-activate|p2a: Gold|move: Protect\n"
                            "|move|p1a: Hands|Fake Out|p2a: Gold\n|-fail|p1a: Hands")
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "fakeout", "p2a: Gold"))
        row = self.memory.facts(self.battle)["recent_results"][-1]
        self.assertEqual((row["result"], row["move"], row["target"]), ("fail", "fakeout", "p2:gold"))

    def test_relevant_changes_invalidate_observed_immunity(self):
        for change in ("|switch|p2a: New|Arcanine, L50|100/100",
                       "|-ability|p2a: Gold|Levitate",
                       "|-enditem|p2a: Gold|Air Balloon",
                       "|-fieldstart|move: Psychic Terrain",
                       "|-fieldend|move: Psychic Terrain",
                       "|-start|p2a: Gold|typechange|Normal",
                       "|-formechange|p2a: Gold|Gholdengo",
                       "|-weather|RainDance",
                       "|-terastallize|p2a: Gold|Normal"):
            memory = DecisionMemory()
            record(memory, INITIAL+"\n"+IMMUNE+"\n"+change)
            self.assertFalse(memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"), change)

    def test_hp_and_weather_upkeep_do_not_erase_type_immunity(self):
        record(self.memory, IMMUNE+"\n|-damage|p1b: Bird|50/100|[from] brn\n"
                            "|-weather|RainDance|[upkeep]\n|upkeep\n|turn|2")
        self.battle.turn = 2
        self.assertTrue(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))

    def test_form_change_preserves_actor_identity_but_invalidates_immunity(self):
        record(self.memory, IMMUNE)
        actor = self.memory.facts(self.battle)["slots"][0]["actor"]
        record(self.memory, "|-formechange|p1a: Hands|Iron Hands")
        self.assertEqual(self.memory.facts(self.battle)["slots"][0]["actor"], actor)
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))

    def test_faint_and_slot_swap_do_not_confuse_identity(self):
        record(self.memory, "|swap|p1a: Hands|1")
        self.battle.active_pokemon.reverse()
        self.assertEqual(self.memory.facts(self.battle)["slots"][1]["actor"], "p1:hands")
        record(self.memory, "|faint|p1b: Hands")
        self.battle.active_pokemon[1] = None
        self.assertIsNone(self.memory.facts(self.battle)["slots"][1]["actor"])

    def test_redirection_and_field_loss_are_public_and_expire(self):
        record(self.memory, "|move|p2a: Gold|Follow Me|p2a: Gold\n"
                            "|-singleturn|p2a: Gold|move: Follow Me\n"
                            "|move|p1b: Bird|Ice Spinner|p2b: Land\n"
                            "|-fieldend|move: Psychic Terrain")
        facts = self.memory.facts(self.battle)
        self.assertEqual(facts["redirection"]["p2"], "p2:gold")
        self.assertEqual(facts["recent_results"][-1]["result"], "field_end")
        record(self.memory, "|upkeep\n|turn|2")
        self.battle.turn = 2
        self.assertIsNone(self.memory.facts(self.battle)["redirection"]["p2"])

    def test_roost_start_and_expiry_invalidate_immunity(self):
        record(self.memory, IMMUNE+"\n|move|p2b: Land|Roost|p2b: Land\n"
                            "|-singleturn|p2b: Land|move: Roost")
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
        record(self.memory, IMMUNE)
        self.assertTrue(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
        record(self.memory, "|upkeep\n|turn|2")
        self.battle.turn = 2
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))

    def test_miss_target_and_public_fail_reason_are_retained(self):
        record(self.memory, "|move|p1a: Hands|Wild Charge|p2b: Land\n"
                            "|-miss|p1a: Hands|p2b: Land")
        row = self.memory.facts(self.battle)["recent_results"][-1]
        self.assertEqual((row["result"], row["target"]), ("miss", "p2:land"))

    def test_stale_battle_cannot_read_future_facts(self):
        record(self.memory, "|turn|2\n"+IMMUNE)
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
        facts = self.memory.facts(self.battle)
        self.assertIsNone(facts["slots"][0]["actor"])
        self.assertFalse(facts["recent_results"])

    def test_memory_bounded_and_battle_scoped(self):
        for turn in range(1, 300):
            record(self.memory, f"|turn|{turn}\n|move|p1a: Hands|Drain Punch|p2a: Gold\n"
                                "|-immune|p2a: Gold")
        self.battle.turn = 299
        self.assertLessEqual(len(self.memory.facts(self.battle)["recent_results"]), 24)
        self.assertLessEqual(len(self.memory._immune), 96)
        self.assertFalse(DecisionMemory().repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))


if __name__ == "__main__":
    unittest.main()
