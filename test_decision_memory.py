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

    def test_unrelated_roost_start_and_expiry_keep_other_pair_immunity(self):
        record(self.memory, IMMUNE+"\n|move|p2b: Land|Roost|p2b: Land\n"
                            "|-singleturn|p2b: Land|move: Roost")
        self.assertTrue(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
        record(self.memory, "|upkeep\n|turn|2")
        self.battle.turn = 2
        self.assertTrue(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))

    def test_participant_roost_start_and_expiry_invalidate_its_immunity(self):
        for participant in ("p1a: Hands", "p2a: Gold"):
            with self.subTest(participant=participant):
                memory = DecisionMemory()
                record(memory, INITIAL+"\n"+IMMUNE+
                       f"\n|move|{participant}|Roost|{participant}\n"
                       f"|-singleturn|{participant}|move: Roost")
                self.assertFalse(memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
                record(memory, IMMUNE)
                self.assertTrue(memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
                record(memory, "|upkeep\n|turn|2")
                next_battle = battle(2)
                self.assertFalse(memory.repeats(next_battle, "p1a: Hands", "drainpunch", "p2a: Gold"))

    def test_own_redirect_start_and_expiry_refresh_cache_without_forgetting_pair(self):
        for redirect in ("Follow Me", "Rage Powder", "Spotlight"):
            for expiry in ("|upkeep\n|turn|2", "|turn|2"):
                with self.subTest(redirect=redirect, expiry=expiry):
                    memory = DecisionMemory()
                    record(memory, INITIAL+"\n"+IMMUNE)
                    revision = memory.board_revision
                    record(memory, f"|move|p1b: Bird|{redirect}|p1b: Bird\n"
                                   f"|-singleturn|p1b: Bird|move: {redirect}")
                    self.assertGreater(memory.board_revision, revision)
                    self.assertTrue(memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
                    record(memory, expiry)
                    self.assertTrue(memory.repeats(battle(2), "p1a: Hands", "drainpunch", "p2a: Gold"))
                    self.assertIsNone(memory.facts(battle(2))["redirection"]["p1"])

    def test_311621_follow_me_does_not_erase_expanding_force_outcome_each_upkeep(self):
        memory = DecisionMemory()
        record(memory, "|switch|p1a: Armarouge|Armarouge, L50|192/192\n"
                       "|switch|p1b: Indeedee|Indeedee-F, L50|177/177\n"
                       "|switch|p2a: Chien-Pao|Chien-Pao, L50|100/100\n"
                       "|turn|3\n|move|p1b: Indeedee|Follow Me|p1b: Indeedee\n"
                       "|-singleturn|p1b: Indeedee|move: Follow Me\n"
                       "|move|p2a: Chien-Pao|Ice Spinner|p1b: Indeedee\n"
                       "|-damage|p1b: Indeedee|2/177\n"
                       "|-fieldend|move: Psychic Terrain\n"
                       "|move|p1a: Armarouge|Expanding Force|p2a: Chien-Pao\n"
                       "|-immune|p2a: Chien-Pao")
        state = NS(turn=3, player_role="p1",
                   active_pokemon=[NS(species="armarouge"), NS(species="indeedeef")],
                   opponent_active_pokemon=[NS(species="chienpao"), None])
        for turn in range(4, 8):
            record(memory, f"|upkeep\n|turn|{turn}")
            state.turn = turn
            self.assertTrue(memory.repeats(state, state.active_pokemon[0], "expandingforce",
                                           state.opponent_active_pokemon[0]))
            record(memory, "|move|p1b: Indeedee|Follow Me|p1b: Indeedee\n"
                           "|-singleturn|p1b: Indeedee|move: Follow Me\n"
                           "|move|p2a: Chien-Pao|Sucker Punch||[still]\n"
                           "|-fail|p2a: Chien-Pao")
            self.assertTrue(memory.repeats(state, "p1a: Armarouge", "expandingforce", "p2a: Chien-Pao"))

    def test_unrelated_partner_changes_keep_exact_immunity_but_refresh_revision(self):
        changes = ("|switch|p1b: Other|Arcanine, L50|100/100",
                   "|faint|p1b: Bird",
                   "|-item|p1b: Bird|Safety Goggles",
                   "|-enditem|p1b: Bird|Air Balloon",
                   "|-ability|p1b: Bird|Intimidate",
                   "|-endability|p1b: Bird|Drizzle",
                   "|-activate|p1b: Bird|ability: Stamina",
                   "|-status|p1b: Bird|brn",
                   "|-curestatus|p1b: Bird|brn",
                   "|-boost|p1b: Bird|atk|1",
                   "|-unboost|p1b: Bird|spd|1",
                   "|-start|p1b: Bird|typechange|Normal",
                   "|-sidestart|p1: Player|Safeguard",
                   "|-sidestart|p1: Player|Tailwind",
                   "|-sideend|p2: Opponent|Reflect")
        for change in changes:
            with self.subTest(change=change):
                memory = DecisionMemory()
                record(memory, INITIAL+"\n"+IMMUNE)
                revision = memory.board_revision
                record(memory, change)
                self.assertGreater(memory.board_revision, revision)
                self.assertTrue(memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))

    def test_participant_change_drops_only_entries_involving_that_identity(self):
        second = "|move|p2b: Land|Earthquake|p1b: Bird\n|-immune|p1b: Bird"
        record(self.memory, IMMUNE+"\n"+second+
               "\n|-enditem|p1a: Hands|Assault Vest")
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
        self.assertTrue(self.memory.repeats(self.battle, "p2b: Land", "earthquake", "p1b: Bird"))

    def test_target_side_protection_changes_invalidate_only_receiving_side(self):
        second = "|move|p2b: Land|Earthquake|p1b: Bird\n|-immune|p1b: Bird"
        record(self.memory, IMMUNE+"\n"+second+
               "\n|-sidestart|p2: Opponent|Safeguard")
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
        self.assertTrue(self.memory.repeats(self.battle, "p2b: Land", "earthquake", "p1b: Bird"))

    def test_participant_source_changes_and_global_fields_still_forget_immunity(self):
        for change in ("|-ability|p1a: Hands|Mold Breaker",
                       "|-endability|p2a: Gold|Levitate",
                       "|-start|p2a: Gold|Gastro Acid",
                       "|-end|p2a: Gold|typechange",
                       "|-item|p2a: Gold|Air Balloon",
                       "|-fieldstart|move: Gravity",
                       "|-fieldend|move: Gravity",
                       "|-weather|none"):
            with self.subTest(change=change):
                memory = DecisionMemory()
                record(memory, INITIAL+"\n"+IMMUNE+"\n"+change)
                self.assertFalse(memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))

    def test_known_third_party_aura_reveal_loss_switch_and_faint_forget_immunity(self):
        for aura in ("Neutralizing Gas", "Queenly Majesty", "Armor Tail", "Dazzling",
                     "Cloud Nine", "Air Lock", "Primordial Sea"):
            for change in (f"|-endability|p1b: Bird|{aura}",
                           "|-ability|p1b: Bird|Intimidate",
                           "|switch|p1b: Other|Arcanine, L50|100/100",
                           "|faint|p1b: Bird"):
                with self.subTest(aura=aura, change=change):
                    memory = DecisionMemory()
                    record(memory, INITIAL+"\n"+IMMUNE+f"\n|-ability|p1b: Bird|{aura}")
                    self.assertFalse(memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
                    record(memory, IMMUNE+"\n"+change)
                    self.assertFalse(memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))

    def test_ordinary_ability_activation_reveal_keeps_just_observed_immunity(self):
        record(self.memory, IMMUNE+"\n|-activate|p2a: Gold|ability: Levitate")
        self.assertTrue(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))
        record(self.memory, "|-ability|p2a: Gold|Mummy")
        self.assertFalse(self.memory.repeats(self.battle, "p1a: Hands", "drainpunch", "p2a: Gold"))

    def test_slot_swap_keeps_identity_memory_without_global_revision_equality(self):
        record(self.memory, IMMUNE)
        old_revision = self.memory.board_revision
        record(self.memory, "|swap|p1a: Hands|1")
        self.battle.active_pokemon.reverse()
        self.assertGreater(self.memory.board_revision, old_revision)
        self.assertTrue(self.memory.repeats(self.battle, self.battle.active_pokemon[1],
                                           "drainpunch", self.battle.opponent_active_pokemon[0]))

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
