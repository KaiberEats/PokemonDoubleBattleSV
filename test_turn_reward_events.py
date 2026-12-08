"""Regression tests for event attribution and reward-farming boundaries."""
import json
import unittest

from turn_reward_events import REWARD_CONFIG, TurnRewardLedger


class NoEffects:
    def __init__(self):
        self.messages = []
        self.turns = []

    def record(self, msg, turn):
        self.messages.append((msg, turn))

    def finish_turn(self, turn):
        self.turns.append(turn)
        return {}


def protocol(text):
    return [line.split("|") for line in text.strip().splitlines()]


def feed(ledger, text):
    ledger.record(protocol(text))


def start(role="p1"):
    ledger = TurnRewardLedger(role, NoEffects())
    feed(ledger, """|switch|p1a: A|Flutter Mane, L50|100/100
|switch|p1b: B|Landorus, L50|100/100
|switch|p2a: X|Urshifu, L50|100/100
|switch|p2b: Y|Rillaboom, L50|100/100
|turn|1""")
    return ledger


def finish_turn(ledger, next_turn=2):
    feed(ledger, f"|upkeep\n|turn|{next_turn}")
    rows = ledger.flush()
    return rows[-1]


class LedgerTests(unittest.TestCase):
    def test_health_damage_faint_roles_and_final_flush(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Moonblast|p2a: X
|-damage|p2a: X|50/100
|move|p2a: X|Surging Strikes|p1b: B
|-damage|p1b: B|70/100
|-damage|p1b: B|40/100
|-damage|p1b: B|10/100
|move|p1b: B|Earthquake|p2a: X
|-damage|p2a: X|0 fnt
|faint|p2a: X
|-damage|p2b: Y|75/100
|-damage|p1a: A|80/100
|win|Learner""")
        row = ledger.flush()[0]
        self.assertAlmostEqual(row["raw_parts"]["damage_enemy"], .05)
        self.assertAlmostEqual(row["raw_parts"]["damage_own"], -.018)
        self.assertAlmostEqual(row["raw_parts"]["damage_ally"], -.024)
        self.assertAlmostEqual(row["raw_parts"]["ko_enemy"], .08)
        self.assertEqual(ledger.flush(final=True), [])
        json.dumps(row)

    def test_p2_uses_its_own_role(self):
        ledger = start("p2")
        feed(ledger, """|move|p2a: X|Waterfall|p1a: A
|-damage|p1a: A|0 fnt
|faint|p1a: A
|move|p2b: Y|Wood Hammer|p2a: X
|-damage|p2a: X|50/100
|win|Learner""")
        row = ledger.flush()[0]
        self.assertAlmostEqual(row["raw_parts"]["damage_enemy"], .04)
        self.assertAlmostEqual(row["raw_parts"]["ko_enemy"], .08)
        self.assertAlmostEqual(row["raw_parts"]["damage_ally"], -.06)

    def test_split_batch_and_no_duplicate_flush(self):
        ledger = start()
        feed(ledger, "|move|p1a: A|Moonblast|p2a: X")
        self.assertEqual(ledger.flush(), [])
        feed(ledger, "|-damage|p2a: X|50/100")
        self.assertEqual(ledger.flush(), [])
        row = finish_turn(ledger)
        self.assertAlmostEqual(row["reward"], .02)
        self.assertEqual(ledger.flush(), [])
        self.assertEqual(ledger.effects.turns, [1])
        rows = ledger.flush(final=True)
        self.assertEqual([r["turn"] for r in rows], [2])
        self.assertEqual(ledger.flush(final=True), [])

    def test_damage_frontier_never_refills_with_healing_or_switch(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Moonblast|p2a: X
|-damage|p2a: X|50/100
|move|p2a: X|Recover|p2a: X
|-heal|p2a: X|100/100
|upkeep
|turn|2
|switch|p2a: Y|Rillaboom, L50|100/100
|switch|p2b: X|Urshifu, L50|100/100
|move|p1a: A|Moonblast|p2b: X
|-damage|p2b: X|50/100
|upkeep
|turn|3
|move|p1a: A|Moonblast|p2b: X
|-damage|p2b: X|0 fnt
|faint|p2b: X
|win|Learner""")
        rows = ledger.flush()
        self.assertAlmostEqual(sum(r["raw_parts"].get("damage_enemy", 0) for r in rows), .04)
        self.assertAlmostEqual(rows[1]["raw_parts"].get("damage_enemy", 0), 0)
        self.assertAlmostEqual(rows[2]["raw_parts"]["damage_enemy"], .02)

    def test_opponent_recoil_and_weather_lower_frontier_without_credit(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Moonblast|p2b: Y
|-damage|p2b: Y|90/100
|-damage|p2a: X|60/100|[from] recoil
|-weather|Sandstorm|[upkeep]
|-damage|p2a: X|50/100|[from] Sandstorm
|upkeep
|turn|2
|move|p1a: A|Moonblast|p2a: X
|-damage|p2a: X|40/100
|win|Learner""")
        rows = ledger.flush()
        self.assertAlmostEqual(sum(r["raw_parts"].get("damage_enemy", 0) for r in rows), .008)

    def test_confirmed_poison_credit_but_no_unknown_status_credit(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Toxic|p2a: X
|-status|p2a: X|tox
|move|p2b: Y|Protect|p2b: Y
|-singleturn|p2b: Y|Protect
|-damage|p2a: X|90/100|[from] psn
|-damage|p2b: Y|90/100|[from] brn
|upkeep
|turn|2""")
        row = ledger.flush()[0]
        self.assertAlmostEqual(row["raw_parts"]["damage_enemy"], .004)

    def test_healing_only_opponent_caused_debt_and_lifetime_one_hp(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Earthquake|p2a: X
|-damage|p1b: B|50/100
|move|p1b: B|Recover|p1b: B
|-heal|p1b: B|100/100
|move|p2a: X|Waterfall|p1b: B
|-damage|p1b: B|50/100
|move|p1b: B|Recover|p1b: B
|-heal|p1b: B|100/100
|upkeep
|turn|2
|move|p2a: X|Waterfall|p1b: B
|-damage|p1b: B|20/100
|move|p1b: B|Recover|p1b: B
|-heal|p1b: B|100/100
|upkeep
|turn|3
|move|p2a: X|Waterfall|p1b: B
|-damage|p1b: B|20/100
|move|p1b: B|Recover|p1b: B
|-heal|p1b: B|100/100
|win|Learner""")
        rows = ledger.flush()
        self.assertAlmostEqual(sum(r["raw_parts"].get("heal_own", 0) for r in rows), .02)
        self.assertAlmostEqual(rows[0]["raw_parts"]["heal_own"], .01)
        self.assertAlmostEqual(rows[1]["raw_parts"]["heal_own"], .01)
        self.assertNotIn("heal_own", rows[2]["raw_parts"])

    def test_recoil_and_self_status_never_create_heal_debt(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Flare Blitz|p2a: X
|-damage|p2a: X|80/100
|-damage|p1a: A|80/100|[from] recoil
|-status|p1a: A|brn|[from] item: Flame Orb
|-damage|p1a: A|70/100|[from] brn
|move|p1b: B|Pollen Puff|p1a: A
|-heal|p1a: A|100/100
|win|Learner""")
        row = ledger.flush()[0]
        self.assertNotIn("heal_own", row["raw_parts"])
        self.assertNotIn("damage_ally", row["raw_parts"])

    def test_opponent_poison_creates_heal_debt(self):
        ledger = start()
        feed(ledger, """|move|p2a: X|Toxic|p1a: A
|-status|p1a: A|tox
|upkeep
|-damage|p1a: A|80/100|[from] psn
|turn|2
|move|p1b: B|Pollen Puff|p1a: A
|-heal|p1a: A|100/100
|win|Learner""")
        rows = ledger.flush()
        self.assertAlmostEqual(rows[-1]["raw_parts"]["heal_own"], .004)

    def test_ally_healing_does_not_offset_repeated_ally_damage_penalty(self):
        ledger = start()
        for turn in range(1, 4):
            feed(ledger, """|move|p1a: A|Earthquake|p2a: X
|-damage|p1b: B|50/100
|move|p1b: B|Recover|p1b: B
|-heal|p1b: B|100/100""")
            feed(ledger, f"|upkeep\n|turn|{turn + 1}")
        rows = ledger.flush()
        self.assertAlmostEqual(sum(r["raw_parts"]["damage_ally"] for r in rows), -.18)
        self.assertTrue(all("heal_own" not in r["raw_parts"] for r in rows))

    def test_actual_beneficial_trigger_exempt_but_no_exemption_on_ko(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Ice Shard|p1b: B
|-damage|p1b: B|90/100
|-enditem|p1b: B|Weakness Policy
|-boost|p1b: B|atk|2|[from] item: Weakness Policy
|upkeep
|turn|2
|move|p1a: A|Ice Shard|p1b: B
|-damage|p1b: B|0 fnt
|-boost|p1b: B|atk|1|[from] ability: Justified
|faint|p1b: B
|win|Opponent""")
        rows = ledger.flush()
        self.assertNotIn("damage_ally", rows[0]["raw_parts"])
        self.assertEqual(rows[0]["counts"]["beneficial_ally_hit_exempted"], 1)
        self.assertAlmostEqual(rows[1]["raw_parts"]["damage_ally"], -.108)
        self.assertAlmostEqual(rows[1]["raw_parts"]["ko_own"], -.08)

    def test_failure_once_per_attack_and_split_messages(self):
        ledger = start()
        feed(ledger, "|move|p1a: A|Earth Power|p2a: X")
        feed(ledger, "|-immune|p2a: X")
        feed(ledger, "|-fail|p2a: X")
        row = finish_turn(ledger)
        self.assertAlmostEqual(row["raw_parts"]["avoidable_failure"], -.01)

    def test_switch_immunity_and_weather_residual_not_false_failure(self):
        ledger = start()
        feed(ledger, """|switch|p2a: X|Landorus, L50|100/100
|move|p1a: A|Earth Power|p2a: X
|-immune|p2a: X
|move|p1b: B|Moonblast|p2b: Y
|-damage|p2b: Y|70/100
|-weather|Sandstorm|[upkeep]
|-immune|p2b: Y|[from] Sandstorm
|upkeep
|turn|2""")
        row = ledger.flush()[0]
        self.assertNotIn("avoidable_failure", row["raw_parts"])

    def test_no_failure_if_same_move_affected_an_enemy(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Dazzling Gleam|p2a: X
|-damage|p2a: X|60/100
|-fail|p2b: Y
|-immune|p2b: Y
|upkeep
|turn|2""")
        row = ledger.flush()[0]
        self.assertNotIn("avoidable_failure", row["raw_parts"])

    def test_protect_is_small_once_and_miss_cant_notarget_ignored(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Moonblast|p2a: X
|-activate|p2a: X|move: Protect
|-activate|p2a: X|move: Protect
|-fail|p2a: X
|move|p1b: B|Rock Slide|p2a: X
|-miss|p1b: B|p2a: X
|cant|p1b: B|par
|-fail|p1b: B
|-notarget|p1a: A
|upkeep
|turn|2""")
        row = ledger.flush()[0]
        self.assertAlmostEqual(row["raw_parts"]["protect_blocked"], -.003)
        self.assertNotIn("avoidable_failure", row["raw_parts"])

    def test_revival_never_renews_ko_or_damage_credit(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Moonblast|p2a: X
|-damage|p2a: X|0 fnt
|faint|p2a: X
|upkeep
|turn|2
|-heal|p2a: X|50/100|[from] move: Revival Blessing
|move|p1a: A|Moonblast|p2a: X
|-damage|p2a: X|0 fnt
|faint|p2a: X
|win|Learner""")
        rows = ledger.flush()
        self.assertAlmostEqual(sum(r["raw_parts"].get("ko_enemy", 0) for r in rows), .08)
        self.assertAlmostEqual(sum(r["raw_parts"].get("damage_enemy", 0) for r in rows), .04)

    def test_pain_split_health_sync_cannot_farm(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Pain Split|p2a: X
|-sethp|p1a: A|50/100|p2a: X|50/100
|move|p1b: B|Pollen Puff|p1a: A
|-heal|p1a: A|100/100
|upkeep
|turn|2""")
        row = ledger.flush()[0]
        self.assertNotIn("damage_enemy", row["raw_parts"])
        self.assertNotIn("heal_own", row["raw_parts"])

    def test_budgets_non_refundable_and_per_turn_clip(self):
        class Effects(NoEffects):
            def finish_turn(self, turn):
                return {"test_positive": 1.0} if turn % 2 else {"test_negative": -1.0}
        ledger = TurnRewardLedger("p1", Effects())
        feed(ledger, "|turn|1")
        for turn in range(2, 10):
            feed(ledger, f"|turn|{turn}")
        rows = ledger.flush(final=True)
        self.assertTrue(all(abs(r["reward"]) <= .2 + 1e-12 for r in rows))
        self.assertAlmostEqual(rows[-1]["positive_spent"], .5)
        self.assertAlmostEqual(rows[-1]["negative_spent"], .5)
        self.assertEqual(rows[-1]["reward"], 0.0)
        self.assertTrue(rows[-1]["capped"])
        self.assertTrue(all(b["positive_spent"] >= a["positive_spent"] for a, b in zip(rows, rows[1:])))
        self.assertTrue(all(b["negative_spent"] >= a["negative_spent"] for a, b in zip(rows, rows[1:])))

    def test_multiko_turn_keeps_uncapped_audit(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Earthquake|p2a: X
|-damage|p2a: X|0 fnt
|faint|p2a: X
|-damage|p2b: Y|0 fnt
|faint|p2b: Y
|win|Learner""")
        row = ledger.flush()[0]
        self.assertAlmostEqual(row["raw_total"], .24)
        self.assertAlmostEqual(row["reward"], .2)
        self.assertAlmostEqual(row["positive_spent"], .2)
        self.assertTrue(row["capped"])

    def test_invalid_role_and_unknown_hp_no_speculative_damage(self):
        with self.assertRaises(ValueError):
            TurnRewardLedger("other", NoEffects())
        ledger = TurnRewardLedger("p1", NoEffects())
        feed(ledger, """|turn|1
|move|p1a: A|Moonblast|p2a: X
|-damage|p2a: X|30/100
|-damage|p2a: X|20/100
|win|Learner""")
        self.assertAlmostEqual(ledger.flush()[0]["raw_parts"]["damage_enemy"], .004)

    def test_unknown_then_known_ability_immunity(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Earth Power|p2a: X
|-immune|p2a: X|[from] ability: Levitate
|upkeep
|turn|2
|move|p1a: A|Earth Power|p2a: X
|-immune|p2a: X|[from] ability: Levitate
|win|Learner""")
        rows = ledger.flush()
        self.assertNotIn("avoidable_failure", rows[0]["raw_parts"])
        self.assertAlmostEqual(rows[1]["raw_parts"]["avoidable_failure"], -.01)

    def test_probabilistic_protect_failure_and_miss_do_not_get_avoidable_penalty(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Protect|p1a: A
|-fail|p1a: A
|move|p1b: B|Rock Slide|p2a: X
|-miss|p1b: B|p2a: X
|-fail|p2a: X
|win|Learner""")
        self.assertNotIn("avoidable_failure", ledger.flush()[0]["raw_parts"])

    def test_named_residual_move_is_not_an_ally_direct_hit(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Protect|p1a: A
|-damage|p1b: B|80/100|[from] move: Salt Cure|[of] p1a: A
|win|Learner""")
        row = ledger.flush()[0]
        self.assertNotIn("damage_ally", row["raw_parts"])
        self.assertAlmostEqual(row["raw_parts"]["damage_own"], -.004)

    def test_same_component_signs_do_not_refill_gross_budgets(self):
        ledger = start()
        ledger._add("mixed", .1)
        ledger._add("mixed", -.1)
        row = finish_turn(ledger)
        self.assertAlmostEqual(row["reward"], 0)
        self.assertAlmostEqual(row["positive_spent"], .1)
        self.assertAlmostEqual(row["negative_spent"], .1)
        self.assertAlmostEqual(row["raw_positive_parts"]["mixed"], .1)
        self.assertAlmostEqual(row["raw_negative_parts"]["mixed"], -.1)

    def test_beneficial_trigger_without_actual_positive_boost_not_exempt(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Ice Shard|p1b: B
|-damage|p1b: B|90/100
|-ability|p1b: B|Stamina
|-boost|p1b: B|def|0
|move|p1a: A|Ice Shard|p1b: B
|-damage|p1b: B|80/100
|-enditem|p1b: B|Weakness Policy
|win|Learner""")
        row = ledger.flush()[0]
        self.assertAlmostEqual(row["raw_parts"]["damage_ally"], -.024)
        self.assertNotIn("beneficial_ally_hit_exempted", row["counts"])

    def test_multihit_exempts_only_hits_with_real_boost(self):
        ledger = start()
        feed(ledger, """|move|p1a: A|Beat Up|p1b: B
|-damage|p1b: B|90/100
|-ability|p1b: B|Justified
|-boost|p1b: B|atk|1
|-damage|p1b: B|80/100
|-ability|p1b: B|Justified
|-boost|p1b: B|atk|0
|win|Learner""")
        row = ledger.flush()[0]
        self.assertAlmostEqual(row["raw_parts"]["damage_ally"], -.012)
        self.assertEqual(row["counts"]["beneficial_ally_hit_exempted"], 1)

    def test_config_is_json_serializable(self):
        json.dumps(REWARD_CONFIG)


if __name__ == "__main__":
    unittest.main()
