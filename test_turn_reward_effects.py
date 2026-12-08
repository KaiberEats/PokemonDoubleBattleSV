import unittest
from types import SimpleNamespace

from turn_reward_effects import EFFECT_REWARD_CONFIG, TurnEffectTracker


class TurnEffectTests(unittest.TestCase):
    def make(self, own="Torkoal", enemy="Flutter Mane", role="p1"):
        tracker = TurnEffectTracker(role)
        other = tracker.other
        tracker.record(["", "switch", role + "a: Own", own + ", L50", "100/100"], 0)
        tracker.record(["", "switch", other + "a: Foe", enemy + ", L50", "100/100"], 0)
        tracker.finish_turn(0)
        return tracker

    def move(self, tracker, name, *, own=True, turn=1):
        role = tracker.role if own else tracker.other
        tracker.record(["", "move", role + "a: " + ("Own" if own else "Foe"), name,
                        tracker.other + "a: Foe"], turn)

    def test_trick_room_rewards_only_beneficial_order_and_once(self):
        tracker = self.make()
        self.move(tracker, "Trick Room")
        tracker.record(["", "-fieldstart", "move: Trick Room", "[of] p1a: Own"], 1)
        self.assertAlmostEqual(tracker.finish_turn(1)["trick_room"], .02)
        tracker.record(["", "-fieldend", "move: Trick Room"], 2)
        tracker.finish_turn(2)
        self.move(tracker, "Trick Room", turn=3)
        tracker.record(["", "-fieldstart", "move: Trick Room", "[of] p1a: Own"], 3)
        self.assertNotIn("trick_room", tracker.finish_turn(3))

    def test_fast_team_does_not_get_blind_room_reward(self):
        tracker = self.make("Flutter Mane", "Torkoal")
        self.move(tracker, "Trick Room")
        tracker.record(["-fieldstart", "move: Trick Room", "[of] p1a: Own"], 1)
        self.assertNotIn("trick_room", tracker.finish_turn(1))

    def test_same_turn_double_toggle_neither_pays_nor_penalizes(self):
        tracker = self.make()
        self.move(tracker, "Trick Room")
        tracker.record(["-fieldstart", "move: Trick Room", "[of] p1a: Own"], 1)
        self.move(tracker, "Trick Room")
        tracker.record(["-fieldend", "move: Trick Room", "[of] p1a: Own"], 1)
        self.assertNotIn("trick_room", tracker.finish_turn(1))

    def test_harmful_room_cancellation_penalty_and_beneficial_cancellation(self):
        tracker = self.make()
        self.move(tracker, "Trick Room", own=False)
        tracker.record(["-fieldstart", "move: Trick Room", "[of] p2a: Foe"], 1)
        tracker.finish_turn(1)
        self.move(tracker, "Trick Room", turn=2)
        tracker.record(["-fieldend", "move: Trick Room", "[of] p1a: Own"], 2)
        self.assertAlmostEqual(tracker.finish_turn(2)["trick_room"], -.01)
        fast = self.make("Flutter Mane", "Torkoal")
        self.move(fast, "Trick Room", own=False)
        fast.record(["-fieldstart", "move: Trick Room", "[of] p2a: Foe"], 1)
        fast.finish_turn(1)
        self.move(fast, "Trick Room", turn=2)
        fast.record(["-fieldend", "move: Trick Room", "[of] p1a: Own"], 2)
        self.assertGreater(fast.finish_turn(2)["trick_room"], 0)

    def test_natural_room_expiry_after_own_attack_is_not_cancellation(self):
        tracker = self.make()
        self.move(tracker, "Trick Room")
        tracker.record(["-fieldstart", "move: Trick Room", "[of] p1a: Own"], 1)
        tracker.finish_turn(1)
        self.move(tracker, "Flamethrower", turn=5)
        tracker.record(["-fieldend", "move: Trick Room"], 5)
        self.assertNotIn("trick_room", tracker.finish_turn(5))

    def test_failed_cancel_followed_by_natural_expiry_is_not_cancellation(self):
        tracker = self.make()
        self.move(tracker, "Trick Room")
        tracker.record(["-fieldstart", "move: Trick Room", "[of] p1a: Own"], 1)
        tracker.finish_turn(1)
        self.move(tracker, "Trick Room", turn=5)
        tracker.record(["-fail", "p1a: Own"], 5)
        tracker.record(["-fieldend", "move: Trick Room"], 5)
        self.assertNotIn("trick_room", tracker.finish_turn(5))

    def test_tailwind_that_does_not_change_order_gives_zero(self):
        tracker = self.make()
        self.move(tracker, "Tailwind")
        tracker.record(["-sidestart", "p1: Me", "move: Tailwind"], 1)
        self.assertNotIn("tailwind", tracker.finish_turn(1))

    def test_tailwind_public_weather_speed_and_p2(self):
        tracker = self.make("Kingambit", "Garchomp", role="p2")
        self.move(tracker, "Tailwind")
        tracker.record(["-sidestart", "p2: Me", "move: Tailwind"], 1)
        self.assertGreater(tracker.finish_turn(1)["tailwind"], 0)
        # Unburden activation is uncertain when ability is public but item/
        # volatile state is not: no unsupported speed forecast is rewarded.
        uncertain = self.make("Drifblim", "Garchomp")
        uncertain.record(["-ability", "p1a: Own", "Unburden"], 1)
        self.move(uncertain, "Tailwind")
        uncertain.record(["-sidestart", "p1: Me", "move: Tailwind"], 1)
        self.assertNotIn("tailwind", uncertain.finish_turn(1))

    def test_tailwind_after_same_turn_removal_has_no_reward(self):
        tracker = self.make("Kingambit", "Garchomp")
        self.move(tracker, "Tailwind")
        tracker.record(["-sidestart", "p1: Me", "move: Tailwind"], 1)
        tracker.record(["-sideend", "p1: Me", "move: Tailwind"], 1)
        self.assertNotIn("tailwind", tracker.finish_turn(1))

    def test_walls_require_known_corresponding_attacks_and_are_once(self):
        tracker = self.make()
        self.move(tracker, "Reflect")
        tracker.record(["-sidestart", "p1: Me", "Reflect"], 1)
        self.assertNotIn("walls", tracker.finish_turn(1))
        tracker.record(["-sideend", "p1: Me", "Reflect"], 2)
        self.move(tracker, "Moonblast", own=False, turn=2)
        self.move(tracker, "Reflect", turn=2)
        tracker.record(["-sidestart", "p1: Me", "Reflect"], 2)
        self.assertNotIn("walls", tracker.finish_turn(2))
        self.move(tracker, "Light Screen", turn=3)
        tracker.record(["-sidestart", "p1: Me", "Light Screen"], 3)
        self.assertEqual(tracker.finish_turn(3)["walls"], .01)
        tracker.record(["-sideend", "p1: Me", "Light Screen"], 4)
        tracker.finish_turn(4)
        self.move(tracker, "Light Screen", turn=5)
        tracker.record(["-sidestart", "p1: Me", "Light Screen"], 5)
        self.assertNotIn("walls", tracker.finish_turn(5))

    def test_screen_same_turn_cancel_and_ability_source_no_payment(self):
        tracker = self.make()
        self.move(tracker, "Moonblast", own=False)
        self.move(tracker, "Light Screen")
        tracker.record(["-sidestart", "p1: Me", "Light Screen"], 1)
        tracker.record(["-sideend", "p1: Me", "Light Screen"], 1)
        self.assertNotIn("walls", tracker.finish_turn(1))

    def test_status_cure_reapplication_and_self_ability_do_not_farm(self):
        tracker = self.make()
        self.move(tracker, "Spore")
        tracker.record(["-status", "p2a: Foe", "slp"], 1)
        self.assertEqual(tracker.finish_turn(1)["status"], .01)
        tracker.record(["-curestatus", "p2a: Foe", "slp"], 2)
        self.move(tracker, "Spore", turn=2)
        tracker.record(["-status", "p2a: Foe", "slp"], 2)
        self.assertNotIn("status", tracker.finish_turn(2))
        self.move(tracker, "Will-O-Wisp", turn=3)
        tracker.record(["-status", "p2a: Foe", "brn", "[from] item: Flame Orb"], 3)
        self.assertNotIn("status", tracker.finish_turn(3))

    def test_status_beneficial_ability_and_cured_same_turn_no_reward(self):
        tracker = self.make(enemy="Ursaluna")
        tracker.record(["-ability", "p2a: Foe", "Guts"], 1)
        self.move(tracker, "Will-O-Wisp")
        tracker.record(["-status", "p2a: Foe", "brn"], 1)
        self.assertNotIn("status", tracker.finish_turn(1))
        self.move(tracker, "Spore", turn=2)
        tracker.record(["-status", "p2a: Foe", "slp"], 2)
        tracker.record(["-curestatus", "p2a: Foe", "slp", "[from] item: Chesto Berry"], 2)
        self.assertNotIn("status", tracker.finish_turn(2))

    def test_repeated_stage_boost_after_switch_and_haze_not_rewarded(self):
        tracker = self.make("Kingambit", "Torkoal")
        self.move(tracker, "Iron Head")
        self.move(tracker, "Swords Dance")
        tracker.record(["-boost", "p1a: Own", "atk", "2"], 1)
        self.assertAlmostEqual(tracker.finish_turn(1)["stat_boost"], .006)
        tracker.record(["switch", "p1a: Own", "Kingambit, L50", "100/100"], 2)
        self.move(tracker, "Swords Dance", turn=2)
        tracker.record(["-boost", "p1a: Own", "atk", "2"], 2)
        self.assertNotIn("stat_boost", tracker.finish_turn(2))
        self.move(tracker, "Swords Dance", turn=3)
        tracker.record(["-boost", "p1a: Own", "atk", "2"], 3)
        self.assertAlmostEqual(tracker.finish_turn(3)["stat_boost"], .006)
        self.move(tracker, "Swords Dance", turn=4)
        tracker.record(["-boost", "p1a: Own", "atk", "2"], 4)
        tracker.record(["-clearallboost"], 4)
        self.assertNotIn("stat_boost", tracker.finish_turn(4))

    def test_boost_requires_relevant_move_and_speed_improvement(self):
        tracker = self.make("Torkoal", "Flutter Mane")
        self.move(tracker, "Iron Defense")
        tracker.record(["-boost", "p1a: Own", "def", "2"], 1)
        self.assertNotIn("stat_boost", tracker.finish_turn(1))
        self.move(tracker, "Agility", turn=2)
        tracker.record(["-boost", "p1a: Own", "spe", "2"], 2)
        self.assertNotIn("stat_boost", tracker.finish_turn(2))
        self.move(tracker, "Nasty Plot", turn=3)
        tracker.record(["-boost", "p1a: Own", "spa", "2"], 3)
        self.assertNotIn("stat_boost", tracker.finish_turn(3))

    def test_enemy_self_drops_and_own_ability_boosts_no_reward(self):
        tracker = self.make("Kingambit", "Walking Wake")
        self.move(tracker, "Draco Meteor", own=False)
        tracker.record(["-unboost", "p2a: Foe", "spa", "2"], 1)
        self.assertNotIn("stat_boost", tracker.finish_turn(1))
        self.move(tracker, "Iron Head", turn=2)
        tracker.record(["-boost", "p1a: Own", "atk", "2", "[from] ability: Defiant"], 2)
        self.assertNotIn("stat_boost", tracker.finish_turn(2))

    def test_protect_requires_enemy_damaging_attack_and_lifetime_cap(self):
        tracker = self.make()
        self.move(tracker, "Protect")
        tracker.record(["-singleturn", "p1a: Own", "Protect"], 1)
        self.assertNotIn("protect", tracker.finish_turn(1))
        for turn in range(2, 9):
            self.move(tracker, "Moonblast", own=False, turn=turn)
            tracker.record(["-activate", "p1a: Own", "move: Protect"], turn)
            tracker.record(["-activate", "p1a: Own", "move: Protect"], turn)
            value = tracker.finish_turn(turn).get("protect", 0.)
            self.assertAlmostEqual(value, .005 if turn < 6 else 0.)
        self.assertAlmostEqual(tracker.paid["protect"], .02)

    def test_idempotent_and_no_private_requests(self):
        tracker = self.make()
        tracker.record(["request", '{"side":{"pokemon":[{"stats":{"spe":99999}}]}}'], 1)
        self.assertEqual(tracker.finish_turn(1), {})
        self.assertEqual(tracker.finish_turn(1), {})
        self.assertEqual(tracker.finish_turn(2), {})
        self.assertEqual(tracker.finish_turn(2), {})

    def test_configure_own_known_moves_enables_initial_boost_only_for_own(self):
        tracker = TurnEffectTracker("p2")
        team = {"p2: Own": SimpleNamespace(species="Kingambit", moves={"ironhead": object(), "swordsdance": object()})}
        tracker.configure_own_team(team)
        tracker.record(["switch", "p2a: Own", "Kingambit, L50", "100/100"], 0)
        tracker.record(["switch", "p1a: Foe", "Kingambit, L50", "100/100"], 0)
        tracker.finish_turn(0)
        self.move(tracker, "Swords Dance")
        tracker.record(["-boost", "p2a: Own", "atk", "2"], 1)
        self.assertAlmostEqual(tracker.finish_turn(1)["stat_boost"], .006)
        self.assertEqual(tracker.mons["p1:Foe"].moves, set())

    def test_own_iv_nature_metadata_updates_existing_and_future_switches_only(self):
        tracker = self.make("Torkoal", "Torkoal")
        before = tracker._speed_advantage()
        class OwnMon:
            species = "torkoal"
            moves = {"heatwave": object()}
            @property
            def stats(self):
                raise AssertionError("actual stats must not be read")
        tracker.configure_own_team({"own": OwnMon()}, {"torkoal": {"nature": "Quiet", "ivs": {"spe": 0}}})
        self.assertLess(tracker._speed_advantage(), before)
        self.assertEqual(tracker.mons["p1:Own"].ivs, {"spe": 0})
        self.assertEqual(tracker.mons["p1:Own"].nature, "quiet")
        self.assertEqual(tracker.mons["p2:Foe"].ivs, {})
        self.assertEqual(tracker.mons["p2:Foe"].nature, "")
        tracker.record(["switch", "p1b: Reserve", "Torkoal, L50", "100/100"], 2)
        self.assertEqual(tracker.mons["p1:Reserve"].ivs, {"spe": 0})

    def test_exported_configuration_serializes_and_covers_coefficients(self):
        import json
        self.assertTrue(json.dumps(EFFECT_REWARD_CONFIG))
        self.assertEqual(EFFECT_REWARD_CONFIG["stage_per_rank"], .003)
        self.assertEqual(EFFECT_REWARD_CONFIG["protect_battle_positive_budget"], .02)


if __name__ == "__main__":
    unittest.main()
