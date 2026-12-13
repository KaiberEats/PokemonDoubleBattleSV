import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
from poke_env.environment import Move
from battle_predictions import actual_own_profile, damage_profiles
from opponent_beliefs import describe_opponent_beliefs
from rich_observation import BattleFlow
from test_strategy_observation import fixture, USAGE


INITIAL=("|switch|p1a: Landorus|Landorus-Therian, L50|1000/1000\n"
         "|switch|p1b: Hands|Iron Hands, L50|1000/1000\n"
         "|switch|p2a: Incineroar|Incineroar, L50|1000/1000\n"
         "|switch|p2b: Flutter|Flutter Mane, L50|1000/1000\n|turn|1")


def flow(text):
    value=BattleFlow();value.record([x.split("|") for x in text.splitlines()]);return value


def row(report,species="incineroar"):
    return next(r for r in report["opponent"] if r["species"]==species)


class OpponentBeliefTests(unittest.TestCase):
    def setUp(self):
        self.patcher=patch("opponent_beliefs.load_move_usage",return_value=USAGE)
        self.patcher.start();self.addCleanup(self.patcher.stop)

    def test_unknown_modifier_fallback_is_soft_equal_not_private_stat_inference(self):
        b,sets=fixture();enemy=b.opponent_active_pokemon[0]
        enemy.item=None;enemy.ability=None;enemy.stats={"spe":9999,"atk":9999};enemy.nature="jolly";enemy.evs={"spe":252}
        report=describe_opponent_beliefs(b,own_sets=sets);r=row(report)
        self.assertFalse(r["item_known"]);self.assertFalse(r["ability_known"])
        self.assertEqual([.5,.5],r["speed_weights"])
        self.assertEqual([.5,.5],r["attack_weights"])
        self.assertIn("tackle",[x["id"] for x in r["moves"]])
        self.assertIn("historical_usage_is_not_next_move_probability",r["assumptions"])

    def test_public_moves_item_and_ability_reveals_fill_unknown_information(self):
        b,sets=fixture();enemy=b.opponent_active_pokemon[0];enemy.moves={};enemy.item=None;enemy.ability=None
        history=flow(INITIAL+"\n|-ability|p2a: Incineroar|Intimidate\n"
                     "|-item|p2a: Incineroar|Leftovers\n"
                     "|move|p2a: Incineroar|Flamethrower|p1a: Landorus")
        r=row(describe_opponent_beliefs(b,flow=history,own_sets=sets))
        self.assertEqual(["flamethrower"],r["known_moves"])
        self.assertEqual("leftovers",r["item"]);self.assertEqual("intimidate",r["ability"])
        self.assertTrue(r["item_known"]);self.assertTrue(r["ability_known"])
        self.assertTrue(next(x for x in r["moves"] if x["id"]=="flamethrower")["revealed"])

    def test_four_revealed_moves_do_not_invent_fifth_historical_candidate(self):
        b,sets=fixture();enemy=b.opponent_active_pokemon[0]
        enemy.moves={m:Move(m,gen=9) for m in ("flamethrower","darkpulse","fakeout","snarl")}
        r=row(describe_opponent_beliefs(b,own_sets=sets))
        self.assertTrue(r["moveset_complete"])
        self.assertEqual(set(enemy.moves),{x["id"] for x in r["moves"]})
        self.assertTrue(all(x["revealed"] for x in r["moves"]))

    def test_future_chunk_reveals_never_leak_to_earlier_battle_turn(self):
        b,sets=fixture();enemy=b.opponent_active_pokemon[0];enemy.moves={};enemy.ability=None;enemy.item=None
        history=flow(INITIAL+"\n|turn|2\n|-ability|p2a: Incineroar|Flash Fire\n"
                     "|-item|p2a: Incineroar|Choice Scarf\n"
                     "|move|p2a: Incineroar|Solar Beam|p1a: Landorus")
        report=describe_opponent_beliefs(b,flow=history,own_sets=sets);r=row(report)
        self.assertTrue(report["flow_ahead"]);self.assertNotIn("solarbeam",r["known_moves"])
        self.assertFalse(r["ability_known"]);self.assertFalse(r["item_known"])
        b.turn=0
        self.assertEqual(0,describe_opponent_beliefs(b,flow=history,own_sets=sets)["visible_event_count"])
        b.turn=2;r=row(describe_opponent_beliefs(b,flow=history,own_sets=sets))
        self.assertIn("solarbeam",r["known_moves"]);self.assertEqual("choicescarf",r["item"])

    def test_stable_same_priority_order_softly_prefers_consistent_speed_envelope(self):
        b,sets=fixture();b.turn=2;b.active_pokemon[0].item="leftovers"
        b.last_request={"side":{"pokemon":[{"details":"Landorus-Therian, L50","stats":{"spe":100}}]}}
        history=flow(INITIAL+"\n|move|p2a: Incineroar|Tackle|p1a: Landorus\n"
                     "|move|p1a: Landorus|Rock Slide|p2a: Incineroar\n|upkeep\n|turn|2")
        r=row(describe_opponent_beliefs(b,flow=history,own_sets=sets))
        self.assertEqual(1,r["speed_evidence"])
        self.assertGreater(r["speed_weights"][1],.5)
        self.assertGreaterEqual(min(r["speed_weights"]),.15)

    def test_priority_trick_room_or_changed_context_disables_order_inference(self):
        for change in ("priority","trickroom","fieldchange","unknownitem"):
            with self.subTest(change=change):
                b,sets=fixture();b.turn=2;b.active_pokemon[0].item="leftovers"
                b.last_request={"side":{"pokemon":[{"details":"Landorus-Therian, L50","stats":{"spe":100}}]}}
                foe_move="Fake Out" if change=="priority" else "Tackle"
                suffix="\n|-sidestart|p2: Opponent|Tailwind" if change=="fieldchange" else ""
                if change=="trickroom":b.fields={"trickroom":1}
                if change=="unknownitem":b.opponent_active_pokemon[0].item=None
                history=flow(INITIAL+f"\n|move|p2a: Incineroar|{foe_move}|p1a: Landorus\n"
                             "|move|p1a: Landorus|Rock Slide|p2a: Incineroar"+suffix+"\n|upkeep\n|turn|2")
                r=row(describe_opponent_beliefs(b,flow=history,own_sets=sets))
                self.assertEqual(0,r["speed_evidence"]);self.assertEqual([.5,.5],r["speed_weights"])

    def test_clean_single_hit_damage_uses_intervals_and_keeps_soft_defense_weights(self):
        b,sets=fixture();b.turn=2;attacker=b.active_pokemon[0];target=b.opponent_active_pokemon[0]
        actual=actual_own_profile(attacker,sets[attacker.species])
        profiles=damage_profiles(b,actual,target,Move("earthpower",gen=9))
        observed=profiles[1].fraction/max(profiles[1].accuracy,.001)
        self.assertLess(observed,.99)
        remaining=round((1-observed)*1000)
        history=flow(INITIAL+"\n|move|p1a: Landorus|Earth Power|p2a: Incineroar\n"
                     f"|-damage|p2a: Incineroar|{remaining}/1000\n|upkeep\n|turn|2")
        r=row(describe_opponent_beliefs(b,flow=history,own_sets=sets))
        self.assertEqual(1,r["damage_evidence"])
        self.assertGreater(r["defense_weights"][1],.5)
        self.assertGreaterEqual(min(r["defense_weights"]),.15)

    def test_critical_spread_miss_protect_multi_hit_and_ko_are_not_damage_evidence(self):
        cases=("crit","spread","miss","protect","multihit","ko")
        for kind in cases:
            with self.subTest(kind=kind):
                b,sets=fixture();b.turn=2
                move="|move|p1a: Landorus|Earth Power|p2a: Incineroar"
                if kind=="spread":move+="|[spread] p2a,p2b"
                if kind=="miss":move+="|[miss]"
                before="\n|-crit|p2a: Incineroar" if kind=="crit" else ""
                if kind=="protect":before="\n|-activate|p2a: Incineroar|move: Protect"
                after="\n|-hitcount|p2a: Incineroar|2" if kind=="multihit" else ""
                hp="0 fnt" if kind=="ko" else "400/1000"
                history=flow(INITIAL+"\n"+move+before+f"\n|-damage|p2a: Incineroar|{hp}"+after+"\n|upkeep\n|turn|2")
                r=row(describe_opponent_beliefs(b,flow=history,own_sets=sets))
                self.assertEqual(0,r["damage_evidence"]);self.assertEqual([.5,.5],r["defense_weights"])

    def test_history_is_incremental_and_does_not_rescan_old_events(self):
        b,sets=fixture();history=flow(INITIAL)
        class Counted(list):
            reads=0
            def __getitem__(self,key):
                self.reads+=1
                return super().__getitem__(key)
        history.events=Counted(history.events)
        describe_opponent_beliefs(b,flow=history,own_sets=sets)
        initial_reads=history.events.reads
        self.assertEqual(len(history.events),initial_reads)
        describe_opponent_beliefs(b,flow=history,own_sets=sets)
        self.assertEqual(initial_reads,history.events.reads)
        history.events.append((1,tuple("|move|p2a: Incineroar|Snarl|p1a: Landorus".split("|"))))
        describe_opponent_beliefs(b,flow=history,own_sets=sets)
        self.assertEqual(initial_reads+1,history.events.reads)


if __name__=="__main__":unittest.main()
