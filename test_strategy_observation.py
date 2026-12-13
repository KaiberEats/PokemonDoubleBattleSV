import copy
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
from poke_env.data import GenData
from poke_env.environment import Move, PokemonType
from battle_predictions import actual_own_profile, damage_profiles, profile_stat
from rich_observation import BattleFlow
from strategy_observation import (STRATEGY_DIM, FEATURE_NAMES, describe_strategy,
                                  strategy_features, NEXT_TURN_DISCOUNT)


def mon(species, moves=("tackle",), *, ability="innerfocus", item="sitrusberry", hp=1.):
    data=GenData.from_gen(9).pokedex[species]
    types=tuple(PokemonType[x.upper()] for x in data["types"])
    return NS(species=species,base_stats=data["baseStats"],level=50,max_hp=0,
              current_hp_fraction=hp,fainted=False,active=False,status=None,
              ability=ability,item=item,boosts={},effects={},stats={},types=types,
              type_1=types[0],type_2=types[1] if len(types)>1 else None,
              moves={name:Move(name,gen=9) for name in moves})


def metadata(pokemon, *, evs=None):
    return {"nature":"Serious","ivs":{x:31 for x in ("hp","atk","def","spa","spd","spe")},
            "evs":dict({x:0 for x in ("hp","atk","def","spa","spd","spe")},**(evs or {}))}


def fixture():
    own=[mon("landorustherian",("stompingtantrum","rockslide"),ability="intimidate",item="choicescarf"),
         mon("ironhands",("drainpunch",)),mon("pelipper",("weatherball",),ability="drizzle"),
         mon("amoonguss",("gigadrain",),ability="regenerator")]
    foe=[mon("incineroar",("tackle",),ability="intimidate"),
         mon("fluttermane",("moonblast",),ability="protosynthesis")]
    for x in own[:2]+foe:x.active=True
    b=NS(team=dict(enumerate(own)),opponent_team=dict(enumerate(foe)),teampreview_opponent_team=foe,
         active_pokemon=own[:2],opponent_active_pokemon=foe,
         available_moves=[list(own[0].moves.values()),list(own[1].moves.values())],
         available_switches=[own[2:],own[2:]],force_switch=[False,False],
         weather={},fields={},side_conditions={},opponent_side_conditions={},
         turn=1,player_role="p1",teampreview=False,last_request={})
    return b,{x.species:metadata(x) for x in own}


USAGE={"schema_version":1,"pokemon":{s:{"moves":[{"id":"tackle","usage_percent":50.},
       {"id":"protect","usage_percent":40.}]} for s in ("incineroar","fluttermane","landorustherian","salamence")}}


class StrategyObservationTests(unittest.TestCase):
    def setUp(self):
        self.patcher=patch("opponent_beliefs.load_move_usage",return_value=USAGE)
        self.patcher.start();self.addCleanup(self.patcher.stop)

    def test_fixed_layout_finite_features_copy_and_cache(self):
        b,sets=fixture();r=describe_strategy(b,own_sets=sets)
        self.assertEqual((STRATEGY_DIM,),r["features"].shape)
        self.assertEqual(1960,len(FEATURE_NAMES));self.assertEqual(np.float32,r["features"].dtype)
        self.assertTrue(np.isfinite(r["features"]).all());self.assertGreater(np.abs(r["features"]).sum(),0)
        with self.assertRaises(ValueError):r["features"][0]=99
        copy_values=strategy_features(b,own_sets=sets);copy_values[:]=99
        self.assertLess(describe_strategy(b,own_sets=sets)["features"].max(),99)
        with patch("strategy_observation.damage_profiles",side_effect=AssertionError("cache miss")):
            describe_strategy(b,own_sets=sets)

    def test_actual_own_margin_is_additional_and_original_four_profiles_unchanged(self):
        b,sets=fixture();a=b.active_pokemon[0];target=b.opponent_active_pokemon[0]
        sets[a.species]=metadata(a,evs={"atk":252,"spe":252})
        target.current_hp_fraction=.2
        original=damage_profiles(b,a,target,a.moves["stompingtantrum"])
        r=describe_strategy(b,own_sets=sets)
        target_index=r["opponent_species"].index(target.species)
        row=next(x for x in r["outgoing_actual"] if x["own_index"]==0 and x["move"]=="stompingtantrum" and x["opponent_index"]==target_index)
        actual=actual_own_profile(a,sets[a.species])
        expected=damage_profiles(b,actual,target,a.moves["stompingtantrum"])
        np.testing.assert_allclose(row["damage_fraction"],[expected[0].fraction,expected[1].fraction])
        np.testing.assert_allclose(row["ko_margin"],np.array(row["damage_fraction"])-.2)
        self.assertTrue(row["actual_own_known"])
        after=damage_profiles(b,a,target,a.moves["stompingtantrum"])
        np.testing.assert_array_equal([p.hp for p in original],[p.hp for p in after])
        self.assertGreater(original[2].hp,original[0].hp)

    def test_own_request_stats_override_ev_formula_without_affecting_opponents(self):
        b,sets=fixture();source=b.active_pokemon[0]
        b.last_request={"side":{"pokemon":[{"details":"Landorus-Therian, L50","stats":{"atk":333,"def":150,"spa":90,"spd":100,"spe":222}}]}}
        direct=actual_own_profile(source,sets[source.species],stats=b.last_request["side"]["pokemon"][0]["stats"])
        self.assertEqual(333,profile_stat(direct,"atk",0));self.assertEqual(333,profile_stat(direct,"atk",252))
        r=describe_strategy(b,own_sets=sets)
        self.assertTrue(any(x["actual_own_known"] for x in r["outgoing_actual"]))
        foe=b.opponent_active_pokemon[0];foe.stats={x:9999 for x in ("hp","atk","def","spa","spd","spe")}
        self.assertNotEqual(9999,profile_stat(foe,"atk",0))

    def test_current_attack_respects_choice_lock_available_moves(self):
        b,sets=fixture()
        flying=[mon("salamence",("tackle",)),mon("landorustherian",("tackle",))]
        b.opponent_active_pokemon=flying;b.opponent_team=dict(enumerate(flying));b.teampreview_opponent_team=flying
        b.available_moves[0]=[b.active_pokemon[0].moves["stompingtantrum"]]
        r=describe_strategy(b,own_sets=sets)
        stay=next(x for x in r["switches"] if x["slot"]==0 and x["candidate"]=="stay")
        self.assertEqual(0.,stay["current_attack_net"])
        self.assertTrue(any(x["move"]=="rockslide" and max(x["damage_fraction"])>0 for x in r["outgoing_actual"]))

    def test_voluntary_and_forced_replacement_have_distinct_opportunity_and_hit_cost(self):
        b,sets=fixture();r=describe_strategy(b,own_sets=sets)
        voluntary=next(x for x in r["switches"] if x["slot"]==0 and x["candidate"]=="pelipper")
        self.assertGreater(voluntary["lost_attack_opportunity"],0.)
        b.active_pokemon[0].fainted=True;b.active_pokemon[0].current_hp_fraction=0.
        b.force_switch=[True,False]
        forced=next(x for x in describe_strategy(b,own_sets=sets)["switches"] if x["slot"]==0 and x["candidate"]=="pelipper")
        self.assertTrue(forced["forced"]);self.assertFalse(forced["pivot"])
        self.assertEqual(0.,forced["lost_attack_opportunity"]);self.assertEqual(0.,forced["incoming_on_entry"])
        self.assertEqual(0.,forced["lost_boost_value"])

    def test_disclosed_pivot_request_is_distinct_from_faint_replacement(self):
        b,sets=fixture();b.force_switch=[True,False]
        flow=BattleFlow();flow.record([x.split("|") for x in
            ["|turn|1","|move|p1a: Landorus|U-turn|p2a: Incineroar"]])
        row=next(x for x in describe_strategy(b,own_sets=sets,flow=flow)["switches"] if x["slot"]==0 and x["candidate"]=="pelipper")
        self.assertTrue(row["pivot"]);self.assertEqual(0.,row["lost_attack_opportunity"])
        self.assertIn("pivot_remaining_enemy_actions_unknown_worst_full_incoming",row["reasons"])

    def test_entry_ko_suppresses_fake_future_counter(self):
        b,sets=fixture();entrant=b.team[2];entrant.current_hp_fraction=.01
        row=next(x for x in describe_strategy(b,own_sets=sets)["switches"] if x["slot"]==0 and x["candidate"]=="pelipper")
        self.assertLessEqual(row["forecast_survival_after_entry"],0.)
        self.assertEqual(0.,row["next_turn_counter_net"])
        self.assertEqual(0.,row["next_turn_incoming_worst"])
        self.assertIn("next_counter_suppressed_forecast_entry_ko",row["reasons"])

    def test_hazard_ko_suppresses_counter_and_boots_prevent_hazard_loss(self):
        b,sets=fixture();entrant=b.team[2];entrant.current_hp_fraction=.1
        b.side_conditions={"stealthrock":1}
        row=next(x for x in describe_strategy(b,own_sets=sets)["switches"] if x["slot"]==0 and x["candidate"]=="pelipper")
        self.assertAlmostEqual(.1,row["entry_hazard_cost"]);self.assertEqual(0.,row["next_turn_counter_net"])
        entrant.item="heavydutyboots"
        row=next(x for x in describe_strategy(b,own_sets=sets)["switches"] if x["slot"]==0 and x["candidate"]=="pelipper")
        self.assertEqual(0.,row["entry_hazard_cost"])

    def test_exit_healing_and_natural_cure_are_bounded_separate_values(self):
        b,sets=fixture();b.active_pokemon[0].ability="regenerator";b.active_pokemon[0].current_hp_fraction=.4
        row=next(x for x in describe_strategy(b,own_sets=sets)["switches"] if x["slot"]==0 and x["candidate"]=="pelipper")
        self.assertAlmostEqual(1/3,row["regenerator_gain"])
        b.active_pokemon[0].ability="naturalcure";b.active_pokemon[0].status="brn"
        row=next(x for x in describe_strategy(b,own_sets=sets)["switches"] if x["slot"]==0 and x["candidate"]=="pelipper")
        self.assertEqual(0.,row["regenerator_gain"]);self.assertAlmostEqual(.1,row["natural_cure_value"])

    def test_common_two_step_horizon_is_explicit_and_difference_not_double_charged(self):
        b,sets=fixture();r=describe_strategy(b,own_sets=sets)
        stay=next(x for x in r["switches"] if x["slot"]==0 and x["candidate"]=="stay")
        candidate=next(x for x in r["switches"] if x["slot"]==0 and x["candidate"]=="pelipper")
        self.assertAlmostEqual(candidate["utility"]-stay["utility"],candidate["utility_vs_stay"])
        self.assertEqual(.75,r["next_turn_discount"])
        self.assertIn("common_two_step_fixed_board_horizon_immediate_plus_0.75_next_turn",r["assumptions"])

    def test_revealed_opponent_statistics_do_not_read_private_stats_nature_or_evs(self):
        b,sets=fixture();baseline=describe_strategy(b,own_sets=sets)["features"].copy()
        clone=copy.deepcopy(b)
        for foe in clone.opponent_team.values():
            foe.stats={x:99999 for x in ("hp","atk","def","spa","spd","spe")}
            foe.ivs={x:0 for x in ("hp","atk","def","spa","spd","spe")}
            foe.evs={x:252 for x in ("hp","atk","def","spa","spd","spe")};foe.nature="adamant"
        np.testing.assert_array_equal(baseline,describe_strategy(clone,own_sets=sets)["features"])

    def test_prediction_work_is_per_board_not_per_joint_action(self):
        b,sets=fixture();r=describe_strategy(b,own_sets=sets)
        self.assertLess(r["prediction_calls"],500)
        self.assertEqual(STRATEGY_DIM,r["features"].size)


if __name__=="__main__":unittest.main()
