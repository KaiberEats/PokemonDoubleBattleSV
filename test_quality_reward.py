"""Opt-in quality costs preserve uncertainty, reward budgets, and recipients."""
import unittest
import numpy as np
from types import SimpleNamespace as NS
from quality_reward import (QualityRewardLedger,LatestRewardPlayer,ALLY_ACTION_COST,
                            QUALITY_REWARD_POLICY,OUTCOME_WASTE_CLASS)
from turn_reward_events import TurnRewardLedger
from turn_reward import TurnRewardPlayer,_BattleRewards
from test_turn_reward_events import NoEffects,feed,finish_turn
from ppo import RolloutBuffer
from reward_audit import analyze_records

INITIAL=('|switch|p1a: Own|Porygon2, L50|100/100\n'
         '|switch|p1b: Ally|Hariyama, L50|100/100\n'
         '|switch|p2a: Foe|Zacian, L50|100/100\n|turn|1')
HEAL='|move|p1a: Own|Recover|p1a: Own\n|-fail|p1a: Own|heal'


def start(cls=QualityRewardLedger,*,effects=False):
    b=cls('p1',None if effects else NoEffects(),failure_reserve=.05)
    feed(b,INITIAL);return b


class QualityRewardTests(unittest.TestCase):
    def test_full_hp_execution_waste_small_repeated_bounded_and_explicit(self):
        b=start();raw=[]
        for turn in range(1,5):
            feed(b,HEAL);row=finish_turn(b,turn+1);event=row['failure_audit'][0]
            raw.append(event['raw'])
            self.assertFalse(event['avoidable'])
            self.assertFalse(event['known_avoidable_at_selection'])
            self.assertTrue(event['outcome_waste'])
            self.assertEqual(event['classification'],OUTCOME_WASTE_CLASS)
            self.assertEqual(event['quality_policy'],QUALITY_REWARD_POLICY)
        np.testing.assert_allclose(raw,[-.003,-.006,-.009,-.009])
        self.assertAlmostEqual(b.failure_negative_spent,.027)
        old=start(TurnRewardLedger);feed(old,HEAL)
        self.assertEqual(finish_turn(old)['failure_audit'][0]['paid'],0)

    def test_anticipatory_full_hp_heal_that_succeeds_and_unknown_fail_not_costed(self):
        b=start()
        feed(b,'|move|p2a: Foe|Close Combat|p1a: Own\n|-damage|p1a: Own|60/100\n'
               '|move|p1a: Own|Recover|p1a: Own\n|-heal|p1a: Own|100/100')
        row=finish_turn(b)
        self.assertFalse(row['failure_audit'])
        self.assertNotIn('avoidable_failure',row['raw_parts'])
        feed(b,'|move|p1a: Own|Recover|p1a: Own\n|-fail|p1a: Own')
        row=finish_turn(b,3)
        self.assertEqual(row['failure_audit'][0]['paid'],0)

    def test_group_healing_self_full_hp_does_not_hide_ally_benefit(self):
        b=start()
        feed(b,'|-damage|p1b: Ally|50/100\n|move|p1a: Own|Life Dew|p1a: Own\n'
               '|-fail|p1a: Own|heal\n|-heal|p1b: Ally|75/100')
        row=finish_turn(b)
        self.assertFalse(any(e.get('outcome_waste') for e in row['failure_audit']))
        self.assertNotIn('avoidable_failure',row['raw_parts'])

    def test_unknown_miss_protect_and_hidden_causes_unchanged(self):
        b=start()
        feed(b,'|move|p1a: Own|Thunder|p2a: Foe\n|-miss|p1a: Own|p2a: Foe\n'
               '|move|p1b: Ally|Protect|p1b: Ally\n|-fail|p1b: Ally')
        row=finish_turn(b)
        self.assertTrue(all(e['paid']==0 for e in row['failure_audit']))
        self.assertEqual(row['reward'],0)

    def test_322910_unhelpful_ally_target_adds_one_cost_plus_hp(self):
        b=start()
        feed(b,'|move|p1a: Own|Ice Beam|p1b: Ally\n|-damage|p1b: Ally|90/100')
        row=finish_turn(b)
        self.assertAlmostEqual(row['raw_parts']['damage_ally'],-.012)
        self.assertAlmostEqual(row['raw_parts']['nonbeneficial_ally_action'],ALLY_ACTION_COST)
        self.assertAlmostEqual(row['reward'],-.024)

    def test_helpful_spread_trade_retains_only_existing_hp_cost(self):
        b=start()
        feed(b,'|move|p1a: Own|Earthquake|p2a: Foe\n|-damage|p2a: Foe|0 fnt\n'
               '|faint|p2a: Foe\n|-damage|p1b: Ally|95/100')
        row=finish_turn(b)
        self.assertNotIn('nonbeneficial_ally_action',row['raw_parts'])
        self.assertAlmostEqual(row['raw_parts']['damage_ally'],-.006)

    def test_first_bounded_trigger_only_once_and_multihit_cannot_farm_stats(self):
        b=start(effects=True)
        def trigger(hp,move='Tackle'):
            return f'|move|p1a: Own|{move}|p1b: Ally\n|-damage|p1b: Ally|{hp}/100\n|-ability|p1b: Ally|Stamina\n|-boost|p1b: Ally|def|1|[from] ability: Stamina'
        feed(b,trigger(99));first=finish_turn(b)
        self.assertNotIn('damage_ally',first['raw_parts'])
        feed(b,trigger(98));second=finish_turn(b,3)
        self.assertLess(second['reward'],0)
        self.assertAlmostEqual(second['raw_parts']['nonbeneficial_ally_action'],ALLY_ACTION_COST)
        # All hit stats combined pay at most +.010; cost -.012 plus damage wins.
        feed(b,trigger(97,'Bullet Seed')+'\n|-damage|p1b: Ally|96/100\n|-boost|p1b: Ally|def|1|[from] ability: Stamina\n|-damage|p1b: Ally|95/100\n|-boost|p1b: Ally|def|1|[from] ability: Stamina')
        third=finish_turn(b,4)
        self.assertLess(third['reward'],0)

    def test_all_new_costs_stay_within_existing_turn_and_battle_budgets(self):
        b=start();rows=[]
        for turn in range(1,35):
            feed(b,HEAL)
            b._add('normal_damage',-.1)
            rows.append(finish_turn(b,turn+1))
        self.assertLessEqual(b.negative_spent,.5+1e-9)
        self.assertLessEqual(b.failure_negative_spent,.05+1e-9)
        self.assertTrue(all(abs(row['reward'])<=.2+1e-9 for row in rows))
        self.assertEqual(rows[-1]['failure_audit'][0]['paid'],0)

    def test_factory_opt_in_and_audited_normal_action_recipient(self):
        p=object.__new__(LatestRewardPlayer);p.failure_reserve=.05
        self.assertIsInstance(p._new_reward_ledger('p1'),QualityRewardLedger)
        old=object.__new__(TurnRewardPlayer);old.failure_reserve=.05
        self.assertIs(type(old._new_reward_ledger('p1')),TurnRewardLedger)
        b=start();b.register_decision(1,17)
        feed(b,HEAL);row=finish_turn(b)
        buf=RolloutBuffer();buf.add([0],17,0,0,False,0,[True])
        state=_BattleRewards(b,targets={1:(buf,0)},pending={1:row})
        TurnRewardPlayer._apply_ready(state)
        self.assertAlmostEqual(buf.rewards[0],-.003)
        event=row['failure_audit'][0]
        self.assertEqual(event['recipient']['action_id'],17)
        self.assertEqual(event['recipient']['decision_type'],'normal')
        self.assertAlmostEqual(event['turn_reward_delta'],-.003)
        self.assertFalse(analyze_records([row])['issues'])


if __name__=='__main__':unittest.main()
