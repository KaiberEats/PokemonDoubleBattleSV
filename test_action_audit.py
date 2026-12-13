import unittest
from types import SimpleNamespace as NS

import numpy as np
from poke_env.player.battle_order import BattleOrder, DoubleBattleOrder

from action_audit import audit_action_order
from action_mapper import action_to_order, legal_action_mask, decode_action
from test_action_mapper import FakeBattle, FakePlayer, joint_action, move_action


class ActionAuditTests(unittest.TestCase):
    def test_all_legal_normal_and_replacement_orders_match_forecast_ids(self):
        for forced in ([False, False], [True, False], [True, True]):
            battle = FakeBattle()
            battle.force_switch = forced
            mask = legal_action_mask(battle)
            for action in np.flatnonzero(mask):
                order = action_to_order(FakePlayer(), battle, action, action_mask=mask)
                summary = audit_action_order(battle, action, order)
                self.assertEqual(len(summary), 2)
                self.assertEqual(tuple(row["slot_action"] for row in summary), decode_action(action))

    def test_detects_wrong_target_before_sending(self):
        battle = FakeBattle()
        action = joint_action(move_action(0, 1), move_action(0, 1))
        wrong = DoubleBattleOrder(BattleOrder(battle.available_moves[0][0], move_target=2),
                                 BattleOrder(battle.available_moves[1][0], move_target=1))
        with self.assertRaisesRegex(ValueError, "move/target"):
            audit_action_order(battle, action, wrong)

    def test_detects_wrong_move_and_wrong_switch_identity(self):
        battle = FakeBattle()
        mask = legal_action_mask(battle)
        action = joint_action(move_action(0, 1), move_action(0, 1))
        wrong = DoubleBattleOrder(BattleOrder(battle.available_moves[1][0], move_target=1),
                                 BattleOrder(battle.available_moves[1][0], move_target=1))
        with self.assertRaises(ValueError):
            audit_action_order(battle, action, wrong)
        action = joint_action(21, move_action(0, 1))
        correct = action_to_order(FakePlayer(), battle, action, action_mask=mask)
        wrong = DoubleBattleOrder(BattleOrder(NS(species="bench-a")), correct.second_order)
        with self.assertRaisesRegex(ValueError, "switch"):
            audit_action_order(battle, action, wrong)


if __name__ == "__main__":
    unittest.main()
