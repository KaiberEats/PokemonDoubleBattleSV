"""Real player observation, public-memory, and sent-order integration without sockets."""

import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from action_mapper import legal_action_mask
from action_tactics import FEATURE_DIM, FEATURE_NAMES, _CACHE
from config import ACTION_TACTICS_OFFSET, PRE_STRATEGY_OBS_DIM, OBS_DIM
from poke_env.environment import Field
from players import PPODoublesPlayer
from test_action_tactics import battle, joint, move_action, mon
from training_errors import TrainingDiagnosticsMixin


INITIAL = ("|switch|p1a: Hands|Iron Hands, L50|100/100\n"
           "|switch|p1b: Land|Landorus-Therian, L50|100/100\n"
           "|switch|p2a: Gold|Gholdengo, L50|100/100\n"
           "|switch|p2b: Bird|Pelipper, L50|100/100\n|turn|1")
IMMUNE = ("|move|p1a: Hands|Drain Punch|p2a: Gold\n"
          "|-immune|p2a: Gold\n|upkeep\n|turn|2")


def player_for(b):
    # Construct the real class without starting a websocket/login task.
    player = object.__new__(PPODoublesPlayer)
    player.training = False
    player.block_fake_out = False
    player._battles = {b.battle_tag: b}
    for name in ("_move_histories", "_switch_histories", "_battle_flows",
                 "_decision_memories", "_fake_out_trackers", "_last_obs",
                 "_last_action", "_last_logprob", "_last_value", "_last_action_mask"):
        setattr(player, name, {})
    return player


def candidates(observation):
    return observation[ACTION_TACTICS_OFFSET:PRE_STRATEGY_OBS_DIM].reshape(729, FEATURE_DIM)


class ActionTacticsPlayerIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _CACHE.clear()
        self.battle = battle()
        self.battle._turn = 1
        self.player = player_for(self.battle)

    async def record_public(self, text):
        messages = [[">" + self.battle.battle_tag]] + [
            row.split("|") for row in text.splitlines()]
        # Bypass only network/parser dispatch. The actual PPO player hook records
        # DecisionMemory, move history, flow, and switches before delegating.
        with patch.object(TrainingDiagnosticsMixin, "_handle_battle_message",
                          new_callable=AsyncMock) as downstream:
            await self.player._handle_battle_message(messages)
        downstream.assert_awaited_once_with(messages)

    async def test_public_protocol_reaches_real_observation_and_rejects_future_memory(self):
        await self.record_public(INITIAL)
        initial = self.player._observation(self.battle)
        action = joint(move_action(0, 1), move_action(3, 0))
        repeat = FEATURE_NAMES.index("repeat_immunity")
        fake_out = FEATURE_NAMES.index("fake_out_condition")
        fake_action = joint(move_action(1, 1), move_action(3, 0))
        self.assertEqual(initial.shape, (OBS_DIM,))
        self.assertTrue(np.isfinite(initial).all())
        self.assertEqual(candidates(initial)[action, repeat], 0.)
        self.assertEqual(candidates(initial)[fake_action, fake_out], 0.)

        # The protocol hook can see a whole chunk before poke-env advances its
        # public battle state. Such future memory must not enter an observation.
        await self.record_public(IMMUNE)
        stale = self.player._observation(self.battle)
        self.assertEqual(candidates(stale)[action, repeat], 0.)

        self.battle._turn = 2
        observed = self.player._observation(self.battle)
        self.assertEqual(observed.shape, (OBS_DIM,))
        self.assertTrue(np.isfinite(observed).all())
        self.assertEqual(candidates(observed)[action, repeat], .5)
        self.assertEqual(candidates(observed)[fake_action, fake_out], .5)
        self.assertIn(self.battle.battle_tag, self.player._decision_memories)

    async def test_follow_me_expiry_preserves_real_player_spread_immunity_memory(self):
        self.battle = battle(
            [mon("armarouge", ("expandingforce", "armorcannon")),
             mon("indeedeef", ("followme",))],
            [mon("chiyu"), mon("incineroar")])
        self.battle._turn = 1
        self.battle._fields = {Field.PSYCHIC_TERRAIN: 1}
        self.player = player_for(self.battle)
        await self.record_public(
            "|switch|p1a: Armarouge|Armarouge, L50|100/100\n"
            "|switch|p1b: Indeedee|Indeedee-F, L50|100/100\n"
            "|switch|p2a: Chi-Yu|Chi-Yu, L50|100/100\n"
            "|switch|p2b: Incineroar|Incineroar, L50|100/100\n|turn|1")
        targets = self.battle.get_possible_showdown_targets(
            self.battle.available_moves[0][0], self.battle.active_pokemon[0])
        action = joint(move_action(0, targets[0]), move_action(0, 0))
        initial = self.player._observation(self.battle)
        self.assertEqual(initial.shape, (OBS_DIM,))
        self.assertEqual(candidates(initial)[action, FEATURE_NAMES.index("known_immunity")], .5)
        self.assertEqual(candidates(initial)[action, FEATURE_NAMES.index("repeat_immunity")], 0.)
        await self.record_public(
            "|move|p1b: Indeedee|Follow Me|p1b: Indeedee\n"
            "|-singleturn|p1b: Indeedee|move: Follow Me\n"
            "|move|p1a: Armarouge|Expanding Force|p2a: Chi-Yu\n"
            "|-immune|p2a: Chi-Yu\n|-immune|p2b: Incineroar\n|upkeep\n|turn|2")
        self.battle._turn = 2
        observed = self.player._observation(self.battle)
        self.assertEqual(observed.shape, (OBS_DIM,))
        self.assertTrue(np.isfinite(observed).all())
        self.assertEqual(candidates(observed)[action, FEATURE_NAMES.index("repeat_immunity")], .5)
        self.assertTrue(legal_action_mask(self.battle)[action])

    async def test_real_choose_move_sends_exact_targets_and_retains_soft_penalized_choices(self):
        await self.record_public(INITIAL + "\n" + IMMUNE)
        self.battle._turn = 2
        action = joint(move_action(0, 1), move_action(3, 0))
        fake_action = joint(move_action(1, 1), move_action(3, 0))
        self.player.ppo_agent = Mock()
        self.player.ppo_agent.act.return_value = (action, -.7, .2)

        mask = legal_action_mask(self.battle)
        self.assertTrue(mask[action], "Known immune attacks are evidence, not hard bans")
        self.assertTrue(mask[fake_action], "Fake Out remains legal without extra restrictions")
        order = self.player._choose_move(self.battle)

        observation, sampled_mask = self.player.ppo_agent.act.call_args.args
        self.assertEqual(candidates(observation)[action, FEATURE_NAMES.index("repeat_immunity")], .5)
        np.testing.assert_array_equal(sampled_mask, mask)
        self.assertIs(order.first_order.order, self.battle.available_moves[0][0])
        self.assertEqual(order.first_order.move_target, 1)
        self.assertIs(order.second_order.order, self.battle.available_moves[1][3])
        self.assertEqual(order.second_order.move_target, 0)
        self.assertEqual(self.player._last_action[self.battle.battle_tag], action)


if __name__ == "__main__":
    unittest.main()
