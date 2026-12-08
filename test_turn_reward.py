import json
import tempfile
import unittest
from pathlib import Path
from threading import RLock
from types import SimpleNamespace as NS
from unittest.mock import patch
from unittest.mock import AsyncMock
import numpy as np

from players import PPODoublesPlayer
from ppo import RolloutBuffer
from turn_reward import TurnRewardPlayer
from poke_env.environment.double_battle import DoubleBattle
from poke_env.ps_client import AccountConfiguration
from config import LOCAL_SERVER, TRAIN_FORMAT, LEGACY_OBS_DIM


def fake_choose(player, battle):
    tag = battle.battle_tag
    if tag in player._last_obs:
        player.buffer.add(player._last_obs[tag], player._last_action[tag], 0,
                          player.transition_reward(battle), False, 0, [True])
    n = len(player.buffer)
    for name, value in [('_last_obs', f'obs{n}'), ('_last_action', n),
                        ('_last_logprob', 0), ('_last_value', 0),
                        ('_last_action_mask', [True])]:
        getattr(player, name)[tag] = value
    return 'order'


def make_player(directory):
    player = object.__new__(TurnRewardPlayer)
    player.training = True
    player.buffer = RolloutBuffer()
    for attr in ('_last_obs', '_last_action', '_last_logprob', '_last_value',
                 '_last_action_mask', '_selection_decisions', '_turn_rewards',
                 '_reward_protocol'):
        setattr(player, attr, {})
    player._turn_reward_lock = RLock()
    player.reward_log_path = Path(directory) / 'rewards.jsonl'
    return player


def battle():
    return NS(battle_tag='battle-test', player_role='p1', turn=1,
              finished=False, won=False, lost=False, force_switch=[False, False],
              last_request={})


def record(player, b, text):
    state = player._state(b)
    state.ledger.record([line.split('|') for line in text.splitlines()])
    player._collect(state)


INITIAL = ('|switch|p1a: Own|Pikachu, L50|100/100\n'
           '|switch|p2a: Foe|Eevee, L50|100/100\n|turn|1')
HIT = '|move|p1a: Own|Thunderbolt|p2a: Foe\n|-damage|p2a: Foe|50/100'


class PlayerRewardTests(unittest.TestCase):
    def test_turn_feedback_goes_to_normal_action_not_forced_replacement(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(PPODoublesPlayer, '_choose_move', fake_choose):
            p, b = make_player(directory), battle()
            record(p, b, INITIAL)
            p._selection_decisions[b.battle_tag] = (0, 0, 0, 0, [True])
            p._choose_move(b)  # Normal turn 1, still pending.
            b.force_switch = [True, False]
            p._choose_move(b)  # The normal action is now buffer[0].
            record(p, b, HIT + '\n|turn|2')
            self.assertAlmostEqual(p.buffer.rewards[0], .02)
            b.force_switch = [False, False]
            b.turn = 2
            p._choose_move(b)  # buffer[1] is the forced choice, reward zero.
            self.assertEqual(p.buffer.rewards[1], 0)
            record(p, b, '|move|p1a: Own|Thunderbolt|p2a: Foe\n'
                         '|-damage|p2a: Foe|0 fnt\n|faint|p2a: Foe\n|win|User')
            b.finished, b.won = True, True
            p.finalize_battle(b)
            self.assertEqual(p.buffer.dones, [False, False, True, True])
            self.assertAlmostEqual(p.buffer.rewards[2], 1.10)
            self.assertEqual(p.buffer.rewards[3], 1)
            lines = p.reward_log_path.read_text(encoding='utf-8').splitlines()
            summary = json.loads(lines[-1])
            self.assertAlmostEqual(summary['auxiliary'], .12)
            self.assertEqual(summary['unapplied_turns'], [])
            p.finalize_battle(b)
            self.assertEqual(p.reward_log_path.read_text(encoding='utf-8').splitlines(), lines)
            self.assertFalse(p._turn_rewards)

    def test_final_turn_after_forced_choice_is_not_lost(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(PPODoublesPlayer, '_choose_move', fake_choose):
            p, b = make_player(directory), battle()
            record(p, b, INITIAL)
            p._choose_move(b)
            b.force_switch = [True, False]
            p._choose_move(b)
            record(p, b, HIT + '\n|win|User')
            b.finished, b.won = True, True
            p.finalize_battle(b)
            self.assertEqual(len(p.buffer), 2)
            self.assertAlmostEqual(p.buffer.rewards[0], .02)
            self.assertEqual(p.buffer.rewards[1], 1)

    def test_retry_same_turn_rewards_only_latest_normal_choice(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(PPODoublesPlayer, '_choose_move', fake_choose):
            p, b = make_player(directory), battle()
            record(p, b, INITIAL)
            p._choose_move(b)
            p._choose_move(b)  # Server rejected the first decision.
            record(p, b, HIT + '\n|turn|2')
            self.assertEqual(p.buffer.rewards, [0])
            b.turn = 2
            p._choose_move(b)
            self.assertEqual(p.buffer.rewards[0], 0)
            self.assertAlmostEqual(p.buffer.rewards[1], .02)

    def test_selection_only_termination_preserves_result_reward(self):
        with tempfile.TemporaryDirectory() as directory:
            p, b = make_player(directory), battle()
            p._state(b)
            p._selection_decisions[b.battle_tag] = (0, 0, 0, 0, [True])
            b.finished, b.lost = True, True
            p.finalize_battle(b)
            self.assertEqual(p.buffer.rewards, [-1])
            self.assertTrue(p.buffer.dones[0])

    def test_independent_battles_do_not_share_reward_budgets(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(PPODoublesPlayer, '_choose_move', fake_choose):
            p = make_player(directory)
            for index in range(2):
                b = battle()
                b.battle_tag += str(index)
                record(p, b, INITIAL)
                p._choose_move(b)
                record(p, b, HIT + '\n|win|User')
                b.finished, b.won = True, True
                p.finalize_battle(b)
            self.assertEqual(len(p.buffer), 2)
            self.assertTrue(all(abs(value - 1.02) < 1e-8 for value in p.buffer.rewards))


class RealProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_real_dispatcher_and_requests_close_and_reward_final_turn(self):
        class Agent:
            def act(self, obs, mask):
                index = 0 if obs[LEGACY_OBS_DIM] > .5 else 111
                return (index if mask[index] else int(np.flatnonzero(mask)[0])), 0., 0.

        with tempfile.TemporaryDirectory() as directory:
            p = TurnRewardPlayer(
                ppo_agent=Agent(), training=True,
                reward_log_path=Path(directory) / 'rewards.jsonl',
                account_configuration=AccountConfiguration('turnrewardtest', None),
                battle_format=TRAIN_FORMAT, server_configuration=LOCAL_SERVER,
                start_listening=False,
                team='Pikachu\n- Thunderbolt\n\nRaichu\n- Protect\n\nEevee\n- Protect\n\nUmbreon\n- Protect')
            p.ps_client.send_message = AsyncMock()
            b = DoubleBattle('battle-test-real-rewards', p.username, p.logger, 9)
            p._battles[b.battle_tag] = b
            p._battle_count_queue.put_nowait(None)
            members = []
            for index, species in enumerate(('Pikachu', 'Raichu', 'Eevee', 'Umbreon')):
                members.append(dict(ident='p1: ' + species, details=species + ', L50',
                                    condition='100/100', active=index < 2,
                                    stats={name: 100 for name in ('atk', 'def', 'spa', 'spd', 'spe')},
                                    moves=['thunderbolt'] if index == 0 else ['protect'],
                                    baseAbility='static', item=''))

            async def send(*lines):
                events = [line.split('|') for line in lines]
                await p._handle_battle_message([['>' + b.battle_tag], *events])

            preview = dict(teamPreview=True, maxChosenTeamSize=4, rqid=1,
                           side=dict(name=p.username, id='p1', pokemon=members))
            await send('|player|p1|' + p.username + '|266|', '|player|p2|other|101|',
                       '|request|' + json.dumps(preview), '|teampreview|4')
            active = dict(rqid=2, active=[dict(moves=[dict(id='thunderbolt', move='Thunderbolt',
                                                        pp=24, maxpp=24, target='normal', disabled=False)]),
                                         dict(moves=[dict(id='protect', move='Protect', pp=16,
                                                          maxpp=16, target='self', disabled=False)])],
                          side=dict(name=p.username, id='p1', pokemon=members))
            await send('|start', '|switch|p1a: Pikachu|Pikachu, L50|100/100',
                       '|switch|p1b: Raichu|Raichu, L50|100/100',
                       '|switch|p2a: Eevee|Eevee, L50|100/100',
                       '|switch|p2b: Umbreon|Umbreon, L50|100/100',
                       '|turn|1', '|request|' + json.dumps(active))
            self.assertIn(b.battle_tag, p._last_obs)
            await send('|move|p1a: Pikachu|Thunderbolt|p2a: Eevee',
                       '|-damage|p2a: Eevee|0 fnt', '|faint|p2a: Eevee',
                       '|win|' + p.username)
            self.assertTrue(b.finished)
            p.finalize_battle(b)
            self.assertEqual(len(p.buffer), 2)
            self.assertAlmostEqual(p.buffer.rewards[0], 1.12)
            self.assertEqual(p.buffer.rewards[1], 1.)
            self.assertFalse(p._turn_rewards)
            self.assertFalse(p._reward_protocol)


if __name__ == '__main__':
    unittest.main()
