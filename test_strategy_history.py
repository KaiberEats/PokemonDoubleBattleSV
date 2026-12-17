import unittest
import json
from unittest.mock import AsyncMock, patch
from types import SimpleNamespace as NS
import numpy as np
import torch
from rich_observation import BattleFlow
from strategy_history import recent_history_features, observed_outcomes, HISTORY_STEPS, HISTORY_WIDTH
from config import (OBS_DIM, PPOConfig, HISTORY_SEQUENCE_OFFSET, LEGACY_OBS_DIM,
                    SPECIES_OBS_DIM, SPECIES_FEATURE_DIM, SELECTION_ROLE_OFFSET, STRATEGY_OFFSET, PRE_QUALITY_OBS_DIM)
from ppo import PPOAgent, RolloutBuffer
from players import PPODoublesPlayer

def flow(text):
    value = BattleFlow()
    value.record([row.split('|') for row in text.splitlines()])
    return value

class RecentSequenceTests(unittest.TestCase):
    def test_order_is_preserved_private_messages_and_current_future_turns_are_excluded(self):
        a = flow('|turn|1\n|move|p1a: A|Protect|p1a: A\n|move|p2a: B|Tackle|p1a: A\n|upkeep\n|turn|2')
        b = flow('|turn|1\n|move|p2a: B|Tackle|p1a: A\n|move|p1a: A|Protect|p1a: A\n|upkeep\n|turn|2')
        battle = NS(turn=2,player_role='p1')
        before = recent_history_features(battle,a)
        self.assertFalse(np.array_equal(before,recent_history_features(battle,b)))
        a.record([['','request','PRIVATE'],['','move','p1a: A','Surf','p2a: B']])
        np.testing.assert_array_equal(before,recent_history_features(battle,a))
        self.assertFalse(recent_history_features(NS(turn=1,player_role='p1'),a).any())
        self.assertEqual(before.reshape(HISTORY_STEPS,HISTORY_WIDTH)[:,0].sum(),2)

    def test_actual_outcome_targets_require_complete_executed_turn(self):
        text='|turn|1\n|move|p1a: A|Shadow Ball|p2a: B\n|-immune|p2a: B\n|move|p2a: B|Tackle|p1a: A\n|move|p1b: C|Tackle|p2a: B\n|-damage|p2a: B|0 fnt\n|faint|p2a: B'
        f=flow(text)
        self.assertFalse(observed_outcomes(f,1,'p1')[1].any())
        f.record([['','upkeep']])
        y,known=observed_outcomes(f,1,'p1')
        np.testing.assert_array_equal(y,[1,1,1]);np.testing.assert_array_equal(known,[1,1,1])
        absent=flow('|turn|1\n|cant|p1a: A|flinch\n|upkeep')
        self.assertFalse(observed_outcomes(absent,1,'p1')[1].any())

    def test_delayed_labels_reach_normal_transition_and_not_forced_replacement(self):
        p=object.__new__(PPODoublesPlayer);p.buffer=RolloutBuffer()
        p._last_decision_context={'x':(1,False)};p._outcome_targets={}
        f=flow('|turn|1\n|move|p1a: A|Shadow Ball|p2a: B\n|-immune|p2a: B')
        p._battle_flows={'x':f};b=NS(battle_tag='x',player_role='p1')
        p.buffer.add(np.zeros(OBS_DIM),0,0,0,False,0,np.ones(729,bool));p._link_outcome_target(b,0)
        p._refresh_outcome_targets(b);self.assertFalse(p.buffer.aux_masks[0].any())
        p._last_decision_context['x']=(1,True)
        p.buffer.add(np.zeros(OBS_DIM),0,0,0,False,0,np.ones(729,bool));p._link_outcome_target(b,1)
        f.record([['','upkeep'],['','turn','2']]);p._refresh_outcome_targets(b)
        self.assertEqual(p.buffer.aux_targets[0][1],1)
        self.assertEqual(p.buffer.aux_masks[0][1],1)
        self.assertFalse(p.buffer.aux_masks[1].any())

class OutcomeAttributionRegressionTests(unittest.TestCase):
    def test_same_turn_retry_never_labels_rejected_action(self):
        class Agent:
            def __init__(self): self.actions = iter((0, 1, 2))
            def act(self, obs, mask): return next(self.actions), 0., 0.
        p = object.__new__(PPODoublesPlayer)
        p.training, p.ppo_agent, p.buffer, p.block_fake_out = True, Agent(), RolloutBuffer(), False
        for name in ('_last_obs', '_last_action', '_last_logprob', '_last_value', '_last_action_mask',
                     '_last_decision_context', '_outcome_targets', '_final_outcomes'):
            setattr(p, name, {})
        f = flow('|turn|1')
        p._battle_flows = {'retry': f}
        p._observation = lambda _: np.zeros(OBS_DIM, np.float32)
        b = NS(battle_tag='retry', player_role='p1', turn=1, force_switch=[False, False], last_request={})
        with patch('players.legal_action_mask', return_value=np.ones(729, bool)), \
                patch('players.action_to_order', return_value='order'), patch('players.audit_action_order'):
            p._choose_move(b)
            p._choose_move(b)  # first normal choice rejected; same-turn retry
            self.assertEqual(p.buffer.actions, [0])
            f.record([row.split('|') for row in ('|move|p1a: A|Shadow Ball|p2a: B\n'
                                                '|-immune|p2a: B\n|upkeep\n|turn|2').splitlines()])
            p._refresh_outcome_targets(b)
            self.assertFalse(p.buffer.aux_masks[0].any())
            b.turn = 2
            p._choose_move(b)
        self.assertEqual(p.buffer.actions, [0, 1])
        self.assertFalse(p.buffer.aux_masks[0].any())
        np.testing.assert_array_equal(p.buffer.aux_masks[1], [1, 1, 0])
        self.assertEqual(p.buffer.aux_targets[1][1], 1.)

    def test_residual_immunity_is_not_an_executed_attack_immunity(self):
        for phase in ('|-weather|Sandstorm|[upkeep]\n', ''):
            f = flow('|turn|1\n|move|p1a: A|Protect|p1a: A\n' + phase +
                     '|-immune|p2a: B|[from] Sandstorm\n|upkeep')
            values, mask = observed_outcomes(f, 1, 'p1')
            self.assertEqual(values[1], 0.)
            self.assertEqual(mask[1], 1.)
        f = flow('|turn|1\n|move|p1a: A|Thunderbolt|p2a: B\n'
                 '|-immune|p2a: B|[from] ability: Volt Absorb\n|upkeep')
        self.assertEqual(observed_outcomes(f, 1, 'p1')[0][1], 1.)

    def test_ko_requires_matching_target_and_direct_zero_hp_damage(self):
        cases = [('|-damage|p2a: B|50/100\n|faint|p2a: B', 0),
                 ('|-damage|p2a: B|0 fnt\n|faint|p2b: C', 0),
                 ('|-damage|p2a: B|0 fnt|[from] psn\n|faint|p2a: B', 0),
                 ('|-damage|p2a: B|0 fnt\n|faint|p2a: B', 1),
                 ('|-damage|p2a: B|0 fnt\n|-damage|p2b: C|0 fnt\n|faint|p2a: B\n|faint|p2b: C', 1)]
        for events, expected in cases:
            with self.subTest(events=events):
                f = flow('|turn|1\n|move|p1a: A|Dazzling Gleam|p2a: B\n' + events + '\n|upkeep')
                values, mask = observed_outcomes(f, 1, 'p1')
                self.assertEqual(values[0], expected)
                self.assertEqual(mask[0], 1.)


class FinalProtocolOutcomeTests(unittest.IsolatedAsyncioTestCase):
    async def test_final_normal_outcome_survives_handler_cleanup_until_external_finalize(self):
        from poke_env.environment.double_battle import DoubleBattle
        from poke_env.ps_client import AccountConfiguration
        from config import TRAIN_FORMAT, LOCAL_SERVER
        class Agent:
            def act(self, obs, mask):
                preferred = 0 if obs[LEGACY_OBS_DIM] > .5 else 111
                return (preferred if mask[preferred] else int(np.flatnonzero(mask)[0])), 0., 0.
        p = PPODoublesPlayer(ppo_agent=Agent(), training=True,
            account_configuration=AccountConfiguration('auxprotocoltest', None),
            battle_format=TRAIN_FORMAT, server_configuration=LOCAL_SERVER, start_listening=False,
            team='Pikachu\n- Thunderbolt\n\nRaichu\n- Protect\n\nEevee\n- Protect\n\nUmbreon\n- Protect')
        p.ps_client.send_message = AsyncMock()
        b = DoubleBattle('battle-test-final-aux', p.username, p.logger, 9)
        p._battles[b.battle_tag] = b
        p._battle_count_queue.put_nowait(None)
        members = []
        for index, species in enumerate(('Pikachu', 'Raichu', 'Eevee', 'Umbreon')):
            members.append(dict(ident='p1: ' + species, details=species + ', L50',
                condition='100/100', active=index < 2,
                stats={name: 100 for name in ('atk', 'def', 'spa', 'spd', 'spe')},
                moves=['thunderbolt'] if index == 0 else ['protect'], baseAbility='static', item=''))
        async def send(*lines):
            await p._handle_battle_message([['>' + b.battle_tag], *[line.split('|') for line in lines]])
        preview = dict(teamPreview=True, maxChosenTeamSize=4, rqid=1,
                       side=dict(name=p.username, id='p1', pokemon=members))
        await send('|player|p1|' + p.username + '|266|', '|player|p2|other|101|',
                   '|request|' + json.dumps(preview), '|teampreview|4')
        active = dict(rqid=2, active=[dict(moves=[dict(id='thunderbolt', move='Thunderbolt',
                pp=24, maxpp=24, target='normal', disabled=False)]),
                dict(moves=[dict(id='protect', move='Protect', pp=16, maxpp=16, target='self', disabled=False)])],
                side=dict(name=p.username, id='p1', pokemon=members))
        await send('|start', '|switch|p1a: Pikachu|Pikachu, L50|100/100',
                   '|switch|p1b: Raichu|Raichu, L50|100/100',
                   '|switch|p2a: Eevee|Eevee, L50|100/100',
                   '|switch|p2b: Umbreon|Umbreon, L50|100/100', '|turn|1',
                   '|request|' + json.dumps(active))
        await send('|move|p1a: Pikachu|Thunderbolt|p2a: Eevee', '|-damage|p2a: Eevee|0 fnt',
                   '|faint|p2a: Eevee', '|move|p2b: Umbreon|Tackle|p1b: Raichu',
                   '|-damage|p1b: Raichu|90/100', '|win|' + p.username)
        self.assertTrue(b.finished)
        self.assertNotIn(b.battle_tag, p._battle_flows)
        self.assertIn(b.battle_tag, p._final_outcomes)
        self.assertEqual(len(p.buffer), 0)
        p.finalize_battle(b)
        self.assertEqual(len(p.buffer), 2)
        np.testing.assert_array_equal(p.buffer.aux_targets[0], [1, 0, 1])
        np.testing.assert_array_equal(p.buffer.aux_masks[0], [1, 1, 1])
        self.assertFalse(p.buffer.aux_masks[1].any())  # selection episode
        self.assertFalse(p._final_outcomes)
        self.assertFalse(p._last_decision_context)
        self.assertFalse(p._outcome_targets)
        p.finalize_battle(b)
        self.assertEqual(len(p.buffer), 2)


class StrategyLearningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads=torch.get_num_threads();torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls):torch.set_num_threads(cls.threads)

    def test_observed_auxiliary_targets_train_head_and_recurrent_history(self):
        agent=PPOAgent(PPOConfig(hidden_dim=16,epochs=3,value_coef=0.,entropy_coef=0.,auxiliary_coef=1.))
        buffer=RolloutBuffer();mask=np.zeros(729,bool);mask[1]=True
        for sign,label in ((1.,1.),(-1.,0.)):
            obs=np.zeros(OBS_DIM,np.float32)
            seq=obs[HISTORY_SEQUENCE_OFFSET:PRE_QUALITY_OBS_DIM].reshape(HISTORY_STEPS,HISTORY_WIDTH)
            seq[:3,0]=1.;seq[:3,2]=sign
            action,lp,v=agent.act(obs,mask)
            buffer.add(obs,action,lp,0.,True,v,mask,aux_targets=[label,0,0],aux_masks=[1,0,0])
        before=agent.net.history_gru.weight_ih_l0.detach().clone()
        head=agent.net.aux_head.weight.detach().clone()
        agent.update(buffer)
        self.assertFalse(torch.equal(head,agent.net.aux_head.weight))
        self.assertFalse(torch.equal(before,agent.net.history_gru.weight_ih_l0))
        self.assertEqual(agent.last_update_metrics['auxiliary_labels'],2)
        self.assertTrue(np.isfinite(agent.last_update_metrics['auxiliary_loss']))
        joined=RolloutBuffer();joined.extend(buffer)
        np.testing.assert_array_equal(joined.aux_masks,buffer.aux_masks)

    def test_unknown_prediction_labels_do_not_train_auxiliary_head(self):
        agent=PPOAgent(PPOConfig(hidden_dim=16,epochs=1,value_coef=0.,entropy_coef=0.))
        obs=np.zeros(OBS_DIM,np.float32);mask=np.zeros(729,bool);mask[0]=True
        a,lp,v=agent.act(obs,mask);buf=RolloutBuffer();buf.add(obs,a,lp,0.,True,v,mask)
        before=agent.net.aux_head.weight.detach().clone();agent.update(buf)
        torch.testing.assert_close(before,agent.net.aux_head.weight,rtol=0,atol=0)
        self.assertEqual(agent.last_update_metrics['auxiliary_labels'],0)

    def test_selection_lead_and_bench_encoders_receive_distinct_learning(self):
        agent=PPOAgent(PPOConfig(hidden_dim=16,epochs=1))
        buf=RolloutBuffer();mask=np.zeros(729,bool);mask[:360]=True
        for sign in (1.,-1.):
            obs=np.zeros(OBS_DIM,np.float32);obs[LEGACY_OBS_DIM]=1.
            obs[LEGACY_OBS_DIM+1:SPECIES_OBS_DIM].reshape(12,SPECIES_FEATURE_DIM)[:,0]=1.
            roles=obs[SELECTION_ROLE_OFFSET:STRATEGY_OFFSET].reshape(6,8)
            roles[:,:4]=np.arange(6)[:,None]/5.;roles[:,4:]=np.arange(5,-1,-1)[:,None]/5.
            a,lp,v=agent.act(obs,mask);buf.add(obs,a,lp,sign,True,v,mask)
        agent.update(buf)
        self.assertGreater(agent.net.selection.lead_role_encoder.weight.abs().sum().item(),0.)
        self.assertGreater(agent.net.selection.bench_role_encoder.weight.abs().sum().item(),0.)

if __name__=='__main__':unittest.main()
