import asyncio
from copy import deepcopy
from types import SimpleNamespace as NS
from pathlib import Path
import tempfile
import unittest
from unittest.mock import AsyncMock,patch
import numpy as np
import torch
from config import (OBS_DIM,ACTION_TACTICS_OFFSET,QUALITY_OFFSET,LEGACY_OBS_DIM,PPOConfig)
from damage_ranking import damage_ranking_loss
from matchup_curriculum import MatchupCurriculum
from ppo import PPOAgent,RolloutBuffer
import test_deferred_requests as protocol_cases
from test_preview_protocol import PreviewPlayer
from players import PPODoublesPlayer
import train_refined
from decision_trace import record_decision
from test_action_tactics import battle


def comparison(slot=0):
    obs=torch.zeros(1,OBS_DIM);logits=torch.zeros(1,729,requires_grad=True)
    legal=torch.zeros(1,729,dtype=torch.bool)
    weak,strong=(4*27,9*27) if slot==0 else (4,9)
    legal[0,[weak,strong]]=True
    table=obs[:,ACTION_TACTICS_OFFSET:ACTION_TACTICS_OFFSET+729*16].reshape(1,729,16)
    table[0,weak,0]=.05;table[0,strong,0]=.3
    q=obs[:,QUALITY_OFFSET:].reshape(1,2,27,16)
    q[0,slot,[4,9],0]=1;q[0,slot,[4,9],1]=1
    q[0,slot,[4,9],3]=1;q[0,slot,[4,9],7]=1
    return obs,logits,legal,weak,strong


class RankingTests(unittest.TestCase):
    def test_same_target_attack_preference_gradient_and_detached_teacher(self):
        for slot in (0,1):
            obs,logits,legal,weak,strong=comparison(slot)
            obs.requires_grad_(True)
            loss,count=damage_ranking_loss(obs,logits,legal)
            self.assertEqual(count,1);loss.backward()
            self.assertGreater(logits.grad[0,weak],0)
            self.assertLess(logits.grad[0,strong],0)
            self.assertIsNone(obs.grad)

    def test_no_teacher_for_illegal_status_friendly_uncertain_or_field_risk_cases(self):
        for kind in ('illegal','status','ally','unsupported','field','priority','preview','no_gain'):
            obs,logits,legal,weak,strong=comparison()
            q=obs[:,QUALITY_OFFSET:].reshape(1,2,27,16)
            t=obs[:,ACTION_TACTICS_OFFSET:ACTION_TACTICS_OFFSET+729*16].reshape(1,729,16)
            if kind=='illegal':legal[0,strong]=False
            if kind=='status':q[0,0,9,7]=0;q[0,0,9,8]=1
            if kind=='ally':q[0,0,9,4]=1
            if kind=='unsupported':t[0,strong,12]=.5
            if kind=='field':t[0,strong,11]=.2
            if kind=='priority':t[0,strong,13]=.5
            if kind=='preview':obs[0,LEGACY_OBS_DIM]=1
            if kind=='no_gain':t[0,strong,0]=.08
            loss,count=damage_ranking_loss(obs,logits,legal)
            self.assertEqual(count,0,kind);self.assertEqual(loss.item(),0,kind)

    def test_partner_action_and_enemy_target_must_remain_identical(self):
        for different in (9*27+1,10*27):
            obs,logits,legal,weak,strong=comparison()
            legal[0,strong]=False;legal[0,different]=True
            self.assertEqual(damage_ranking_loss(obs,logits,legal)[1],0)

    def test_352200_reconstruction_prefers_thunderbolt_over_ice_beam_at_primarina(self):
        from test_action_tactics import mon,battle,move_action
        from state_encoder import embed_battle
        from action_mapper import legal_action_mask
        b=battle([mon('porygon2',('icebeam','thunderbolt','recover','trickroom')),
                  mon('primarina',('protect',))],
                 [mon('primarina',('hypervoice',)),mon('porygon2',('icebeam',))])
        obs=torch.from_numpy(embed_battle(b))[None]
        mask=torch.from_numpy(legal_action_mask(b))[None]
        weak=move_action(0,1)*27+move_action(0,0)
        strong=move_action(1,1)*27+move_action(0,0)
        self.assertTrue(mask[0,weak]);self.assertTrue(mask[0,strong])
        logits=torch.zeros(1,729,requires_grad=True)
        loss,n=damage_ranking_loss(obs,logits,mask)
        self.assertGreater(n,0);loss.backward()
        self.assertGreater(logits.grad[0,weak],logits.grad[0,strong])

    def test_351467_both_dark_opponents_are_known_immunity_not_an_empty_observation(self):
        from test_action_tactics import mon,battle,move_action
        from state_encoder import embed_battle
        from decision_quality import describe_quality
        b=battle([mon('armarouge',('expandingforce','armorcannon','protect')),
                  mon('indeedeef',('followme',))],
                 [mon('chiyu',('darkpulse',)),mon('incineroar',('knockoff',))])
        from poke_env.environment import Field
        b._fields={Field.PSYCHIC_TERRAIN:1}
        r=describe_quality(b)
        self.assertEqual(r['features'][0,move_action(0,1),14],1.)
        self.assertGreater(np.count_nonzero(embed_battle(b)[QUALITY_OFFSET:]),0)

    def test_real_guarded_ppo_can_learn_from_comparison_without_reward_or_legal_bans(self):
        old_threads=torch.get_num_threads();torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,old_threads)
        obs,_,legal,weak,strong=comparison()
        agent=PPOAgent(PPOConfig(hidden_dim=16,mini_batch_size=2,epochs=1,lr=1e-3,
            damage_rank_coef=1.,quality_strength=1.,quality_loss_coef=0.,
            value_coef=0.,auxiliary_coef=0.,entropy_coef=0.,target_kl=.1))
        with torch.no_grad():agent.net.pi.bias[weak]=2.
        def probs():
            with torch.no_grad():
                logits,_=agent.net(obs.to(agent.device))
                return logits.masked_fill(~legal.to(agent.device),-1e9).softmax(-1)[0].cpu()
        before=probs();buf=RolloutBuffer()
        for _ in range(2):
            action,lp,value=agent.act(obs[0].numpy(),legal[0].numpy())
            buf.add(obs[0].numpy(),action,lp,0.,True,value,legal[0].numpy())
        # Remove PPO advantages to isolate the comparison objective.
        agent.compute_gae=lambda *args:(np.zeros(2,np.float32),np.zeros(2,np.float32))
        agent.update(buf);after=probs()
        self.assertGreater(agent.last_update_metrics['damage_rank_pairs'],0)
        self.assertGreater(agent.last_update_metrics['updates_accepted'],0)
        self.assertGreater(after[strong],before[strong]);self.assertGreater(after[weak],0)
        self.assertLessEqual(agent.last_update_metrics['kl_guard'],.1)
        # A stricter guard must also roll back a comparison-driven update.
        saved=deepcopy(agent.net.state_dict());old_opt=deepcopy(agent.opt.state_dict())
        agent.cfg.target_kl=1e-12;fresh=RolloutBuffer()
        for _ in range(2):
            action,lp,value=agent.act(obs[0].numpy(),legal[0].numpy())
            fresh.add(obs[0].numpy(),action,lp,0.,True,value,legal[0].numpy())
        agent.update(fresh)
        self.assertEqual(agent.last_update_metrics['updates_accepted'],0)
        self.assertEqual(agent.last_update_metrics['stop_reason'],'target_kl')
        for key,value in saved.items():torch.testing.assert_close(agent.net.state_dict()[key],value,rtol=0,atol=0)
        for key,values in old_opt['state'].items():
            for name,value in values.items():
                if isinstance(value,torch.Tensor):torch.testing.assert_close(agent.opt.state_dict()['state'][key][name],value,rtol=0,atol=0)

    def test_preview_entropy_exploration_is_opt_in_and_covered_by_kl_guard(self):
        from test_bounded_ppo import Agent,rollout
        from bounded_ppo import update_minibatches
        old_threads=torch.get_num_threads();torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads,old_threads)
        agent=Agent(lr=.001,preview_entropy_coef=.05,epochs=1)
        with torch.no_grad():agent.net.policy.bias[0]=2.
        buf=rollout(agent,rewards=(0.,0.,0.,0.),preview=(1,1,0,0))
        agent.compute_gae=lambda *args:(np.zeros(4,np.float32),np.zeros(4,np.float32))
        initial=torch.distributions.Categorical(logits=torch.tensor([2.,0.])).entropy().item()
        metrics=update_minibatches(agent,buf)
        self.assertGreater(metrics['preview_entropy'],initial)
        self.assertLessEqual(metrics['kl_guard'],agent.cfg.target_kl)


class FocusTests(unittest.TestCase):
    def report(self,rates,phase):
        return dict(phase=phase,purpose='development',complete=True,
            cells=[dict(learner_team=a,opponent_team=b,battles=30,win_rate=rates.get((a,b),.95))
                   for a in ('team1','team2','team3','team4','team5') for b in ('team1','team2','team3','team4','team5')])
    def test_half_balanced_half_focused_and_confirmation_rejected(self):
        c=MatchupCurriculum(tuple('team'+str(i) for i in range(1,6)),focus_count=7)
        report=self.report({('team5','team5'):.3,('team3','team4'):.26,('team1','team1'):.61},'development_1')
        schedule=c.schedule(1000,report,rng=__import__('random').Random(4))
        from collections import Counter
        counts=Counter(schedule)
        self.assertEqual(c.last_summary['uniform_battles'],500)
        self.assertEqual(set(c.focus_pairs),{('team5','team5'),('team3','team4'),('team1','team1')})
        self.assertTrue(all(counts[pair]>=20 for pair in c.pairs))
        self.assertEqual(counts['team2','team2'],20)
        self.assertGreater(counts['team5','team5'],100)
        with self.assertRaises(ValueError):c.schedule(100,{**report,'purpose':'confirmation'})
    def test_ema_updates_once_per_new_development_report(self):
        c=MatchupCurriculum(('team1','team2','team3','team4','team5'),focus_count=1)
        a=self.report({('team5','team5'):.2},'development_1');c.weights(a)
        b=self.report({('team5','team5'):1.},'development_2');c.weights(b)
        self.assertAlmostEqual(c._ema_rates['team5','team5'],.6)
        c.weights(deepcopy(b));self.assertAlmostEqual(c._ema_rates['team5','team5'],.6)
        for n in range(3,7):c.weights(self.report({('team5','team5'):1.},'development_'+str(n)))
        self.assertNotIn(('team5','team5'),c.focus_pairs)


class SyncedPreviewPlayer(PreviewPlayer):
    _action_request_ready=PPODoublesPlayer._action_request_ready

class PPOProtocolTests(protocol_cases.DeferredTests):
    def setup_player(self):
        with patch.object(protocol_cases,'ReadyPlayer',SyncedPreviewPlayer):return super().setup_player()


class TraceTests(unittest.TestCase):
    def test_first_turn_and_suspicious_choices_are_recorded_without_an_extra_forward(self):
        import json
        from state_encoder import embed_battle
        from action_mapper import legal_action_mask
        b=battle();b.turn=1
        obs=embed_battle(b);mask=legal_action_mask(b);action=int(np.flatnonzero(mask)[0])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'decisions.jsonl'
            self.assertTrue(record_decision(path,b,obs,action,mask))
            row=json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(row['turn'],1);self.assertFalse(row['missing_opponent_active'])
            self.assertEqual(len(row['choices']),2);self.assertEqual(len(row['joint_tactics']),16)
            b.turn=2;clean=obs.copy();clean[QUALITY_OFFSET:]=0
            self.assertFalse(record_decision(path,b,clean,action,mask))


class RefinedRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_wrapper_routes_reviewed_defaults_to_existing_guarded_pipeline(self):
        with patch.object(train_refined.shared,'main',new_callable=AsyncMock,return_value={'completed':True}) as run:
            await train_refined.main(battles=5000)
        options=run.await_args.kwargs
        self.assertEqual(options['load_model'],'models/latest_20261217_061348.pt')
        self.assertEqual(options['save_model'],'models/refined.pt')
        self.assertEqual((options['battles'],options['parallel_battles'],options['focus_matchups']),(5000,20,7))
        self.assertEqual(options['eval_per_matchup'],30)
        self.assertEqual(options['damage_rank_coef'],.05)
        self.assertEqual(options['preview_entropy_coef'],.03)
        self.assertEqual(options['trainer_name'],'train_refined')
        self.assertTrue(options['record_decisions'])


if __name__=='__main__':unittest.main()
