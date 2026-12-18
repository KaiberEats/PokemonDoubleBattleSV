import asyncio
from collections import Counter
from contextlib import ExitStack
import random
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock,Mock,patch
import numpy as np
import torch
from torch import nn
import latest_validation as validation

NAMES=tuple('team'+str(i) for i in range(1,6))

def rows_for(n,diagonal=True):
    return [dict(learner_team=a,opponent_team=b,result='win'if a==b and diagonal else'loss')
            for a in NAMES for b in NAMES for _ in range(n)]

class TinyNet(nn.Module):
    def __init__(self):
        super().__init__();self.logits=nn.Parameter(torch.tensor([3.,1.,0.]))
    def forward(self,x):return self.logits.expand(len(x),-1),x.new_zeros(len(x))

class SummaryTests(unittest.TestCase):
    def test_equal25cells_and_legacy_mirror_weight_are_both_reported(self):
        report=validation.summarize_validation(rows_for(2),NAMES,2,phase='baseline',seed=1)
        self.assertTrue(report['complete']);self.assertEqual(report['total_battles'],50)
        self.assertAlmostEqual(report['mean_win_rate'],.2)
        self.assertAlmostEqual(report['evaluate_weighted_win_rate'],1/3)
        self.assertEqual(report['worst_win_rate'],0)
        self.assertEqual(len(report['cells']),25)
        self.assertTrue(all(row['battles']==2 for row in report['cells']))
        self.assertFalse(validation.qualifies(report,.9))
        self.assertLessEqual(report['wilson_95'][0],.2);self.assertGreaterEqual(report['wilson_95'][1],.2)

    def test_incomplete_validation_and_tampered_aggregate_cannot_qualify(self):
        partial=validation.summarize_validation(rows_for(2)[:-1],NAMES,2,phase='dev',seed=1)
        self.assertFalse(partial['complete']);self.assertIsNone(partial['mean_win_rate'])
        with self.assertRaises(ValueError):validation.verify_validation_report(partial,NAMES,2)
        report=validation.summarize_validation(rows_for(2),NAMES,2,phase='dev',seed=1)
        report['mean_win_rate']=1.;report['evaluate_weighted_win_rate']=1.
        fixed=validation.verify_validation_report(report,NAMES,2)
        self.assertAlmostEqual(fixed['mean_win_rate'],.2)
        self.assertFalse(validation.qualifies(fixed,.9))

    def test_development_rank_and_qualification_require_both_metrics(self):
        a=dict(complete=True,mean_win_rate=.92,evaluate_weighted_win_rate=.89,worst_win_rate=.4)
        b=dict(complete=True,mean_win_rate=.91,evaluate_weighted_win_rate=.91,worst_win_rate=.3)
        self.assertFalse(validation.qualifies(a,.9));self.assertTrue(validation.qualifies(b,.9))
        self.assertGreater(validation.development_rank(b),validation.development_rank(a))

    def test_frozen_argmax_keeps_forward_policy_and_mask_without_extra_bans(self):
        source=NS(device=torch.device('cpu'),net=TinyNet())
        frozen=validation.FrozenArgmaxAgent(source)
        with torch.no_grad():source.net.logits[:]=torch.tensor([0.,4.,0.])
        self.assertEqual(frozen.act(np.zeros(2),np.array([1,1,1]))[0],0)
        self.assertEqual(frozen.act(np.zeros(2),np.array([0,1,1]))[0],1)
        self.assertTrue(source.net.training)
        self.assertFalse(frozen.net.training)
        self.assertTrue(all(not p.requires_grad for p in frozen.net.parameters()))

class FakePlayer:
    made=[]
    def __init__(self,**kwargs):
        self.kwargs=kwargs;self.team=kwargs['team'];self.n_finished_battles=0;self.n_won_battles=0;self.n_lost_battles=0
        self.made.append(self)
    def update_team(self,team):self.team=team

class ValidationLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_every_ordered_pair_gets_exact_n_and_rng_mode_clients_are_restored(self):
        FakePlayer.made=[];source=NS(net=TinyNet(),device=torch.device('cpu'))
        cfg=NS(parallel_battles=3,error_log_path='unused.jsonl');calls=[]
        async def battle(learner,opponent,*args,**kwargs):
            random.random();np.random.rand();torch.rand(1)
            learner.n_finished_battles+=1
            if learner.team==opponent.team:learner.n_won_battles+=1
            else:learner.n_lost_battles+=1
            calls.append((learner.team,opponent.team));await asyncio.sleep(0)
        random.seed(123);np.random.seed(123);torch.manual_seed(123)
        states=(random.getstate(),np.random.get_state(),torch.get_rng_state().clone())
        with ExitStack() as stack:
            stack.enter_context(patch.object(validation,'PPODoublesPlayer',FakePlayer))
            stack.enter_context(patch.object(validation,'MaxDamageDoublesPlayer',FakePlayer))
            stack.enter_context(patch.object(validation,'run_training_battle',side_effect=battle))
            stop=stack.enter_context(patch.object(validation,'stop_players',new_callable=AsyncMock))
            report=await validation.validate_model(source,cfg,{name:name for name in NAMES},
                battles_per_matchup=2,seed=9,phase='development')
        self.assertEqual(Counter(calls),Counter({(a,b):2 for a in NAMES for b in NAMES}))
        self.assertEqual(len(FakePlayer.made),6);stop.assert_awaited_once()
        self.assertTrue(source.net.training);self.assertTrue(report['complete'])
        self.assertEqual(random.getstate(),states[0]);np.testing.assert_array_equal(np.random.get_state()[1],states[1][1])
        self.assertTrue(torch.equal(torch.get_rng_state(),states[2]))
        for player in FakePlayer.made[::2]:
            self.assertFalse(player.kwargs['training']);self.assertFalse(player.kwargs['block_fake_out'])

    async def test_failure_and_cancel_keep_partial_report_and_close_every_created_client(self):
        for error in (RuntimeError('server failed'),asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__),ExitStack() as stack:
                FakePlayer.made=[];source=NS(net=TinyNet(),device=torch.device('cpu'))
                stack.enter_context(patch.object(validation,'PPODoublesPlayer',FakePlayer))
                stack.enter_context(patch.object(validation,'MaxDamageDoublesPlayer',FakePlayer))
                stack.enter_context(patch.object(validation,'run_training_battle',new_callable=AsyncMock,side_effect=error))
                stop=stack.enter_context(patch.object(validation,'stop_players',new_callable=AsyncMock))
                state=random.getstate()
                with self.assertRaises(type(error))as captured:
                    await validation.validate_model(source,NS(parallel_battles=2,error_log_path='unused'),
                        {name:name for name in NAMES},battles_per_matchup=1,seed=1,phase='dev')
                self.assertFalse(captured.exception.validation_report['complete'])
                self.assertEqual(len(captured.exception.validation_report['cells']),25)
                stop.assert_awaited_once();self.assertEqual(random.getstate(),state)
                self.assertTrue(source.net.training)

class ConnectionAndProgressTests(unittest.IsolatedAsyncioTestCase):
    async def test_connection_preflight_closes_socket_and_describes_unreachable_server(self):
        writer=NS(close=Mock(),wait_closed=AsyncMock())
        with patch.object(validation.asyncio,'open_connection',new_callable=AsyncMock,return_value=(object(),writer)) as connect:
            await validation.check_showdown_connection()
        connect.assert_awaited_once()
        writer.close.assert_called_once();writer.wait_closed.assert_awaited_once()
        with patch.object(validation.asyncio,'open_connection',new_callable=AsyncMock,side_effect=ConnectionRefusedError()):
            with self.assertRaisesRegex(RuntimeError,'Cannot connect to Showdown'):
                await validation.check_showdown_connection()

    async def test_connection_preflight_has_a_bounded_timeout(self):
        async def hanging_connect(*args):await asyncio.Event().wait()
        with patch.object(validation.asyncio,'open_connection',side_effect=hanging_connect):
            with self.assertRaisesRegex(RuntimeError,'Start the Showdown server'):
                await validation.check_showdown_connection(timeout=.01)

    async def test_waiting_progress_is_visible_and_monitor_is_cleaned_after_success_or_failure(self):
        import io
        from contextlib import redirect_stdout
        for fail in (False,True):
            with self.subTest(fail=fail),ExitStack() as stack:
                source=NS(net=TinyNet(),device=torch.device('cpu'))
                stack.enter_context(patch.object(validation,'PPODoublesPlayer',FakePlayer))
                stack.enter_context(patch.object(validation,'MaxDamageDoublesPlayer',FakePlayer))
                async def battle(learner,opponent,*args,**kwargs):
                    await asyncio.sleep(.03)
                    if fail:raise TimeoutError('simulated battle timeout')
                    learner.n_finished_battles+=1;learner.n_won_battles+=1
                stack.enter_context(patch.object(validation,'run_training_battle',side_effect=battle))
                stack.enter_context(patch.object(validation,'stop_players',new_callable=AsyncMock))
                stream=io.StringIO();before=set(asyncio.all_tasks())
                with redirect_stdout(stream):
                    call=validation.validate_model(source,NS(parallel_battles=1,error_log_path='phase_errors.jsonl'),
                        {'team1':'team1'},battles_per_matchup=1,seed=1,phase='baseline',progress_interval=.005)
                    if fail:
                        with self.assertRaises(TimeoutError):await call
                    else:await call
                text=stream.getvalue()
                self.assertIn('preparing frozen evaluation policy; battles=1',text)
                self.assertIn('worker=1 started team1 vs team1',text)
                self.assertIn('completed=0/1',text)
                self.assertIn('waiting_on=worker=1:team1_vs_team1',text)
                if fail:self.assertIn('error_log=phase_errors.jsonl',text)
                else:self.assertIn('completed=1/1',text)
                self.assertFalse([task for task in asyncio.all_tasks() if task not in before and not task.done()])


if __name__=='__main__':unittest.main()
