import asyncio
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, AsyncMock

import train_latest as runner
from latest_validation import summarize_validation

TEAMS = {f"team{i}":f"set{i}" for i in range(1,6)}


def report(count, rate, **kwargs):
    rows = []
    for left in TEAMS:
        for right in TEAMS:
            for index in range(count):
                rows.append(dict(learner_team=left, opponent_team=right,
                                 result="win" if index < round(count*rate) else "loss"))
    return summarize_validation(rows, TEAMS, count, phase=kwargs["phase"],
                                seed=kwargs["seed"], purpose=kwargs["purpose"])


class FakeNet:
    training = False
    def __init__(self):
        self.quality, self.steps = 0., 0
    def enable_quality(self, strength):
        self.quality = strength
    def train(self, value=True):
        self.training = value


class FakeAgent:
    def __init__(self, cfg, *, update_log_path, progress):
        self.cfg, self.net, self.progress = cfg, FakeNet(), progress
    def save(self, path):
        Path(path).write_text(json.dumps(dict(quality=self.net.quality,steps=self.net.steps)), encoding="utf-8")


class AtomicCheckpointTests(unittest.TestCase):
    def test_failed_save_preserves_complete_checkpoint_and_cleans_pending(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/"last.pt"
            target.write_bytes(b"previous complete model")
            agent=object.__new__(runner.ProgressPPOAgent)
            agent.cfg=SimpleNamespace(model_path=str(target))
            agent._progress=dict(updated_episodes=100,last_saved_updated_episodes=50)
            def interrupted(agent,path):
                Path(path).write_bytes(b"incomplete")
                raise OSError("interrupted serialization")
            with patch.object(runner.PPOAgent,"save",interrupted):
                with self.assertRaises(OSError):agent.save(str(target))
            self.assertEqual(target.read_bytes(),b"previous complete model")
            self.assertEqual(agent._progress["last_saved_updated_episodes"],50)
            self.assertEqual(list(Path(folder).glob("*.pending_*")),[])
            def complete(agent,path):Path(path).write_bytes(b"new complete model")
            with patch.object(runner.PPOAgent,"save",complete):agent.save(str(target))
            self.assertEqual(target.read_bytes(),b"new complete model")
            self.assertEqual(agent._progress["last_saved_updated_episodes"],100)
            self.assertEqual(list(Path(folder).glob("*.pending_*")),[])


class RunnerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.source = self.directory/"strategy.pt"
        self.source.write_bytes(b"source remains intact")
        self.output = self.directory/"latest.pt"
        self.calls = []

    def options(self, **overrides):
        return dict(load_model=str(self.source), save_model=str(self.output),
                    battles=4, round_battles=2, checkpoint_every=1,
                    eval_per_matchup=10, confirm_per_matchup=20, **overrides)

    def patches(self, rates, *, fail_stage=None, fail_validation=None):
        rates = iter(rates)
        async def validate(agent,cfg,teams,**kwargs):
            self.calls.append(dict(kind="evaluation",quality=agent.net.quality,steps=agent.net.steps,
                                   **kwargs))
            if fail_validation is not None and kwargs["phase"] == fail_validation:
                error = RuntimeError("validation interrupted")
                error.validation_report = summarize_validation([],TEAMS,kwargs["battles_per_matchup"],
                    phase=kwargs["phase"],seed=kwargs["seed"],purpose=kwargs["purpose"])
                raise error
            return report(kwargs["battles_per_matchup"],next(rates),**kwargs)
        async def stage(agent,cfg,teams,opponent_type,rng,count,**kwargs):
            self.calls.append(dict(kind="training", count=count, quality=agent.net.quality,
                steps=agent.net.steps, cfg=cfg, opponent=opponent_type, **kwargs))
            agent.net.steps += count
            agent.progress["updated_episodes"] += count
            agent.save(cfg.model_path)
            agent.progress["last_saved_updated_episodes"] += count
            if fail_stage is not None and agent.net.steps >= fail_stage:
                raise RuntimeError("training interrupted")
        stack=ExitStack()
        stack.enter_context(patch.object(runner,"check_showdown_connection",new_callable=AsyncMock))
        stack.enter_context(patch.object(runner,"ProgressPPOAgent",FakeAgent))
        stack.enter_context(patch.object(runner,"load_existing_model",return_value=True))
        stack.enter_context(patch.object(runner,"load_teams",return_value=TEAMS))
        stack.enter_context(patch.object(runner,"validate_model",side_effect=validate))
        stack.enter_context(patch.object(runner,"train_stage",side_effect=stage))
        stack.enter_context(patch.object(runner.torch,"get_num_threads",return_value=6))
        threads=stack.enter_context(patch.object(runner.torch,"set_num_threads"))
        return stack, threads

    async def test_worse_training_preserves_raw_baseline_and_last_with_global_checkpoints(self):
        stack,threads=self.patches([.8,.6,.7,.8])
        with stack:
            result=await runner.main(**self.options())
        self.assertTrue(result["completed"])
        self.assertEqual(result["completed_training_battles"],4)
        self.assertFalse(result["target_confirmed"])
        self.assertEqual(result["target_status"],"not_confirmed")
        self.assertIn("budget_exhausted",result["stop_reason"])
        self.assertEqual(json.loads(self.output.read_text()),dict(quality=0.,steps=0))
        self.assertEqual(json.loads(self.directory.joinpath("latest.last.pt").read_text()),dict(quality=1.,steps=4))
        self.assertEqual(result["best"]["training_battles"],0)
        self.assertEqual([json.loads((self.directory/f"latest_{n:05d}.pt").read_text())["steps"] for n in range(1,5)],[1,2,3,4])
        self.assertEqual(self.calls[0]["quality"],0.)
        stages=[row for row in self.calls if row["kind"]=="training"]
        self.assertEqual(len(stages),4)
        self.assertTrue(all(row["quality"]==1 and row["cfg"].checkpoint_every==0 for row in stages))
        self.assertTrue(all(row["opponent"]=="maxdamage" and row["learner_class"] is runner.LatestRewardPlayer for row in stages))
        self.assertEqual(result["total_evaluation_battles"],25*(10*3+20))
        self.assertEqual(self.source.read_bytes(),b"source remains intact")
        self.assertEqual(threads.call_args_list[0].args,(1,))
        self.assertEqual(threads.call_args_list[-1].args,(6,))

    async def test_fresh_confirmation_can_stop_only_selected_best_without_rewinding_last(self):
        stack,_=self.patches([.6,.9,.95])
        with stack:
            result=await runner.main(**self.options())
        self.assertTrue(result["target_confirmed"])
        self.assertEqual(result["target_status"],"observed_on_confirmation")
        self.assertEqual(result["completed_training_battles"],2)
        self.assertEqual(result["best"]["training_battles"],2)
        evaluations=[row for row in self.calls if row["kind"]=="evaluation"]
        self.assertEqual([row["purpose"] for row in evaluations],["development","development","confirmation"])
        self.assertEqual(evaluations[-1]["model_path"],self.output)
        self.assertEqual(len({row["seed"] for row in evaluations}),3)
        self.assertFalse(self.directory.joinpath("latest_00003.pt").exists())

    async def test_failed_confirmation_is_not_retried_or_used_by_curriculum(self):
        stack,_=self.patches([.9,.8,.7,.8])
        with stack:
            result=await runner.main(**self.options())
        self.assertFalse(result["target_confirmed"])
        self.assertEqual(result["confirmation_attempts"],1)
        self.assertEqual(len([row for row in self.calls if row["kind"]=="evaluation"]),4)
        self.assertEqual(result["curriculum_rounds"][0]["cells"][0]["deficit_weight"],.1)
        self.assertEqual(result["best"]["training_battles"],0)

    async def test_raw_baseline_can_confirm_without_any_training(self):
        stack,_=self.patches([1.,1.])
        with stack:
            result=await runner.main(**self.options())
        self.assertEqual(result["completed_training_battles"],0)
        self.assertTrue(result["target_confirmed"])
        self.assertFalse(result["quality_enabled_after_raw_source_baseline"])
        self.assertFalse(any(row["kind"]=="training" for row in self.calls))

    async def test_invalid_counts_and_existing_artifacts_are_rejected_before_agent_or_files(self):
        for option,value in (("battles",0),("round_battles",0),("confirm_per_matchup",0),
                             ("torch_threads",True),("lr",float("nan")),("target_win_rate",1.1)):
            options=self.options();options[option]=value
            with patch.object(runner,"ProgressPPOAgent") as constructor:
                with self.assertRaises(ValueError):await runner.main(**options)
                constructor.assert_not_called()
            self.assertFalse(self.directory.joinpath("latest.run.json").exists())
        artifact=self.directory/"latest_00004.pt"
        artifact.write_bytes(b"existing checkpoint")
        with patch.object(runner,"ProgressPPOAgent") as constructor:
            with self.assertRaises(FileExistsError):await runner.main(**self.options())
            constructor.assert_not_called()
        self.assertEqual(artifact.read_bytes(),b"existing checkpoint")

    async def test_protect_source_companions_and_calibration_against_extended_paths(self):
        with self.assertRaises(ValueError):
            runner.validate_branch(self.source,self.source,4,1)
        for suffix in (".last.pt",".updates.jsonl",".decisions.jsonl",".validation","_00004.pt"):
            calibration=self.directory/("latest"+suffix)
            calibration.write_text("{}",encoding="utf-8")
            with patch.object(runner,"ProgressPPOAgent") as constructor:
                with self.assertRaises((ValueError,FileExistsError)):
                    await runner.main(**self.options(selection_coefficients=str(calibration)))
                constructor.assert_not_called()
            self.assertEqual(calibration.read_text(),"{}")
            calibration.unlink()

    async def test_explicit_selection_override_is_logged_and_source_input_readonly(self):
        calibration=self.directory/"review.json"
        weights=dict(offense=.01,lead_safety=.01,speed=.01,bench=.01)
        # Use the project's real component names, preserving its four-part budget.
        weights={key:.01 for key in runner.validate_selection_coefficients(None)}
        text=json.dumps(dict(coefficient_review=dict(review_candidate=weights,out_of_sample_validated=False)))
        calibration.write_text(text,encoding="utf-8")
        stack,_=self.patches([.5,.6,.7,.7])
        with stack:
            result=await runner.main(**self.options(selection_coefficients=str(calibration)))
        self.assertEqual(result["selection_coefficients"],weights)
        self.assertFalse(result["selection_coefficients_provenance"]["out_of_sample_validated"])
        self.assertEqual(calibration.read_text(),text)
        self.assertTrue(all(row["learner_kwargs"]["selection_coefficients"]==weights
                            for row in self.calls if row["kind"]=="training"))

    async def test_interrupted_stage_keeps_best_and_latest_update_and_honest_lower_bound(self):
        stack,threads=self.patches([.7],fail_stage=2)
        with stack:
            with self.assertRaisesRegex(RuntimeError,"training interrupted"):
                await runner.main(**self.options())
        result=json.loads(self.directory.joinpath("latest.run.json").read_text())
        self.assertFalse(result["completed"])
        self.assertEqual(result["completed_training_battles"],1)
        self.assertEqual(result["active_training_segment"],dict(start=1,requested_battles=1))
        self.assertEqual(result["progress"]["last_saved_updated_episodes"],2)
        self.assertEqual(json.loads(self.output.read_text())["steps"],0)
        self.assertEqual(json.loads(self.directory.joinpath("latest.last.pt").read_text())["steps"],2)
        self.assertEqual(threads.call_args_list[-1].args,(6,))

    async def test_validation_failure_records_partial_data_and_keeps_source(self):
        stack,_=self.patches([],fail_validation="baseline")
        with stack:
            with self.assertRaisesRegex(RuntimeError,"validation interrupted"):
                await runner.main(**self.options())
        result=json.loads(self.directory.joinpath("latest.run.json").read_text())
        self.assertFalse(result["completed"])
        self.assertFalse(result["evaluations"][0]["complete"])
        self.assertEqual(result["total_evaluation_battles"],0)
        self.assertTrue(self.directory.joinpath("latest.validation/baseline/results.json").is_file())
        self.assertEqual(self.source.read_bytes(),b"source remains intact")

    async def test_unreachable_showdown_stops_before_model_allocation_and_records_reason(self):
        stack,threads=self.patches([])
        with stack,patch.object(runner,'check_showdown_connection',new_callable=AsyncMock,
                              side_effect=RuntimeError('Cannot connect to Showdown')),patch.object(runner,'ProgressPPOAgent') as factory:
            with self.assertRaisesRegex(RuntimeError,'Cannot connect'):
                await runner.main(**self.options())
            factory.assert_not_called()
        self.assertFalse(self.output.exists())
        self.assertFalse(self.directory.joinpath('latest.last.pt').exists())
        result=json.loads(self.directory.joinpath('latest.run.json').read_text())
        self.assertFalse(result['completed']);self.assertIn('Cannot connect',result['error'])
        self.assertEqual(threads.call_args_list[-1].args,(6,))

    async def test_refined_options_and_decision_log_are_routed_and_audited(self):
        stack,_=self.patches([.5,.6,.7,.7])
        with stack:
            result=await runner.main(**self.options(damage_rank_coef=.05,preview_entropy_coef=.03,
                focus_matchups=3,record_decisions=True,trainer_name='train_refined'))
        self.assertEqual(result['trainer'],'train_refined')
        self.assertEqual(result['refinements']['focus_matchups'],3)
        for row in self.calls:
            if row['kind']=='training':
                self.assertEqual(row['cfg'].damage_rank_coef,.05)
                self.assertEqual(row['cfg'].preview_entropy_coef,.03)
                self.assertEqual(row['learner_kwargs']['decision_log_path'],str(self.output.with_suffix('.decisions.jsonl')))
                self.assertEqual(row['cfg'].decision_log_path,row['learner_kwargs']['decision_log_path'])

    def test_cli_defaults(self):
        options=vars(runner.build_parser().parse_args([]))
        self.assertEqual((options["battles"],options["parallel_battles"],options["round_battles"]),(20000,20,1000))
        self.assertEqual((options["eval_per_matchup"],options["confirm_per_matchup"]),(10,40))
        self.assertEqual(options["target_win_rate"],.9)
        self.assertEqual(options["load_model"],"models/strategy.pt")
        self.assertEqual(options["save_model"],"models/latest.pt")


if __name__=="__main__":unittest.main()
