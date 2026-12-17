"""Strategy branch routing, immutable source artifacts, and auditable budgets."""
import asyncio
from contextlib import ExitStack, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, Mock, patch

from config import OBS_DIM, PRE_STRATEGY_OBS_DIM, PRE_QUALITY_OBS_DIM
import train_strategy as runner
import train_selection_reward as shared


class StrategyRunnerTests(unittest.IsolatedAsyncioTestCase):
    def mocks(self, stack, stage=None):
        stack.enter_context(redirect_stdout(io.StringIO()))
        agent=Mock()
        agent.save.side_effect=lambda path: Path(path).write_bytes(b"strategy-trained")
        factory=stack.enter_context(patch.object(shared,"PPOAgent",return_value=agent))
        load=stack.enter_context(patch.object(shared,"load_existing_model",return_value=True))
        stack.enter_context(patch.object(shared,"load_teams",return_value={"team1":"fixed1","team2":"fixed2"}))
        stage=AsyncMock() if stage is None else stage
        stack.enter_context(patch.object(shared,"train_stage",stage))
        return agent,load,stage,factory

    async def test_defaults_preserve_action_tactics_and_route_full_strategy_configuration(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            stack.callback(os.chdir,Path.cwd());os.chdir(directory)
            source=Path(runner.DEFAULT_LOAD_MODEL);source.parent.mkdir()
            source.write_bytes(b"source-action-tactics")
            protected=[source.with_suffix(suffix) for suffix in (".run.json",".rewards.jsonl",".selection.jsonl")]
            for value in protected:value.write_bytes(b"original-record")
            _,load,stage,_=self.mocks(stack)
            await runner.main()
            output=Path(runner.DEFAULT_SAVE_MODEL)
            self.assertEqual(source.read_bytes(),b"source-action-tactics")
            self.assertTrue(all(value.read_bytes()==b"original-record" for value in protected))
            self.assertEqual(output.read_bytes(),b"strategy-trained")
            self.assertEqual(stage.await_args.args[3],"maxdamage")
            self.assertEqual(stage.await_args.args[5],5000)
            self.assertNotIn("team_schedule",stage.await_args.kwargs)
            self.assertIs(stage.await_args.kwargs["learner_class"],shared.SelectionRewardPlayer)
            self.assertEqual(stage.await_args.kwargs["learner_kwargs"]["failure_reserve"],.05)
            cfg=stage.await_args.args[1]
            self.assertEqual((cfg.parallel_battles,cfg.checkpoint_every,cfg.seed,cfg.update_every_episodes),
                             (20,1000,42,50))
            self.assertEqual((cfg.history_strength,cfg.strategy_strength,cfg.auxiliary_coef,cfg.failure_reserve),
                             (1.,1.,.05,.05))
            self.assertFalse(cfg.block_fake_out)
            self.assertEqual(load.call_args.args[1].model_path,str(source))
            manifest=json.loads(output.with_suffix(".run.json").read_text(encoding="utf8"))
            self.assertEqual(manifest["trainer"],"train_strategy")
            self.assertTrue(manifest["completed"])
            self.assertEqual(manifest["observation_schema"],"strategy_updates_v1")
            self.assertEqual(manifest["action_tactics_version"],"action_tactics_v1")
            self.assertEqual(manifest["observation_dim"],OBS_DIM)
            self.assertEqual(manifest["pre_strategy_observation_dim"],PRE_STRATEGY_OBS_DIM)
            self.assertEqual(PRE_QUALITY_OBS_DIM-PRE_STRATEGY_OBS_DIM,48+1960+1024)
            self.assertEqual(manifest["selection_roles"]["observation_dim"],48)
            self.assertEqual(len(manifest["selection_roles"]["feature_names"]),8)
            self.assertEqual(manifest["strategy_observation"]["observation_dim"],1960)
            self.assertEqual(len(manifest["strategy_observation"]["feature_names"]),1960)
            self.assertEqual(manifest["history_sequence"]["window_steps"],32)
            self.assertEqual(manifest["history_sequence"]["event_width"],32)
            self.assertEqual(manifest["history_sequence"]["gru_hidden_dim"],32)
            self.assertEqual(manifest["auxiliary_prediction"]["labels"],
                             ["enemy_ko","enemy_immunity","own_moves_first"])
            self.assertEqual(manifest["auxiliary_prediction"]["coefficient"],.05)
            self.assertAlmostEqual(manifest["reward_budgets"]["normal_negative_budget"],.45)
            self.assertEqual(manifest["reward_budgets"]["failure_negative_budget"],.05)
            self.assertEqual(manifest["reward_budgets"]["negative_battle_budget"],.5)
            self.assertEqual(manifest["reward_budgets"]["policy"],"reserved_failure")
            self.assertEqual(manifest["selection_reward_config"],shared.SELECTION_REWARD_CONFIG)
            self.assertEqual(manifest["reward"],shared.REWARD_CONFIG)
            self.assertEqual(manifest["initial_sha256"],hashlib.sha256(b"source-action-tactics").hexdigest())
            self.assertEqual(manifest["output_sha256"],hashlib.sha256(b"strategy-trained").hexdigest())

    async def test_explicit_ablation_values_and_zero_reserve_keep_legacy_learner_kwargs(self):
        with TemporaryDirectory() as directory, ExitStack() as stack:
            source,output=Path(directory)/"source.pt",Path(directory)/"ablation.pt"
            source.write_bytes(b"source")
            _,_,stage,_=self.mocks(stack)
            await runner.main(load_model=str(source),save_model=str(output),battles=25,
                parallel_battles=3,checkpoint_every=0,seed=99,action_tactics_strength=.3,
                history_strength=0.,strategy_strength=0.,auxiliary_coef=0.,failure_reserve=0.)
            cfg=stage.await_args.args[1]
            self.assertEqual((cfg.history_strength,cfg.strategy_strength,cfg.auxiliary_coef,cfg.failure_reserve),
                             (0.,0.,0.,0.))
            self.assertEqual(cfg.action_tactics_strength,.3)
            self.assertEqual(stage.await_args.args[5],25)
            self.assertEqual(stage.await_args.kwargs["learner_kwargs"],dict(
                reward_log_path=str(output.with_suffix(".rewards.jsonl")),
                selection_log_path=str(output.with_suffix(".selection.jsonl"))))
            manifest=json.loads(output.with_suffix(".run.json").read_text())
            self.assertEqual(manifest["reward_budgets"]["policy"],"shared_legacy")
            self.assertEqual(manifest["reward_budgets"]["normal_negative_budget"],.5)

    async def test_invalid_new_options_rejected_before_agent_or_artifacts(self):
        with TemporaryDirectory() as directory, patch.object(shared,"PPOAgent") as factory:
            source,output=Path(directory)/"source.pt",Path(directory)/"result.pt"
            source.write_bytes(b"source")
            for name in ("history_strength","strategy_strength","auxiliary_coef","failure_reserve"):
                for value in (-1.,float("nan"),float("inf"),True,"1",None):
                    with self.subTest(name=name,value=value),self.assertRaisesRegex(ValueError,"finite nonnegative"):
                        await runner.main(load_model=str(source),save_model=str(output),**{name:value})
            with self.assertRaisesRegex(ValueError,"negative battle budget"):
                await runner.main(load_model=str(source),save_model=str(output),failure_reserve=.500001)
            factory.assert_not_called()
            self.assertEqual(list(Path(directory).iterdir()),[source])

    async def test_original_companions_output_and_all_numbered_checkpoints_are_protected(self):
        with TemporaryDirectory() as directory, patch.object(shared,"PPOAgent") as factory:
            source,output=Path(directory)/"source.pt",Path(directory)/"result.pt"
            source.write_bytes(b"source")
            for path in (source,source.with_suffix(".run.json"),source.with_suffix(".rewards.jsonl"),
                         source.with_suffix(".selection.jsonl")):
                with self.subTest(protected=path),self.assertRaises(ValueError):
                    await runner.main(load_model=str(source),save_model=str(path))
            for path in (output,output.with_suffix(".run.json"),output.with_suffix(".rewards.jsonl"),
                         output.with_suffix(".selection.jsonl"),output.with_name("result_01000.pt"),
                         output.with_name("result_05000.pt")):
                path.write_bytes(b"keep")
                with self.subTest(existing=path),self.assertRaises(FileExistsError):
                    await runner.main(load_model=str(source),save_model=str(output))
                self.assertEqual(path.read_bytes(),b"keep");path.unlink()
            factory.assert_not_called()
            self.assertEqual(source.read_bytes(),b"source")

    async def test_failure_and_cancellation_leave_incomplete_provenance(self):
        for error in (RuntimeError("connection lost"),asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__),TemporaryDirectory() as directory,ExitStack() as stack:
                source,output=Path(directory)/"source.pt",Path(directory)/"result.pt"
                source.write_bytes(b"source")
                agent,_,_,_=self.mocks(stack,AsyncMock(side_effect=error))
                with self.assertRaises(type(error)):
                    await runner.main(load_model=str(source),save_model=str(output))
                manifest=json.loads(output.with_suffix(".run.json").read_text())
                self.assertFalse(manifest["completed"])
                self.assertNotIn("completed_battles",manifest)
                self.assertEqual(manifest["error_type"],type(error).__name__)
                self.assertEqual(manifest["trainer"],"train_strategy")
                self.assertFalse(output.exists());agent.save.assert_not_called()
                self.assertEqual(source.read_bytes(),b"source")

    async def test_manual_coefficient_file_routes_actual_weights_and_readonly_provenance(self):
        weights=dict(attack_coverage=.01,defense_response=.01,lead=.025,synergy=.005)
        for audit_report in (False, True):
            with self.subTest(audit=audit_report),TemporaryDirectory() as directory,ExitStack() as stack:
                source,output=Path(directory)/'source.pt',Path(directory)/'result.pt'
                source.write_bytes(b'source')
                payload = ({'coefficient_review':{'review_candidate':weights,
                           'out_of_sample_validated':False,'apply_automatically':False}}
                           if audit_report else weights)
                calibration=Path(directory)/'review.json'
                raw=json.dumps(payload).encode('utf8');calibration.write_bytes(raw)
                _,_,stage,_=self.mocks(stack)
                await runner.main(load_model=str(source),save_model=str(output),
                                  selection_coefficients=str(calibration))
                self.assertEqual(calibration.read_bytes(),raw)
                self.assertEqual(source.read_bytes(),b'source')
                self.assertEqual(stage.await_args.kwargs['learner_kwargs']['selection_coefficients'],weights)
                manifest=json.loads(output.with_suffix('.run.json').read_text())
                self.assertEqual(manifest['selection_coefficients'],weights)
                self.assertEqual(manifest['selection_reward_config']['lead'],.025)
                provenance=manifest['selection_coefficients_provenance']
                self.assertTrue(provenance['override'])
                self.assertEqual(provenance['path'],str(calibration.resolve()))
                self.assertEqual(provenance['sha256'],hashlib.sha256(raw).hexdigest())
                self.assertEqual(provenance['out_of_sample_validated'],False if audit_report else None)

    async def test_manual_mapping_override_and_default_kwargs_are_distinct(self):
        with TemporaryDirectory() as directory,ExitStack() as stack:
            source,output=Path(directory)/'source.pt',Path(directory)/'result.pt'
            source.write_bytes(b'source')
            weights=dict(attack_coverage=.01,defense_response=.01,lead=.01,synergy=.01)
            _,_,stage,_=self.mocks(stack)
            await runner.main(load_model=str(source),save_model=str(output),selection_coefficients=weights)
            self.assertEqual(stage.await_args.kwargs['learner_kwargs']['selection_coefficients'],weights)
            manifest=json.loads(output.with_suffix('.run.json').read_text())
            self.assertEqual(manifest['selection_coefficients_provenance']['format'],'explicit_mapping')

    async def test_invalid_coefficient_inputs_rejected_before_model_or_output_creation(self):
        with TemporaryDirectory() as directory,patch.object(shared,'PPOAgent') as factory:
            source,output=Path(directory)/'source.pt',Path(directory)/'result.pt'
            source.write_bytes(b'source')
            calibration=Path(directory)/'coefficients.json'
            for payload in (dict(lead=.01),dict.fromkeys(('attack_coverage','defense_response','lead','synergy'),.1),
                            {'coefficient_review':{'review_candidate':{'lead':.01}}}):
                raw=json.dumps(payload).encode('utf8');calibration.write_bytes(raw)
                with self.subTest(payload=payload),self.assertRaises(ValueError):
                    await runner.main(load_model=str(source),save_model=str(output),
                                      selection_coefficients=str(calibration))
                self.assertEqual(calibration.read_bytes(),raw)
            calibration.write_bytes(b'{truncated')
            with self.assertRaisesRegex(ValueError,'JSON'):
                await runner.main(load_model=str(source),save_model=str(output),selection_coefficients=str(calibration))
            self.assertFalse(output.exists());self.assertFalse(output.with_suffix('.run.json').exists())
            factory.assert_not_called()

    async def test_calibration_cannot_alias_source_records_outputs_or_checkpoints(self):
        with TemporaryDirectory() as directory,patch.object(shared,'PPOAgent') as factory:
            source,output=Path(directory)/'source.pt',Path(directory)/'result.pt'
            source.write_bytes(b'source')
            paths=[source,source.with_suffix('.run.json'),source.with_suffix('.rewards.jsonl'),
                   source.with_suffix('.selection.jsonl'),output,output.with_suffix('.run.json'),
                   output.with_suffix('.rewards.jsonl'),output.with_suffix('.selection.jsonl'),
                   output.with_name('result_01000.pt'),output.with_name('result_05000.pt')]
            for path in paths:
                with self.subTest(path=path),self.assertRaisesRegex(ValueError,'aliases'):
                    await runner.main(load_model=str(source),save_model=str(output),selection_coefficients=str(path))
            calibration=Path(directory)/'hardlink.json'
            try:
                os.link(source,calibration)
            except OSError:
                pass
            else:
                with self.assertRaisesRegex(ValueError,'aliases'):
                    await runner.main(load_model=str(source),save_model=str(output),selection_coefficients=str(calibration))
            factory.assert_not_called()
            self.assertEqual(source.read_bytes(),b'source')

    async def test_wrapper_routes_nondefault_configuration(self):
        with patch.object(shared,"main",new_callable=AsyncMock) as delegated:
            await runner.main(parallel_battles=2,battles=100,load_model="source.pt",save_model="new.pt",
                checkpoint_every=20,seed=5,action_tactics_strength=.2,history_strength=.3,
                strategy_strength=.4,auxiliary_coef=.01,failure_reserve=.1)
            delegated.assert_awaited_once_with(parallel_battles=2,battles=100,
                load_model="source.pt",save_model="new.pt",checkpoint_every=20,seed=5,
                action_tactics_strength=.2,history_strength=.3,strategy_strength=.4,
                auxiliary_coef=.01,failure_reserve=.1,trainer_name="train_strategy")


class StrategyCliTests(unittest.TestCase):
    def test_defaults_aliases_and_explicit_feature_flags(self):
        args=runner.build_parser().parse_args([])
        self.assertEqual((args.load_model,args.save_model),("models/action_tactics.pt","models/strategy.pt"))
        self.assertEqual((args.battles,args.parallel_battles,args.checkpoint_every,args.seed),(5000,20,1000,42))
        self.assertEqual((args.history_strength,args.strategy_strength,args.auxiliary_coef,args.failure_reserve),
                         (1.,1.,.05,.05))
        self.assertIsNone(args.selection_coefficients)
        self.assertEqual(runner.build_parser().parse_args(['--selection-coefficients','review.json']).selection_coefficients,
                         'review.json')
        args=runner.build_parser().parse_args(["--battles-per-opponent","25","--history-strength","0",
            "--strategy-strength",".5","--auxiliary-coef",".01","--failure-reserve","0"])
        self.assertEqual((args.battles,args.history_strength,args.strategy_strength,args.auxiliary_coef,args.failure_reserve),
                         (25,0.,.5,.01,0.))

    def test_old_action_tactics_cli_does_not_receive_unexpected_wrapper_arguments(self):
        import train_action_tactics
        args=vars(train_action_tactics.build_parser().parse_args([]))
        self.assertNotIn("history_strength",args)
        self.assertNotIn("strategy_strength",args)
        self.assertNotIn("auxiliary_coef",args)
        self.assertNotIn("failure_reserve",args)
        source=Path(runner.__file__).read_text(encoding="utf8")
        self.assertNotIn("train_nochange",source)
        self.assertNotIn("maxdamage_nochange",source)


if __name__ == "__main__":
    unittest.main()
