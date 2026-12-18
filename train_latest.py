"""Train a protected branch and select it using actual MaxDamage validation wins.

The best development model and the last training model are different files.
Fresh confirmation is never used for curriculum weights or model ranking. An
observed 90% confirmation rate does not prove a true 90% win probability.
"""
import argparse
import asyncio
from dataclasses import asdict, replace
import json
import math
import os
from numbers import Real
from pathlib import Path
import random
import tempfile

import numpy as np
import torch

from config import PPOConfig, OBS_DIM, LEGACY_OBS_DIM
from latest_validation import (validate_model, verify_validation_report,
                               development_rank, qualifies, check_showdown_connection)
from matchup_curriculum import MatchupCurriculum
from ppo import PPOAgent
from quality_layout import QUALITY_VERSION, QUALITY_DIM, QUALITY_FEATURE_NAMES
from quality_reward import LatestRewardPlayer, QUALITY_REWARD_POLICY, ALLY_ACTION_COST
from selection_reward import SELECTION_REWARD_CONFIG, validate_selection_coefficients
from train import load_existing_model
from train_selection_reward import _paths_alias, _selection_coefficients_input
from train_team import load_teams, train_stage
from train_turn_reward import _sha256, _utc_now, _write_manifest
from turn_reward_events import REWARD_CONFIG

DEFAULT_LOAD_MODEL = "models/strategy.pt"
DEFAULT_SAVE_MODEL = "models/latest.pt"


def branch_paths(output, battles, checkpoint_every):
    output = Path(output)
    paths = dict(best=output, last=output.with_name(output.stem+".last"+output.suffix),
                 manifest=output.with_suffix(".run.json"), rewards=output.with_suffix(".rewards.jsonl"),
                 selection=output.with_suffix(".selection.jsonl"),
                 errors=output.with_suffix(".training_errors.jsonl"),
                 evaluations=output.with_suffix(".evaluations.jsonl"),
                 updates=output.with_suffix(".updates.jsonl"),
                 decisions=output.with_suffix(".decisions.jsonl"),
                 validation=output.with_suffix(".validation"))
    checkpoints = {} if not checkpoint_every else {
        number: output.with_name(f"{output.stem}_{number:05d}{output.suffix}")
        for number in range(checkpoint_every, battles+1, checkpoint_every)}
    return paths, checkpoints


def validate_branch(source, output, battles, checkpoint_every, coefficient_input=None):
    """Check every planned artifact before agents, directories or logs exist."""
    source, output = Path(source), Path(output)
    if not source.is_file():
        raise FileNotFoundError(f"Starting model not found: {source}")
    paths, checkpoints = branch_paths(output, battles, checkpoint_every)
    artifacts = [*paths.values(), *checkpoints.values()]
    protected_paths, _ = branch_paths(source, 0, 0)
    protected = list(protected_paths.values())
    for index, path in enumerate(artifacts):
        if any(_paths_alias(path, original) for original in protected):
            raise ValueError(f"New run would overwrite the source model or its records: {path}")
        if any(_paths_alias(path, previous) for previous in artifacts[:index]):
            raise ValueError(f"Run output paths overlap: {path}")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Run output exists; choose a new --save-model: {path}")
        for parent in path.parents:
            if parent.exists() and not parent.is_dir():
                raise NotADirectoryError(f"Output parent is not a directory: {parent}")
    if isinstance(coefficient_input, (str, Path)):
        calibration = Path(coefficient_input)
        if any(_paths_alias(calibration, path) for path in [*protected, *artifacts]):
            raise ValueError("Selection coefficient input aliases a model or planned run artifact")
    return paths, checkpoints


def _append_json(path, row):
    with Path(path).open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+"\n")


class ProgressPPOAgent(PPOAgent):
    """Record real PPO updates and completed preview episodes, without replay."""
    def __init__(self, cfg, *, update_log_path, progress):
        super().__init__(cfg)
        self._update_log_path, self._progress = Path(update_log_path), progress

    def update(self, buffer):
        episodes = sum(int(np.asarray(row)[LEGACY_OBS_DIM] > .5) for row in buffer.obs)
        samples = len(buffer.obs)
        result = super().update(buffer)
        self._progress["updated_episodes"] += episodes
        self._progress["updates"] += 1
        row = dict(update=self._progress["updates"], samples=samples,
                   complete_selection_episodes=episodes,
                   cumulative_updated_episodes=self._progress["updated_episodes"],
                   at=_utc_now(), metrics=getattr(self, "last_update_metrics", {}))
        _append_json(self._update_log_path, row)
        self._progress["last_update"] = row
        return result

    def save(self, path):
        # Preserve the previous complete checkpoint if serialization is interrupted.
        target = Path(path)
        with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.stem+".pending_",
                                         suffix=target.suffix, delete=False) as stream:
            pending = Path(stream.name)
        try:
            result = super().save(str(pending))
            os.replace(pending, target)
        finally:
            pending.unlink(missing_ok=True)
        if _paths_alias(Path(path), Path(self.cfg.model_path)):
            self._progress["last_saved_updated_episodes"] = self._progress["updated_episodes"]
        return result


def _validate_options(values):
    for name in ("parallel_battles", "battles", "round_battles", "eval_per_matchup",
                 "confirm_per_matchup", "torch_threads", "mini_batch_size", "update_every_episodes"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    value = values["checkpoint_every"]
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("checkpoint_every must be a nonnegative integer")
    if isinstance(values["seed"], bool) or not isinstance(values["seed"], int):
        raise ValueError("seed must be an integer")
    for name in ("target_win_rate", "lr", "target_kl", "value_clip_eps", "quality_strength",
                 "quality_loss_coef", "action_tactics_strength", "history_strength",
                 "strategy_strength", "auxiliary_coef", "failure_reserve"):
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be a finite nonnegative number")
    if not 0 < values["target_win_rate"] <= 1 or values["lr"] <= 0 or values["target_kl"] <= 0:
        raise ValueError("target must be in (0,1]; lr and target_kl must be positive")
    if values["failure_reserve"] > REWARD_CONFIG["negative_battle_budget"]:
        raise ValueError("failure_reserve exceeds the existing negative reward budget")
    focus=values.get("focus_matchups",0)
    if isinstance(focus,bool) or not isinstance(focus,int) or not 0 <= focus <= 25:
        raise ValueError("focus_matchups must be between 0 and 25")
    if not isinstance(values.get("record_decisions",False),bool):
        raise ValueError("record_decisions must be boolean")
    for name in ("damage_rank_coef","preview_entropy_coef"):
        value=values.get(name)
        if name == 'damage_rank_coef' and name in values and value is None:
            raise ValueError("damage_rank_coef cannot be None")
        if value is not None and (isinstance(value,bool) or not isinstance(value,Real) or not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be finite and nonnegative")
    if values.get("trainer_name","train_latest") not in {"train_latest","train_refined"}:
        raise ValueError("Unknown trainer_name")
    if not values["load_model"] or not values["save_model"]:
        raise ValueError("Both model paths must be nonempty")


async def main(parallel_battles=20, battles=20000, *, load_model=DEFAULT_LOAD_MODEL,
               save_model=DEFAULT_SAVE_MODEL, round_battles=1000, eval_per_matchup=10,
               confirm_per_matchup=40, target_win_rate=.9, checkpoint_every=1000,
               seed=42, torch_threads=1, mini_batch_size=128, update_every_episodes=100,
               lr=1e-4, target_kl=.02, value_clip_eps=.2, quality_strength=1.,
               quality_loss_coef=.1, action_tactics_strength=1., history_strength=1.,
               strategy_strength=1., auxiliary_coef=.05, failure_reserve=.05,
               selection_coefficients=None, damage_rank_coef=0., preview_entropy_coef=None,
               focus_matchups=0, record_decisions=False, trainer_name="train_latest"):
    _validate_options(locals())
    source, output = Path(load_model), Path(save_model)
    paths, checkpoints = validate_branch(source, output, battles, checkpoint_every,
                                         selection_coefficients)
    coefficients, coefficient_provenance = _selection_coefficients_input(
        selection_coefficients, source, output, battles, checkpoint_every)
    actual_coefficients = validate_selection_coefficients(coefficients)
    source_hash = _sha256(source)
    teams = load_teams()
    if set(teams) != {f"team{i}" for i in range(1, 6)}:
        raise ValueError("train_latest requires exactly team1 through team5")
    cfg = PPOConfig(model_path=str(paths["last"]), checkpoint_every=0,
        parallel_battles=parallel_battles, update_every_episodes=update_every_episodes,
        seed=seed, block_fake_out=False, error_log_path=str(paths["errors"]),
        lr=lr, mini_batch_size=mini_batch_size, target_kl=target_kl,
        value_clip_eps=value_clip_eps, quality_strength=quality_strength,
        quality_loss_coef=quality_loss_coef, action_tactics_strength=action_tactics_strength,
        history_strength=history_strength, strategy_strength=strategy_strength,
        auxiliary_coef=auxiliary_coef, failure_reserve=failure_reserve,
        damage_rank_coef=damage_rank_coef, preview_entropy_coef=preview_entropy_coef,
        decision_log_path=str(paths['decisions']) if record_decisions else None)
    progress = dict(updated_episodes=0, last_saved_updated_episodes=0, updates=0)
    metadata = dict(trainer=trainer_name, started_at=_utc_now(), completed=False,
        load_model=str(source.resolve()), save_model=str(output.resolve()),
        last_model=str(paths["last"].resolve()), initial_sha256=source_hash,
        requested_training_battles=battles, completed_training_battles=0,
        completed_training_battles_count="successful collection segments; interrupted segment may contain additional battles",
        progress=progress, cfg=asdict(cfg), teams=list(teams), parallel_battles=parallel_battles,
        round_battles=round_battles, eval_per_matchup=eval_per_matchup,
        confirm_per_matchup=confirm_per_matchup, target_win_rate=target_win_rate,
        checkpoint_every=checkpoint_every, seed=seed, torch_threads=torch_threads,
        observation_schema="decision_quality_v1", observation_dim=OBS_DIM,
        refinements=dict(damage_rank_coef=damage_rank_coef,preview_entropy_coef=preview_entropy_coef,
            focus_matchups=focus_matchups,curriculum_ema_alpha=.5 if focus_matchups else None,
            record_decisions=record_decisions,request_sync="new public turn and opponent entry before normal actions",
            ranking_scope="supported same-actor same-explicit-target attacks; partner action held fixed"),
        quality=dict(version=QUALITY_VERSION, dimension=QUALITY_DIM,
                     feature_names=list(QUALITY_FEATURE_NAMES), strength=quality_strength,
                     auxiliary_loss_coefficient=quality_loss_coef,
                     same_saved_policy_in_training_and_evaluation=True),
        quality_enabled_after_raw_source_baseline=False,
        reward=REWARD_CONFIG, reward_player="quality_reward.LatestRewardPlayer",
        quality_reward=dict(policy=QUALITY_REWARD_POLICY, nonbeneficial_ally_action=ALLY_ACTION_COST,
            executed_full_hp_heal_failure=[-.003,-.006,-.009],
            useful_spread_trade_has_no_extra_fixed_cost=True,
            first_small_nonlethal_single_trigger_per_target_only=True,
            shares_existing_turn_and_battle_budgets=True),
        selection_reward_config={**SELECTION_REWARD_CONFIG, **actual_coefficients},
        selection_coefficients=actual_coefficients,
        selection_coefficients_provenance=coefficient_provenance,
        reward_budgets=dict(positive=REWARD_CONFIG["positive_battle_budget"],
            negative=REWARD_CONFIG["negative_battle_budget"], failure_reserve=failure_reserve,
            terminal="+1/-1 unchanged", selection_once=SELECTION_REWARD_CONFIG["limit"]),
        opponent="unchanged MaxDamageDoublesPlayer", block_fake_out=False, extra_bans=False,
        validation_policy="frozen argmax; same saved forward logits and legal mask as training",
        validation_sampling="all 25 ordered matchups, mirrors included, equal actual counts",
        best_selection="development only: min(uniform25, legacy evaluate weighted), worst cell, uniform25",
        confirmation_policy="one fresh batch per development-selected best; never feeds curriculum or best ranking",
        confirmation_limit="adaptively triggered fresh batches; no untouched external test or guarantee of true 90% probability",
        rng_limit="Python/NumPy/Torch seeds do not fix Showdown RNG or asynchronous battle ordering",
        checkpoint_type="network weights only; new branch warmstart resets optimizer and RNG",
        target_status="not_confirmed", target_confirmed=False, stop_reason=None,
        evaluations=[], total_evaluation_battles=0, curriculum_rounds=[],
        artifacts={key:str(path.resolve()) for key,path in paths.items()},
        checkpoints={str(key):str(path.resolve()) for key,path in checkpoints.items()})
    output.parent.mkdir(parents=True, exist_ok=True)
    _write_manifest(paths["manifest"], metadata)
    old_threads = torch.get_num_threads()
    completed, agent, best, latest_development = 0, None, None, None
    confirmed_best_ids, confirmation_index = set(), 0
    curriculum = MatchupCurriculum(teams, target=target_win_rate, focus_count=focus_matchups)
    rng = random.Random(seed)

    def persist():
        metadata.update(completed_training_battles=completed,
                        output_sha256=_sha256(output) if output.is_file() else None,
                        last_sha256=_sha256(paths["last"]) if paths["last"].is_file() else None,
                        total_evaluation_battles=sum(row["total_battles"] for row in metadata["evaluations"]))
        _write_manifest(paths["manifest"], metadata)

    async def measure(phase, count, purpose, phase_seed, *, model_path=None):
        print(f"[latest] starting {phase}: {len(teams)**2*count} evaluation battles "
              f"({len(teams)**2} matchups x {count}); training_battles={completed}",flush=True)
        directory = paths["validation"]/phase
        directory.mkdir(parents=True, exist_ok=False)
        phase_cfg = replace(cfg, error_log_path=str(directory/"errors.jsonl"))
        try:
            report = await validate_model(agent, phase_cfg, teams, battles_per_matchup=count,
                seed=phase_seed, phase=phase, purpose=purpose,
                error_log_path=phase_cfg.error_log_path,
                action_log_dir=directory/"battles", model_path=model_path)
            report = verify_validation_report(report, teams, count)
        except BaseException as error:
            report = getattr(error, "validation_report", None)
            if report is not None:
                report = {**report, "phase":phase, "purpose":purpose, "validation_error":type(error).__name__}
                metadata["evaluations"].append(report)
                _write_manifest(directory/"results.json", report)
                _append_json(paths["evaluations"], report)
            raise
        report.update(phase=phase, purpose=purpose, training_battles=completed,
                      model_sha256=_sha256(model_path) if model_path else _sha256(paths["last"]))
        metadata["evaluations"].append(report)
        _write_manifest(directory/"results.json", report)
        _append_json(paths["evaluations"], report)
        persist()
        print(f"[{phase}] wins={report['wins']}/{report['total_battles']} "
              f"uniform={report['mean_win_rate']:.3%} evaluate={report['evaluate_weighted_win_rate']:.3%} "
              f"worst={report['worst_win_rate']:.3%}", flush=True)
        return report

    async def confirm_selected_best():
        nonlocal confirmation_index
        identifier = best["training_battles"]
        if identifier in confirmed_best_ids:
            return False
        confirmed_best_ids.add(identifier)
        confirmation_index += 1
        report = await measure(f"confirmation_{confirmation_index:03d}", confirm_per_matchup,
            "confirmation", seed+1_000_000+confirmation_index, model_path=paths["best"])
        report["selected_best_training_battles"] = identifier
        passed = qualifies(report, target_win_rate)
        metadata["confirmation_attempts"] = confirmation_index
        metadata["last_confirmation"] = report
        if passed:
            metadata.update(target_confirmed=True, target_status="observed_on_confirmation",
                            stop_reason="fresh_confirmation_met_both_observed_targets")
        persist()
        return passed

    try:
        torch.set_num_threads(torch_threads)
        random.seed(seed); np.random.seed(seed%(2**32)); torch.manual_seed(seed)
        await check_showdown_connection()
        agent = ProgressPPOAgent(cfg, update_log_path=paths["updates"], progress=progress)
        if not load_existing_model(agent, replace(cfg, model_path=str(source))):
            raise FileNotFoundError(f"Starting model disappeared: {source}")
        print(f"[latest] device={getattr(agent,'device','unknown')}; saving initial branch: {paths['last']}",flush=True)
        agent.save(str(paths["last"]))
        baseline = await measure("baseline", eval_per_matchup, "development", seed)
        latest_development = baseline
        agent.save(str(paths["best"]))
        best = dict(training_battles=0, report=baseline, rank=list(development_rank(baseline)),
                    model_sha256=_sha256(paths["best"]))
        metadata["best"] = best
        persist()
        if qualifies(baseline, target_win_rate):
            await confirm_selected_best()
        if not metadata["target_confirmed"]:
            agent.net.enable_quality(quality_strength)
            metadata["quality_enabled_after_raw_source_baseline"] = True
            agent.save(str(paths["last"]))
        while completed < battles and not metadata["target_confirmed"]:
            next_round = min(battles, (completed//round_battles+1)*round_battles)
            end = min(next_round, (completed//checkpoint_every+1)*checkpoint_every) if checkpoint_every else next_round
            count = end-completed
            schedule = curriculum.schedule(count, latest_development, rng=rng)
            metadata["curriculum_rounds"].append(dict(start=completed, end=end, **curriculum.last_summary))
            metadata["active_training_segment"] = dict(start=completed, requested_battles=count)
            persist()
            kwargs = dict(reward_log_path=str(paths["rewards"]), selection_log_path=str(paths["selection"]),
                          failure_reserve=failure_reserve)
            if coefficients is not None:
                kwargs["selection_coefficients"] = actual_coefficients
            if record_decisions:
                kwargs["decision_log_path"] = str(paths['decisions'])
            agent.net.train()
            await train_stage(agent, cfg, teams, "maxdamage", rng, count,
                team_schedule=schedule, learner_class=LatestRewardPlayer, learner_kwargs=kwargs)
            completed = end
            metadata.pop("active_training_segment", None)
            agent.save(str(paths["last"]))
            if completed in checkpoints:
                agent.save(str(checkpoints[completed]))
            persist()
            if completed != next_round:
                continue
            report = await measure(f"development_{completed:05d}", eval_per_matchup,
                                   "development", seed+completed)
            latest_development = report
            if development_rank(report) > tuple(best["rank"]):
                agent.save(str(paths["best"]))
                best = dict(training_battles=completed, report=report, rank=list(development_rank(report)),
                            model_sha256=_sha256(paths["best"]))
                metadata["best"] = best
                persist()
                if qualifies(report, target_win_rate):
                    await confirm_selected_best()
        if not metadata["target_confirmed"]:
            await confirm_selected_best()
        metadata.update(completed=True, finished_at=_utc_now(),
                        stop_reason=metadata["stop_reason"] or "training_budget_exhausted_without_confirmed_target")
        persist()
    except BaseException as error:
        metadata.update(completed=False, stopped_at=_utc_now(), error_type=type(error).__name__,
                        error=str(error), stop_reason="error_or_interruption",
                        partial_training_limit="last network may include completed updates within active segment; successful segment count is a lower bound")
        try:
            persist()
        except OSError as manifest_error:
            print(f"[WARN] Failed to persist error manifest: {manifest_error}", flush=True)
        raise
    finally:
        torch.set_num_threads(old_threads)
    print(f"best: {paths['best']}; last: {paths['last']}; target status: {metadata['target_status']}", flush=True)
    return metadata


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    for option, default in (("parallel-battles",20),("battles",20000),("round-battles",1000),
                            ("eval-per-matchup",10),("confirm-per-matchup",40),
                            ("checkpoint-every",1000),("seed",42),("torch-threads",1),
                            ("mini-batch-size",128),("update-every-episodes",100)):
        parser.add_argument("--"+option, type=int, default=default)
    for option, default in (("target-win-rate",.9),("lr",1e-4),("target-kl",.02),
                            ("value-clip-eps",.2),("quality-strength",1.),("quality-loss-coef",.1),
                            ("history-strength",1.),("strategy-strength",1.),
                            ("auxiliary-coef",.05),("failure-reserve",.05)):
        parser.add_argument("--"+option, type=float, default=default)
    parser.add_argument("--tactics-strength", dest="action_tactics_strength", type=float, default=1.)
    parser.add_argument("--load-model", default=DEFAULT_LOAD_MODEL)
    parser.add_argument("--save-model", default=DEFAULT_SAVE_MODEL)
    parser.add_argument("--selection-coefficients", default=None, metavar="JSON_PATH")
    parser.add_argument("--damage-rank-coef", type=float, default=0.)
    parser.add_argument("--preview-entropy-coef", type=float, default=None)
    parser.add_argument("--focus-matchups", type=int, default=0)
    parser.add_argument("--record-decisions", action="store_true")
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    try:
        _validate_options(vars(args))
    except ValueError as error:
        parser.error(str(error))
    asyncio.run(main(**vars(args)))
