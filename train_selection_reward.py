"""Fork bounded turn-reward training and add a small, once-only team-selection reward."""

import argparse
import asyncio
from collections.abc import Mapping
import hashlib
import json
from dataclasses import replace
import math
from numbers import Real
from pathlib import Path
import random

import action_tactics
import selection_forecasts
import strategy_history
import strategy_observation
from config import (PPOConfig, OBS_DIM, SELECTION_FORECAST_OFFSET,
                    PRE_STRATEGY_OBS_DIM, SELECTION_ROLE_OFFSET, STRATEGY_OFFSET,
                    HISTORY_SEQUENCE_OFFSET)
from ppo import PPOAgent
from selection_reward import (SelectionRewardPlayer, SELECTION_REWARD_CONFIG,
                              validate_selection_coefficients)
from train import load_existing_model
from train_team import load_teams, train_stage
from train_turn_reward import _sha256, _utc_now, _write_manifest
from turn_reward_events import REWARD_CONFIG


DEFAULT_LOAD_MODEL = "models/turn_reward_25000.pt"
DEFAULT_SAVE_MODEL = "models/selection_reward.pt"


def _paths_alias(left, right):
    """Recognize lexical, symbolic-link, and existing hard-link aliases."""
    if left.resolve() == right.resolve():
        return True
    return left.exists() and right.exists() and left.samefile(right)


def _validate_branch(source, output, battles, checkpoint_every):
    """Reject all model/log/checkpoint collisions before constructing an agent."""
    if not source.is_file():
        raise FileNotFoundError(f"Starting model not found: {source}")
    manifest = output.with_suffix(".run.json")
    reward_log = output.with_suffix(".rewards.jsonl")
    selection_log = output.with_suffix(".selection.jsonl")
    checkpoints = [] if checkpoint_every == 0 else [
        output.with_name(f"{output.stem}_{number:05d}{output.suffix}")
        for number in range(checkpoint_every, battles + 1, checkpoint_every)
    ]
    artifacts = [output, manifest, reward_log, selection_log, *checkpoints]
    protected = [source, source.with_suffix(".run.json"),
                 source.with_suffix(".rewards.jsonl"),
                 source.with_suffix(".selection.jsonl")]
    for index, path in enumerate(artifacts):
        if any(_paths_alias(path, original) for original in protected):
            raise ValueError(f"New run path would overwrite the starting model or its records: {path}")
        if any(_paths_alias(path, previous) for previous in artifacts[:index]):
            raise ValueError(f"New run output paths overlap: {path}")
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"Run output already exists; choose a new --save-model: {path}")
    if output.parent.exists() and not output.parent.is_dir():
        raise NotADirectoryError(f"Output directory is not a directory: {output.parent}")
    return manifest, reward_log, selection_log


def _selection_coefficients_input(value, source, output, battles, checkpoint_every):
    """Read a user-selected mapping or audit file; never edit the input file.

    The explicit option applies the supplied values even if an audit report
    still marks them unvalidated. Preserve that fact in provenance; an audit
    alone never enables this override.
    """
    if value is None:
        return None, dict(override=False, format="default", path=None, sha256=None,
                          out_of_sample_validated=None)
    if isinstance(value, Mapping):
        return validate_selection_coefficients(value), dict(
            override=True, format="explicit_mapping", path=None, sha256=None,
            out_of_sample_validated=None)
    if not isinstance(value, (str, Path)) or not str(value):
        raise ValueError("selection_coefficients must be a four-weight mapping or JSON file path")
    path = Path(value)
    artifacts = [source, source.with_suffix(".run.json"), source.with_suffix(".rewards.jsonl"),
                 source.with_suffix(".selection.jsonl"), output, output.with_suffix(".run.json"),
                 output.with_suffix(".rewards.jsonl"), output.with_suffix(".selection.jsonl")]
    if checkpoint_every:
        artifacts.extend(output.with_name(f"{output.stem}_{number:05d}{output.suffix}")
                         for number in range(checkpoint_every, battles+1, checkpoint_every))
    if any(_paths_alias(path, artifact) for artifact in artifacts):
        raise ValueError("Selection coefficient input aliases a model, run record, log or planned checkpoint")
    raw = path.read_bytes()
    try:
        payload = json.loads(raw)
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError(f"Invalid selection coefficient JSON: {path}") from error
    provenance = dict(override=True, format="explicit_mapping_file", path=str(path.resolve()),
                      sha256=hashlib.sha256(raw).hexdigest(), out_of_sample_validated=None)
    if isinstance(payload, Mapping) and "coefficient_review" in payload:
        payload = payload["coefficient_review"]
    if isinstance(payload, Mapping) and "review_candidate" in payload:
        provenance.update(format="explicit_audit_candidate",
                          out_of_sample_validated=payload.get("out_of_sample_validated"))
        payload = payload["review_candidate"]
    return validate_selection_coefficients(payload), provenance


async def main(parallel_battles=20, battles=5000, *, load_model=DEFAULT_LOAD_MODEL,
               save_model=DEFAULT_SAVE_MODEL, checkpoint_every=1000, seed=42,
               action_tactics_strength=1.0, trainer_name="train_selection_reward",
               history_strength=1.0, strategy_strength=1.0, auxiliary_coef=.05,
               failure_reserve=0.0, selection_coefficients=None):
    for name, value in (("parallel_battles", parallel_battles), ("battles", battles)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (isinstance(checkpoint_every, bool) or not isinstance(checkpoint_every, int)
            or checkpoint_every < 0):
        raise ValueError("checkpoint_every must be a nonnegative integer")
    for name, value in (("action_tactics_strength", action_tactics_strength),
                        ("history_strength", history_strength),
                        ("strategy_strength", strategy_strength),
                        ("auxiliary_coef", auxiliary_coef),
                        ("failure_reserve", failure_reserve)):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value) or value < 0):
            raise ValueError(f"{name} must be a finite nonnegative number")
    if failure_reserve > REWARD_CONFIG["negative_battle_budget"]:
        raise ValueError("failure_reserve must not exceed the negative battle budget (0.5)")
    action_tactics_strength, history_strength = float(action_tactics_strength), float(history_strength)
    strategy_strength, auxiliary_coef = float(strategy_strength), float(auxiliary_coef)
    failure_reserve = float(failure_reserve)
    if not load_model or not save_model:
        raise ValueError("Both load_model and save_model must be explicit nonempty paths")
    source, output = Path(load_model), Path(save_model)
    coefficient_override, coefficient_provenance = _selection_coefficients_input(
        selection_coefficients, source, output, battles, checkpoint_every)
    actual_coefficients = validate_selection_coefficients(coefficient_override)
    manifest, reward_log, selection_log = _validate_branch(source, output, battles,
                                                            checkpoint_every)

    initial_sha256 = _sha256(source)
    random.seed(seed)
    teams = load_teams()
    cfg = PPOConfig(update_every_episodes=50, parallel_battles=parallel_battles,
                    model_path=str(output), seed=seed, block_fake_out=False,
                    checkpoint_every=checkpoint_every,
                    action_tactics_strength=action_tactics_strength,
                    history_strength=history_strength, strategy_strength=strategy_strength,
                    auxiliary_coef=auxiliary_coef, failure_reserve=failure_reserve)
    agent = PPOAgent(cfg)
    if not load_existing_model(agent, replace(cfg, model_path=str(source))):
        raise FileNotFoundError(f"Starting model disappeared before loading: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        trainer=trainer_name, load_model=str(source.resolve()),
        save_model=str(output.resolve()), initial_sha256=initial_sha256,
        battles=battles, parallel_battles=parallel_battles, seed=seed,
        checkpoint_every=checkpoint_every, update_every_episodes=cfg.update_every_episodes,
        opponent="maxdamage", block_fake_out=False, opponent_block_fake_out=False,
        sampling="independent uniform learner/opponent teams, same as train_max; mirrors included",
        teams=list(teams), reward=REWARD_CONFIG,
        selection_reward_config={**SELECTION_REWARD_CONFIG, **actual_coefficients},
        selection_coefficients=actual_coefficients,
        selection_coefficients_provenance=coefficient_provenance,
        observation_schema="strategy_updates_v1",
        action_tactics_version=action_tactics.FEATURE_VERSION,
        observation_dim=OBS_DIM, selection_forecast_offset=SELECTION_FORECAST_OFFSET,
        action_tactics_strength=action_tactics_strength,
        action_tactics=dict(
            feature_version=action_tactics.FEATURE_VERSION,
            feature_dim=action_tactics.FEATURE_DIM,
            observation_dim=action_tactics.ACTION_TACTICS_DIM,
            feature_names=list(action_tactics.FEATURE_NAMES),
            prior_weights=list(action_tactics.PRIOR_WEIGHTS),
            max_prior_abs=action_tactics.MAX_PRIOR_ABS,
            strength=action_tactics_strength,
            zero_strength="disables new tactical observation block, fixed prior and learned action correction",
        ),
        history_strength=history_strength, strategy_strength=strategy_strength,
        auxiliary_coef=auxiliary_coef, failure_reserve=failure_reserve,
        pre_strategy_observation_dim=PRE_STRATEGY_OBS_DIM,
        selection_roles=dict(
            feature_version=selection_forecasts.ROLE_FEATURE_VERSION,
            feature_names=list(selection_forecasts.ROLE_FEATURE_NAMES),
            per_pokemon_dim=selection_forecasts.ROLE_FEATURE_DIM,
            observation_dim=selection_forecasts.SELECTION_ROLE_DIM,
            offset=SELECTION_ROLE_OFFSET, own_slot_order="battle.team",
            separate_encoders="first four lead; last four bench",
            entry_abilities="own known abilities and public single-ability opponent species; actual possible lead pairs only"),
        strategy_observation=dict(
            feature_version=strategy_observation.STRATEGY_VERSION,
            feature_names=list(strategy_observation.FEATURE_NAMES),
            observation_dim=strategy_observation.STRATEGY_DIM,
            offset=STRATEGY_OFFSET, strength=strategy_strength,
            next_turn_discount=strategy_observation.NEXT_TURN_DISCOUNT),
        history_sequence=dict(
            feature_version="history_sequence_v1", observation_dim=strategy_history.HISTORY_SEQUENCE_DIM,
            offset=HISTORY_SEQUENCE_OFFSET, window_steps=strategy_history.HISTORY_STEPS,
            event_width=strategy_history.HISTORY_WIDTH, gru_hidden_dim=32,
            strength=history_strength, chronology="completed earlier public turns only; battle-local window"),
        auxiliary_prediction=dict(
            feature_version="observed_action_outcomes_v1", coefficient=auxiliary_coef,
            labels=list(strategy_history.AUXILIARY_NAMES),
            dimension=strategy_history.AUXILIARY_DIM,
            supervision="executed public outcomes after the chosen action; incomplete/missing labels masked"),
        reward_budgets=dict(
            positive_battle_budget=REWARD_CONFIG["positive_battle_budget"],
            negative_battle_budget=REWARD_CONFIG["negative_battle_budget"],
            normal_negative_budget=REWARD_CONFIG["negative_battle_budget"]-failure_reserve,
            failure_negative_budget=failure_reserve,
            policy="reserved_failure" if failure_reserve else "shared_legacy",
            per_turn_limit=REWARD_CONFIG["turn_limit"],
            selection_once_limit=SELECTION_REWARD_CONFIG["limit"], terminal="+1/-1 unchanged"),
        selection_forecast_assumptions=(
            "public opposing species/level only; own known sets; four EV profiles; "
            "historical move possession is not action probability; "
            "approximate damage/speed and uniform opposing lead pairs"),
        reward_log=str(reward_log.resolve()), selection_log=str(selection_log.resolve()),
        error_log=str(Path(cfg.error_log_path).resolve()),
        started_at=_utc_now(), completed=False, output_sha256=None,
    )
    _write_manifest(manifest, metadata)
    if coefficient_override is not None:
        print(f"manual selection coefficient override: {actual_coefficients}; "
              f"out_of_sample_validated={coefficient_provenance['out_of_sample_validated']}", flush=True)
    print(f"training error log: {cfg.error_log_path}", flush=True)
    print(f"turn reward components: {reward_log}", flush=True)
    print(f"selection reward components: {selection_log}", flush=True)
    print(f"experiment: {manifest}; terminal reward=+1/-1; Fake Out unrestricted", flush=True)
    print(f"action tactics strength: {action_tactics_strength}; soft prior only, no extra bans", flush=True)
    print(f"strategy/history strengths: {strategy_strength}/{history_strength}; "
          f"auxiliary={auxiliary_coef}; reserved failure budget={failure_reserve}", flush=True)
    label = {"train_action_tactics": "action-tactics", "train_strategy": "strategy"}.get(trainer_name, "selection reward")
    print(f"starting MaxDamage-only {label} training: {battles} total battles; "
          f"parallel={parallel_battles}", flush=True)
    try:
        learner_kwargs = dict(reward_log_path=str(reward_log), selection_log_path=str(selection_log))
        if failure_reserve:
            learner_kwargs["failure_reserve"] = failure_reserve
        if coefficient_override is not None:
            learner_kwargs["selection_coefficients"] = actual_coefficients
        await train_stage(agent, cfg, teams, "maxdamage", random.Random(seed), battles,
                          learner_class=SelectionRewardPlayer, learner_kwargs=learner_kwargs)
        agent.save(str(output))
        metadata.update(completed=True, completed_battles=battles,
                        finished_at=_utc_now(), output_sha256=_sha256(output))
        _write_manifest(manifest, metadata)
    except BaseException as exc:
        metadata.update(completed=False, stopped_at=_utc_now(),
                        error_type=type(exc).__name__, error=str(exc),
                        output_sha256=_sha256(output) if output.is_file() else None)
        try:
            _write_manifest(manifest, metadata)
        except OSError as manifest_error:
            print(f"[WARN] Failed to update run manifest: {manifest_error}", flush=True)
        raise
    print(f"saved: {output}", flush=True)


def build_parser(*, include_strategy=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel-battles", type=int, default=20,
                        help="Maximum simultaneous battles (default: 20)")
    parser.add_argument("--battles", "--battles-per-opponent", type=int, default=5000,
                        help="Total battles across all workers (default: 5000)")
    parser.add_argument("--load-model", default=DEFAULT_LOAD_MODEL,
                        help="Existing starting model, preserved without modification")
    parser.add_argument("--save-model", default=DEFAULT_SAVE_MODEL,
                        help="New output path; existing models/logs/checkpoints are never overwritten")
    parser.add_argument("--checkpoint-every", type=int, default=1000,
                        help="Numbered checkpoint interval; 0 disables (default: 1000)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tactics-strength", dest="action_tactics_strength", type=float, default=1.0,
                        help="Soft tactical guidance strength; 0 disables fixed/learned correction (default: 1)")
    if include_strategy:
        parser.add_argument("--history-strength", type=float, default=1.,
                            help="GRU history feature strength; 0 disables policy contribution")
        parser.add_argument("--strategy-strength", type=float, default=1.,
                            help="Role and strategy observation strength; 0 disables policy contribution")
        parser.add_argument("--auxiliary-coef", type=float, default=.05,
                            help="Masked public-outcome auxiliary loss coefficient; 0 disables")
        parser.add_argument("--failure-reserve", type=float, default=0.,
                            help="Reserve part of the existing 0.5 negative budget for avoidable failures")
        parser.add_argument("--selection-coefficients", default=None, metavar="JSON_PATH",
                            help="Explicitly apply four reviewed selection weights or an audit review_candidate; defaults remain unchanged")
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.parallel_battles < 1 or args.battles < 1 or args.checkpoint_every < 0:
        parser.error("battle counts must be positive; checkpoint-every must be nonnegative")
    asyncio.run(main(**vars(args)))
