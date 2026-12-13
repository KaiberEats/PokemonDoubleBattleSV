"""Fork bounded turn-reward training and add a small, once-only team-selection reward."""

import argparse
import asyncio
from dataclasses import replace
import math
from numbers import Real
from pathlib import Path
import random

import action_tactics
from config import PPOConfig, OBS_DIM, SELECTION_FORECAST_OFFSET
from ppo import PPOAgent
from selection_reward import SelectionRewardPlayer, SELECTION_REWARD_CONFIG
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


async def main(parallel_battles=20, battles=5000, *, load_model=DEFAULT_LOAD_MODEL,
               save_model=DEFAULT_SAVE_MODEL, checkpoint_every=1000, seed=42,
               action_tactics_strength=1.0, trainer_name="train_selection_reward"):
    for name, value in (("parallel_battles", parallel_battles), ("battles", battles)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (isinstance(checkpoint_every, bool) or not isinstance(checkpoint_every, int)
            or checkpoint_every < 0):
        raise ValueError("checkpoint_every must be a nonnegative integer")
    if (isinstance(action_tactics_strength, bool)
            or not isinstance(action_tactics_strength, Real)
            or not math.isfinite(action_tactics_strength)
            or action_tactics_strength < 0):
        raise ValueError("action_tactics_strength must be a finite nonnegative number")
    action_tactics_strength = float(action_tactics_strength)
    if not load_model or not save_model:
        raise ValueError("Both load_model and save_model must be explicit nonempty paths")
    source, output = Path(load_model), Path(save_model)
    manifest, reward_log, selection_log = _validate_branch(source, output, battles,
                                                            checkpoint_every)

    initial_sha256 = _sha256(source)
    random.seed(seed)
    teams = load_teams()
    cfg = PPOConfig(update_every_episodes=50, parallel_battles=parallel_battles,
                    model_path=str(output), seed=seed, block_fake_out=False,
                    checkpoint_every=checkpoint_every,
                    action_tactics_strength=action_tactics_strength)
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
        selection_reward_config=SELECTION_REWARD_CONFIG,
        observation_schema=action_tactics.FEATURE_VERSION,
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
        selection_forecast_assumptions=(
            "public opposing species/level only; own known sets; four EV profiles; "
            "historical move possession is not action probability; "
            "approximate damage/speed and uniform opposing lead pairs"),
        reward_log=str(reward_log.resolve()), selection_log=str(selection_log.resolve()),
        error_log=str(Path(cfg.error_log_path).resolve()),
        started_at=_utc_now(), completed=False, output_sha256=None,
    )
    _write_manifest(manifest, metadata)
    print(f"training error log: {cfg.error_log_path}", flush=True)
    print(f"turn reward components: {reward_log}", flush=True)
    print(f"selection reward components: {selection_log}", flush=True)
    print(f"experiment: {manifest}; terminal reward=+1/-1; Fake Out unrestricted", flush=True)
    print(f"action tactics strength: {action_tactics_strength}; soft prior only, no extra bans", flush=True)
    label = "action-tactics" if trainer_name == "train_action_tactics" else "selection reward"
    print(f"starting MaxDamage-only {label} training: {battles} total battles; "
          f"parallel={parallel_battles}", flush=True)
    try:
        await train_stage(agent, cfg, teams, "maxdamage", random.Random(seed), battles,
                          learner_class=SelectionRewardPlayer,
                          learner_kwargs=dict(reward_log_path=str(reward_log),
                                              selection_log_path=str(selection_log)))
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


def build_parser():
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
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.parallel_battles < 1 or args.battles < 1 or args.checkpoint_every < 0:
        parser.error("battle counts must be positive; checkpoint-every must be nonnegative")
    asyncio.run(main(**vars(args)))
