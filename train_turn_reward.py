"""Continue MaxDamage training with bounded turn rewards and the original +/-1 outcome."""

import argparse
import asyncio
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

from config import PPOConfig
from ppo import PPOAgent
from train import load_existing_model
from train_team import load_teams, train_stage
from turn_reward import TurnRewardPlayer
from turn_reward_events import REWARD_CONFIG


DEFAULT_LOAD_MODEL = "models/tactical_39000.pt"
DEFAULT_SAVE_MODEL = "models/turn_reward.pt"


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_manifest(path, metadata):
    """Replace the manifest only after its complete JSON has reached disk."""
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                         dir=path.parent, prefix=path.name + ".",
                                         suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(metadata, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


async def main(parallel_battles=20, battles=5000, *, load_model=DEFAULT_LOAD_MODEL,
               save_model=DEFAULT_SAVE_MODEL, checkpoint_every=1000, seed=42):
    for name, value in (("parallel_battles", parallel_battles), ("battles", battles)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (isinstance(checkpoint_every, bool) or not isinstance(checkpoint_every, int)
            or checkpoint_every < 0):
        raise ValueError("checkpoint_every must be a nonnegative integer")
    if not load_model or not save_model:
        raise ValueError("Both load_model and save_model must be explicit nonempty paths")
    source, output = Path(load_model), Path(save_model)
    if not source.is_file():
        raise FileNotFoundError(f"Starting model not found: {source}")
    if source.resolve() == output.resolve():
        raise ValueError("Use a separate --save-model to preserve the starting model")
    manifest = output.with_suffix(".run.json")
    reward_log = output.with_suffix(".rewards.jsonl")
    for path in (output, manifest, reward_log):
        if path.exists():
            raise FileExistsError(f"Run output already exists; choose a new --save-model: {path}")
    if output.parent.exists() and not output.parent.is_dir():
        raise NotADirectoryError(f"Output directory is not a directory: {output.parent}")

    initial_sha256 = _sha256(source)
    random.seed(seed)
    teams = load_teams()
    cfg = PPOConfig(update_every_episodes=50, parallel_battles=parallel_battles,
                    model_path=str(output), seed=seed, block_fake_out=False,
                    checkpoint_every=checkpoint_every)
    agent = PPOAgent(cfg)
    if not load_existing_model(agent, replace(cfg, model_path=str(source))):
        raise FileNotFoundError(f"Starting model disappeared before loading: {source}")
    output.parent.mkdir(parents=True, exist_ok=True)
    metadata = dict(
        trainer="train_turn_reward", load_model=str(source.resolve()),
        save_model=str(output.resolve()), initial_sha256=initial_sha256,
        battles=battles, parallel_battles=parallel_battles, seed=seed,
        checkpoint_every=checkpoint_every, update_every_episodes=cfg.update_every_episodes,
        opponent="maxdamage", block_fake_out=False, opponent_block_fake_out=False,
        sampling="independent uniform learner/opponent teams, same as train_max; mirrors included",
        teams=list(teams), reward=REWARD_CONFIG,
        reward_log=str(reward_log.resolve()), error_log=str(Path(cfg.error_log_path).resolve()),
        started_at=_utc_now(), completed=False, output_sha256=None,
    )
    _write_manifest(manifest, metadata)
    print(f"training error log: {cfg.error_log_path}", flush=True)
    print(f"turn reward components: {reward_log}", flush=True)
    print(f"experiment: {manifest}; terminal reward=+1/-1; Fake Out unrestricted", flush=True)
    print(f"starting MaxDamage-only turn reward training: {battles} total battles; "
          f"parallel={parallel_battles}", flush=True)
    try:
        await train_stage(agent, cfg, teams, "maxdamage", random.Random(seed), battles,
                          learner_class=TurnRewardPlayer,
                          learner_kwargs=dict(reward_log_path=str(reward_log)))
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
                        help="New output path; existing models/logs are never overwritten at startup")
    parser.add_argument("--checkpoint-every", type=int, default=1000,
                        help="Numbered checkpoint interval; 0 disables (default: 1000)")
    parser.add_argument("--seed", type=int, default=42)
    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    if args.parallel_battles < 1 or args.battles < 1 or args.checkpoint_every < 0:
        parser.error("battle counts must be positive; checkpoint-every must be nonnegative")
    asyncio.run(main(**vars(args)))
