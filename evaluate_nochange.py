"""Evaluate a frozen PPO model against MaxDamage without voluntary switches."""

import argparse
import asyncio
import hashlib
from itertools import combinations
import json
from pathlib import Path
import random

import numpy as np

from config import PPOConfig, TEAM_PATH, new_error_log_path
from evaluate import DeterministicPPOAgent, evaluate_against, format_summary
from maxdamage_nochange import MaxDamageNoChangeDoublesPlayer
from random_team import TrainingBans
from team_loader import load_team


DEFAULT_MODEL_PATH = TEAM_PATH.parent / "models" / "turn_reward_25000.pt"
OPPONENT_NAME = "maxdamage_nochange"


async def main(n_eval=100, *, model=None, block_fake_out=False, seed=42):
    if n_eval < 1:
        raise ValueError("n_eval must be positive")
    random.seed(seed)
    np.random.seed(seed)
    cfg = PPOConfig(
        model_path=str(model or DEFAULT_MODEL_PATH),
        seed=seed,
        block_fake_out=block_fake_out,
        error_log_path=new_error_log_path().replace("training_errors_", "evaluation_errors_"),
    )
    agent = DeterministicPPOAgent(cfg)
    agent.load(cfg.model_path)
    agent.net.eval()
    teams = [(f"team{i}", load_team(TEAM_PATH.with_name(f"team{i}.txt")))
             for i in range(1, 6)]
    bans = TrainingBans(cfg.training_bans_path)
    for _, team in teams:
        bans.validate_team(team)

    print(f"evaluation error log: {cfg.error_log_path}")
    print(f"evaluation model: {cfg.model_path}; learner block_fake_out={block_fake_out}; seed={seed}", flush=True)
    pairs = list(combinations(teams, 2))
    print(f"round robin: {len(pairs)} pairs x {n_eval} battles x 1 agent "
          f"= {len(pairs) * n_eval} battles", flush=True)
    results = []
    print(f"\n===== player2: {OPPONENT_NAME} =====", flush=True)
    for pair in pairs:
        results.extend(await evaluate_against(
            agent, MaxDamageNoChangeDoublesPlayer, OPPONENT_NAME, n_eval, pair, cfg
        ))
    print(format_summary(results, [name for name, _ in teams], [OPPONENT_NAME]), flush=True)
    report = Path(cfg.error_log_path).with_suffix("") / "results.json"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(dict(
        model=str(Path(cfg.model_path).resolve()),
        model_sha256=hashlib.sha256(Path(cfg.model_path).read_bytes()).hexdigest(),
        seed=seed,
        block_fake_out=block_fake_out,
        opponent_block_fake_out=False,
        results=results,
    ), indent=2), encoding="utf-8")
    print(f"evaluation results: {report}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Round robin of team1-team5: PPO vs MaxDamage without voluntary switches"
    )
    parser.add_argument("--battles", type=int, default=100,
                        help="Battles per team pair; teams alternate (default: 100)")
    parser.add_argument("--model", help=f"Model to evaluate (default: {DEFAULT_MODEL_PATH})")
    parser.add_argument("--block-fake-out", action="store_true",
                        help="Restrict the evaluated PPO only; opponent Fake Out remains unrestricted")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.battles < 1:
        parser.error("--battles must be positive")
    asyncio.run(main(args.battles, model=args.model,
                     block_fake_out=args.block_fake_out, seed=args.seed))
