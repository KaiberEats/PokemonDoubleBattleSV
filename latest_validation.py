"""Frozen argmax validation with equal counts for all ordered matchups.

Python seeds do not control Showdown's server-side RNG or asynchronous request
ordering. A confirmation batch is fresh evaluation data, not a guaranteed or
reusable external test of a true 90 percent win probability.
"""
import asyncio
from collections import deque
import copy
import math
import random
from urllib.parse import urlsplit

import numpy as np
import torch

from config import LOCAL_SERVER, EVAL_FORMAT
from evaluate import PPODoublesPlayer
from max_damage_player import MaxDamageDoublesPlayer
from train import training_account, run_training_battle, stop_players
from training_errors import TrainingErrorRecorder
from matchup_curriculum import ordered_matchups


async def check_showdown_connection(timeout=5.):
    """Fail promptly for an unreachable server; TCP reachability is not a login test."""
    address=LOCAL_SERVER.websocket_url
    parsed=urlsplit(address)
    host=parsed.hostname
    port=parsed.port or (443 if parsed.scheme == 'wss' else 80)
    if not host or parsed.scheme not in {'ws','wss'}:
        raise ValueError(f"Invalid Showdown websocket URL: {address}")
    print(f"[latest] checking Showdown TCP connection: {host}:{port}",flush=True)
    try:
        _,writer=await asyncio.wait_for(asyncio.open_connection(host,port),timeout=timeout)
    except (OSError,asyncio.TimeoutError) as error:
        raise RuntimeError(f"Cannot connect to Showdown at {address}. Start the Showdown server "
                           "in another terminal on this host and check LOCAL_SERVER in config.py.") from error
    writer.close()
    try:
        await asyncio.wait_for(writer.wait_closed(),timeout=timeout)
    except (OSError,asyncio.TimeoutError):
        pass
    print("[latest] Showdown TCP reachable; websocket login and battles are checked next",flush=True)


def wilson_interval(wins, battles):
    if not battles:
        return None
    value, z = wins/battles, 1.959963984540054
    denominator = 1. + z*z/battles
    center = (value+z*z/(2*battles))/denominator
    radius = z*math.sqrt(value*(1-value)/battles+z*z/(4*battles*battles))/denominator
    return [max(0., center-radius), min(1., center+radius)]


def summarize_validation(rows, team_names, battles_per_matchup, *, phase, seed, purpose="development"):
    team_names = tuple(team_names)
    pairs = ordered_matchups(team_names)
    if isinstance(battles_per_matchup, bool) or not isinstance(battles_per_matchup, int) or battles_per_matchup < 1:
        raise ValueError("battles_per_matchup must be positive")
    cells = {pair: dict(learner_team=pair[0], opponent_team=pair[1], battles=0,
                       wins=0, losses=0, ties=0) for pair in pairs}
    for row in rows:
        pair = (row["learner_team"], row["opponent_team"])
        if pair not in cells or row["result"] not in ("win", "loss", "draw"):
            raise ValueError("Unexpected validation matchup or outcome")
        cell = cells[pair]
        cell["battles"] += 1
        cell[{"win":"wins", "loss":"losses", "draw":"ties"}[row["result"]]] += 1
        if cell["battles"] > battles_per_matchup:
            raise ValueError("Too many validation battles in a matchup")
    complete = all(cell["battles"] == battles_per_matchup for cell in cells.values())
    for cell in cells.values():
        cell["win_rate"] = cell["wins"]/cell["battles"] if cell["battles"] else None
        cell["wilson_95"] = wilson_interval(cell["wins"], cell["battles"])
    total = sum(cell["battles"] for cell in cells.values())
    wins = sum(cell["wins"] for cell in cells.values())
    mean = sum(cell["win_rate"] for cell in cells.values())/len(pairs) if complete else None
    # Existing evaluate.py gives mirror cells twice each off-diagonal cell's
    # weight. Report it too, while actually measuring every cell equally here.
    weighted = (sum((2 if left == right else 1)*cells[(left,right)]["win_rate"]
                    for left,right in pairs)/(len(pairs)+len(tuple(team_names)))) if complete else None
    return dict(phase=phase, purpose=purpose, seed=seed, complete=complete,
                team_names=list(team_names), battles_per_matchup=battles_per_matchup,
                expected_battles=len(pairs)*battles_per_matchup, total_battles=total,
                wins=wins, losses=sum(cell["losses"] for cell in cells.values()),
                ties=sum(cell["ties"] for cell in cells.values()),
                mean_win_rate=mean, evaluate_weighted_win_rate=weighted,
                worst_win_rate=min(cell["win_rate"] for cell in cells.values()) if complete else None,
                wilson_95=wilson_interval(wins,total), cells=list(cells.values()),
                policy="frozen network; argmax over the same forward logits and legal action mask",
                extra_bans=False, opponent="unchanged MaxDamageDoublesPlayer",
                rng_limit="Python seed is applied and caller RNG restored; Showdown RNG and asynchronous scheduling are not fixed",
                confidence_limit="Observed validation rates, not proof that the true win probability is at least target")


def verify_validation_report(report, team_names, expected_per_matchup):
    """Recompute aggregates from all equal-size cells before model selection."""
    team_names = tuple(team_names)
    pairs = ordered_matchups(team_names)
    cells = report.get("cells", ())
    seen, rows = set(), []
    for cell in cells:
        pair = (cell.get("learner_team"), cell.get("opponent_team"))
        if pair not in pairs or pair in seen:
            raise ValueError("Validation report has duplicate or unexpected matchup")
        seen.add(pair)
        for key in ("battles", "wins", "losses", "ties"):
            if isinstance(cell.get(key), bool) or not isinstance(cell.get(key), int) or cell[key] < 0:
                raise ValueError("Validation report counts must be nonnegative integers")
        if cell["battles"] != expected_per_matchup or cell["wins"]+cell["losses"]+cell["ties"] != cell["battles"]:
            raise ValueError("Validation must complete the same requested count in every matchup")
        for result, key in (("win","wins"),("loss","losses"),("draw","ties")):
            rows.extend(dict(learner_team=pair[0],opponent_team=pair[1],result=result) for _ in range(cell[key]))
    if seen != set(pairs) or report.get("complete") is not True:
        raise ValueError("Validation must include every ordered matchup, including mirrors")
    recomputed = summarize_validation(rows,team_names,expected_per_matchup,
        phase=report.get("phase","validation"),seed=report.get("seed"),purpose=report.get("purpose","development"))
    return {**report, **{key:recomputed[key] for key in ("mean_win_rate","evaluate_weighted_win_rate",
             "worst_win_rate","total_battles","wins","losses","ties","wilson_95","cells")}}


def development_rank(report):
    return (min(report["mean_win_rate"],report["evaluate_weighted_win_rate"]),
            report["worst_win_rate"],report["mean_win_rate"])


def qualifies(report,target):
    return (report.get("complete") is True and report.get("mean_win_rate") is not None
            and report.get("evaluate_weighted_win_rate") is not None
            and min(report["mean_win_rate"],report["evaluate_weighted_win_rate"]) >= target)


class FrozenArgmaxAgent:
    def __init__(self, agent, model_path=None):
        self.device = agent.device
        self.net = copy.deepcopy(agent.net)
        if model_path is not None:
            self.net.load_state_dict(torch.load(model_path,map_location=self.device))
        self.net.eval()
        for parameter in self.net.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def act(self, observation, mask):
        x=torch.as_tensor(observation,dtype=torch.float32,device=self.device).unsqueeze(0)
        legal=torch.as_tensor(mask,dtype=torch.bool,device=self.device).unsqueeze(0).clone()
        logits,value=self.net(x)
        logits=torch.nan_to_num(logits,nan=0.,posinf=1e6,neginf=-1e6)
        if not legal.any():legal[:]=True
        action=int(logits.masked_fill(~legal,-1e9).argmax(-1).item())
        return action,0.,float(value.item())


async def validate_model(agent,cfg,teams,*,battles_per_matchup,seed,phase,
                         purpose="development",error_log_path=None,action_log_dir=None,model_path=None,progress_interval=10.):
    pairs=ordered_matchups(teams)
    if isinstance(battles_per_matchup,bool) or not isinstance(battles_per_matchup,int) or battles_per_matchup<1:
        raise ValueError("battles_per_matchup must be a positive integer")
    parallel=getattr(cfg,"parallel_battles",20)
    if isinstance(parallel,bool) or not isinstance(parallel,int) or parallel<1:
        raise ValueError("parallel_battles must be positive")
    if not math.isfinite(progress_interval) or progress_interval <= 0:
        raise ValueError("progress_interval must be finite and positive")
    python_rng=random.getstate();numpy_rng=np.random.get_state();torch_rng=torch.get_rng_state()
    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    original_mode=agent.net.training
    rows=[];players=[];tasks=[];monitor=None;active={}
    total=len(pairs)*battles_per_matchup
    started=asyncio.get_running_loop().time()
    def status():
        elapsed=asyncio.get_running_loop().time()-started
        wins=sum(row['result']=='win' for row in rows)
        pending=', '.join(f"worker={worker+1}:{left}_vs_{right}" for worker,(left,right) in list(active.items())[:3])
        print(f"[{phase}] completed={len(rows)}/{total} wins={wins} active={len(active)} "
              f"elapsed={elapsed:.1f}s"+(f" waiting_on={pending}" if pending else ''),flush=True)
    async def heartbeat():
        while True:
            await asyncio.sleep(progress_interval)
            status()
    try:
        random.seed(seed);np.random.seed(seed%(2**32));torch.manual_seed(seed)
        print(f"[{phase}] preparing frozen evaluation policy; battles={total}; "
              f"parallel={min(parallel,total)}; per_battle_timeout={cfg.battle_timeout_seconds if hasattr(cfg,'battle_timeout_seconds') else 180}s",flush=True)
        frozen=FrozenArgmaxAgent(agent,model_path=model_path)
        recorder=TrainingErrorRecorder(error_log_path or cfg.error_log_path)
        jobs=deque((left,right,index) for index in range(battles_per_matchup) for left,right in pairs)
        async def worker(number):
            common=dict(error_recorder=recorder,battle_format=EVAL_FORMAT,
                        server_configuration=LOCAL_SERVER,max_concurrent_battles=1)
            first=next(iter(teams))
            trace={}
            if getattr(cfg,'decision_log_path',None):
                from pathlib import Path
                trace['decision_log_path']=str(Path(error_log_path or cfg.error_log_path).with_name('decisions.jsonl'))
            learner=PPODoublesPlayer(account_configuration=training_account("latestval"+str(number)),
                ppo_agent=frozen,training=False,block_fake_out=False,team=teams[first],**trace,**common)
            players.append(learner)
            opponent=MaxDamageDoublesPlayer(account_configuration=training_account("latestmax"+str(number)),
                team=teams[first],**common)
            players.append(opponent)
            first_job=True
            while jobs:
                left,right,index=jobs.popleft()
                active[number]=(left,right)
                if first_job:
                    print(f"[{phase}] worker={number+1} started {left} vs {right}",flush=True)
                    first_job=False
                learner.update_team(teams[left]);opponent.update_team(teams[right])
                if action_log_dir is not None:
                    from pathlib import Path
                    learner.action_log_dir=Path(action_log_dir)/f"{left}_vs_{right}"
                before=(learner.n_finished_battles,learner.n_won_battles,learner.n_lost_battles)
                try:
                    await run_training_battle(learner,opponent,cfg,battle_format=EVAL_FORMAT)
                except Exception as error:
                    print(f"[{phase}] worker={number+1} {left} vs {right} failed: "
                          f"{type(error).__name__}: {error}; error_log={error_log_path or cfg.error_log_path}; "
                          f"server={LOCAL_SERVER.websocket_url}",flush=True)
                    raise
                delta=(learner.n_finished_battles-before[0],learner.n_won_battles-before[1],learner.n_lost_battles-before[2])
                if delta not in ((1,1,0),(1,0,1),(1,0,0)):
                    raise RuntimeError(f"Unexpected validation battle counters: {delta}")
                rows.append(dict(learner_team=left,opponent_team=right,
                                 result="win" if delta[1] else "loss" if delta[2] else "draw"))
                active.pop(number,None)
                if len(rows)==1 or len(rows)%10==0 or len(rows)==total:status()
        monitor=asyncio.create_task(heartbeat())
        tasks=[asyncio.create_task(worker(i)) for i in range(min(parallel,len(jobs)))]
        await asyncio.gather(*tasks)
        return summarize_validation(rows,tuple(teams),battles_per_matchup,phase=phase,seed=seed,purpose=purpose)
    except BaseException as error:
        error.validation_report=summarize_validation(rows,tuple(teams),battles_per_matchup,
            phase=phase,seed=seed,purpose=purpose)
        raise
    finally:
        if monitor is not None:
            monitor.cancel()
            await asyncio.gather(monitor,return_exceptions=True)
        for task in tasks:
            if not task.done():task.cancel()
        if tasks:await asyncio.gather(*tasks,return_exceptions=True)
        try:
            await stop_players(*players)
        finally:
            random.setstate(python_rng);np.random.set_state(numpy_rng);torch.set_rng_state(torch_rng)
            if cuda_rng is not None:torch.cuda.set_rng_state_all(cuda_rng)
            agent.net.train(original_mode)
