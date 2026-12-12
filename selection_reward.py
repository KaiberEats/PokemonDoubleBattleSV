"""Small, preview-only team-selection feedback, separate from turn rewards.

All alternatives are scored from the same public preview. Scores are frozen
before choosing a team; actual opponent selections and later battle events
cannot retrospectively change them.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from action_mapper import _teampreview_orders
from config import ACTION_DIM
from own_set_metadata import own_set_metadata
from turn_reward import TurnRewardPlayer


SELECTION_REWARD_CONFIG = {
    "attack_coverage": 0.020,
    "defense_response": 0.010,
    "lead": 0.015,
    "synergy": 0.005,
    "limit": 0.050,
    "baseline": "mean of all legal choices in the same preview",
    "synergy_aggregation": "maximum useful selected pair",
    "selection_only": True,
    "payout": "once, on completed battle",
}
_COMPONENTS = ("attack_coverage", "defense_response", "lead", "synergy")


def _matrix(data, name, shape):
    matrix = np.asarray(data[name], dtype=np.float64)
    if matrix.shape not in (shape, (6, 6)) or any(size > 6 for size in shape):
        raise ValueError(f"{name}: expected shape {shape} or padded (6, 6), got {matrix.shape}")
    if not np.isfinite(matrix).all() or ((matrix < 0) | (matrix > 1)).any():
        raise ValueError(f"{name}: forecast values must be finite and within [0, 1]")
    return matrix[:shape[0], :shape[1]]


@dataclass(frozen=True)
class SelectionSnapshot:
    own_species: tuple
    opponent_species: tuple
    orders: tuple
    components: np.ndarray
    baseline: np.ndarray
    bonuses: np.ndarray

    def score(self, action):
        if (isinstance(action, (bool, np.bool_))
                or not isinstance(action, (int, np.integer))
                or not 0 <= int(action) < len(self.orders)):
            raise ValueError(f"Invalid team-selection action: {action!r}")
        action = int(action)
        return {
            "action": action,
            "order": self.orders[action],
            "components": dict(zip(_COMPONENTS, map(float, self.components[action]))),
            "baseline": dict(zip(_COMPONENTS, map(float, self.baseline))),
            "centered": dict(zip(_COMPONENTS,
                                 map(float, self.components[action] - self.baseline))),
            "bonus": float(self.bonuses[action]),
        }


def score_selection_snapshot(battle, *, own_sets=None, forecast=None):
    """Freeze all legal candidate scores in original own-team action order."""
    if forecast is None:
        from selection_forecasts import describe_selection
        forecast = describe_selection(battle, own_sets=own_sets)
    own = tuple(forecast["own_species"])
    opponents = tuple(forecast["opponent_species"])
    n, m = len(own), len(opponents)
    orders = tuple(tuple(i - 1 for i in order)
                   for order in _teampreview_orders(battle)[:ACTION_DIM])
    if n != len(getattr(battle, "team", {}) or {}):
        raise ValueError("Selection forecast own-team order does not match battle.team")
    attack = _matrix(forecast, "attack", (n, m))
    defense = _matrix(forecast, "defense", (n, m))
    lead = _matrix(forecast, "lead", (n, n))
    synergy = _matrix(forecast, "synergy", (n, n))
    values = np.zeros((len(orders), len(_COMPONENTS)), dtype=np.float64)
    for index, order in enumerate(orders):
        if m and order:
            values[index, 0] = float(attack[list(order)].max(axis=0).mean())
            values[index, 1] = float(defense[list(order)].max(axis=0).mean())
        if m and len(order) >= 2:
            values[index, 2] = float(lead[order[0], order[1]])
            # Bench order and duplicate coverage earn no extra credit.
            values[index, 3] = max(
                float(max(synergy[a, b], synergy[b, a]))
                for i, a in enumerate(order) for b in order[i + 1:])
    baseline = values.mean(axis=0) if orders else np.zeros(len(_COMPONENTS))
    weights = np.array([SELECTION_REWARD_CONFIG[k] for k in _COMPONENTS])
    bonuses = np.clip((values - baseline) @ weights,
                      -SELECTION_REWARD_CONFIG["limit"],
                      SELECTION_REWARD_CONFIG["limit"])
    # No tiny-variance normalization: uncertain/identical choices get zero.
    bonuses[np.abs(bonuses) < 1e-12] = 0.0
    for array in (values, baseline, bonuses):
        array.setflags(write=False)
    return SelectionSnapshot(own, opponents, orders, values, baseline, bonuses)


class SelectionRewardPlayer(TurnRewardPlayer):
    """Keep turn and terminal feedback; add only one selection-transition bonus."""

    def __init__(self, *args, selection_log_path, **kwargs):
        self.selection_log_path = Path(selection_log_path)
        self._selection_rewards = {}
        super().__init__(*args, **kwargs)

    def teampreview(self, battle):
        if not self.training:
            return super().teampreview(battle)
        with self._turn_reward_lock:
            snapshot = score_selection_snapshot(battle, own_sets=own_set_metadata(self))
            order = super().teampreview(battle)
            selection = self._selection_decisions.get(battle.battle_tag)
            if selection is not None:
                chosen = snapshot.score(selection[1])
                self._selection_rewards[battle.battle_tag] = (snapshot, chosen)
            return order

    def selection_reward(self, battle, reward):
        # The base player calls this only for its existing selection transition.
        # Pop first: a repeated finalize call or a server retry cannot pay twice.
        if not self.training or not getattr(battle, "finished", False):
            return reward
        pending = self._selection_rewards.pop(battle.battle_tag, None)
        if pending is None:
            return reward
        snapshot, chosen = pending
        bonus = chosen["bonus"]
        row = dict(battle=battle.battle_tag, kind="selection_summary",
                   own_species=snapshot.own_species,
                   opponent_species=snapshot.opponent_species,
                   selected_species=[snapshot.own_species[i] for i in chosen["order"]],
                   lead_species=[snapshot.own_species[i] for i in chosen["order"][:2]],
                   candidate_count=len(snapshot.orders), terminal=float(reward),
                   selection_reward=float(reward + bonus),
                   assumptions="public preview only; EV 0/252; unknown opponent sets inferred",
                   **chosen)
        self.selection_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.selection_log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        return reward + bonus

    def finalize_battle(self, battle):
        with self._turn_reward_lock:
            try:
                return super().finalize_battle(battle)
            finally:
                if getattr(battle, "finished", False):
                    self._selection_rewards.pop(battle.battle_tag, None)
