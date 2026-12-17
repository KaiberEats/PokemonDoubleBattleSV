"""Bounded fresh-episode curriculum across every ordered team matchup.

Half of each normal-size batch is balanced coverage. The rest is sampled from
bounded development-validation deficits. Confirmation outcomes are deliberately
rejected as training feedback; no past rollout or off-policy replay is mixed in.
"""
from collections import Counter
import math
from numbers import Real
import random


def ordered_matchups(team_names):
    names = tuple(team_names)
    if not names or len(set(names)) != len(names) or any(not isinstance(name, str) or not name for name in names):
        raise ValueError("team_names must contain unique nonempty names")
    return tuple((left, right) for left in names for right in names)


def development_rates(report, pairs):
    if report is None:
        return {pair: .5 for pair in pairs}
    if (report.get("purpose") == "confirmation"
            or "confirm" in str(report.get("phase", "")).lower()):
        raise ValueError("Confirmation results cannot drive the curriculum")
    if report.get("complete") is not True:
        raise ValueError("Curriculum requires a complete development validation")
    rates = {}
    for cell in report.get("cells", ()):
        pair = (cell.get("learner_team"), cell.get("opponent_team"))
        value = cell.get("win_rate")
        if (pair not in pairs or pair in rates or isinstance(value, bool)
                or not isinstance(value, Real) or not math.isfinite(value) or not 0 <= value <= 1
                or not isinstance(cell.get("battles"), int) or cell["battles"] < 1):
            raise ValueError("Development validation has missing, duplicate or invalid matchup values")
        rates[pair] = float(value)
    if set(rates) != set(pairs):
        raise ValueError("Development validation must cover every ordered matchup")
    return rates


class MatchupCurriculum:
    def __init__(self, team_names, *, target=.9, uniform_fraction=.5,
                 minimum_weight=.1, maximum_weight_ratio=4.):
        self.pairs = ordered_matchups(team_names)
        for name, value in (("target", target), ("uniform_fraction", uniform_fraction),
                            ("minimum_weight", minimum_weight), ("maximum_weight_ratio", maximum_weight_ratio)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 < target <= 1 or not 0 < uniform_fraction <= 1 or minimum_weight <= 0 or maximum_weight_ratio < 1:
            raise ValueError("Invalid curriculum bounds")
        self.target, self.uniform_fraction = float(target), float(uniform_fraction)
        self.minimum_weight, self.maximum_weight_ratio = float(minimum_weight), float(maximum_weight_ratio)
        self._uniform_deck = []
        self.last_summary = None

    def weights(self, validation=None):
        rates = development_rates(validation, self.pairs)
        return {pair: self.minimum_weight*(1. + (self.maximum_weight_ratio-1.)
                     *max(0., self.target-rates[pair])/self.target) for pair in self.pairs}

    def schedule(self, battles, validation=None, *, rng=None):
        if isinstance(battles, bool) or not isinstance(battles, int) or battles < 1:
            raise ValueError("battles must be a positive integer")
        rng = random.Random() if rng is None else rng
        weights = self.weights(validation)
        # Small batches prioritize one balanced pass rather than starving cells
        # merely to preserve an exact 50/50 split. The deck spans later batches.
        uniform = min(battles, max(min(battles, len(self.pairs)), math.ceil(battles*self.uniform_fraction)))
        schedule = []
        for _ in range(uniform):
            if not self._uniform_deck:
                self._uniform_deck = list(self.pairs)
                rng.shuffle(self._uniform_deck)
            schedule.append(self._uniform_deck.pop())
        schedule.extend(rng.choices(self.pairs, weights=[weights[pair] for pair in self.pairs],
                                    k=battles-uniform))
        rng.shuffle(schedule)
        counts = Counter(schedule)
        self.last_summary = dict(
            battles=battles, uniform_battles=uniform, deficit_sampled_battles=battles-uniform,
            target=self.target, uniform_fraction=self.uniform_fraction,
            minimum_weight=self.minimum_weight, maximum_weight_ratio=self.maximum_weight_ratio,
            cells=[dict(learner_team=left, opponent_team=right,
                        training_battles=counts[(left,right)], deficit_weight=weights[(left,right)])
                   for left,right in self.pairs],
            source="development validation only", replay_mixing=False)
        return schedule
