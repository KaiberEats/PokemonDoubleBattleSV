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
                 minimum_weight=.1, maximum_weight_ratio=4., focus_count=0, ema_alpha=.5):
        self.pairs = ordered_matchups(team_names)
        for name, value in (("target", target), ("uniform_fraction", uniform_fraction),
                            ("minimum_weight", minimum_weight), ("maximum_weight_ratio", maximum_weight_ratio)):
            if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if not 0 < target <= 1 or not 0 < uniform_fraction <= 1 or minimum_weight <= 0 or maximum_weight_ratio < 1:
            raise ValueError("Invalid curriculum bounds")
        self.target, self.uniform_fraction = float(target), float(uniform_fraction)
        self.minimum_weight, self.maximum_weight_ratio = float(minimum_weight), float(maximum_weight_ratio)
        if isinstance(focus_count, bool) or not isinstance(focus_count, int) or not 0 <= focus_count <= len(self.pairs):
            raise ValueError("focus_count must be between zero and the number of matchups")
        if isinstance(ema_alpha, bool) or not isinstance(ema_alpha, Real) or not math.isfinite(ema_alpha) or not 0 < ema_alpha <= 1:
            raise ValueError("ema_alpha must be in (0,1]")
        self.focus_count, self.ema_alpha = focus_count, float(ema_alpha)
        self._ema_rates, self._last_validation_key = None, None
        self.focus_pairs = ()
        self._uniform_deck = []
        self.last_summary = None

    def weights(self, validation=None):
        rates = development_rates(validation, self.pairs)
        if self.focus_count and validation is not None:
            key = (validation.get('phase'), validation.get('seed'),
                   tuple((pair, rates[pair]) for pair in self.pairs))
            if key != self._last_validation_key:
                self._ema_rates = dict(rates) if self._ema_rates is None else {
                    pair: self.ema_alpha*rates[pair]+(1-self.ema_alpha)*self._ema_rates[pair]
                    for pair in self.pairs}
                self._last_validation_key = key
            rates = self._ema_rates
            # Optimize the existing evaluate weighting while retaining an equal
            # coverage half. A mirror cell represents twice as many eval games.
            ranked = sorted(self.pairs, key=lambda pair:
                (-(2 if pair[0] == pair[1] else 1)*max(0.,self.target-rates[pair]), pair))
            self.focus_pairs = tuple(pair for pair in ranked if rates[pair] < self.target)[:self.focus_count]
        else:
            self.focus_pairs = ()
        return {pair: (self.minimum_weight*(1. + (self.maximum_weight_ratio-1.)
                     *max(0., self.target-rates[pair])/self.target)
                     if not self.focus_pairs or pair in self.focus_pairs else 0.) for pair in self.pairs}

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
            focus_count=self.focus_count, focus_pairs=[list(pair) for pair in self.focus_pairs],
            ema_alpha=self.ema_alpha if self.focus_count else None,
            source="development validation only", replay_mixing=False)
        return schedule
