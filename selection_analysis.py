"""Audit frozen selection scores against actual outcomes within each matchup.

This is observational diagnostics, not a causal estimate of selection quality.
The battle policy, opponent choices and RNG also determine wins. Coefficient
suggestions are bounded review candidates only: this module never changes or
loads reward weights. Validate a candidate on independent, held-out battles
before explicitly changing training configuration.
"""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

COMPONENTS = ("attack_coverage", "defense_response", "lead", "synergy")
DEFAULT_COEFFICIENTS = dict(zip(COMPONENTS, (.020, .010, .015, .005)))
LIMIT = .050


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite number")
    return number


def read_selection_logs(paths):
    rows, counts, seen = [], Counter(), set()
    for value in paths:
        path = Path(value)
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                counts["input_lines"] += 1
                try:
                    raw = json.loads(line)
                    if raw.get("kind", "selection_summary") != "selection_summary":
                        counts["other_events"] += 1
                        continue
                    terminal = _finite(raw["terminal"])
                    score = _finite(raw["bonus"])
                    own = tuple(raw["own_species"])
                    opponent = tuple(raw["opponent_species"])
                    selected = tuple(raw["selected_species"])
                    lead = tuple(raw["lead_species"])
                    if (not own or not opponent or not lead or not selected
                            or any(not isinstance(name, str) or not name for name in own + opponent + selected + lead)
                            or not set(lead) <= set(selected) <= set(own)):
                        raise ValueError("invalid preview/selection species")
                    if terminal == 0:
                        counts["ties_excluded"] += 1
                        continue
                    outcome = "win" if terminal > 0 else "loss"
                    if raw.get("outcome", outcome) != outcome:
                        raise ValueError("outcome disagrees with terminal reward")
                    identity = (str(path.resolve()), str(raw.get("battle", line_number)))
                    if identity in seen:
                        counts["duplicates_excluded"] += 1
                        continue
                    centered = raw.get("centered", {})
                    centered = {name: _finite(centered[name]) for name in COMPONENTS if name in centered}
                    bench = tuple(name for name in selected if name not in lead)
                    if "bench_species" in raw and sorted(raw["bench_species"]) != sorted(bench):
                        raise ValueError("bench disagrees with selected minus leads")
                    seen.add(identity)
                    rows.append(dict(source=str(path.resolve()), line=line_number,
                        battle=identity[1], own_species=tuple(sorted(own)),
                        opponent_species=tuple(sorted(opponent)), selected_species=selected,
                        lead_species=lead, bench_species=bench, won=terminal > 0,
                        score=score, centered=centered,
                        coefficients=raw.get("reward_coefficients", {})))
                    counts["completed_decisive_battles"] += 1
                    if abs(score) > LIMIT + 1e-9:
                        counts["score_outside_expected_limit"] += 1
                except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                    counts["invalid_lines"] += 1
    return rows, dict(counts)


def _rate(rows):
    n = len(rows)
    wins = sum(bool(row["won"]) for row in rows)
    if not n:
        return dict(games=0, wins=0, win_rate=None, wilson_95=None)
    value, z = wins / n, 1.959963984540054
    denominator = 1. + z*z/n
    center = (value + z*z/(2*n)) / denominator
    radius = z * math.sqrt(value*(1.-value)/n + z*z/(4*n*n)) / denominator
    return dict(games=n, wins=wins, win_rate=value,
                wilson_95=[max(0., center-radius), min(1., center+radius)])


def _bins(rows, bins):
    low, high = min(row["score"] for row in rows), max(row["score"] for row in rows)
    grouped = defaultdict(list)
    for row in rows:
        index = 0 if high == low else min(bins-1, int((row["score"]-low)/(high-low)*bins))
        grouped[index].append(row)
    return [dict(index=index, score_min=min(row["score"] for row in values),
                 score_max=max(row["score"] for row in values),
                 mean_centered_score=float(np.mean([row["score"] for row in values])), **_rate(values))
            for index, values in sorted(grouped.items())]


def _roles(rows):
    result = {}
    for role in ("lead", "bench"):
        groups = defaultdict(list)
        for row in rows:
            for name in set(row[role + "_species"]):
                groups[name].append(row)
        result[role] = [dict(species=name, **_rate(values)) for name, values in sorted(groups.items())]
    pairs = defaultdict(list)
    for row in rows:
        pairs[tuple(sorted(row["lead_species"]))].append(row)
    result["lead_pairs"] = [dict(species=list(names), **_rate(values)) for names, values in sorted(pairs.items())]
    return result


def _component_associations(groups, min_group):
    """Remove each source/matchup mean before assessing score associations."""
    associations = {}
    for component in COMPONENTS:
        xx = xy = yy = 0.
        n = informative_groups = 0
        for values in groups:
            paired = [row for row in values if component in row["centered"]]
            if len(paired) < min_group:
                continue
            x = np.asarray([row["centered"][component] for row in paired], dtype=float)
            y = np.asarray([row["won"] for row in paired], dtype=float)
            x, y = x-x.mean(), y-y.mean()
            if float(x @ x) <= 1e-15:
                continue
            xx += float(x @ x)
            xy += float(x @ y)
            yy += float(y @ y)
            n += len(paired)
            informative_groups += 1
        associations[component] = dict(games=n, informative_matchups=informative_groups,
            within_matchup_correlation=xy / math.sqrt(xx*yy) if xx > 0 and yy > 0 else None,
            association_slope=xy/xx if xx > 0 else None,
            sufficient_for_review=n >= 100 and informative_groups > 0)
    return associations


def coefficient_review(associations, coefficients=None):
    current = dict(DEFAULT_COEFFICIENTS if coefficients is None else coefficients)
    if set(current) != set(COMPONENTS):
        raise ValueError("coefficient names must match the four selection components")
    current = {name: _finite(current[name]) for name in COMPONENTS}
    if any(value < 0 for value in current.values()) or sum(current.values()) > LIMIT + 1e-12:
        raise ValueError("coefficients must be nonnegative and sum to at most 0.050")
    proposed = dict(current)
    reasons = {}
    for name, row in associations.items():
        correlation = row["within_matchup_correlation"]
        if row["sufficient_for_review"] and correlation is not None and abs(correlation) >= .05:
            proposed[name] *= 1.1 if correlation > 0 else .9
            reasons[name] = "positive_association" if correlation > 0 else "negative_association"
        else:
            reasons[name] = "insufficient_variation_or_evidence"
    total = sum(proposed.values())
    if total > LIMIT:
        # Project the excess back into the budget without breaching any
        # coefficient's +/-10% review bound (including negative suggestions).
        room = {name: max(0., value - .9*current[name]) for name, value in proposed.items()}
        available = sum(room.values())
        proposed = {name: value - (total-LIMIT)*room[name]/available
                    for name, value in proposed.items()} if available > 0 else dict(current)
    return dict(current=current, review_candidate=proposed, reasons=reasons,
        maximum_relative_change=.1, total_budget=LIMIT,
        out_of_sample_validated=False, apply_automatically=False,
        note="Observational associations only. Freeze the policy and compare on independent matchup-balanced held-out battles before manually applying any candidate.")


def analyze_selection_logs(paths, *, bins=5, min_group=20, top_losses=20, suggest_coefficients=False):
    if not isinstance(bins, int) or bins < 1 or bins > 20:
        raise ValueError("bins must be an integer from 1 to 20")
    if not isinstance(min_group, int) or min_group < 1:
        raise ValueError("min_group must be a positive integer")
    if not isinstance(top_losses, int) or top_losses < 0:
        raise ValueError("top_losses must be a nonnegative integer")
    rows, counts = read_selection_logs(paths)
    grouped = defaultdict(list)
    for row in rows:
        # Keep runs separate as well as team matchups: policy changes between
        # files must not masquerade as a selection-score effect.
        grouped[(row["source"], row["own_species"], row["opponent_species"])].append(row)
    matchups = []
    for (source, own, opponent), values in sorted(grouped.items()):
        matchups.append(dict(source=source, own_species=list(own), opponent_species=list(opponent),
            **_rate(values), informative_score_variation=len({row["score"] for row in values}) > 1,
            small_sample=len(values) < min_group, score_bins=_bins(values, bins),
            role_outcomes=_roles(values)))
    high_losses = sorted((row for row in rows if not row["won"] and row["score"] > 0),
                         key=lambda row: row["score"], reverse=True)[:top_losses]
    high_losses = [{name: row[name] for name in ("source", "line", "battle", "own_species",
                   "opponent_species", "lead_species", "bench_species", "score", "centered")} for row in high_losses]
    associations = _component_associations(list(grouped.values()), min_group)
    result = dict(schema="selection_score_audit_v1", counts=counts,
        overall=_rate(rows), matchups=matchups, component_associations=associations,
        high_centered_score_losses=high_losses,
        limits=["Selection scores are heuristics, not predicted win probabilities.",
                "Bins and role outcomes are conditioned on source and matchup; the selection policy and battle policy still confound the association.",
                "Held-out validation is required before changing reward coefficients.",
                "Wilson intervals are descriptive and do not account for shared policies, training drift or correlated battles.",
                "Unchosen selections have no observed outcomes; this is not a counterfactual evaluation.",
                "Legacy logs group by species only; different sets with identical species cannot be distinguished."])
    if suggest_coefficients:
        configurations = set()
        unrecorded = 0
        for row in rows:
            values = row.get("coefficients", {})
            try:
                if set(values) != set(COMPONENTS):
                    raise ValueError("unrecorded coefficients")
                ordered = tuple(_finite(values[name]) for name in COMPONENTS)
                if any(value < 0 for value in ordered) or sum(ordered) > LIMIT + 1e-12:
                    raise ValueError("invalid coefficients")
                configurations.add(ordered)
            except (TypeError, ValueError, KeyError):
                unrecorded += 1
        result["coefficient_records_missing_or_invalid"] = unrecorded
        if len(configurations) > 1:
            # A mixed-run audit has no single current coefficient vector.
            # Keep the report reviewable without silently choosing one to apply.
            result["coefficient_review"] = dict(apply_automatically=False,
                out_of_sample_validated=False, review_candidate=None,
                note="Multiple logged coefficient configurations: audit one configuration at a time before creating an explicit override.",
                current_configurations=[dict(zip(COMPONENTS, values)) for values in sorted(configurations)])
        else:
            current = dict(zip(COMPONENTS, next(iter(configurations)))) if configurations else None
            result["coefficient_review"] = coefficient_review(associations, current)
            result["coefficient_review"]["basis"] = ("actual logged coefficients" if configurations
                                                       else "legacy default assumption; coefficients absent from log")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", help="one or more completed .selection.jsonl logs")
    parser.add_argument("--output", help="write full JSON audit here")
    parser.add_argument("--bins", type=int, default=5)
    parser.add_argument("--min-group", type=int, default=20)
    parser.add_argument("--top-losses", type=int, default=20)
    parser.add_argument("--suggest-coefficients", action="store_true",
                        help="include bounded review candidates; never applies them")
    args = parser.parse_args(argv)
    try:
        result = analyze_selection_logs(args.logs, bins=args.bins, min_group=args.min_group,
            top_losses=args.top_losses, suggest_coefficients=args.suggest_coefficients)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n", encoding="utf-8")
        print(json.dumps(dict(output=str(path), counts=result["counts"], overall=result["overall"]), ensure_ascii=False))
    else:
        print(text)
    return result


if __name__ == "__main__":
    main()
