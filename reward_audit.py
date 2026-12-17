"""Audit turn rewards and their actual PPO rollout recipients, without a server.

Usage: python -B reward_audit.py models/strategy.rewards.jsonl
Old logs remain readable; missing audit data is reported as missing, never
interpreted as proof that every historical penalty was mapped correctly.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path


RANDOM_CLASSES = {"random_miss", "random_inability", "random_protect_failure",
                  "random_critical", "first_hidden_ability", "target_replaced_or_redirected",
                  "target_gone"}


def _declared_quality_outcome_waste(event):
    """Narrow opt-in outcome-cost declaration, never a random-failure waiver."""
    return (event.get("classification") == "executed_full_hp_heal_failure"
            and event.get("quality_policy") == "latest90_quality_v1"
            and event.get("outcome_waste") is True
            and event.get("known_avoidable_at_selection") is False
            and event.get("actual_outcome") == "heal_failed_full_hp"
            and event.get("actual_hp_at_execution") == 1.0
            and -.009 - 1e-12 <= event.get("raw", 0.) < 0.)


def analyze_records(records, *, details=False):
    report = dict(battles=0, completed_battles=0, turns=0, audited_turns=0,
                  own_moves=0, events=0, raw_penalty=0.0, ledger_paid_penalty=0.0,
                  applied_penalty=0.0, skipped_cap=0.0, unapplied_events=0,
                  missing_audit_turns=0, outcome_waste_events=0, paid_outcome_waste=0.,
                  issues=[], classes={}, budget_states={})
    battles, classes, states = set(), Counter(), {}
    events = []
    for row in records:
        if row.get("battle"):
            battles.add(row["battle"])
        if row.get("kind") == "battle_summary":
            report["completed_battles"] += 1
            continue
        if "turn" not in row:
            continue
        report["turns"] += 1
        if "failure_audit" not in row:
            report["missing_audit_turns"] += 1
            continue
        report["audited_turns"] += 1
        reserve = row.get("failure_reserve", 0.0)
        before = row.get("budget_state_before", {})
        total_exhausted = before.get("negative_spent", 0.0) >= .5 - 1e-12
        normal_exhausted = (before.get("normal_negative_spent", 0.0) >= .5 - reserve - 1e-12
                            if reserve else total_exhausted)
        failure_exhausted = (before.get("failure_negative_spent", 0.0) >= reserve - 1e-12
                            if reserve else total_exhausted)
        state_name = ("negative_budget_exhausted" if total_exhausted else
                      "failure_bucket_exhausted" if failure_exhausted else
                      "normal_bucket_exhausted" if normal_exhausted else "budgets_open")
        state = states.setdefault(state_name, dict(own_moves=0, avoidable_events=0,
            repeated_avoidable_events=0, raw_penalty=0.0, paid_penalty=0.0, skipped_cap=0.0))
        moves = row.get("counts", {}).get("own_moves", 0)
        report["own_moves"] += moves
        state["own_moves"] += moves
        if row.get("negative_spent", 0) > .5 + 1e-9:
            report["issues"].append(dict(battle=row.get("battle"), turn=row["turn"], issue="negative_budget_exceeded"))
        if row.get("applied") and "reward_before" in row:
            delta = row.get("reward_after", 0) - row["reward_before"]
            if not math.isclose(delta, row.get("reward", 0), abs_tol=1e-8):
                report["issues"].append(dict(battle=row.get("battle"), turn=row["turn"], issue="transition_delta_mismatch"))
        for event in row["failure_audit"]:
            item = dict(event, battle=row.get("battle"))
            events.append(item)
            report["events"] += 1
            classes[event["classification"]] += 1
            for key in ("raw_penalty", "ledger_paid_penalty", "skipped_cap"):
                report[key] += event[{"raw_penalty": "raw", "ledger_paid_penalty": "paid", "skipped_cap": "skipped_cap"}[key]]
            report["applied_penalty"] += event["paid"] if event.get("applied") else 0
            report["unapplied_events"] += not event.get("applied", False)
            state["avoidable_events"] += bool(event.get("avoidable"))
            state["repeated_avoidable_events"] += bool(event.get("avoidable") and event.get("repeated"))
            state["raw_penalty"] += event["raw"]
            state["paid_penalty"] += event["paid"]
            state["skipped_cap"] += event["skipped_cap"]
            if _declared_quality_outcome_waste(event):
                report["outcome_waste_events"] += 1
                report["paid_outcome_waste"] += event["paid"]
            issue = None
            recipient = event.get("recipient")
            if event.get("applied"):
                decision = row.get("decision") or {}
                if not recipient or recipient.get("decision_type") != "normal":
                    issue = "penalty_sent_to_non_normal_action"
                elif recipient.get("turn") != row["turn"]:
                    issue = "wrong_turn_recipient"
                elif decision and recipient.get("action_id") != decision.get("action_id"):
                    issue = "wrong_action_recipient"
            elif event["paid"]:
                issue = "paid_but_not_applied_to_rollout"
            if (event["classification"] in RANDOM_CLASSES and event["paid"]
                    and not (event["classification"] == "opponent_protection" and not reserve)):
                issue = "uncertain_outcome_was_penalized"
            if (reserve and not event.get("avoidable") and event["paid"]
                    and not _declared_quality_outcome_waste(event)):
                issue = "reserved_policy_penalized_unconfirmed_failure"
            if issue:
                report["issues"].append(dict(battle=row.get("battle"), turn=row["turn"], issue=issue,
                                            actor=event.get("actor"), move=event.get("move"),
                                            target=event.get("target")))
    report["battles"] = len(battles)
    report["classes"] = dict(classes)
    for state in states.values():
        for source, target in (("avoidable_events", "avoidable_events_per_100_moves"),
                               ("repeated_avoidable_events", "repeats_per_100_moves")):
            state[target] = state[source] / state["own_moves"] * 100 if state["own_moves"] else None
    report["budget_states"] = states
    report["issue_count"] = len(report["issues"])
    if details:
        report["event_details"] = events
    return report


def read_records(paths):
    for path in paths:
        source = Path(path)
        for number, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
            if line.strip():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{source}:{number}: invalid JSON: {exc.msg}") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{source}:{number}: expected a JSON object")
                yield row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", help="One or more .rewards.jsonl logs")
    parser.add_argument("--details", action="store_true", help="Include each action/target and actual rollout recipient")
    args = parser.parse_args(argv)
    report = analyze_records(read_records(args.logs), details=args.details)
    print(json.dumps(report, ensure_ascii=True, indent=2))
    return report


if __name__ == "__main__":
    main()
