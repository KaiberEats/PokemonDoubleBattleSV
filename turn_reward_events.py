"""Public-protocol, turn-boundary reward accounting with non-renewable budgets.

This module never changes terminal rewards.  HP values are fractions of each
Pokemon's maximum HP; only events a player can observe are used.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import math
import re
from typing import Any

from turn_reward_effects import EFFECT_REWARD_CONFIG


REWARD_CONFIG = {
    "enemy_damage_per_max_hp": 0.04,
    "own_damage_per_max_hp": -0.02,
    "ally_damage_per_max_hp": -0.12,
    "enemy_faint_once": 0.08,
    "own_faint_once": -0.08,
    "own_heal_per_max_hp": 0.02,
    "avoidable_failure_once_per_move": -0.01,
    "enemy_protect_block_once_per_move": -0.003,
    "turn_limit": 0.20,
    "positive_battle_budget": 0.50,
    "negative_battle_budget": 0.50,
    "enemy_damage_frontier_max_hp_per_pokemon": 1.0,
    "own_heal_max_hp_per_pokemon": 1.0,
    "effects": EFFECT_REWARD_CONFIG,
}

_PROTECT = {
    "protect", "detect", "spikyshield", "banefulbunker", "silktrap",
    "burningbulwark", "kingsshield", "obstruct", "wideguard", "quickguard",
    "matblock", "maxguard",
}
_BENEFICIAL_TRIGGERS = {
    "justified", "rattled", "stamina", "watercompaction", "steamengine",
    "angerpoint", "weakarmor", "berserk", "thermalexchange", "windpower",
    "electromorphosis", "weaknesspolicy",
}
_ACTION_END_EVENTS = {
    "upkeep", "cant", "switch", "drag", "replace", "swap", "-weather",
    "-fieldend", "-sideend",
}
_SINGLE_TARGET_CACHE: dict[str, bool] = {}


def _id(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _key(ident: str) -> str | None:
    """Slots change on switch; side and nickname identify the same Pokemon."""
    match = re.match(r"^(p[12])(?:[a-z])?:\s*(.+)$", str(ident))
    if match:
        return f"{match.group(1)}:{match.group(2).strip()}"
    return None


def _side(ident: str | None) -> str | None:
    return ident[:2] if ident and ident[:2] in ("p1", "p2") else None


def _slot(ident: str) -> str | None:
    match = re.match(r"^(p[12][a-z]):", str(ident))
    return match.group(1) if match else None


def _hp_fraction(condition: str) -> float | None:
    token = str(condition).strip().split(" ", 1)[0]
    try:
        if "/" in token:
            value, total = token.split("/", 1)
            if float(total) <= 0:
                return None
            fraction = float(value) / float(total)
        elif token.endswith("%"):
            fraction = float(token[:-1]) / 100.0
        elif token == "0":
            fraction = 0.0
        else:
            return None
    except (ValueError, ZeroDivisionError):
        return None
    return max(0.0, min(1.0, fraction)) if math.isfinite(fraction) else None


def _marker(message: list[str], prefix: str) -> str | None:
    return next((p[len(prefix):].strip() for p in message[3:]
                 if isinstance(p, str) and p.startswith(prefix)), None)


def _single_target(move: str) -> bool:
    if move not in _SINGLE_TARGET_CACHE:
        try:
            from poke_env.data import GenData
            target = GenData.from_gen(9).moves.get(move, {}).get("target")
            _SINGLE_TARGET_CACHE[move] = target in {"normal", "adjacentFoe", "any"}
        except (ImportError, AttributeError, KeyError):
            # No speculative failure penalty when move metadata is unavailable.
            _SINGLE_TARGET_CACHE[move] = False
    return _SINGLE_TARGET_CACHE[move]


@dataclass
class _Health:
    hp: float
    frontier: float
    heal_debt: float = 0.0
    heal_credited: float = 0.0


@dataclass
class _AllyHit:
    amount: float
    triggers: set[str] = field(default_factory=set)
    positive_boost: bool = False


@dataclass
class _Move:
    actor: str
    actor_slot: str | None
    move: str
    target: str | None
    target_slot: str | None
    enemy_success: bool = False
    unavoidable: bool = False
    failures: set[str] = field(default_factory=set)
    protect_block: bool = False
    ally_damage: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    ally_hits: dict[str, list[_AllyHit]] = field(default_factory=lambda: defaultdict(list))


class TurnRewardLedger:
    """Consume split Showdown messages, emitting each completed turn only once.

    record accepts both ['', event, ...] and [event, ...] messages.  It retains
    action context between calls, including forced-replacement request batches.
    Positive and negative budgets are spent independently and never replenished.
    """

    def __init__(self, role: str, effect_tracker: Any = None):
        if role not in {"p1", "p2"}:
            raise ValueError("role must be 'p1' or 'p2'")
        self.role = role
        self.other = "p2" if role == "p1" else "p1"
        if effect_tracker is None:
            from turn_reward_effects import TurnEffectTracker
            effect_tracker = TurnEffectTracker(role)
        self.effects = effect_tracker
        self.turn = 0
        self.positive_spent = 0.0
        self.negative_spent = 0.0
        self._health: dict[str, _Health] = {}
        self._faint_paid: set[str] = set()
        self._status_sources: dict[tuple[str, str], str] = {}
        self._known_abilities: dict[str, str] = {}
        self._move: _Move | None = None
        self._parts: dict[str, float] = defaultdict(float)
        self._positive_parts: dict[str, float] = defaultdict(float)
        self._negative_parts: dict[str, float] = defaultdict(float)
        self._counts: dict[str, int] = defaultdict(int)
        self._switched_slots: set[str] = set()
        self._switched_mons: set[str] = set()
        self._completed: list[dict] = []
        self._finished_turns: set[int] = set()
        self._terminal = False

    def _add(self, name: str, value: float, count: int = 1) -> None:
        if math.isfinite(value) and value:
            self._parts[name] += float(value)
            if value > 0:
                self._positive_parts[name] += float(value)
            else:
                self._negative_parts[name] += float(value)
            self._counts[name] += count

    def _baseline(self, ident: str, condition: str) -> None:
        key, hp = _key(ident), _hp_fraction(condition)
        if key is None or hp is None:
            return
        existing = self._health.get(key)
        if existing is None:
            self._health[key] = _Health(hp=hp, frontier=hp)
        else:
            # Switch/replace lines are observations, not damage or heal actions.
            existing.heal_debt = max(0.0, existing.heal_debt - max(0.0, hp - existing.hp))
            existing.hp = hp
            existing.frontier = min(existing.frontier, hp)

    def _finish_move(self) -> None:
        move, self._move = self._move, None
        if move is None or _side(move.actor) != self.role:
            return
        for target, hits in move.ally_hits.items():
            health = self._health.get(target)
            alive = health is not None and health.hp > 0
            for hit in hits:
                if hit.positive_boost and alive:
                    self._counts["beneficial_ally_hit_exempted"] += 1
                else:
                    self._add("damage_ally", REWARD_CONFIG["ally_damage_per_max_hp"] * hit.amount)
        if not move.enemy_success and not move.unavoidable:
            if move.protect_block:
                self._add("protect_blocked", REWARD_CONFIG["enemy_protect_block_once_per_move"])
            elif move.failures:
                self._add("avoidable_failure", REWARD_CONFIG["avoidable_failure_once_per_move"])

    def _damage_source(self, msg: list[str], key: str) -> tuple[str | None, str]:
        """Return a confirmed source side and attribution category."""
        from_text = _marker(msg, "[from]")
        of_ident = _marker(msg, "[of]")
        of_side = _side(_key(of_ident or ""))
        if from_text:
            kind = _id(from_text)
            if kind in {"psn", "tox", "brn", "poison", "burn"}:
                status = "psn" if kind in {"psn", "tox", "poison"} else "brn"
                return self._status_sources.get((key, status)), "status"
            if from_text.lower().startswith("move:") and of_side:
                move_id = _id(from_text.split(":", 1)[-1])
                delayed_attack = move_id in {"futuresight", "doomdesire"}
                return of_side, "move" if delayed_attack else "status"
            # An explicitly identified opponent ability causes damage, but it is
            # not direct attacking damage that earns our outgoing HP reward.
            return of_side, "other"
        if self._move is not None:
            return _side(self._move.actor), "move"
        return None, "other"

    def _damage(self, msg: list[str]) -> None:
        if len(msg) < 4:
            return
        key, new_hp = _key(msg[2]), _hp_fraction(msg[3])
        if key is None or new_hp is None:
            return
        health = self._health.get(key)
        if health is None:
            self._health[key] = _Health(new_hp, new_hp)
            return
        lost = max(0.0, health.hp - new_hp)
        frontier_gain = max(0.0, health.frontier - new_hp)
        health.hp = new_hp
        health.frontier = min(health.frontier, new_hp)
        if lost <= 0:
            return
        source, cause = self._damage_source(msg, key)
        move = self._move
        direct = cause == "move"
        ally = (direct and source == self.role and _side(key) == self.role
                and move is not None and key != move.actor)
        if _side(key) == self.other:
            if source == self.role and cause in {"move", "status"}:
                self._add("damage_enemy", REWARD_CONFIG["enemy_damage_per_max_hp"] * frontier_gain)
            if direct and move is not None and source == self.role:
                move.enemy_success = True
        elif _side(key) == self.role:
            if ally:
                move.ally_damage[key] += lost
                move.ally_hits[key].append(_AllyHit(lost))
            else:
                self._add("damage_own", REWARD_CONFIG["own_damage_per_max_hp"] * lost)
            if source == self.other:
                health.heal_debt = min(1.0, health.heal_debt + lost)

    def _heal(self, msg: list[str]) -> None:
        if len(msg) < 4:
            return
        key, new_hp = _key(msg[2]), _hp_fraction(msg[3])
        if key is None or new_hp is None:
            return
        health = self._health.get(key)
        if health is None:
            self._health[key] = _Health(new_hp, new_hp)
            return
        amount = max(0.0, new_hp - health.hp)
        health.hp = new_hp
        # Enemy healing never restores the damage frontier.
        health.frontier = min(health.frontier, new_hp)
        if _side(key) != self.role or amount <= 0:
            return
        restored = min(amount, health.heal_debt)
        health.heal_debt = max(0.0, health.heal_debt - amount)
        # Healing done by the opponent cannot count as our successful healing.
        own_source = self._move is None or _side(self._move.actor) == self.role
        from_text = _marker(msg, "[from]") or ""
        if from_text.lower().startswith(("item:", "ability:")):
            own_source = _side(_key(_marker(msg, "[of]") or msg[2])) == self.role
        if own_source:
            credited = min(restored, max(0.0, 1.0 - health.heal_credited))
            health.heal_credited += credited
            self._add("heal_own", REWARD_CONFIG["own_heal_per_max_hp"] * credited)

    def _status(self, msg: list[str]) -> None:
        if len(msg) < 4:
            return
        key, status = _key(msg[2]), _id(msg[3])
        if key is None or status not in {"psn", "tox", "brn"}:
            return
        status = "psn" if status == "tox" else status
        of_side = _side(_key(_marker(msg, "[of]") or ""))
        source = of_side
        if source is None and not _marker(msg, "[from]") and self._move is not None:
            source = _side(self._move.actor)
        if source:
            self._status_sources[(key, status)] = source

    def _effect_success(self, msg: list[str]) -> None:
        move = self._move
        if move is None or len(msg) < 3:
            return
        key = _key(msg[2])
        event = msg[1]
        if key is not None and _side(key) == self.other and _side(move.actor) == self.role:
            if event in {"-status", "-unboost", "-start", "-setboost", "-clearboost"}:
                move.enemy_success = True
        if key is not None and key in move.ally_damage:
            trigger = _id(msg[3]) if len(msg) > 3 else ""
            from_text = _marker(msg, "[from]") or ""
            from_id = _id(from_text.split(":", 1)[-1])
            named = trigger.split("ability", 1)[-1] if trigger.startswith("ability") else trigger
            hit = move.ally_hits[key][-1]
            if event in {"-activate", "-ability", "-enditem"}:
                if named in _BENEFICIAL_TRIGGERS:
                    hit.triggers.add(named)
                if from_id in _BENEFICIAL_TRIGGERS:
                    hit.triggers.add(from_id)
            if event == "-boost" and len(msg) > 4:
                try:
                    increase = float(msg[4])
                except (ValueError, TypeError):
                    increase = 0.0
                if increase > 0 and (from_id in _BENEFICIAL_TRIGGERS or hit.triggers):
                    hit.positive_boost = True

    def _failure(self, msg: list[str]) -> None:
        move = self._move
        if move is None or _side(move.actor) != self.role or len(msg) < 3:
            return
        key, event = _key(msg[2]), msg[1]
        if key is None:
            return
        # Explicit residual causes (e.g. poison immunity after Toxic Spikes) do
        # not belong to a preceding action's target selection.
        from_text = _marker(msg, "[from]")
        if event == "-activate":
            effect = _id(msg[3].split(":", 1)[-1]) if len(msg) > 3 else ""
            if effect in _PROTECT and _side(key) == self.other:
                move.protect_block = True
            return
        if from_text:
            # A previously revealed immunity ability is knowable at selection;
            # first revelations and residual weather/status immunities are not.
            ability = _id(from_text.split(":", 1)[-1])
            if (event != "-immune" or not from_text.lower().startswith("ability:")
                    or self._known_abilities.get(key) != ability):
                return
        if event == "-immune":
            if (key != move.target or _side(key) != self.other or not _single_target(move.move)
                    or move.target_slot in self._switched_slots or key in self._switched_mons):
                return
            move.failures.add(event)
        elif event == "-fail":
            # Targetless/cancelled actions are not represented by a failed
            # target.  Only the action user or declared target can qualify.
            if key in {move.actor, move.target} and move.move not in _PROTECT:
                move.failures.add(event)

    def _observe_ability(self, msg: list[str]) -> None:
        if len(msg) < 3:
            return
        key = _key(msg[2])
        if msg[1] == "-ability" and key and len(msg) > 3:
            self._known_abilities[key] = _id(msg[3])
        elif msg[1] == "-endability" and key:
            self._known_abilities.pop(key, None)
        from_text = _marker(msg, "[from]") or ""
        if from_text.lower().startswith("ability:"):
            owner = _key(_marker(msg, "[of]") or msg[2])
            if owner:
                self._known_abilities[owner] = _id(from_text.split(":", 1)[-1])

    def record(self, messages: list[list[str]]) -> None:
        if self._terminal:
            return
        for original in messages:
            if not original:
                continue
            msg = list(original)
            if msg[0] != "":
                # Room-header messages are not battle protocol events.
                if str(msg[0]).startswith(">"):
                    continue
                msg.insert(0, "")
            if len(msg) < 2:
                continue
            event = msg[1]
            if event == "turn" and len(msg) > 2:
                try:
                    next_turn = int(msg[2])
                except (TypeError, ValueError):
                    continue
                if next_turn > self.turn:
                    self._complete_turn()
                    self.turn = next_turn
                    self._switched_slots.clear()
                    self._switched_mons.clear()
            self.effects.record(msg, self.turn)
            if event == "move":
                self._finish_move()
                if len(msg) > 3 and _key(msg[2]):
                    self._move = _Move(
                        actor=_key(msg[2]), actor_slot=_slot(msg[2]), move=_id(msg[3]),
                        target=_key(msg[4]) if len(msg) > 4 else None,
                        target_slot=_slot(msg[4]) if len(msg) > 4 else None,
                    )
            elif event in _ACTION_END_EVENTS:
                self._finish_move()
                if event in {"switch", "drag", "replace"} and len(msg) > 4:
                    slot, key = _slot(msg[2]), _key(msg[2])
                    if self.turn > 0:
                        if slot:
                            self._switched_slots.add(slot)
                        if key:
                            self._switched_mons.add(key)
                    self._baseline(msg[2], msg[4])
            elif event == "-damage":
                self._damage(msg)
            elif event == "-heal":
                self._heal(msg)
            elif event == "-sethp":
                # Pain Split and similar redistribution can be deliberate HP
                # loops: synchronize without rewarding damage or restoration.
                for index in range(2, len(msg) - 1, 2):
                    if _key(msg[index]):
                        self._baseline(msg[index], msg[index + 1])
            elif event == "faint" and len(msg) > 2:
                key = _key(msg[2])
                if key and key not in self._faint_paid:
                    self._faint_paid.add(key)
                    health = self._health.get(key)
                    if health:
                        health.hp = health.frontier = 0.0
                    if _side(key) == self.role:
                        self._add("ko_own", REWARD_CONFIG["own_faint_once"])
                    else:
                        self._add("ko_enemy", REWARD_CONFIG["enemy_faint_once"])
            elif event in {"-miss", "-notarget"} and self._move is not None:
                self._move.unavoidable = True
            elif event == "-status":
                self._status(msg)
            elif event == "-curestatus" and len(msg) > 3:
                key = _key(msg[2])
                if key:
                    status = "psn" if _id(msg[3]) == "tox" else _id(msg[3])
                    self._status_sources.pop((key, status), None)
            if event in {"-immune", "-fail", "-activate"}:
                self._failure(msg)
            self._effect_success(msg)
            self._observe_ability(msg)
            if event in {"win", "tie"}:
                self._complete_turn()
                self._terminal = True
                break

    def _complete_turn(self) -> None:
        self._finish_move()
        if self.turn <= 0 or self.turn in self._finished_turns:
            return
        self._finished_turns.add(self.turn)
        extra = self.effects.finish_turn(self.turn)
        if extra:
            for name, value in extra.items():
                if isinstance(value, (float, int)):
                    self._add(str(name), float(value))
        raw_parts = dict(self._parts)
        raw_positive = sum(self._positive_parts.values())
        raw_negative = -sum(self._negative_parts.values())
        positive = min(raw_positive, max(0.0, REWARD_CONFIG["positive_battle_budget"] - self.positive_spent))
        negative = min(raw_negative, max(0.0, REWARD_CONFIG["negative_battle_budget"] - self.negative_spent))
        limit = REWARD_CONFIG["turn_limit"]
        if positive - negative > limit:
            positive = negative + limit
        elif negative - positive > limit:
            negative = positive + limit
        self.positive_spent += positive
        self.negative_spent += negative
        positive_scale = positive / raw_positive if raw_positive else 0.0
        negative_scale = negative / raw_negative if raw_negative else 0.0
        paid_parts = {
            name: self._positive_parts.get(name, 0.0) * positive_scale
                  + self._negative_parts.get(name, 0.0) * negative_scale
            for name in raw_parts
        }
        self._completed.append({
            "turn": self.turn,
            "raw_parts": raw_parts,
            "raw_total": sum(raw_parts.values()),
            "raw_positive": raw_positive,
            "raw_negative": raw_negative,
            "raw_positive_parts": dict(self._positive_parts),
            "raw_negative_parts": dict(self._negative_parts),
            "paid_parts": paid_parts,
            "reward": positive - negative,
            "positive_spent": self.positive_spent,
            "negative_spent": self.negative_spent,
            "capped": positive + 1e-12 < raw_positive or negative + 1e-12 < raw_negative,
            "counts": dict(self._counts),
        })
        self._parts.clear()
        self._positive_parts.clear()
        self._negative_parts.clear()
        self._counts.clear()

    def flush(self, final: bool = False) -> list[dict]:
        if final and not self._terminal:
            self._complete_turn()
            self._terminal = True
        records, self._completed = self._completed, []
        return records
