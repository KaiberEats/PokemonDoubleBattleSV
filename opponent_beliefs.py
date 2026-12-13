"""Conservative, public-only opponent hypotheses with bounded incremental history.

Weights are soft comparisons between neutral 0/252 EV reference scenarios,
not a posterior over exact legal sets. Unknown item/ability/modifiers disable
stat evidence; no observation can eliminate a hypothesis or reveal hidden EVs.
"""
from collections import OrderedDict, deque
import math
import re

from poke_env.environment import Move
from battle_predictions import (actual_own_profile, damage_profiles, move_priority,
                                predict_speed, speed_profiles)
from tactical_observation import _forecast_mon, _get, species_id, public_teams, load_move_usage
from poke_env.data import to_id_str

_HISTORY = OrderedDict()
_MAX_HISTORY = 32
_CONTEXT = {"switch", "drag", "faint", "replace", "swap", "detailschange",
            "-formechange", "-terastallize", "-transform", "-ability", "-endability",
            "-item", "-enditem", "-fieldstart", "-fieldend", "-sidestart", "-sideend",
            "-status", "-curestatus", "-start", "-end", "-boost", "-unboost",
            "-clearboost", "-setboost", "-activate"}
_ORDER_AMBIGUOUS = {"galewings", "unburden", "quickfeet", "slowstart", "protosynthesis",
                    "quarkdrive", "quickdraw", "stall", "myceliummight"}
_VARIABLE_DAMAGE = {"eruption", "waterspout", "dragonenergy", "flail", "reversal",
                    "electroball", "gyroball", "foulplay", "endeavor", "finalgambit"}


def _id(value):
    return to_id_str(str(_get(value, "name", value) or ""))


def _identity(text):
    found = re.match(r"^(p[12])([a-d])?:\s*(.*)$", str(text or ""))
    return found[1] + ":" + _id(found[3]) if found else ""


def _fraction(text):
    raw = str(text).split()[0] if str(text).strip() else ""
    if raw == "0":
        return 0.
    if "/" in raw:
        try:
            a, b = raw.split("/")
            return max(0., min(1., float(a) / float(b)))
        except (ValueError, ZeroDivisionError):
            pass
    return None


class _History:
    def __init__(self, flow):
        self.flow, self.index, self.turn, self.epoch = flow, 0, 0, 0
        self.slots, self.hp, self.moves, self.items, self.abilities = {}, {}, {}, {}, {}
        self.orders, self.damages = deque(maxlen=64), deque(maxlen=64)
        self.current = None

    def _member(self, text):
        entry = self.slots.get(str(text)[:3])
        if entry and entry[0] == _identity(text):
            return (str(text)[:2], entry[1])
        return None

    def _flush(self):
        current = self.current
        if current and current.get("damage_count") == 1 and not current.get("excluded"):
            self.damages.append(dict(current))
        self.current = None

    def update(self, cutoff):
        events = getattr(self.flow, "events", ()) or ()
        while self.index < len(events):
            event_turn, msg = events[self.index]
            if event_turn > cutoff:
                break
            self.index += 1
            if not isinstance(msg, (list, tuple)) or len(msg) < 2 or msg[1] == "request":
                continue
            self.turn = max(self.turn, int(event_turn))
            event = msg[1]
            if event == "turn":
                self._flush()
                continue
            if event in _CONTEXT or (event == "-weather" and "[upkeep]" not in msg):
                self.epoch += 1
            if event in ("switch", "drag", "replace") and len(msg) > 3:
                self._flush()
                key = _identity(msg[2])
                self.slots[str(msg[2])[:3]] = (key, _id(msg[3].split(",")[0]))
                if len(msg) > 4:
                    self.hp[key] = _fraction(msg[4])
            elif event == "move" and len(msg) > 3:
                self._flush()
                actor = self._member(msg[2])
                move = _id(msg[3])
                if actor:
                    self.moves.setdefault(actor, set()).add(move)
                    order = dict(actor=actor, move=move, turn=event_turn, epoch=self.epoch)
                    self.orders.append(order)
                    self.current = dict(order, target=self._member(msg[4]) if len(msg) > 4 else None,
                                        observed=0., damage_count=0,
                                        excluded=any(x.startswith(("[spread]", "[miss]", "[still]")) for x in msg))
            elif event in ("-item", "-enditem", "-ability", "-endability") and len(msg) > 3:
                member = self._member(msg[2])
                if member:
                    store = self.items if "item" in event else self.abilities
                    store[member] = _id(msg[3]) if event in ("-item", "-ability") else ""
            elif event == "-activate" and len(msg) > 3:
                member = self._member(msg[2])
                if member and str(msg[3]).startswith("ability:"):
                    self.abilities[member] = _id(str(msg[3]).split(":", 1)[1])
                if self.current:
                    self.current["excluded"] = True
            elif event in ("-damage", "-heal") and len(msg) > 3:
                key = _identity(msg[2]); previous = self.hp.get(key)
                now = _fraction(msg[3]); self.hp[key] = now
                if self.current and event == "-damage":
                    current = self.current
                    if (current.get("target") == self._member(msg[2])
                            and previous is not None and now is not None and previous > now
                            and not any(x.startswith("[from]") for x in msg[4:])):
                        current["observed"] += previous - now
                        current["damage_count"] += 1
                        current["censored_ko"] = now == 0.
                    else:
                        current["excluded"] = True
            elif event in ("-crit", "-miss", "-immune", "-fail", "-hitcount", "-prepare"):
                if self.current:
                    self.current["excluded"] = True
            elif event in ("upkeep", "cant", "win", "tie"):
                self._flush()
        # No full transcript rescan: each visible public event is consumed once.


def _history(flow, cutoff):
    if flow is None:
        return None
    key = id(flow); state = _HISTORY.get(key)
    if state is None or state.flow is not flow or state.turn > cutoff:
        state = _History(flow); _HISTORY[key] = state
    state.update(cutoff); _HISTORY.move_to_end(key)
    while len(_HISTORY) > _MAX_HISTORY:
        _HISTORY.popitem(last=False)
    return state


def _weights(scores):
    total = sum(scores)
    first = .5 if total <= 0 else max(.15, min(.85, scores[0] / total))
    return [float(first), float(1 - first)]


def _known_text(value):
    return bool(_id(value) not in ("", "none", "unknownitem"))


def _public_mon(mon, belief):
    result = _forecast_mon(mon)
    if result is not None:
        if belief.get("item_known"):
            result.item = belief["item"]
        if belief.get("ability_known"):
            result.ability = belief["ability"]
    return result


def describe_opponent_beliefs(battle, flow=None, own_sets=None):
    own, opposing = public_teams(battle)
    role = _get(battle, "player_role", "p1")
    other = "p2" if role == "p1" else "p1"
    turn = int(_get(battle, "turn", 0) or 0)
    ahead = bool(flow is not None and int(getattr(flow, "turn", 0)) > turn)
    cutoff = turn - 1 if ahead else turn
    state = _history(flow, cutoff)
    usage = load_move_usage().get("pokemon", {})
    rows = []
    by_species = {}
    for mon in opposing:
        species = species_id(mon); member = (other, species)
        revealed = set(_id(move) for move in (_get(mon, "moves", {}) or {}))
        if state:
            revealed |= state.moves.get(member, set())
        item = _id(_get(mon, "item", "")); ability = _id(_get(mon, "ability", ""))
        item_known, ability_known = _known_text(item), _known_text(ability)
        if state and member in state.items and not item_known:
            item, item_known = state.items[member], True
        if state and member in state.abilities and not ability_known:
            ability, ability_known = state.abilities[member], True
        candidates = [{"id": move, "revealed": True, "usage_weight": 1.} for move in sorted(revealed)]
        for entry in usage.get(species, {}).get("moves", ()) if len(revealed) < 4 else ():
            if entry["id"] not in revealed:
                candidates.append({"id": entry["id"], "revealed": False,
                                   "usage_weight": max(0., min(1., float(entry.get("usage_percent", 0)) / 100))})
        row = dict(species=species, moves=candidates[:10], known_moves=sorted(revealed),
                   moveset_complete=len(revealed)==4,
                   item=item, item_known=item_known, ability=ability, ability_known=ability_known,
                   speed_weights=[.5, .5], attack_weights=[.5, .5], defense_weights=[.5, .5],
                   speed_evidence=0, damage_evidence=0,
                   assumptions=["neutral_nature_31_iv_0_or_252_relevant_ev_soft_reference",
                                "historical_usage_is_not_next_move_probability"])
        rows.append(row); by_species[species] = row
    if state and not ahead:
        own_by_species = {species_id(mon): mon for mon in own}
        request_stats = {}
        for entry in ((_get(battle,"last_request",{}) or {}).get("side",{}) or {}).get("pokemon",()):
            request_stats[_id(entry.get("details","").split(",")[0])] = entry.get("stats",{})
        opposing_by_species = {species_id(mon): mon for mon in opposing}
        def member_mon(member):
            if member is None:
                return None
            member_role, species = member
            if member_role == role:
                mon = own_by_species.get(species)
                return actual_own_profile(mon, (own_sets or {}).get(species), stats=request_stats.get(species)) if mon is not None else None
            mon = opposing_by_species.get(species)
            return _public_mon(mon, by_species.get(species, {})) if mon is not None else None
        class EvidenceBoard:
            def __init__(self):
                self.active_pokemon = [member_mon((role, species_id(mon))) if mon is not None else None
                                      for mon in (_get(battle, "active_pokemon", ()) or ())]
                self.opponent_active_pokemon = [member_mon((other, species_id(mon))) if mon is not None else None
                                               for mon in (_get(battle, "opponent_active_pokemon", ()) or ())]
            def __getattr__(self, name):
                return _get(battle, name)
        evidence_board = EvidenceBoard()
        known_board_abilities = all(_known_text(_get(mon, "ability"))
                                    for mon in evidence_board.active_pokemon+evidence_board.opponent_active_pokemon
                                    if mon is not None and not _get(mon, "fainted", False))
        # Only a stable current public context can be compared to past order.
        # Missing modifiers disable this evidence rather than inventing EVs.
        orders = [x for x in state.orders if x["turn"] < turn and x["epoch"] == state.epoch]
        if known_board_abilities and not any(_id(x) == "trickroom" for x in (_get(battle, "fields", {}) or {})):
            for earlier, later in zip(orders, orders[1:]):
                if earlier["turn"] != later["turn"] or earlier["actor"][0] == later["actor"][0]:
                    continue
                foe = earlier if earlier["actor"][0] == other else later
                ally = later if earlier is foe else earlier
                row = by_species.get(foe["actor"][1]); enemy = member_mon(foe["actor"]); friend = member_mon(ally["actor"])
                if not row or not enemy or not friend or not friend.actual_known:
                    continue
                if not row["item_known"] or not row["ability_known"]:
                    continue
                if _id(enemy.ability) in _ORDER_AMBIGUOUS or _id(friend.ability) in _ORDER_AMBIGUOUS:
                    continue
                try:
                    fm, am = Move(foe["move"], gen=9), Move(ally["move"], gen=9)
                    if move_priority(evidence_board, enemy, fm, side="opponent") != move_priority(evidence_board, friend, am):
                        continue
                    own_speed = predict_speed(evidence_board, friend).value
                    references = speed_profiles(evidence_board, enemy, side="opponent")
                    if not all(x.supported for x in references):
                        continue
                    weights = row["speed_weights"]
                    foe_first = earlier is foe
                    scores = [weights[i] * (1.5 if (x.value >= own_speed if foe_first else x.value <= own_speed) else .75)
                              for i, x in enumerate(references)]
                    row["speed_weights"] = _weights(scores); row["speed_evidence"] += 1
                except (AttributeError, KeyError, TypeError, ValueError):
                    continue
        for evidence in list(state.damages)[-8:]:
            if (evidence["turn"] >= turn or evidence["epoch"] != state.epoch
                    or evidence["move"] in _VARIABLE_DAMAGE or evidence.get("censored_ko")):
                continue
            attacker, target = member_mon(evidence["actor"]), member_mon(evidence["target"])
            if not attacker or not target or evidence["actor"][0] == evidence["target"][0]:
                continue
            outgoing = evidence["actor"][0] == role
            foe_member = evidence["target"] if outgoing else evidence["actor"]
            row = by_species.get(foe_member[1])
            if not known_board_abilities or not row or not row["item_known"] or not row["ability_known"]:
                continue
            friend = attacker if outgoing else target
            if not friend.actual_known or not _known_text(friend.ability) or not _known_text(friend.item):
                continue
            try:
                move = Move(evidence["move"], gen=9)
                profiles = damage_profiles(evidence_board, attacker, target, move,
                                           attacker_side="own" if outgoing else "opponent",
                                           defender_side="opponent" if outgoing else "own")
                reference = [profiles[0], profiles[1 if outgoing else 2]]
                if not all(x.supported and x.damage_on_hit > 0 for x in reference):
                    continue
                # A KO is censored: its observed loss cannot identify full damage.
                if evidence["observed"] >= .99:
                    continue
                name = "defense_weights" if outgoing else "attack_weights"
                scores = []
                for weight, prediction in zip(row[name], reference):
                    fraction = prediction.fraction / max(prediction.accuracy, .001)
                    low, high = fraction * .85 / .925 - .03, fraction / .925 + .03
                    scores.append(weight * (1.3 if low <= evidence["observed"] <= high else .85))
                row[name] = _weights(scores); row["damage_evidence"] += 1
            except (AttributeError, KeyError, TypeError, ValueError, ZeroDivisionError):
                continue
    return {"opponent": rows, "visible_event_count": state.index if state else 0,
            "flow_ahead": ahead, "assumptions": ("soft_bounded_hypotheses_not_exact_hidden_stats",
                 "unsafe_or_unknown_modifiers_leave_equal_weights",
                 "crit_miss_spread_protect_multihit_and_changed_context_not_damage_evidence")}

