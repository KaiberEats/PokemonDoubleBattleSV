"""Conservative, bounded utility rewards from the public Showdown protocol.

No request, opponent set, or private stat is read. Own known moves and explicit
own IV/nature metadata can be configured; opponents use neutral 31-IV profiles.
Speed compares 0/252-EV species scenarios at equal move priority, using the same
estimator as the tactical observations. Unknown attack categories do not earn
screen/attack-stage credit. Weather/terrain cycling is not paid.
"""
from collections import defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace

from poke_env.data import GenData, to_id_str

from battle_predictions import predict_speed


PROTECTION = {"protect", "detect", "spikyshield", "banefulbunker", "silktrap",
              "burningbulwark", "kingsshield", "obstruct", "wideguard", "quickguard"}
WALLS = {"reflect", "lightscreen", "auroraveil"}
STATUS_REWARD = {"slp": .01, "frz": .01, "par": .008,
                 "brn": .005, "psn": .005, "tox": .007}
STATS = {"atk", "def", "spa", "spd", "spe", "accuracy", "evasion"}
EFFECT_REWARD_CONFIG = {
    "tailwind_first_use_max": .02,
    "trick_room_first_use_max": .02,
    "trick_room_harmful_cancel_max": .01,
    "wall_first_use": .01,
    "wall_battle_positive_budget": .02,
    "status_rates": dict(STATUS_REWARD),
    "status_individual_positive_budget": .02,
    "status_battle_positive_budget": .04,
    "stage_per_rank": .003,
    "stage_turn_positive_cap": .01,
    "stage_battle_positive_budget": .03,
    "protect_per_attack": .005,
    "protect_turn_positive_cap": .01,
    "protect_battle_positive_budget": .02,
    "speed_ev_profiles": [[0, 0], [252, 252], [0, 252], [252, 0]],
    "speed_priority_assumption": "equal_priority",
    "weather_terrain_reward": False,
}


def _id(value):
    return to_id_str(str(value or "").removeprefix("move: ").removeprefix("ability: "))


def _slot(value):
    value = str(value or "")
    return value[:3] if value[:2] in {"p1", "p2"} else ""


@dataclass
class _PublicMon:
    identity: str
    species: str
    base_stats: dict
    types: tuple
    level: int = 50
    ability: str = ""
    item: str = ""
    status: str = ""
    boosts: dict = field(default_factory=dict)
    effects: dict = field(default_factory=dict)
    moves: set = field(default_factory=set)
    fainted: bool = False
    nature: str = ""
    ivs: dict = field(default_factory=dict)


class TurnEffectTracker:
    """Public effect ledger for one player/battle; finish_turn is idempotent.

    Budget per battle: Tailwind .02, Trick Room .02, walls .02, status .04,
    stat stages .03, successful protection .02.  Stat stages also cap at .01
    per turn and use individual/stat lifetime high-water marks.  Status credit
    is once per individual/status and at most .02 per individual.  Recasting,
    curing/reapplying, switch resets and Protect loops cannot refill budgets.
    """

    def __init__(self, role):
        if role not in {"p1", "p2"}:
            raise ValueError("role must be p1 or p2")
        self.role = role
        self.other = "p2" if role == "p1" else "p1"
        self.mons = {}
        self.slots = {}
        self.side_conditions = {"p1": set(), "p2": set()}
        self.fields = set()
        self.weather = set()
        self.current_move = None
        self.move_serial = 0
        self.finished = set()
        self.pending = {}
        self.milestones = set()
        self.status_seen = set()
        self.status_by_mon = defaultdict(float)
        self.stat_best = defaultdict(int)
        self.paid = defaultdict(float)
        self._own_templates = {}

    def configure_own_team(self, team, own_sets=None):
        """Seed only our known move sets and optional own IV/nature metadata.

        Callers pass battle.team, never battle.opponent_team. No actual stat,
        EV, opponent moveset or private request field is inspected here.
        Templates are species-keyed and also cover future switches.
        """
        if team is None:
            return
        metadata = {_id(key): value for key, value in (own_sets or {}).items()}
        mons = team.values() if hasattr(team, "values") else team
        for mon in mons:
            species = _id(getattr(mon, "species", ""))
            if not species:
                continue
            moves = getattr(mon, "moves", {}) or {}
            known = {_id(move) for move in moves}
            template = self._own_templates.setdefault(species, {"moves": set(), "nature": "", "ivs": {}})
            template["moves"].update(known)
            if species in metadata:
                value = metadata[species]
                template["nature"] = _id(value.get("nature", ""))
                template["ivs"] = {str(stat): int(iv) for stat, iv in value.get("ivs", {}).items()}
        for mon in self.mons.values():
            self._apply_own_template(mon)

    def _apply_own_template(self, mon):
        if mon.identity[:2] != self.role:
            return
        template = self._own_templates.get(mon.species)
        if template is not None:
            mon.moves.update(template["moves"])
            mon.nature = template["nature"]
            mon.ivs = dict(template["ivs"])

    def _turn(self, turn):
        return self.pending.setdefault(int(turn), {
            "parts": defaultdict(float), "effects": {}, "stats": set(),
            "protected": set(), "statuses": []})

    def _mon(self, ident):
        return self.mons.get(self.slots.get(_slot(ident)))

    def _active(self, role):
        return [self.mons[key] for slot, key in sorted(self.slots.items())
                if slot.startswith(role) and not self.mons[key].fainted]

    def _board(self, *, tailwind=None, trick_room=None, boost_override=None):
        own = list(self._active(self.role))
        enemy = list(self._active(self.other))
        if boost_override is not None:
            identity, stat, value = boost_override
            def replace(mon):
                if mon.identity != identity:
                    return mon
                attrs = vars(mon).copy()
                attrs["boosts"] = dict(mon.boosts, **{stat: value})
                return SimpleNamespace(**attrs)
            own, enemy = [replace(m) for m in own], [replace(m) for m in enemy]
        conditions = {side: set(names) for side, names in self.side_conditions.items()}
        if tailwind is not None:
            conditions[self.role].discard("tailwind")
            if tailwind:
                conditions[self.role].add("tailwind")
        fields = set(self.fields)
        if trick_room is not None:
            fields.discard("trickroom")
            if trick_room:
                fields.add("trickroom")
        return SimpleNamespace(active_pokemon=own, opponent_active_pokemon=enemy,
                               side_conditions=dict.fromkeys(conditions[self.role], 1),
                               opponent_side_conditions=dict.fromkeys(conditions[self.other], 1),
                               weather=dict.fromkeys(self.weather, 1),
                               fields=dict.fromkeys(fields, 1))

    def _speed_advantage(self, **kwargs):
        board = self._board(**kwargs)
        result = []
        reverse = "trickroom" in board.fields
        for own in board.active_pokemon:
            for enemy in board.opponent_active_pokemon:
                if "spe" not in own.base_stats or "spe" not in enemy.base_stats:
                    continue
                for own_ev, enemy_ev in EFFECT_REWARD_CONFIG["speed_ev_profiles"]:
                    a = predict_speed(board, own, side="own", ev=own_ev)
                    b = predict_speed(board, enemy, side="opponent", ev=enemy_ev)
                    if not a.supported or not b.supported:
                        continue
                    if a.value == b.value:
                        result.append(.5)
                    else:
                        result.append(float((a.value < b.value) if reverse else (a.value > b.value)))
        return sum(result) / len(result) if result else None

    def _own_move(self):
        return self.current_move is not None and self.current_move[0][:2] == self.role

    def _source_is_move(self, args):
        return self._own_move() and not any(
            x.startswith("[from] ability:") or x.startswith("[from] item:") for x in args)

    def _register_effect(self, state, name, before, after, own):
        if name not in state["effects"]:
            state["effects"][name] = [before, after, own]
        else:
            state["effects"][name][1:] = [after, own]

    def record(self, msg, turn):
        """Accept either ['', event, ...] or compact [event, ...]."""
        if not msg:
            return
        values = list(msg[1:] if msg[0] == "" else msg)
        if not values:
            return
        event, args = values[0], values[1:]
        state = self._turn(turn)
        if event in {"turn", "upkeep", "win", "tie", "request"}:
            self.current_move = None
            return
        if event in {"switch", "drag", "replace"} and len(args) >= 2:
            slot = _slot(args[0])
            if not slot:
                return
            nickname = args[0].split(":", 1)[-1].strip()
            identity = slot[:2] + ":" + nickname
            details = args[1].split(",")
            species = _id(details[0])
            data = GenData.from_gen(9).pokedex.get(species, {})
            mon = self.mons.get(identity)
            if mon is None:
                mon = _PublicMon(identity, species, data.get("baseStats", {}), tuple(data.get("types", ())))
                self.mons[identity] = mon
            mon.species, mon.base_stats = species, data.get("baseStats", {})
            mon.types = tuple(data.get("types", ()))
            self._apply_own_template(mon)
            mon.level = next((int(v.strip()[1:]) for v in details[1:]
                              if v.strip().startswith("L") and v.strip()[1:].isdigit()), 50)
            mon.boosts.clear()
            mon.effects.clear()
            mon.fainted = False
            if len(args) > 2:
                mon.status = next((v for v in args[2].split() if v in STATUS_REWARD), "")
            self.slots[slot] = identity
            self.current_move = None
            return
        if event == "swap" and len(args) >= 2 and str(args[1]).isdigit():
            slot = _slot(args[0])
            other = slot[:2] + ("a" if args[1] == "0" else "b")
            a, b = self.slots.get(slot), self.slots.get(other)
            if a is not None and b is not None:
                self.slots[slot], self.slots[other] = b, a
            return
        if event == "move" and len(args) >= 2:
            self.move_serial += 1
            self.current_move = (_slot(args[0]), _id(args[1]), self.move_serial)
            mon = self._mon(args[0])
            if mon is not None:
                mon.moves.add(_id(args[1]))
            return
        if event in {"cant", "-fail"}:
            if args and self.current_move and _slot(args[0]) == self.current_move[0]:
                self.current_move = None
            return
        if event == "-weather" and args:
            name = _id(args[0])
            self.weather = set() if name == "none" else {name}
            return
        if event == "-clearallboost":
            for mon in self.mons.values():
                mon.boosts.clear()
            return
        if event in {"-fieldstart", "-fieldend"} and args:
            name = _id(args[0])
            before = name in self.fields
            after = event == "-fieldstart"
            if after:
                self.fields.add(name)
            else:
                self.fields.discard(name)
            if name == "trickroom":
                explicit = next((x[5:] for x in args if x.startswith("[of] ")), "")
                own = (self._source_is_move(args) and self.current_move[1] == "trickroom"
                       and (not explicit or explicit[:2] == self.role))
                self._register_effect(state, name, before, after, own)
            return
        if event in {"-sidestart", "-sideend"} and len(args) >= 2:
            side, name = args[0][:2], _id(args[1])
            if side not in self.side_conditions:
                return
            before = name in self.side_conditions[side]
            after = event == "-sidestart"
            if after:
                self.side_conditions[side].add(name)
            else:
                self.side_conditions[side].discard(name)
            if side == self.role and name in WALLS | {"tailwind"}:
                own = self._source_is_move(args) and self.current_move[1] == name
                self._register_effect(state, name, before, after, own)
            return
        if not args:
            return
        mon = self._mon(args[0])
        if mon is None:
            return
        if event in {"detailschange", "-formechange"} and len(args) > 1:
            species = _id(args[1].split(",")[0])
            data = GenData.from_gen(9).pokedex.get(species, {})
            mon.species, mon.base_stats = species, data.get("baseStats", {})
            mon.types = tuple(data.get("types", ()))
        elif event == "faint":
            mon.fainted = True
        elif event in {"-damage", "-heal"} and len(args) > 1:
            mon.fainted = "fnt" in args[1].split()
        elif event == "-ability" and len(args) > 1:
            mon.ability = _id(args[1])
        elif event == "-item" and len(args) > 1:
            mon.item = _id(args[1])
        elif event == "-enditem":
            mon.item = ""
        elif event == "-status" and len(args) > 1:
            mon.status = _id(args[1])
            if args[0][:2] == self.other and self._source_is_move(args):
                state["statuses"].append((mon.identity, mon.status))
        elif event == "-curestatus":
            mon.status = ""
        elif event in {"-start", "-end", "-singleturn"} and len(args) > 1:
            name = _id(args[1])
            if event != "-end":
                mon.effects[name] = 1
            else:
                mon.effects.pop(name, None)
        elif event in {"-boost", "-unboost", "-setboost"} and len(args) > 2:
            stat = _id(args[1])
            if stat not in STATS:
                return
            old = mon.boosts.get(stat, 0)
            try:
                amount = int(args[2])
            except ValueError:
                return
            value = amount if event == "-setboost" else old + (amount if event == "-boost" else -amount)
            mon.boosts[stat] = max(-6, min(6, value))
            direction = 1 if args[0][:2] == self.role else -1
            if self._source_is_move(args) and (mon.boosts[stat] - old) * direction > 0:
                state["stats"].add((mon.identity, stat, direction))
        elif event == "-clearboost":
            mon.boosts.clear()
        elif event in {"-restoreboost", "-clearnegativeboost"}:
            mon.boosts = {stat: max(0, value) for stat, value in mon.boosts.items()}
        elif event == "-clearpositiveboost":
            mon.boosts = {stat: min(0, value) for stat, value in mon.boosts.items()}
        elif event == "-activate" and len(args) > 1:
            name = _id(args[1])
            if name in {"protosynthesis", "quarkdrive"}:
                mon.ability = name
                stat = next((x[7:] for x in args if x.startswith("[stat] ")), "")
                if stat:
                    mon.effects[name + _id(stat)] = 1
            if name in PROTECTION and args[0][:2] == self.role and self.current_move:
                actor, move, serial = self.current_move
                data = GenData.from_gen(9).moves.get(move, {})
                if actor[:2] == self.other and data.get("category") in {"Physical", "Special"}:
                    state["protected"].add((serial, mon.identity))

    def _category(self, mons, category):
        moves = GenData.from_gen(9).moves
        return any(moves.get(move, {}).get("category") == category for mon in mons for move in mon.moves)

    def _stage_useful(self, mon, stat, direction, previous):
        ours, theirs = self._active(self.role), self._active(self.other)
        if mon.fainted or mon not in ours + theirs:
            return False
        if stat == "spe":
            now = self._speed_advantage()
            before = self._speed_advantage(boost_override=(mon.identity, stat, direction * previous))
            return now is not None and before is not None and now > before
        if stat in {"atk", "spa"}:
            return self._category([mon], "Physical" if stat == "atk" else "Special")
        if stat in {"def", "spd"}:
            targets = theirs if direction == 1 else ours
            return self._category(targets, "Physical" if stat == "def" else "Special")
        if stat in {"accuracy", "evasion"}:
            targets = [mon] if (stat == "accuracy") else (theirs if direction == 1 else ours)
            moves = GenData.from_gen(9).moves
            return any(moves.get(move, {}).get("category") in {"Physical", "Special"}
                       and moves.get(move, {}).get("accuracy") is not True
                       for target in targets for move in target.moves)
        return False

    def finish_turn(self, turn):
        turn = int(turn)
        if turn in self.finished:
            return {}
        self.finished.add(turn)
        state = self.pending.pop(turn, None)
        if state is None:
            return {}
        parts = state["parts"]
        for name, (before, after, own) in state["effects"].items():
            if not own or before == after:
                continue
            if name in {"tailwind", "trickroom"}:
                if name == "tailwind":
                    present = "tailwind" in self.side_conditions[self.role]
                    current = self._speed_advantage(tailwind=present)
                    alternative = self._speed_advantage(tailwind=not present)
                else:
                    present = "trickroom" in self.fields
                    current = self._speed_advantage(trick_room=present)
                    alternative = self._speed_advantage(trick_room=not present)
                if current is None or alternative is None:
                    continue
                gain = current - alternative
                if gain > 0 and name not in self.milestones:
                    # Reversing an unfavourable room can earn the same single
                    # milestone, never an extra activation/cancellation bonus.
                    cap = EFFECT_REWARD_CONFIG["trick_room_first_use_max" if name == "trickroom" else "tailwind_first_use_max"]
                    parts["trick_room" if name == "trickroom" else name] += cap * gain
                    self.milestones.add(name)
                elif name == "trickroom" and not present and gain < 0:
                    parts["trick_room"] += EFFECT_REWARD_CONFIG["trick_room_harmful_cancel_max"] * gain
            elif after and name in WALLS and name not in self.milestones:
                alive = self._active(self.other)
                conditions = self.side_conditions[self.role]
                physical = name in {"reflect", "auroraveil"} and "reflect" not in conditions - {name}
                special = name in {"lightscreen", "auroraveil"} and "lightscreen" not in conditions - {name}
                if name != "auroraveil" and "auroraveil" in conditions:
                    physical = special = False
                useful = (physical and self._category(alive, "Physical")) or (special and self._category(alive, "Special"))
                if useful:
                    value = min(EFFECT_REWARD_CONFIG["wall_first_use"], max(0., EFFECT_REWARD_CONFIG["wall_battle_positive_budget"] - self.paid["walls"]))
                    parts["walls"] += value
                    self.paid["walls"] += value
                    self.milestones.add(name)
        for identity, status in state["statuses"]:
            mon = self.mons[identity]
            key = (identity, status)
            if key in self.status_seen:
                continue
            self.status_seen.add(key)
            # No payment for cured/overwritten/fainted targets, self-inflicted
            # ability/item statuses, or recognizably beneficial statuses.
            if mon.fainted or mon.status != status:
                continue
            beneficial = ((status in {"psn", "tox"} and mon.ability in {"poisonheal", "toxicboost", "guts", "magicguard"})
                          or (status == "brn" and mon.ability in {"guts", "flareboost", "magicguard"})
                          or (status == "par" and mon.ability == "quickfeet"))
            if beneficial:
                continue
            value = min(EFFECT_REWARD_CONFIG["status_rates"].get(status, 0.),
                        max(0., EFFECT_REWARD_CONFIG["status_individual_positive_budget"] - self.status_by_mon[identity]),
                        max(0., EFFECT_REWARD_CONFIG["status_battle_positive_budget"] - self.paid["status"]))
            self.status_by_mon[identity] += value
            self.paid["status"] += value
            parts["status"] += value
        stage_turn = 0.
        for identity, stat, direction in sorted(state["stats"]):
            mon = self.mons[identity]
            key = (identity, stat, direction)
            current = max(0, mon.boosts.get(stat, 0) * direction)
            previous = self.stat_best[key]
            self.stat_best[key] = max(previous, current)
            if current > previous and self._stage_useful(mon, stat, direction, previous):
                stage_turn += EFFECT_REWARD_CONFIG["stage_per_rank"] * (current - previous)
        value = min(stage_turn, EFFECT_REWARD_CONFIG["stage_turn_positive_cap"],
                    max(0., EFFECT_REWARD_CONFIG["stage_battle_positive_budget"] - self.paid["stat_boost"]))
        self.paid["stat_boost"] += value
        parts["stat_boost"] += value
        value = min(EFFECT_REWARD_CONFIG["protect_per_attack"] * len(state["protected"]),
                    EFFECT_REWARD_CONFIG["protect_turn_positive_cap"],
                    max(0., EFFECT_REWARD_CONFIG["protect_battle_positive_budget"] - self.paid["protect"]))
        self.paid["protect"] += value
        parts["protect"] += value
        for mon in self.mons.values():
            for name in ("quash", "afteryou"):
                mon.effects.pop(name, None)
        return {key: float(value) for key, value in parts.items() if value}
