"""Small public-protocol facts used at the next action decision.

No team files, requests, hidden opponent sets or future outcomes are read.
Protect odds describe Gen 9's consecutive-use stall check, not every possible
reason the move could fail. Identity survives position changes; every new
switch-in resets first-action and protection history.
"""
from collections import OrderedDict, deque
import re


def _id(value):
    return re.sub(r"[^a-z0-9]", "", str(value or "").lower())


def _effect(value):
    text = str(value or "")
    return _id(text.split(":", 1)[-1])


_STALL = frozenset(("protect", "detect", "endure", "kingsshield",
                    "spikyshield", "banefulbunker", "obstruct", "silktrap",
                    "burningbulwark", "maxguard"))
# Wide/Quick Guard do not roll the stall check themselves in Gen 9, but
# successful use raises the counter for a later Protect/Detect/Endure.
_STALL_COUNTER = _STALL | frozenset(("wideguard", "quickguard"))
_REDIRECT = frozenset(("followme", "ragepowder", "spotlight"))
_IMMUNITY_SIDE_CONDITIONS = frozenset(("safeguard", "mist", "wideguard",
                                       "quickguard", "craftyshield", "matblock"))
_CONTEXT = frozenset(("detailschange", "-formechange", "-terastallize",
                      "-ability", "-endability", "-item", "-enditem",
                      "-fieldstart", "-fieldend", "-sidestart", "-sideend",
                      "-start", "-end", "-transform"))


# Public third-party auras can alter another participant's immunity.
_GLOBAL_ABILITIES = frozenset(("neutralizinggas", "queenlymajesty", "armortail",
                              "dazzling", "cloudnine", "airlock",
                              "primordialsea", "desolateland", "deltastream"))


class DecisionMemory:
    """Bounded, battle-local context and exact observed move outcomes."""

    def __init__(self):
        self.turn = 0
        self.board_revision = 0
        self._slots = {}
        self._actors = {}
        self._move = None
        self._recent = deque(maxlen=24)
        self._immune = OrderedDict()
        self._redirect = {}
        self._temporary_context = set()
        self._ended = False

    def _context_changed(self, actors=(), *, target_side=None,
                         global_immunity=False):
        """Refresh caches separately from scoped immunity dependencies.

        A public-board revision alone does not invalidate an exact outcome.
        Participants, global context and the target side can invalidate it.
        """
        self.board_revision += 1
        if global_immunity:
            self._immune.clear()
            return
        affected = {actor for actor in actors if actor is not None}
        for key in list(self._immune):
            actor, _move, target = key
            if (actor in affected or target in affected
                    or (target_side and target.startswith(target_side + ":"))):
                self._immune.pop(key, None)

    def _global_ability(self, actor):
        return self._actors.get(actor, {}).get("ability") in _GLOBAL_ABILITIES

    def _expire_single_turn_context(self):
        if self._redirect or self._temporary_context:
            self._context_changed(actor for actor, _effect_id
                                  in self._temporary_context)
        self._redirect.clear()
        self._temporary_context.clear()

    def _ident(self, ident):
        text = str(ident or "")
        match = re.match(r"^(p[12])([a-d])?:\s*(.*)$", text)
        if match:
            role, position, name = match.groups()
            key = role + ":" + _id(name)
            if key in self._actors:
                return key
            if position and role + position in self._slots:
                current = self._slots[role + position]
                data = self._actors[current]
                if not name or _id(name) in (data["nickname"], data["species"]):
                    return current
            return None
        if text in self._actors:
            return text
        if text[:3] in self._slots and text == text[:3]:
            return self._slots[text]
        return None

    def _resolve(self, battle, value, default_role=None):
        if isinstance(value, str):
            direct = self._ident(value)
            if direct:
                return direct
            label = _id(value)
        else:
            # Object identity disambiguates allied targets and same-species
            # opponents without consulting hidden team metadata.
            own_role = getattr(battle, "player_role", None)
            for role, attr in ((own_role, "active_pokemon"),
                               ("p2" if own_role == "p1" else "p1",
                                "opponent_active_pokemon")):
                for i, member in enumerate(getattr(battle, attr, ()) or ()):
                    if member is value and role in ("p1", "p2"):
                        return self._slots.get(role + chr(ord("a") + i))
            label = _id(getattr(value, "species", ""))
        matches = [key for key in set(self._slots.values())
                   if (default_role is None or key.startswith(default_role + ":"))
                   and label in (self._actors[key]["species"],
                                 self._actors[key]["nickname"])]
        return matches[0] if len(matches) == 1 else None

    def _switch(self, msg):
        ident = str(msg[2])
        if len(ident) < 3 or ident[:2] not in ("p1", "p2"):
            return
        slot, role = ident[:3], ident[:2]
        nickname = _id(ident.split(":", 1)[-1])
        species = _id(msg[3].split(",")[0]) if len(msg) > 3 else nickname
        key = role + ":" + nickname
        current = self._slots.get(slot)
        if current == key:
            old = self._actors.get(key, {})
            # Re-delivered switch messages do not create another entry.
            if old.get("species") == species:
                return
        self._context_changed((current, key),
                              global_immunity=self._global_ability(current))
        if current:
            if self._redirect.get(role) == current:
                self._redirect.pop(role, None)
            self._temporary_context = {row for row in self._temporary_context
                                       if row[0] != current}
        # Species Clause bounds identities naturally; cap old public identities
        # as a further guard against malformed/very long protocol streams.
        if key not in self._actors and len(self._actors) >= 32:
            inactive = next((k for k in self._actors if k not in self._slots.values()), None)
            if inactive:
                self._actors.pop(inactive, None)
        self._actors[key] = dict(nickname=nickname, species=species,
                                 eligible_turn=self.turn + 1,
                                 protect_streak=0, last_guard_turn=None)
        self._slots[slot] = key

    def _row(self, result, *, actor=None, move=None, target=None, reason=""):
        row = dict(actor=actor, move=move, target=target, result=result,
                   reason=str(reason), turn=self.turn,
                   board_revision=self.board_revision)
        # Identical public result delivery is not a new observation.
        if not self._recent or row != self._recent[-1]:
            self._recent.append(row)
        return row

    def _outcome(self, msg, result):
        if self._move is None:
            return
        actor, move, original_target = self._move
        target = self._ident(msg[2]) if len(msg) > 2 else original_target
        if result == "miss" and len(msg) > 3:
            target = self._ident(msg[3]) or original_target
        elif result == "fail" and target == actor and original_target is not None:
            target = original_target
        target = target or original_target
        reason = "|".join(msg[3:]) if len(msg) > 3 else ""
        row = self._row(result, actor=actor, move=move,
                        target=target, reason=reason)
        if result == "immune" and actor and move and target:
            key = (actor, move, target)
            self._immune[key] = row
            self._immune.move_to_end(key)
            while len(self._immune) > 96:
                self._immune.popitem(last=False)
        elif result in ("damage", "heal", "status", "boost") and target:
            self._immune.pop((actor, move, target), None)
        if result == "fail" and move in _STALL_COUNTER and actor in self._actors:
            self._actors[actor]["protect_streak"] = 0
            self._actors[actor]["last_guard_turn"] = None

    def record(self, split_messages):
        if self._ended:
            return
        for raw in split_messages:
            if not isinstance(raw, (tuple, list)) or len(raw) < 2:
                continue
            msg = list(raw)
            event = msg[1]
            if event == "turn" and len(msg) > 2:
                try:
                    new_turn = int(msg[2])
                except (ValueError, TypeError):
                    continue
                if new_turn < self.turn:
                    continue
                if new_turn > self.turn:
                    self._expire_single_turn_context()
                    self._move = None
                    for data in self._actors.values():
                        last = data["last_guard_turn"]
                        if last is not None and last < new_turn - 1:
                            data["protect_streak"] = 0
                            data["last_guard_turn"] = None
                self.turn = new_turn
                continue
            if event in ("switch", "drag") and len(msg) > 2:
                self._switch(msg)
                self._move = None
                continue
            if event == "faint" and len(msg) > 2:
                key = self._ident(msg[2])
                slot = str(msg[2])[:3]
                if key and self._slots.get(slot) == key:
                    self._slots.pop(slot, None)
                    if self._redirect.get(slot[:2]) == key:
                        self._redirect.pop(slot[:2], None)
                    self._context_changed((key,),
                                          global_immunity=self._global_ability(key))
                    self._temporary_context = {row for row in self._temporary_context
                                               if row[0] != key}
                continue
            if event == "swap" and len(msg) > 3:
                slot = str(msg[2])[:3]
                try:
                    other = slot[:2] + chr(ord("a") + int(msg[3]))
                except (ValueError, TypeError):
                    continue
                if slot in self._slots and other in self._slots:
                    self._slots[slot], self._slots[other] = self._slots[other], self._slots[slot]
                    self._context_changed()
                continue
            if event == "replace" and len(msg) > 3:
                key = self._ident(msg[2])
                if key:
                    self._actors[key]["species"] = _id(msg[3].split(",")[0])
                self._context_changed((key,))
                continue
            if event in _CONTEXT:
                key = self._ident(msg[2]) if len(msg) > 2 else None
                effect = _effect(msg[3]) if len(msg) > 3 else ""
                if event in ("-fieldstart", "-fieldend"):
                    self._context_changed(global_immunity=True)
                elif event in ("-sidestart", "-sideend"):
                    role = str(msg[2])[:2] if len(msg) > 2 else None
                    affected_side = role if role in ("p1", "p2") and effect in _IMMUNITY_SIDE_CONDITIONS else None
                    self._context_changed(target_side=affected_side)
                elif event in ("-start", "-end") and effect in _REDIRECT:
                    self._context_changed()
                    if event == "-end" and key and self._redirect.get(key[:2]) == key:
                        self._redirect.pop(key[:2], None)
                else:
                    global_change = self._global_ability(key)
                    if event in ("-ability", "-endability") and key:
                        global_change = global_change or effect in _GLOBAL_ABILITIES
                        self._actors[key]["ability"] = effect if event == "-ability" else None
                    self._context_changed((key,), global_immunity=global_change)
                    if event == "-end" and key:
                        self._temporary_context.discard((key, effect))
                if event in ("detailschange", "-formechange") and len(msg) > 3:
                    key = self._ident(msg[2])
                    if key:
                        self._actors[key]["species"] = _id(msg[3].split(",")[0])
                if event == "-fieldend":
                    self._row("field_end", move=self._move[1] if self._move else None,
                              reason=msg[2] if len(msg) > 2 else "")
                continue
            if event == "-weather":
                if "[upkeep]" not in msg:
                    self._context_changed(global_immunity=True)
                continue
            if event == "move" and len(msg) > 3:
                actor = self._ident(msg[2])
                move = _id(msg[3])
                target = self._ident(msg[4]) if len(msg) > 4 else None
                self._move = (actor, move, target)
                if actor in self._actors and move not in _STALL_COUNTER:
                    self._actors[actor]["protect_streak"] = 0
                    self._actors[actor]["last_guard_turn"] = None
                continue
            if event == "cant" and len(msg) > 2:
                actor = self._ident(msg[2])
                if actor in self._actors:
                    self._actors[actor]["protect_streak"] = 0
                    self._actors[actor]["last_guard_turn"] = None
                self._row("cant", actor=actor,
                          move=_id(msg[4]) if len(msg) > 4 else None,
                          reason=msg[3] if len(msg) > 3 else "")
                self._move = None
                continue
            if event == "-singleturn" and len(msg) > 3:
                actor = self._ident(msg[2])
                effect = _effect(msg[3])
                if actor in self._actors:
                    data = self._actors[actor]
                    guard_move = self._move[1] if self._move and self._move[0] == actor else None
                    if effect in _STALL_COUNTER and guard_move in _STALL_COUNTER:
                        if data["last_guard_turn"] != self.turn:
                            data["protect_streak"] = min(99, data["protect_streak"] + 1)
                            data["last_guard_turn"] = self.turn
                    if effect == "roost":
                        self._temporary_context.add((actor, effect))
                        self._context_changed((actor,))
                    if effect in _REDIRECT:
                        if self._redirect.get(actor[:2]) != actor:
                            self._context_changed()
                        self._redirect[actor[:2]] = actor
                        self._row("redirection", actor=actor, move=effect,
                                  target=actor, reason=effect)
                continue
            if event == "-activate" and len(msg) > 3:
                effect = _effect(msg[3])
                if str(msg[3]).startswith(("ability:", "item:")):
                    actor = self._ident(msg[2])
                    # Activation reveals an existing source; it does not by
                    # itself replace a participant's ability or held item.
                    global_change = (effect in _GLOBAL_ABILITIES
                                     and self._actors.get(actor, {}).get("ability") != effect)
                    if actor and str(msg[3]).startswith("ability:"):
                        self._actors[actor]["ability"] = effect
                    self._context_changed(global_immunity=global_change)
                if effect in ("lightningrod", "stormdrain") or effect in _REDIRECT:
                    actor = self._ident(msg[2])
                    self._row("redirection", actor=actor,
                              move=self._move[1] if self._move else None,
                              target=actor, reason=msg[3])
                continue
            if event in ("-status", "-curestatus") and len(msg) > 2:
                self._context_changed((self._ident(msg[2]),))
            elif event == "-cureteam" and len(msg) > 2:
                role = str(msg[2])[:2]
                self._context_changed(key for key in self._actors
                                      if key.startswith(role + ":"))
            elif event in ("-boost", "-unboost", "-setboost", "-clearboost",
                           "-clearallboost", "-clearpositiveboost",
                           "-clearnegativeboost", "-invertboost", "-copyboost",
                           "-swapboost"):
                self._context_changed()
            outcomes = {"-immune": "immune", "-fail": "fail", "-miss": "miss",
                        "-damage": "damage", "-heal": "heal",
                        "-status": "status", "-boost": "boost"}
            if event in outcomes:
                self._outcome(msg, outcomes[event])
            elif event == "upkeep":
                self._move = None
                self._expire_single_turn_context()
            elif event in ("win", "tie"):
                self._ended = True
                self._move = None
                break

    def facts(self, battle):
        turn = int(getattr(battle, "turn", self.turn) or 0)
        role = getattr(battle, "player_role", None)
        stale = turn < self.turn
        slots = []
        active = list(getattr(battle, "active_pokemon", ()) or ())
        for i in range(2):
            actor = None if stale or role not in ("p1", "p2") else self._slots.get(role + chr(ord("a") + i))
            if i < len(active) and active[i] is None:
                actor = None
            data = self._actors.get(actor, {})
            eligible = data.get("eligible_turn")
            last_guard = data.get("last_guard_turn")
            streak = data.get("protect_streak", 0) if last_guard in (turn, turn - 1) else 0
            slots.append(dict(actor=actor,
                fake_out_eligible=(eligible == turn) if eligible is not None and turn > 0 else None,
                protect_streak=int(streak),
                protect_success_probability=(1. / (3 ** min(streak, 6))) if actor else None))
        return dict(turn=turn, board_revision=None if stale else self.board_revision,
                    slots=slots,
                    recent_results=[] if stale else [dict(row) for row in self._recent if row["turn"] <= turn],
                    redirection={side: None if stale else self._redirect.get(side)
                                 for side in ("p1", "p2")})

    def repeats(self, battle, actor, move, target):
        turn = int(getattr(battle, "turn", self.turn) or 0)
        if turn < self.turn:
            return False
        own_role = getattr(battle, "player_role", None)
        actor_id = self._resolve(battle, actor, own_role)
        target_id = self._resolve(battle, target)
        move_id = _id(getattr(move, "id", move))
        row = self._immune.get((actor_id, move_id, target_id))
        return bool(row and row["turn"] <= turn
                    and actor_id in self._slots.values()
                    and target_id in self._slots.values())
