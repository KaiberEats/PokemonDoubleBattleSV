"""Own actual-stat margins and conservative, common-unit switch comparisons.

These are public-board what-if estimates, not lookahead search or guarantees.
Old 0/252 observation envelopes remain separate. Switch utilities use summed
HP fractions, with an explicit .75 next-turn discount and small disclosed
status/boost proxies. Opponents' worst candidate attacks are not probabilities.
"""
from collections import OrderedDict
import numpy as np
from poke_env.environment import Move, PokemonType
from poke_env.data import GenData, to_id_str
from battle_predictions import (actual_own_profile, damage_profiles, speed_profiles,
                                prediction_scope, is_spread_move, _grounded)
from tactical_observation import (_forecast_mon, _get, species_id, public_teams)
from opponent_beliefs import describe_opponent_beliefs, _public_mon

STRATEGY_VERSION = "strategy_v1"
OUTGOING_SHAPE = (6, 4, 6, 2, 3)
INCOMING_SHAPE = (2, 10, 6, 2, 3)
SWITCH_SHAPE = (2, 7, 20)
STRATEGY_DIM = 1960
NEXT_TURN_DISCOUNT = .75
MARGIN_FEATURE_NAMES = ("expected_damage_fraction", "ko_or_survival_margin", "supported_actual_own")
SWITCH_FEATURE_NAMES = ("present", "legal", "stay", "forced", "pivot",
    "current_attack_net", "next_turn_counter_net", "current_incoming_worst",
    "entry_incoming_worst", "survival_margin", "entry_hazard_cost",
    "regenerator_gain", "natural_cure_value", "intimidate_gain",
    "weather_terrain_gain", "lost_boost_value", "lost_attack_opportunity",
    "utility_vs_stay", "uncertainty", "entry_hp_fraction")
BELIEF_FEATURE_NAMES = ("present", "revealed_moves_over_four", "item_known", "ability_known",
                       "speed_ev0_weight", "speed_ev252_weight", "attack_ev0_weight", "defense_ev0_weight")
SPEED_FEATURE_NAMES = ("actual_own_known", "speed_reference0_over1000", "speed_reference252_over1000", "uncertainty")
FEATURE_NAMES = tuple(
    [f"outgoing[{a},{m},{t},{e}].{name}" for a in range(6) for m in range(4)
     for t in range(6) for e in range(2) for name in MARGIN_FEATURE_NAMES]
    + [f"incoming[{a},{m},{t},{e}].{name}" for a in range(2) for m in range(10)
       for t in range(6) for e in range(2) for name in MARGIN_FEATURE_NAMES]
    + [f"switch[{s},{c}].{name}" for s in range(2) for c in range(7) for name in SWITCH_FEATURE_NAMES]
    + [f"belief[{i}].{name}" for i in range(6) for name in BELIEF_FEATURE_NAMES]
    + [f"speed[{i}].{name}" for i in range(12) for name in SPEED_FEATURE_NAMES])
assert len(FEATURE_NAMES) == STRATEGY_DIM
_CACHE = OrderedDict()
_PIVOTS = {"uturn", "voltswitch", "flipturn", "batonpass", "partingshot", "shedtail", "teleport", "chillyreception"}
_WEATHER_ENTRY = {"drizzle": "raindance", "drought": "sunnyday", "sandstream": "sandstorm", "snowwarning": "snow"}
_TERRAIN_ENTRY = {"psychicsurge": "psychicterrain", "grassysurge": "grassyterrain", "electricsurge": "electricterrain", "mistysurge": "mistyterrain"}


def _id(value):
    return to_id_str(str(_get(value, "name", value) or ""))


def _alive(mon):
    return mon is not None and not bool(_get(mon, "fainted", False))


def _fraction(mon):
    return max(0., min(1., float(_get(mon, "current_hp_fraction", 1.) or 0.))) if _alive(mon) else 0.


def _slots(battle, name):
    return (list(_get(battle, name, ()) or ()) + [None, None])[:2]


def _freeze(value):
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, (int, float, str, bool, type(None))):
        return value
    return _id(value)


def _stamp(mon):
    if mon is None:
        return None
    return (species_id(mon), _fraction(mon), _alive(mon), _id(_get(mon, "ability")),
            _id(_get(mon, "item")), _id(_get(mon, "status")),
            _freeze(_get(mon, "boosts", {})), _freeze(_get(mon, "effects", {})),
            tuple((_id(k), _get(v, "current_pp")) for k, v in (_get(mon, "moves", {}) or {}).items()),
            tuple(_id(x) for x in (_get(mon, "types", ()) or ())))


class _Board:
    def __init__(self, original, own_active, foe_active):
        self._original = original
        self.active_pokemon, self.opponent_active_pokemon = own_active, foe_active
        self.fields = dict(_get(original, "fields", {}) or {})
        self.weather = dict(_get(original, "weather", {}) or {})

    def __getattr__(self, name):
        return _get(self._original, name)


class _EntryMon:
    def __init__(self, source):
        self._source = source
        self.boosts, self.effects = {}, {}

    def __getattr__(self, name):
        return getattr(self._source, name)


def _move_list(mon):
    return [m for m in (_get(mon, "moves", {}) or {}).values()
            if _get(m, "current_pp", 1) is None or _get(m, "current_pp", 1) > 0][:4]


def _layers(battle, condition):
    for key, value in (_get(battle, "side_conditions", {}) or {}).items():
        if _id(key) == condition:
            try:
                return max(1, min(3, int(value)))
            except (TypeError, ValueError):
                return 1
    return 0


def _hazards(battle, mon):
    reasons = []
    if _id(_get(mon, "item")) == "heavydutyboots":
        return 0., reasons
    grounded = _grounded(mon, battle, True)
    cost = 0.
    if _id(_get(mon, "ability")) != "magicguard":
        if _layers(battle, "stealthrock"):
            types = tuple(x for x in (_get(mon, "types", ()) or ()) if x is not None)
            if types:
                cost += .125 * PokemonType.ROCK.damage_multiplier(*types, type_chart=GenData.from_gen(9).type_chart)
            else:
                reasons.append("entry_rock_type_unknown")
        if grounded and _layers(battle, "spikes"):
            cost += (0., 1/8, 1/6, 1/4)[_layers(battle, "spikes")]
    if grounded and _layers(battle, "toxicspikes"):
        reasons.append("toxic_spikes_status_and_future_ticks_not_valued")
    return min(1., cost), reasons


def _entry_board(board, entrant, slot):
    own = list(board.active_pokemon); own[slot] = _EntryMon(entrant)
    enemies = [_EntryMon(mon) if mon is not None else None for mon in board.opponent_active_pokemon]
    # Opposing active boosts persist; only a switching own entrant resets them.
    for source, copy in zip(board.opponent_active_pokemon, enemies):
        if copy is not None:
            copy.boosts = dict(_get(source, "boosts", {}) or {})
            copy.effects = dict(_get(source, "effects", {}) or {})
    result = _Board(board, own, enemies); notes = []
    ability = _id(_get(entrant, "ability"))
    if ability in _WEATHER_ENTRY:
        result.weather = {_WEATHER_ENTRY[ability]: 1}
    if ability in _TERRAIN_ENTRY:
        result.fields = {k: v for k, v in result.fields.items() if not _id(k).endswith("terrain")}
        result.fields[_TERRAIN_ENTRY[ability]] = 1
    if ability == "intimidate":
        for enemy in enemies:
            if not _alive(enemy):
                continue
            known = _id(_get(enemy, "ability"))
            if not known:
                notes.append("unknown_enemy_ability_intimidate_not_applied")
            elif known in {"defiant", "competitive", "contrary", "mirrorarmor", "guarddog"} or _id(_get(enemy, "item")) == "whiteherb":
                notes.append("intimidate_reaction_not_simulated")
            elif known not in {"clearbody", "whitesmoke", "fullmetalbody", "innerfocus", "owntempo", "oblivious", "scrappy"}:
                if _id(_get(enemy, "item")) == "clearamulet":
                    continue
                enemy.boosts["atk"] = max(-6, int(enemy.boosts.get("atk", 0)) - 1)
    if _layers(board, "stickyweb") and _grounded(entrant, result, True) and _id(_get(entrant, "item")) != "heavydutyboots":
        if ability not in {"clearbody", "whitesmoke", "fullmetalbody"} and _id(_get(entrant, "item")) != "clearamulet":
            if ability == "contrary":
                own[slot].boosts["spe"] = 1
            else:
                own[slot].boosts["spe"] = -1
    return result, own[slot], notes


def _request_stats(battle):
    result = {}
    for entry in ((_get(battle, "last_request", {}) or {}).get("side", {}) or {}).get("pokemon", ()):
        species = _id(entry.get("details", "").split(",")[0])
        if species:
            result[species] = entry.get("stats", {})
    return result


def _forced_kind(battle, flow, slot):
    forced = bool((_get(battle, "force_switch", ()) or (False, False))[slot]) if len(_get(battle, "force_switch", ()) or ()) > slot else False
    if not forced:
        return False, False
    own_role = _get(battle, "player_role", "p1"); turn = int(_get(battle, "turn", 0) or 0)
    actor_slot = own_role + chr(ord("a") + slot)
    # Only a current public request after a disclosed own pivot gets this flag.
    if _alive(_slots(battle, "active_pokemon")[slot]) and flow is not None and getattr(flow, "turn", turn) <= turn:
        for event_turn, message in reversed((getattr(flow, "events", ()) or ())[-32:]):
            if event_turn > turn or len(message) < 4:
                continue
            if message[1] == "move" and str(message[2])[:3] == actor_slot:
                return True, _id(message[3]) in _PIVOTS and event_turn == turn
    return True, False


@prediction_scope
def describe_strategy(battle, own_sets=None, flow=None):
    own, opposing = public_teams(battle)
    own, opposing = own[:6], opposing[:6]
    original_active = _slots(battle, "active_pokemon")
    opponent_active = _slots(battle, "opponent_active_pokemon")
    stamp = (int(_get(battle, "turn", 0) or 0), bool(_get(battle, "teampreview", False)),
             tuple(_stamp(mon) for mon in own + opposing),
             tuple((_freeze(_get(mon,"stats",{})),_get(mon,"max_hp"),_get(mon,"level")) for mon in own),
             _freeze(_request_stats(battle)),
             tuple(species_id(mon) for mon in original_active + opponent_active),
             _freeze(_get(battle, "fields", {})), _freeze(_get(battle, "weather", {})),
             _freeze(_get(battle, "side_conditions", {})), _freeze(_get(battle, "opponent_side_conditions", {})),
             _freeze(_get(battle, "force_switch", ())), _freeze(own_sets), id(_get(battle, "last_request")),
             id(flow), len(getattr(flow, "events", ()) or ()) if flow is not None else 0,
             tuple(tuple(species_id(mon) for mon in row or ()) for row in (_get(battle, "available_switches", ()) or ())))
    cached = _CACHE.get(id(battle))
    if cached and cached[0] is battle and cached[1] == stamp:
        _CACHE.move_to_end(id(battle)); return dict(cached[2])
    beliefs = describe_opponent_beliefs(battle, flow=flow, own_sets=own_sets)
    by_belief = {r["species"]: r for r in beliefs["opponent"]}
    requested_stats = _request_stats(battle)
    actual = [actual_own_profile(mon, (own_sets or {}).get(species_id(mon)), stats=requested_stats.get(species_id(mon))) for mon in own]
    public = [_public_mon(mon, by_belief.get(species_id(mon), {})) for mon in opposing]
    own_index = {species_id(mon): i for i, mon in enumerate(own)}
    foe_index = {species_id(mon): i for i, mon in enumerate(opposing)}
    active_actual = [actual[own_index[species_id(mon)]] if mon is not None and species_id(mon) in own_index else None for mon in original_active]
    active_public = [public[foe_index[species_id(mon)]] if mon is not None and species_id(mon) in foe_index else None for mon in opponent_active]
    board = _Board(battle, active_actual, active_public)
    outgoing = np.zeros(OUTGOING_SHAPE, dtype=np.float32)
    incoming = np.zeros(INCOMING_SHAPE, dtype=np.float32)
    switches = np.zeros(SWITCH_SHAPE, dtype=np.float32)
    belief_features = np.zeros((6, 8), dtype=np.float32)
    speeds = np.zeros((12, 4), dtype=np.float32)
    outgoing_records, incoming_records, switch_records = [], [], []
    assumptions = ["common_two_step_fixed_board_horizon_immediate_plus_0.75_next_turn",
                   "future_counter_zero_if_entry_forecast_hp_nonpositive_not_ko_probability",
                   "enemy_ko_removal_and_future_choices_not_simulated_in_two_step_horizon",
                   "own_actual_profiles_are_additional_old_0_252_profiles_unchanged",
                   "expected_damage_is_not_guaranteed_ko_probability",
                   "incoming_sums_each_enemy_worst_candidate_assuming_focus_fire",
                   "historical_top10_candidates_are_hypotheses_not_actual_unrevealed_moves",
                   "next_turn_discount_0.75_status_cure_proxy_0.10_boost_loss_proxy_0.02_per_positive_stage",
                   "future_opponent_switches_and_choices_not_simulated"]
    damage_cache = {}
    def own_moves(source, *, legal_now=False, slot=None):
        available = _slots(battle, "available_moves")
        if legal_now and slot is not None and available[slot] is not None:
            return list(available[slot])[:4]
        values = _move_list(source)
        if not values:
            for index, active_source in enumerate(original_active):
                if active_source is source:
                    return list(available[index] or ())[:4]
        return values
    def predictions(context, attacker, defender, move, *, attack_side="own", bench_a=False, bench_d=False):
        key = (id(context), id(attacker), id(defender), _id(move.id), attack_side, bench_a, bench_d)
        if key not in damage_cache:
            damage_cache[key] = damage_profiles(context, attacker, defender, move,
                attacker_side=attack_side, defender_side="opponent" if attack_side == "own" else "own",
                attacker_bench=bench_a, defender_bench=bench_d)
        return damage_cache[key]
    for i, (source, mon) in enumerate(zip(own, actual)):
        active = any(source is x or species_id(source) == species_id(x) for x in original_active if x is not None)
        if not _alive(mon):
            continue
        for m, move in enumerate(own_moves(source)):
            for t, target in enumerate(public):
                if not _alive(target):
                    continue
                values = predictions(board, mon, target, move, bench_a=not active)
                selected = (values[0], values[1])
                outgoing[i,m,t] = [[p.fraction, p.fraction-_fraction(target), float(p.supported and mon.actual_known)] for p in selected]
                outgoing_records.append(dict(own_index=i, move_index=m, move=_id(move.id), opponent_index=t,
                    damage_fraction=[p.fraction for p in selected], ko_margin=[p.fraction-_fraction(target) for p in selected],
                    actual_own_known=mon.actual_known, supported=[p.supported for p in selected], reasons=[p.reasons for p in selected]))
    threat_moves = []
    for enemy_slot, enemy in enumerate(active_public):
        candidates = by_belief.get(species_id(enemy), {}).get("moves", ()) if enemy is not None else ()
        moves = []
        for candidate in candidates[:10]:
            try:
                move = Move(candidate["id"], gen=9)
            except (KeyError, ValueError):
                continue
            moves.append((candidate, move))
        threat_moves.append(moves)
        if not _alive(enemy):
            continue
        for move_index, (candidate, move) in enumerate(moves):
            for t, target in enumerate(actual):
                if not _alive(target):
                    continue
                is_bench = not any(species_id(target) == species_id(x) for x in active_actual if x is not None)
                values = predictions(board, enemy, target, move, attack_side="opponent", bench_d=is_bench)
                selected = (values[0], values[2])
                incoming[enemy_slot,move_index,t] = [[p.fraction, _fraction(target)-p.fraction, float(p.supported and target.actual_known)] for p in selected]
                incoming_records.append(dict(enemy_slot=enemy_slot, move_index=move_index, move=move.id,
                    own_index=t, revealed=candidate["revealed"], historical_weight=candidate["usage_weight"],
                    damage_fraction=[p.fraction for p in selected], survival_margin=[_fraction(target)-p.fraction for p in selected],
                    actual_own_known=target.actual_known, supported=[p.supported for p in selected]))
    def incoming_worst(context, defender):
        total, uncertain = 0., not defender.actual_known
        for enemy_slot, enemy in enumerate(context.opponent_active_pokemon):
            if not _alive(enemy):
                continue
            row = by_belief.get(species_id(enemy), {})
            weights = row.get("attack_weights", (.5, .5))
            maximum = 0.
            for _candidate, move in threat_moves[enemy_slot]:
                values = predictions(context, enemy, defender, move, attack_side="opponent")
                maximum = max(maximum, sum(w*p.fraction for w,p in zip(weights, (values[0],values[2]))))
                uncertain = uncertain or not values[0].supported
            uncertain = uncertain or not row.get("ability_known") or not row.get("item_known") or not threat_moves[enemy_slot]
            total += maximum
        return total, bool(uncertain)
    def attack_best(context, attacker, source, slot, *, legal_now=False):
        best, uncertain = 0., not attacker.actual_known
        for move in own_moves(source, legal_now=legal_now, slot=slot):
            category = _id(_get(move, "category"))
            if category == "status":
                continue
            amounts = []
            for enemy in context.opponent_active_pokemon:
                if not _alive(enemy):
                    continue
                values = predictions(context, attacker, enemy, move)
                weights = by_belief.get(species_id(enemy), {}).get("defense_weights", (.5,.5))
                amounts.append(sum(w*p.fraction for w,p in zip(weights,(values[0],values[1]))))
                uncertain = uncertain or not values[0].supported
            if not amounts:
                continue
            if is_spread_move(context, attacker, move):
                net = sum(amounts)
                target_kind = _id(_get(move,"deduced_target",_get(move,"target","")))
                if target_kind in ("alladjacent","all"):
                    ally = context.active_pokemon[1-slot]
                    if _alive(ally):
                        values = damage_profiles(context, attacker, ally, move, attacker_side="own", defender_side="own")
                        net -= values[0].fraction
            else:
                net = max(amounts)
            best = max(best, net)
        return best, bool(uncertain)
    for slot in range(2):
        source = original_active[slot]; current = active_actual[slot]
        forced, pivot = _forced_kind(battle, flow, slot)
        current_net, current_uncertain = attack_best(board,current,source,slot,legal_now=True) if _alive(current) else (0.,True)
        current_incoming, incoming_uncertain = incoming_worst(board,current) if _alive(current) else (0.,True)
        current_hp = _fraction(current)
        stay_next_net, stay_next_incoming = 0., 0.
        if _alive(current) and current_hp > current_incoming:
            class StayHP:
                def __init__(self, source, hp):
                    self._source, self.current_hp_fraction = source, hp
                def __getattr__(self, name):
                    return getattr(self._source,name)
            projected = StayHP(current,current_hp-current_incoming)
            projected_active = list(board.active_pokemon); projected_active[slot] = projected
            projected_board = _Board(board,projected_active,board.opponent_active_pokemon)
            stay_next_net, _ = attack_best(projected_board,projected,source,slot,legal_now=True)
            stay_next_incoming, _ = incoming_worst(projected_board,projected)
            stay_next_incoming = min(stay_next_incoming,projected.current_hp_fraction)
        stay_value = (current_net-min(current_incoming,current_hp)
                      +NEXT_TURN_DISCOUNT*(stay_next_net-stay_next_incoming)) if not forced else 0.
        if _alive(current):
            switches[slot,0] = [1.,float(not forced),1.,float(forced),float(pivot),current_net,stay_next_net,current_incoming,
                current_incoming,_fraction(current)-current_incoming,0.,0.,0.,0.,0.,0.,0.,0.,float(current_uncertain or incoming_uncertain),_fraction(current)]
            switch_records.append(dict(slot=slot, candidate="stay", legal=not forced, utility=stay_value,
                                       current_attack_net=current_net, incoming_worst=current_incoming,
                                       next_turn_counter_net=stay_next_net,next_turn_incoming_worst=stay_next_incoming))
        available = (_get(battle,"available_switches",()) or ())
        available = available[slot] if slot < len(available) else ()
        legal_species = {species_id(mon) for mon in available or ()}
        for i,(candidate_source,candidate) in enumerate(zip(own,actual)):
            if not _alive(candidate) or species_id(candidate_source) not in legal_species:
                continue
            context, entrant, reasons = _entry_board(board,candidate,slot)
            hazard, hazard_reasons = _hazards(context,entrant); reasons.extend(hazard_reasons)
            hazard = min(hazard,_fraction(entrant))
            hp_after_hazard = max(0.,_fraction(entrant)-hazard)
            entrant.current_hp_fraction = hp_after_hazard
            after_incoming, uncertain_in = incoming_worst(context,entrant)
            before_entry_net, _ = attack_best(board,_EntryMon(candidate),candidate_source,slot)
            before_entry_in, _ = incoming_worst(board,_EntryMon(candidate))
            can_receive_now = not forced or _alive(current)
            entry_incoming = after_incoming if can_receive_now and hp_after_hazard > 0 else 0.
            survival = hp_after_hazard-entry_incoming
            future_net, future_incoming, uncertain_out = 0.,0.,False
            if survival > 0:
                future_entrant = _EntryMon(entrant)
                future_entrant.boosts = dict(entrant.boosts)
                future_entrant.effects = dict(entrant.effects)
                future_entrant.current_hp_fraction = survival
                future_active = list(context.active_pokemon); future_active[slot] = future_entrant
                future_context = _Board(context,future_active,context.opponent_active_pokemon)
                future_net, uncertain_out = attack_best(future_context,future_entrant,candidate_source,slot)
                future_incoming, _ = incoming_worst(future_context,future_entrant)
                future_incoming = min(future_incoming,survival)
            else:
                reasons.append("next_counter_suppressed_forecast_entry_ko")
            healing = min(1/3,1-_fraction(current)) if _alive(current) and _id(_get(current,"ability"))=="regenerator" else 0.
            cure = .1 if _alive(current) and _id(_get(current,"ability"))=="naturalcure" and _id(_get(current,"status")) not in ("","none") else 0.
            lost_boosts = .02*sum(max(0.,float(value)) for value in (_get(current,"boosts",{}) or {}).values()) if _alive(current) and not forced else 0.
            lost_boosts = min(.3,lost_boosts)
            ability = _id(_get(entrant,"ability"))
            intimidate_gain = max(0.,before_entry_in-after_incoming) if ability=="intimidate" else 0.
            field_gain = future_net-before_entry_net if ability in {*_WEATHER_ENTRY,*_TERRAIN_ENTRY} else 0.
            lost_attack = 0. if forced or pivot else current_net
            utility = (NEXT_TURN_DISCOUNT*(future_net-future_incoming)
                       -min(entry_incoming,hp_after_hazard)-hazard+healing+cure-lost_boosts)
            uncertain = bool(uncertain_in or uncertain_out or reasons or pivot)
            if pivot:
                reasons.append("pivot_remaining_enemy_actions_unknown_worst_full_incoming")
            switches[slot,i+1] = [1.,1.,0.,float(forced),float(pivot),current_net,future_net,current_incoming,
                entry_incoming,hp_after_hazard-entry_incoming,hazard,healing,cure,intimidate_gain,field_gain,
                lost_boosts,lost_attack,utility-stay_value,float(uncertain),hp_after_hazard]
            switch_records.append(dict(slot=slot,candidate=species_id(candidate_source),own_index=i,legal=True,
                forced=forced,pivot=pivot,current_attack_net=current_net,next_turn_counter_net=future_net,
                incoming_on_entry=entry_incoming,next_turn_incoming_worst=future_incoming,
                forecast_survival_after_entry=survival,utility=utility,utility_vs_stay=utility-stay_value,
                lost_attack_opportunity=lost_attack,entry_hazard_cost=hazard,regenerator_gain=healing,
                natural_cure_value=cure,intimidate_gain=intimidate_gain,weather_terrain_gain=field_gain,
                lost_boost_value=lost_boosts,reasons=reasons))
    for i,row in enumerate(beliefs["opponent"][:6]):
        belief_features[i] = [1.,len(row["known_moves"])/4,row["item_known"],row["ability_known"],
                             *row["speed_weights"],row["attack_weights"][0],row["defense_weights"][0]]
    for index,mon in enumerate(actual+public):
        if not _alive(mon):
            continue
        own_side = index < len(actual); position=index if own_side else 6+index-len(actual)
        side="own" if own_side else "opponent"
        values = speed_profiles(board,mon,side=side,bench=not any(species_id(mon)==species_id(x) for x in (active_actual if own_side else active_public) if x is not None))
        known = bool(_get(mon,"actual_known",False)) if own_side else False
        uncertain = not all(x.supported for x in values) or not known
        speeds[position] = [known,values[0].value/1000,values[1].value/1000,uncertain]
    flat = np.concatenate((outgoing.reshape(-1),incoming.reshape(-1),switches.reshape(-1),belief_features.reshape(-1),speeds.reshape(-1))).astype(np.float32)
    flat = np.clip(np.nan_to_num(flat,nan=0.,posinf=4.,neginf=-4.),-4.,4.)
    immutable = np.frombuffer(flat.tobytes(),dtype=np.float32)
    record = dict(features=immutable,feature_names=FEATURE_NAMES,outgoing_actual=outgoing_records,
                  incoming_actual=incoming_records,switches=switch_records,opponent_beliefs=beliefs,
                  own_species=[species_id(mon) for mon in own],opponent_species=[species_id(mon) for mon in opposing],
                  next_turn_discount=NEXT_TURN_DISCOUNT,assumptions=tuple(assumptions),prediction_calls=len(damage_cache))
    _CACHE[id(battle)] = (battle,stamp,record); _CACHE.move_to_end(id(battle))
    while len(_CACHE)>32:
        _CACHE.popitem(last=False)
    return dict(record)


def strategy_features(battle, own_sets=None, flow=None):
    return describe_strategy(battle,own_sets=own_sets,flow=flow)["features"].copy()
