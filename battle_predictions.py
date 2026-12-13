"""Public-information Gen 9 damage/speed estimates shared by policies.

Numbers are expected HP (mean 0.925 damage roll, hit count and accuracy), not
an exact simulator. Profiles use known own IV/nature if supplied, otherwise
31 IV and neutral nature; 0/252 EV applies
independently to each relevant stat and is NOT a legal all-252 team spread.
Only attributes on the supplied, player-visible Pokemon are consulted.
The active board is held fixed for bench what-if calculations: entry abilities,
hazards, opponent choices, secondary effects and random critical hits are not
simulated. Bench boosts/volatile effects are reset. Guaranteed critical hits
are included. Reasons identify additionally unsupported move mechanics.

Reference rules: Pokemon Showdown sim/battle-actions.ts, data/abilities.ts,
data/moves.ts, data/conditions.ts (Gen 9, checked 2026-12-07).
"""
from dataclasses import dataclass
from functools import lru_cache, wraps
from contextvars import ContextVar
import math


PROFILE_PAIRS = ((0, 0), (0, 252), (252, 0), (252, 252))
STATS = ("atk", "def", "spa", "spd", "spe")
_SNAPSHOT_CACHE = ContextVar("battle_prediction_snapshot", default=None)
_REFERENCE_KEY = object()


def prediction_scope(function):
    """Cache board facts for one synchronous observation, never across turns.

    ContextVar prevents simultaneous async tasks from sharing mutable caches.
    The wrapped function must not mutate the battle or await while estimating.
    """
    @wraps(function)
    def scoped(*args, **kwargs):
        if _SNAPSHOT_CACHE.get() is not None:
            return function(*args, **kwargs)
        token = _SNAPSHOT_CACHE.set({})
        try:
            return function(*args, **kwargs)
        finally:
            _SNAPSHOT_CACHE.reset(token)
    return scoped


def _snapshot_cached(function):
    if function.__name__ in {"_grounded", "_paradox_stat"}:
        def identity_key(args):
            return (id(args[0]), id(args[1])) + args[2:]
    elif function.__name__ == "_stat":
        def identity_key(args):
            return (id(args[0]), args[1], args[2], id(args[3])) + args[4:]
    elif function.__name__ == "_profile_ev_ratio":
        def identity_key(args):
            return (id(args[0]), args[1], id(args[2]), args[3])
    elif function.__name__ == "damage_profiles":
        def identity_key(args):
            return (id(args[0]), id(args[1]), id(args[2]), id(args[3]))
    elif function.__name__ == "_type_multiplier":
        def identity_key(args):
            return (id(args[0]), args[1], id(args[2]))
    else:
        def identity_key(args):
            return (id(args[0]),) + args[1:]
    @wraps(function)
    def cached(*args, **kwargs):
        snapshot = _SNAPSHOT_CACHE.get()
        if snapshot is None:
            return function(*args, **kwargs)
        cache = snapshot.get(function)
        if cache is None:
            cache = snapshot[function] = {}
        # Pokemon/battle objects can be unhashable test stubs; identity is safe
        # within this short scope, which also holds all referenced objects.
        key = identity_key(args)
        if kwargs:
            key += tuple(sorted(kwargs.items()))
        try:
            return cache[key]
        except KeyError:
            refs = snapshot.get(_REFERENCE_KEY)
            if refs is None:
                refs = snapshot[_REFERENCE_KEY] = {}
            # Keep temporary Pokemon/wrapper objects alive for the scope so a
            # later temporary cannot reuse their id and receive stale data.
            for value in args:
                if not isinstance(value, (str, int, float, bool, type(None))):
                    refs[id(value)] = value
            cache[key] = value = function(*args, **kwargs)
            return value
    return cached


@lru_cache(maxsize=8192)
def _id(value):
    return "".join(c for c in str(getattr(value, "name", value) or "").lower() if c.isalnum())


@dataclass(frozen=True)
class _MoveFacts:
    name: str
    kind: str
    category: str
    power: float
    flags: frozenset
    target: str
    accuracy: object
    expected_hits: float
    damage: object
    priority: int
    recoil: object
    secondary: object
    heal: object


@_snapshot_cached
def _move_facts(move):
    try:
        priority = int(_number(getattr(move, "priority", 0)))
    except (KeyError, AttributeError, TypeError, ValueError):
        priority = 0
    target = getattr(move, "deduced_target", None)
    if target is None:
        target = getattr(move, "target", "")
    flags = getattr(move, "flags", {}) or {}
    if isinstance(flags, dict):
        flags = {key for key, enabled in flags.items() if enabled}
    return _MoveFacts(_id(getattr(move, "id", "")), _id(getattr(move, "type", "")),
                      _id(getattr(move, "category", "")), _number(getattr(move, "base_power", 0)),
                      frozenset(flags), _id(target), getattr(move, "accuracy", 1),
                      _number(getattr(move, "expected_hits", 1), 1), getattr(move, "damage", None),
                      priority, getattr(move, "recoil", 0), getattr(move, "secondary", None),
                      getattr(move, "heal", 0))


def _number(value, default=0.0):
    try:
        return float(value) if value is not None else float(default)
    except (TypeError, ValueError):
        return float(default)


def _stage(value):
    value = max(-6, min(6, int(_number(value))))
    return (2 + value) / 2 if value >= 0 else 2 / (2 - value)


def _keys(mapping):
    return {_id(k) for k in (mapping or {})}


@_snapshot_cached
def _active(battle, side):
    name = "active_pokemon" if side == "own" else "opponent_active_pokemon"
    return [p for p in (getattr(battle, name, []) or []) if p is not None and not getattr(p, "fainted", False)]


@_snapshot_cached
def _all_active(battle):
    return _active(battle, "own") + _active(battle, "opponent")


@_snapshot_cached
def _ability(pokemon):
    return _id(getattr(pokemon, "ability", ""))


@_snapshot_cached
def _item(pokemon):
    value = _id(getattr(pokemon, "item", ""))
    return "" if value in {"unknownitem", "none"} else value


@_snapshot_cached
def _effects(pokemon, bench=False):
    return set() if bench else _keys(getattr(pokemon, "effects", {}))


@_snapshot_cached
def _weather(battle):
    if any(_ability(p) in {"airlock", "cloudnine"} for p in _all_active(battle)):
        return set()
    return _keys(getattr(battle, "weather", {})) if isinstance(getattr(battle, "weather", {}), dict) else {_id(getattr(battle, "weather", ""))}


@_snapshot_cached
def _sun(battle):
    return bool(_weather(battle) & {"sunnyday", "sun", "desolateland", "harshsunshine"})


@_snapshot_cached
def _rain(battle):
    return bool(_weather(battle) & {"raindance", "rain", "primordialsea", "heavyrain"})


@_snapshot_cached
def _fields(battle):
    return _keys(getattr(battle, "fields", {}))


@_snapshot_cached
def _conditions(battle, side):
    name = "side_conditions" if side == "own" else "opponent_side_conditions"
    return _keys(getattr(battle, name, {}))


@_snapshot_cached
def _types(pokemon):
    types = getattr(pokemon, "types", None)
    if types:
        return tuple(_id(t) for t in types if t is not None)
    return tuple(_id(getattr(pokemon, n, None)) for n in ("type_1", "type_2") if getattr(pokemon, n, None) is not None)


@_snapshot_cached
def _grounded(pokemon, battle, bench=False):
    effects = _effects(pokemon, bench)
    if "gravity" in _fields(battle) or _item(pokemon) == "ironball" or effects & {"smackdown", "ingrain"}:
        return True
    return not ("flying" in _types(pokemon) or _ability(pokemon) == "levitate" or _item(pokemon) == "airballoon" or effects & {"magnetrise", "telekinesis"})


@lru_cache(maxsize=16384)
def _base_stat(base, level, ev, hp, iv=31, nature=1.0):
    value = math.floor((2 * base + iv + math.floor(ev / 4)) * level / 100)
    return value + level + 10 if hp else math.floor((value + 5) * nature)


@lru_cache(maxsize=256)
def _nature_multiplier(nature, stat):
    from poke_env.data import GenData
    return GenData.from_gen(9).natures.get(nature, {}).get(stat, 1.0)


@_snapshot_cached
def profile_stat(pokemon, stat, ev=0):
    """EV scenario with explicit own IV/nature, otherwise neutral 31-IV.

    The caller only supplies private set metadata for its own Pokemon. Public
    opposing objects have no IV/nature properties and default to 31/neutral.
    """
    # Only the explicit own-profile wrapper enables this path. Ordinary
    # public/hypothetical Pokemon retain the original independent 0/252 EVs.
    actual_own = getattr(pokemon, "_use_actual_own_stats", False) is True
    if actual_own:
        exact = (getattr(pokemon, "_actual_stats", {}) or {}).get(stat)
        if isinstance(exact, (int, float)) and not isinstance(exact, bool) and exact > 0:
            return float(exact)
        actual_evs = getattr(pokemon, "_actual_evs", {}) or {}
        if stat in actual_evs:
            ev = actual_evs[stat]
    level = max(1, int(_number(getattr(pokemon, "level", 50), 50) or 50))
    base = (getattr(pokemon, "base_stats", {}) or {}).get(stat)
    if base is not None:
        if stat == "hp" and _id(getattr(pokemon, "species", "")) == "shedinja":
            return 1.0
        iv = max(0, min(31, int(_number((getattr(pokemon, "ivs", {}) or {}).get(stat, 31), 31))))
        nature = _nature_multiplier(_id(getattr(pokemon, "nature", "")), stat)
        return float(_base_stat(float(base), level, int(ev), stat == "hp", iv, nature))
    existing = (getattr(pokemon, "stats", {}) or {}).get(stat)
    if existing is not None:
        return max(1.0, _number(existing, 100))
    if stat == "hp":
        return max(1.0, _number(getattr(pokemon, "max_hp", 200), 200))
    return 100.0



class ActualOwnProfile:
    """Opt-in own stat profile; never constructed for opposing Pokemon.

    Explicit request/base stats take precedence over the own exported EV/IV/
    nature formula. Missing actual information is flagged, not inferred from
    an opposing request or the team's files. Existing EV envelopes are untouched.
    """
    _use_actual_own_stats = True

    def __init__(self, pokemon, metadata=None, stats=None):
        from tactical_observation import _forecast_mon, _known_set
        species = _id(getattr(pokemon, "species", ""))
        known = _known_set({species: metadata}, pokemon) if isinstance(metadata, dict) else None
        self._source = _forecast_mon(pokemon, known)
        self._actual_evs = {}
        raw_evs = metadata.get("evs", {}) if isinstance(metadata, dict) else {}
        if (known and isinstance(raw_evs, dict) and len(raw_evs) == 6
                and all(isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 252
                        for v in raw_evs.values()) and sum(raw_evs.values()) <= 510
                and all(stat in raw_evs for stat in ("hp", *STATS))):
            self._actual_evs = dict(raw_evs)
        raw_stats = dict(getattr(pokemon, "stats", {}) or {})
        if isinstance(stats, dict):
            raw_stats.update(stats)
        self._actual_stats = {stat: float(value) for stat, value in raw_stats.items()
                              if stat in ("hp", *STATS) and isinstance(value, (int, float))
                              and not isinstance(value, bool) and value > 0}
        hp = getattr(pokemon, "max_hp", None)
        if isinstance(hp, (int, float)) and hp > 0:
            self._actual_stats.setdefault("hp", float(hp))
        self.actual_known = bool(self._actual_evs or len(self._actual_stats) == 6)

    def __getattr__(self, name):
        return getattr(self._source, name)


def actual_own_profile(pokemon, metadata=None, *, stats=None):
    """Create an explicit own-only alternative alongside the old envelopes."""
    return ActualOwnProfile(pokemon, metadata=metadata, stats=stats)


def _hp(pokemon, ev=0):
    return profile_stat(pokemon, "hp", ev) * max(0.0, min(1.0, _number(getattr(pokemon, "current_hp_fraction", 1), 1)))


@_snapshot_cached
def _paradox_stat(pokemon, battle, ev, bench=False, focus_stat=None):
    ability = _ability(pokemon)
    if ability not in {"protosynthesis", "quarkdrive"}:
        return None
    effects = _effects(pokemon, bench)
    for stat in STATS:
        if ability + stat in effects:
            return stat
    enabled = (_sun(battle) if ability == "protosynthesis" else "electricterrain" in _fields(battle))
    # A consumed Booster Energy only persists through its recorded volatile.
    enabled = enabled or _item(pokemon) == "boosterenergy"
    if not enabled:
        return None
    # A profile invests only in the stat relevant to this estimate. All other
    # stats stay at 0 EV; an explicit, publicly reported active stat wins above.
    return max(STATS, key=lambda stat: profile_stat(pokemon, stat, ev if stat == focus_stat else 0) * _stage((getattr(pokemon, "boosts", {}) or {}).get(stat, 0) if not bench else 0))


@_snapshot_cached
def _stat(pokemon, stat, ev, battle, bench=False, critical=False, offense=False):
    stage = (getattr(pokemon, "boosts", {}) or {}).get(stat, 0) if not bench else 0
    if critical and ((offense and stage < 0) or (not offense and stage > 0)):
        stage = 0
    value = profile_stat(pokemon, stat, ev) * _stage(stage)
    if _paradox_stat(pokemon, battle, ev, bench, stat) == stat:
        value *= 1.5 if stat == "spe" else 1.3
    return value


@dataclass(frozen=True)
class SpeedPrediction:
    value: float
    base: float
    supported: bool = True
    reasons: tuple = ()


def predict_speed(battle, pokemon, *, side="own", ev=0, bench=False):
    base = profile_stat(pokemon, "spe", ev)
    value = _stat(pokemon, "spe", ev, battle, bench)
    ability, item = _ability(pokemon), _item(pokemon)
    status = _id(getattr(pokemon, "status", ""))
    if item == "choicescarf":
        value *= 1.5
    if item in {"ironball", "machobrace", "poweranklet", "powerband", "powerbelt", "powerbracer", "powerlens", "powerweight"}:
        value *= .5
    if "tailwind" in _conditions(battle, side):
        value *= 2
    if ability == "chlorophyll" and _sun(battle):
        value *= 2
    if ability == "swiftswim" and _rain(battle):
        value *= 2
    if ability == "sandrush" and "sandstorm" in _weather(battle):
        value *= 2
    if ability == "slushrush" and _weather(battle) & {"snow", "hail", "snowscape"}:
        value *= 2
    if ability == "surgesurfer" and "electricterrain" in _fields(battle):
        value *= 2
    if ability == "quickfeet" and status:
        value *= 1.5
    elif status in {"par", "paralysis"}:
        value *= .5
    effects = _effects(pokemon, bench)
    reasons = []
    if ability == "unburden" and "unburden" in effects:
        value *= 2
    elif ability == "unburden" and not bench and not item:
        reasons.append("unburden_activation_unknown")
    if "slowstart" in effects:
        value *= .5
    elif ability == "slowstart" and not bench:
        reasons.append("slowstart_activation_unknown")
    if ability in {"stall", "quickdraw", "myceliummight"} or item in {"quickclaw", "laggingtail", "fullincense", "custapberry"} or effects & {"quash", "afteryou"}:
        reasons.append("action_order_not_determined_by_speed")
    return SpeedPrediction(float(max(1, min(10000, math.floor(value)))), base, not reasons, tuple(reasons))


def speed_profiles(battle, pokemon, **kwargs):
    return tuple(predict_speed(battle, pokemon, ev=ev, **kwargs) for ev in (0, 252))


def move_priority(battle, pokemon, move, *, side="own", bench=False):
    facts = _move_facts(move)
    priority = facts.priority
    if facts.name == "grassyglide" and "grassyterrain" in _fields(battle) and _grounded(pokemon, battle, bench):
        priority += 1
    if _ability(pokemon) == "prankster" and facts.category == "status":
        priority += 1
    if _ability(pokemon) == "triage" and bool(facts.heal):
        priority += 3
    if _ability(pokemon) == "galewings" and facts.kind == "flying" and _number(getattr(pokemon, "current_hp_fraction", 1), 1) == 1:
        priority += 1
    return priority


def _move_type(battle, attacker, move):
    facts = _move_facts(move)
    kind, name, ability = facts.kind, facts.name, _ability(attacker)
    if name == "weatherball":
        kind = "water" if _rain(battle) else "fire" if _sun(battle) else "rock" if "sandstorm" in _weather(battle) else "ice" if _weather(battle) & {"snow", "hail", "snowscape"} else kind
    if name == "terrainpulse" and _grounded(attacker, battle):
        for field, terrain_type in (("electricterrain", "electric"), ("grassyterrain", "grass"), ("psychicterrain", "psychic"), ("mistyterrain", "fairy")):
            if field in _fields(battle):
                kind = terrain_type
    flags = facts.flags
    if ability == "liquidvoice" and "sound" in flags:
        kind = "water"
    if ability in {"pixilate", "aerilate", "refrigerate", "galvanize"} and kind == "normal":
        kind = {"pixilate": "fairy", "aerilate": "flying", "refrigerate": "ice", "galvanize": "electric"}[ability]
    if ability == "normalize":
        kind = "normal"
    return kind


@_snapshot_cached
def _type_multiplier(target, kind, move):
    from poke_env.environment import PokemonType
    try:
        # The public type tuple covers temporary type changes and tera.
        types = getattr(target, "types", None) or tuple(getattr(target, n, None) for n in ("type_1", "type_2"))
        if any(hasattr(t, "name") for t in types if t is not None):
            return _chart_multiplier(kind, tuple(_id(t) for t in types if t is not None))
        # Simple test stubs expect a move object with a .type attribute.
        from types import SimpleNamespace
        return float(target.damage_multiplier(SimpleNamespace(type=getattr(move, "type", kind))))
    except Exception:
        return 1.0


@lru_cache(maxsize=1024)
def _chart_multiplier(kind, types):
    from poke_env.environment import PokemonType
    from poke_env.data import GenData
    attack_type = getattr(PokemonType, kind.upper())
    one = getattr(PokemonType, types[0].upper())
    two = getattr(PokemonType, types[1].upper()) if len(types) > 1 else None
    return float(attack_type.damage_multiplier(one, two, type_chart=GenData.from_gen(9).type_chart))


def _accuracy(move, battle=None):
    facts = _move_facts(move)
    value = facts.accuracy
    if value is True:
        return 1.0
    value = _number(value, 1)
    value = value / 100 if value > 1 else value
    if battle is not None and facts.name in {"hurricane", "thunder"}:
        return 1.0 if _rain(battle) else .5 if _sun(battle) else value
    return max(0.0, min(1.0, value))


def situational_base_power(battle, attacker, target, move, *, attack_ev=None, defense_ev=None, attacker_side="own", defender_side="opponent", attacker_bench=False, defender_bench=False):
    facts = _move_facts(move)
    name, power = facts.name, facts.power
    hp = max(0, min(1, _number(getattr(attacker, "current_hp_fraction", 1), 1)))
    if name in {"eruption", "waterspout", "dragonenergy"}:
        return max(1, math.floor(150 * hp))
    if name in {"flail", "reversal"}:
        ratio = int(48 * hp)
        return next(p for limit, p in ((1, 200), (4, 150), (9, 100), (16, 80), (32, 40), (48, 20)) if ratio <= limit)
    if name in {"heavyslam", "heatcrash"}:
        ratio = max(.1, _number(getattr(attacker, "weight", 100), 100)) / max(.1, _number(getattr(target, "weight", 100), 100))
        return 120 if ratio >= 5 else 100 if ratio >= 4 else 80 if ratio >= 3 else 60 if ratio >= 2 else 40
    if name in {"grassknot", "lowkick"}:
        weight = _number(getattr(target, "weight", 100), 100)
        return next(p for limit, p in ((10, 20), (25, 40), (50, 60), (100, 80), (200, 100), (float("inf"), 120)) if weight < limit)
    if name in {"gyroball", "electroball"}:
        if attack_ev is None:
            speed_a = _number((getattr(attacker, "stats", {}) or {}).get("spe"), 100) * _stage((getattr(attacker, "boosts", {}) or {}).get("spe", 0))
            speed_d = _number((getattr(target, "stats", {}) or {}).get("spe"), 100) * _stage((getattr(target, "boosts", {}) or {}).get("spe", 0))
        else:
            speed_a = predict_speed(battle, attacker, side=attacker_side, ev=attack_ev, bench=attacker_bench).value
            speed_d = predict_speed(battle, target, side=defender_side, ev=defense_ev or 0, bench=defender_bench).value
        ratio = max(1, speed_d) / max(1, speed_a)
        return min(150, int(25 * ratio) + 1) if name == "gyroball" else 150 if 1 / ratio >= 4 else 120 if 1 / ratio >= 3 else 80 if 1 / ratio >= 2 else 60 if 1 / ratio >= 1 else 40
    if name in {"storedpower", "powertrip"}:
        return 20 + 20 * sum(max(0, v) for v in ((getattr(attacker, "boosts", {}) or {}) if not attacker_bench else {}).values())
    if name == "facade" and _id(getattr(attacker, "status", "")) in {"brn", "par", "psn", "tox"}:
        power *= 2
    if name == "hex" and getattr(target, "status", None):
        power *= 2
    if name == "brine" and _number(getattr(target, "current_hp_fraction", 1), 1) <= .5:
        power *= 2
    if name == "acrobatics" and not _item(attacker):
        power *= 2
    if name == "weatherball" and (_sun(battle) or _rain(battle) or _weather(battle) & {"sandstorm", "snow", "hail", "snowscape"}):
        power = 100
    if name in {"terrainpulse", "expandingforce"} and _grounded(attacker, battle, attacker_bench):
        if name == "terrainpulse" and _fields(battle) & {"electricterrain", "grassyterrain", "mistyterrain", "psychicterrain"}:
            power *= 2
        if name == "expandingforce" and "psychicterrain" in _fields(battle):
            power *= 1.5
    if name == "knockoff" and _item(target):
        power *= 1.5
    return power


@dataclass(frozen=True)
class DamagePrediction:
    hp: float
    fraction: float
    accuracy: float
    effective: bool
    supported: bool
    reasons: tuple = ()
    move_type: str = ""
    power: float = 0.0
    attacker_stat: float = 0.0
    defender_stat: float = 0.0
    damage_on_hit: float = 0.0


@lru_cache(maxsize=2048)
def _move_callbacks(name):
    from poke_env.data import GenData
    entry = GenData.from_gen(9).moves.get(name, {})
    return frozenset(key for key in entry if key in {"basePowerCallback", "onBasePower", "damageCallback"})


def is_spread_move(battle, attacker, move, *, attacker_side="own", attacker_bench=False):
    facts = _move_facts(move)
    kind = facts.target
    return kind in {"alladjacentfoes", "alladjacent", "all"} or (
        facts.name == "expandingforce"
        and "psychicterrain" in _fields(battle)
        and _grounded(attacker, battle, attacker_bench))


def _spread_count(battle, attacker, move, attacker_side="own", attacker_bench=False):
    facts = _move_facts(move)
    name = facts.target
    if name == "alladjacentfoes":
        side = "opponent" if attacker_side == "own" else "own"
        return len(_active(battle, side))
    if name in {"alladjacent", "all"}:
        return sum(p is not attacker for p in _all_active(battle))
    if facts.name == "expandingforce" and "psychicterrain" in _fields(battle) and _grounded(attacker, battle, attacker_bench):
        side = "opponent" if attacker_side == "own" else "own"
        return len(_active(battle, side))
    return 1


def predict_damage(battle, attacker, target, move, *, attacker_side="own", defender_side="opponent", attack_ev=0, defense_ev=0, attacker_bench=False, defender_bench=False, spread_targets=None):
    """Estimate immediate expected HP damage from visible information only.

    Both target HP and defense use defense_ev. Effectiveness distinguishes a
    status move / known immunity / known failure from an ordinary damage move.
    Secondary damage, redirection, healing and future opponent choices excluded.
    """
    facts = _move_facts(move)
    accuracy = _accuracy(move, battle)
    kind, name, category = _move_type(battle, attacker, move), facts.name, facts.category
    reasons = []
    def result(hp=0, power=0, attack=0, defense=0, effective=False, on_hit=None):
        on_hit = float(hp) / accuracy if on_hit is None and accuracy else (on_hit or 0)
        return DamagePrediction(float(hp), float(hp) / max(1, profile_stat(target, "hp", defense_ev)), accuracy, effective, not reasons, tuple(reasons), kind, power, attack, defense, float(on_hit))
    if category == "status":
        return result()
    if getattr(attacker, "fainted", False) or getattr(target, "fainted", False):
        return result()
    ability_a, ability_d = _ability(attacker), _ability(target)
    item_a, item_d = _item(attacker), _item(target)
    effects_a, effects_d = _effects(attacker, attacker_bench), _effects(target, defender_bench)
    ignore_ability = ability_a in {"moldbreaker", "teravolt", "turboblaze"} or name in {"sunsteelstrike", "moongeistbeam", "photongeyser"}
    if ignore_ability:
        ability_d = ""
    multiplier = _type_multiplier(target, kind, move)
    if kind == "ground" and _grounded(target, battle, defender_bench) and "flying" in _types(target):
        # Gravity / Iron Ball remove only the Flying-type immunity.
        from poke_env.environment import PokemonType
        multiplier = 1.0
        for t in _types(target):
            if t != "flying":
                try:
                    from poke_env.data import GenData
                    multiplier *= PokemonType.GROUND.damage_multiplier(getattr(PokemonType, t.upper()), type_chart=GenData.from_gen(9).type_chart)
                except Exception:
                    pass
    immune = {"water": {"waterabsorb", "stormdrain", "dryskin"}, "electric": {"voltabsorb", "lightningrod", "motordrive"}, "fire": {"flashfire", "wellbakedbody"}, "ground": {"levitate"}, "grass": {"sapsipper"}}
    flags = facts.flags
    if multiplier <= 0 or (ability_d in immune.get(kind, set()) and not (kind == "ground" and "gravity" in _fields(battle))):
        return result()
    if ability_d == "soundproof" and "sound" in flags or ability_d == "bulletproof" and "bullet" in flags or ability_d == "eartheater" and kind == "ground":
        return result()
    if kind == "ground" and item_d == "airballoon" and "gravity" not in _fields(battle):
        return result()
    if ability_d == "wonderguard" and multiplier <= 1:
        return result()
    if name == "fakeout" and not attacker_bench:
        first_turn = getattr(attacker, "first_turn", None)
        if first_turn is False:
            return result()
        if first_turn is None:
            reasons.append("fakeout_first_turn_unknown")
    priority = move_priority(battle, attacker, move, side=attacker_side, bench=attacker_bench)
    if priority > 0 and attacker_side != defender_side:
        if "psychicterrain" in _fields(battle) and _grounded(target, battle, defender_bench):
            return result()
        if any(_ability(p) in {"queenlymajesty", "dazzling", "armortail"} for p in _active(battle, defender_side)):
            return result()
    if name in {"suckerpunch", "thunderclap", "upperhand", "focuspunch", "lastresort", "firstimpression", "belch", "poltergeist", "synchronoise", "counter", "mirrorcoat", "metalburst", "bide", "comeuppance", "fling", "naturalgift", "beatup", "ragefist", "lastrespects", "lashout", "assurance", "avalanche", "revenge", "payback", "pursuit", "round", "fusionbolt", "fusionflare"}:
        reasons.append("conditional_move:" + name)
    supported_callbacks = {"eruption", "waterspout", "dragonenergy", "flail", "reversal", "heavyslam", "heatcrash", "grassknot", "lowkick", "gyroball", "electroball", "storedpower", "powertrip", "facade", "hex", "brine", "acrobatics", "weatherball", "terrainpulse", "expandingforce", "knockoff", "tripleaxel", "bodypress", "foulplay", "psyshock", "psystrike", "secretsword", "superfang", "naturesmadness", "ruination", "endeavor", "finalgambit", "seismictoss", "nightshade", "dragonrage", "sonicboom", "hydrosteam", "sacredsword"}
    if (set(flags) & {"basePowerCallback", "onBasePower", "damageCallback"} or _move_callbacks(name)) and name not in supported_callbacks and not reasons:
        reasons.append("unmodeled_base_power_callback:" + name)
    if bool(getattr(attacker, "is_terastallized", False)) or bool(getattr(target, "is_terastallized", False)):
        reasons.append("tera_stab_not_fully_modeled")
    if name in {"electroshot", "solarbeam", "solarblade"} and not (_rain(battle) if name == "electroshot" else _sun(battle)) and item_a != "powerherb":
        reasons.append("charge_turn_required")
    if "protect" in effects_d and not (ability_a == "unseenfist" and "contact" in flags):
        return result()
    fixed = None
    if name in {"superfang", "naturesmadness", "ruination"}:
        fixed = max(1, math.floor(_hp(target, defense_ev) / 2))
    elif name == "endeavor":
        fixed = max(0, _hp(target, defense_ev) - _hp(attacker, attack_ev))
    elif name == "finalgambit":
        fixed = _hp(attacker, attack_ev)
    elif name in {"seismictoss", "nightshade"} or facts.damage == "level":
        fixed = max(1, _number(getattr(attacker, "level", 50), 50) or 50)
    elif isinstance(facts.damage, (int, float)) and facts.damage > 0:
        fixed = float(facts.damage)
    elif name in {"sonicboom", "dragonrage"}:
        fixed = 20 if name == "sonicboom" else 40
    if fixed is not None:
        return result(fixed * accuracy, effective=fixed > 0)
    power = situational_base_power(battle, attacker, target, move, attack_ev=attack_ev, defense_ev=defense_ev, attacker_side=attacker_side, defender_side=defender_side, attacker_bench=attacker_bench, defender_bench=defender_bench)
    if power <= 0:
        reasons.append("unsupported_base_power")
        return result()
    crit = name in {"surgingstrikes", "wickedblow", "frostbreath", "stormthrow", "flowertrick"} and ability_d not in {"battlearmor", "shellarmor"}
    atk_stat, def_stat = ("atk", "def") if category == "physical" else ("spa", "spd")
    if name == "bodypress":
        atk_stat = "def"
    if name in {"psyshock", "psystrike", "secretsword"}:
        def_stat = "def"
    source, source_ev, source_bench = (target, defense_ev, defender_bench) if name == "foulplay" else (attacker, attack_ev, attacker_bench)
    attack = _stat(source, atk_stat, source_ev, battle, source_bench, crit, True)
    defense = _stat(target, def_stat, defense_ev, battle, defender_bench, crit, False)
    if name == "electroshot" and "electroshot" not in effects_a:
        # SpA rises before the rain/Power Herb immediate hit. On the second
        # charge turn its public stage already contains that rise.
        current = (getattr(attacker, "boosts", {}) or {}).get("spa", 0) if not attacker_bench else 0
        attack *= _stage(min(6, current + 1)) / _stage(current)
    # Unaware changes only boosts, not items or paradox modifiers.
    if ability_d == "unaware" and not ignore_ability:
        attack /= _stage((getattr(source, "boosts", {}) or {}).get(atk_stat, 0) if not source_bench else 0)
    if ability_a == "unaware" or name in {"sacredsword", "chipaway", "darkestlariat"}:
        defense /= _stage((getattr(target, "boosts", {}) or {}).get(def_stat, 0) if not defender_bench else 0)
    if name != "bodypress":
        if category == "physical" and ability_a in {"hugepower", "purepower"}:
            attack *= 2
        if category == "physical" and ability_a in {"hustle", "gorillatactics"}:
            attack *= 1.5
        if category == "physical" and ability_a == "guts" and getattr(attacker, "status", None):
            attack *= 1.5
        if item_a == "choiceband" and category == "physical" or item_a == "choicespecs" and category == "special":
            attack *= 1.5
    if item_d == "assaultvest" and def_stat == "spd" or item_d == "eviolite":
        defense *= 1.5
    if "sandstorm" in _weather(battle) and "rock" in _types(target) and def_stat == "spd":
        defense *= 1.5
    if _weather(battle) & {"snow", "snowscape"} and "ice" in _types(target) and def_stat == "def":
        defense *= 1.5
    board = _all_active(battle)
    for ruin, stat, owner, is_defense in (("swordofruin", "def", target, True), ("beadsofruin", "spd", target, True), ("tabletsofruin", "atk", attacker, False), ("vesselofruin", "spa", attacker, False)):
        if _ability(owner) != ruin and any(_ability(p) == ruin for p in board):
            if is_defense and def_stat == stat:
                defense *= .75
            elif not is_defense and atk_stat == stat:
                attack *= .75
    scale = 1.0
    if ability_a == "technician" and power <= 60:
        scale *= 1.5
    for ability, flag, value in (("toughclaws", "contact", 1.3), ("ironfist", "punch", 1.2), ("strongjaw", "bite", 1.5), ("megalauncher", "pulse", 1.5), ("sharpness", "slicing", 1.5)):
        if ability_a == ability and flag in flags:
            scale *= value
    if ability_a == "sheerforce" and facts.secondary:
        scale *= 1.3
    if ability_a == "reckless" and facts.recoil:
        scale *= 1.2
    if ability_a in {"pixilate", "aerilate", "refrigerate", "galvanize", "normalize"} and facts.kind == "normal":
        scale *= 1.2
    if ability_a == "supremeoverlord":
        team_name = "team" if attacker_side == "own" else "opponent_team"
        # Only confirmed faints on our visible roster, never private team data.
        faints = sum(bool(getattr(p, "fainted", False)) for p in (getattr(battle, team_name, {}) or {}).values())
        scale *= 1 + min(5, faints) * .1
    type_items = {"charcoal": "fire", "mysticwater": "water", "miracleseed": "grass", "blackglasses": "dark", "twistedspoon": "psychic", "magnet": "electric", "nevermeltice": "ice", "softsand": "ground", "sharpbeak": "flying", "spelltag": "ghost", "dragonfang": "dragon", "metalcoat": "steel", "silkscarf": "normal", "blackbelt": "fighting", "silverpowder": "bug", "poisonbarb": "poison", "hardstone": "rock", "fairyfeather": "fairy"}
    if type_items.get(item_a) == kind or item_a == kind + "plate":
        scale *= 1.2
    power *= scale
    level = max(1, _number(getattr(attacker, "level", 50), 50) or 50)
    raw_base_damage = ((2 * level / 5 + 2) * power * attack / max(1, defense) / 50 + 2)
    damage = raw_base_damage
    count = _spread_count(battle, attacker, move, attacker_side, attacker_bench) if spread_targets is None else spread_targets
    if count > 1:
        damage *= .75
    if _rain(battle):
        damage *= 1.5 if kind == "water" else .5 if kind == "fire" else 1
    if _sun(battle):
        damage *= 1.5 if kind == "fire" or name == "hydrosteam" else .5 if kind == "water" else 1
    if crit:
        damage *= 1.5
    damage *= .925 * multiplier
    if kind in _types(attacker):
        damage *= 2 if ability_a == "adaptability" else 1.5
    if category == "physical" and _id(getattr(attacker, "status", "")) in {"brn", "burn"} and ability_a != "guts" and name != "facade":
        damage *= .5
    terrain = _fields(battle)
    if _grounded(attacker, battle, attacker_bench) and any(field in terrain and kind == t for field, t in (("electricterrain", "electric"), ("grassyterrain", "grass"), ("psychicterrain", "psychic"))):
        damage *= 1.3
    if _grounded(target, battle, defender_bench):
        if "mistyterrain" in terrain and kind == "dragon" or "grassyterrain" in terrain and name in {"earthquake", "bulldoze", "magnitude"}:
            damage *= .5
    conditions = _conditions(battle, defender_side)
    if not crit and name not in {"brickbreak", "psychicfangs", "ragingbull"} and ability_a != "infiltrator":
        if "auroraveil" in conditions or (category == "physical" and "reflect" in conditions) or (category == "special" and "lightscreen" in conditions):
            damage *= 2 / 3
    if "helpinghand" in effects_a:
        damage *= 1.5
    if "flashfire" in effects_a and kind == "fire":
        damage *= 1.5
    if item_a == "lifeorb":
        damage *= 1.3
    if item_a == "expertbelt" and multiplier > 1:
        damage *= 1.2
    if ability_d in {"filter", "solidrock", "prismarmor"} and multiplier > 1:
        damage *= .75
    if ability_d in {"multiscale", "shadowshield"} and _number(getattr(target, "current_hp_fraction", 1), 1) == 1:
        damage *= .5
    if ability_d == "thickfat" and kind in {"fire", "ice"} or ability_d == "heatproof" and kind == "fire" or ability_d == "purifyingsalt" and kind == "ghost":
        damage *= .5
    if ability_d == "icescales" and category == "special":
        damage *= .5
    if any(p is not target and _ability(p) == "friendguard" for p in _active(battle, defender_side)):
        damage *= .75
    if "glaiverush" in effects_d:
        damage *= 2
    hits = max(1.0, facts.expected_hits)
    if name == "surgingstrikes":
        hits = 3
    elif name == "tripleaxel":
        # 20/40/60, each successive hit requires its own accuracy check.
        per_hit = tuple(damage * (((raw_base_damage - 2) * hit + 2) / raw_base_damage) for hit in (1, 2, 3))
        expected = sum(value * accuracy ** hit for hit, value in enumerate(per_hit, 1))
        return result(expected, power, attack, defense, expected > 0, on_hit=sum(per_hit))
    elif name in {"iciclespear", "bulletseed", "rockblast", "pinmissile", "bonerush", "tailslap", "armthrust", "furyattack", "furyswipes", "spikecannon", "barrage", "scaleshot"}:
        hits = 5 if ability_a == "skilllink" else 4.5 if item_a == "loadeddice" else 3.1
    if name == "populationbomb":
        hits = sum(accuracy ** k for k in range(1, 11))
        return result(damage * hits, power, attack, defense, damage > 0, on_hit=damage * 10)
    damage *= hits * accuracy
    # Accuracy stage/evasion and item proc probabilities remain estimates.
    if (getattr(attacker, "boosts", {}) or {}).get("accuracy", 0) or (getattr(target, "boosts", {}) or {}).get("evasion", 0):
        reasons.append("accuracy_evasion_stages")
    return result(damage, power, attack, defense, damage > 0)


@_snapshot_cached
def _profile_ev_ratio(pokemon, stat, battle, bench):
    """EV ratio of a stat; stages/items cancel, Paradox selection may change."""
    ratio = profile_stat(pokemon, stat, 252) / max(1, profile_stat(pokemon, stat, 0))
    if _ability(pokemon) in {"protosynthesis", "quarkdrive"}:
        multiplier = 1.5 if stat == "spe" else 1.3
        if _paradox_stat(pokemon, battle, 0, bench, stat) == stat:
            ratio /= multiplier
        if _paradox_stat(pokemon, battle, 252, bench, stat) == stat:
            ratio *= multiplier
    return ratio


@_snapshot_cached
def damage_profiles(battle, attacker, target, move, **kwargs):
    """Four scalar-equivalent EV estimates, sharing the common move modifiers.

    Ordinary damage is (K * A / D + 2) times EV-independent modifiers.
    Calculate these modifiers once and change only A/D for the other profiles.
    HP/fixed-damage and EV-dependent-power mechanics retain the scalar path.
    """
    first = predict_damage(battle, attacker, target, move, attack_ev=0, defense_ev=0, **kwargs)
    facts = _move_facts(move)
    fallback = facts.name in {"gyroball", "electroball", "foulplay", "tripleaxel", "populationbomb",
                              "superfang", "naturesmadness", "ruination", "endeavor", "finalgambit",
                              "seismictoss", "nightshade", "sonicboom", "dragonrage"} or facts.damage == "level" or (isinstance(facts.damage, (int, float)) and facts.damage > 0)
    if not fallback and not first.effective:
        return (first, first, first, first)
    if fallback or first.power <= 0 or first.attacker_stat <= 0 or first.defender_stat <= 0:
        return (first,) + tuple(predict_damage(battle, attacker, target, move, attack_ev=a, defense_ev=d, **kwargs)
                                for a, d in PROFILE_PAIRS[1:])
    attack_stat = "atk" if facts.category == "physical" else "spa"
    defense_stat = "def" if facts.category == "physical" else "spd"
    if facts.name == "bodypress":
        attack_stat = "def"
    if facts.name in {"psyshock", "psystrike", "secretsword"}:
        defense_stat = "def"
    attack_ratio = _profile_ev_ratio(attacker, attack_stat, battle, kwargs.get("attacker_bench", False))
    defense_ratio = _profile_ev_ratio(target, defense_stat, battle, kwargs.get("defender_bench", False))
    attacks = (first.attacker_stat, first.attacker_stat * attack_ratio)
    defenses = (first.defender_stat, first.defender_stat * defense_ratio)
    hps = (profile_stat(target, "hp", 0), profile_stat(target, "hp", 252))
    level = max(1, _number(getattr(attacker, "level", 50), 50) or 50)
    constant = (2 * level / 5 + 2) * first.power / 50
    original = constant * attacks[0] / max(1, defenses[0]) + 2
    values = [first]
    for attack_idx, defense_idx in ((0, 1), (1, 0), (1, 1)):
        attack, defense = attacks[attack_idx], defenses[defense_idx]
        ratio = (constant * attack / max(1, defense) + 2) / original
        damage = first.hp * ratio
        values.append(DamagePrediction(damage, damage / max(1, hps[defense_idx]), first.accuracy,
                                       first.effective, first.supported, first.reasons,
                                       first.move_type, first.power, attack, defense,
                                       first.damage_on_hit * ratio))
    return tuple(values)


@dataclass(frozen=True)
class SpreadPrediction:
    enemy_hp: float
    ally_hp: float
    net_hp: float
    per_target: tuple


def spread_damage_profiles(battle, attacker, move, *, attacker_side="own", attack_ev=0, defense_ev=0):
    """Active-board total expected enemy damage minus expected ally damage."""
    enemy_side = "opponent" if attacker_side == "own" else "own"
    kind = _move_facts(move).target
    hits_allies = kind in {"alladjacent", "all"}
    enemies = _active(battle, enemy_side)
    allies = [p for p in _active(battle, attacker_side) if p is not attacker] if hits_allies else []
    hit_count = len(enemies) + len(allies)
    details = []
    enemy_hp = ally_hp = 0.0
    for side, targets in ((enemy_side, enemies), (attacker_side, allies)):
        for target in targets:
            if (attack_ev, defense_ev) in PROFILE_PAIRS:
                predictions = damage_profiles(battle, attacker, target, move, attacker_side=attacker_side,
                                              defender_side=side, spread_targets=hit_count)
                prediction = predictions[PROFILE_PAIRS.index((attack_ev, defense_ev))]
            else:
                prediction = predict_damage(battle, attacker, target, move, attacker_side=attacker_side,
                                            defender_side=side, attack_ev=attack_ev, defense_ev=defense_ev,
                                            spread_targets=hit_count)
            details.append((target, side, prediction))
            if side == enemy_side:
                enemy_hp += prediction.hp
            else:
                ally_hp += prediction.hp
    return SpreadPrediction(enemy_hp, ally_hp, enemy_hp - ally_hp, tuple(details))
