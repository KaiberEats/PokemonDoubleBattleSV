"""Cached, public-preview-only forecasts for selecting four Pokemon and leads.

Own known sets are allowed; opposing hypotheses contain species/level only,
neutral nature, 31 IVs, no item and an ability only if the species has exactly
one possible ability. Historical top-ten moves are possible threats, never a
distribution over an opponent's next action. All Pokemon start fully healed.

The shared damage engine is an approximation. Lead values average uniformly
over public opposing lead pairs, using same-priority speed comparisons, not a
game solver. Only setters in the evaluated own lead pair establish weather or
terrain. Trick Room/Tailwind are prospective support, never already active.
Entry Intimidate is evaluated for each public opposing lead pair; opposing
weather wars, redirection and setup success are not fully simulated. These bounded heuristics supplement, not replace, wins.
"""
from functools import lru_cache
from itertools import combinations
from types import MappingProxyType, SimpleNamespace as NS

import numpy as np
from poke_env.data import GenData, to_id_str
from poke_env.environment import Move, PokemonType

from battle_predictions import (damage_profiles, is_spread_move, move_priority,
                                prediction_scope, speed_profiles)
from tactical_observation import _get, _known_set, load_move_usage

FEATURE_DIM = 120  # four moves x six targets x (four HP fractions + support)
FORECAST_DIM = 6 * FEATURE_DIM
ROLE_FEATURE_VERSION = "selection_entry_roles_v1"
ROLE_FEATURE_NAMES = ('lead_pressure_mean', 'lead_pressure_best',
                      'lead_synergy_best', 'lead_entry_resilience',
                      'bench_attack_coverage', 'bench_defense_response',
                      'bench_complementary_coverage', 'bench_speed_advantage')
ROLE_FEATURE_DIM = len(ROLE_FEATURE_NAMES)
SELECTION_ROLE_DIM = 6 * ROLE_FEATURE_DIM
_STATS = ('hp', 'atk', 'def', 'spa', 'spd', 'spe')
_WEATHER = {'drizzle': 'raindance', 'drought': 'sunnyday',
            'sandstream': 'sandstorm', 'snowwarning': 'snow'}
_TERRAIN = {'psychicsurge': 'psychicterrain', 'electricsurge': 'electricterrain',
            'grassysurge': 'grassyterrain', 'mistysurge': 'mistyterrain'}
_WEATHER_MOVES = {'raindance': 'raindance', 'sunnyday': 'sunnyday',
                  'sandstorm': 'sandstorm', 'snowscape': 'snow'}


def _id(value):
    return to_id_str(str(_get(value, 'name', value) or ''))


def _level(mon):
    try:
        return min(100, max(1, int(_get(mon, 'level', 50) or 50)))
    except (ValueError, TypeError):
        return 50


def _snapshot(battle, own_sets):
    own = []
    for mon in list((_get(battle, 'team', {}) or {}).values())[:6]:
        species = _id(_get(mon, 'species', ''))
        known = _known_set(own_sets, mon)
        moves = _get(mon, 'moves', {}) or {}
        move_ids = tuple(_id(_get(move, 'id', key)) for key, move in moves.items())[:4]
        own.append((species, _level(mon), move_ids,
                    _id(_get(mon, 'item', '')), _id(_get(mon, 'ability', '')),
                    known['nature'] if known else 'serious',
                    tuple((known['ivs'] if known else {}).get(stat, 31) for stat in _STATS)))
    # Do not read opponent_team, opponent_active_pokemon or any opponent set
    # field. In particular, a future reveal must never leak into a snapshot.
    opposing = {}
    for mon in list(_get(battle, 'teampreview_opponent_team', []) or []):
        species = _id(_get(mon, 'species', ''))
        if species:
            opposing.setdefault(species, _level(mon))
    opponents = tuple(sorted(opposing.items()))[:6]
    usage = load_move_usage()
    threats = []
    for species, _ in opponents:
        entries = usage['pokemon'].get(species, {}).get('moves', [])[:10]
        # Adoption is not action probability: all published damaging candidates
        # are stress-tested equally. Percentages do not weight chosen actions.
        threats.append(tuple(_id(entry.get('id', '')) for entry in entries if entry.get('id')))
    return tuple(own), opponents, tuple(threats)


@lru_cache(maxsize=1024)
def _move(move_id):
    try:
        return Move(move_id, gen=9)
    except (ValueError, KeyError):
        return None


def _mon(species, level, *, moves=(), item='', ability='', nature='serious', ivs=None):
    entry = GenData.from_gen(9).pokedex.get(species, {})
    types = tuple(PokemonType[name.upper()] for name in entry.get('types', []))
    return NS(species=species, level=level, base_stats=entry.get('baseStats', {}),
              types=types, type_1=types[0] if types else None,
              type_2=types[1] if len(types) > 1 else None, stats={},
              nature=nature, ivs=dict(zip(_STATS, ivs or (31,) * 6)),
              current_hp_fraction=1., fainted=False, active=True, first_turn=True,
              status=None, boosts={}, effects={}, ability=ability, item=item,
              moves=tuple(move for move in (_move(name) for name in moves) if move is not None))


def _opponent(species, level):
    abilities = {_id(value) for value in GenData.from_gen(9).pokedex.get(species, {}).get('abilities', {}).values()}
    return _mon(species, level, ability=next(iter(abilities)) if len(abilities) == 1 else '')


def _board(own=(), opposing=(), weather=None, fields=None, tailwind=False):
    return NS(active_pokemon=list(own), opponent_active_pokemon=list(opposing),
              team={}, opponent_team={}, weather={weather: 1} if weather else {},
              fields={field: 1 for field in (fields or ())},
              side_conditions={'tailwind': 1} if tailwind else {}, opponent_side_conditions={})


def _entry_board(pair):
    # Conflicting automatic setters: slower enters last. Ties/profile-dependent
    # ordering are conservatively represented as no weather/terrain benefit.
    def field_of(mapping):
        setters = [(mon, mapping[mon.ability]) for mon in pair if mon.ability in mapping]
        if not setters:
            return None
        if len({field for _, field in setters}) == 1:
            return setters[0][1]
        speeds = [tuple(p.value for p in speed_profiles(_board(pair), mon)) for mon, _ in setters]
        if max(speeds[0]) < min(speeds[1]):
            return setters[0][1]
        if max(speeds[1]) < min(speeds[0]):
            return setters[1][1]
        return None
    weather, terrain = field_of(_WEATHER), field_of(_TERRAIN)
    return _board(pair, weather=weather, fields=(terrain,) if terrain else ())



# Gen 9 abilities known on our own sheet, or the opponent species' only
# possible ability. Unknown opposing abilities/items are never filled in.
_INTIMIDATE_IMMUNE = {'clearbody', 'whitesmoke', 'fullmetalbody', 'innerfocus',
                      'oblivious', 'owntempo', 'scrappy'}


def _entry_intimidate(pair, enemies):
    """Clone only the actually hypothesized leads and apply entry stat changes.

    Both sides enter with zero stages. Defiant/Competitive trigger after an
    actual drop; blocking the drop does not award a reaction boost. No bench
    intimidator, unknown opposing ability or unknown opposing item is used.
    """
    own = tuple(NS(**{**vars(mon), 'boosts': dict(mon.boosts)}) for mon in pair)
    opposing = tuple(NS(**{**vars(mon), 'boosts': dict(mon.boosts)}) for mon in enemies)

    def change(mon, stat, delta):
        mon.boosts[stat] = max(-6, min(6, mon.boosts.get(stat, 0) + delta))

    def lower(target, source, *, reflected=False):
        ability = target.ability
        if ability in _INTIMIDATE_IMMUNE or target.item == 'clearamulet':
            return
        if ability == 'mirrorarmor' and not reflected:
            lower(source, target, reflected=True)
            return
        if ability in {'contrary', 'guarddog'}:
            change(target, 'atk', 1)
            return
        change(target, 'atk', -2 if ability == 'simple' else -1)
        if ability == 'defiant':
            change(target, 'atk', 2)
        elif ability == 'competitive':
            change(target, 'spa', 2)
        elif ability == 'rattled':
            change(target, 'spe', 1)
        if target.item == 'adrenalineorb':
            # One held Orb can activate only once even against two setters.
            change(target, 'spe', 1)
            target.item = ''

    for sources, targets in ((own, opposing), (opposing, own)):
        for source in sources:
            if source.ability == 'intimidate':
                for target in targets:
                    lower(target, source)
    return own, opposing


def _forecast_stamp(mon):
    return (mon.species, mon.level, mon.item, mon.ability, mon.nature,
            tuple(sorted(mon.ivs.items())), tuple(sorted(mon.boosts.items())))


def _damaging(move):
    return _id(_get(move, 'category', '')) in ('physical', 'special')


def _fractions(board, attacker, target, move, *, incoming=False, spread=False, ally=False):
    if not attacker.base_stats or not target.base_stats:
        return np.zeros(4), False
    if not _damaging(move):
        return np.zeros(4), True
    predictions = damage_profiles(board, attacker, target, move,
        attacker_side='opponent' if incoming else 'own',
        defender_side='own' if incoming or ally else 'opponent',
        spread_targets=2 if spread else 1)
    values = np.array([min(2., max(0., p.fraction)) for p in predictions], dtype=np.float64)
    return values, bool(all(p.supported for p in predictions))


def _robust(values, supported):
    # Conditional/unmodeled moves retain input forecasts but earn no reliable
    # shaping credit. Worst of four EV profiles avoids optimistic coverage.
    return min(1., float(np.min(values))) if supported else 0.


def _speed_advantage(board, mon, opponents, *, trick_room=False, tailwind=False):
    test_board = _board(board.active_pokemon, weather=next(iter(board.weather), None),
                        fields=tuple(board.fields), tailwind=tailwind)
    own_speed = [p.value for p in speed_profiles(test_board, mon)]
    comparisons = []
    for target in opponents:
        target_speed = [p.value for p in speed_profiles(test_board, target, side='opponent')]
        comparisons.extend(.5 if a == b else float((a < b) if trick_room else (a > b))
                           for a in own_speed for b in target_speed)
    return float(np.mean(comparisons)) if comparisons else 0.


def _pair_synergy(pair, opponents, baseline_best):
    if not opponents:
        return 0.
    board = _entry_board(pair)
    total = 0.
    for setter_index, setter in enumerate(pair):
        partner = pair[1 - setter_index]
        if not any(_damaging(move) for move in partner.moves):
            continue
        before = _speed_advantage(_board(pair), partner, opponents)
        after = _speed_advantage(board, partner, opponents)
        if setter.ability in _WEATHER or setter.ability in _TERRAIN:
            damage_gains = []
            for target_index, target in enumerate(opponents):
                scores = []
                for move in partner.moves:
                    values, supported = _fractions(board, partner, target, move,
                        spread=is_spread_move(board, partner, move))
                    scores.append(_robust(values, supported))
                damage_gains.append(max(0., max(scores, default=0.) - baseline_best[1 - setter_index, target_index]))
            total += max(0., after - before) * .5 + float(np.mean(damage_gains))
        ids = {_id(move.id) for move in setter.moves}
        # Setup spends the setter's first action and may fail: only half of a
        # useful partner speed gain is shaping credit, with no blind role bonus.
        if 'trickroom' in ids:
            reversed_order = _speed_advantage(board, partner, opponents, trick_room=True)
            total += .5 * max(0., reversed_order - _speed_advantage(board, partner, opponents))
        if 'tailwind' in ids:
            windy_order = _speed_advantage(board, partner, opponents, tailwind=True)
            total += .5 * max(0., windy_order - _speed_advantage(board, partner, opponents))
        # Manual weather earns a discounted benefit only through actual damage
        # or speed gains, never merely because a weather move is carried.
        for name, weather in _WEATHER_MOVES.items():
            if name not in ids:
                continue
            changed = _board(pair, weather=weather, fields=tuple(board.fields))
            gain = max(0., _speed_advantage(changed, partner, opponents) - after) * .5
            for target in opponents:
                plain = max((_robust(*_fractions(board, partner, target, move)) for move in partner.moves), default=0.)
                altered = max((_robust(*_fractions(changed, partner, target, move)) for move in partner.moves), default=0.)
                gain += max(0., altered - plain) / len(opponents)
            total += .35 * gain
    return min(1., total)


@lru_cache(maxsize=128)
@prediction_scope
def _describe_cached(own_snapshot, opponent_snapshot, threats):
    own = [_mon(species, level, moves=moves, item=item, ability=ability, nature=nature, ivs=ivs)
           for species, level, moves, item, ability, nature, ivs in own_snapshot]
    opposing = [_opponent(species, level) for species, level in opponent_snapshot]
    features = np.zeros((6, FEATURE_DIM), dtype=np.float32)
    attack = np.zeros((6, 6), dtype=np.float32)
    defense = np.zeros((6, 6), dtype=np.float32)
    lead = np.zeros((6, 6), dtype=np.float32)
    synergy = np.zeros((6, 6), dtype=np.float32)
    incoming = np.zeros((6, 6), dtype=np.float64)
    known_threats = np.zeros(6, dtype=bool)
    neutral = _board()
    for i, mon in enumerate(own):
        for move_index, move in enumerate(mon.moves[:4]):
            spread = is_spread_move(neutral, mon, move)
            for j, target in enumerate(opposing):
                values, supported = _fractions(neutral, mon, target, move, spread=spread)
                offset = move_index * 30 + j * 5
                features[i, offset:offset + 4] = values
                features[i, offset + 4] = float(supported)
                attack[i, j] = max(attack[i, j], _robust(values, supported))
    for j, target in enumerate(opposing):
        for move_id in threats[j]:
            move = _move(move_id)
            if move is None or not _damaging(move):
                continue
            for i, mon in enumerate(own):
                values, supported = _fractions(neutral, target, mon, move,
                    incoming=True, spread=is_spread_move(neutral, target, move, attacker_side='opponent'))
                if supported:
                    known_threats[j] = True
                    incoming[i, j] = max(incoming[i, j], float(np.max(values)))
        if known_threats[j]:
            # Resilience has value only with a usable counterattack. A bulky
            # Pokemon with no known response cannot earn free defense credit.
            defense[:, j] = np.clip(1. - incoming[:, j], 0., 1.) * np.minimum(1., attack[:, j] * 2.)
    enemy_pairs = list(combinations(range(len(opposing)), 2))
    if len(opposing) == 1:
        enemy_pairs = [(0,)]
    # Reuse forecasts across enemy pairs with identical relevant entry states.
    # A six-member preview has 15 possible lead pairs, but it never applies all
    # six Intimidates at once. Target-independent ability auras form part of
    # the key; no other lead's unselected species is an active Pokemon.
    lead_cache = {}
    lead_resilience = [[] for _ in own]

    def lead_fractions(board, attacker, target, move, **kwargs):
        key = (tuple(sorted(board.weather)), tuple(sorted(board.fields)),
               tuple(sorted(mon.ability for mon in board.active_pokemon)),
               tuple(sorted(mon.ability for mon in board.opponent_active_pokemon)),
               _forecast_stamp(attacker), _forecast_stamp(target), move.id,
               tuple(sorted(kwargs.items())))
        if key not in lead_cache:
            lead_cache[key] = _fractions(board, attacker, target, move, **kwargs)
        return lead_cache[key]

    for i, k in combinations(range(len(own)), 2):
        pair = (own[i], own[k])
        scores = []
        for enemies in enemy_pairs:
            entry_pair, members = _entry_intimidate(pair, [opposing[j] for j in enemies])
            board = _entry_board(entry_pair)
            board.opponent_active_pokemon = list(members)
            entry_threats = []
            for mon in entry_pair:
                threat = 0.
                threat_known = False
                for enemy_index, enemy in zip(enemies, members):
                    for move_id in threats[enemy_index]:
                        move = _move(move_id)
                        if move is None or not _damaging(move):
                            continue
                        values, supported = lead_fractions(board, enemy, mon, move,
                            incoming=True, spread=is_spread_move(board, enemy, move, attacker_side='opponent'))
                        if supported:
                            threat_known = True
                            threat = max(threat, float(np.max(values)))
                entry_threats.append(threat)
                own_index = (i, k)[len(entry_threats) - 1]
                lead_resilience[own_index].append(max(0., 1. - threat) if threat_known else 0.)
            pressure = []
            for member_index, mon in enumerate(entry_pair):
                partner = entry_pair[1 - member_index]
                best = 0.
                for move in mon.moves:
                    if not _damaging(move):
                        continue
                    spread = is_spread_move(board, mon, move)
                    row = [_robust(*lead_fractions(board, mon, target, move, spread=spread))
                           for target in members]
                    target_kind = _id(_get(move, 'deduced_target', _get(move, 'target', '')))
                    hurts_partner = spread and target_kind in ('alladjacent', 'all')
                    ally = lead_fractions(board, mon, partner, move, spread=True, ally=True) if hurts_partner else (np.zeros(4), True)
                    # A spread attack contributes enemy total minus friendly
                    # damage. Single-target attacks choose one enemy only.
                    damage = sum(row) if spread else max(row, default=0.)
                    net = max(0., damage - float(np.max(ally[0]))) / len(enemies)
                    speed = _speed_advantage(board, mon, members)
                    if move_priority(board, mon, move) > 0:
                        speed = max(speed, .75)
                    risk = min(1., entry_threats[member_index]) * (1. - speed)
                    best = max(best, net * (1. - .5 * risk))
                pressure.append(best)
            scores.append(min(1., sum(pressure)))
        pair_score = float(np.mean(scores)) if scores else 0.
        lead[i, k] = lead[k, i] = pair_score
        pair_synergy = _pair_synergy(pair, opposing, attack[[i, k]])
        synergy[i, k] = synergy[k, i] = pair_synergy
    roles = np.zeros((6, ROLE_FEATURE_DIM), dtype=np.float32)
    for i, mon in enumerate(own):
        if not mon.base_stats:
            continue
        partners = [j for j in range(len(own)) if j != i]
        if partners:
            roles[i, 0] = float(lead[i, partners].mean())
            roles[i, 1] = float(lead[i, partners].max())
            roles[i, 2] = float(synergy[i, partners].max())
        roles[i, 3] = float(np.mean(lead_resilience[i])) if lead_resilience[i] else 0.
        if opposing:
            roles[i, 4] = float(attack[i, :len(opposing)].mean())
            roles[i, 5] = float(defense[i, :len(opposing)].mean())
            # A bench candidate adds coverage where another selected member
            # cannot respond. This is complementarity, not an assumed switch.
            if partners:
                gains = [np.maximum(0., attack[i, :len(opposing)] - attack[j, :len(opposing)]).mean()
                         for j in partners]
                roles[i, 6] = float(np.mean(gains))
            roles[i, 7] = _speed_advantage(neutral, mon, opposing)
    arrays = dict(features=features, attack=attack, defense=defense, lead=lead,
                  synergy=synergy, role_features=roles)
    # Cache consumers cannot corrupt another simultaneous battle's snapshot.
    for name, value in arrays.items():
        # A bytes-backed array cannot be made writable again via setflags().
        arrays[name] = np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    return MappingProxyType({**arrays,
        'own_species': tuple(mon.species for mon in own),
        'opponent_species': tuple(mon.species for mon in opposing),
        'own_count': len(own), 'opponent_count': len(opposing),
        'threats_known': tuple(bool(value) for value in known_threats),
        'assumptions': ('preview_species_level_only_opponent', 'full_hp',
            'own_known_set_only', 'four_ev_profiles', 'historical_possession_not_action_probability',
            'unknown_opponent_items_and_nonunique_abilities', 'uniform_enemy_lead_pairs',
            'own_lead_weather_terrain_setters_only', 'public_lead_pair_intimidate_reactions',
            'unknown_opponent_ability_not_assumed', 'approximate_equal_priority_speed_order',
            'role_features_are_hypotheses_not_switch_or_win_probabilities')})


def describe_selection(battle, *, own_sets=None):
    """Return a read-only snapshot; callers should capture it during preview.

    This function intentionally ignores battle weather, conditions, HP, active
    members and opponent reveals even if called later. Training captures it
    before either team is selected. Own slot/move order follows battle.team.
    """
    return _describe_cached(*_snapshot(battle, own_sets))


def encode_selection_forecasts(record):
    result = np.zeros((6, FEATURE_DIM), dtype=np.float32)
    if record is not None:
        values = np.asarray(record.get('features', []), dtype=np.float32)
        if values.shape == result.shape:
            result[:] = np.nan_to_num(values, nan=0., posinf=2., neginf=0.)
    return result.reshape(FORECAST_DIM)


def selection_forecast_features(battle, own_sets=None):
    if not bool(_get(battle, 'teampreview', False)):
        return np.zeros(FORECAST_DIM, dtype=np.float32)
    return encode_selection_forecasts(describe_selection(battle, own_sets=own_sets))


def selection_role_features(battle, own_sets=None):
    """Eight bounded role values per own slot; first four lead, last four bench.

    Own-team order is identical to selection_forecast_features. Bench values
    describe neutral coverage/complementarity, not an assumed entry board.
    """
    if not bool(_get(battle, 'teampreview', False)):
        return np.zeros(SELECTION_ROLE_DIM, dtype=np.float32)
    return np.asarray(describe_selection(battle, own_sets=own_sets)['role_features'],
                      dtype=np.float32).reshape(SELECTION_ROLE_DIM).copy()
