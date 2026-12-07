"""Public-information tactical forecasts shared by training and human displays.

Damage is expected HP (average random roll, hit count and accuracy included),
not a guaranteed outcome. Four profiles vary only the relevant attacking and
defending stat's EV investment: 0/0, 0/252, 252/0, 252/252. They do not describe
an impossible Pokemon with 252 EVs in every stat. Bench values model a switch-in.
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from poke_env.data import GenData, to_id_str
from poke_env.environment import Move
from performance_timing import TIMINGS
from battle_predictions import prediction_scope

TEAM_SIZE = 6
TOP_MOVES = 10
PROFILES = ((0, 0), (0, 252), (252, 0), (252, 252))
HP_SCALE = 500.0
SPEED_SCALE = 1000.0
MON_DIM = 19
# Presence, damage category, spread flag, current effective priority; per-target
# four HP predictions + supported flag; three spread totals for four profiles.
OUT_MOVE_DIM = 4 + TEAM_SIZE * 5 + 3 * 4
# Presence, damage category, usage proportion, current effective priority,
# prediction support; per-target four HP predictions + support flag.
THREAT_MOVE_DIM = 5 + TEAM_SIZE * 5
MONS_DIM = 12 * MON_DIM
OUTGOING_DIM = 2 * 4 * OUT_MOVE_DIM
INCOMING_DIM = TEAM_SIZE * TOP_MOVES * THREAT_MOVE_DIM
ORDER_DIM = 12 * 12 * 3
TACTICAL_DIM = MONS_DIM + OUTGOING_DIM + INCOMING_DIM + ORDER_DIM
SELECTION_TACTICAL_DIM = MON_DIM + TEAM_SIZE * TOP_MOVES * 5
DEFAULT_USAGE_PATH = Path(__file__).with_name('data') / 'move_usage_gen9vgc2024regg_2024-08.txt'


def _get(obj, name, default=None):
    try:
        return getattr(obj, name, default)
    except (AttributeError, KeyError, TypeError, ValueError):
        return default


def species_id(mon):
    return to_id_str(_get(mon, 'species', '') or '')


def _alive(mon):
    return mon is not None and not bool(_get(mon, 'fainted', False))


def _hp_known(mon):
    if mon is None:
        return False
    return bool(_get(mon, 'fainted', False) or (_get(mon, 'max_hp', 0) or 0) > 0
                or (_get(mon, 'current_hp_fraction', 0) or 0) > 0)


class _PublicHypothesis:
    """Fill missing preview HP/species facts without changing poke-env's state."""
    def __init__(self, mon, own_set=None):
        self._original = mon
        # Snapshot only player-visible facts once. Repeated forwarding through
        # Pokemon properties dominates the 1,000+ per-decision forecast calls.
        for name in ('species', 'base_stats', 'level', 'max_hp', 'current_hp_fraction',
                     'fainted', 'active', 'status', 'boosts', 'effects', 'item',
                     'ability', 'types', 'type_1', 'type_2', 'weight', 'height'):
            setattr(self, name, _get(mon, name))
        # Actual stat values encode actual EVs; hypothetical profiles must not
        # accidentally fall back to these, especially on opposing objects.
        self.stats = {}
        # Opponent set metadata is never inferred from private Pokemon fields.
        # Only explicitly supplied, own-team metadata can override this prior.
        self.nature = own_set['nature'] if own_set else 'serious'
        self.ivs = dict(own_set['ivs']) if own_set else {stat: 31 for stat in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')}
        if not _hp_known(mon):
            self.current_hp_fraction = 1.0
        entry = GenData.from_gen(9).pokedex.get(species_id(mon), {})
        if not _get(mon, 'base_stats'):
            self.base_stats = entry.get('baseStats', {})
        if not _get(mon, 'types') and not _get(mon, 'type_1'):
            from poke_env.environment import PokemonType
            self.types = tuple(PokemonType[name.upper()] for name in entry.get('types', []))

    def __getattr__(self, name):
        return _get(self._original, name)


def _known_set(own_sets, mon):
    if not isinstance(own_sets, dict) or mon is None:
        return None
    metadata = own_sets.get(species_id(mon))
    if not isinstance(metadata, dict):
        return None
    nature = metadata.get('nature')
    if not isinstance(nature, str):
        return None
    nature = to_id_str(nature)
    valid_natures = ('hardy', 'lonely', 'brave', 'adamant', 'naughty', 'bold', 'docile',
                     'relaxed', 'impish', 'lax', 'timid', 'hasty', 'serious', 'jolly',
                     'naive', 'modest', 'mild', 'quiet', 'bashful', 'rash', 'calm',
                     'gentle', 'sassy', 'careful', 'quirky')
    ivs = metadata.get('ivs')
    if nature not in valid_natures or not isinstance(ivs, dict):
        return None
    result = {}
    for stat in ('hp', 'atk', 'def', 'spa', 'spd', 'spe'):
        value = ivs.get(stat, 31)
        if not isinstance(value, int) or not 0 <= value <= 31:
            return None
        result[stat] = value
    return {'nature': nature, 'ivs': result}


def _forecast_mon(mon, own_set=None):
    if mon is None:
        return None
    return _PublicHypothesis(mon, own_set)


class _ForecastBattle:
    """Use the same public hypotheses for board auras and direct forecasts."""
    def __init__(self, battle, own, opponent, forecast_own, forecast_opponent):
        self._original = battle
        for side, team, forecasts in (('own', own, forecast_own), ('opponent', opponent, forecast_opponent)):
            by_species = {species_id(mon): forecasts[i] for i, mon in enumerate(team)}
            slots = [by_species.get(species_id(mon)) if mon is not None else None for mon in _active(battle, side)]
            setattr(self, 'active_pokemon' if side == 'own' else 'opponent_active_pokemon', slots)

    def __getattr__(self, name):
        return _get(self._original, name)


def _active(battle, side):
    name = 'active_pokemon' if side == 'own' else 'opponent_active_pokemon'
    return list(_get(battle, name, []) or [])[:2]


def public_teams(battle):
    """Stable own slots and sorted opposing preview merged with public reveals.

    Pokemon belonging to opponent_team are poke-env's public perspective objects,
    never an opponent Player's private team. Reveals replace preview placeholders
    of the same species instead of adding duplicate observation slots.
    """
    own = list((_get(battle, 'team', {}) or {}).values())[:TEAM_SIZE]
    if not own:
        own = [mon for mon in _active(battle, 'own') if mon is not None]
    preview = list(_get(battle, 'teampreview_opponent_team', []) or [])
    revealed = list((_get(battle, 'opponent_team', {}) or {}).values())
    revealed += [mon for mon in _active(battle, 'opponent') if mon is not None]
    by_species = {}
    for mon in preview + revealed:
        key = species_id(mon)
        if key:
            by_species[key] = mon
    opposing = [by_species[key] for key in sorted(by_species)][:TEAM_SIZE]
    return own, opposing


@lru_cache(maxsize=8)
def load_move_usage(path=None):
    """Read the checked-in historical top-ten data once per process.

    Missing files are an installation error: silently replacing them with zero
    forecasts would train a model on materially different observations.
    """
    resolved = Path(path) if path else DEFAULT_USAGE_PATH
    with resolved.open(encoding='utf-8-sig') as stream:
        data = json.load(stream)
    if data.get('schema_version') != 1 or not isinstance(data.get('pokemon'), dict):
        raise ValueError('Unsupported historical move-usage schema: ' + str(resolved))
    return data


@lru_cache(maxsize=2048)
def _move(move_id):
    return Move(move_id, gen=9)


def _damaging(move):
    category = str(_get(_get(move, 'category'), 'name', _get(move, 'category', ''))).lower()
    return bool(category and category != 'status')


def _prediction_values(predictions):
    return {
        'damage_hp': [float(pred.hp) for pred in predictions],
        'damage_on_hit_hp': [float(getattr(pred, 'damage_on_hit', pred.hp / pred.accuracy if pred.accuracy else 0)) for pred in predictions],
        'supported': [bool(pred.supported) for pred in predictions],
        'reasons': [list(pred.reasons) for pred in predictions],
    }


def _damage_record(battle, attacker, target, move, **kwargs):
    # The shared engine returns the same exact zero for these cases. Avoid
    # repeating four stat profiles when no immediate damage can exist.
    category = str(_get(_get(move, 'category'), 'name', _get(move, 'category', ''))).lower()
    if category == 'status' or not _alive(attacker) or not _alive(target):
        return {'damage_hp': [0.] * 4, 'damage_on_hit_hp': [0.] * 4,
                'supported': [True] * 4, 'reasons': [[], [], [], []]}
    from battle_predictions import damage_profiles
    return _prediction_values(damage_profiles(battle, attacker, target, move, **kwargs))


def _priority(battle, mon, move, side, bench):
    from battle_predictions import move_priority
    return float(move_priority(battle, mon, move, side=side, bench=bench))


def _has_field(battle, field):
    return any(to_id_str(str(_get(key, 'name', key))) == field
               for key in (_get(battle, 'fields', {}) or {}))


@prediction_scope
def describe_tactical(battle, usage_path=None, *, own_sets=None):
    """Return display-ready records; slot numbers match all numeric matrices.

    Bench Pokemon are possible replacements, not additional simultaneous targets.
    A preview-only opponent has selected=False until public battle events reveal
    participation. Priority is reported per candidate move, separately from speed.
    """
    from battle_predictions import damage_profiles, speed_profiles, spread_damage_profiles, is_spread_move
    own, opponent = public_teams(battle)
    known_sets = [_known_set(own_sets, mon) for mon in own]
    forecast_own = [_forecast_mon(mon, known_sets[i]) for i, mon in enumerate(own)]
    forecast_opponent = [_forecast_mon(mon) for mon in opponent]
    prediction_battle = _ForecastBattle(battle, own, opponent, forecast_own, forecast_opponent)
    usage = load_move_usage(str(usage_path) if usage_path else None)
    teams = {'own': own, 'opponent': opponent}
    forecasts = {'own': forecast_own, 'opponent': forecast_opponent}
    switches = list(_get(battle, 'available_switches', []) or [])
    selected_own = {species_id(mon) for slot in switches for mon in (slot or [])}
    selected_own.update(species_id(mon) for mon in _active(battle, 'own') if mon is not None)
    request_mons = ((_get(battle, 'last_request', {}) or {}).get('side', {}) or {}).get('pokemon', [])
    own_selection_known = bool(request_mons and len(request_mons) <= 4 and not _get(battle, 'teampreview', False))
    if own_selection_known:
        selected_own.update(to_id_str(entry.get('details', '').split(',')[0]) for entry in request_mons)
    records = {'profiles': [list(profile) for profile in PROFILES],
               'damage_semantics': 'expected_hp_with_accuracy',
               'usage_source': usage.get('source', {}), 'own': [], 'opponent': [],
               'outgoing': [], 'incoming': [],
               'trick_room': _has_field(battle, 'trickroom')}
    records['assumptions'] = {
        'own_nature_iv': 'Use explicitly supplied own-team nature and IVs; otherwise neutral nature and 31 IVs.',
        'opponent_nature_iv': 'Always assume neutral nature and 31 IVs; opposing private set metadata is not consulted.',
        'ev_profiles': 'Vary only each relevant stat between 0 and 252 EVs; do not allocate 252 EVs to every stat simultaneously.',
        'bench': 'Evaluate a replacement in the current public board; entry events and future choices are not fully simulated.',
    }
    records['missing_usage_species'] = sorted({species_id(mon) for mon in own + opponent
                                              if species_id(mon) not in usage['pokemon']})
    for side, team in teams.items():
        active = _active(battle, side)
        revealed = set(species_id(mon) for mon in (_get(battle, 'opponent_team', {}) or {}).values())
        revealed.update(species_id(mon) for mon in _active(battle, 'opponent') if mon is not None)
        for slot in range(TEAM_SIZE):
            mon = team[slot] if slot < len(team) else None
            is_active = mon is not None and any(mon is member or species_id(mon) == species_id(member)
                                              for member in active if member is not None)
            predictions = speed_profiles(prediction_battle, forecasts[side][slot], side=side, bench=not is_active) if mon is not None else []
            records[side].append({'species': species_id(mon), 'slot': slot, 'present': mon is not None,
                                  'active': is_active,
                                  'selected': bool(is_active or (species_id(mon) in revealed)) if side == 'opponent'
                                              else bool(mon is not None and (species_id(mon) in selected_own or _get(mon, 'fainted', False))),
                                  'selection_known': bool(species_id(mon) in revealed) if side == 'opponent'
                                                     else bool(own_selection_known or species_id(mon) in selected_own or _get(mon, 'fainted', False)),
                                  'fainted': bool(_get(mon, 'fainted', False)),
                                  'known': bool(mon is not None and (side == 'own' or species_id(mon) in revealed)),
                                  'hp_known': _hp_known(mon),
                                  'hp_full_assumed': bool(mon is not None and not _hp_known(mon)),
                                  'item_known': bool(_get(mon, 'item') and to_id_str(str(_get(mon, 'item'))) not in ('unknownitem', 'none')),
                                  'ability_known': bool(_get(mon, 'ability') and to_id_str(str(_get(mon, 'ability'))) not in ('unknown', 'none')),
                                  'usage_covered': species_id(mon) in usage['pokemon'],
                                  'nature_iv_known': bool(side == 'own' and slot < len(known_sets) and known_sets[slot]),
                                  'speed': [float(pred.value) for pred in predictions] if predictions else [0., 0.],
                                  'speed_supported': [bool(pred.supported) for pred in predictions] if predictions else [False, False],
                                  'speed_reasons': [list(pred.reasons) for pred in predictions] if predictions else [[], []]})

    all_mons = records['own'] + records['opponent']
    reverse = records['trick_room']
    for mon in all_mons:
        mon['speed_rank_all'] = []
        mon['speed_rank_active'] = []
        for profile in range(2):
            rank = 1 + sum((other['speed'][profile] < mon['speed'][profile] if reverse
                            else other['speed'][profile] > mon['speed'][profile])
                           for other in all_mons if other['present'] and not other['fainted'])
            active_rank = 1 + sum((other['speed'][profile] < mon['speed'][profile] if reverse
                                  else other['speed'][profile] > mon['speed'][profile])
                                 for other in all_mons if other['active'] and not other['fainted'])
            mon['speed_rank_all'].append(rank if mon['present'] and not mon['fainted'] else 0)
            mon['speed_rank_active'].append(active_rank if mon['active'] and not mon['fainted'] else 0)

    available = list(_get(battle, 'available_moves', []) or [])
    active = _active(battle, 'own')
    for slot in range(2):
        attacker = active[slot] if slot < len(active) else None
        moves = list(available[slot] or []) if slot < len(available) else []
        slot_records = []
        for index in range(4):
            move = moves[index] if index < len(moves) else None
            predicted_attacker = next((forecast_own[i] for i, mon in enumerate(own)
                                       if mon is attacker or species_id(mon) == species_id(attacker)), attacker)
            record = {'move_id': _get(move, 'id', ''), 'present': _alive(attacker) and move is not None,
                      'damaging': _damaging(move),
                      'spread': bool(attacker is not None and move is not None and is_spread_move(prediction_battle, predicted_attacker, move)),
                      'priority': 0., 'targets': []}
            if record['present']:
                record['priority'] = _priority(prediction_battle, predicted_attacker, move, 'own', False)
                for target_slot, target in enumerate(forecast_opponent):
                    prediction = _damage_record(prediction_battle, predicted_attacker, target, move, attacker_side='own',
                                                defender_side='opponent', defender_bench=not records['opponent'][target_slot]['active'])
                    record['targets'].append({'species': species_id(target), 'slot': target_slot,
                                              'present': _alive(target),
                                              **prediction})
                if record['spread']:
                    spread = [spread_damage_profiles(prediction_battle, predicted_attacker, move, attacker_side='own',
                                                      attack_ev=atk, defense_ev=defense) for atk, defense in PROFILES]
                    record['spread_damage'] = {key: [float(getattr(pred, key)) for pred in spread]
                                               for key in ('enemy_hp', 'ally_hp', 'net_hp')}
            slot_records.append(record)
        records['outgoing'].append(slot_records)

    for opponent_slot, attacker in enumerate(forecast_opponent):
        entries = usage['pokemon'].get(species_id(attacker), {}).get('moves', [])[:TOP_MOVES]
        move_records = []
        for entry in entries:
            move = _move(entry['id'])
            attacker_bench = not records['opponent'][opponent_slot]['active']
            record = {'move_id': entry['id'], 'name': entry.get('name', entry['id']),
                      'usage_percent': float(entry['usage_percent']), 'present': _alive(attacker),
                      'damaging': _damaging(move),
                      'priority': _priority(prediction_battle, attacker, move, 'opponent', attacker_bench), 'targets': []}
            for target_slot, target in enumerate(forecast_own):
                prediction = _damage_record(prediction_battle, attacker, target, move, attacker_side='opponent',
                                            defender_side='own', attacker_bench=attacker_bench,
                                            defender_bench=not records['own'][target_slot]['active'])
                record['targets'].append({'species': species_id(target), 'slot': target_slot,
                                          'present': _alive(target),
                                          **prediction})
            move_records.append(record)
        records['incoming'].append(move_records)

    before = np.zeros((12, 12, 3), dtype=np.float32)
    for i, first in enumerate(all_mons):
        for j, second in enumerate(all_mons):
            if i == j or not first['present'] or not second['present'] or first['fainted'] or second['fainted']:
                continue
            for profile in range(2):
                diff = np.sign(second['speed'][profile] - first['speed'][profile] if reverse
                               else first['speed'][profile] - second['speed'][profile])
                before[i, j, profile] = diff
            # A nonzero third channel means the order survives different EV
            # assumptions for the two Pokemon; zero includes ties/overlap.
            first_range, second_range = sorted(first['speed']), sorted(second['speed'])
            certain = 1 if first_range[0] > second_range[1] else -1 if first_range[1] < second_range[0] else 0
            before[i, j, 2] = -certain if reverse else certain
    records['speed_order'] = before
    return records


@TIMINGS.timed('tactical_observation')
def tactical_features(battle, usage_path=None, *, own_sets=None):
    return encode_tactical(describe_tactical(battle, usage_path, own_sets=own_sets))


def encode_tactical(records):
    out = np.zeros(TACTICAL_DIM, dtype=np.float32)
    mons = records['own'] + records['opponent']
    for index, mon in enumerate(mons):
        start = index * MON_DIM
        out[start:start + MON_DIM] = [mon['present'], mon['active'], mon['selected'], mon['fainted'],
                                     *mon['speed_supported'], *(value / SPEED_SCALE for value in mon['speed']),
                                     *(value / 12 for value in mon['speed_rank_all']),
                                     *(value / 4 for value in mon['speed_rank_active']),
                                     mon['known'], mon['hp_known'], mon['item_known'], mon['ability_known'],
                                     mon['selection_known'], mon['usage_covered'], mon['nature_iv_known']]
    start = MONS_DIM
    for slot in range(2):
        for index in range(4):
            record = records['outgoing'][slot][index]
            base = start + (slot * 4 + index) * OUT_MOVE_DIM
            out[base:base + 4] = [record['present'], record['damaging'], record['spread'],
                                 (record['priority'] + 7) / 14 if record['present'] else 0]
            for target in record['targets']:
                offset = base + 4 + target['slot'] * 5
                valid = record['present'] and target['present']
                out[offset:offset + 5] = [*(value / HP_SCALE if valid else 0 for value in target['damage_hp']),
                                          valid and all(target['supported'])]
            spread = record.get('spread_damage')
            if spread:
                offset = base + 4 + 6 * 5
                out[offset:offset + 12] = [value / HP_SCALE for key in ('enemy_hp', 'ally_hp', 'net_hp')
                                          for value in spread[key]]
    start += OUTGOING_DIM
    for opponent_slot, entries in enumerate(records['incoming']):
        for rank, record in enumerate(entries):
            base = start + (opponent_slot * TOP_MOVES + rank) * THREAT_MOVE_DIM
            out[base:base + 5] = [record['present'], record['damaging'], record['usage_percent'] / 100,
                                 (record['priority'] + 7) / 14,
                                 all(all(target['supported']) for target in record['targets'])]
            for target in record['targets']:
                offset = base + 5 + target['slot'] * 5
                valid = record['present'] and target['present']
                out[offset:offset + 5] = [*(value / HP_SCALE if valid else 0 for value in target['damage_hp']),
                                          valid and all(target['supported'])]
    out[-ORDER_DIM:] = records['speed_order'].reshape(-1)
    if not np.isfinite(out).all():
        raise ValueError('Non-finite tactical forecast; refusing to silently train on invalid data')
    return out


def selection_tactical_features(tensor):
    """Per-own-Pokemon tensor view; preserves species/role permutation symmetry."""
    mons = tensor[:, :MONS_DIM].reshape(-1, 12, MON_DIM)[:, :6]
    start = MONS_DIM + OUTGOING_DIM
    incoming = tensor[:, start:start + INCOMING_DIM].reshape(-1, 6, TOP_MOVES, THREAT_MOVE_DIM)
    targets = incoming[:, :, :, 5:].reshape(-1, 6, TOP_MOVES, 6, 5)
    target_features = targets.permute(0, 3, 1, 2, 4).reshape(-1, 6, 6 * TOP_MOVES * 5)
    # torch.cat is imported lazily: encoding observations itself needs no torch.
    import torch
    return torch.cat((mons, target_features), dim=-1)
