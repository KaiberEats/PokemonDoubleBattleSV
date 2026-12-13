"""Soft tactical evidence for every canonical doubles action; never a ban list.

Four independent 0/252 relevant-stat EV envelopes are shared with
battle_predictions. KO features are thresholds of expected damage in those
envelopes, NOT calibrated probabilities. Opposing moves/items/abilities mean
only what poke-env exposes on the calling player's public perspective objects.
Unknown enemy priority defaults to zero and is labelled. Opponent future
choices, switching, weather entry events, redirection and secondary effects are
not fully simulated. Current-field disruption is a possibility warning only.
"""
from collections import OrderedDict
from types import MappingProxyType

import numpy as np
from poke_env.data import to_id_str

from battle_predictions import damage_profiles, is_spread_move, move_priority, prediction_scope, speed_profiles
from tactical_observation import _forecast_mon, _get, _known_set, species_id

FEATURE_VERSION = 'action_tactics_v1'
FEATURE_NAMES = ('enemy_damage', 'ally_damage', 'enemy_ko', 'overkill',
                 'preemptive_ko', 'setup_stop', 'known_immunity', 'repeat_immunity',
                 'redundant_tailwind', 'fake_out_condition', 'protect_failure_risk',
                 'field_loss_risk', 'unsupported', 'priority_advantage',
                 'target_concentration', 'spread_utility')
FEATURE_DIM = ACTION_FEATURE_DIM = len(FEATURE_NAMES)
ACTION_TACTICS_DIM = 729 * FEATURE_DIM
PRIOR_WEIGHTS = (.4, -1., .9, -.15, .6, .25, -1., -.6,
                 -.8, -.8, -.3, -.2, -.1, .1, .05, .2)
MAX_PRIOR_ABS = 4.0
_SETUP = {'tailwind', 'trickroom', 'swordsdance', 'nastyplot', 'calmmind',
          'quiverdance', 'bulkup', 'dragondance', 'coil', 'irondefense',
          'agility', 'substitute', 'geomancy'}
_PROTECT = {'protect', 'detect', 'spikyshield', 'banefulbunker', 'silktrap',
            'burningbulwark', 'kingsshield', 'obstruct'}
_TERRAIN_DEPENDENT = {'expandingforce', 'grassyglide', 'terrainpulse', 'risingvoltage', 'psyblade'}
_WEATHER_DEPENDENT = {'weatherball', 'solarbeam', 'solarblade', 'electroshot', 'hydrosteam'}
_TERRAIN_CLEAR = {'icespinner', 'defog', 'steelroller'}
_WEATHER_CHANGE = {'raindance', 'sunnyday', 'sandstorm', 'snowscape', 'chillyreception'}
_CACHE = OrderedDict()


def _id(value):
    return to_id_str(str(_get(value, 'name', value) or ''))


def _ids(mapping):
    return {_id(key) for key in (mapping or {})}


def _alive(mon):
    return mon is not None and not bool(_get(mon, 'fainted', False))


def _slots(battle, name):
    return (list(_get(battle, name, []) or []) + [None, None])[:2]


def _fraction(mon):
    try:
        return max(0., min(1., float(_get(mon, 'current_hp_fraction', 1.)))) if _alive(mon) else 0.
    except (ValueError, TypeError):
        return 1. if _alive(mon) else 0.


def describe_slot_actions(battle):
    """Describe exactly the IDs used by action_mapper, without prediction work.

    Targets retain Showdown's absolute codes: own a/b=-1/-2, auto=0,
    opposing a/b=1/2. A descriptor is present even for unavailable candidates.
    """
    from action_mapper import _decode_slot_action, _slot_order
    result = []
    active = _slots(battle, 'active_pokemon')
    for slot in range(2):
        descriptors = []
        for slot_action in range(27):
            kind, index, target = _decode_slot_action(slot_action)
            record = dict(slot=slot, slot_action=slot_action, kind=kind,
                          move_index=index if kind == 'move' else None,
                          move_id=None, target=target, switch_index=index if kind == 'switch' else None,
                          switch_species=None, actor_species=species_id(active[slot]), valid=False)
            try:
                order = _slot_order(battle, slot, slot_action)
                record['valid'] = True
                if kind == 'move':
                    record['move_id'] = _id(_get(order.order, 'id', ''))
                elif kind == 'switch':
                    record['switch_species'] = species_id(order.order)
            except (ValueError, IndexError, AttributeError, KeyError, TypeError):
                pass
            descriptors.append(record)
        result.append(tuple(descriptors))
    return tuple(result)


class _Board:
    def __init__(self, original, own, opposing):
        self.original = original
        self.active_pokemon, self.opponent_active_pokemon = own, opposing

    def __getattr__(self, name):
        return _get(self.original, name)


def _freeze(value):
    if isinstance(value, dict):
        return tuple(sorted((str(key), _freeze(item)) for key, item in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return _id(value)


def _mon_stamp(mon):
    if mon is None:
        return None
    return (species_id(mon), _get(mon, 'level'), _fraction(mon), bool(_get(mon, 'fainted', False)),
            _id(_get(mon, 'ability')), _id(_get(mon, 'item')), _id(_get(mon, 'status')),
            tuple(_id(kind) for kind in (_get(mon, 'types', ()) or ())),
            _id(_get(mon, 'type_1')), _id(_get(mon, 'type_2')),
            _freeze(_get(mon, 'boosts', {})), _freeze(_get(mon, 'effects', {})),
            tuple(_id(key) for key in (_get(mon, 'moves', {}) or {})), _get(mon, 'first_turn'))


def _memory_facts(memory, battle):
    if memory is not None:
        try:
            return memory.facts(battle)
        except (AttributeError, KeyError, TypeError):
            pass
    return {}


def _before(board, attacker, defender, own_priority, enemy_priority):
    if own_priority != enemy_priority:
        return np.full(4, float(own_priority > enemy_priority))
    a = [p.value for p in speed_profiles(board, attacker)]
    b = [p.value for p in speed_profiles(board, defender, side='opponent')]
    reverse = 'trickroom' in _ids(_get(board, 'fields', {}))
    return np.array([.5 if x == y else float(x < y if reverse else x > y)
                     for x, y in ((a[0], b[0]), (a[0], b[1]), (a[1], b[0]), (a[1], b[1]))])


def _empty_record(mapping=None):
    return dict(features=np.zeros((729, FEATURE_DIM), dtype=np.float32),
                slot_mapping=mapping, mapping=mapping, reasons={},
                assumptions=('preview_and_forced_replacements_have_zero_tactical_prior',))


@prediction_scope
def describe_action_tactics(battle, *, memory=None, own_sets=None):
    """Return per-action evidence with a bounded, single-request result cache."""
    if bool(_get(battle, 'teampreview', False)) or any(_get(battle, 'force_switch', []) or []):
        return _empty_record()
    own_original = _slots(battle, 'active_pokemon')
    enemy_original = _slots(battle, 'opponent_active_pokemon')
    facts = _memory_facts(memory, battle)
    available = _slots(battle, 'available_moves')
    stamp = (_get(battle, 'turn', 0), tuple(_mon_stamp(mon) for mon in own_original + enemy_original),
             tuple(tuple(_id(_get(move, 'id', '')) for move in (row or [])) for row in available),
             _freeze(_get(battle, 'fields', {})), _freeze(_get(battle, 'weather', {})),
             _freeze(_get(battle, 'side_conditions', {})), _freeze(_get(battle, 'opponent_side_conditions', {})),
             _freeze(own_sets), _freeze(facts), id(_get(battle, 'last_request')),
             tuple(tuple(species_id(mon) for mon in row or []) for row in _slots(battle, 'available_switches')))
    key = id(battle)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] is battle and cached[1] == stamp:
        _CACHE.move_to_end(key)
        return cached[2]
    mapping = describe_slot_actions(battle)
    own = [_forecast_mon(mon, _known_set(own_sets, mon)) for mon in own_original]
    opposing = [_forecast_mon(mon) for mon in enemy_original]
    board = _Board(battle, own, opposing)
    damage_cache = {}

    def damage(slot, move, target_side, target_slot, spread_count=1):
        cache_key = (slot, _id(move.id), target_side, target_slot, spread_count)
        if cache_key not in damage_cache:
            target = (opposing if target_side == 'opponent' else own)[target_slot]
            if not _alive(target):
                damage_cache[cache_key] = (np.zeros(4), False, 'missing_target')
            elif not _get(own[slot], 'base_stats') or not _get(target, 'base_stats'):
                damage_cache[cache_key] = (np.zeros(4), False, 'unknown_prediction')
            else:
                try:
                    predictions = damage_profiles(board, own[slot], target, move,
                        defender_side=target_side, spread_targets=spread_count)
                    values = np.array([min(4., max(0., p.fraction)) for p in predictions])
                    supported = all(p.supported for p in predictions)
                    category = _id(_get(move, 'category'))
                    reason = ('status' if category == 'status' else
                              'unsupported:' + ','.join(sorted({r for p in predictions for r in p.reasons})) if not supported else
                              'damage' if values.any() else 'known_zero')
                    damage_cache[cache_key] = (values, supported, reason)
                except (ValueError, TypeError, KeyError, AttributeError):
                    damage_cache[cache_key] = (np.zeros(4), False, 'unknown_prediction')
        return damage_cache[cache_key]

    enemy_count = max(1, sum(_alive(mon) for mon in opposing))
    target_hp = np.array([_fraction(mon) for mon in opposing])
    # Work is bounded by 2 slots x available moves x actual targets, independent
    # of the 729 joint combinations. Joint features below use array operations.
    enemy_damage = np.zeros((2, 27, 2, 4))
    ally_damage = np.zeros((2, 27, 4))
    before = np.zeros((2, 27, 2, 4))
    before_setup = np.zeros_like(before)
    simple = np.zeros((2, 27, FEATURE_DIM))
    spread_flag = np.zeros((2, 27), dtype=bool)
    reasons = {}
    enemy_known = [list((_get(mon, 'moves', {}) or {}).values()) if mon is not None else []
                   for mon in enemy_original]
    opponent_priority_unknown = []
    ordinary_priority, setup_priority = [], []
    for j, enemy in enumerate(opposing):
        known_attack = [move_priority(board, enemy, move, side='opponent') for move in enemy_known[j]
                        if _id(_get(move, 'category')) in ('physical', 'special')]
        known_setup = [move_priority(board, enemy, move, side='opponent') for move in enemy_known[j]
                       if _id(_get(move, 'id')) in _SETUP]
        ordinary_priority.append(max(known_attack, default=0))
        setup_priority.append(max(known_setup) if known_setup else None)
        if _alive(enemy) and not known_attack:
            opponent_priority_unknown.append(j)
    slot_facts = list(facts.get('slots', [])) if isinstance(facts, dict) else []
    for slot, descriptors in enumerate(mapping):
        for descriptor in descriptors:
            action = descriptor['slot_action']
            if descriptor['kind'] != 'move' or not descriptor['valid'] or not _alive(own[slot]):
                continue
            move = available[slot][descriptor['move_index']]
            move_id, target_code = descriptor['move_id'], descriptor['target']
            category = _id(_get(move, 'category'))
            is_damage = category in ('physical', 'special')
            spread = is_spread_move(board, own[slot], move)
            spread_flag[slot, action] = spread
            priority = move_priority(board, own[slot], move)
            known = slot_facts[slot] if slot < len(slot_facts) else {}
            eligible = known.get('fake_out_eligible', _get(own_original[slot], 'first_turn'))
            condition_failure = move_id in {'fakeout', 'firstimpression'} and eligible is False
            if condition_failure:
                simple[slot, action, 9] = 1.
            if move_id == 'tailwind' and 'tailwind' in _ids(_get(board, 'side_conditions', {})):
                simple[slot, action, 8] = 1.
            if move_id in _PROTECT:
                probability = known.get('protect_success_probability')
                if probability is None and known.get('protect_streak') is not None:
                    probability = (1. / 3.) ** max(0, int(known['protect_streak']))
                if probability is not None:
                    simple[slot, action, 10] = 1. - min(1., max(0., probability))
            target_kind = _id(_get(move, 'deduced_target', _get(move, 'target', '')))
            if spread:
                enemy_targets = [j for j, target in enumerate(opposing) if _alive(target)]
                ally_targets = [j for j, target in enumerate(own) if _alive(target) and j != slot] if target_kind in {'alladjacent', 'all'} else []
            else:
                enemy_targets = [target_code - 1] if target_code in (1, 2) else []
                ally_targets = [-target_code - 1] if target_code in (-1, -2) else []
            spread_count = len(enemy_targets) + len(ally_targets) if spread else 1
            diagnostics = []
            unsupported = []
            immune_targets, repeated_immune_targets = [], []
            for target_slot in enemy_targets:
                values, supported, reason = damage(slot, move, 'opponent', target_slot, spread_count)
                if condition_failure:
                    values, reason = np.zeros(4), 'known_condition_failure'
                enemy_damage[slot, action, target_slot] = values if is_damage else 0.
                diagnostics.append(dict(side='opponent', slot=target_slot,
                    species=species_id(enemy_original[target_slot]), reason=reason,
                    supported=bool(supported), damage=tuple(map(float, values))))
                if is_damage:
                    unsupported.append(not supported)
                    known_immune = False
                    if supported and not values.any() and _alive(opposing[target_slot]) and not condition_failure:
                        priority_blocked = priority > 0 and (
                            'psychicterrain' in _ids(_get(board, 'fields', {}))
                            or any(_id(_get(enemy, 'ability')) in {'armortail', 'queenlymajesty', 'dazzling'}
                                   for enemy in opposing if enemy is not None))
                        protected = 'protect' in _ids(_get(opposing[target_slot], 'effects', {}))
                        if move_id == 'endeavor' or priority_blocked:
                            diagnostics[-1]['reason'] = 'known_condition_failure'
                        elif protected:
                            diagnostics[-1]['reason'] = 'known_protect_block'
                        else:
                            diagnostics[-1]['reason'] = 'known_immunity'
                            known_immune = True
                    immune_targets.append(known_immune)
                    repeated = False
                    if known_immune and memory is not None:
                        try:
                            repeated = bool(memory.repeats(battle, own_original[slot], move_id, enemy_original[target_slot]))
                        except (AttributeError, TypeError, ValueError, KeyError):
                            pass
                    repeated_immune_targets.append(repeated)
                    before[slot, action, target_slot] = _before(board, own[slot], opposing[target_slot], priority, ordinary_priority[target_slot])
                    if setup_priority[target_slot] is not None:
                        before_setup[slot, action, target_slot] = _before(board, own[slot], opposing[target_slot], priority, setup_priority[target_slot])
            # A spread attack can remain useful when another target is immune.
            # Classify each actual target above, but penalize the whole move only
            # when every current enemy target is a supported, known immunity.
            # Allied immunities neither cancel nor create this enemy penalty.
            if immune_targets and all(immune_targets):
                simple[slot, action, 6] = 1.
                simple[slot, action, 7] = float(any(repeated_immune_targets))
            for target_slot in ally_targets:
                values, supported, reason = damage(slot, move, 'own', target_slot, spread_count)
                helpful = move_id == 'pollenpuff'
                if is_damage and not helpful and target_slot != slot:
                    ally_damage[slot, action] += values
                diagnostics.append(dict(side='own', slot=target_slot, species=species_id(own_original[target_slot]),
                    reason='helpful_ally_healing' if helpful else reason, supported=bool(supported), damage=tuple(map(float, values))))
            simple[slot, action, 12] = float(np.mean(unsupported)) if unsupported else 0.
            if enemy_targets and is_damage:
                useful = [j for j in enemy_targets if enemy_damage[slot, action, j].any()]
                simple[slot, action, 13] = float(np.mean(before[slot, action, useful])) if useful else 0.
            # Warning from disclosed moves only. Do not claim the opponent will
            # choose the move, hit, or succeed; keep its prior weight small.
            fields = _ids(_get(board, 'fields', {}))
            needed_terrain = {'expandingforce': 'psychicterrain', 'grassyglide': 'grassyterrain',
                              'risingvoltage': 'electricterrain', 'psyblade': 'electricterrain'}
            terrain_present = (bool(fields & {'psychicterrain', 'grassyterrain', 'electricterrain', 'mistyterrain'})
                               if move_id == 'terrainpulse' else needed_terrain.get(move_id) in fields)
            dependent = bool((move_id in _TERRAIN_DEPENDENT and terrain_present)
                             or (move_id in _WEATHER_DEPENDENT and _ids(_get(board, 'weather', {}))))
            if dependent:
                risks = []
                for enemy_slot, known_moves in enumerate(enemy_known):
                    if not _alive(opposing[enemy_slot]):
                        continue
                    for known_move in known_moves:
                        known_id = _id(_get(known_move, 'id'))
                        removes = (move_id in _TERRAIN_DEPENDENT and known_id in _TERRAIN_CLEAR
                                   or move_id in _WEATHER_DEPENDENT and known_id in _WEATHER_CHANGE)
                        if removes:
                            order = _before(board, own[slot], opposing[enemy_slot], priority,
                                            move_priority(board, opposing[enemy_slot], known_move, side='opponent'))
                            risks.append(float(np.mean(1. - order)))
                simple[slot, action, 11] = max(risks, default=0.)
            reasons[(slot, action)] = tuple(diagnostics)
    left = np.arange(729) // 27
    right = np.arange(729) % 27
    d0, d1 = enemy_damage[0, left], enemy_damage[1, right]
    total = d0 + d1
    present = target_hp > 0
    hp = target_hp[None, :, None]
    ko = (total >= hp) & present[None, :, None]
    features = (simple[0, left] + simple[1, right]) / 2.
    features[:, 0] = np.minimum(total, hp).sum(axis=(1, 2)) / (4. * enemy_count)
    features[:, 1] = (ally_damage[0, left] + ally_damage[1, right]).mean(axis=1) / 2.
    features[:, 2] = ko.sum(axis=(1, 2)) / (4. * enemy_count)
    features[:, 3] = np.maximum(0., total - hp).sum(axis=(1, 2)) / (4. * enemy_count)
    first_ko, second_ko = d0 >= hp, d1 >= hp
    first_ko &= present[None, :, None]
    second_ko &= present[None, :, None]
    for column, order_array in ((4, before), (5, before_setup)):
        a, b = order_array[0, left], order_array[1, right]
        own_ko = np.maximum(first_ko * a, second_ko * b)
        combined_ko = ko & ~first_ko & ~second_ko
        value = np.maximum(own_ko, combined_ko * np.minimum(a, b))
        features[:, column] = value.sum(axis=(1, 2)) / (4. * enemy_count)
    useful_focus = ko & (d0 > 0) & (d1 > 0) & ~first_ko & ~second_ko
    features[:, 14] = useful_focus.sum(axis=(1, 2)) / (4. * enemy_count)
    spread_damage = d0 * spread_flag[0, left, None, None] + d1 * spread_flag[1, right, None, None]
    spread_ally = (ally_damage[0, left] * spread_flag[0, left, None]
                   + ally_damage[1, right] * spread_flag[1, right, None])
    features[:, 15] = spread_damage.sum(axis=(1, 2)) / (4. * enemy_count) - spread_ally.mean(axis=1) / 2.
    features = np.nan_to_num(features, nan=0., posinf=1., neginf=-1.)
    features[:, :15] = np.clip(features[:, :15], 0., 1.)
    features[:, 15] = np.clip(features[:, 15], -1., 1.)
    features = np.frombuffer(features.astype(np.float32).tobytes(), dtype=np.float32).reshape(729, FEATURE_DIM)
    immutable_mapping = tuple(tuple(MappingProxyType(dict(descriptor)) for descriptor in row) for row in mapping)
    immutable_reasons = MappingProxyType({key: tuple(MappingProxyType(dict(item)) for item in row)
                                         for key, row in reasons.items()})
    record = dict(features=features, slot_mapping=immutable_mapping, mapping=immutable_mapping, reasons=immutable_reasons,
                  opponent_priority_unknown=tuple(opponent_priority_unknown),
                  assumptions=('all_legal_actions_retained', 'expected_damage_ev_envelopes_not_ko_probability',
                    'only_publicly_disclosed_opposing_moves', 'unknown_enemy_priority_assumed_zero',
                    'opponent_switches_redirection_and_entry_events_not_simulated',
                    'current_field_disruption_is_possible_not_certain', 'conditional_damage_may_be_unsupported'))
    record = MappingProxyType(record)
    _CACHE[key] = (battle, stamp, record)
    _CACHE.move_to_end(key)
    while len(_CACHE) > 64:
        _CACHE.popitem(last=False)
    return record


def encode_action_tactics(battle, *, memory=None, own_sets=None):
    return describe_action_tactics(battle, memory=memory, own_sets=own_sets)['features'].reshape(ACTION_TACTICS_DIM).copy()


def soft_action_prior(features, strength=1.):
    """NumPy equivalent of the bounded prior used by the PPO integration."""
    values = np.asarray(features, dtype=np.float32).reshape(-1, 729, FEATURE_DIM)
    prior = np.clip(values @ np.asarray(PRIOR_WEIGHTS), -MAX_PRIOR_ABS, MAX_PRIOR_ABS) * float(strength)
    return prior[0] if np.asarray(features).ndim <= 2 else prior
