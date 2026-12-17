"""Public, per-slot decision evidence for an optional quality score head.

Risk values are soft forecasts, never server legality. In particular, full HP
at selection does not imply that a slower recovery move will fail. Historical
move hypotheses and uncertain speed/item/ability information remain uncertain.
"""
from collections import OrderedDict
from functools import lru_cache
import numpy as np
from poke_env.data import GenData, to_id_str
from poke_env.environment import Move
from quality_layout import *
from action_tactics import describe_slot_actions
from battle_predictions import (actual_own_profile, damage_profiles, move_priority,
                                predict_speed, speed_profiles, prediction_scope, is_spread_move)
from strategy_observation import describe_strategy
from tactical_observation import _forecast_mon, _get, species_id, public_teams
from opponent_beliefs import _public_mon

_CACHE=OrderedDict()
_HEALS={'recover','roost','slackoff','softboiled','milkdrink','synthesis','moonlight',
        'morningsun','shoreup','healorder','rest','lifedew','junglehealing','lunarblessing'}
_ALLY_HEALS={'pollenpuff','healpulse','floralhealing'}
_DEFENSIVE_SETUP={'calmmind','bulkup','irondefense','acidarmor','cosmicpower',
                  'stockpile','quiverdance','coil','amnesia','defendorder'}
_SETUP={'nastyplot','swordsdance','dragondance','agility','rockpolish','growth',
        'shellsmash','bellydrum','tailglow','workup','geomancy'}|_DEFENSIVE_SETUP
_BENEFIT_TYPES={'justified':{'dark'},'rattled':{'dark','ghost','bug'},
                'watercompaction':{'water'},'steamengine':{'fire','water'},
                'thermalexchange':{'fire'}}


def _id(value):
    return to_id_str(str(_get(value,'name',value) or ''))


def _alive(mon):
    return mon is not None and not bool(_get(mon,'fainted',False)) and _get(mon,'current_hp_fraction',1.) != 0


def _fraction(mon):
    if not _alive(mon):return 0.
    try:return max(0.,min(1.,float(_get(mon,'current_hp_fraction',1.) or 0.)))
    except (TypeError,ValueError):return 1.


def _slots(battle,name):
    return (list(_get(battle,name,()) or ())+[None,None])[:2]


def _freeze(value):
    if isinstance(value,dict):return tuple(sorted((str(k),_freeze(v)) for k,v in value.items()))
    if isinstance(value,(list,tuple)):return tuple(_freeze(v) for v in value)
    if isinstance(value,(int,float,str,bool,type(None))):return value
    return _id(value)


@lru_cache(maxsize=1024)
def _move(move):
    return Move(move,gen=9)


class _Board:
    def __init__(self,battle,own,foe):
        self.original=battle;self.active_pokemon=own;self.opponent_active_pokemon=foe
    def __getattr__(self,name):return _get(self.original,name)


def _support_risk(board,actor,target,move,predictions):
    """Exempt only bounded, single-hit, surviving, useful known triggers.

    Repeated or large Stamina hits are not treated as free synergy. Returned
    risk stays soft for a possible trigger; ordinary harmful targeting is 1.
    """
    amount=max(float(p.fraction) for p in predictions)
    if amount<=0:return 0.,'no_direct_ally_damage'
    ability,item=_id(_get(target,'ability')),_id(_get(target,'item'))
    kind=_id(_get(move,'type'))
    boosts=_get(target,'boosts',{}) or {}
    possible=ability=='stamina' or kind in _BENEFIT_TYPES.get(ability,set()) or item=='weaknesspolicy'
    if not possible:
        if ability in {'weakarmor','angerpoint','berserk','windpower','electromorphosis'}:
            return .7,'known_possible_trigger_not_proven_useful'
        return 1.,'nonbeneficial_direct_ally_attack'
    on_hit=max(float(p.fraction)/max(float(p.accuracy),.001) for p in predictions)
    maximum=on_hit/.925
    minimum=min(float(p.fraction)/max(float(p.accuracy),.001) for p in predictions)*.85/.925
    certain_ko=all(p.supported and p.accuracy>=1 for p in predictions) and minimum>=_fraction(target)
    if certain_ko:return 1.,'ally_ko_cannot_preserve_trigger_value'
    if maximum>=_fraction(target) or maximum>.10 or float(_get(move,'expected_hits',1) or 1)>1:
        return .9,'large_multihit_or_lethal_trigger_risk'
    if not all(p.supported and p.accuracy>=1 for p in predictions):
        return .7,'trigger_damage_or_hit_uncertain'
    stat='def' if ability in {'stamina','watercompaction'} else 'spe' if ability in {'rattled','steamengine'} else 'atk'
    if item=='weaknesspolicy':
        useful=any(_id(_get(m,'category')) in {'physical','special'} for m in (_get(target,'moves',{}) or {}).values())
        try:weak=target.damage_multiplier(_get(move,'type'))>1
        except (AttributeError,TypeError,ValueError):
            from battle_predictions import _type_multiplier
            weak=_type_multiplier(target,_id(_get(move,'type')),move)>1
        possible=bool(weak and useful)
        useful_stats=[]
        categories={_id(_get(m,'category')) for m in (_get(target,'moves',{}) or {}).values()}
        if 'physical' in categories:useful_stats.append('atk')
        if 'special' in categories:useful_stats.append('spa')
        if useful_stats and all(float(boosts.get(s,0))>=6 for s in useful_stats):
            return 1.,'all_used_weakness_policy_stats_already_capped'
        if useful_stats and any(float(boosts.get(s,0))>0 for s in useful_stats):
            return .7,'repeated_trigger_is_not_free_synergy'
        stat=useful_stats[0] if useful_stats else 'atk'
    if not possible:return 1.,'known_trigger_does_not_match_this_hit'
    if float(boosts.get(stat,0))>=6:return 1.,'trigger_stat_already_capped'
    if float(boosts.get(stat,0))>0:return .7,'repeated_trigger_is_not_free_synergy'
    if stat=='spe' and any(_id(k)=='trickroom' for k in (_get(board,'fields',{}) or {})):
        return .8,'speed_trigger_under_trick_room_not_provably_helpful'
    if stat=='atk' and item!='weaknesspolicy' and not any(_id(_get(m,'category'))=='physical' for m in (_get(target,'moves',{}) or {}).values()):
        return .7,'attack_trigger_without_known_physical_followup'
    return 0.,'first_small_nonlethal_known_trigger'


@prediction_scope
def describe_quality(battle, *, own_sets=None, flow=None, memory=None, decision_memory=None):
    memory=memory if memory is not None else decision_memory
    request=_get(battle,'last_request') or _get(battle,'_last_request') or {}
    if bool(_get(battle,'teampreview',False)) or any(_get(battle,'force_switch',()) or ()) or any(request.get('forceSwitch',()) or ()):
        return dict(features=np.zeros((2,27,QUALITY_WIDTH),dtype=np.float32),slot_mapping=None,reasons={},
                    assumptions=('preview_and_forced_requests_have_no_quality_bias',))
    strategy=describe_strategy(battle,own_sets=own_sets,flow=flow)
    mapping=describe_slot_actions(battle)
    try:facts=memory.facts(battle) if memory is not None else {}
    except (AttributeError,KeyError,TypeError,ValueError):facts={}
    stamp=(id(strategy['features']),_freeze(facts),tuple(tuple((r['kind'],r['move_id'],r['target'],r['switch_species'],r['valid']) for r in row) for row in mapping))
    cached=_CACHE.get(id(battle))
    if cached and cached[0] is battle and cached[1]==stamp:
        _CACHE.move_to_end(id(battle));return dict(cached[2])
    active=_slots(battle,'active_pokemon');foes=_slots(battle,'opponent_active_pokemon')
    own,unused=public_teams(battle);own_index={species_id(mon):i for i,mon in enumerate(own)}
    stats={}
    for entry in (request.get('side',{}) or {}).get('pokemon',()):
        stats[_id(entry.get('details','').split(',')[0])]=entry.get('stats',{})
    actual=[actual_own_profile(mon,(own_sets or {}).get(species_id(mon)),stats=stats.get(species_id(mon))) if mon is not None else None for mon in active]
    for slot,profile in enumerate(actual):
        eligible=(list(facts.get('slots',()) or ())+[{},{}])[slot].get('fake_out_eligible')
        if profile is not None and isinstance(eligible,bool):profile.first_turn=eligible
    beliefs={r['species']:r for r in strategy.get('opponent_beliefs',{}).get('opponent',())}
    public=[_public_mon(mon,beliefs.get(species_id(mon),{})) if mon is not None else None for mon in foes]
    board=_Board(battle,actual,public)
    values=np.zeros((2,27,QUALITY_WIDTH),dtype=np.float32);reasons={}
    incoming={}
    for row in strategy.get('incoming_actual',()):
        incoming.setdefault(row['own_index'],[]).append(row)
    switch_rows={(r['slot'],r['candidate']):r for r in strategy.get('switches',())}
    incoming_cache={};damage_cache={}
    def incoming_summary(target_slot,healer_slot,move):
        key=(target_slot,healer_slot,move.id)
        if key in incoming_cache:return incoming_cache[key]
        target_index=own_index.get(species_id(active[target_slot]));rows=incoming.get(target_index,())
        maxima=[0.,0.];before=[0.,0.];certain=True;seen=[False,False]
        own_speed=predict_speed(board,actual[healer_slot]).value
        own_priority=move_priority(board,actual[healer_slot],move)
        reverse=any(_id(k)=='trickroom' for k in (_get(board,'fields',{}) or {}))
        for row in rows:
            enemy_slot=row['enemy_slot'];enemy=public[enemy_slot]
            if not _alive(enemy):continue
            seen[enemy_slot]=True
            amount=max(0.,sum(float(p)*w for p,w in zip(row['damage_fraction'],beliefs.get(species_id(enemy),{}).get('attack_weights',(.5,.5)))))
            maxima[enemy_slot]=max(maxima[enemy_slot],amount)
            if amount<=0:continue
            belief=beliefs.get(species_id(enemy),{});known=bool(belief.get('item_known') and belief.get('ability_known'))
            try:
                enemy_move=_move(row['move']);priority=move_priority(board,enemy,enemy_move,side='opponent')
                speeds=speed_profiles(board,enemy,side='opponent')
                known=known and all(p.supported for p in speeds) and all(row.get('supported',()))
                if not known:prob=1.
                elif priority!=own_priority:prob=float(priority>own_priority)
                else:
                    # Unknown nature is not measured; widen the two references.
                    lower=min(p.value for p in speeds)*.9;upper=max(p.value for p in speeds)*1.1
                    prob=float(lower<=own_speed) if reverse else float(upper>=own_speed)
                before[enemy_slot]=max(before[enemy_slot],amount*prob)
                certain=certain and known
            except (AttributeError,KeyError,TypeError,ValueError):
                before[enemy_slot]=max(before[enemy_slot],amount);certain=False
        for i,enemy in enumerate(public):
            if _alive(enemy) and not seen[i]:certain=False
        result=dict(total=sum(maxima),before=sum(before),certain=certain)
        incoming_cache[key]=result;return result
    def predictions(slot,move,target_side,target_slot):
        key=(slot,move.id,target_side,target_slot)
        if key not in damage_cache:
            target=(actual if target_side=='own' else public)[target_slot]
            damage_cache[key]=damage_profiles(board,actual[slot],target,move,defender_side=target_side)
        return damage_cache[key]
    for slot in range(2):
        actor=actual[slot]
        for action,descriptor in enumerate(mapping[slot]):
            if not descriptor['valid']:continue
            row=values[slot,action];row[0]=1.;row[10]=_fraction(actor)
            notes=[]
            if descriptor['kind']=='switch':
                row[2]=1.;record=switch_rows.get((slot,descriptor['switch_species']))
                if record and record.get('legal'):
                    row[15]=float(np.tanh(record.get('utility_vs_stay',0.)))
                else:notes.append('switch_forecast_unknown')
            elif descriptor['kind']=='move' and _alive(actor):
                row[1]=1.;move=(_slots(battle,'available_moves')[slot] or ())[descriptor['move_index']]
                category=_id(_get(move,'category'));row[6:9]=[category=='physical',category=='special',category=='status']
                target=descriptor['target'];kind=_id(_get(move,'deduced_target',_get(move,'target','')))
                spread=is_spread_move(board,actor,move)
                own_target=None;enemy_target=None
                if target in (-1,-2):
                    own_target=-target-1;row[5 if own_target==slot else 4]=1.;row[9]=_fraction(actual[own_target])
                elif target in (1,2):
                    enemy_target=target-1;row[3]=1.;row[9]=_fraction(public[enemy_target])
                elif kind=='self':row[5]=1.;row[9]=_fraction(actor)
                elif kind in {'allyside','allyteam','allies'}:row[4:6]=1.;row[9]=_fraction(actor)
                elif spread or kind in {'alladjacentfoes','alladjacent','all','randomnormal'}:
                    row[3]=float(any(_alive(x) for x in public));row[9]=min((_fraction(x) for x in public if _alive(x)),default=0.)
                    if kind in {'alladjacent','all'}:row[4]=float(_alive(actual[1-slot]))
                data=GenData.from_gen(9).moves.get(move.id,{})
                if category in {'physical','special'}:
                    ally_slot=own_target if own_target is not None and own_target!=slot else 1-slot if spread and kind in {'alladjacent','all'} else None
                    if ally_slot is not None and _alive(actual[ally_slot]) and move.id not in _ALLY_HEALS:
                        preds=predictions(slot,move,'own',ally_slot)
                        risk,reason=_support_risk(board,actor,actual[ally_slot],move,preds)
                        if spread and risk==1.:
                            enemy_damage=sum(max(p.fraction for p in predictions(slot,move,'opponent',i)) for i,x in enumerate(public) if _alive(x))
                            if enemy_damage>0:risk=min(.9,max(p.fraction for p in preds))
                        row[11]=risk;notes.append(reason)
                    if enemy_target is not None and _alive(public[enemy_target]) and not spread:
                        preds=predictions(slot,move,'opponent',enemy_target)
                        if move.id != 'endeavor' and all(p.supported and not p.effective and p.hp==0 for p in preds):
                            row[14]=1.;notes.append('known_public_attack_immunity')
                    if spread:
                        targets=[i for i,x in enumerate(public) if _alive(x)]
                        if targets and all(all(p.supported and not p.effective and p.hp==0 for p in predictions(slot,move,'opponent',i)) for i in targets):
                            row[14]=1.;notes.append('all_current_enemy_targets_publicly_immune')
                if move.id in {'fakeout','firstimpression'}:
                    eligible=(list(facts.get('slots',()) or ())+[{},{}])[slot].get('fake_out_eligible')
                    if eligible is False:row[14]=1.;notes.append('known_entry_turn_condition_failure')
                if move.id=='tailwind' and any(_id(k)=='tailwind' for k in (_get(battle,'side_conditions',{}) or {})):
                    row[14]=1.;notes.append('tailwind_already_active')
                boosts=data.get('boosts') or {}
                if kind=='self' and boosts and all(float((_get(actor,'boosts',{}) or {}).get(stat,0))>=6 for stat,amount in boosts.items() if amount>0) and all(amount>0 for amount in boosts.values()):
                    row[14]=1.;notes.append('all_self_boosts_already_capped')
                heal_target=own_target if own_target is not None else slot
                is_heal=(move.id in _HEALS or move.id in _ALLY_HEALS and own_target is not None)
                if is_heal and kind != 'allies' and _alive(actual[heal_target]):
                    summary=incoming_summary(heal_target,slot,move);hp=_fraction(actual[heal_target])
                    if hp>=1.-1e-6:
                        row[12]=.15 if summary['before']>0 else .9 if summary['certain'] else .35
                        notes.append('full_hp_but_damage_before_heal_possible' if summary['before']>0 else 'full_hp_no_forecast_damage_before_heal')
                    else:
                        heal=data.get('heal') or (1,2)
                        fraction=heal[0]/max(1,heal[1]) if isinstance(heal,(list,tuple)) and len(heal)==2 else .5
                        row[12]=.5*max(0.,min(1.,(fraction-(1-hp)-summary['before'])/max(fraction,.001)))
                if move.id in _SETUP:
                    summary=incoming_summary(slot,slot,move);hp=_fraction(actor)
                    if summary['before']>=hp and hp>0:row[13]=.95 if summary['certain'] else .75
                    elif summary['total']>=hp and hp>0:row[13]=.8 if summary['certain'] else .6
                    if move.id in _DEFENSIVE_SETUP:row[13]*=.5
                    if row[13]>0:notes.append('setup_may_not_survive_public_worst_case_incoming_not_certain_future')
            if notes:reasons[(slot,action)]=tuple(notes)
    immutable=np.frombuffer(values.tobytes(),dtype=np.float32).reshape(values.shape)
    record=dict(features=immutable,slot_mapping=mapping,reasons=reasons,
        assumptions=('quality_is_soft_evidence_not_action_legality','full_hp_at_selection_is_not_a_known_heal_failure',
                     'public_or_historical_incoming_is_a_worst_case_not_opponent_choice',
                     'small_known_trigger_exception_requires_nonlethal_single_hit_and_uncapped_followup',
                     'no_opponent_private_stats_nature_evs_or_requests'))
    _CACHE[id(battle)]=(battle,stamp,record,strategy['features']);_CACHE.move_to_end(id(battle))
    while len(_CACHE)>32:_CACHE.popitem(last=False)
    return dict(record)


def quality_features(battle, **kwargs):
    return describe_quality(battle,**kwargs)['features'].reshape(QUALITY_DIM).copy()


def quality_fixed_prior(features):
    values=np.asarray(features,dtype=np.float32)
    if values.shape[-1:]==(QUALITY_DIM,):values=values.reshape(values.shape[:-1]+(2,27,QUALITY_WIDTH))
    scores=values@np.asarray(QUALITY_PRIOR_WEIGHTS,dtype=np.float32)
    joint=scores[...,0,:,None]+scores[...,1,None,:]
    return np.clip(joint.reshape(joint.shape[:-2]+(729,)),-QUALITY_PRIOR_LIMIT,QUALITY_PRIOR_LIMIT)
def quality_constraint_mask(features, legal_mask):
    values=np.asarray(features,dtype=np.float32)
    if values.shape[-1:]==(QUALITY_DIM,):values=values.reshape(values.shape[:-1]+(2,27,QUALITY_WIDTH))
    risk=(values[...,11]>=.99)|(values[...,14]>=.99)
    bad=(risk[...,0,:,None]|risk[...,1,None,:]).reshape(risk.shape[:-2]+(729,))
    legal=np.asarray(legal_mask,dtype=bool)
    safe=legal&~bad
    return np.where(safe.any(axis=-1,keepdims=True),safe,legal)
