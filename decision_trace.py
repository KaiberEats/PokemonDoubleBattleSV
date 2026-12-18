"""Compact evidence for first-turn and suspicious choices, without extra inference."""
import json
from pathlib import Path
from threading import RLock
import numpy as np
from config import QUALITY_OFFSET,ACTION_TACTICS_OFFSET,PRE_STRATEGY_OBS_DIM
from quality_layout import QUALITY_FIELDS,QUALITY_WIDTH

_LOCK=RLock()

def record_decision(path,battle,observation,action,legal):
    request=getattr(battle,'last_request',None) or getattr(battle,'_last_request',{}) or {}
    if any(request.get('forceSwitch',())) or any(getattr(battle,'force_switch',()) or ()):return False
    q=np.asarray(observation)[QUALITY_OFFSET:].reshape(2,27,QUALITY_WIDTH)
    ids=divmod(int(action),27)
    chosen=[q[slot,index] for slot,index in enumerate(ids)]
    opposing=list(getattr(battle,'opponent_active_pokemon',()) or ())
    missing=not any(x is not None and not getattr(x,'fainted',False) for x in opposing)
    turn=int(getattr(battle,'turn',0))
    suspect=missing or any(row[14]>.5 or row[11]>.5 or row[12]>.5 for row in chosen)
    if turn!=1 and not suspect:return False
    from action_tactics import describe_slot_actions
    mapping=describe_slot_actions(battle)
    row=dict(battle=battle.battle_tag,turn=turn,rqid=request.get('rqid'),
        missing_opponent_active=missing,action=int(action),legal_count=int(np.asarray(legal).sum()),
        opponent=[None if mon is None else dict(species=getattr(mon,'species',None),
            hp=getattr(mon,'current_hp_fraction',None),fainted=bool(getattr(mon,'fainted',False))) for mon in opposing],
        choices=[dict(mapping[slot][index]) for slot,index in enumerate(ids)],
        quality=[dict(zip(QUALITY_FIELDS,map(float,values))) for values in chosen],
        joint_tactics=list(map(float,np.asarray(observation)[ACTION_TACTICS_OFFSET:PRE_STRATEGY_OBS_DIM].reshape(729,16)[int(action)])))
    target=Path(path)
    with _LOCK:
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    return True
