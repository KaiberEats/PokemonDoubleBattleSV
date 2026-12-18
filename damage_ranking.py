"""Conservative on-policy auxiliary comparisons, using existing public forecasts.

Compare attacks by the SAME actor at the SAME explicit enemy target, keeping
its partner's action identical. Status, switching, automatic/ally targets,
uncertain predictions, friendly damage and field-disruption cases are excluded.
Moves that spread dynamically use their existing total enemy damage forecast.
Forecasts are detached labels, not new observations, rewards or legality bans.
"""
import torch
from torch.nn import functional as F
from config import OBS_DIM, ACTION_TACTICS_OFFSET, PRE_STRATEGY_OBS_DIM, QUALITY_OFFSET, LEGACY_OBS_DIM
from quality_layout import QUALITY_WIDTH


def damage_ranking_loss(obs, logits, legal, *, minimum_gain=.075, margin=.2):
    zero=logits.sum()*0.
    if obs.shape[-1] != OBS_DIM or logits.shape[-1] != 729:
        return zero,0
    batch=len(obs)
    evidence=obs[:,ACTION_TACTICS_OFFSET:PRE_STRATEGY_OBS_DIM].detach().reshape(batch,27,27,16)
    quality=obs[:,QUALITY_OFFSET:].detach().reshape(batch,2,27,QUALITY_WIDTH)
    scores=logits.reshape(batch,27,27)
    support=legal.reshape(batch,27,27)
    numerator=zero;count=0
    for slot in range(2):
        # [batch, unchanged partner action, this actor's action, features]
        table=evidence.transpose(1,2) if slot==0 else evidence
        values=scores.transpose(1,2) if slot==0 else scores
        masks=support.transpose(1,2) if slot==0 else support
        for target_index in (3,4):
            ids=torch.arange(4,device=obs.device)*5+1+target_index
            features=table[:,:,ids]
            q=quality[:,slot,ids]
            eligible=((q[:,:,0]>.5)&(q[:,:,1]>.5)&(q[:,:,3]>.5)
                      &((q[:,:,6]+q[:,:,7])>.5)&(q[:,:,4]<.5)&(q[:,:,5]<.5)
                      &(q[:,:,11]<.01))[:,None,:]
            safe=(eligible&(obs[:,LEGACY_OBS_DIM]<=.5)[:,None,None]&masks[:,:,ids]&(features[:,:,:,12]<=1e-6)
                  &(features[:,:,:,1]<=1e-6)&(features[:,:,:,11]<=1e-6))
            damage=features[:,:,:,0];ko=features[:,:,:,2]
            # Axis -2 is the better attack, axis -1 the worse attack.
            pairs=(safe[:,:,:,None]&safe[:,:,None,:]
                   &(damage[:,:,:,None]-damage[:,:,None,:]>minimum_gain)
                   &(damage[:,:,:,None]>=1.5*damage[:,:,None,:]+1e-6)
                   &(ko[:,:,:,None]>=ko[:,:,None,:])
                   &(features[:,:,:,4,None]>=features[:,:,None,:,4])
                   &((features[:,:,:,13,None]-features[:,:,None,:,13]).abs()<1e-6))
            n=int(pairs.sum().item())
            if n:
                selected=values[:,:,ids]
                difference=selected[:,:,:,None]-selected[:,:,None,:]
                numerator=numerator+F.softplus(margin-difference)[pairs].sum()
                count+=n
    return (numerator/count if count else zero),count
