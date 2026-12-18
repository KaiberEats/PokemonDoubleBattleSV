"""Opt-in PPO mini-batches with a rollback guard on actual policy change.

Advantages/returns are computed once over complete episodes before shuffling.
Preview and battle advantages are normalized separately over the whole rollout,
not per mini-batch. Singleton groups retain their advantage. Every accepted step
is bounded against the same frozen pre-update categorical policy, including
changes caused by value, auxiliary, or risk losses. This is a trust-region guard
on observed states; it is not a claim about unseen states or eventual win rate.
"""
from copy import deepcopy
import math

import numpy as np
import torch
from torch import nn


def _positive(value, name, *, zero=False):
    number = float(value)
    if not math.isfinite(number) or number < 0 or (number == 0 and not zero):
        raise ValueError(f"{name} must be finite and {'nonnegative' if zero else 'positive'}")
    return number


def _categorical(logits, mask):
    # Identical sanitization and legal-action support to PPOAgent.act. Empty
    # supports are invalid training records and are rejected before this call.
    logits = torch.nan_to_num(logits, nan=0., posinf=1e6, neginf=-1e6)
    return torch.distributions.Categorical(logits=logits.masked_fill(~mask, -1e9))


def _snapshot(agent):
    return ({key: value.detach().clone() for key, value in agent.net.state_dict().items()},
            deepcopy(agent.opt.state_dict()))


def _restore(agent, saved):
    agent.net.load_state_dict(saved[0])
    agent.opt.load_state_dict(saved[1])
    agent.opt.zero_grad(set_to_none=True)


def _tensor(value, name, device, *, dtype=torch.float32):
    result = torch.as_tensor(np.asarray(value), dtype=dtype, device=device)
    if not torch.isfinite(result).all():
        raise ValueError(f"Non-finite {name}; refusing to update")
    return result


def update_minibatches(agent, buf):
    """Update ``agent`` in place and return/set ``last_update_metrics``.

    Only PPOAgent.update's opt-in branch calls this helper. Rejected steps restore
    both model weights and Adam state; previous accepted steps remain in place.
    The guard checks both phases separately as well as their aggregate KL so a
    small preview fraction cannot hide a large selection-policy change.
    """
    count = len(buf)
    metrics = dict(samples=count, updates_accepted=0, updates_attempted=0,
        early_stop=False, stop_reason=None, approximate_kl=0., preview_kl=0.,
        battle_kl=0., kl_guard=0., attempted_kl=0., clip_fraction=0., entropy=0.,
        policy_loss=0., value_loss=0., auxiliary_loss=0., risk_loss=0.,
        auxiliary_labels=0, gradient_norm=0., preview_rows=0, battle_rows=0,
        damage_rank_loss=0., damage_rank_pairs=0, preview_entropy=0.,
        advantage_normalization="separate_preview_battle_full_rollout",
        kl_estimator="exact_categorical_on_rollout_states")
    agent.last_update_metrics = metrics
    if not count:
        return metrics
    cfg, device = agent.cfg, agent.device
    batch_size = int(getattr(cfg, 'mini_batch_size', 0))
    if batch_size <= 0:
        raise ValueError("mini_batch_size must be positive in the opt-in update helper")
    epochs = int(cfg.epochs)
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    kl_batch = int(getattr(cfg, 'kl_batch_size', 128))
    if kl_batch <= 0:
        raise ValueError("kl_batch_size must be positive")
    target = _positive(getattr(cfg, 'target_kl', .02), 'target_kl')
    clip = _positive(cfg.clip_eps, 'clip_eps')
    grad_limit = _positive(cfg.max_grad_norm, 'max_grad_norm')
    value_coef = _positive(cfg.value_coef, 'value_coef', zero=True)
    entropy_coef = _positive(cfg.entropy_coef, 'entropy_coef', zero=True)
    auxiliary_coef = _positive(getattr(cfg, 'auxiliary_coef', .05), 'auxiliary_coef', zero=True)
    risk_coef = _positive(getattr(cfg, 'quality_loss_coef', .1), 'quality_loss_coef', zero=True)
    rank_coef = _positive(getattr(cfg, 'damage_rank_coef', 0.), 'damage_rank_coef', zero=True)
    preview_entropy_coef = getattr(cfg, 'preview_entropy_coef', None)
    if preview_entropy_coef is not None:
        preview_entropy_coef = _positive(preview_entropy_coef, 'preview_entropy_coef', zero=True)
    value_clip = getattr(cfg, 'value_clip_eps', None)
    if value_clip is not None:
        value_clip = _positive(value_clip, 'value_clip_eps')
    fields = ('obs', 'actions', 'logprobs', 'rewards', 'dones', 'values', 'action_masks',
              'aux_targets', 'aux_masks')
    if any(len(getattr(buf, key)) != count for key in fields):
        raise ValueError("Rollout fields have inconsistent lengths")
    obs = _tensor(buf.obs, 'observations', device)
    if obs.ndim != 2:
        raise ValueError("Observations must have shape [samples, features]")
    action_values = _tensor(buf.actions, 'actions', device)
    if action_values.ndim != 1 or not torch.equal(action_values, action_values.round()):
        raise ValueError("Actions must be integer IDs")
    actions = action_values.long()
    old_logprobs = _tensor(buf.logprobs, 'old action log probabilities', device)
    rewards = _tensor(buf.rewards, 'rewards', device)
    old_values = _tensor(buf.values, 'rollout values', device)
    dones = _tensor(buf.dones, 'episode boundaries', device)
    if any(value.ndim != 1 for value in (old_logprobs, rewards, old_values, dones)):
        raise ValueError("Rollout scalars must be one-dimensional")
    if not ((dones == 0) | (dones == 1)).all() or dones[-1] != 1:
        raise ValueError("Mini-batch updates require complete episodes ending with done=True")
    mask_values = _tensor(buf.action_masks, 'action masks', device)
    if mask_values.ndim != 2 or not ((mask_values == 0) | (mask_values == 1)).all():
        raise ValueError("Action masks must be a two-dimensional boolean array")
    masks = mask_values.bool()
    if not masks.any(dim=-1).all():
        raise ValueError("Empty legal-action mask in rollout")
    if ((actions < 0) | (actions >= masks.shape[1])).any():
        raise ValueError("Action ID outside the policy action dimension")
    if not masks.gather(1, actions[:, None]).all():
        raise ValueError("Stored action was illegal under its rollout mask")
    aux_targets = _tensor(buf.aux_targets, 'auxiliary targets', device)
    aux_masks = _tensor(buf.aux_masks, 'auxiliary masks', device)
    if (aux_targets.ndim != 2 or aux_masks.shape != aux_targets.shape
            or not ((aux_masks == 0) | (aux_masks == 1)).all()
            or ((aux_targets < 0) | (aux_targets > 1)).any()):
        raise ValueError("Auxiliary targets/masks must have matching [samples, labels] binary-mask shapes")
    metrics['auxiliary_labels'] = int(aux_masks.sum().item())
    from config import LEGACY_OBS_DIM
    preview_index = int(getattr(cfg, 'preview_obs_index', LEGACY_OBS_DIM))
    preview = obs[:, preview_index] > .5 if 0 <= preview_index < obs.shape[1] else torch.zeros(count, device=device, dtype=torch.bool)
    metrics['preview_rows'] = int(preview.sum().item())
    metrics['battle_rows'] = count - metrics['preview_rows']

    # Freeze the full legal distribution before any gradient/optimizer change.
    # Chunking keeps the 729-action network's inference tensors bounded.
    references = []
    with torch.no_grad():
        for first in range(0, count, kl_batch):
            last = min(count, first + kl_batch)
            logits, _ = agent.net(obs[first:last])
            if logits.shape != masks[first:last].shape:
                raise ValueError("Policy logits and rollout action masks have different shapes")
            references.append(_categorical(logits, masks[first:last]).logits.detach().clone())
        reference = torch.cat(references)
        recorded_reference = reference.gather(1, actions[:, None]).squeeze(1)
        if not torch.allclose(recorded_reference, old_logprobs, rtol=0., atol=1e-4):
            discrepancy = float((recorded_reference - old_logprobs).abs().max().item())
            raise ValueError(f"Stored log probabilities disagree with the frozen rollout policy (max {discrepancy:.6g})")

    # GAE is never recomputed after shuffling or after changing the value model.
    advantage_array, returns_array = agent.compute_gae(buf.rewards, buf.dones, buf.values)
    advantages = _tensor(advantage_array, 'GAE advantages', device)
    returns = _tensor(returns_array, 'GAE returns', device)
    if advantages.shape != (count,) or returns.shape != (count,):
        raise ValueError("GAE output must have one entry per rollout row")
    for group in (preview, ~preview):
        if int(group.sum()) > 1:
            values = advantages[group]
            advantages[group] = (values - values.mean()) / (values.std(unbiased=False) + 1e-8)

    @torch.no_grad()
    def policy_metrics():
        divergences, entropies, clipped = [], [], []
        for first in range(0, count, kl_batch):
            last = min(count, first + kl_batch)
            logits, _ = agent.net(obs[first:last])
            current = _categorical(logits, masks[first:last])
            old = reference[first:last]
            divergences.append((old.exp() * (old - current.logits)).sum(-1).clamp_min(0.))
            ratios = torch.exp(current.log_prob(actions[first:last]) - old_logprobs[first:last])
            clipped.append(((ratios - 1.).abs() > clip).float())
            entropies.append(current.entropy())
        divergence = torch.cat(divergences)
        if not torch.isfinite(divergence).all():
            return None
        overall = float(divergence.mean().item())
        preview_kl = float(divergence[preview].mean().item()) if preview.any() else 0.
        battle_kl = float(divergence[~preview].mean().item()) if (~preview).any() else 0.
        return dict(approximate_kl=overall, preview_kl=preview_kl, battle_kl=battle_kl,
                    kl_guard=max(overall, preview_kl, battle_kl),
                    clip_fraction=float(torch.cat(clipped).mean().item()),
                    entropy=float(torch.cat(entropies).mean().item()),
                    preview_entropy=float(torch.cat(entropies)[preview].mean().item()) if preview.any() else 0.)

    weighted = dict(policy_loss=0., value_loss=0., auxiliary_loss=0., risk_loss=0., damage_rank_loss=0., gradient_norm=0.)
    accepted_samples = 0
    stop = False
    for _epoch in range(epochs):
        order = torch.randperm(count, device=device)
        for first in range(0, count, batch_size):
            indices = order[first:first + batch_size]
            logits, values, predictions = agent.net.forward_with_aux(obs[indices], actions[indices])
            if predictions.shape != aux_targets[indices].shape or values.shape != (len(indices),):
                raise ValueError("Network value/auxiliary prediction shapes do not match rollout labels")
            distribution = _categorical(logits, masks[indices])
            logprobs = distribution.log_prob(actions[indices])
            ratio = torch.exp(logprobs - old_logprobs[indices])
            policy_loss = -torch.min(ratio * advantages[indices],
                ratio.clamp(1. - clip, 1. + clip) * advantages[indices]).mean()
            losses = (returns[indices] - values).square()
            if value_clip is not None:
                clipped_values = old_values[indices] + (values - old_values[indices]).clamp(-value_clip, value_clip)
                losses = torch.maximum(losses, (returns[indices] - clipped_values).square())
            value_loss = losses.mean()
            known = aux_masks[indices]
            auxiliary_loss = (nn.functional.binary_cross_entropy_with_logits(predictions,
                aux_targets[indices], reduction='none') * known).sum() / known.sum().clamp_min(1.)
            risk_loss = logits.sum() * 0.
            if risk_coef and hasattr(agent.net, 'soft_risk_loss'):
                risk_loss = agent.net.soft_risk_loss(obs[indices], logits, masks[indices])
            entropies = distribution.entropy()
            entropy = entropies.mean()
            entropy_bonus = entropy_coef * entropy
            if preview_entropy_coef is not None:
                entropy_bonus = entropy_bonus + (preview_entropy_coef-entropy_coef)*(entropies*preview[indices]).mean()
            rank_loss = logits.sum()*0.
            rank_pairs = 0
            if rank_coef:
                from damage_ranking import damage_ranking_loss
                rank_loss,rank_pairs = damage_ranking_loss(obs[indices],logits,masks[indices])
            loss = (policy_loss + value_coef * value_loss - entropy_bonus
                    + auxiliary_coef * auxiliary_loss + risk_coef * risk_loss + rank_coef * rank_loss)
            metrics['updates_attempted'] += 1
            if loss.ndim != 0 or not torch.isfinite(loss):
                metrics.update(early_stop=True, stop_reason='non_finite_loss')
                stop = True
                break
            agent.opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(agent.net.parameters(), grad_limit)
            if not torch.isfinite(norm):
                agent.opt.zero_grad(set_to_none=True)
                metrics.update(early_stop=True, stop_reason='non_finite_gradient')
                stop = True
                break
            saved = _snapshot(agent)
            try:
                agent.opt.step()
                parameters_finite = all(torch.isfinite(parameter).all() for parameter in agent.net.parameters())
                after = policy_metrics() if parameters_finite else None
            except Exception:
                _restore(agent, saved)
                metrics.update(early_stop=True, stop_reason='optimizer_step_exception')
                raise
            if after is None or after['kl_guard'] > target:
                _restore(agent, saved)
                metrics.update(early_stop=True, stop_reason='target_kl' if after is not None else 'non_finite_step',
                               attempted_kl=after['kl_guard'] if after is not None else None)
                stop = True
                break
            metrics.update(after)
            metrics['updates_accepted'] += 1
            metrics['damage_rank_pairs'] += rank_pairs
            accepted_samples += len(indices)
            for key, value in (('policy_loss', policy_loss), ('value_loss', value_loss),
                               ('auxiliary_loss', auxiliary_loss), ('risk_loss', risk_loss), ('damage_rank_loss',rank_loss), ('gradient_norm', norm)):
                weighted[key] += float(value.detach().item()) * len(indices)
        if stop:
            break
    if accepted_samples:
        metrics.update({key: value / accepted_samples for key, value in weighted.items()})
    # In the zero-accepted-step case report actual final policy diagnostics too.
    final = policy_metrics()
    if final is not None:
        metrics.update(final)
    agent.opt.zero_grad(set_to_none=True)
    agent.last_update_metrics = metrics
    return metrics
