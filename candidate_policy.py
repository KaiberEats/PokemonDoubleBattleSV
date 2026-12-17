"""Shared move/target scoring over canonical actions, without duplicating move metadata.

The compact quality block binds existing move metadata to each canonical
action. Its presence/target flags also keep unsupported choices separate from
known failures. This is a residual on the trained policy, initialized to zero.
"""
import torch
from torch import nn

from config import (PRE_RICH_OBS_DIM, ACTION_TACTICS_OFFSET,
                    PRE_STRATEGY_OBS_DIM, QUALITY_OFFSET)
from rich_observation import HISTORY_DIM, TIMER_DIM, DYNAMIC_MOVE_DIM
from quality_layout import (QUALITY_WIDTH, QUALITY_PRIOR_WEIGHTS,
                            QUALITY_PRIOR_LIMIT)


class CandidatePolicy(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.move_encoder = nn.Sequential(nn.Linear(DYNAMIC_MOVE_DIM, 16), nn.Tanh())
        self.slot_encoder = nn.Sequential(nn.Linear(QUALITY_WIDTH + 16, 32), nn.Tanh())
        self.context_encoder = nn.Sequential(nn.Linear(hidden_dim, 32), nn.Tanh())
        self.joint_encoder = nn.Sequential(nn.Linear(112, 64), nn.Tanh())
        self.score = nn.Linear(64, 1)
        nn.init.zeros_(self.score.weight)
        nn.init.zeros_(self.score.bias)
        actions = torch.arange(729)
        slot_actions = torch.arange(27)
        self.register_buffer('left', actions // 27, persistent=False)
        self.register_buffer('right', actions % 27, persistent=False)
        self.register_buffer('move_index', ((slot_actions - 1) // 5).clamp(0, 3), persistent=False)
        self.register_buffer('is_move', ((slot_actions >= 1) & (slot_actions <= 20)), persistent=False)
        self.register_buffer('prior_weights', torch.tensor(QUALITY_PRIOR_WEIGHTS, dtype=torch.float32), persistent=False)

    def quality(self, obs):
        return torch.nan_to_num(obs[:, QUALITY_OFFSET:].reshape(-1, 2, 27, QUALITY_WIDTH),
                                nan=0., posinf=2., neginf=-2.)

    def forward(self, obs, context):
        quality = self.quality(obs)
        offset = PRE_RICH_OBS_DIM + HISTORY_DIM + TIMER_DIM
        moves = obs[:, offset:offset + 8 * DYNAMIC_MOVE_DIM].reshape(-1, 2, 4, DYNAMIC_MOVE_DIM)
        encoded = self.move_encoder(moves[:, :, self.move_index]) * self.is_move[None, None, :, None]
        slots = self.slot_encoder(torch.cat((quality, encoded), dim=-1))
        tactics = obs[:, ACTION_TACTICS_OFFSET:PRE_STRATEGY_OBS_DIM].reshape(-1, 729, 16)
        joined = torch.cat((slots[:, 0, self.left], slots[:, 1, self.right], tactics,
                            self.context_encoder(context)[:, None].expand(-1, 729, -1)), dim=-1)
        residual = self.score(self.joint_encoder(joined)).squeeze(-1)
        prior_slots = (quality * self.prior_weights).sum(-1)
        prior = (prior_slots[:, 0, self.left] + prior_slots[:, 1, self.right]).clamp(
            -QUALITY_PRIOR_LIMIT, QUALITY_PRIOR_LIMIT)
        present = (quality[:, :, :, 0] > .5).any(dim=-1).any(dim=-1)
        return (residual + prior) * present[:, None]

    def risk_mask(self, obs, legal):
        """Mark avoidable probability mass; this never changes legal actions."""
        quality = self.quality(obs)
        risky_slot = (quality[:, :, :, 11] >= .99) | (quality[:, :, :, 14] >= .99)
        risky = risky_slot[:, 0, self.left] | risky_slot[:, 1, self.right]
        risky &= legal
        has_alternative = (legal & ~risky).any(-1)
        return risky & has_alternative[:, None]
