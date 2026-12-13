import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from config import (ACTION_DIM, OBS_DIM, LEGACY_OBS_DIM, SPECIES_OBS_DIM, SPECIES_FEATURE_DIM,
                    ACTION_TACTICS_OFFSET, PRE_ACTION_TACTICS_OBS_DIM, PRE_STRATEGY_OBS_DIM, PPOConfig)
from action_tactics import FEATURE_DIM
from ppo import PPOAgent, ActorCritic, RolloutBuffer


class ActionTacticsPolicyTests(unittest.TestCase):
    def agent(self, strength=1.):
        with patch("ppo.torch.cuda.is_available", return_value=False):
            return PPOAgent(PPOConfig(hidden_dim=16, epochs=1, action_tactics_strength=strength))

    def old_checkpoint(self, path):
        torch.manual_seed(91)
        reference = ActorCritic(hidden_dim=16, tactics_strength=0.).eval()
        x = torch.randn(2, OBS_DIM) * .1
        x[:, ACTION_TACTICS_OFFSET:] = 0
        x[:, LEGACY_OBS_DIM] = torch.tensor([0., 1.])
        x[:, LEGACY_OBS_DIM+1:SPECIES_OBS_DIM].reshape(2,12,SPECIES_FEATURE_DIM)[:,:,0] = 1
        state = {key: value.clone() for key, value in reference.state_dict().items()}
        state["body.0.weight"] = state["body.0.weight"][:, :PRE_ACTION_TACTICS_OBS_DIM].clone()
        state.pop("tactics.weight")
        torch.save(state, path)
        with torch.no_grad():
            return x, reference(x)

    def test_old_real_schema_baseline_preserves_battle_and_preview_and_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"old.pt"
            x, expected = self.old_checkpoint(path)
            before = hashlib.sha256(path.read_bytes()).digest()
            agent = self.agent(0.)
            agent.load(path)
            x[:, ACTION_TACTICS_OFFSET:] = torch.rand(2, OBS_DIM-ACTION_TACTICS_OFFSET)
            with torch.no_grad():
                for left, right in zip(agent.net(x), expected):
                    torch.testing.assert_close(left, right)
            self.assertEqual(agent.net.body[0].weight[:, ACTION_TACTICS_OFFSET:].count_nonzero(),0)
            self.assertEqual(agent.net.tactics.weight.count_nonzero(),0)
            self.assertEqual(before,hashlib.sha256(path.read_bytes()).digest())

    def test_soft_prior_does_not_ban_a_legal_action_and_learned_correction_trains(self):
        agent = self.agent()
        for parameter in agent.net.parameters():
            parameter.data.zero_()
        obs = np.zeros(OBS_DIM,dtype=np.float32)
        candidates = obs[ACTION_TACTICS_OFFSET:PRE_STRATEGY_OBS_DIM].reshape(ACTION_DIM,FEATURE_DIM)
        candidates[1,6] = 1.  # known immunity: soft penalty only
        candidates[2,0] = .5
        mask=np.zeros(ACTION_DIM,dtype=np.bool_)
        mask[[1,2]]=True
        tensor=torch.tensor(obs)[None]
        logits,value=agent.net(tensor)
        self.assertLess(logits[0,1],logits[0,2])
        dist=torch.distributions.Categorical(logits=logits.masked_fill(~torch.tensor(mask)[None],-1e9))
        self.assertGreater(dist.probs[0,1].item(),0.)
        buf=RolloutBuffer()
        for action,reward in ((1,-1.),(2,1.)):
            buf.add(obs.copy(),action,float(dist.log_prob(torch.tensor([action])).item()),
                    reward,True,float(value.item()),mask.copy())
        agent.update(buf)
        self.assertGreater(agent.net.tactics.weight.abs().sum().item(),0.)
        self.assertTrue(torch.isfinite(agent.net.tactics.weight).all())
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"new.pt"
            agent.save(path)
            restored=self.agent()
            restored.load(path)
            with torch.no_grad():
                for left,right in zip(agent.net(tensor),restored.net(tensor)):
                    torch.testing.assert_close(left,right)

    def test_tactics_do_not_change_selection_logits(self):
        agent=self.agent()
        x=torch.zeros(1,OBS_DIM)
        x[:,LEGACY_OBS_DIM]=1.
        x[:,LEGACY_OBS_DIM+1:SPECIES_OBS_DIM].reshape(1,12,SPECIES_FEATURE_DIM)[:,:,0]=1.
        with torch.no_grad():
            expected=agent.net(x)
            x[:,ACTION_TACTICS_OFFSET:]=torch.rand(1,OBS_DIM-ACTION_TACTICS_OFFSET)
            actual=agent.net(x)
        for left,right in zip(actual,expected):
            torch.testing.assert_close(left,right)


if __name__ == "__main__":
    unittest.main()
