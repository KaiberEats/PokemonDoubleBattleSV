"""Checkpoint compatibility and actual learning of preview forecasts."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from config import (ACTION_DIM, LEGACY_OBS_DIM, OBS_DIM, PRE_SELECTION_OBS_DIM,
                    SELECTION_FORECAST_OFFSET, SPECIES_FEATURE_DIM, SPECIES_OBS_DIM,
                    PPOConfig)
from ppo import ActorCritic, PPOAgent, RolloutBuffer


class SelectionForecastPolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def make_old_checkpoint(self, path):
        torch.manual_seed(17)
        old = ActorCritic(hidden_dim=16).eval()
        obs = torch.randn(2, OBS_DIM) * .1
        obs[:, SELECTION_FORECAST_OFFSET:] = 0
        obs[:, LEGACY_OBS_DIM] = torch.tensor([0., 1.])
        species = obs[:, LEGACY_OBS_DIM + 1:SPECIES_OBS_DIM].reshape(2, 12, SPECIES_FEATURE_DIM)
        species[:, :, 0] = 1.
        with torch.no_grad():
            expected = old(obs)
        state = {key: value.clone() for key, value in old.state_dict().items()}
        state["body.0.weight"] = state["body.0.weight"][:, :PRE_SELECTION_OBS_DIM].clone()
        state.pop("selection.forecast_encoder.weight")
        torch.save(state, path)
        return obs, expected

    def agent(self):
        with patch("ppo.torch.cuda.is_available", return_value=False):
            return PPOAgent(PPOConfig(hidden_dim=16, epochs=1, action_tactics_strength=0.0))

    def test_old_checkpoint_keeps_both_policies_and_source_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "old.pt"
            obs, expected = self.make_old_checkpoint(source)
            source_hash = hashlib.sha256(source.read_bytes()).digest()
            agent = self.agent()
            agent.load(source)
            self.assertEqual(agent.net.body[0].weight[:, PRE_SELECTION_OBS_DIM:].count_nonzero(), 0)
            self.assertEqual(agent.net.selection.forecast_encoder.weight.count_nonzero(), 0)
            obs[:, SELECTION_FORECAST_OFFSET:] = torch.rand(2, OBS_DIM - PRE_SELECTION_OBS_DIM)
            with torch.no_grad():
                actual = agent.net(obs)
            for left, right in zip(actual, expected):
                torch.testing.assert_close(left, right)
            output = Path(folder) / "new.pt"
            agent.save(output)
            restored = self.agent()
            restored.load(output)
            with torch.no_grad():
                for left, right in zip(restored.net(obs), actual):
                    torch.testing.assert_close(left, right)
            self.assertEqual(hashlib.sha256(source.read_bytes()).digest(), source_hash)

    def test_ppo_update_learns_new_selection_inputs(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "old.pt"
            obs, _ = self.make_old_checkpoint(source)
            agent = self.agent()
            agent.load(source)
            buf = RolloutBuffer()
            mask = np.zeros(ACTION_DIM, dtype=np.bool_)
            mask[:360] = True
            for row, reward in zip(obs, (1., -1.)):
                row = row.clone()
                row[LEGACY_OBS_DIM] = 1.
                row[SELECTION_FORECAST_OFFSET:] = torch.rand(OBS_DIM - PRE_SELECTION_OBS_DIM)
                values = row.numpy()
                action, logprob, value = agent.act(values, mask)
                buf.add(values, action, logprob, reward, True, value, mask)
            before = agent.net.selection.forecast_encoder.weight.detach().clone()
            agent.update(buf)
            self.assertFalse(torch.equal(before, agent.net.selection.forecast_encoder.weight))
            self.assertTrue(torch.isfinite(agent.net.selection.forecast_encoder.weight).all())
            self.assertGreater(agent.net.selection.forecast_encoder.weight.grad.abs().sum().item(), 0.)


if __name__ == "__main__":
    unittest.main()
