import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from config import (OBS_DIM, PRE_QUALITY_OBS_DIM, QUALITY_OFFSET, LEGACY_OBS_DIM,
                    SPECIES_OBS_DIM, SPECIES_FEATURE_DIM, PPOConfig)
from ppo import ActorCritic, PPOAgent
from quality_layout import QUALITY_WIDTH


class CandidatePolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def observations(self, size=2):
        x = torch.zeros(size, OBS_DIM)
        quality = x[:, QUALITY_OFFSET:].reshape(size, 2, 27, QUALITY_WIDTH)
        quality[:, 0, 1, [0, 1, 4, 7, 11]] = 1.
        quality[:, 0, 2, [0, 1, 3, 7]] = 1.
        return x

    def test_legacy_checkpoint_preserves_policy_with_nonzero_new_bindings(self):
        agent = PPOAgent(PPOConfig(hidden_dim=16, quality_strength=0.))
        source = {key: value.clone() for key, value in agent.net.state_dict().items()
                  if not key.startswith('candidates.') and key != 'quality_scale'}
        x = self.observations()
        x[1, LEGACY_OBS_DIM] = 1.
        x[:, LEGACY_OBS_DIM + 1:SPECIES_OBS_DIM].reshape(2, 12, SPECIES_FEATURE_DIM)[:, :, 0] = 1.
        with torch.no_grad():
            expected = agent.net(x.to(agent.device))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'old.pt'
            torch.save(source, path)
            loaded = PPOAgent(PPOConfig(hidden_dim=16, quality_strength=1.))
            loaded.load(path)
        self.assertEqual(loaded.net.quality_scale.item(), 0.)
        self.assertEqual(loaded.net.body[0].in_features, PRE_QUALITY_OBS_DIM)
        with torch.no_grad():
            actual = loaded.net(x.to(loaded.device))
        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, rtol=0., atol=0.)

    def test_guidance_is_soft_and_persisted_in_evaluation_checkpoint(self):
        agent = PPOAgent(PPOConfig(hidden_dim=16, quality_strength=1.))
        agent.net.pi.weight.data.zero_()
        agent.net.pi.bias.data.zero_()
        x = self.observations(1).to(agent.device)
        legal = torch.zeros(1, 729, dtype=torch.bool, device=agent.device)
        legal[:, [27, 54]] = True
        with torch.no_grad():
            logits, _ = agent.net(x)
            probabilities = logits.masked_fill(~legal, -1e9).softmax(-1)
        self.assertGreater(probabilities[0, 27], 0.)
        self.assertLess(probabilities[0, 27], probabilities[0, 54])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'new.pt'
            agent.save(path)
            evaluation_agent = PPOAgent(PPOConfig(hidden_dim=16, quality_strength=0.))
            evaluation_agent.load(path)
        self.assertEqual(evaluation_agent.net.quality_scale.item(), 1.)
        with torch.no_grad():
            actual = evaluation_agent.net(x.to(evaluation_agent.device))[0]
        torch.testing.assert_close(logits, actual)

    def test_risk_loss_only_uses_avoidable_probability_with_an_alternative(self):
        net = ActorCritic(hidden_dim=16, quality_strength=1.)
        x = self.observations(1)
        legal = torch.zeros(1, 729, dtype=torch.bool)
        legal[:, 27] = True
        logits, _ = net(x)
        self.assertEqual(net.soft_risk_loss(x, logits, legal).item(), 0.)
        legal[:, 54] = True
        loss = net.soft_risk_loss(x, logits, legal)
        self.assertGreater(loss.item(), 0.)
        loss.backward()
        self.assertGreater(net.candidates.score.weight.grad.abs().sum().item(), 0.)
        self.assertTrue(torch.isfinite(net.candidates.score.weight.grad).all())

    def test_new_bindings_do_not_change_preview_or_zero_information_requests(self):
        net = ActorCritic(hidden_dim=16, quality_strength=1.)
        net.candidates.score.weight.data.normal_()
        x = torch.zeros(1, OBS_DIM)
        with torch.no_grad():
            expected = net(x)
            x[:, QUALITY_OFFSET:] = torch.rand(1, OBS_DIM - QUALITY_OFFSET)
            x[:, QUALITY_OFFSET:].reshape(1, 2, 27, QUALITY_WIDTH)[:, :, :, 0] = 0.
            actual = net(x)
        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, rtol=0., atol=0.)
        x[:, LEGACY_OBS_DIM] = 1.
        x[:, LEGACY_OBS_DIM + 1:SPECIES_OBS_DIM].reshape(1, 12, SPECIES_FEATURE_DIM)[:, :, 0] = 1.
        with torch.no_grad():
            expected = net(x)
            x[:, QUALITY_OFFSET:] = torch.rand(1, OBS_DIM - QUALITY_OFFSET)
            actual = net(x)
        for left, right in zip(expected, actual):
            torch.testing.assert_close(left, right, rtol=0., atol=0.)


if __name__ == '__main__':
    unittest.main()
