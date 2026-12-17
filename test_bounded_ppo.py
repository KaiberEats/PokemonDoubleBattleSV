"""Meaningful probability, episode, mask and trust-region update regressions."""
from copy import deepcopy
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from bounded_ppo import update_minibatches


class Buffer:
    def __init__(self):
        for key in ('obs', 'actions', 'logprobs', 'rewards', 'dones', 'values',
                    'action_masks', 'aux_targets', 'aux_masks'):
            setattr(self, key, [])
    def __len__(self): return len(self.obs)


class TinyNet(nn.Module):
    def __init__(self, coupled=None):
        super().__init__()
        self.policy = nn.Linear(769, 3)
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)
        self.value = nn.Parameter(torch.tensor(0.))
        self.aux = nn.Parameter(torch.zeros(3))
        self.coupled = coupled
        self.batch_sizes = []
    def forward(self, obs):
        logits = self.policy(obs)
        value = logits[:, 0] if self.coupled == 'value' else self.value.expand(len(obs))
        return logits, value
    def forward_with_aux(self, obs, actions):
        self.batch_sizes.append(len(obs))
        logits, value = self(obs)
        auxiliary = logits[:, :1].expand(-1, 3) if self.coupled == 'auxiliary' else self.aux.expand(len(obs), -1)
        return logits, value, auxiliary
    def soft_risk_loss(self, obs, logits, mask):
        # A stand-in risk objective whose gradient changes the action policy.
        distribution = torch.distributions.Categorical(logits=logits.masked_fill(~mask, -1e9))
        return -distribution.probs[:, 0].mean()


class Agent:
    def __init__(self, *, lr=.01, optimizer=torch.optim.Adam, coupled=None, **overrides):
        self.cfg = NS(mini_batch_size=2, epochs=2, target_kl=.02,
            kl_batch_size=2, clip_eps=.2, value_clip_eps=None,
            max_grad_norm=10., value_coef=0., entropy_coef=0., auxiliary_coef=0.,
            quality_loss_coef=0., gamma=1., lam=1., preview_obs_index=768)
        self.cfg.__dict__.update(overrides)
        self.device = torch.device('cpu')
        self.net = TinyNet(coupled=coupled)
        self.opt = optimizer(self.net.parameters(), lr=lr)
        self.gae_calls = []
    def compute_gae(self, rewards, dones, values):
        self.gae_calls.append((list(rewards), list(dones), list(values)))
        advantage = np.zeros(len(rewards), np.float32)
        continuation = next_value = 0.
        for i in reversed(range(len(rewards))):
            alive = 1. - float(dones[i])
            delta = rewards[i] + self.cfg.gamma * next_value * alive - values[i]
            continuation = delta + self.cfg.gamma * self.cfg.lam * alive * continuation
            advantage[i] = continuation
            next_value = values[i]
        return advantage, advantage + np.asarray(values, np.float32)


def rollout(agent, rewards=(1., -1., 1., -1.), *, dones=None, preview=None, actions=None):
    result = Buffer()
    for i, reward in enumerate(rewards):
        obs = np.zeros(769, np.float32)
        if preview is not None: obs[768] = preview[i]
        mask = np.array([True, True, False])
        action = i % 2 if actions is None else actions[i]
        with torch.no_grad():
            logits, value = agent.net(torch.from_numpy(obs).unsqueeze(0))
            distribution = torch.distributions.Categorical(logits=logits.masked_fill(~torch.from_numpy(mask)[None], -1e9))
            lp = distribution.log_prob(torch.tensor([action])).item()
        for key, value in dict(obs=obs, actions=action, logprobs=lp, rewards=reward,
                dones=True if dones is None else dones[i], values=value.item(), action_masks=mask,
                aux_targets=np.zeros(3, np.float32), aux_masks=np.zeros(3, np.float32)).items():
            getattr(result, key).append(value)
    return result


def assert_state_equal(test, left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        test.assertEqual(left.keys(), right.keys())
        for key in left: assert_state_equal(test, left[key], right[key])
    elif isinstance(left, (list, tuple)):
        test.assertEqual(len(left), len(right))
        for a, b in zip(left, right): assert_state_equal(test, a, b)
    else: test.assertEqual(left, right)


class BoundedUpdateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads(); torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls): torch.set_num_threads(cls.threads)

    def test_gae_is_computed_once_before_shuffle_with_episode_boundaries(self):
        agent = Agent(lr=.0001, epochs=3)
        buf = rollout(agent, (1., 2., 10., 20.), dones=(False, True, False, True))
        with patch.object(agent, 'compute_gae', wraps=agent.compute_gae) as gae:
            metrics = update_minibatches(agent, buf)
        gae.assert_called_once_with(buf.rewards, buf.dones, buf.values)
        original = Agent()
        advantages, returns = original.compute_gae(buf.rewards, buf.dones, buf.values)
        np.testing.assert_array_equal(advantages, [3, 2, 30, 20])
        np.testing.assert_array_equal(returns, [3, 2, 30, 20])
        self.assertEqual(metrics['updates_accepted'], 6)
        self.assertFalse(metrics['early_stop'])

    def test_partial_last_minibatch_is_updated_in_every_epoch(self):
        agent = Agent(lr=.0001, mini_batch_size=2, epochs=2)
        metrics = update_minibatches(agent, rollout(agent, (1., -1., 1., -1., 1.)))
        self.assertEqual(agent.net.batch_sizes, [2, 2, 1, 2, 2, 1])
        self.assertEqual(metrics['updates_accepted'], 6)
        self.assertEqual(metrics['samples'], 5)

    def test_update_uses_the_same_legal_distribution_as_sampling(self):
        agent = Agent(lr=.01, epochs=2)
        with torch.no_grad(): agent.net.policy.bias[2] = 1000.
        buf = rollout(agent)
        before = agent.net.policy.bias.detach().clone()
        metrics = update_minibatches(agent, buf)
        self.assertGreater(agent.net.policy.bias[0], before[0])
        self.assertLess(agent.net.policy.bias[1], before[1])
        self.assertEqual(agent.net.policy.bias[2], before[2])
        self.assertLessEqual(metrics['kl_guard'], agent.cfg.target_kl)
        self.assertGreaterEqual(metrics['entropy'], 0.)
        self.assertLessEqual(metrics['entropy'], np.log(2) + 1e-6)

    def test_preview_and_battle_advantages_are_normalized_separately(self):
        agent = Agent(lr=.01, optimizer=torch.optim.SGD, mini_batch_size=4, epochs=1)
        buf = rollout(agent, (100., 101., 1., 2.), preview=(1, 1, 0, 0))
        metrics = update_minibatches(agent, buf)
        self.assertAlmostEqual(agent.net.policy.bias[0].item(), -.005, places=6)
        self.assertEqual(metrics['preview_rows'], 2)
        self.assertEqual(metrics['battle_rows'], 2)
        self.assertEqual(metrics['advantage_normalization'], 'separate_preview_battle_full_rollout')

    def test_kl_guard_rolls_back_both_network_and_initialized_adam_state(self):
        agent = Agent(lr=.01, epochs=3, quality_loss_coef=1.)
        agent.net.policy.bias[0].backward()
        agent.opt.step(); agent.opt.zero_grad(set_to_none=True)
        for group in agent.opt.param_groups: group['lr'] = 100.
        before_net = deepcopy(agent.net.state_dict())
        before_opt = deepcopy(agent.opt.state_dict())
        buf = rollout(agent, (0., 0., 0., 0.))
        metrics = update_minibatches(agent, buf)
        self.assertTrue(metrics['early_stop'])
        self.assertEqual(metrics['stop_reason'], 'target_kl')
        self.assertEqual(metrics['updates_accepted'], 0)
        self.assertEqual(metrics['updates_attempted'], 1)
        self.assertGreater(metrics['attempted_kl'], agent.cfg.target_kl)
        self.assertLessEqual(metrics['kl_guard'], agent.cfg.target_kl)
        assert_state_equal(self, before_net, agent.net.state_dict())
        assert_state_equal(self, before_opt, agent.opt.state_dict())

    def test_later_rejected_step_keeps_previous_accepted_model_and_optimizer(self):
        agent = Agent(lr=.01, epochs=10, quality_loss_coef=1., target_kl=.00015)
        saved = []
        original_step = agent.opt.step
        def record_step():
            original_step()
            saved.append((deepcopy(agent.net.state_dict()), deepcopy(agent.opt.state_dict())))
        with patch.object(agent.opt, 'step', side_effect=record_step):
            metrics = update_minibatches(agent, rollout(agent, (0., 0., 0., 0.)))
        self.assertTrue(metrics['early_stop'])
        self.assertGreater(metrics['updates_accepted'], 0)
        self.assertEqual(metrics['updates_attempted'], metrics['updates_accepted'] + 1)
        expected = saved[metrics['updates_accepted'] - 1]
        assert_state_equal(self, expected[0], agent.net.state_dict())
        assert_state_equal(self, expected[1], agent.opt.state_dict())
        self.assertLessEqual(metrics['kl_guard'], agent.cfg.target_kl)

    def test_value_and_auxiliary_losses_are_also_covered_by_policy_kl_guard(self):
        for coupled in ('value', 'auxiliary'):
            with self.subTest(coupled=coupled):
                agent = Agent(lr=100., coupled=coupled, value_coef=float(coupled == 'value'),
                              auxiliary_coef=float(coupled == 'auxiliary'), epochs=1)
                buf = rollout(agent, (1., 1., 1., 1.))
                if coupled == 'auxiliary':
                    buf.aux_masks = [np.ones(3, np.float32) for _ in range(len(buf))]
                    buf.aux_targets = [np.ones(3, np.float32) for _ in range(len(buf))]
                before = deepcopy(agent.net.state_dict())
                metrics = update_minibatches(agent, buf)
                self.assertEqual(metrics['stop_reason'], 'target_kl')
                self.assertEqual(metrics['updates_accepted'], 0)
                assert_state_equal(self, before, agent.net.state_dict())

    def test_auxiliary_unknown_masks_do_not_train_the_auxiliary_head(self):
        agent = Agent(lr=.001, auxiliary_coef=1.)
        before = agent.net.aux.detach().clone()
        metrics = update_minibatches(agent, rollout(agent))
        torch.testing.assert_close(before, agent.net.aux, rtol=0, atol=0)
        self.assertEqual(metrics['auxiliary_labels'], 0)
        self.assertEqual(metrics['auxiliary_loss'], 0.)

    def test_observed_auxiliary_labels_train_the_auxiliary_head(self):
        agent = Agent(lr=.01, auxiliary_coef=1.)
        buf = rollout(agent, (0., 0., 0., 0.))
        buf.aux_targets = [np.array([1., 0., 0.], np.float32) for _ in range(4)]
        buf.aux_masks = [np.array([1., 0., 0.], np.float32) for _ in range(4)]
        metrics = update_minibatches(agent, buf)
        self.assertGreater(agent.net.aux[0], 0)
        self.assertEqual(agent.net.aux[1], 0)
        self.assertEqual(agent.net.aux[2], 0)
        self.assertEqual(metrics['auxiliary_labels'], 4)

    def test_non_finite_gradients_do_not_reach_optimizer(self):
        agent = Agent()
        before = deepcopy(agent.net.state_dict())
        handle = agent.net.policy.bias.register_hook(lambda grad: torch.full_like(grad, float('nan')))
        with patch.object(agent.opt, 'step', wraps=agent.opt.step) as step:
            metrics = update_minibatches(agent, rollout(agent))
        handle.remove()
        step.assert_not_called()
        self.assertEqual(metrics['stop_reason'], 'non_finite_gradient')
        assert_state_equal(self, before, agent.net.state_dict())

    def test_non_finite_optimizer_step_is_rolled_back(self):
        class BadSGD(torch.optim.SGD):
            def step(self, closure=None):
                super().step(closure)
                with torch.no_grad(): self.param_groups[0]['params'][0].fill_(float('nan'))
        agent = Agent(optimizer=BadSGD)
        before_net, before_opt = deepcopy(agent.net.state_dict()), deepcopy(agent.opt.state_dict())
        metrics = update_minibatches(agent, rollout(agent))
        self.assertEqual(metrics['stop_reason'], 'non_finite_step')
        self.assertEqual(metrics['updates_accepted'], 0)
        assert_state_equal(self, before_net, agent.net.state_dict())
        assert_state_equal(self, before_opt, agent.opt.state_dict())

    def test_stale_or_incorrect_recorded_logprob_is_rejected_before_any_update(self):
        agent = Agent()
        buf = rollout(agent)
        buf.logprobs[0] += .01
        before = deepcopy(agent.net.state_dict())
        with self.assertRaisesRegex(ValueError, 'Stored log probabilities disagree'):
            update_minibatches(agent, buf)
        self.assertEqual(agent.gae_calls, [])
        assert_state_equal(self, before, agent.net.state_dict())

    def test_invalid_inputs_and_incomplete_episodes_fail_before_mutation(self):
        corruptions = [lambda b: b.obs[0].__setitem__(0, np.nan),
                       lambda b: b.rewards.__setitem__(0, np.inf),
                       lambda b: b.values.__setitem__(0, np.nan),
                       lambda b: b.dones.__setitem__(-1, False),
                       lambda b: b.actions.__setitem__(0, 2),
                       lambda b: b.action_masks[0].fill(False),
                       lambda b: b.aux_targets[0].__setitem__(0, np.nan)]
        for corrupt in corruptions:
            with self.subTest(corruption=corrupt):
                agent = Agent(); buf = rollout(agent); corrupt(buf)
                before = deepcopy(agent.net.state_dict())
                with self.assertRaises(ValueError): update_minibatches(agent, buf)
                assert_state_equal(self, before, agent.net.state_dict())

    def test_existing_zero_minibatch_route_does_not_call_opt_in_helper(self):
        from config import PPOConfig, OBS_DIM
        from ppo import PPOAgent, RolloutBuffer
        cfg = PPOConfig(hidden_dim=4, epochs=1, value_coef=0., entropy_coef=0., auxiliary_coef=0.)
        cfg.mini_batch_size = 0
        agent = PPOAgent(cfg)
        obs = np.zeros(OBS_DIM, np.float32)
        mask = np.zeros(729, bool); mask[0] = True
        action, lp, value = agent.act(obs, mask)
        buf = RolloutBuffer(); buf.add(obs, action, lp, 0., True, value, mask)
        with patch('bounded_ppo.update_minibatches', side_effect=AssertionError('legacy route changed')) as update:
            agent.update(buf)
        update.assert_not_called()


class RealCandidateIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads(); torch.set_num_threads(1)
    @classmethod
    def tearDownClass(cls): torch.set_num_threads(cls.threads)

    def test_actual_candidate_risk_gradient_keeps_sampling_distribution_and_legal_actions(self):
        from config import PPOConfig, OBS_DIM, QUALITY_OFFSET, LEGACY_OBS_DIM, SPECIES_OBS_DIM, SPECIES_FEATURE_DIM
        from ppo import PPOAgent, RolloutBuffer
        from quality_layout import QUALITY_WIDTH
        cfg = PPOConfig(hidden_dim=8, epochs=2, lr=1e-4, mini_batch_size=2,
            target_kl=.02, quality_strength=1., quality_loss_coef=.1,
            value_coef=0., entropy_coef=0., auxiliary_coef=0.)
        agent = PPOAgent(cfg)
        obs = np.zeros(OBS_DIM, np.float32)
        quality = obs[QUALITY_OFFSET:].reshape(2, 27, QUALITY_WIDTH)
        quality[0, 1, [0, 1, 4, 11]] = 1.
        quality[0, 2, [0, 1, 3]] = 1.
        mask = np.zeros(729, bool); mask[[27, 54]] = True
        def bad_probability():
            with torch.no_grad():
                logits = agent.net(torch.as_tensor(obs, device=agent.device)[None])[0]
                legal = torch.as_tensor(mask, device=agent.device)[None]
                return logits.masked_fill(~legal, -1e9).softmax(-1)[0, 27].item()
        before_probability = bad_probability()
        before_head = agent.net.candidates.score.weight.detach().clone()
        buf = RolloutBuffer()
        for _ in range(6):
            action, lp, value = agent.act(obs, mask)
            buf.add(obs.copy(), action, lp, 0., True, value, mask.copy())
        preview = obs.copy(); preview[QUALITY_OFFSET:] = 0.; preview[LEGACY_OBS_DIM] = 1.
        preview[LEGACY_OBS_DIM + 1:SPECIES_OBS_DIM].reshape(12, SPECIES_FEATURE_DIM)[:, 0] = 1.
        preview_mask = np.zeros(729, bool); preview_mask[:2] = True
        for _ in range(2):
            action, lp, value = agent.act(preview, preview_mask)
            buf.add(preview.copy(), action, lp, 0., True, value, preview_mask.copy())
        metrics = agent.update(buf)
        self.assertGreater(metrics['updates_accepted'], 0)
        self.assertEqual(metrics['preview_rows'], 2)
        self.assertEqual(metrics['battle_rows'], 6)
        self.assertGreater(metrics['risk_loss'], 0.)
        self.assertLessEqual(metrics['kl_guard'], .02)
        self.assertFalse(torch.equal(before_head, agent.net.candidates.score.weight))
        self.assertLess(bad_probability(), before_probability)
        self.assertGreater(bad_probability(), 0.)
        self.assertTrue(all(mask[action] for action in buf.actions[:6]))
        self.assertTrue(all(preview_mask[action] for action in buf.actions[6:]))


if __name__ == '__main__': unittest.main()
