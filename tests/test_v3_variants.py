"""Training variants on CPU tensors, without a tokenizer or model."""
import json
import math
from pathlib import Path
import unittest

import torch

from aircraft_rl.config import validate_config
from aircraft_rl.objective import (group_advantages, loss_denominator, training_rewards,
                                   turn_advantages, verl_token_terms)


class TestVariants(unittest.TestCase):
    def test_default_matches_baseline(self):
        rewards = [0.11, 0.11, 0.15, 0.99]
        values = torch.tensor(rewards, dtype=torch.float32)
        expected = (values - values.mean()) / (values.std(unbiased=False) + 1e-6)
        returns = training_rewards([dict(reward=r) for r in rewards], 'score', 0.5, 3)
        self.assertEqual(returns, [[r] * 3 for r in rewards])
        actual = turn_advantages(returns)
        for column in actual.T:
            self.assertTrue(torch.equal(column.view(torch.int32), expected.view(torch.int32)))
        for advantage in (actual[0, 1], actual[-1, 0]):
            old = torch.zeros(3)
            new = torch.log(torch.tensor([0.7, 1.4, 4.0]))
            ratio = (new-old).clamp(-20, 20).exp()
            loss1 = -advantage * ratio
            loss2 = -advantage * ratio.clamp(0.8, 1.2)
            pg = torch.maximum(loss1, loss2)
            pg = torch.where(advantage < 0, torch.minimum(-advantage * 3.0, pg), pg)
            delta = (old-new).clamp(-20, 20)
            kl = (delta.exp()-delta-1).clamp(-10, 10)
            baseline = (pg + 0.02 * kl, kl, (loss2 > loss1).float())
            for value, reference in zip(verl_token_terms(new, old, old, advantage, 0.02, 0.2), baseline):
                self.assertTrue(torch.equal(value.view(torch.int32), reference.view(torch.int32)))

    def test_center_only(self):
        self.assertEqual(group_advantages([1, 5], 'none').tolist(), [-2, 2])
        self.assertEqual(group_advantages([0.1]*3, 'none').tolist(), [0]*3)

    def test_clip_higher(self):
        new = torch.tensor([1.25, 1.5, 0.7]).log()
        old = torch.zeros_like(new)
        positive, _, clipped = verl_token_terms(new, old, old, 1, 0, 0.2, clip_epsilon_high=0.28)
        torch.testing.assert_close(positive, torch.tensor([-1.25, -1.28, -0.7]))
        self.assertEqual(clipped.tolist(), [0, 1, 0])
        negative, _, _ = verl_token_terms(new, old, old, -1, 0, 0.2, clip_epsilon_high=0.28)
        torch.testing.assert_close(negative, torch.tensor([1.25, 1.5, 0.8]))

    def test_local_denominators(self):
        counts = [11, 8, 13, 17]
        self.assertEqual(loss_denominator(counts, [True]*4, 3, 8), sum(counts))
        self.assertEqual(loss_denominator(counts, [False, False, True, True], 3, 8), 30)
        self.assertEqual(loss_denominator(counts, [False]*4, 3, 8), 0)
        self.assertEqual(loss_denominator(counts, [False]*4, 3, 8, 'constant'), 96)

    def test_constraint_penalty(self):
        episodes = [
            dict(final=dict(metrics=dict(score=0.8, violations={})), invalid=0),
            dict(final=dict(metrics=dict(score=0.8, violations={})), invalid=1),
            dict(final=dict(metrics=dict(score=0.2, violations={'a': 0.4, 'b': 0.2})), invalid=1),
        ]
        rows = training_rewards(episodes, 'constraint', 0.5, 3)
        for row, expected in zip(rows, [0.8, 0.65, -0.25]):
            self.assertEqual(len(row), 3)
            for value in row:
                self.assertAlmostEqual(value, expected)

    def test_turn_credit(self):
        def episode(scores, illegal):
            return dict(initial_score=0.5, trace=[
                dict(observation=dict(metrics=dict(score=s), action_error='invalid' if t == illegal else None))
                for t, s in enumerate(scores)])
        episodes = [episode([0.75, 0.75, 1.0], 1), episode([0.5, 0.75, 0.75], None)]
        # Per-action rewards are (.25, -.15, .25) and (0, .25, 0).
        returns = training_rewards(episodes, 'turn', 0.5, 3)
        torch.testing.assert_close(torch.tensor(returns), torch.tensor([[.35, .10, .25], [.25, .25, 0.]]))
        centered = torch.tensor([[.05, -.075, .125], [-.05, .075, -.125]])
        torch.testing.assert_close(turn_advantages(returns, 'none'), centered)
        torch.testing.assert_close(turn_advantages(returns), centered / (centered.abs() + 1e-6))

    def test_validate_config(self):
        path = Path(__file__).resolve().parents[1] / 'configs/train-2gpu-verl.json'
        cfg = json.loads(path.read_text())
        defaults = dict(advantage_norm='std', loss_agg='token-mean', clip_epsilon_high=None,
                        dynamic_sampling=False, reward_mode='score', constraint_lambda=0.5)
        validate_config(cfg)
        validate_config(dict(cfg, **defaults))
        validate_config(dict(cfg, advantage_norm='none', loss_agg='constant', clip_epsilon_high=0.28,
                             dynamic_sampling=True, reward_mode='turn'))
        for key, value in defaults.items():
            for objective in ('grpo', None):
                legacy = dict(cfg, **{key: value})
                if objective is None:
                    del legacy['objective']
                else:
                    legacy['objective'] = objective
                with self.subTest(key=key, objective=objective), self.assertRaisesRegex(ValueError, key):
                    validate_config(legacy)
        bad = dict(advantage_norm=['var', None], loss_agg=['mean', 1], dynamic_sampling=[1, 'true'],
                   reward_mode=['delta', False], clip_epsilon_high=[0.19, 1, math.nan, True, '0.28'],
                   constraint_lambda=[0, -1, math.inf, math.nan, False, '0.5'])
        for key, values in bad.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    validate_config(dict(cfg, **{key: value}))
