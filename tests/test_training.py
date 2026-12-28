import importlib.util
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from castle.policy import Policy, features
from castle.rules import actions, generate
from castle.train import evaluate, train


@unittest.skipUnless(importlib.util.find_spec("torch"), "训练测试需要 PyTorch")
class TrainingTests(unittest.TestCase):
    def test_cpu_training_resume_and_export(self):
        import torch

        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "duel.json"
            args = Namespace(seed=34, epochs=1, games=2, eval_games=1, lr=0.03, output=target, resume=False)
            stats = train(args)
            policy = Policy.load(target)
            self.assertTrue(any(abs(x) > 1e-5 for x in policy.weights))
            self.assertEqual(stats, evaluate(policy, 1, 2**30 + 34))
            s = generate(124, 4)
            moves = actions(s)
            x, prior = features(s, moves)
            expected = torch.tensor(prior) + torch.tensor(x) @ torch.tensor(policy.weights)
            torch.testing.assert_close(torch.tensor(policy.rank(s, moves)), expected)
            args.resume = True
            train(args)
            self.assertNotEqual(policy.weights, Policy.load(target).weights)
