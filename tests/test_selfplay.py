import importlib.util
import json
import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from castle.catalog import ANY, Effect
from castle.encoding import ACTION_SIZE, BOARD_SIZE, board, candidates, tasks
from castle.policy import Policy
from castle.rules import generate
from castle.search import Search
from castle.state import ROUND_END, new_game
from castle.tree import Value, decision_moves
from castle.workspace import Workspace

TRAINING = importlib.util.find_spec("torch") and importlib.util.find_spec("numpy")
if TRAINING:
    import torch

    from castle.arena import Arena, self_play
    from castle.neural import Network, NeuralPolicy, batch, observe
    from castle.selfplay import train

WIN = ("win-rate", "win-rate")


class EncodingTests(unittest.TestCase):
    def test_public_information_and_action_identity(self):
        for s in (new_game(31), generate(42, 1), generate(76, 12)):
            moves = decision_moves(s)
            rows = candidates(s, moves)
            self.assertEqual(len(board(s)), BOARD_SIZE)
            self.assertTrue(all(len(row) == ACTION_SIZE for row in rows))
            self.assertEqual(len(set(map(tuple, rows))), len(moves))
            self.assertEqual(rows[::-1], candidates(s, moves[::-1]))
            other = s.clone()
            other.random += 13
            other.upcomingDice = [6] * len(s.upcomingDice)
            other.stewardDeck.reverse()
            other.diplomatDeck.reverse()
            self.assertEqual(board(s), board(other))
            self.assertEqual(rows, candidates(other, moves))
            other.players[1 - s.active].resources[0] += 1
            self.assertNotEqual(board(s), board(other))
            other = s.clone()
            other.stewardDeck.pop()
            self.assertNotEqual(board(s), board(other))

    def test_task_order_and_nesting(self):
        s = new_game(3)
        a, b = Effect("gain", 1, ANY), Effect("courtier")
        s.tasks = [Effect("order", children=(a, b))]
        original = tasks(s)
        s.tasks = [Effect("order", children=(b, a))]
        self.assertNotEqual(original, tasks(s))
        s.tasks = [Effect("order", children=(a,)), b]
        self.assertNotEqual(original, tasks(s))


@unittest.skipUnless(TRAINING, "神经网络测试需要 PyTorch")
class NeuralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(31)
        self.policy = NeuralPolicy(Network())

    def test_masked_batch_and_visit_target(self):
        self.assertGreater(sum(p.numel() for p in self.policy.net.parameters()), 1_000_000)
        s = new_game(42)
        tree = Search(s, WIN, self.policy)
        obs, pi = tree.visit_policy(9, random.Random(16), noise=True)
        self.assertEqual(pi, [edge.visits / 9 for edge in tree.root.edges.values()])
        self.assertAlmostEqual(sum(pi), 1)
        self.assertEqual(tree.root.stats.n, 9)
        self.assertEqual(tree.root.best.visits, max(e.visits for e in tree.root.edges.values()))
        another = generate(42, 1)
        another.tasks = [Effect("gain", 2, ANY), Effect("warrior")]
        inputs = batch([obs, observe(another, decision_moves(another))])
        logits, values = self.policy.net(*inputs)
        self.assertTrue(torch.isneginf(logits[~inputs[-1]]).all())
        self.assertTrue(torch.isfinite(values).all())
        torch.testing.assert_close(logits[0].softmax(0)[:3], torch.tensor(self.policy.predict(obs)[0]))

    def test_backup_by_actor_and_chance_sampling(self):
        self.policy.predict = lambda obs: ([1 / len(obs[2])] * len(obs[2]), Value(70, 40, 0.8))
        tree = Search(new_game(42), WIN, self.policy)
        edges = list(tree.root.edges.values())
        for index, expected in ((0, 0.2), (2, 0.8)):
            sample = tree.puct_sample(tree.root, [], random.Random(7), edges[index])
            tree.commit(0, sample)
            self.assertAlmostEqual(edges[index].target.stats.mean().win, expected)
        self.assertAlmostEqual(tree.root.stats.mean().win, 0.5)
        s = generate(42, 6)
        s.phase, s.placed, s.turn = ROUND_END, False, 6
        tree = Search(s, WIN, self.policy)
        tree.commit(0, tree.puct_sample(tree.root, [], random.Random(12)))
        edge = next(iter(tree.root.edges.values()))
        self.assertEqual(edge.natural, 1)
        self.assertEqual(edge.target.state.round, 2)
        self.assertAlmostEqual(tree.root.value.win, edge.target.prediction.win)

    def test_archive_and_continued_search(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.json"
            model.write_text(json.dumps({"version": 2, "weights": self.policy.weights}))
            ws = Workspace(directory, model)
            request = {
                "revision": 0,
                "ownStrategy": "win-rate",
                "opponentStrategy": "win-rate",
                "policy": "model",
            }
            root = ws.handle("tree", request)
            self.assertTrue(root["puct"])
            first, second = [a["id"] for a in root["actions"][:2]]
            ws.handle("tree/branch", dict(request, id=first, closed=True))
            job = dict(request, id="compare", actions=[second], samples=3)
            frame = list(ws.start(job, True))[-1]
            self.assertEqual(frame["tree"]["recommendations"]["leader"], second)
            info = ws.handle(
                "search/archives", dict(request, settings=job, name="神经网络", setup={"seed": 42})
            )
            model.unlink()
            expected = list(ws.start(job, True))[-1]["tree"]
            saved = ws.handle("search/archives/load", {"revision": 0, "id": info["id"]})
            self.assertEqual(saved["tree"]["result"], frame["tree"]["result"])
            restored = list(ws.start(dict(job, revision=1), True))[-1]["tree"]
            self.assertEqual(restored["actions"], expected["actions"])
            self.assertEqual(restored["result"], expected["result"])

    def test_parallel_reproducibility_and_worker_updates(self):
        with Arena(self.policy, None, workers=2) as arena:
            games = list(arena.run("play", [31, 32], 1))
            self.assertEqual(len(games), 2)
            local = self_play(self.policy, 31, 1)
            self.assertEqual(len(games[0]), len(local))
            for a, b in zip(games[0], local):
                for left, right in zip(a, b):
                    torch.testing.assert_close(left, right)
            with torch.no_grad():
                self.policy.net.policy[-1].weight.fill_(10)
            changed = next(arena.run("play", [31], 1))
            self.assertTrue(any((a[3] != b[3]).any() for a, b in zip(changed, local)))

    def test_training_replay_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            args = Namespace(
                run=Path(directory),
                seed=31,
                workers=1,
                epochs=1,
                games=1,
                eval_games=1,
                simulations=2,
                capacity=80,
                batch_size=32,
                updates=2,
                lr=0.001,
                promote=1,
                resume=False,
            )
            stats = train(args)
            self.assertEqual(stats["baseline"]["games"], 2)
            self.assertEqual(stats["best"], 0)
            best = Policy.load(args.run / "best.json")
            latest = Policy.load(args.run / "latest.json")
            self.assertEqual(best.weights, self.policy.weights)
            self.assertFalse(torch.equal(latest.net.policy[-1].weight, best.net.policy[-1].weight))
            self.assertFalse(torch.equal(latest.net.value[-1].weight, best.net.value[-1].weight))
            args.resume = True
            resumed = train(args)
            self.assertEqual(resumed["epoch"], 2)
            self.assertEqual(resumed["replay"], min(80, stats["decisions"] + resumed["decisions"]))
            self.assertNotEqual(resumed["evalStart"], stats["evalStart"])
            state = torch.load(args.run / "checkpoint.pt", weights_only=True)
            self.assertEqual(state["optimizer"]["state"][0]["step"], 4)
            self.assertEqual(len((args.run / "metrics.jsonl").read_text().splitlines()), 2)
