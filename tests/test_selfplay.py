import importlib.util
import json
import math
import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

from castle.catalog import ANY, Effect
from castle.encoding import ACTION_SIZE, BOARD_SIZE, board, candidates, tasks
from castle.history import games_at, model_info, read_history
from castle.policy import MODEL, Policy
from castle.rules import generate
from castle.search import Search, exploration_value, margin_weight
from castle.state import ROUND_END, new_game
from castle.tree import Value, decision_moves
from castle.workspace import Workspace, default_model

TRAINING = importlib.util.find_spec("torch") and importlib.util.find_spec("numpy")
if TRAINING:
    import torch

    from castle.arena import Arena, diagnostics, self_play, summarize
    from castle.neural import Network, NeuralPolicy, batch, observe
    from castle.selfplay import parse_args, train

WIN = ("win-rate", "win-rate")


class EncodingTests(unittest.TestCase):
    def test_bundled_and_local_model_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("castle.workspace.MODEL", root / "duel.json"):
                for name in ("puct", "puct-demo", "puct-local"):
                    best = root / name / "best.json"
                    best.parent.mkdir()
                    best.touch()
                    self.assertEqual(default_model(), best)

    def test_margin_bonus_is_bounded_and_actor_relative(self):
        v = Value(65, 35, 0.4)
        self.assertEqual(exploration_value(v, True, 0), v.win)
        bonus = margin_weight("0.005") * math.tanh(2)
        self.assertAlmostEqual(exploration_value(v, True, 0.005), 0.4 + bonus)
        self.assertAlmostEqual(exploration_value(v, False, 0.005), 0.6 - bonus)
        for weight in (-0.001, 0.006, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                margin_weight(weight)

    def test_legacy_cumulative_games(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            log = run / "metrics.jsonl"
            log.write_text('{"epoch":1,"games":24}\n{"epoch":2,"games":100}\n')
            rows = read_history(run)
            self.assertEqual(games_at(rows, 2), 124)
            self.assertEqual(games_at(rows, 0), 0)
            data = {"version": 2, "epoch": 1}
            self.assertEqual(model_info(run / "best.json", data)["totalGames"], 24)
            self.assertEqual(model_info(run / "history" / "epoch-000001.json", data)["totalGames"], 24)
            log.write_text('{"epoch":2,"games":100}\n')
            self.assertIsNone(games_at(read_history(run), 2))
            log.write_text("unfinished")
            self.assertIsNone(model_info(run / "latest.json", data)["totalGames"])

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

    def test_prior_decay_and_export(self):
        s = new_game(31)
        inputs = batch([observe(s, decision_moves(s))])
        net = self.policy.net
        original, values = net(*inputs)
        self.assertTrue(original.abs().max() > 0)
        for remaining in (5000, 0):
            net.prior_remaining.fill_(remaining)
            restored = NeuralPolicy.from_weights(self.policy.weights)
            logits, prediction = restored.net(*inputs)
            torch.testing.assert_close(logits, original * (remaining / 10000))
            torch.testing.assert_close(prediction, values)

    def test_diagnostics_by_decision(self):
        left = diagnostics([([0.5, 0.5], 0.8), ([0, 1], 0.4)], 1)
        right = diagnostics([([0.25] * 4, 0.5)], 0)
        stats = summarize([(1, 0, 2, left + right)])
        self.assertEqual(stats["predictions"], 3)
        self.assertAlmostEqual(stats["policyEntropy"], math.log(2))
        self.assertAlmostEqual(stats["normalizedEntropy"], 2 / 3)
        self.assertAlmostEqual(stats["valueAccuracy"], 0.5)
        self.assertAlmostEqual(stats["brier"], (0.04 + 0.36 + 0.25) / 3)
        with Arena(self.policy, None, 1) as arena:
            raw = arena.evaluate([42], 0)["baseline"]
        self.assertGreater(raw["predictions"], 0)
        self.assertEqual(raw["valueAccuracy"], 0.5)
        self.assertEqual(raw["brier"], 0.25)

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

    def test_recommendations_before_and_after_proof(self):
        self.policy.margin_weight = 0.005
        tree = Search(new_game(42), WIN, self.policy)
        root = tree.root
        a, b, c = root.edges.values()
        for edge, value in zip((a, b, c), (Value(80, 20, 0.6), Value(45, 55, 0.601), Value(52, 48, 0.601))):
            tree.follow(root, edge).value = value
            edge.target.stats.add(value)
            edge.visits = 1
        self.assertIs(tree.puct_edge(root), a)
        self.assertEqual(tree.ranking(root), [c, b, a])
        a.visits = 10
        self.assertEqual(tree.ranking(root), [a, c, b])
        for edge in (a, b, c):
            edge.target.exact = True
        self.assertEqual(tree.ranking(root), [c, b, a])
        self.assertEqual(a.value.win, 0.6)

    def test_bundled_network_works_without_a_training_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            model = MODEL.parent / "puct" / "best.json"
            ws = Workspace(directory, model)
            root = ws.handle("tree", {"revision": 0})
            self.assertTrue(root["puct"])
            self.assertGreater(root["modelInfo"]["epoch"], 0)
            self.assertGreater(root["modelInfo"]["totalGames"], 0)
            ws.tree.visit_policy(2, random.Random(42))
            self.assertEqual(ws.tree.root.stats.n, 2)

    def test_browser_model_versions_and_explicit_reload(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            best = run / "best.json"
            history = run / "history" / "epoch-000005.json"
            history.parent.mkdir()
            original = json.dumps({"version": 2, "epoch": 5, "weights": self.policy.weights})
            best.write_text(original)
            history.write_text(original)
            (run / "unrelated.json").write_text(original)
            ws = Workspace(run, best, training_dir=run / "training")
            request = {"revision": 0, "policy": "active", "ownStrategy": "raise-own-score"}
            self.assertEqual(ws.handle("policy")["strategies"], WIN)
            view = ws.handle("tree", {"revision": 0})
            self.assertTrue(view["puct"])
            self.assertEqual(ws.tree.goals, WIN)
            self.assertEqual(view["marginWeight"], 0)
            status = ws.handle("policy")
            self.assertEqual(status["selected"], "best.json")
            self.assertEqual(
                [m["id"] for m in status["models"]], ["best.json", "history/epoch-000005.json"]
            )
            best.write_text(original + "\n")
            self.assertFalse(ws.handle("policy")["updated"])
            with torch.no_grad():
                self.policy.net.policy[-1].weight.fill_(10)
            best.write_text(json.dumps({"version": 2, "epoch": 6, "weights": self.policy.weights}))
            self.assertTrue(ws.handle("policy")["updated"])
            self.assertEqual(ws.handle("tree", request)["modelInfo"]["epoch"], 5)
            current = ws.tree
            for key in ("../best.json", "unrelated.json", "latest.json"):
                with self.assertRaises(ValueError):
                    ws.handle("policy/select", dict(request, id=key))
                self.assertIs(ws.tree, current)
            job = ws.start(dict(request, id="active"), False)
            next(job)
            with self.assertRaises(ValueError):
                ws.handle("policy/select", dict(request, id="best.json"))
            job.close()
            ws.handle("policy/select", dict(request, id="best.json"))
            self.assertIs(ws.root, current.root.state)
            self.assertFalse(ws.handle("policy")["updated"])
            with self.assertRaises(ValueError):
                ws.handle("tree", request)
            view = ws.handle("tree", dict(request, revision=1))
            self.assertEqual((view["modelInfo"]["epoch"], view["rootSamples"]), (6, 0))
            ws.handle("policy/select", {"revision": 1, "id": "history/epoch-000005.json"})
            self.assertEqual(ws.tree.policy.info["epoch"], 5)

    def test_archive_and_continued_search(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "model.json"
            model.write_text(
                json.dumps({"version": 2, "epoch": 5, "totalGames": 196, "weights": self.policy.weights})
            )
            ws = Workspace(directory, model, weight=0.005)
            request = {
                "revision": 0,
                "ownStrategy": "win-rate",
                "opponentStrategy": "win-rate",
                "policy": "model",
            }
            root = ws.handle("tree", request)
            self.assertTrue(root["puct"])
            self.assertEqual(root["modelInfo"], {"kind": "neural", "epoch": 5, "totalGames": 196})
            first, second = [a["id"] for a in root["actions"][:2]]
            ws.handle("tree/branch", dict(request, id=first, closed=True))
            job = dict(request, id="compare", actions=[second], samples=3)
            frame = list(ws.start(job, True))[-1]
            view = frame["tree"]
            self.assertEqual(view["rolloutMode"], "low")
            self.assertEqual(view["terminalStats"]["total"], 3)
            self.assertGreater(view["terminalStats"]["rollouts"], 0)
            self.assertGreaterEqual(view["terminalStats"]["meanDepth"], 1)
            self.assertEqual(ws.tree.root.stats.wins, int(ws.tree.root.stats.wins))
            self.assertEqual(frame["tree"]["recommendations"]["leader"], second)
            info = ws.handle(
                "search/archives",
                dict(
                    request,
                    settings={"policy": "active", "samples": 3},
                    name="神经网络",
                    setup={"seed": 42},
                ),
            )
            model.unlink()
            expected = list(ws.start(job, True))[-1]["tree"]
            ws.margin_weight = 0.0
            saved = ws.handle("search/archives/load", {"revision": 0, "id": info["id"]})
            self.assertEqual(saved["tree"]["marginWeight"], 0.005)
            self.assertEqual(saved["tree"]["rolloutMode"], "low")
            for key in ("total", "natural", "rollouts", "meanDepth", "maxDepth"):
                self.assertEqual(saved["tree"]["terminalStats"][key], view["terminalStats"][key])
            self.assertEqual(saved["settings"]["ownStrategy"], "win-rate")
            self.assertEqual(saved["tree"]["result"], frame["tree"]["result"])
            self.assertEqual(saved["tree"]["modelInfo"], root["modelInfo"])
            restored = list(ws.start(dict(job, revision=1, policy="active"), True))[-1]["tree"]
            self.assertEqual(restored["actions"], expected["actions"])
            self.assertEqual(restored["result"], expected["result"])
            # A pre-rollout PUCT archive can be inspected, but never extended with terminal statistics.
            ws.tree.rollout_mode = None
            with self.assertRaisesRegex(ValueError, "旧网络估值"):
                ws.start(dict(job, revision=1, policy="active"), True)

    def test_web_terminal_modes_do_not_change_training(self):
        from threading import Event

        from castle.tree import options

        for mode in ("low", "sample", "greedy"):
            tree = Search(new_game(31), WIN, self.policy)
            tree.rollout_mode = mode
            with patch.object(tree, "terminal", wraps=tree.terminal) as score:
                sample = tree.sample(tree.root, [], 42, None, options(None), Event())
                score.assert_called_once()
                self.assertIn(sample[2].win, (0, 1))
                self.assertEqual(sample[1].prediction.win, 0.5)
                tree.commit(0, sample)
                self.assertEqual(tree.root.stats.mean().win, sample[2].win)
            with patch.object(tree, "finish_game", side_effect=AssertionError):
                tree.puct_sample(tree.root, [], random.Random(7))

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

    def test_training_preset_is_opt_in(self):
        small = parse_args(["--resume"])
        self.assertEqual(small.run, Path("models/puct-local"))
        self.assertIsNone(small.lr)
        self.assertEqual(small.margin_weight, 0.0)
        comparison = parse_args(["--evaluate", "best.json", "--margin-weight", "0.005", "--compare-margin"])
        self.assertTrue(comparison.compare_margin)
        self.assertEqual((small.workers, small.games, small.eval_games), (2, 8, 4))
        extended = parse_args(["--preset", "10k"])
        self.assertEqual((extended.workers, extended.games, extended.eval_games), (4, 500, 64))
        self.assertEqual((extended.capacity, extended.batch_size, extended.updates), (65536, 256, 0))
        self.assertEqual((extended.lr, extended.simulations, extended.epochs), (0.0001, 32, 1))
        override = parse_args(["--preset", "10k", "--lr", "0.0002", "--updates", "0"])
        self.assertEqual((override.lr, override.updates), (0.0002, 0))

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
            self.assertEqual(stats["totalGames"], 1)
            self.assertEqual(stats["heuristicAlpha"], 0.9999)
            self.assertEqual(latest.weights["priorRemaining"], 9999)
            self.assertEqual(stats["lr"], 0.001)
            self.assertGreater(stats["baseline"]["predictions"], 0)
            self.assertTrue(0 <= stats["baseline"]["normalizedEntropy"] <= 1.000001)
            self.assertEqual(best.info["totalGames"], 0)
            self.assertEqual(latest.info["totalGames"], 1)
            args.resume = True
            args.lr = 0.0001
            resumed = train(args)
            self.assertEqual(resumed["epoch"], 2)
            self.assertEqual(resumed["replay"], min(80, stats["decisions"] + resumed["decisions"]))
            self.assertNotEqual(resumed["evalStart"], stats["evalStart"])
            state = torch.load(args.run / "checkpoint.pt", weights_only=True)
            self.assertEqual(state["optimizer"]["state"][0]["step"], 4)
            self.assertEqual(state["optimizer"]["param_groups"][0]["lr"], 0.0001)
            self.assertEqual(resumed["lr"], 0.0001)
            self.assertEqual(resumed["totalGames"], 2)
            self.assertEqual(resumed["heuristicAlpha"], 0.9998)
            self.assertEqual(resumed["opponentEpoch"], 0)
            current = args.run / "latest.json"
            self.assertEqual(Policy.load(current).info["totalGames"], 2)
            self.assertEqual(Workspace(model=current).handle("training")["rows"], [stats, resumed])
            args.lr = None
            third = train(args)
            self.assertEqual(third["lr"], 0.0001)
            self.assertEqual(third["totalGames"], 3)
            self.assertFalse((args.run / "history").exists())
            self.assertEqual(Policy.load(current).info["totalGames"], 3)
            from castle.offline import verify_source

            source = {"model": latest.weight_id.hex(), "epoch": 1, "alpha": 0.9999}
            verify_source(source, args.run, None)
            with self.assertRaisesRegex(ValueError, "启发式系数"):
                verify_source(source | {"alpha": 1}, args.run, None)
