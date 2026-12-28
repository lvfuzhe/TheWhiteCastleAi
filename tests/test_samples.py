import gzip
import importlib.util
import json
import random
import tempfile
import unittest
from pathlib import Path
from threading import Event

from castle.collector import GOALS, collect
from castle.dataset import (
    EXACT,
    FORMAT,
    PENDING,
    POLICY,
    Dataset,
    action_key,
    public_state,
    restore_state,
)
from castle.encoding import board, candidates
from castle.rules import generate
from castle.samples import import_archives
from castle.search import Search
from castle.state import new_game
from castle.storage import checkpoint, restore
from castle.tree import decision_moves, options
from castle.workspace import Workspace

TRAINING = importlib.util.find_spec("torch") and importlib.util.find_spec("numpy")
if TRAINING:
    import torch

    from castle.neural import Network, NeuralPolicy
    from castle.samples import reanalyze
    from castle.selfplay import export, parse_args, save, train, training_example, update


def root_record(tree):
    return next(collect(tree, tree.root, 1))


def searched(seed=42, n=64):
    tree = Search(new_game(seed), GOALS)
    tree.puct = True
    edges = list(tree.root.edges.values())
    edges[0].visits = n - 3
    edges[1].visits = 3
    return tree


class SampleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.db = Dataset(self.folder / "local.sqlite3")

    def test_public_roundtrip(self):
        s = generate(42, 10)
        s.players[1].name = s.last = "PRIVATE"
        data = public_state(s)
        self.assertNotIn("PRIVATE", json.dumps(data))
        self.assertTrue({"random", "upcomingDice", "last"}.isdisjoint(data))
        other = s.clone()
        other.random += 5
        other.stewardDeck.reverse()
        other.diplomatDeck.reverse()
        other.upcomingDice = []
        other.players[1].name = "UNKNOWN"
        other.dice = [d._replace(id=d.id + 10) for d in other.dice]
        self.assertEqual(data, public_state(other))
        restored = restore_state(json.loads(json.dumps(data)))
        self.assertEqual(board(s), board(restored))
        self.assertEqual(candidates(s, decision_moves(s)), candidates(restored, decision_moves(restored)))
        self.assertEqual(
            [action_key(m) for m in decision_moves(s)], [action_key(m) for m in decision_moves(restored)]
        )

    def test_incremental_merge_and_reexport(self):
        tree = searched()
        first = root_record(tree)
        self.assertEqual(first["kind"], POLICY)
        self.db.add([first])
        old = self.folder / "old.gz"
        self.db.export(old)
        next(iter(tree.root.edges.values())).visits += 64
        self.db.add([root_record(tree)])
        new = self.folder / "new.gz"
        self.db.export(new)
        laptop = Dataset(self.folder / "laptop.sqlite3")
        laptop.add([root_record(searched(n=96))])
        self.assertEqual(laptop.merge([new, old, new]), 1)
        self.assertEqual(laptop.stats()["positions"], 1)
        self.assertEqual(sum(next(laptop.records())["counts"].values()), 224)
        combined = self.folder / "both.gz"
        laptop.export(combined)
        self.assertEqual(self.db.merge([combined]), 1)
        self.assertEqual(self.db.merge([combined, old]), 0)
        self.assertEqual(sum(next(self.db.records())["counts"].values()), 224)

    def test_validation_and_atomic_rollback(self):
        trusted = root_record(searched())
        invalid = root_record(searched(33))
        invalid["counts"]["nonexistent"] = 1
        path = self.folder / "invalid.gz"
        with gzip.open(path, "wt") as f:
            for row in ({"format": FORMAT}, trusted, invalid):
                print(json.dumps(row), file=f)
        with self.assertRaises(ValueError):
            self.db.merge([path])
        self.assertEqual(self.db.stats()["positions"], 0)
        with self.assertRaises(ValueError):
            self.db.add([dict(trusted, value=[0.2, 20, 40])])
        with self.assertRaises(ValueError):
            self.db.add([dict(trusted, state=dict(trusted["state"], last="secret"))])

    def test_tainted_stats_and_threshold(self):
        tree = searched(n=63)
        self.assertEqual(root_record(tree)["kind"], PENDING)
        tree = searched()
        tree.goals = ("normal", "normal")
        self.assertEqual(root_record(tree)["counts"], {})
        tree.goals = GOALS
        edge = next(iter(tree.root.edges.values()))
        for closed in (True, False):
            tree.change(tree.root, [], "branch", {"id": edge.id, "closed": closed})
            self.assertEqual(root_record(tree)["kind"], PENDING)
        tree = searched()
        tree.puct = False
        self.assertEqual(root_record(tree)["kind"], PENDING)

    def test_legacy_archive_is_position_only(self):
        tree = Search(new_game(42), GOALS)
        cp = checkpoint(tree)
        del cp["modified"]
        saved = {"settings": {"ownStrategy": "win-rate", "opponentStrategy": "win-rate"}, "checkpoint": cp}
        old = restore(tree.root.state, saved)
        old.puct = True
        next(iter(old.root.edges.values())).visits = 100
        self.assertEqual(root_record(old)["kind"], PENDING)

    def test_web_capture_toggle_and_archive(self):
        ws = Workspace(self.folder)
        request = {"revision": 0, "ownStrategy": "win-rate", "opponentStrategy": "win-rate", "path": []}
        ws.handle("samples", {"enabled": False})
        self.assertFalse(Workspace(self.folder).collecting)
        first = ws.handle("tree", request)["actions"][0]
        job = dict(request, id="balanced", actions=[first["id"]], samples=1)
        list(ws.start(job, True))
        self.assertTrue(ws.tree.root.biased)
        self.assertEqual(ws.handle("samples")["positions"], 0)
        ws.handle("samples", {"enabled": True})
        list(ws.start(job, True))
        self.assertEqual(ws.handle("samples")["pending"], 1)
        ws.handle("search/archives", dict(request, name="private", setup={"seed": 42}, settings=job))
        self.assertEqual(import_archives(self.db, self.folder, []), 1)
        self.assertEqual(import_archives(self.db, self.folder, []), 0)
        self.assertEqual(self.db.stats()["pending"], 1)

    def test_exact_overrides_weaker_targets(self):
        tree = Search(generate(42, 18), GOALS)
        self.db.add([root_record(tree)])
        tree.puct = True
        edge = next(iter(tree.root.edges.values()))
        edge.visits = 65
        self.db.add([root_record(tree)])
        edge.visits = 0
        while tree.solve(tree.root, [], 0.1):
            pass
        exact = root_record(tree)
        self.assertEqual(exact["kind"], EXACT)
        self.assertEqual(exact["value"][0], tree.root.value.win)
        self.assertEqual(exact["counts"][action_key(tree.root.best.move)], 1)
        self.db.add([exact])
        self.assertEqual(self.db.stats()["positions"], 1)
        self.assertEqual(self.db.stats()["exact"], 1)
        tree.own = 1 - tree.own
        self.assertAlmostEqual(root_record(tree)["value"][0], 1 - tree.root.value.win)

    @unittest.skipUnless(TRAINING, "需要 PyTorch")
    def test_puct_targeted_search_skips_ancestors(self):
        torch.set_num_threads(1)
        tree = Search(new_game(42), GOALS, NeuralPolicy(Network()))
        tree.visit_policy(64, random.Random(13))
        self.assertEqual(root_record(tree)["kind"], POLICY)
        edge = tree.root.best
        child = tree.follow(tree.root, edge)
        tree.commit(1, tree.puct_sample(child, [(tree.root, edge)], random.Random(32)))
        self.assertEqual(root_record(tree)["kind"], PENDING)
        self.assertFalse(child.biased)
        opts = options({})
        args = {"actions": [edge.id], "samples": 1}
        list(tree.run(tree.job(args, opts, True), opts, Event()))
        saved = {
            "settings": {"ownStrategy": "win-rate", "opponentStrategy": "win-rate"},
            "checkpoint": checkpoint(tree),
        }
        other = restore(tree.root.state, saved)
        self.assertEqual(other.sample_source, tree.sample_source)
        self.assertEqual(root_record(other)["kind"], PENDING)

    @unittest.skipUnless(TRAINING, "需要 PyTorch")
    def test_reanalysis_and_mixing(self):
        torch.set_num_threads(1)
        net = Network()
        model = self.folder / "test.json"
        save(model, export(NeuralPolicy(net), 2, 10))
        self.db.add([root_record(Search(new_game(42), GOALS))])
        self.assertEqual(reanalyze(self.db, model, 64, 1), 1)
        self.assertEqual(reanalyze(self.db, model, 64, 1), 0)
        row = next(self.db.records())
        self.assertEqual(row["epoch"], 2)
        sample = training_example(row)
        self.assertIsNone(sample[-1])
        self.assertAlmostEqual(sum(sample[-2]), 1)
        update(net, torch.optim.AdamW(net.parameters()), [sample])
        self.assertIsNone(net.value[-1].weight.grad)
        self.assertIsNotNone(net.policy[-1].weight.grad)
        tree = Search(generate(42, 18), GOALS)
        while tree.solve(tree.root, [], 0.1):
            pass
        self.db.add([root_record(tree)])
        args = parse_args(
            [
                "--samples",
                str(self.db.path),
                "--run",
                str(self.folder / "run"),
                "--workers",
                "1",
                "--games",
                "1",
                "--simulations",
                "1",
                "--eval-games",
                "1",
            ]
        )
        result = train(args)
        self.assertEqual(result["searchSamples"], 2)
        self.assertEqual(result["exactSamples"], 1)
        self.assertEqual(result["replay"], result["decisions"])
        args.resume = True
        args.sample_share = 0
        self.assertEqual(train(args)["searchSamples"], 0)
