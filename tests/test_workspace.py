import copy
import tempfile
import unittest
from pathlib import Path

from castle.policy import BASELINE, FEATURES, MODEL, Policy, features
from castle.rules import actions, generate
from castle.workspace import Workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Workspace(directory.name, MODEL, training_dir=Path(directory.name) / "training")
        self.api = self.workspace.handle
        self.request = {
            "revision": 0,
            "path": [],
            "ownStrategy": "win-rate",
            "opponentStrategy": "win-rate",
        }

    def test_new_browser_search_requires_neural_network(self):
        with self.assertRaisesRegex(ValueError, "神经网络"):
            self.api("tree", dict(self.request, policy="active"))
        self.assertIsNone(self.workspace.tree)
        self.assertFalse(self.api("policy")["models"])

    def test_edit_stage_and_conflict(self):
        original = self.api("position")
        for stage in [{"hand": 0}, {"hand": 18}, {"hand": 6, "roundEnd": True}]:
            preview = self.api("position/stage", {"edits": original, "stage": stage})
            self.assertEqual(self.api("position"), original)
            self.assertEqual(preview["hand"], stage["hand"])
            self.assertEqual(
                sum(d["space"] >= 0 for d in preview["board"]["dice"]), {0: 0, 18: 5, 6: 6}[stage["hand"]]
            )
        with self.assertRaises(ValueError):
            invalid = copy.deepcopy(original)
            invalid["players"][0]["resources"][0] = 8
            self.api("position", invalid)
        self.assertEqual(self.api("position"), original)
        applied = self.api("position", dict(preview, stage=stage))
        self.assertEqual(applied["phase"], "RoundEnd")
        self.assertTrue(applied["waitingForRoll"])
        with self.assertRaises(ValueError):
            self.api("position", original)
        self.request["revision"] = 1
        next_turn = self.api("tree/roll", dict(self.request, dice=[5, 1, 4] * 3))
        self.assertEqual(next_turn["hand"], 7)
        self.assertEqual([d["value"] for d in next_turn["position"]["board"]["dice"]], [1, 4, 5] * 3)
        self.assertEqual(self.api("tree", self.request)["naturalVisits"], 0)
        job = dict(self.request, id="preset-roll", samples=1, actions=[next_turn["actions"][0]["id"]])
        job["path"] = next_turn["path"]
        list(self.workspace.start(job, True))
        root = self.api("tree", self.request)
        self.assertEqual(root["naturalVisits"], 0)
        self.assertIsNone(root["reply"]["winRate"])

    def test_branch_and_archives(self):
        r = self.request
        start = self.api("tree", r)
        a, b, c = start["actions"][:3]
        limited = self.api("tree/placement-filter", dict(r, actions=[a["id"], b["id"]]))
        self.assertEqual([e["id"] for e in limited["actions"] if not e["filteredOut"]], [a["id"], b["id"]])
        with self.assertRaises(ValueError):
            self.workspace.start(dict(r, id="bad", actions=[c["id"]], samples=1), True)
        job = self.workspace.start(dict(r, id="compare", actions=[a["id"], b["id"]], samples=2), True)
        final = list(job)[-1]
        self.assertEqual((final["completed"], final["status"]), (4, "complete"))
        self.assertEqual([a["visits"] for a in final["tree"]["actions"][:3]], [2, 2, 0])
        result = self.api("tree/branch/close-below", dict(r, id=a["id"], below=[b["id"]]))
        self.assertTrue(result["actions"][1]["closed"])
        self.assertEqual(result["recommendations"]["leader"], a["id"])
        self.assertTrue(self.api("tree", dict(r, path=[b["link"]]))["pathClosed"])
        settings = dict(r, samples=2)
        save = dict(r, name="搜索", setup={"seed": 42, "hand": 1}, settings=settings)
        info = self.api("search/archives", save)
        self.api("setup", {"seed": 0, "hand": 2})
        restored = self.api("search/archives/load", {"id": info["id"], "revision": 1})["tree"]
        for k in ("reply", "result", "actions", "placementFilter", "recommendations"):
            self.assertEqual(restored[k], result[k], k)
        self.assertTrue(self.api("policy")["archive"])
        continued = self.api("tree", {"revision": 2, "policy": "active"})
        self.assertEqual(continued["actions"], result["actions"])
        self.assertFalse(continued["puct"])
        r["revision"] = 2
        self.api("tree/branch", dict(r, id=b["id"], closed=False))
        child = self.api("tree", dict(r, path=[a["link"]]))
        snapshot = self.api("configurations", dict(r, path=child["path"], setup=save["setup"], name="局面"))
        loaded = self.api("configurations/load", {"id": snapshot["id"], "revision": 2})
        self.assertEqual(loaded["position"]["board"], child["position"]["board"])
        self.assertEqual(loaded["setup"]["hand"], child["hand"])
        self.assertEqual(self.api("tree", dict(r, revision=3))["rootSamples"], 0)

    def test_cancellation_and_policy_switch(self):
        job = self.workspace.start(dict(self.request, id="live"), False)
        first = next(job)
        self.assertGreater(first["iterations"], 0)
        with self.assertRaises(ValueError):
            self.api("setup", {"hand": 0, "seed": 42})
        self.api("search/stop", {"id": "live"})
        self.assertEqual(list(job)[-1]["status"], "stopped")
        self.assertEqual(self.api("tree", self.request)["rootSamples"], first["iterations"])
        self.assertEqual(self.api("tree", dict(self.request, policy="model"))["rootSamples"], 0)
        self.assertEqual(self.api("policy")["policy"], "model")

    def test_exact_and_invalidation(self):
        self.api("setup", {"seed": 42, "hand": 18})
        r = dict(self.request, revision=1)

        def solve():
            for _ in range(100):
                result = self.api("tree", r)
                if not result["proofPending"]:
                    return result
            self.fail("unfinished proof")

        result = solve()
        self.assertTrue(result["reply"]["exact"])
        order = result["recommendations"]["order"]
        self.assertEqual(order[0], result["recommendations"]["leader"])
        replies = {a["id"]: a["reply"] for a in result["actions"]}
        scores = [(replies[k]["winRate"], replies[k]["margin"]) for k in order]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(a["reply"]["exact"] for a in result["actions"]))
        self.assertEqual(result["rootSamples"], 0)
        for a in result["actions"]:
            leaf = self.api("tree", dict(r, path=a["reply"]["path"]))
            self.assertIn(leaf["kind"], ("terminal", "chance"))
        worse = min(result["actions"], key=lambda a: a["reply"]["margin"])
        self.api("tree/placement-filter", dict(r, actions=[worse["id"]]))
        self.assertEqual(solve()["reply"]["margin"], worse["reply"]["margin"])
        self.api("tree/placement-filter", dict(r, actions=[]))
        self.assertEqual(solve()["reply"]["margin"], result["reply"]["margin"])

    def test_features_and_portable_model(self):
        s = generate(42, 8)
        moves = actions(s)
        rows, prior = features(s, moves)
        self.assertEqual(len(rows[0]), len(FEATURES))
        self.assertEqual(BASELINE.rank(s, moves), prior)
        self.assertEqual(Policy([0.0] * len(FEATURES)).rank(s, moves), prior)
        trained = Policy.load(MODEL)
        self.assertNotEqual(trained.rank(s, moves), prior)
        other = s.clone()
        other.upcomingDice = [1] * 9
        other.stewardDeck.reverse()
        other.diplomatDeck.reverse()
        self.assertEqual(features(other, moves), (rows, prior))
        self.assertTrue(all(isinstance(k, str) for k in FEATURES))

    def test_two_hand_proof_after_search_archive(self):
        self.api("setup", {"seed": 42, "hand": 17})
        r = dict(self.request, revision=1, policy="model")
        tree = self.api("tree", r)
        last = list(
            self.workspace.start(dict(r, id="end", actions=[tree["actions"][0]["id"]], samples=1), True)
        )[-1]
        self.assertEqual(last["iterations"], 1)
        for _ in range(500):
            if not self.workspace.tree.solve(self.workspace.tree.root, [], 0.2):
                break
        result = self.api("tree", r)
        self.assertTrue(result["reply"]["exact"])
        self.assertAlmostEqual(result["reply"]["winRate"], 4 / 7)
        self.assertAlmostEqual(result["reply"]["margin"], -9 / 7)
        self.assertEqual([result["reply"][k] for k in ("refillMarginMin", "refillMarginMax")], [-5, 0])
        save = dict(r, name="残局", setup={"seed": 42, "hand": 17}, settings=dict(r, samples=1))
        info = self.api("search/archives", save)
        loaded = self.api("search/archives/load", {"id": info["id"], "revision": 1})
        self.assertEqual(loaded["settings"]["policy"], "model")
        self.assertEqual(loaded["tree"]["reply"], result["reply"])
        self.assertEqual(loaded["tree"]["rootSamples"], 1)
