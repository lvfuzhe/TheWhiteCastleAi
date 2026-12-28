import hashlib
import json
import random
import unittest
from pathlib import Path

from castle import editor
from castle.actions import actions
from castle.catalog import ANY, Effect, catalog
from castle.rules import generate, resolve, step
from castle.search import Search
from castle.state import FINISHED, new_game, scores
from castle.storage import deserialize, serialize


def digest(data):
    raw = json.dumps(data, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


class Compatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.duels = json.loads(Path(__file__).with_name("duels.json").read_text())

    def test_web_examples(self):
        # Full PositionView output from the original .NET web project, including Chinese labels.
        for seed, duel in self.duels.items():
            with self.subTest(seed=seed):
                positions = [editor.view(generate(int(seed), hand), 0) for hand in range(19)]
                self.assertEqual(digest(positions), duel["positions"])

    def test_legal_actions_and_scores_on_original_traces(self):
        for seed, duel in self.duels.items():
            with self.subTest(seed=seed):
                s = new_game(int(seed))
                result = []
                for cmd in duel["commands"].split():
                    while s.chance:
                        resolve(s)
                    editor.validate(s)
                    moves = {m.id: m for m in actions(s)}
                    result.append({"id": cmd, "actions": list(moves), "hand": s.hand, "active": s.active})
                    step(s, moves[cmd])
                self.assertEqual(s.phase, FINISHED)
                self.assertEqual(digest(result), duel["decisions"])
                self.assertEqual(digest(scores(s)), duel["scores"])

    def test_board_art(self):
        root = Path(__file__).resolve().parents[1] / "web" / "art"
        for group in ("cards", "gardens", "yards", "daimyo", "starting"):
            for item in catalog()[group]:
                self.assertTrue((root / (item["asset"][4:] + ".png")).is_file(), item)

    def test_roundtrip_at_arbitrary_decisions(self):
        rng = random.Random(41)
        for seed in range(16):
            s = new_game(seed)
            while s.phase != FINISHED:
                if s.chance:
                    resolve(s)
                else:
                    stored = json.loads(
                        json.dumps(
                            {"state": serialize(s), "bridgeBeforePlacement": s.bridgeBeforePlacement}
                        )
                    )
                    restored = deserialize(stored)
                    self.assertEqual(editor.view(restored, 0), editor.view(s, 0))
                    step(s, rng.choice(actions(s)))

    def test_refill_weight_and_tie_break(self):
        # Original web endgame test: the two possible refills lead to a tie win and a one-point loss.
        s = new_game(6157)
        s.phase, s.round, s.turn, s.active, s.placed = 1, 3, 5, 0, True
        s.upcomingDice = []
        s.rooms[:3] = [0, 102, 110]
        s.roomColors = [1] * 13
        s.roomColors[1] = 0
        s.players[0].resources[0] = 7
        s.players[0].resources[6] = 1
        s.players[1].resources[5] = 3
        s.rebuild()
        s.players[0].lanternCards = [x for x in s.stewardDeck if x not in (107, 112)]
        s.rebuild()
        s.tasks = [Effect("gain", 1, ANY), Effect("refill-room", 1, 0), Effect("tile-red")]
        t = Search(s, ("win-rate", "win-rate"))
        self.assertFalse(t.solve(t.root, [], 2))
        v = t.root.value
        self.assertEqual((v.win, v.margin, v.low, v.high), (0.5, -0.5, -1, 0))
        self.assertEqual(t.root.stats.n, 0)
