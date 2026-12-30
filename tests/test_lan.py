import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from castle import lan
from castle.policy import MODEL
from castle.training import Training


class LanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.model = MODEL.parent / "puct" / "best.json"
        self.training = Training(root / "run", self.model, root / "samples.sqlite3")
        self.addCleanup(self.training.close)
        self.hub = self.training.hub = lan.Hub(self.training, "initial", 101, 2)
        self.hub.listen(("127.0.0.1", 0))
        status = self.hub.status()
        self.remote = lan.connection(status["address"], status["port"], status["token"])

    def call(self, route, body=b""):
        return lan.request(**self.remote, route=route, body=body)

    def test_claims_and_expiration(self):
        with self.assertRaises(ValueError):
            lan.endpoint("0.0.0.0", 5078)
        with self.assertRaises(ValueError):
            lan.request(**(self.remote | {"token": "0" * 32}), route="/model")
        with self.assertRaises(ValueError):
            self.training.start({})
        first = self.call("/claim", b"a" * 32)
        self.assertEqual(first, self.call("/claim", b"a" * 32))
        second = self.call("/claim", b"b" * 32)
        self.assertEqual((first["games"], second["games"]), (100, 1))
        self.assertEqual(self.call("/claim", b"c" * 32), {"complete": False})
        self.call("/renew", second["ticket"].encode())
        self.hub.leases[first["ticket"]]["until"] = 0
        third = self.call("/claim", b"c" * 32)
        self.assertEqual(third["games"], 100)
        self.assertNotEqual(first["ticket"], third["ticket"])
        with self.assertRaises(ValueError):
            self.call("/submit", first["ticket"].encode())
        self.assertEqual(self.hub.status()["assigned"], 101)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_transfer_and_idempotent_import(self):
        self.hub.target = 1
        frames = []
        output = self.training.exports
        lan.collect(self.remote, 1, output, lambda **p: frames.append(p), lambda: None)
        self.assertEqual(frames[-1]["stage"], "uploaded")
        self.assertEqual(self.hub.done, 1)
        self.assertEqual(self.training.available_games([]), 1)
        ticket = next(iter(self.hub.receipts)).encode()
        raw = next(output.glob("*.gz")).read_bytes()
        self.assertEqual(self.call("/submit", ticket + raw), {"done": 1, "complete": True})
        self.hub.target = 2
        other = self.call("/claim", b"b" * 32)["ticket"].encode()
        package = json.loads(gzip.decompress(raw))
        for change in ({"simulations": 4}, {"model": "0" * 64}, {"epoch": 0}):
            with self.assertRaises(ValueError):
                self.call("/submit", other + gzip.compress(json.dumps(package | change).encode()))
        self.assertEqual(self.call("/submit", other + raw), {"done": 1, "complete": False})
        self.assertEqual(self.training.available_games([]), 1)
        self.assertFalse(self.training.run.exists())
