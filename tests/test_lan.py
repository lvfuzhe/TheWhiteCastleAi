import gzip
import importlib.util
import json
import multiprocessing
import socket
import tempfile
import unittest
from collections import deque
from pathlib import Path
from unittest.mock import patch

from castle import lan
from castle.policy import MODEL
from castle.training import Training


def simulate_rounds(argv, connection, command):
    """Consume the real queue and replay samples without updating a network."""
    from castle.offline import offline_examples
    from castle.selfplay import live_round, parse_args

    args = parse_args(argv["options"])
    buffer, used = deque(), set()
    remaining = args.target_games
    for number in range(1, args.epochs + 1):
        count = min(remaining, args.games)
        entries = live_round(argv["inbox"], buffer, count, used, lambda *args: None)
        for seed, _ in offline_examples(entries, args.run, args.initial_model):
            used.add(seed)
        remaining -= count
        connection.send(
            (
                "progress",
                {
                    "stage": "saved",
                    "roundGames": count,
                    "round": number,
                    "epoch": number,
                    "target": 1,
                    "done": 1,
                    "totalGames": len(used),
                },
            )
        )
    connection.send(("completed", None))
    connection.close()


class LanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.model = MODEL.parent / "puct" / "best.json"
        self.training = Training(root / "run", self.model, root)
        self.addCleanup(self.training.close)
        self.hub = self.training.hub = lan.Hub(self.training, "initial", 101, 2)
        self.hub.listen(("127.0.0.1", 0))
        status = self.hub.status()
        self.remote = lan.connection(status["address"], status["port"], status["token"])

    def call(self, route, body=b""):
        return lan.request(**self.remote, route=route, body=body)

    def test_promotion_and_fixed_distribution(self):
        self.training.run.mkdir()
        hub = self.hub
        hub.enable_training(multiprocessing.get_context("spawn").Queue(), "best", 5, 5)
        data = json.loads(hub.model)
        (self.training.run / "best.json").write_bytes(hub.model)
        initial_epoch = data["epoch"]
        data["epoch"] = initial_epoch + 1
        data["weights"]["priorRemaining"] = 42
        (self.training.run / "latest.json").write_text(json.dumps(data))
        hub.saved(5)
        self.assertEqual(hub.epoch, initial_epoch)
        (self.training.run / "best.json").write_text(json.dumps(data))
        hub.saved(5)
        self.assertEqual(hub.epoch, initial_epoch + 1)
        hub.follow = "fixed"
        (self.training.run / "best.json").write_bytes(self.model.read_bytes())
        hub.saved(5)
        self.assertEqual(hub.epoch, initial_epoch + 1)

    def test_backlog_and_pinned_weights(self):
        hub = self.hub
        with self.assertRaises(ValueError):
            hub.enable_training(None, "latest", 4, 5)
        hub.batch = 2
        hub.enable_training(multiprocessing.get_context("spawn").Queue(), "latest", 3, 2)
        first = self.call("/claim", b"a" * 32)
        old = self.call("/claim", b"b" * 32)
        self.assertEqual(old["games"], 1)
        self.assertEqual(self.call("/claim", b"c" * 32), {"complete": False})
        del hub.leases[first["ticket"]]
        hub.done = 2
        self.assertEqual(self.call("/claim", b"c" * 32), {"complete": False})
        self.training.run.mkdir()
        data = json.loads(hub.model)
        data["epoch"] = 70
        data["weights"]["priorRemaining"] = 42
        (self.training.run / "latest.json").write_text(json.dumps(data))
        hub.saved(2)
        new = self.call("/claim", b"c" * 32)
        self.assertEqual(new["epoch"], 70)
        self.assertEqual(self.call("/model", old["ticket"].encode()), self.model.read_bytes())
        self.assertEqual(json.loads(self.call("/model", new["ticket"].encode())), data)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_live_queue_with_simulated_training(self):
        self.hub.close()
        self.training.hub = None
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        data = {
            "address": "127.0.0.1",
            "port": port,
            "model": "initial",
            "simulations": 2,
            "targetGames": 3,
            "batch": 2,
            "live": True,
            "resume": False,
            "settings": {"games": 2},
            "backlog": 2,
            "follow": "fixed",
        }
        with patch("castle.training.worker", simulate_rounds):
            status = self.training.network("open", data)
        monitor = self.training.monitor
        remote = lan.connection(data["address"], port, status["lan"]["token"])
        lan.collect(remote, 1, self.training.exports, lambda **p: None, lambda: None)
        monitor.join(30)
        self.assertEqual(self.training.state, "completed")
        self.assertEqual(self.training.hub.trained, 3)
        self.assertEqual(self.training.progress["round"], 2)
        self.assertFalse(self.training.run.exists())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_live_course(self):
        self.hub.close()
        self.training.hub = None
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        data = {
            "address": "127.0.0.1",
            "port": port,
            "model": "initial",
            "simulations": 2,
            "targetGames": 2,
            "live": True,
            "resume": False,
            "settings": {"games": 1, "boardSeed": 42, "boardLimit": 1, "workers": 1, "evalGames": 1},
        }
        status = self.training.network("open", data)
        monitor = self.training.monitor
        remote = lan.connection(data["address"], port, status["lan"]["token"])
        lan.collect(remote, 1, self.training.exports, lambda **p: None, lambda: None)
        monitor.join(120)
        self.assertEqual(self.training.state, "completed", self.training.error)
        rows = lan.read_history(self.training.run)
        self.assertEqual([r["course"]["board"] for r in rows], [42, 43])
        self.assertEqual([r["course"]["focused"] for r in rows], [1, 1])
        packages = sorted(
            (lan.read_package(p) for p in self.training.imports.glob("*.gz")),
            key=lambda p: p["courseEpoch"],
        )
        self.assertEqual([p["games"][0]["board"] for p in packages], [42, 43])
        self.assertEqual(packages[1]["epoch"], 1)
        self.assertEqual(self.training.hub.trained, 2)
        self.training.network("close", {})
        data.update(resume=True, targetGames=1, model="latest")
        status = self.training.network("open", data)
        monitor = self.training.monitor
        remote = lan.connection(data["address"], port, status["lan"]["token"])
        lan.collect(remote, 1, self.training.exports, lambda **p: None, lambda: None)
        monitor.join(120)
        self.assertEqual(self.training.state, "completed", self.training.error)
        self.assertEqual(lan.read_history(self.training.run)[-1]["course"]["board"], 44)

    def test_course_expiration(self):
        self.hub.course_mode = True
        self.assertEqual(self.call("/claim", b"a" * 32), {"complete": False})
        self.hub.publish([42, 12, 0], {"board": 42}, 7)
        self.hub.batch = 2
        first = self.call("/claim", b"a" * 32)
        other = self.call("/claim", b"b" * 32)
        self.assertEqual([b for b, _ in first["schedule"] + other["schedule"]], [42, 12, 0])
        self.assertEqual(len({s for _, s in first["schedule"] + other["schedule"]}), 3)
        self.hub.leases[first["ticket"]]["until"] = 0
        retry = self.call("/claim", b"c" * 32)
        self.assertEqual(first["schedule"], retry["schedule"])
        package = {
            "format": lan.COURSE_FORMAT,
            "model": retry["identity"],
            "epoch": retry["epoch"],
            "alpha": 0,
            "courseEpoch": 7,
            "simulations": 2,
            "games": [{"board": 99, "seed": seed} for _, seed in retry["schedule"]],
        }
        with self.assertRaisesRegex(ValueError, "盘面不匹配"):
            self.hub.handle(
                "/submit", retry["ticket"].encode() + gzip.compress(json.dumps(package).encode())
            )
        self.assertEqual(self.hub.done, 0)
        self.assertEqual(self.call("/claim", b"d" * 32), {"complete": False})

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
