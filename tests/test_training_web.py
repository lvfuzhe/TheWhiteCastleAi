import importlib.util
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from castle.policy import MODEL
from castle.server import create_server
from castle.training import validate
from castle.workspace import Workspace

TRAINING = importlib.util.find_spec("torch") and importlib.util.find_spec("numpy")
BUNDLED = MODEL.parent / "puct" / "best.json"


class TrainingWebTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.run = self.root / "run"
        self.server = create_server(0, self.root / "data", BUNDLED, training_dir=self.run)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def api(self, action, data=None):
        url = f"http://127.0.0.1:{self.server.server_port}/api/{action}"
        body = json.dumps(data).encode() if data is not None else None
        # The first training request may also load PyTorch for device discovery.
        timeout = 180 if action in ("training/start", "training/status") else 10
        with urlopen(Request(url, body, {"Content-Type": "application/json"}), timeout=timeout) as response:
            return json.load(response)

    def rejected(self, action, data):
        with self.assertRaises(HTTPError) as error:
            self.api(action, data)
        self.assertEqual(error.exception.code, 400)
        error.exception.close()

    def wait(self, state):
        # Windows spawn imports PyTorch in a fresh interpreter before the first progress event.
        started = time.monotonic()
        deadline = started + 60
        while time.monotonic() < deadline:
            job = self.api("training/status")
            self.assertNotEqual(job["state"], "failed", job["error"])
            if job["state"] == state:
                return job
            if job["active"] and job["progress"] is None:
                deadline = started + 180
            time.sleep(0.1)
        self.fail(f"waiting for {state}, last status {job}")

    @unittest.skipUnless(TRAINING, "requires torch")
    def test_course_resume(self):
        settings = {
            "games": 1,
            "targetGames": 1,
            "workers": 1,
            "simulations": 2,
            "evalGames": 1,
            "boardSeed": 42,
            "boardLimit": 1,
        }
        for resume, board in ((False, 42), (True, 43)):
            self.api("training/start", {"resume": resume, "settings": settings})
            self.wait("completed")
            course = self.api("training")["rows"][-1]["course"]
            self.assertEqual(course["board"], board)
            self.assertEqual(course["status"], "limit")
            self.assertGreater(course["frozen"]["reviewed"], 0)

    def test_validation_and_no_arbitrary_output_paths(self):
        job = self.api("training/status")
        self.assertFalse(job["active"])
        for key, value in {
            "lr": 0.000025,
            "simulations": 96,
            "evalGames": 32,
            "targetGames": 10000,
            "games": 500,
            "epochs": 20,
            "saveEvery": 5,
            "batchSize": 256,
            "capacity": 131072,
        }.items():
            self.assertEqual(job["settings"][key], value)
        validate({"lr": 0.00002, "saveEvery": 0, "updates": 12})
        for settings in (
            {"epochs": 0},
            {"saveEvery": -1},
            {"lr": 0},
            {"targetGames": 0},
            {"games": 1.5},
            {"workers": True},
            {"lr": float("nan")},
            {"run": "models/puct"},
            {"samples": "other.db"},
        ):
            with self.assertRaises(ValueError):
                validate(settings)
        self.rejected("training/start", {"resume": False, "settings": {"workers": 0}})
        self.rejected("training/start", {"resume": True, "settings": {}})
        self.rejected("training/stop", {"id": "unknown"})
        self.assertFalse(self.run.exists())
        with self.assertRaises(ValueError):
            Workspace(self.root, BUNDLED, training_dir=BUNDLED.parent)

    @unittest.skipUnless(TRAINING, "需要 PyTorch")
    def test_offline_exchange_and_mixed_resume(self):
        settings = {
            "games": 1,
            "targetGames": 2,
            "workers": 1,
            "simulations": 1,
            "evalGames": 1,
            "updates": 1,
            "batchSize": 16,
        }
        self.api("training/start", {"resume": False, "settings": settings, "mode": "generate"})
        self.wait("completed")
        self.assertFalse(self.run.exists())
        path = next((self.root / "data" / "exports").glob("*.gz"))
        url = f"http://127.0.0.1:{self.server.server_port}/api/training/import"
        for expected in (2, 0):
            with urlopen(Request(url, path.read_bytes()), timeout=15) as response:
                self.assertEqual(json.load(response)["added"], expected)
        settings["targetGames"] = 1
        self.api("training/start", {"resume": False, "settings": settings, "mode": "offline"})
        self.assertEqual(self.wait("completed")["offlineGames"], 1)
        settings.update(targetGames=2, games=2)
        self.api("training/start", {"resume": True, "settings": settings, "mode": "mixed"})
        job = self.wait("completed")
        self.assertEqual((job["totalGames"], job["offlineGames"]), (3, 0))
        rows = self.api("training")["rows"]
        self.assertEqual([row["importedGames"] for row in rows], [1, 1])
        remaining = json.loads(BUNDLED.read_text())["weights"].get("priorRemaining", 10000)
        self.assertEqual(rows[-1]["heuristicAlpha"], max(0, remaining - 3) / 10000)
        self.rejected("training/start", {"resume": True, "settings": settings, "mode": "offline"})

    @unittest.skipUnless(TRAINING, "需要 PyTorch")
    def test_partial_round_and_dynamic_updates(self):
        settings = {
            "games": 2,
            "targetGames": 3,
            "workers": 1,
            "simulations": 1,
            "evalGames": 1,
            "batchSize": 32,
        }
        job = self.api("training/start", {"resume": False, "settings": settings})
        self.assertEqual(job["settings"]["epochs"], 2)
        self.assertEqual(self.wait("completed")["totalGames"], 3)
        rows = self.api("training")["rows"]
        self.assertEqual([r["games"] for r in rows], [2, 1])
        for row in rows:
            self.assertEqual(row["updates"], (3 * row["decisions"] + 63) // 64)

    @unittest.skipUnless(TRAINING, "需要 PyTorch")
    def test_pause_finish_resume_and_stop(self):
        settings = {
            "epochs": 3,
            "games": 2,
            "workers": 1,
            "simulations": 1,
            "evalGames": 1,
            "updates": 1,
            "batchSize": 32,
            "lr": 0.0001,
        }
        payload = {"resume": False, "settings": settings}
        job = self.api("training/start", payload)
        first = {"id": job["id"]}
        self.api("training/pause", first)
        paused = self.wait("paused")
        self.assertEqual(paused["progress"]["epoch"], 1)
        from castle.selfplay import parse_args, train

        with self.assertRaisesRegex(ValueError, "已有训练任务"):
            train(parse_args(["--run", str(self.run), "--resume"]))
        self.rejected("training/start", payload)
        self.rejected("training/resume", {"id": "old"})
        self.assertEqual(self.api("training/status")["progress"], paused["progress"])
        self.api("training/resume", first)
        self.api("training/finish", first)
        saved = self.wait("stopped")
        self.assertTrue(saved["checkpoint"])
        self.assertEqual(saved["progress"]["stage"], "saved")
        self.assertEqual(len(self.api("training")["rows"]), 1)
        self.assertFalse((self.run / "history").exists())
        self.assertTrue((self.run / "best.json").is_file())
        self.rejected("training/start", payload)

        settings.update(epochs=1, games=1, lr=None)
        restart = {"resume": True, "settings": settings}
        self.api("training/start", restart)
        self.rejected("training/stop", first)
        finished = self.wait("completed")
        self.assertEqual(finished["progress"]["totalGames"], 3)
        self.assertEqual(self.api("training")["rows"][-1]["lr"], 0.0001)
        self.assertIn("training/latest.json", [m["id"] for m in self.api("policy")["models"]])
        board = self.api("policy/select", {"revision": 0, "id": "training/latest.json"})
        tree = self.api("tree", {"revision": board["revision"]})
        self.assertEqual(tree["modelInfo"]["epoch"], 2)

        checkpoint = (self.run / "checkpoint.pt").stat().st_mtime_ns
        job = self.api("training/start", restart)
        self.api("training/stop", {"id": job["id"]})
        self.wait("stopped")
        self.assertEqual((self.run / "checkpoint.pt").stat().st_mtime_ns, checkpoint)
        self.assertEqual(len(self.api("training")["rows"]), 2)
        reopened = Workspace(self.root, self.run / "best.json")
        status = reopened.handle("training/status")
        self.assertTrue(status["checkpoint"])
        self.assertEqual(status["settings"]["games"], 500)
        self.assertEqual(status["settings"]["updates"], 0)
        self.assertEqual(status["settings"]["batchSize"], 256)
        self.assertEqual(status["settings"]["capacity"], 131072)
        self.assertEqual(status["settings"]["epochs"], 20)
