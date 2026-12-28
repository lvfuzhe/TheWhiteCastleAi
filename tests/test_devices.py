import copy
import importlib.util
import multiprocessing
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from castle.devices import available, resolve
from castle.policy import MODEL, Policy
from castle.rules import generate
from castle.training import validate
from castle.tree import decision_moves
from castle.workspace import Workspace

TRAINING = importlib.util.find_spec("torch") and importlib.util.find_spec("numpy")
if TRAINING:
    import torch

    from castle.arena import Arena, self_play
    from castle.inference import Batcher
    from castle.neural import observe
    from castle.selfplay import Learner, fit_round, parse_args, train, update

BUNDLED = MODEL.parent / "puct" / "best.json"


class SelectionTests(unittest.TestCase):
    def test_priority_and_separate_inference(self):
        for choices in (["cuda", "mps", "cpu"], ["mps", "cpu"], ["cpu"]):
            self.assertEqual(resolve("auto", devices=choices), (choices[0], None))
            self.assertEqual(resolve("auto", devices=choices, inference=True), ("cpu", None))
            self.assertEqual(
                resolve("auto", devices=choices, inference=True, workers=4)[0],
                "cuda" if "cuda" in choices else "cpu",
            )
        device, warning = resolve("cuda", devices=["mps", "cpu"])
        self.assertEqual(device, "cpu")
        self.assertIn("CUDA", warning)
        validate({"device": "auto", "inferenceDevice": "mps"})
        for key in ("device", "inferenceDevice"):
            with self.assertRaises(ValueError):
                validate({key: "invalid"})

    def test_optional_torch(self):
        with patch.dict("sys.modules", {"torch": None}):
            self.assertEqual(available(), [])


@unittest.skipUnless(TRAINING, "需要 PyTorch")
class DeviceTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.policy = Policy.load(BUNDLED)
        self.observations = []
        for hand in (0, 1, 8, 15):
            state = generate(42, hand)
            self.observations.append(observe(state, decision_moves(state)))

    def test_variable_legal_moves_and_portable_exports(self):
        expected = [self.policy.predict(o) for o in self.observations]
        for device in available():
            network = copy.deepcopy(self.policy).use_device(device)
            actual = network.predict_batch(self.observations)
            self.assertEqual(network.device, device)
            self.assertEqual(network.weights, self.policy.weights)
            for (pi, value), (wanted, baseline) in zip(actual, expected, strict=True):
                self.assertEqual(len(pi), len(wanted))
                self.assertAlmostEqual(sum(pi), 1, places=5)
                torch.testing.assert_close(torch.tensor(pi), torch.tensor(wanted), atol=2e-5, rtol=2e-4)
                torch.testing.assert_close(
                    torch.tensor(value[:3]), torch.tensor(baseline[:3]), atol=1e-3, rtol=2e-4
                )

    def test_broker_routes_both_networks_and_refreshes_weights(self):
        other = copy.deepcopy(self.policy)
        with torch.no_grad():
            other.net.value[-1].bias[0].add_(1.0)
        # A separate CPU replica also exercises the refresh path on hosts without a GPU.
        with patch("castle.neural.resolve", return_value=("cpu:0", None)):
            replica = copy.copy(other).use_device("auto")
        broker = Batcher([self.policy, replica], 2, multiprocessing.get_context("spawn"))
        try:
            a, b = broker.endpoints[1]
            for i, player in enumerate((self.policy, other)):
                for pipe, observation in zip((a, b), self.observations):
                    pipe.send((i, observation))
                for pipe, observation in zip((a, b), self.observations):
                    self.assertTrue(pipe.poll(5))
                    _, value = pipe.recv()
                    self.assertAlmostEqual(value.win, player.predict(observation)[1].win, places=5)
            other.net.load_state_dict(self.policy.net.state_dict())
            replica.sync()
            a.send((1, self.observations[0]))
            self.assertTrue(a.poll(5))
            self.assertAlmostEqual(a.recv()[1].win, self.policy.predict(self.observations[0])[1].win)
            self.assertEqual(broker.observations, 5)
        finally:
            broker.close()

    def test_inference_failure_keeps_original_weights(self):
        expected = self.policy.predict(self.observations[0])
        for operation in ("forward", "load_state_dict"):
            with patch("castle.neural.resolve", return_value=("cpu:0", None)):
                replica = copy.copy(self.policy).use_device("auto")
            with patch.object(replica.net, operation, side_effect=RuntimeError("offline")):
                replica.sync()
                self.assertEqual(replica.predict(self.observations[0]), expected)
            self.assertIs(replica.net, self.policy.net)
            self.assertIn("offline", replica.device_warning)

    def test_device_failure_retries_identical_batches_once(self):
        samples = self_play(self.policy, 13, 1)

        def learner():
            net = copy.deepcopy(self.policy.net)
            return Learner(net, torch.optim.AdamW(net.parameters(), lr=1e-4), "cpu")

        def fit(model):
            return fit_round(model, samples, [], 8, 2, random.Random(7), lambda *a, **kw: None)

        reference, test = learner(), learner()
        fit(reference)
        fit(test)
        expected = fit(reference)
        # Exercise the separate replica path on CPU-only hosts. Fail after one optimizer step.
        test.device = "cpu:0"
        index = 0

        def fail_second(*args):
            nonlocal index
            index += 1
            if index == 2:
                raise RuntimeError("accelerator unavailable")
            return update(*args)

        with patch("castle.selfplay.update", side_effect=fail_second):
            self.assertEqual(fit(test), expected)
        self.assertEqual(index, 4)
        self.assertEqual(test.device, "cpu")
        self.assertIn("accelerator unavailable", test.warning)
        torch.testing.assert_close(test.net.state_dict(), reference.net.state_dict())
        torch.testing.assert_close(test.optimizer.state_dict(), reference.optimizer.state_dict())

    def test_search_fallback_and_speed(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("castle.devices.available", return_value=["cpu"]),
        ):
            ws = Workspace(folder, BUNDLED, training_dir=Path(folder) / "run", device="mps")
            root = ws.handle("tree", {"revision": 0})
            self.assertEqual(root["inferenceDevice"], "cpu")
            self.assertIn("MPS", root["inferenceWarning"])
            job = {
                "revision": 0,
                "id": "speed",
                "samples": 2,
                "actions": [a["id"] for a in root["actions"][:2]],
            }
            tree = list(ws.start(job, True))[-1]["tree"]
            self.assertGreater(tree["inferencesPerSecond"], 0)
            with self.assertRaises(ValueError):
                ws.handle("policy/select", {"id": "best.json", "revision": 0, "device": "other"})

    def test_checkpoint_and_accelerated_workers(self):
        device = available()[0]
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            args = parse_args(
                [
                    "--run",
                    str(run),
                    "--workers",
                    "1",
                    "--games",
                    "1",
                    "--simulations",
                    "1",
                    "--eval-games",
                    "1",
                    "--updates",
                    "1",
                    "--sample-share",
                    "0",
                ]
            )
            first = train(args)
            self.assertEqual(first["device"], device)
            self.assertGreater(first["updatesPerSecond"], 0)
            self.assertGreater(first["inferencesPerSecond"], 0)
            saved = torch.load(run / "checkpoint.pt", weights_only=True)
            self.assertTrue(all(v.device.type == "cpu" for v in saved["net"].values()))
            self.assertTrue(
                all(
                    v.device.type == "cpu"
                    for values in saved["optimizer"]["state"].values()
                    for v in values.values()
                    if isinstance(v, torch.Tensor)
                )
            )
            args.device = "cpu"
            args.resume = True
            resumed = train(args)
            self.assertEqual((resumed["device"], resumed["epoch"]), ("cpu", 2))
            state = torch.load(run / "checkpoint.pt", weights_only=True)
            self.assertEqual(state["optimizer"]["state"][0]["step"], 2)
        if device != "cpu":
            with Arena(self.policy, None, 2, inference_device=device) as arena:
                games = list(arena.run("play", [1, 2], 1))
                self.assertEqual(len(games), 2)
                self.assertEqual(arena.metrics()["inferenceDevice"], device)
                self.assertEqual(arena.predictions, arena.batcher.observations)
