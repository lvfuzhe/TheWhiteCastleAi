import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from castle import experiment
from castle.runlock import exclusive


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(experiment, "ROOT", self.root))

    def test_pause_and_lock(self):
        self.assertFalse(experiment.status()["running"])
        with exclusive(self.root / "worker.lock"):
            self.assertTrue(experiment.status()["running"])
            self.assertTrue(experiment.control("pause")["pausing"])
        self.assertFalse(experiment.status()["running"])

    def test_resume_skips_saved_matches(self):
        try:
            from castle import selfplay
        except ImportError:
            self.skipTest("需要训练环境")
        (self.root / "69.json").touch()
        state = {"results": {"A vs 69 · 64": {"games": 512}}}
        with (
            patch.object(experiment, "ROUNDS", 1),
            patch.object(selfplay, "train") as train,
            patch.object(selfplay.Policy, "load"),
            patch.object(selfplay, "Arena") as arena,
            patch.object(selfplay, "summarize", return_value={"games": 512}),
        ):
            experiment.execute(state)
        args = [call.args[0] for call in train.call_args_list]
        self.assertEqual([a.simulations for a in args], [32, 64])
        self.assertEqual(args[0].seed, args[1].seed)
        self.assertEqual(args[0].initial_model, args[1].initial_model)
        self.assertNotEqual(args[0].run, args[1].run)
        self.assertTrue(all(a.sample_share == 0 for a in args))
        calls = arena.return_value.__enter__.return_value.run.call_args_list
        self.assertEqual([c.args[2] for c in calls], [64, 64, 0, 0, 0])
        self.assertTrue(all(len(c.args[1]) == 256 for c in calls))
        self.assertTrue(state["complete"])
        self.assertEqual(len(state["results"]), 6)

    def test_restore_final_export(self):
        try:
            import torch

            from castle.neural import Network
        except ImportError:
            self.skipTest("需要训练环境")
        (self.root / "69.json").touch()
        (self.root / "pause").touch()
        folder = self.root / "A"
        folder.mkdir()
        torch.save(
            {"epoch": 5, "totalGames": 2500, "net": Network().state_dict()}, folder / "checkpoint.pt"
        )
        state = {}
        experiment.execute(state)
        self.assertEqual(state["counts"]["A"], 2500)
        self.assertTrue((folder / "latest.json").is_file())
