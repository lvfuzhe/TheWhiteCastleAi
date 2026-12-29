import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from castle.offline import FORMAT, import_package, pending, replay
from castle.policy import MODEL, Policy


@unittest.skipUnless(
    importlib.util.find_spec("torch") and importlib.util.find_spec("numpy"), "需要 PyTorch"
)
class OfflineTests(unittest.TestCase):
    def test_replay_matches_live_and_bad_packages_are_atomic(self):
        import numpy as np
        import torch

        from castle.arena import Arena, self_play

        torch.set_num_threads(1)
        model = MODEL.parent / "puct" / "best.json"
        policy = Policy.load(model)
        seed = 2**61 + 45
        with Arena(policy, None, 1) as arena:
            game = next(arena.run("generate", [seed], 3))
        original = self_play(policy, seed, 3)
        recovered = replay(game, 3, training=True)
        for left, right in zip(original, recovered, strict=True):
            for a, b in zip(left, right, strict=True):
                np.testing.assert_array_equal(a, b)

        package = {
            "format": FORMAT,
            "games": [game],
            "epoch": policy.info["epoch"],
            "model": policy.weight_id.hex(),
            "simulations": 3,
            "alpha": policy.weights.get("priorRemaining", 10000) / 10000,
        }
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path, folder = root / "transfer.gz", root / "imports"
            for bad in [
                package | {"format": "other"},
                package | {"model": "0" * 64},
                package | {"games": [game, game | {"result": []}]},
                package | {"simulations": 4},
            ]:
                path.write_bytes(gzip.compress(json.dumps(bad).encode()))
                with self.assertRaises(ValueError):
                    import_package(path, folder, root, model)
                self.assertFalse(folder.exists())
            path.write_bytes(gzip.compress(json.dumps(package).encode()))
            import_package(path, folder, root, model)
            self.assertEqual(len(list(pending(folder, []))), 1)
            self.assertFalse(list(pending(folder, [seed])))
