"""Fixed, paired self-play comparison. The worker survives browser/server exits."""

import json
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from .runlock import exclusive

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "models" / "ab-69"
GROUPS = {"A": 32, "B": 64}
PAIRS = (("A", "69"), ("B", "69"), ("B", "A"))
SEED = 690042
ROUNDS = 5
GAMES = 500
SEEDS = 256


def status():
    path = ROOT / "status.json"
    data = json.loads(path.read_text()) if path.exists() else {}
    data["running"] = False
    if ROOT.exists():
        try:
            with exclusive(ROOT / "worker.lock"):
                pass
        except ValueError:
            data["running"] = True
    data["pausing"] = (ROOT / "pause").exists() and data["running"]
    return data


def control(action):
    ROOT.mkdir(parents=True, exist_ok=True)
    if action == "pause":
        (ROOT / "pause").touch()
    elif action == "start":
        with (ROOT / "worker.log").open("ab") as log:
            subprocess.Popen(
                [sys.executable, "-m", "castle.experiment"],
                cwd=PROJECT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,
            )
    return status()


def execute(state):
    import torch

    from .selfplay import Arena, Policy, parse_args, save, summarize, train

    torch.set_num_threads(1)
    base = ROOT / "69.json"
    if not base.exists():
        model = json.loads((PROJECT / "models/puct/best.json").read_text())
        if model["epoch"] != 69 or model["totalGames"] != 29096:
            raise ValueError("需要第69代、29096局的基准模型")
        save(base, model)
    models = {"69": base}
    results = state.setdefault("results", {})
    times = state.setdefault("seconds", {})
    counts = state.setdefault("counts", {})
    pause = ROOT / "pause"

    def progress(stage, done, target, **details):
        state.update(stage=stage, done=done, target=target, updated=time.time())
        save(ROOT / "status.json", state)

    for group, budget in GROUPS.items():
        folder = ROOT / group
        models[group] = folder / "latest.json"
        checkpoint = folder / "checkpoint.pt"
        epoch = 0
        if checkpoint.exists():
            snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
            epoch = snapshot["epoch"]
            # Checkpoint is committed before latest.json. Recover a final export after an interruption.
            if epoch == ROUNDS:
                from .neural import Network, NeuralPolicy
                from .selfplay import export

                net = Network()
                net.load_state_dict(snapshot["net"])
                save(models[group], export(NeuralPolicy(net), epoch, snapshot["totalGames"]))
            del snapshot
        counts[group] = epoch * GAMES
        while epoch < ROUNDS:
            if pause.exists():
                return
            state.update(job=group, epoch=epoch + 1)
            progress("loading", 0, 1)
            args = parse_args(
                [
                    "--preset",
                    "10k",
                    "--run",
                    str(folder),
                    "--games",
                    str(GAMES),
                    "--simulations",
                    str(budget),
                    "--seed",
                    str(SEED),
                    "--sample-share",
                    "0",
                    "--inference-device",
                    "cpu",
                    "--eval-games",
                    "8",
                    *(["--resume"] if epoch else ["--initial-model", str(base)]),
                ]
            )
            start = time.monotonic()
            train(args, progress)
            times[group] = times.get(group, 0) + time.monotonic() - start
            epoch += 1
            counts[group] = epoch * GAMES
            progress("saved", 1, 1)

    for budget in (64, 0):
        for left, right in PAIRS:
            key = f"{left} vs {right} · {budget}"
            if key in results:
                continue
            if pause.exists():
                return
            state.update(job=key)
            progress("match", 0, SEEDS)
            seeds = range(2**31 + SEED, 2**31 + SEED + SEEDS)
            with Arena(Policy.load(models[left]), Policy.load(models[right]), 4) as arena:
                results[key] = summarize(list(arena.run("champion", seeds, budget, progress)))
            progress("match", SEEDS, SEEDS)
    state["complete"] = True


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        try:
            stack.enter_context(exclusive(ROOT / "worker.lock"))
        except ValueError:
            return
        path = ROOT / "status.json"
        state = json.loads(path.read_text()) if path.exists() else {}
        if state.get("complete"):
            return
        (ROOT / "pause").unlink(missing_ok=True)
        state.pop("error", None)
        try:
            execute(state)
        except Exception as exc:
            state["error"] = str(exc)
            raise
        finally:
            tmp = ROOT / "final.tmp"
            tmp.write_text(json.dumps(state))
            tmp.replace(path)


if __name__ == "__main__":
    main()
