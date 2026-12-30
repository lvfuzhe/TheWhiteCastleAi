"""Train from generation 69 and compare the three stage exports."""

import json

import torch

from .experiment import PROJECT, SEED
from .neural import Network, NeuralPolicy
from .runlock import exclusive
from .selfplay import Arena, Policy, export, parse_args, save, summarize, train

ROOT = PROJECT / "models/stage-69"
RUN = ROOT / "train"
BASE = ROOT / "69.json"
STAGES = (10, 20, 30)


def settings(epoch, end):
    return parse_args(
        [
            "--preset",
            "10k",
            "--run",
            str(RUN),
            "--epochs",
            str(end - epoch),
            "--simulations",
            "64",
            "--lr",
            "0.00005",
            "--eval-games",
            "8",
            "--seed",
            str(SEED),
            "--sample-share",
            "0",
            "--inference-device",
            "cpu",
            *(["--resume"] if epoch else ["--initial-model", str(BASE)]),
        ]
    )


def progress(stage, done, target, **details):
    if done % 10 == 0 or done == target:
        save(ROOT / "progress.json", dict(stage=stage, done=done, target=target, **details))


def execute():
    torch.set_num_threads(1)
    if not BASE.exists():
        model = json.loads((PROJECT / "models/puct/best.json").read_text())
        if (model["epoch"], model["totalGames"]) != (69, 29096):
            raise ValueError("Expected generation 69 at 29096 games")
        save(BASE, model)

    checkpoint = RUN / "checkpoint.pt"
    models = {69: BASE, **{n: ROOT / f"round-{n}.json" for n in STAGES}}
    epoch = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        epoch = state["epoch"]
        # A stop can occur between checkpoint commit and stage export.
        if epoch in STAGES:
            net = Network()
            net.load_state_dict(state["net"])
            save(models[epoch], export(NeuralPolicy(net), epoch, state["totalGames"]))
        del state

    for end in STAGES:
        if epoch < end:
            train(settings(epoch, end), progress)
            save(models[end], json.loads((RUN / "latest.json").read_text()))
            epoch = end

    path = ROOT / "results.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    seeds = range(2**31 + SEED, 2**31 + SEED + 64)
    for left, right in [(n, 69) for n in STAGES] + [(30, 10)]:
        key = f"{left} vs {right}"
        if key in results:
            continue

        def report(mode, done, target, match=key):
            progress(match, done, target)

        with Arena(Policy.load(models[left]), Policy.load(models[right]), 4) as arena:
            results[key] = summarize(list(arena.run("champion", seeds, 64, report)))
        save(path, results)
    progress("complete", 30, 30)


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    with exclusive(ROOT / "worker.lock"):
        execute()
