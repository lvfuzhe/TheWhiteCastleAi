"""Train by on-policy self-play and evaluate against the fixed heuristic with swapped seats."""

import argparse
import json
import random
from pathlib import Path

from .policy import BASELINE, FEATURES, MODEL, Policy, play
from .state import new_game


def evaluate(policy, games, seed):
    wins = margin = 0
    for j in range(games):
        for seat in (0, 1):
            policies = [BASELINE, BASELINE]
            policies[seat] = policy
            a, b, win = play(new_game(seed + j), policies, random.Random(seed + j))
            wins += win if seat == 0 else 1 - win
            margin += (a - b) * (1 if seat == 0 else -1)
    return {"games": 2 * games, "wins": wins, "meanMargin": margin / (2 * games)}


def train(args):
    try:
        import torch
        from torch import nn
        from torch.nn.utils.rnn import pad_sequence
    except ModuleNotFoundError as exc:
        raise SystemExit("请在训练环境运行 python -m pip install -r requirements-train.txt") from exc

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    net = nn.Linear(len(FEATURES), 1, bias=False)
    nn.init.zeros_(net.weight)
    if args.resume:
        previous = Policy.load(args.output)
        if not isinstance(previous, Policy):
            raise SystemExit("神经网络请用 python -m castle.selfplay --resume --run <训练目录> 续训。")
        net.weight.data.copy_(torch.tensor([previous.weights]))
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    rng = random.Random(args.seed)
    for epoch in range(args.epochs):
        policy = Policy(net.weight.detach()[0].tolist())
        samples = []
        for _ in range(args.games):
            trace = []
            a, b, win = play(new_game(rng.randrange(1, 2**30)), [policy, policy], rng, trace)
            reward = (1 if win else -1) + max(-1, min(1, (a - b) / 30))
            samples.extend((rows, p, i, reward if seat == 0 else -reward) for seat, rows, p, i in trace)
        # Only legal moves get probability mass. Padding is excluded from log_softmax.
        x = pad_sequence([torch.tensor(r, dtype=torch.float32) for r, _, _, _ in samples], batch_first=True)
        prior = pad_sequence(
            [torch.tensor(p) for _, p, _, _ in samples], batch_first=True, padding_value=-torch.inf
        )
        index = torch.tensor([i for _, _, i, _ in samples])
        advantage = torch.tensor([v for _, _, _, v in samples])
        logp = (prior + net(x).squeeze(-1)).log_softmax(-1)
        loss = -(logp[torch.arange(len(samples)), index] * advantage).mean()
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        print(f"epoch={epoch + 1} decisions={len(samples)} loss={loss.item():.5f}", flush=True)
    policy = Policy(net.weight.detach()[0].tolist())
    stats = evaluate(policy, args.eval_games, 2**30 + args.seed)
    artifact = {
        "version": 1,
        "features": FEATURES,
        "weights": policy.weights,
        "seed": args.seed,
        "epochs": args.epochs,
        "games": args.games,
        "evaluation": stats,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(artifact, indent=2, allow_nan=False), encoding="utf8")
    temporary.replace(args.output)
    return stats


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--games", type=int, default=16, help="self-play games per epoch")
    cli.add_argument("--epochs", type=int, default=10)
    cli.add_argument("--eval-games", type=int, default=10, help="number of paired seeds")
    cli.add_argument("--lr", type=float, default=0.03)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--output", type=Path, default=MODEL)
    cli.add_argument("--resume", action="store_true", help="start from saved policy weights")
    cli.add_argument("--evaluate", action="store_true", help="only play the paired evaluation")
    args = cli.parse_args()
    if min(args.games, args.epochs, args.eval_games, args.lr) <= 0 or not 0 <= args.seed < 2**30:
        cli.error("games, epochs and lr must be positive and seed in [0, 2^30)")
    stats = (
        evaluate(Policy.load(args.output), args.eval_games, 2**30 + args.seed)
        if args.evaluate
        else train(args)
    )
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
