"""CPU policy iteration: PUCT games, replay updates, paired evaluation and promotion."""

import argparse
import copy
import json
import math
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .arena import Arena
from .neural import FORMAT, Network, NeuralPolicy, batch
from .policy import Policy
from .state import check


def pack(samples):
    # A few contiguous tensors, independent of the number of decisions and legal moves.
    boards, tasks, moves, visits, values = zip(*samples)
    return [
        torch.from_numpy(x)
        for x in (
            np.stack(boards),
            np.concatenate(tasks),
            np.concatenate(moves),
            np.concatenate(visits),
            np.stack(values),
            np.array(list(map(len, tasks))),
            np.array(list(map(len, moves))),
        )
    ]


def unpack(data):
    boards, tasks, moves, visits, values, queue_sizes, counts = (x.numpy() for x in data)
    offsets = counts.cumsum()[:-1]
    return zip(
        boards,
        np.split(tasks, queue_sizes.cumsum()[:-1]),
        np.split(moves, offsets),
        np.split(visits, offsets),
        values,
        strict=True,
    )


def update(net, optimizer, samples):
    inputs = batch([row[:3] for row in samples])
    pi = pad_sequence([torch.from_numpy(row[3]) for row in samples], batch_first=True)
    labels = torch.from_numpy(np.stack([row[4] for row in samples]))
    logits, values = net(*inputs)
    # Avoid 0 * -inf on padded actions. A legal but unexplored action stays in the denominator.
    logp = logits.log_softmax(1).masked_fill(~inputs[-1], 0)
    policy = -(pi * logp).sum(1).mean()
    win = F.binary_cross_entropy_with_logits(values[:, 0], labels[:, 0])
    margin = F.smooth_l1_loss(values[:, 1], labels[:, 1])
    score = F.smooth_l1_loss(values[:, 2], labels[:, 2])
    loss = policy + win + 0.25 * margin + 0.1 * score
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(data, tmp)
    else:
        tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def train(args):
    args.run.mkdir(parents=True, exist_ok=True)
    checkpoint = args.run / "checkpoint.pt"
    if not args.resume:
        check(not any(args.run.iterdir()), "训练目录非空，请用 --resume 续训或选择空目录。")
    torch.manual_seed(args.seed)
    net = Network()
    champion = copy.deepcopy(net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr)
    replay = deque(maxlen=args.capacity)
    epoch = best_epoch = 0
    seed = args.seed
    if args.resume:
        check(checkpoint.is_file(), "未找到 checkpoint.pt，请检查 --run 指定的续训目录。")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        check(state["format"] == FORMAT, "训练存档版本不兼容。")
        seed, epoch, best_epoch = state["seed"], state["epoch"], state["best"]
        net.load_state_dict(state["net"])
        champion.load_state_dict(state["champion"])
        optimizer.load_state_dict(state["optimizer"])
        replay.extend(unpack(state["replay"]))
        del state

    policy, best = NeuralPolicy(net), NeuralPolicy(champion)
    print(
        f"parameters={sum(p.numel() for p in net.parameters())} seed={seed} resumedEpoch={epoch}",
        flush=True,
    )
    with Arena(policy, best, args.workers) as arena:
        start_epoch = epoch + 1
        for epoch in range(start_epoch, start_epoch + args.epochs):
            rng = random.Random(f"train:{seed}:{epoch}")
            seeds = [rng.randrange(1, 2**30) for _ in range(args.games)]
            decisions = 0
            for game in arena.run("play", seeds, args.simulations):
                decisions += len(game)
                replay.extend(game)
            net.train()
            pool = list(replay)
            updates = args.updates or math.ceil(decisions / args.batch_size)
            losses = [
                update(net, optimizer, rng.sample(pool, min(args.batch_size, len(pool))))
                for _ in range(updates)
            ]
            net.eval()
            start = 2**30 + rng.randrange(2**30 - args.eval_games)
            stats = arena.evaluate(range(start, start + args.eval_games), args.simulations)
            if stats["champion"]["winRate"] > args.promote:
                champion.load_state_dict(net.state_dict())
                best_epoch = epoch
            report = dict(
                epoch=epoch,
                games=args.games,
                simulations=args.simulations,
                decisions=decisions,
                replay=len(replay),
                updates=updates,
                loss=sum(losses) / updates,
                evalStart=start,
                best=best_epoch,
                **stats,
            )
            save(
                checkpoint,
                {
                    "format": FORMAT,
                    "net": net.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "seed": seed,
                    "champion": champion.state_dict(),
                    "best": best_epoch,
                    "replay": pack(replay),
                },
            )
            for name, player, version in (("latest", policy, epoch), ("best", best, best_epoch)):
                save(args.run / f"{name}.json", {"version": 2, "epoch": version, "weights": player.weights})
            with (args.run / "metrics.jsonl").open("a", encoding="utf8") as f:
                print(json.dumps(report, allow_nan=False), file=f)
            print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("models/puct"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--evaluate", type=Path, metavar="MODEL")
    parser.add_argument("--opponent", type=Path, help="also evaluate against this exported model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--simulations", type=int, default=8, help="per decision, 0 for policy-only evaluation"
    )
    parser.add_argument("--eval-games", type=int, default=4, help="paired seeds per opponent")
    parser.add_argument("--promote", type=float, default=0.55, help="must exceed this win rate vs champion")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=8192, help="replay capacity in decisions")
    parser.add_argument("--updates", type=int, default=0, help="gradient steps per round, 0 for automatic")
    parser.add_argument("--lr", type=float, default=0.0003)
    args = parser.parse_args()
    if (
        min(args.games, args.epochs, args.eval_games, args.workers, args.capacity, args.batch_size) < 1
        or args.updates < 0
        or args.simulations < (0 if args.evaluate else 1)
        or not 0 <= args.seed < 2**30 - args.eval_games
        or not 0.5 <= args.promote <= 1
        or not math.isfinite(args.lr)
        or args.lr <= 0
        or (args.opponent and not args.evaluate)
    ):
        parser.error("检查训练参数、评估种子范围及搜索次数。--opponent 只用于 --evaluate。")
    torch.set_num_threads(1)
    if args.evaluate:
        opponent = Policy.load(args.opponent) if args.opponent else None
        start = 2**31 + args.seed
        with Arena(Policy.load(args.evaluate), opponent, args.workers) as arena:
            result = arena.evaluate(range(start, start + args.eval_games), args.simulations)
        if opponent:
            result["opponent"] = result.pop("champion")
        print(json.dumps(result))
    else:
        train(args)


if __name__ == "__main__":
    main()
