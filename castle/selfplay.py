"""Policy iteration with PUCT games, replay updates, paired evaluation and promotion."""

import argparse
import copy
import json
import math
import random
from collections import deque
from pathlib import Path
from queue import Empty
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .arena import Arena, summarize
from .curriculum import Course
from .devices import DEVICES, fallback, resolve
from .history import games_at, read_history, weight_id
from .neural import DECAY_GAMES, FORMAT, Network, NeuralPolicy, batch
from .offline import offline_examples, pending
from .policy import Policy
from .presets import SMALL, TEN_K
from .runlock import exclusive
from .search import margin_weight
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
    device = next(net.parameters()).device
    inputs = batch([row[:3] for row in samples], device)
    pi = pad_sequence([torch.from_numpy(row[3]) for row in samples], batch_first=True).to(device)
    # PUCT visit counts supervise only the policy. Never invent outcomes from network estimates.
    supervised = [i for i, row in enumerate(samples) if row[4] is not None]
    logits, values = net(*inputs)
    # Avoid 0 * -inf on padded actions. A legal but unexplored action stays in the denominator.
    logp = logits.log_softmax(1).masked_fill(~inputs[-1], 0)
    policy = -(pi * logp).sum(1).mean()
    loss = policy
    if supervised:
        labels = torch.from_numpy(np.stack([samples[i][4] for i in supervised])).to(device)
        values = values.index_select(0, torch.tensor(supervised, device=device))
        win = F.binary_cross_entropy_with_logits(values[:, 0], labels[:, 0])
        margin = F.smooth_l1_loss(values[:, 1], labels[:, 1])
        score = F.smooth_l1_loss(values[:, 2], labels[:, 2])
        loss = loss + win + 0.25 * margin + 0.1 * score
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return loss.item()


class Learner:
    """The shared CPU network and optimizer remain a rollback point until an update phase succeeds."""

    def __init__(self, net, optimizer, request):
        self.net, self.optimizer = net, optimizer
        self.device, self.warning = resolve(request)
        self.rate = None

    def fit(self, batches, notify):
        if self.device != "cpu":
            try:
                return self._fit(batches, notify)
            except (RuntimeError, NotImplementedError) as exc:
                self.warning = fallback(self.device, exc)
                self.device = "cpu"
        return self._fit(batches, notify)

    def _fit(self, batches, notify):
        net, optimizer = self.net, self.optimizer
        if self.device != "cpu":
            net = copy.deepcopy(net).to(self.device)
            optimizer = torch.optim.AdamW(net.parameters())
            # AdamW's CPU step counter must not mutate the original on an aborted attempt.
            optimizer.load_state_dict(copy.deepcopy(self.optimizer.state_dict()))
        net.train()
        losses = []
        elapsed = 0.0
        self.rate = None
        notify(0, None)
        for examples in batches():
            started = perf_counter()
            losses.append(update(net, optimizer, examples))
            elapsed += perf_counter() - started
            self.rate = round(len(losses) / elapsed, 2)
            notify(len(losses), losses[-1])
        if self.device != "cpu":
            weights = net.cpu().state_dict()
            # Loading into the CPU optimizer also moves moment tensors to CPU.
            self.optimizer.load_state_dict(optimizer.state_dict())
            self.net.load_state_dict(weights)
        self.net.eval()
        return losses


def fit_round(learner, pool, size, updates, rng, notify):
    before = rng.getstate()

    def batches():
        rng.setstate(before)
        for _ in range(updates):
            yield rng.sample(pool, size)

    def update_progress(done, loss):
        notify("update", done, updates, loss=loss)

    return learner.fit(batches, update_progress)


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    if path.suffix == ".pt":
        torch.save(data, tmp)
    else:
        tmp.write_text(json.dumps(data, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def export(player, epoch, total):
    return {"version": 2, "epoch": epoch, "totalGames": total, "weights": player.weights}


def write_history(run, rows):
    path = run / "metrics.jsonl"
    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf8") as f:
        for row in rows:
            print(json.dumps(row, allow_nan=False), file=f)
    tmp.replace(path)


def live_round(inbox, buffer, games, used, notify):
    while len(buffer) < games:
        notify("waiting", len(buffer), games)
        try:
            buffer.extend(inbox.get(timeout=0.5))
        except Empty:
            continue
    entries = [buffer.popleft() for _ in range(games)]
    check(all(seed not in used for _, _, seed in entries), "收到检查点中已使用的对局。")
    return entries


def train(args, progress=None, check_stop=None):
    args.run.mkdir(parents=True, exist_ok=True)
    # Also exclude a second server or a simultaneous command-line trainer.
    with exclusive(args.run / ".training.lock"):
        return _train(args, progress, check_stop)


def _train(args, progress, check_stop):
    checkpoint = args.run / "checkpoint.pt"
    if not args.resume:
        check(
            all(p.name == ".training.lock" for p in args.run.iterdir()),
            "训练目录非空，请用 --resume 续训或选择空目录。",
        )
    torch.manual_seed(args.seed)
    net = Network()
    if not args.resume and getattr(args, "initial_model", None):
        initial = Policy.load(args.initial_model)
        check(hasattr(initial, "net"), "初始模型需要策略价值网络。")
        net.load_state_dict(initial.net.state_dict())
        del initial
    champion = copy.deepcopy(net)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr if args.lr is not None else 0.0003)
    replay = deque(maxlen=args.capacity)
    epoch = best_epoch = total = best_total = 0
    rows = []
    used = set()
    seed = args.seed
    saved_course = None
    if args.resume:
        check(checkpoint.is_file(), "未找到 checkpoint.pt，请检查 --run 指定的续训目录。")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        check(state["format"] == FORMAT, "训练存档版本不兼容。")
        seed, epoch, best_epoch = state["seed"], state["epoch"], state["best"]
        for model, key in ((net, "net"), (champion, "champion")):
            # Pre-decay checkpoints always used the full heuristic.
            state[key].setdefault("prior_remaining", torch.tensor(DECAY_GAMES))
            model.load_state_dict(state[key])
        optimizer.load_state_dict(state["optimizer"])
        if args.lr is not None:
            for group in optimizer.param_groups:
                group["lr"] = args.lr
        replay.extend(unpack(state["replay"]))
        used.update(state.get("importedSeeds", []))
        rows = read_history(args.run)
        check(not rows or rows[-1]["epoch"] <= epoch, "训练日志比检查点更新，请检查训练目录。")
        if state.get("report") and (not rows or rows[-1]["epoch"] != epoch):
            rows.append(state["report"])
            write_history(args.run, rows)
        total = state.get("totalGames", games_at(rows, epoch))
        best_total = state.get("bestGames", games_at(rows, best_epoch))
        saved_course = state.get("curriculum")
        del state

    folder = getattr(args, "import_dir", None)
    initial = getattr(args, "initial_model", None)
    inbox = getattr(args, "inbox", None)
    course = Course(**saved_course["course"]) if saved_course else None
    board = getattr(args, "board_seed", None)
    if board is not None and (not course or course.start != board):
        course = Course(board, 3000, 1) if board else None
        saved_course = None
    frozen = reference = None
    if course:
        check(not folder, "专项训练不支持离线导入。")
        if args.board_limit is not None:
            course.limit = args.board_limit
        if args.board_count is not None and args.board_count != course.count:
            course = Course(course.start, course.limit, args.board_count)
            saved_course = None
        if getattr(args, "auto_eval_games", False):
            args.eval_games = max(16, course.count, args.eval_games)
        check(args.eval_games >= course.count, "评测组数须至少覆盖全部固定盘面。")
        frozen = copy.deepcopy(net)
        if saved_course:
            frozen.load_state_dict(saved_course["weights"])
        reference = NeuralPolicy(frozen)
        reference.margin_weight = args.margin_weight
    del saved_course
    buffer = deque()
    if folder and inbox is None:
        entries = list(pending(folder, used, args.run, initial))
        check(entries, "没有可训练的新对局，请导入其他自博弈包。")
        multiplier = 2 if args.mix_local else 1
        limit = len(entries) * multiplier
        if args.target_games:
            check(args.target_games <= limit, f"离线数据不足，本次最多可训练 {limit} 局。")
        else:
            args.target_games = limit
            args.epochs = math.ceil(limit / args.games)
        stream = offline_examples(entries, args.run, initial)
    requested = getattr(args, "device", "auto")
    inference = getattr(args, "inference_device", None) or "auto"
    if requested == "cpu" and inference == "auto":
        inference = "cpu"
    learner = Learner(net, optimizer, requested)
    policy, best = NeuralPolicy(net), NeuralPolicy(champion)
    policy.margin_weight = best.margin_weight = getattr(args, "margin_weight", 0.0)
    sources_path = args.run / "sources.json"
    sources = json.loads(sources_path.read_text()) if sources_path.exists() else {}

    def remember(model):
        sources[weight_id(model).hex()] = model["weights"].get("priorRemaining", DECAY_GAMES) / DECAY_GAMES

    remember(export(policy, epoch, total))
    champion_export = export(best, best_epoch, best_total)
    remember(champion_export)
    best_path = args.run / "best.json"
    save_best = not best_path.exists() or best_path.read_bytes() != json.dumps(champion_export).encode()
    lr = optimizer.param_groups[0]["lr"]
    print(
        f"parameters={sum(p.numel() for p in net.parameters())} seed={seed} resumedEpoch={epoch} lr={lr}",
        flush=True,
    )
    with Arena(policy, best, args.workers, check_stop, inference, frozen=reference) as arena:
        start_epoch = epoch + 1

        def metrics():
            return dict(
                device=learner.device,
                deviceWarning=learner.warning,
                updatesPerSecond=learner.rate,
                **arena.metrics(),
            )

        def notify(stage, done, target, **details):
            if progress:
                progress(
                    stage=stage,
                    done=done,
                    target=target,
                    epoch=epoch,
                    round=epoch - start_epoch + 1,
                    **metrics(),
                    **details,
                )

        remaining = getattr(args, "target_games", None) or args.games * args.epochs
        for epoch in range(start_epoch, start_epoch + args.epochs):
            learner.rate = None
            rng = random.Random(f"train:{seed}:{epoch}")
            games = min(args.games, remaining)
            remaining -= games
            decisions = 0
            imported = []
            if inbox is not None:
                if course:
                    plan = course.schedule(range(games), epoch)
                    boards = [j[0] if isinstance(j, tuple) else 0 for j in plan]
                    notify(
                        "waiting",
                        0,
                        games,
                        boards=boards,
                        course={
                            "board": course.board,
                            "index": course.index,
                            "games": course.games,
                            "streak": course.streak,
                            "mastered": len(course.mastered),
                            "count": course.count,
                            "limit": course.limit,
                        },
                    )
                entries = live_round(inbox, buffer, games, used, notify)
                stream = offline_examples(entries, args.run, initial)
                multiplier = 1
            if folder or inbox is not None:
                # Allocate alternate games globally, even across odd-sized rounds.
                offset = (epoch - start_epoch) * args.games
                count = (offset + games + multiplier - 1) // multiplier - (
                    offset + multiplier - 1
                ) // multiplier
                for _ in range(count):
                    seed_id, game = next(stream)
                    imported.append(seed_id)
                    decisions += len(game)
                    replay.extend(game)
                    notify("import", len(imported), count)
            seeds = [rng.randrange(1, 2**30) for _ in range(games - len(imported))]
            if course and inbox is None:
                seeds = plan = course.schedule(seeds, epoch)
            for game in arena.run("play", seeds, args.simulations, notify if progress and seeds else None):
                decisions += len(game)
                replay.extend(game)
            if folder or inbox is not None:
                check(decisions <= args.capacity, "本轮决策数超过回放池容量，请减少每轮局数或增大容量。")
                used.update(imported)
            net.train()
            pool = list(replay)
            ratio = 1.5 if getattr(args, "preset", None) == "10k" else 1.0
            updates = args.updates or math.ceil(decisions * ratio / args.batch_size)
            size = min(args.batch_size, len(pool))
            net.prior_remaining.sub_(games).clamp_(min=0)
            losses = fit_round(learner, pool, size, updates, rng, notify)
            arena.sync()
            evaluation = random.Random(f"evaluation:{seed}:{epoch}")
            start = 2**30 + evaluation.randrange(2**30 - args.eval_games)
            stats = arena.evaluate(
                range(start, start + args.eval_games), args.simulations, notify if progress else None
            )
            if course:
                cases = course.evaluation(start, args.eval_games)
                results = [
                    summarize(list(arena.run(mode, cases, args.simulations, notify if progress else None)))
                    for mode in ("baseline", "frozen")
                ]
                stats["course"] = course.finish(plan, *results)
                if stats["course"]["status"] in ("mastered", "limit"):
                    frozen.load_state_dict(net.state_dict())
                    arena.sync()
            notify("save", 0, 1)
            if total is not None:
                total += games
            opponent_epoch = best_epoch
            if stats["champion"]["winRate"] > args.promote:
                champion.load_state_dict(net.state_dict())
                arena.sync()
                best_epoch, best_total = epoch, total
            report = dict(
                epoch=epoch,
                games=games,
                importedGames=len(imported),
                importedIds=[str(n) for n in imported],
                totalGames=total,
                opponentEpoch=opponent_epoch,
                heuristicAlpha=net.prior_remaining.item() / DECAY_GAMES,
                lr=lr,
                batchSize=args.batch_size,
                capacity=args.capacity,
                simulations=args.simulations,
                workers=args.workers,
                evalGames=args.eval_games,
                requestedUpdates=args.updates,
                marginWeight=policy.margin_weight,
                decisions=decisions,
                replay=len(replay),
                updates=updates,
                loss=sum(losses) / updates,
                evalStart=start,
                best=best_epoch,
                **metrics(),
                **stats,
            )
            save(
                checkpoint,
                {
                    "format": FORMAT,
                    "curriculum": course.snapshot(frozen) if course else None,
                    "totalGames": total,
                    "bestGames": best_total,
                    "report": report,
                    "net": net.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "epoch": epoch,
                    "seed": seed,
                    "champion": champion.state_dict(),
                    "best": best_epoch,
                    "replay": pack(replay),
                    "importedSeeds": sorted(used),
                },
            )
            current = export(policy, epoch, total)
            remember(current)
            save(sources_path, sources)
            save(args.run / "latest.json", current)
            interval = getattr(args, "save_every", 0)
            if interval and (epoch - start_epoch + 1) % interval == 0:
                history = args.run / "history"
                history.mkdir(exist_ok=True)
                save(history / f"epoch-{epoch:06d}.json", current)
            if save_best or best_epoch == epoch:
                save(best_path, current if best_epoch == epoch else champion_export)
                save_best = False
            rows.append(report)
            write_history(args.run, rows)
            print(json.dumps(report), flush=True)
            notify(
                "saved",
                1,
                1,
                totalGames=total,
                roundGames=games,
                courseResult=stats.get("course"),
                loss=report["loss"],
                best=best_epoch,
            )
    return report


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset", choices=["10k"], help="larger training batches for the 10,000-game experiment"
    )
    parser.add_argument("--run", type=Path, default=Path("models/puct-local"))
    parser.add_argument("--import-dir", type=Path, help="consume new offline games from *.gz packages")
    parser.add_argument("--mix-local", action="store_true", help="alternate offline and local games")
    parser.add_argument(
        "--device", choices=DEVICES, default="auto", help="network updates or standalone evaluation"
    )
    parser.add_argument("--inference-device", choices=DEVICES, help="self-play and evaluation inference")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument(
        "--initial-model", type=Path, help="initialize a new run from exported neural weights"
    )
    mode.add_argument("--evaluate", type=Path, metavar="MODEL")
    parser.add_argument(
        "--margin-weight", type=margin_weight, default=0.0, help="PUCT margin bonus bound (0 to 0.005)"
    )
    parser.add_argument(
        "--compare-margin",
        action="store_true",
        help="paired evaluation against the same model with a zero margin bonus",
    )
    parser.add_argument("--opponent", type=Path, help="also evaluate against this exported model")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--games", type=int)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--epochs", type=int, default=1)
    duration.add_argument(
        "--target-games", type=int, help="additional self-play games, including a partial final round"
    )
    parser.add_argument("--save-every", type=int, default=0, help="archive every N rounds of this job")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--simulations", type=int, help="per decision, 0 for policy-only evaluation")
    parser.add_argument("--eval-games", type=int, help="paired seeds per opponent")
    parser.add_argument("--promote", type=float, default=0.55, help="must exceed this win rate vs champion")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--capacity", type=int, help="replay capacity in decisions")
    parser.add_argument("--updates", type=int, help="gradient steps per round, 0 for automatic")
    parser.add_argument("--lr", type=float, help="override learning rate (default: saved rate or 0.0003)")
    parser.add_argument("--board-seed", type=int, help="opening seed, 0 disables curriculum")
    parser.add_argument("--board-limit", type=int, help="focus games per opening, 0 locks it")
    parser.add_argument("--board-count", type=int, help="rotate a static pool when greater than one")
    args = parser.parse_args(argv)
    if (
        not 0 <= (args.board_seed or 0) < 2**30
        or (args.board_limit or 0) < 0
        or (args.board_count is not None and not 1 <= args.board_count <= 1000)
    ):
        parser.error("盘面参数超出范围。")
    if args.board_seed and args.import_dir:
        parser.error("专项训练不支持离线导入。")
    if args.mix_local and not args.import_dir:
        parser.error("--mix-local 需要 --import-dir。")
    if args.import_dir and (args.evaluate or args.epochs != 1 or not (args.resume or args.initial_model)):
        parser.error("离线训练须指定 --resume 或 --initial-model，用 --target-games 限制局数。")
    if args.preset and args.evaluate:
        parser.error("--preset 只用于训练。")
    args.auto_eval_games = args.eval_games is None
    defaults = TEN_K if args.preset else SMALL
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.target_games is not None:
        if args.target_games < 1 or args.games < 1 or args.evaluate:
            parser.error("--target-games 仅用于训练，目标和每轮局数须为正数。")
        args.epochs = (args.target_games + args.games - 1) // args.games
    if args.compare_margin and (
        not args.evaluate or args.opponent or not args.margin_weight or not args.simulations
    ):
        parser.error(
            "--compare-margin 需要 --evaluate、正数搜索次数和非零 --margin-weight，不能指定 --opponent。"
        )
    if (
        min(args.games, args.epochs, args.eval_games, args.workers, args.capacity, args.batch_size) < 1
        or args.save_every < 0
        or args.updates < 0
        or args.simulations < (0 if args.evaluate else 1)
        or not 0 <= args.seed < 2**30 - args.eval_games
        or not 0.5 <= args.promote <= 1
        or (args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0))
        or (args.opponent and not args.evaluate)
    ):
        parser.error("检查训练参数、评估种子范围及搜索次数。--opponent 只用于 --evaluate。")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(1)
    if args.evaluate:
        inference = args.inference_device or args.device
        opponent = Policy.load(args.opponent) if args.opponent else None
        start = 2**31 + args.seed
        policy = Policy.load(args.evaluate)
        policy.margin_weight = args.margin_weight
        seeds = range(start, start + args.eval_games)
        if args.board_seed:
            seeds = [(args.board_seed, x) for x in seeds]
        if args.compare_margin:
            check(hasattr(policy, "predict"), "分差对照需要神经网络。")
            control = copy.copy(policy)
            control.margin_weight = 0.0
            with Arena(policy, control, args.workers, inference_device=inference) as arena:
                pairs = list(arena.run("champion", seeds, args.simulations))
            print(
                json.dumps(
                    {
                        "marginWeight": args.margin_weight,
                        "seed": args.seed,
                        "simulations": args.simulations,
                        "pairWins": sum(a + b == 2 for a, b, *_ in pairs),
                        "pairLosses": sum(a + b == 0 for a, b, *_ in pairs),
                        **arena.metrics(),
                        **summarize(pairs),
                    }
                )
            )
            return
        if opponent:
            opponent.margin_weight = args.margin_weight
        with Arena(policy, opponent, args.workers, inference_device=inference) as arena:
            result = arena.evaluate(seeds, args.simulations)
            result.update(arena.metrics())
        if opponent:
            result["opponent"] = result.pop("champion")
        print(json.dumps(result))
    else:
        train(args)


if __name__ == "__main__":
    main()
