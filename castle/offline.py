"""Portable self-play games. Exchange compressed JSON, never Python objects."""

import argparse
import gzip
import hashlib
import json
import random
import secrets
import zlib
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

from .history import model_version
from .rules import random_result, resolve, step
from .state import FINISHED, check, new_game, outcome
from .tree import decision_moves

FORMAT = "castle-games-1"
COURSE_FORMAT = "castle-games-2"
LIMIT = 16 * 1024 * 1024


def replay(game, simulations, training=False):
    if training:
        import numpy as np

        from .arena import labelled
        from .neural import observe

    seed = game["seed"]
    check(type(seed) is int and 0 < seed < 2**63, "对局编号无效。")
    s = new_game(game.get("board", seed))
    rolls, cards = random.Random(f"rolls:{seed}"), random.Random(f"cards:{seed}")
    steps = game["steps"]
    check(isinstance(steps, list) and 0 < len(steps) <= 1024, "对局长度无效。")
    trace = []
    i = 0
    for _ in range(1024):
        if s.phase == FINISHED:
            result = outcome(s)
            check(i == len(steps) and list(result) == game["result"], "终局结果不一致。")
            return labelled(trace, *result) if training else i
        if s.chance:
            resolve(s, random_result(s, rolls if s.roll else cards))
            continue
        moves = decision_moves(s)
        move = moves[0]
        if len(moves) > 1:
            action, counts = steps[i]
            i += 1
            check(
                isinstance(counts, list)
                and len(counts) == len(moves)
                and all(type(n) is int and n >= 0 for n in counts)
                and sum(counts) == simulations,
                "动作访问分布无效。",
            )
            move = next((m for m, n in zip(moves, counts) if m.id == action and n), None)
            check(move is not None, "对局动作无效。")
            if training:
                pi = np.asarray(counts, dtype=np.float32) / simulations
                trace.append((s.active, observe(s, moves), pi))
        step(s, move)
    raise ValueError("对局未结束。")


def read_package(path):
    try:
        with gzip.open(path, "rb") as stream:
            raw = stream.read(LIMIT + 1)
        check(len(raw) <= LIMIT, "数据包解压后超过 16 MB。")
        package = json.loads(raw)
        check(package["format"] in (FORMAT, COURSE_FORMAT), "自博弈包版本不兼容。")
        games, sims = package["games"], package["simulations"]
        check(isinstance(games, list) and 1 <= len(games) <= 100, "每包须有 1–100 局。")
        check(type(sims) is int and 1 <= sims <= 4096, "搜索次数无效。")
        check(type(package["epoch"]) is int and 0 <= package["epoch"] < 10**9, "模型代数无效。")
        check(isinstance(package["model"], str) and len(package["model"]) == 64, "模型标识无效。")
        check(type(package["alpha"]) in (int, float) and 0 <= package["alpha"] <= 1, "启发式系数无效。")
        course = package["format"] == COURSE_FORMAT
        if course:
            check(type(package["courseEpoch"]) is int and package["courseEpoch"] > 0, "课程轮次无效。")
        for game in games:
            if "board" in game:
                check(course and type(game["board"]) is int and 0 < game["board"] < 2**30, "盘面种子无效。")
            check(type(game["seed"]) is int and 0 < game["seed"] < 2**63, "对局编号无效。")
        return package
    except (OSError, EOFError, zlib.error, TypeError, KeyError, IndexError, RecursionError) as exc:
        raise ValueError("自博弈包损坏或格式错误。") from exc


def verify_source(package, run, initial):
    epoch = package["epoch"]
    paths = [
        run / "history" / f"epoch-{epoch:06d}.json",
        run / "latest.json",
        run / "best.json",
        run / "history" / "epoch-000000.json",
    ]
    if initial:
        paths.insert(0, initial)
    for path in paths:
        _, identity = model_version(path)
        if identity and identity.hex() == package["model"]:
            weights = json.loads(path.read_text(encoding="utf8"))["weights"]
            check(package["alpha"] == weights.get("priorRemaining", 10000) / 10000, "启发式系数不匹配。")
            return
    sources = run / "sources.json"
    if sources.is_file():
        alpha = json.loads(sources.read_text()).get(package["model"])
        if alpha is not None:
            check(package["alpha"] == alpha, "启发式系数不匹配。")
            return
    raise ValueError(f"第 {epoch} 代来源权重与本机训练记录不匹配，请使用主机分发的模型。")


@lru_cache(maxsize=512)
def index(path, mtime, size):
    package = read_package(path)
    return {k: v for k, v in package.items() if k != "games"}, tuple(g["seed"] for g in package["games"])


def pending(folder, used, run=None, initial=None):
    seen = set(used)
    checked = set()
    for path in sorted(folder.glob("*.gz")):
        stat = path.stat()
        header, seeds = index(path, stat.st_mtime_ns, stat.st_size)
        for i, seed in enumerate(seeds):
            if seed in seen:
                continue
            key = (header["model"], header["epoch"], header["alpha"])
            if run and key not in checked:
                verify_source(header, run, initial)
                checked.add(key)
            seen.add(seed)
            yield path, i, seed


def import_package(path, folder, run, initial):
    package = read_package(path)
    verify_source(package, run, initial)
    try:
        for game in package["games"]:
            replay(game, package["simulations"])
    except (TypeError, KeyError, IndexError) as exc:
        raise ValueError("自博弈包缺少合法的动作记录。") from exc
    folder.mkdir(parents=True, exist_ok=True)
    raw = path.read_bytes()
    target = folder / (hashlib.sha256(raw).hexdigest() + ".gz")
    tmp = folder / (uuid4().hex + ".part")
    tmp.write_bytes(raw)
    tmp.replace(target)
    return package["epoch"]


def offline_examples(entries, run, initial):
    last = None
    for path, i, seed in entries:
        if path != last:
            package = read_package(path)
            verify_source(package, run, initial)
            last = path
        game = package["games"][i]
        check(game["seed"] == seed, "训练期间数据包发生变化。")
        yield seed, replay(game, package["simulations"], True)


def generate(
    model,
    output,
    games,
    workers,
    simulations,
    progress=None,
    check_stop=None,
    schedule=None,
    course_epoch=None,
):
    import torch

    from .arena import Arena
    from .neural import DECAY_GAMES
    from .policy import Policy

    check(1 <= games <= 1000000 and 1 <= workers <= 32 and 1 <= simulations <= 4096, "生成参数无效。")
    if schedule is not None:
        check(len(schedule) == games <= 100 and course_epoch, "课程任务无效。")
    torch.set_num_threads(1)
    policy = Policy.load(model)
    check(hasattr(policy, "net"), "请选择神经网络模型。")
    epoch = policy.info["epoch"] or 0
    output.mkdir(parents=True, exist_ok=True)
    with Arena(policy, None, workers, check_stop, "auto") as arena:
        for start in range(0, games, 100):
            size = min(100, games - start)
            if schedule is None:
                seeds = [secrets.randbelow(2**63 - 1) + 1 for _ in range(size)]
            else:
                seeds = [(board, seed) if board else seed for board, seed in schedule]
            rows = []

            def notify(stage, start=start, rows=rows, size=size):
                if progress:
                    progress(
                        stage=stage,
                        epoch=epoch,
                        round=start // 100 + 1,
                        done=len(rows),
                        target=size,
                        totalGames=start + len(rows),
                        **arena.metrics(),
                    )

            notify("generate")
            for game in arena.run("generate", seeds, simulations):
                rows.append(game)
                notify("generate")
            package = {
                "format": FORMAT,
                "epoch": epoch,
                "model": policy.weight_id.hex(),
                "alpha": policy.net.prior_remaining.item() / DECAY_GAMES,
                "simulations": simulations,
                "games": rows,
            }
            if schedule is not None:
                package.update(format=COURSE_FORMAT, courseEpoch=course_epoch)
            path = output / f"selfplay-gen{epoch:03d}-{uuid4().hex}.json.gz"
            tmp = path.with_suffix(".part")
            tmp.write_bytes(gzip.compress(json.dumps(package, separators=(",", ":")).encode()))
            tmp.replace(path)
            print(path, flush=True)
            notify("saved")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("UserSettings/exports"))
    parser.add_argument("--games", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--simulations", type=int, default=64)
    generate(**vars(parser.parse_args()))


if __name__ == "__main__":
    main()
