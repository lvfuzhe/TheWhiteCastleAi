"""Reproducible CPU actors for search self-play and paired matches."""

import copy
import math
import multiprocessing
import random
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from time import perf_counter

import numpy as np
import torch

from .devices import resolve as resolve_device
from .inference import Batcher, RemotePolicy
from .neural import MARGIN_SCALE, SCORE_SCALE, observe
from .policy import BASELINE
from .rules import random_result, resolve, step
from .search import Search
from .state import FINISHED, check, new_game, outcome
from .tree import decision_moves


def duel(seed, policies, simulations, trace=None, monitor=None, check_stop=None, record=None, audit=None):
    board, seed = seed if isinstance(seed, tuple) else (seed, seed)
    s = new_game(board)
    # Neither spending more search nor drawing a card should change the actual dice.
    rolls = random.Random(f"rolls:{seed}")
    cards = random.Random(f"cards:{seed}")
    search = random.Random(f"search:{seed}")
    play = random.Random(f"play:{seed}")
    reviewed = set()
    for _ in range(1024):
        if check_stop:
            check_stop()
        if s.phase == FINISHED:
            return outcome(s)
        if s.chance:
            resolve(s, random_result(s, rolls if s.roll else cards))
            continue
        moves = decision_moves(s)
        policy = policies[s.active]
        if len(moves) == 1:
            move = moves[0]
        elif not hasattr(policy, "predict"):
            move = policy.choose(s, moves, play)
        elif not simulations:
            priors, prediction = policy.predict(observe(s, moves))
            if monitor is not None and s.active == monitor[0]:
                monitor[1].append((priors, prediction.win))
            move = moves[priors.index(max(priors))]
        else:
            tree = Search(s, ("win-rate", "win-rate"), policy)
            observation, pi = tree.visit_policy(simulations, search, noise=trace is not None)
            if trace is not None:
                index = play.choices(range(len(pi)), pi)[0]
                move = list(tree.root.edges.values())[index].move
                if record is None:
                    trace.append((s.active, observation, np.asarray(pi, dtype=np.float32)))
                else:
                    record.append([move.id, [round(p * simulations) for p in pi]])
            else:
                if monitor is not None and s.active == monitor[0]:
                    # Measure the raw network before search, not the improved visit policy.
                    priors = [edge.prior for edge in tree.root.edges.values()]
                    monitor[1].append((priors, tree.root.prediction.win))
                move = tree.root.best.move
                if audit is not None and s.active == monitor[0] and s.round not in reviewed:
                    reviewed.add(s.round)
                    deeper = Search(s, ("win-rate", "win-rate"), policy)
                    deeper.visit_policy(4 * simulations, random.Random(f"audit:{seed}:{s.round}"))
                    best = deeper.root.best
                    chosen = next(e for e in deeper.root.edges.values() if e.id == move.id)
                    if chosen.value and best.value:
                        audit.append((chosen is best, max(0.0, best.value.win - chosen.value.win)))
        step(s, move)
    raise ValueError("对局行动数超出上限。")


def self_play(policy, seed, simulations, check_stop=None):
    check(simulations > 0 and hasattr(policy, "predict"), "需要策略价值网络和正数搜索次数。")
    trace = []
    a, b, win = duel(seed, (policy, policy), simulations, trace, check_stop=check_stop)
    return labelled(trace, a, b, win)


def labelled(trace, a, b, win):
    target = (a + b) / (2 * SCORE_SCALE) - 0.5
    margin = (a - b) / MARGIN_SCALE
    labels = np.array([[win, margin, target], [1 - win, -margin, target]], dtype=np.float32)
    return [(*observation, pi, labels[seat]) for seat, observation, pi in trace]


def pair(policy, opponent, seed, simulations, check_stop=None, review=False):
    audit = [] if review else None
    left, right = [], []
    a, b, first = duel(
        seed, (policy, opponent), simulations, monitor=(0, left), check_stop=check_stop, audit=audit
    )
    c, d, second = duel(
        seed, (opponent, policy), simulations, monitor=(1, right), check_stop=check_stop, audit=audit
    )
    totals = diagnostics(left, first) + diagnostics(right, 1 - second)
    return first, 1 - second, (a - b + d - c) / 2, totals, (a, d), audit or []


def diagnostics(predictions, won):
    """Accumulate per-decision statistics. Combine seats before normalizing by sample count."""
    totals = np.zeros(5)
    for priors, win in predictions:
        entropy = -sum(p * math.log(p) for p in priors if p > 0)
        correct = 0.5 if win == 0.5 else int((win > 0.5) == bool(won))
        totals += (1, entropy, entropy / math.log(len(priors)), correct, (win - won) ** 2)
    return totals


def summarize(pairs):
    n = len(pairs)
    first, second, margins, totals, *extra = zip(*pairs)
    scores = sorted(x for pair in extra[0] for x in pair) if extra else []
    low = scores[: math.ceil(len(scores) / 5)]
    reviews = [item for group in extra[1] for item in group] if len(extra) > 1 else []
    wins = sum(first) + sum(second)
    rate = wins / (2 * n)
    count, entropy, normalized, correct, brier = np.sum(totals, axis=0).tolist()
    # Each pair, not each seat, is one bounded observation in [0,1].
    radius = math.sqrt(math.log(40) / (2 * n))
    return {
        "predictions": int(count),
        "policyEntropy": entropy / count if count else None,
        "normalizedEntropy": normalized / count if count else None,
        "valueAccuracy": correct / count if count else None,
        "brier": brier / count if count else None,
        "games": 2 * n,
        "wins": wins,
        "winRate": rate,
        "seatWins": [sum(first), sum(second)],
        "reviewed": len(reviews),
        "agreement": sum(a for a, _ in reviews) / len(reviews) if reviews else None,
        "winRegret": sum(r for _, r in reviews) / len(reviews) if reviews else None,
        "meanScore": sum(scores) / len(scores) if scores else None,
        "bottom20Score": sum(low) / len(low) if low else None,
        "meanMargin": sum(margins) / n,
        "paired95": [max(0, rate - radius), min(1, rate + radius)],
    }


def _initialize(players, check_stop, endpoints):
    global _players
    torch.set_num_threads(1)
    if endpoints:
        counter, clients = endpoints
        with counter.get_lock():
            channel = clients[counter.value]
            counter.value += 1
        for player in players:
            if isinstance(player, RemotePolicy):
                player.channel = channel
    _players = (players, check_stop)


def _run(job, players, check_stop):
    mode, seed, simulations = job
    policy, champion = players[:2]
    if mode == "frozen":
        champion = players[2]
    if mode == "generate":
        steps = []
        result = duel(seed, (policy, policy), simulations, [], check_stop=check_stop, record=steps)
        opening = {"board": seed[0], "seed": seed[1]} if isinstance(seed, tuple) else {"seed": seed}
        return {**opening, "steps": steps, "result": list(result)}
    if mode == "play":
        return self_play(policy, seed, simulations, check_stop)
    return pair(
        policy,
        BASELINE if mode == "baseline" else champion,
        seed,
        simulations,
        check_stop,
        review=mode == "frozen" or (mode == "champion" and isinstance(seed, tuple)),
    )


def _measured(job, players, check_stop):
    def count():
        return sum(getattr(p, "predictions", 0) for p in players)

    before = count()
    result = _run(job, players, check_stop)
    return result, count() - before


def _worker(job):
    return _measured(job, *_players)


class Arena:
    """Share CPU parameters between rounds. Update only after all results have returned."""

    def __init__(self, policy, champion, workers, check_stop=None, inference_device="cpu", frozen=None):
        self.check_stop = check_stop
        self.players = (policy, champion, frozen) if frozen else (policy, champion)
        self.workers = workers
        self.pool = self.batcher = None
        self.predictions = 0
        self.seconds = 0.0
        ctx = multiprocessing.get_context("spawn")
        device, self.warning = resolve_device(inference_device, inference=True, workers=workers)
        if device != "cpu":
            self.players = tuple(
                copy.copy(p).use_device(device) if hasattr(p, "net") else p for p in self.players
            )
        if workers > 1:
            actors, endpoints = self.players, None
            if any(getattr(p, "device", "cpu") != "cpu" for p in self.players):
                self.batcher = Batcher(self.players, workers, ctx)
                actors, endpoints = self.batcher.actors, self.batcher.endpoints
            for player in actors:
                if hasattr(player, "net"):
                    player.net.share_memory()
            self.pool = ProcessPoolExecutor(
                workers,
                mp_context=ctx,
                initializer=_initialize,
                initargs=(actors, self.check_stop, endpoints),
            )

    def sync(self):
        # Every result from the preceding phase has already returned.
        for player in self.players:
            if hasattr(player, "net"):
                player.sync()

    def metrics(self):
        nets = [p for p in self.players if hasattr(p, "net")]
        return {
            "inferenceDevice": "+".join(sorted({p.device for p in nets})) or "cpu",
            "inferenceWarning": self.warning
            or next((p.device_warning for p in nets if p.device_warning), None),
            "inferencesPerSecond": round(self.predictions / self.seconds, 2) if self.seconds else None,
            "inferenceBatch": round(self.batcher.observations / self.batcher.batches, 2)
            if self.batcher and self.batcher.batches
            else 1,
        }

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)
        if self.batcher:
            self.batcher.close()

    def run(self, mode, seeds, simulations, progress=None):
        # Keep at most one job per worker in flight. Pausing must not queue a whole epoch.
        jobs = iter((mode, seed, simulations) for seed in seeds)
        if progress:
            progress(mode, 0, len(seeds))
        start = perf_counter()
        done = 0
        pending = deque()
        if self.pool:
            pending.extend(self.pool.submit(_worker, job) for job in islice(jobs, self.workers))
        while True:
            if self.pool:
                if not pending:
                    break
                result, count = pending.popleft().result()
            else:
                job = next(jobs, None)
                if job is None:
                    break
                result, count = _measured(job, self.players, self.check_stop)
            self.predictions += count
            self.seconds += perf_counter() - start
            yield result
            done += 1
            if progress:
                progress(mode, done, len(seeds))
            start = perf_counter()
            if self.pool:
                job = next(jobs, None)
                if job is not None:
                    pending.append(self.pool.submit(_worker, job))

    def evaluate(self, seeds, simulations, progress=None):
        modes = ("baseline", "champion") if self.players[1] else ("baseline",)
        return {mode: summarize(list(self.run(mode, seeds, simulations, progress))) for mode in modes}
