"""Reproducible CPU actors for search self-play and paired matches."""

import math
import multiprocessing
import random
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

import numpy as np
import torch

from .neural import MARGIN_SCALE, SCORE_SCALE, observe
from .policy import BASELINE
from .rules import random_result, resolve, step
from .search import Search
from .state import FINISHED, check, new_game, outcome
from .tree import decision_moves


def duel(seed, policies, simulations, trace=None, monitor=None, check_stop=None):
    s = new_game(seed)
    # Neither spending more search nor drawing a card should change the actual dice.
    rolls = random.Random(f"rolls:{seed}")
    cards = random.Random(f"cards:{seed}")
    search = random.Random(f"search:{seed}")
    play = random.Random(f"play:{seed}")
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
                trace.append((s.active, observation, np.asarray(pi, dtype=np.float32)))
                move = play.choices(list(tree.root.edges.values()), pi)[0].move
            else:
                if monitor is not None and s.active == monitor[0]:
                    # Measure the raw network before search, not the improved visit policy.
                    priors = [edge.prior for edge in tree.root.edges.values()]
                    monitor[1].append((priors, tree.root.prediction.win))
                move = tree.root.best.move
        step(s, move)
    raise ValueError("对局行动数超出上限。")


def self_play(policy, seed, simulations, check_stop=None):
    check(simulations > 0 and hasattr(policy, "predict"), "需要策略价值网络和正数搜索次数。")
    trace = []
    a, b, win = duel(seed, (policy, policy), simulations, trace, check_stop=check_stop)
    target = (a + b) / (2 * SCORE_SCALE) - 0.5
    margin = (a - b) / MARGIN_SCALE
    labels = np.array([[win, margin, target], [1 - win, -margin, target]], dtype=np.float32)
    return [(*observation, pi, labels[seat]) for seat, observation, pi in trace]


def pair(policy, opponent, seed, simulations, check_stop=None):
    left, right = [], []
    a, b, first = duel(seed, (policy, opponent), simulations, monitor=(0, left), check_stop=check_stop)
    c, d, second = duel(seed, (opponent, policy), simulations, monitor=(1, right), check_stop=check_stop)
    totals = diagnostics(left, first) + diagnostics(right, 1 - second)
    return first, 1 - second, (a - b + d - c) / 2, totals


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
    first, second, margins, totals = zip(*pairs)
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
        "meanMargin": sum(margins) / n,
        "paired95": [max(0, rate - radius), min(1, rate + radius)],
    }


def _initialize(players, check_stop):
    global _players
    torch.set_num_threads(1)
    _players = (players, check_stop)


def _run(job, players, check_stop):
    mode, seed, simulations = job
    policy, champion = players
    if mode == "play":
        return self_play(policy, seed, simulations, check_stop)
    return pair(policy, BASELINE if mode == "baseline" else champion, seed, simulations, check_stop)


def _worker(job):
    return _run(job, *_players)


class Arena:
    """Share CPU parameters between rounds. Update only after all results have returned."""

    def __init__(self, policy, champion, workers, check_stop=None):
        self.check_stop = check_stop
        self.players = policy, champion
        self.workers = workers
        self.pool = None
        if workers > 1:
            for player in self.players:
                if hasattr(player, "net"):
                    player.net.share_memory()
            self.pool = ProcessPoolExecutor(
                workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize,
                initargs=(self.players, self.check_stop),
            )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)

    def run(self, mode, seeds, simulations, progress=None):
        # Keep at most one job per worker in flight. Pausing must not queue a whole epoch.
        jobs = iter((mode, seed, simulations) for seed in seeds)
        if progress:
            progress(mode, 0, len(seeds))
        if not self.pool:
            for i, job in enumerate(jobs, 1):
                yield _run(job, self.players, self.check_stop)
                if progress:
                    progress(mode, i, len(seeds))
            return
        pending = deque(self.pool.submit(_worker, job) for job in islice(jobs, self.workers))
        done = 0
        while pending:
            yield pending.popleft().result()
            done += 1
            if progress:
                progress(mode, done, len(seeds))
            job = next(jobs, None)
            if job is not None:
                pending.append(self.pool.submit(_worker, job))

    def evaluate(self, seeds, simulations, progress=None):
        modes = ("baseline", "champion") if self.players[1] else ("baseline",)
        return {mode: summarize(list(self.run(mode, seeds, simulations, progress))) for mode in modes}
