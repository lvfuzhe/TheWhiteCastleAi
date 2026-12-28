"""Reproducible CPU actors for search self-play and paired matches."""

import math
import multiprocessing
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .neural import MARGIN_SCALE, SCORE_SCALE, observe
from .policy import BASELINE
from .rules import random_result, resolve, step
from .search import Search
from .state import FINISHED, check, new_game, outcome
from .tree import decision_moves


def duel(seed, policies, simulations, trace=None, monitor=None):
    s = new_game(seed)
    # Neither spending more search nor drawing a card should change the actual dice.
    rolls = random.Random(f"rolls:{seed}")
    cards = random.Random(f"cards:{seed}")
    search = random.Random(f"search:{seed}")
    play = random.Random(f"play:{seed}")
    for _ in range(1024):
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


def self_play(policy, seed, simulations):
    check(simulations > 0 and hasattr(policy, "predict"), "需要策略价值网络和正数搜索次数。")
    trace = []
    a, b, win = duel(seed, (policy, policy), simulations, trace)
    target = (a + b) / (2 * SCORE_SCALE) - 0.5
    margin = (a - b) / MARGIN_SCALE
    labels = np.array([[win, margin, target], [1 - win, -margin, target]], dtype=np.float32)
    return [(*observation, pi, labels[seat]) for seat, observation, pi in trace]


def pair(policy, opponent, seed, simulations):
    left, right = [], []
    a, b, first = duel(seed, (policy, opponent), simulations, monitor=(0, left))
    c, d, second = duel(seed, (opponent, policy), simulations, monitor=(1, right))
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


def _initialize(policy, champion):
    global _players
    torch.set_num_threads(1)
    _players = (policy, champion)


def _run(job, players):
    mode, seed, simulations = job
    policy, champion = players
    if mode == "play":
        return self_play(policy, seed, simulations)
    return pair(policy, BASELINE if mode == "baseline" else champion, seed, simulations)


def _worker(job):
    return _run(job, _players)


class Arena:
    """Share CPU parameters between rounds. Update only after all results have returned."""

    def __init__(self, policy, champion, workers):
        self.players = policy, champion
        self.pool = None
        if workers > 1:
            for player in self.players:
                if hasattr(player, "net"):
                    player.net.share_memory()
            self.pool = ProcessPoolExecutor(
                workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=_initialize,
                initargs=self.players,
            )

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        if self.pool:
            self.pool.shutdown(cancel_futures=True)

    def run(self, mode, seeds, simulations):
        jobs = [(mode, seed, simulations) for seed in seeds]
        if self.pool:
            return self.pool.map(_worker, jobs)
        return (_run(job, self.players) for job in jobs)

    def evaluate(self, seeds, simulations):
        modes = ("baseline", "champion") if self.players[1] else ("baseline",)
        return {mode: summarize(list(self.run(mode, seeds, simulations))) for mode in modes}
