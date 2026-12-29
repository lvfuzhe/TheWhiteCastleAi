"""Public decision/chance tree. Natural chance visits exclude user-directed paths."""

import math
import random
import time
from dataclasses import dataclass
from typing import NamedTuple

from . import editor, endgame
from .actions import Action, actions
from .catalog import CARDS, GARDENS
from .policy import BASELINE
from .rewards import fits
from .rules import resolve, step
from .state import FINISHED, ROUND_END, check, outcome

DEFAULTS = {
    "minimumSamples": 16,
    "explorationRate": 0.1,
    "replyReviewPercent": 15,
    "replyReviewSamples": 32,
    "hierarchicalSearch": True,
    "subactionMinimumSamples": 4,
    "subactionExplorationRate": 0.15,
}
GOALS = ("normal", "raise-own-score", "lower-rival-score", "win-rate")


def options(raw):
    opts = DEFAULTS | (raw or {})
    for k in ("minimumSamples", "replyReviewSamples", "subactionMinimumSamples"):
        check(type(opts[k]) is int and 1 <= opts[k] <= 100000, "最低采样次数须为 1–100000。")
    for k in ("explorationRate", "subactionExplorationRate"):
        check(0 <= opts[k] <= 1, "强制探索比例须为 0–100%。")
    check(
        0 <= opts["replyReviewPercent"] <= 100 and type(opts["hierarchicalSearch"]) is bool,
        "探索参数无效。",
    )
    return opts


def goals(data):
    result = tuple(data.get(k) or "normal" for k in ("ownStrategy", "opponentStrategy"))
    check(all(g in GOALS for g in result), "请选择有效的策略。")
    return result


class Value(NamedTuple):
    own: float
    opponent: float
    win: float
    low: float | None = None
    high: float | None = None

    @property
    def margin(self):
        return self.own - self.opponent


@dataclass(slots=True)
class Stats:
    n: int = 0
    own: float = 0
    opponent: float = 0
    wins: float = 0
    squares: float = 0
    tree_terminals: int = 0
    depth_sum: int = 0
    max_depth: int = 0

    def add(self, v, depth=0, natural_terminal=False):
        self.tree_terminals += int(natural_terminal)
        self.depth_sum += depth
        self.max_depth = max(depth, self.max_depth)
        self.n += 1
        self.own += v.own
        self.opponent += v.opponent
        self.wins += v.win
        self.squares += v.margin**2

    def mean(self):
        if self.n:
            return Value(self.own / self.n, self.opponent / self.n, self.wins / self.n)

    def result(self, id):
        v = self.mean()
        sd = None
        if self.n > 1:
            sd = math.sqrt(max(0, (self.squares - self.n * v.margin**2) / (self.n - 1)))
        return {
            "id": id,
            "samples": self.n,
            "own": v and v.own,
            "opponent": v and v.opponent,
            "margin": v and v.margin,
            "winRate": v and v.win,
            "marginDeviation": sd,
            "marginConfidence": None if sd is None else 1.96 * sd / math.sqrt(self.n),
        }


@dataclass(slots=True, eq=False)
class Edge:
    link: int
    move: Action
    label: str
    key: tuple | None = None
    result: int | tuple | None = None
    target: object = None
    closed: bool = False
    visits: int = 0
    natural: int = 0
    prior: float = 0
    manual: bool = False
    reviews: int = 0
    folded: int = 0

    @property
    def id(self):
        return self.move.id

    @property
    def value(self):
        return self.target and self.target.value


class Node:
    __slots__ = (
        "best",
        "biased",
        "certificate",
        "direct",
        "edges",
        "exact",
        "kind",
        "legacy",
        "prediction",
        "prepared",
        "ranked",
        "restricted",
        "start",
        "state",
        "stats",
        "streak",
        "trials",
        "value",
    )

    def __init__(self, state, start=None):
        self.state = state
        self.biased = False
        self.kind = "terminal" if state.phase == FINISHED else "chance" if state.chance else "decision"
        self.edges = {}
        self.stats = Stats()
        self.prediction = self.value = self.best = None
        self.exact = self.ranked = self.prepared = False
        self.start = start
        self.trials = {}
        self.streak = 0
        self.certificate = self.restricted = False
        self.legacy = None
        self.direct = Stats()

    @property
    def scope(self):
        return (self.state.hand, self.state.active)


def placement_key(s, m):
    if m.endpoint < 0:
        return None
    _, die, space = m.id.split(":")
    d = next(d for d in s.dice if d.id == int(die))
    return (d.color, d.value, int(space))


def decision_moves(s):
    moves = actions(s, collapse_cards=True)
    if len(moves) > 1 and s.tasks and s.tasks[0].kind == "round-gardens":
        # Collect independent coins first. Leave capped rewards selectable
        # if they could overflow during this action chain.
        fixed = None
        for m in moves:
            if m.id.startswith("round-garden:"):
                reward = GARDENS[s.gardens[int(m.id.split(":")[1])]]
                if reward.kind == "gain" and reward.arg == 3:
                    return [m]
                if reward.kind == "gain" and reward.arg == 4 and fits(s, [reward]):
                    fixed = m
        if fixed and all(GARDENS[s.gardens[e.arg]].kind == "gain" for e in s.tasks[0].children):
            return [fixed]
    return moves


def advance(s, move, start):
    was_round_end = s.phase == ROUND_END
    step(s, move)
    if not was_round_end and s.phase == ROUND_END:
        return s.clone()
    return start if s.phase == ROUND_END else None


def aggregate(edges, exact=False, roll=False):
    weighted = [(e.value, 1 if exact else e.natural) for e in edges if e.value and (e.natural or exact)]
    if not weighted:
        return None
    total = sum(n for _, n in weighted)
    means = [sum(v[i] * n for v, n in weighted) / total for i in range(3)]
    lows = [v.low if v.low is not None else v.margin for v, _ in weighted]
    highs = [v.high if v.high is not None else v.margin for v, _ in weighted]
    if roll:
        return Value(
            *means,
            sum(l * n for l, (_, n) in zip(lows, weighted)) / total,
            sum(h * n for h, (_, n) in zip(highs, weighted)) / total,
        )
    return Value(*means, min(lows), max(highs))


class Tree:
    def __init__(self, s, strategies, policy=BASELINE):
        self.own = s.active
        self.goals = strategies
        self.policy = policy
        self.margin_weight = getattr(policy, "margin_weight", 0.0)
        self.puct = hasattr(policy, "predict") and strategies == ("win-rate", "win-rate")
        self.rollout_mode = None
        self.root = Node(s, s if s.phase == ROUND_END else None)
        self.rng = random.Random(s.random)
        self.filters = {}
        self.proofs = {}
        self.cache = {}
        self.packages = {}
        self.borrowed = self.verified = self.restored = 0
        self.serial = 0
        self.legacy = None
        self.sample_source = None
        self.modified = False
        self.prepare(self.root)

    def link(self):
        self.serial += 1
        return self.serial

    def terminal(self, s):
        a, b, w = outcome(s)
        return Value(a, b, w) if self.own == 0 else Value(b, a, 1 - w)

    def prepare(self, node):
        if node.prepared:
            return
        node.prepared = True
        s = node.state
        if node.kind == "terminal":
            node.value = self.terminal(s)
            node.exact = True
        elif node.kind == "decision":
            for m in decision_moves(s):
                e = Edge(self.link(), m, editor.label(s, m), placement_key(s, m))
                node.edges[e.link] = e

    def chance(self, node, result, manual=False):
        for e in node.edges.values():
            if e.result == result:
                e.manual |= manual
                return e
        link = self.link()
        asset = None
        if node.state.roll:
            label = "新一轮骰点 · " + " / ".join(",".join(map(str, result[i : i + 3])) for i in (0, 3, 6))
        else:
            label = f"补牌 · 房间 {node.state.tasks[0].arg + 1} · #{result}"
            asset = CARDS[result].asset
        e = Edge(link, Action(f"chance:{link}", label, asset), label, result=result, manual=manual)
        node.edges[link] = e
        return e

    def follow(self, node, e):
        if e.target is not None:
            if e.target.legacy:
                self.legacy.expand(self, e.target)
            return e.target
        s = node.state.clone()
        start = node.start
        if node.kind == "chance":
            resolve(s, e.result)
            if s.phase != ROUND_END:
                start = None
        else:
            start = advance(s, e.move, start)
        labels = [e.label]
        while not s.chance and s.phase != FINISHED:
            choices = decision_moves(s)
            if len(choices) != 1:
                break
            labels.append(editor.label(s, choices[0]))
            start = advance(s, choices[0], start)
        e.label = " → ".join(labels)
        e.folded = len(labels) - 1
        e.target = Node(s, start)
        self.prepare(e.target)
        return e.target

    def walk(self, path, fold=False):
        trail = []
        node = self.root
        for link in path or []:
            check(link in node.edges, "搜索路径已失效，请返回根节点。")
            e = node.edges[link]
            trail.append((node, e))
            node = self.follow(node, e)
        while fold and node.kind == "decision" and len(node.edges) == 1:
            e = next(iter(node.edges.values()))
            trail.append((node, e))
            node = self.follow(node, e)
        return node, trail

    def allowed(self, node):
        open_edges = [e for e in node.edges.values() if not e.closed]
        selected = self.filters.get(node.scope) if node.state.placement else None
        if selected:
            return [e for e in open_edges if e.key in selected] or open_edges
        return open_edges

    def filtered_moves(self, s, moves):
        keys = self.filters.get((s.hand, s.active))
        if keys:
            return [m for m in moves if placement_key(s, m) in keys] or moves
        return moves

    @staticmethod
    def refill_value(values):
        return Value(
            *(sum(v[i] for v in values) / len(values) for i in range(3)),
            min(v.low if v.low is not None else v.margin for v in values),
            max(v.high if v.high is not None else v.margin for v in values),
        )

    def utility(self, node, v):
        ours = node.state.active == self.own
        goal = self.goals[0 if ours else 1]
        margin = v.margin if ours else -v.margin
        if goal == "win-rate":
            return (v.win if ours else 1 - v.win, margin)
        if goal == "lower-rival-score":
            return (-(v.opponent if ours else v.own), margin)
        if goal == "raise-own-score":
            return (v.own if ours else v.opponent, margin)
        return (margin, v.win if ours else 1 - v.win)

    def ranking(self, node):
        allowed = self.allowed(node)
        ranked = [e for e in allowed if e.value and (e.visits or e.target.exact)]
        solved = len(ranked) == len(allowed) and all(e.target.exact for e in ranked)
        if self.puct and not solved:
            return sorted(ranked, key=lambda e: (e.visits, self.utility(node, e.value)), reverse=True)
        return sorted(ranked, key=lambda e: (self.utility(node, e.value), e.visits), reverse=True)

    def backup(self, node):
        if node.kind == "terminal" or node.certificate or node.legacy:
            return
        old = node.best
        if node.kind == "chance":
            edges = list(node.edges.values())
            s = node.state
            node.exact = (
                not s.roll
                and len(edges) == len(s.deck(s.tasks[0].arg))
                and all(e.target and e.target.exact for e in edges)
            )
            node.value = aggregate(edges, node.exact, s.roll)
            if not node.exact and node.direct.n:
                direct = node.direct.mean()
                if node.value is None:
                    node.value = direct
                else:
                    natural = sum(e.natural for e in edges if e.value)
                    v = node.value
                    node.value = Value(
                        *(
                            (v[i] * natural + direct[i] * node.direct.n) / (natural + node.direct.n)
                            for i in range(3)
                        ),
                        v.low,
                        v.high,
                    )
            node.best = max(
                (e for e in edges if e.value and e.natural), key=lambda e: e.natural, default=None
            )
        else:
            ranked = self.ranking(node)
            node.exact = (
                bool(ranked)
                and len(ranked) == len(self.allowed(node))
                and all(e.target.exact for e in ranked)
            )
            node.best = ranked[0] if ranked else None
            node.value = (
                node.best.value
                if ranked
                else node.stats.mean()
                if not any(e.visits for e in node.edges.values())
                else None
            )
            if node.best is not old:
                node.streak = node.stats.n

    def change(self, node, trail, op, data):
        check(node.kind == "decision", "只可修改决策节点。")
        by_id = {e.id: e for e in node.edges.values()}
        if op == "placement-filter":
            ids = data["actions"]
            check(
                node.state.placement
                and len(ids) == len(set(ids))
                and all(k in by_id and not by_id[k].closed for k in ids),
                "请选择当前节点已开启的主行动。",
            )
            if ids:
                self.filters[node.scope] = {by_id[k].key for k in ids}
            else:
                self.filters.pop(node.scope, None)
        else:
            e = by_id.get(data["id"])
            check(e, "找不到动作分支。")
            if op.endswith("close-below"):
                ids = set(data.get("below") or [])
                check(not e.closed and e.id not in ids and ids <= by_id.keys(), "批量关闭范围无效。")
                for k in ids:
                    by_id[k].closed = True
            else:
                closed = data["closed"]
                check(
                    type(closed) is bool
                    and (not closed or any(x != e and not x.closed for x in by_id.values())),
                    "至少保留一个开启的动作分支。",
                )
                e.closed = closed
        # Reopening a branch cannot undo the biased statistics already backed up.
        self.modified = True
        self.proofs.clear()
        self.cache.clear()
        if op == "placement-filter":
            self.refresh(self.root)
        else:
            node.certificate = False
            node.restricted = True
            self.backup(node)
            for parent, _ in reversed(trail):
                parent.certificate = False
                parent.restricted = True
                self.backup(parent)

    def refresh(self, node):
        node.certificate = False
        for e in node.edges.values():
            if e.target:
                self.refresh(e.target)
        self.backup(node)

    def solve(self, node, trail, budget=0.035):
        if (
            node.state.hand < 17
            or (node.exact and not node.certificate)
            or self.goals != ("win-rate", "win-rate")
        ):
            return False
        proof = self.proofs.setdefault(node, endgame.prove(self, node))
        deadline = time.perf_counter() + budget
        while time.perf_counter() < deadline:
            if next(proof, False) is False:
                self.proofs.pop(node, None)
                break
        self.backup(node)
        for parent, _ in reversed(trail):
            self.backup(parent)
        return node in self.proofs
