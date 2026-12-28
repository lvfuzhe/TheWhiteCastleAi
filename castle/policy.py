"""Public after-state features, weak heuristic baseline and portable PyTorch inference."""

import json
import math
from pathlib import Path

from .actions import actions
from .catalog import ANY, CARDS, GARDEN_COST, GARDEN_POINTS, YARDS, Effect
from .history import model_info, weight_id
from .rewards import expanded
from .rules import random_result, resolve, step
from .state import FINISHED, check, outcome, scores

PRESET = json.loads(Path(__file__).with_name("weak-2p.json").read_text(encoding="utf8"))
MODEL = Path(__file__).resolve().parent.parent / "models" / "duel.json"
COMMANDS = (
    "draft",
    "place",
    "principal",
    "garden",
    "yard",
    "climb",
    "audience",
    "domain",
    "pay",
    "light",
    "skip",
    "resource",
    "resources",
    "card-row",
    "tile",
    "cross",
    "stop",
    "trade-claim",
)
FEATURES = (
    "points",
    "food",
    "iron",
    "pearl",
    "coins",
    "seals",
    "earned",
    "influence",
    "gardens",
    "warriors",
    "lantern",
    "chain",
    "future",
    "cost",
    "low",
    "round",
    "hand",
    "margin",
    "rival_seals",
    "rival_pearls",
    "food_left",
    "iron_left",
    "pearls_left",
    "coins_left",
    "seals_left",
    "promotions",
    "remaining_dice",
    *COMMANDS,
    *(f"space_{i}" for i in range(11)),
)


def opportunity(s, e):
    p = s.current
    r = p.resources
    if e.kind == "pay":
        return max(0, opportunity(s, e.children[0]) - 0.45 * e.amount) if r[e.arg] >= e.amount else 0
    if e.kind == "courtier":
        return (
            int(-1 in p.courtiers and r[3] + r[4] >= 2) * 1.7
            + int(r[2] + r[4] // 2 >= 2 and (any(0 <= x < 6 for x in p.courtiers) or r[3] >= 2)) * 4.5
        )
    if e.kind == "gardener":
        return (
            max(
                (
                    0.7 * GARDEN_POINTS[c] + 0.8
                    for i, c in enumerate(s.gardens)
                    if i not in p.gardeners and GARDEN_COST[c] <= r[0] + r[4] // 2
                ),
                default=0,
            )
            if -1 in p.gardeners
            else 0
        )
    if e.kind == "warrior":
        return (
            (2 + int(r[1] >= 3) + sum(x > 0 for x in p.courtiers))
            if r[1] + r[4] // 2 and -1 in p.warriors
            else 0
        )
    if e.kind == "principal-choice":
        return max(
            opportunity(s, Effect("courtier")),
            opportunity(s, Effect("gardener" if not e.amount else "warrior")),
        )
    if e.kind in ("card-actions", "card-row", "sequence", "order"):
        return sum(opportunity(s, c) for c in e.children)
    if e.kind == "yard-reward":
        return opportunity(s, YARDS[s.yards[e.arg]])
    if e.kind == "gain":
        return e.amount * (0.4 if e.arg == 3 else 1.15 if e.arg == ANY else 0.9)
    if e.kind in ("all", "lantern", "well"):
        return sum(opportunity(s, c) for c in expanded(s, e))
    return {"light": 2.7, "domain": 3.8, "influence": 1.2, "refill-room": 0}.get(e.kind, 2.2)


def features(s, moves):
    """No deck order, future dice, seed, or absolute seat is visible to the policy."""
    seat, p = s.active, s.current
    rival = s.players[1 - seat]
    before = scores(s)
    base = before[seat]["total"]
    w = PRESET["rounds"][s.round - 1]
    rows, priors = [], []
    for m in moves:
        after = s.clone()
        step(after, m)
        q = after.players[seat]
        delta = [v - u for u, v in zip(p.resources, q.resources)]
        points = scores(after)[seat]["total"] - base
        garden = p.gardeners.count(-1) - q.gardeners.count(-1)
        warriors = p.warriors.count(-1) - q.warriors.count(-1)
        lantern = len(q.lanternCards) - len(p.lanternCards)
        chain = sum(opportunity(after, e) for e in after.tasks[:3]) if after.active == seat else 0
        future = opportunity(after, CARDS[q.actionCard].rows[0]) if m.id.startswith("draft:") else 0
        cost = max(0, -delta[4])
        cmd = m.id.split(":")[0]
        low = int(m.endpoint >= 0 and m.endpoint % 2 == 0)
        space = int(m.id.split(":")[2]) if cmd == "place" else -1
        if space >= 8:
            space = 8 + (space - 8) % 3
        row = [
            points / 5,
            *(x / 4 for x in delta),
            garden,
            warriors,
            lantern,
            chain / 6,
            future / 5,
            cost / 4,
            low,
            s.round / 3,
            s.hand / 18,
            (base - before[1 - seat]["total"]) / 30,
            rival.resources[4] / 5,
            rival.resources[2] / 7,
            *(x / 7 for x in q.resources[:5]),
            sum(x > 0 for x in q.courtiers) / 5,
            len(after.bridge) / 9,
        ]
        row.extend(int(cmd == c) for c in COMMANDS)
        row.extend(int(space == i) for i in range(11))
        rows.append(row)
        inventory = (
            0.8 * delta[0]
            + 0.64 * delta[1]
            + 1.04 * delta[2]
            + 0.32 * delta[3]
            + 0.68 * w["sealRetention"] * delta[4]
        )
        prior = (
            w["score"] * points
            + w["opportunity"] * (inventory + 0.7 * future)
            + w["heron"] * 0.85 * delta[6]
            + w["actionChain"] * chain
            + w["gardenIncome"] * (3 - s.round) * garden
            + w["warrior"] * warriors
            + w["lanternGrowth"] * lantern
            - 0.4 * (cmd in ("skip", "stop"))
        )
        priors.append(prior)
    return rows, priors


class Policy:
    """A residual linear policy. The zero residual is the untrained heuristic."""

    def __init__(self, weights=None):
        self.weights = weights
        if weights is not None:
            check(
                len(weights) == len(FEATURES) and all(math.isfinite(x) for x in weights),
                "模型权重格式不正确。",
            )

    @classmethod
    def load(cls, path=MODEL):
        data = json.loads(path.read_text(encoding="utf8"))
        if data["version"] == 2:
            check(isinstance(data.get("weights"), dict), "策略价值模型格式无效。")
            policy = cls.from_archive(data["weights"])
            policy.weight_id = weight_id(data)
        else:
            check(data["version"] == 1 and tuple(data["features"]) == FEATURES, "模型特征版本不兼容。")
            policy = cls(data["weights"])
        policy.info = model_info(path, data)
        return policy

    @classmethod
    def from_archive(cls, weights):
        if isinstance(weights, dict):
            try:
                from .neural import NeuralPolicy
            except ModuleNotFoundError as exc:
                raise ValueError("神经网络模型需要安装 requirements-train.txt 中的依赖。") from exc
            return NeuralPolicy.from_weights(weights)
        return cls(weights)

    def logits(self, rows, priors):
        if self.weights is None:
            return priors
        return [p + sum(x * w for x, w in zip(row, self.weights)) for row, p in zip(rows, priors)]

    def rank(self, s, moves):
        return self.logits(*features(s, moves))

    def choose(self, s, moves, rng):
        if len(moves) == 1:
            return moves[0]
        if rng.random() < PRESET["noiseProbability"]:
            return rng.choice(moves)
        values = self.rank(s, moves)
        noise = PRESET["noiseAmplitude"]
        return moves[max(range(len(values)), key=lambda i: values[i] + rng.uniform(-noise, noise))]


BASELINE = Policy()


def play(s, policies, rng, trace=None):
    # Chance and decision streams stay independent for paired comparisons.
    import random

    chance = random.Random(rng.getrandbits(64))
    for _ in range(1024):
        if s.phase == FINISHED:
            return outcome(s)
        if s.chance:
            resolve(s, random_result(s, chance))
            continue
        moves = actions(s, collapse_cards=True)
        policy = policies[s.active]
        if trace is not None and len(moves) > 1:
            rows, prior = features(s, moves)
            logits = policy.logits(rows, prior)
            weights = [math.exp(x - max(logits)) for x in logits]
            i = rng.choices(range(len(moves)), weights)[0]
            trace.append((s.active, rows, prior, i))
            move = moves[i]
        else:
            move = policy.choose(s, moves, rng)
        step(s, move)
    raise ValueError("对局行动数超出上限。")
