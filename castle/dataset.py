"""Local SQLite library and versioned, public-only JSON lines for offline exchange."""

import gzip
import hashlib
import json
import math
import sqlite3
import zlib
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from uuid import UUID

from .catalog import Effect
from .editor import numbers, unique, validate
from .encoding import BOARD_SIZE, TASK_TYPES, board
from .state import Die, Player, State, check
from .tree import decision_moves

FORMAT = "castle-public-duel-1"
MIN_VISITS = 64
PENDING, POLICY, EXACT = range(3)


def encode(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def public_state(s):
    data = asdict(s)
    for key in ("random", "last", "upcomingDice", "stamp", "nextDie", "bridgeBeforePlacement"):
        del data[key]
    for p in data["players"]:
        del p["name"]
    for deck in ("stewardDeck", "diplomatDeck"):
        data[deck].sort()
    # Keep tie priority, not the number of earlier influence gains.
    a, b = (p.influenceStamp for p in s.players)
    for p, stamp in zip(data["players"], (int(a > b), int(b > a))):
        p["influenceStamp"] = stamp
    data["dice"] = [
        Die(i, d.color, d.value, d.space) for i, d in enumerate(sorted(s.dice, key=lambda d: d.id))
    ]
    return data


def restore_state(data):
    def effect(row):
        kind, n, arg, children = row
        check(kind in TASK_TYPES and type(n) is int and type(arg) is int, "无法识别的待结算行动。")
        return Effect(kind, n, arg, tuple(map(effect, children)))

    s = State(random=1, **data)
    check(type(s.round) is int and 1 <= s.round <= 3, "轮次无效。")
    s.players = [Player(name=str(i), **p) for i, p in enumerate(s.players)]
    s.dice = [Die(*d) for d in s.dice]
    s.nextDie = len(s.dice)
    s.tasks = list(map(effect, s.tasks))
    s.upcomingDice = [1] * (9 * (3 - s.round))
    validate(s)
    check(
        numbers(s.favors, 3, -1, 9)
        and unique(s.favors)
        and all(i == -1 or i in s.top for i in s.favors)
        and numbers(s.draftResources, 3, 0, 9)
        and len(s.draftActions) == 3
        and all(i in (0, 301, 302, 303) for i in s.draftActions)
        and len(s.roundGardeners) <= 10
        and len(s.daimyoArrivals) <= 10
        and all(type(i) is int and 0 <= i < 10 for i in s.roundGardeners + s.daimyoArrivals)
        and all(type(b) is bool for b in (s.placed, s.simplify, s.collapse))
        and len(board(s)) == BOARD_SIZE,
        "样本局面不完整。",
    )
    # Rebuild the public pool independently, without trusting a transferred deck.
    s.stewardDeck, s.diplomatDeck = [], []
    s.rebuild()
    check(encode(public_state(s)) == encode(data), "盘面含非公开字段或格式无效。")
    return s


def action_key(move):
    if move.endpoint < 0:
        return move.id
    # Absolute die IDs differ after a round transition or an archive import.
    return f"place:{move.endpoint}:{move.placement_key[1]}"


def position_id(data):
    return hashlib.sha256(encode(data).encode()).hexdigest()


def validate_record(row):
    check(set(row) == {"state", "kind", "source", "epoch", "counts", "value"}, "样本字段不匹配。")
    s = restore_state(row["state"])
    moves = decision_moves(s)
    keys = {action_key(m) for m in moves}
    check(len(keys) == len(moves) > 1, "需要有多个合法动作的决策局面。")
    kind, source, epoch = row["kind"], row["source"], row["epoch"]
    counts, value = row["counts"], row["value"]
    check(type(kind) is int and kind in (PENDING, POLICY, EXACT), "未知样本类型。")
    check(epoch is None or type(epoch) is int and epoch >= 0, "模型代数无效。")
    check(
        isinstance(counts, dict) and all(type(n) is int and 0 <= n <= 10**12 for n in counts.values()),
        "样本访问次数无效。",
    )
    if kind == PENDING:
        check(source == "" and not counts and value is None, "待重搜盘面不能带标签。")
        return
    check(keys == counts.keys(), "样本合法动作与本机规则不一致。")
    if kind == POLICY:
        check(
            UUID(source).hex == source and sum(counts.values()) >= MIN_VISITS and value is None,
            "策略样本来源、预算或标签无效。",
        )
    else:
        check(
            source == ""
            and sum(counts.values()) == 1
            and isinstance(value, list)
            and len(value) == 3
            and all(type(x) in (int, float) and math.isfinite(x) for x in value)
            and 0 <= value[0] <= 1
            and min(value[1:]) >= 0
            and max(value[1:]) <= 10**6,
            "精确样本标签无效。",
        )


class Dataset:
    def __init__(self, path):
        self.path = Path(path)

    @contextmanager
    def connect(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=5)
        try:
            with db:
                db.execute("""CREATE TABLE IF NOT EXISTS samples (
                    position TEXT, source TEXT, kind INTEGER, visits INTEGER, record TEXT,
                    PRIMARY KEY(position,source))""")
                yield db
        finally:
            db.close()

    def add(self, rows):
        """Keep the largest cumulative snapshot per tree, never count overlapping exports twice."""
        changes = 0
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            for row in rows:
                validate_record(row)
                key, kind = position_id(row["state"]), row["kind"]
                visits = sum(row["counts"].values())
                current = db.execute("SELECT max(kind) FROM samples WHERE position=?", (key,)).fetchone()[0]
                if current is not None and current > kind:
                    continue
                if current is not None and current < kind:
                    db.execute("DELETE FROM samples WHERE position=?", (key,))
                changes += db.execute(
                    """INSERT INTO samples VALUES (?,?,?,?,?)
                    ON CONFLICT(position,source) DO UPDATE SET visits=excluded.visits,record=excluded.record
                    WHERE excluded.visits>visits OR (excluded.visits=visits AND excluded.record>record)""",
                    (key, row["source"], kind, visits, encode(row)),
                ).rowcount
        return changes

    def stats(self):
        counts = [0] * 3
        if self.path.exists():
            with self.connect() as db:
                for kind, n in db.execute(
                    "SELECT kind,count(DISTINCT position) FROM samples GROUP BY kind"
                ):
                    counts[kind] = n
        return {
            "positions": sum(counts),
            "pending": counts[PENDING],
            "policy": counts[POLICY],
            "exact": counts[EXACT],
            "usable": counts[POLICY] + counts[EXACT],
        }

    def records(self, pending=False, limit=None, rng=None):
        """One position per training example. Combine independent trees by natural visit counts."""
        if not self.path.exists():
            return
        with self.connect() as db:
            db.execute("BEGIN")
            keys = [
                k
                for (k,) in db.execute(
                    "SELECT DISTINCT position FROM samples WHERE (kind=0)=? ORDER BY position", (pending,)
                )
            ]
            if limit is not None:
                keys = rng.sample(keys, min(len(keys), limit)) if rng else keys[:limit]
            for key in keys:
                parts = [
                    json.loads(text)
                    for (text,) in db.execute(
                        "SELECT record FROM samples WHERE position=? ORDER BY source", (key,)
                    )
                ]
                row = parts[0]
                for part in parts[1:]:
                    for action, n in part["counts"].items():
                        row["counts"][action] += n
                yield row

    def export(self, path):
        check(path.resolve() != self.path.resolve(), "不能覆盖样本库。")
        tmp = path.with_suffix(path.suffix + ".part")
        with self.connect() as db, gzip.open(tmp, "wt", encoding="utf8") as f:
            print(encode({"format": FORMAT}), file=f)
            for (text,) in db.execute("SELECT record FROM samples ORDER BY position,source"):
                print(text, file=f)
        tmp.replace(path)

    def merge(self, paths):
        def rows():
            for path in paths:
                with gzip.open(path, "rt", encoding="utf8") as f:
                    check(json.loads(f.readline()) == {"format": FORMAT}, "样本包版本不兼容。")
                    for line in f:
                        yield json.loads(line)

        try:
            return self.add(rows())
        except (
            gzip.BadGzipFile,
            zlib.error,
            EOFError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            OverflowError,
            RecursionError,
        ) as exc:
            raise ValueError("样本包损坏或记录格式无效。") from exc
