"""Atomic local archives. No pickle or executable model files are loaded."""

import gzip
import json
import uuid
from dataclasses import asdict, astuple, fields
from datetime import UTC, datetime
from pathlib import Path

from .catalog import COSTS, Effect
from .editor import validate
from .policy import BASELINE, Policy
from .rewards import pump
from .rules import SampleRandom
from .search import ROLLOUTS, Search, margin_weight
from .state import DRAFT, ROUND_END, Die, Player, State, check
from .tree import Stats, Value, goals, options

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "UserSettings"


def serialize(s):
    data = asdict(s)
    for k in ("dice", "favors", "bridgeBeforePlacement", "simplify", "collapse"):
        del data[k]
    data.update(
        version=6,
        independentDraft=False,
        favorOwners=[i // 5 for i in s.favors],
        favorPieces=[i % 5 if i >= 0 else -1 for i in s.favors],
        bridge=[{"id": d.id, "color": d.color, "value": d.value} for d in s.bridge],
        spaces=[
            {
                "id": j,
                "name": s.space_name(j),
                "owner": (j - 8) // 3 if j >= 8 else -1,
                "value": cost,
                "dice": [{"id": d.id, "color": d.color, "value": d.value} for d in s.dice if d.space == j],
            }
            for j, cost in enumerate(COSTS)
        ],
    )

    def effect(e):
        return {"kind": e.kind, "arg": e.arg, "amount": e.amount, "children": list(map(effect, e.children))}

    data["tasks"] = list(map(effect, s.tasks))
    for saved, p in zip(data["players"], s.players):
        saved.update(control=0, lantern=list(map(effect, p.lantern)))
    return data


def deserialize(saved):
    d = saved["state"]
    check(
        d["version"] in (5, 6) and not (d["phase"] == DRAFT and d.get("independentDraft")),
        "局面版本不兼容。",
    )
    s = State(**{f.name: d[f.name] for f in fields(State) if f.name in d})
    s.players = [Player(**{f.name: p[f.name] for f in fields(Player)}) for p in d["players"]]
    s.tasks = list(map(Effect.read, d["tasks"]))
    s.dice = [Die(**die) for die in d["bridge"]] + [
        Die(**die, space=area["id"]) for area in d["spaces"] for die in area["dice"]
    ]
    s.bridgeBeforePlacement = saved.get("bridgeBeforePlacement")
    flags = saved.get("checkpoint", saved)
    s.simplify = flags.get("simplifyCourtierActions", True)
    s.collapse = flags.get("collapseEquivalentCourtierChoices", True)
    if d["version"] == 5:
        s.upcomingDice = [s.next_int(6) + 1 for _ in range(9 * (3 - s.round))]
    for j, owner in enumerate(d["favorOwners"]):
        if owner >= 0:
            piece = d.get("favorPieces", [-1] * 3)[j]
            s.favors[j] = (
                5 * owner + piece
                if piece >= 0
                else next(x for x in s.top if x // 5 == owner and x not in s.favors)
            )
    validate(s)
    pump(s)
    return s


class Legacy:
    """Expand the C# checkpoint on demand. Nodes in that format can have multiple parents."""

    def __init__(self, data):
        self.data = data
        self.nodes = data["nodes"]
        self.stats = {}
        self.limit = max((e["link"] for n in self.nodes for e in n["edges"]), default=0)

    def totals(self, i):
        if i in self.stats:
            return self.stats[i]
        n = self.nodes[i - 1]
        raw = n["direct"]
        sums = [raw[k] for k in ("weight", "own", "opponent", "wins", "marginSquared")]
        for e in n["edges"]:
            if e["visits"] and e["target"]:
                child = self.totals(e["target"])
                if child.n:
                    for j, x in enumerate(astuple(child)[:5]):
                        sums[j] += x * e["visits"] / child.n
        scale = n["samples"] / sums[0] if sums[0] else 0
        result = Stats(n["samples"], *(x * scale for x in sums[1:]))
        self.stats[i] = result
        return result

    def attach(self, node, index):
        node.legacy = index
        node.stats = Stats(*astuple(self.totals(index)))
        node.value = node.stats.mean() or node.value

    def expand(self, tree, node):
        entry = self.nodes[node.legacy - 1]
        node.legacy = None
        moves = {e.id: e for e in node.edges.values()}
        for record in entry["edges"]:
            if node.kind == "chance":
                rng = SampleRandom(record["chanceSeed"])
                if node.state.roll:
                    result = record.get("roundDice") or [1 + rng.index(6) for _ in range(9)]
                    result = tuple(x for j in (0, 3, 6) for x in sorted(result[j : j + 3]))
                else:
                    deck = node.state.deck(node.state.tasks[0].arg)
                    result = deck[rng.index(len(deck))]
                edge = tree.chance(node, result, bool(record.get("roundDice")))
                edge.move = edge.move._replace(id=record["id"])
            else:
                edge = moves.get(record["id"])
            if not edge:
                continue
            del node.edges[edge.link]
            edge.link = record["link"]
            node.edges[edge.link] = edge
            edge.closed = record.get("closed", False)
            edge.visits, edge.natural = record["visits"], record["naturalVisits"]
            if record["target"]:
                self.attach(tree.follow(node, edge), record["target"])
        tree.backup(node)


def checkpoint(tree):
    if tree.sample_source is None:
        tree.sample_source = uuid.uuid4().hex

    def capture(node):
        if node.legacy:
            return node.legacy
        edges = []
        for e in node.edges.values():
            edges.append(
                [
                    e.link,
                    e.id,
                    e.result,
                    e.manual,
                    e.closed,
                    e.visits,
                    e.natural,
                    e.reviews,
                    capture(e.target) if e.target else None,
                ]
            )
        return {
            "stats": astuple(node.stats),
            "network": [node.prediction, [e.prior for e in node.edges.values()]]
            if node.prediction is not None
            else None,
            "direct": astuple(node.direct),
            "edges": edges,
            "proof": [node.value, node.best.link if node.best else None] if node.certificate else None,
            "restricted": node.restricted,
            "biased": node.biased,
            "streak": node.streak,
            "trials": [[list(cmds), n] for cmds, n in node.trials.items()],
        }

    return {
        "root": capture(tree.root),
        "rolloutMode": tree.rollout_mode,
        "sampleSource": tree.sample_source,
        "modified": tree.modified,
        "serial": tree.serial,
        "rng": tree.rng.getstate(),
        "filters": [[list(k), list(v)] for k, v in tree.filters.items()],
        "weights": tree.policy.weights,
        "marginWeight": tree.margin_weight,
        "modelInfo": getattr(tree.policy, "info", None),
        "legacy": tree.legacy.data if tree.legacy else None,
    }


def restore(s, saved):
    cp = saved["checkpoint"]
    policy = Policy.from_archive(cp["weights"]) if cp.get("weights") is not None else BASELINE
    if policy is not BASELINE:
        policy.info = cp.get("modelInfo")
    tree = Search(s, goals(saved["settings"]), policy)
    tree.rollout_mode = cp.get("rolloutMode")
    check(tree.rollout_mode is None or (tree.puct and tree.rollout_mode in ROLLOUTS), "存档模拟策略无效。")
    tree.margin_weight = margin_weight(cp.get("marginWeight", 0.0))
    tree.sample_source = cp.get("sampleSource")
    tree.modified = cp.get("modified", True)
    legacy = cp if "nodes" in cp else cp.get("legacy")
    if legacy:
        tree.legacy = Legacy(legacy)
        tree.serial = tree.legacy.limit
        if legacy is cp:
            for f in cp.get("placementFilters", []):
                tree.filters[f["hand"], f["seat"]] = {
                    (a["color"], a["value"], a["space"]) for a in f["actions"]
                }
            tree.legacy.attach(tree.root, 1)
            tree.legacy.expand(tree, tree.root)
            return tree
    tree.filters = {tuple(k): set(map(tuple, v)) for k, v in cp["filters"]}
    tree.serial = cp["serial"]
    ver, state, gauss = cp["rng"]
    tree.rng.setstate((ver, tuple(state), gauss))

    def read(node, record):
        if type(record) is int:
            tree.legacy.attach(node, record)
            return
        node.stats = Stats(*record["stats"])
        node.direct = Stats(*record.get("direct", []))
        node.trials = {tuple(cmds): n for cmds, n in record["trials"]}
        tree.restored += sum(n >= 4 for n in node.trials.values())
        original = {e.id: e for e in node.edges.values()}
        node.edges.clear()
        for link, id, result, manual, closed, visits, natural, reviews, target in record["edges"]:
            if node.kind == "chance":
                e = tree.chance(node, tuple(result) if isinstance(result, list) else result, manual)
                del node.edges[e.link]
                e.move = e.move._replace(id=id)
            else:
                e = original.pop(id)
            e.link, e.closed, e.visits, e.natural, e.reviews = link, closed, visits, natural, reviews
            check(0 <= natural <= visits <= node.stats.n, "搜索存档的访问次数无效。")
            node.edges[link] = e
            if target is not None:
                read(tree.follow(node, e), target)
        check(not original and (node.kind != "decision" or tree.allowed(node)), "搜索存档动作与规则不符。")
        node.restricted = record.get("restricted", False)
        if record.get("network"):
            prediction, priors = record["network"]
            node.prediction = Value(*prediction)
            for edge, prior in zip(node.edges.values(), priors, strict=True):
                edge.prior = prior
        node.biased = record.get("biased", True)
        if record.get("proof"):
            value, link = record["proof"]
            node.certificate = node.exact = True
            node.value = Value(*value)
            node.best = node.edges[link] if link else None
        tree.backup(node)
        node.streak = record["streak"]
        if node.state.placement and node.best:
            for commands, n in node.trials.items():
                if n >= 4 and commands[0] == node.best.id:
                    tree.packages[node.scope] = node, commands
                    break

    read(tree.root, cp["root"])
    # Rebuilding nodes allocated temporary links, all replaced by archived IDs.
    tree.serial = cp["serial"]
    return tree


class Store:
    def __init__(self, root=DEFAULT_DIR):
        self.root = Path(root)

    def location(self, search, id):
        folder = self.root / ("AnalysisSearches" if search else "AnalysisConfigurations")
        key = uuid.UUID(id).hex
        return folder / key if search else folder / (key + ".json")

    def list(self, search):
        folder = self.root / ("AnalysisSearches" if search else "AnalysisConfigurations")
        infos = []
        for f in folder.glob("*/info.json" if search else "*.json"):
            try:
                data = json.loads(f.read_text(encoding="utf-8-sig"))
                info = data["info"]
                if self.location(search, info["id"]) == (f.parent if search else f):
                    infos.append(info)
            except ValueError, OSError, KeyError, TypeError:
                continue
        return sorted(infos, key=lambda x: x["savedAt"], reverse=True)

    def save(self, s, request, tree=None):
        name = request["name"].strip()
        check(0 < len(name) <= 64, "请输入 1–64 个字符的名称。")
        info = {
            "id": str(uuid.uuid4()),
            "name": name,
            "savedAt": datetime.now(UTC).isoformat(),
            "hand": s.hand,
            "roundEnd": s.phase == ROUND_END,
        }
        path = self.location(tree is not None, info["id"])
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".part")
        data = {
            "state": serialize(s),
            "bridgeBeforePlacement": s.bridgeBeforePlacement,
            "setup": {"seed": request["setup"]["seed"], "hand": s.hand},
            "simplifyCourtierActions": s.simplify,
            "collapseEquivalentCourtierChoices": s.collapse,
        }
        if tree:
            settings = request["settings"]
            check(
                tree.root.stats.n > 0 and goals(settings) == tree.goals, "请先完成一次当前策略的搜索采样。"
            )
            check(settings["samples"] >= 1, "每个动作至少模拟一次。")
            settings["options"] = options(settings.get("options"))
            tree.walk(request.get("path"))
            info["samples"] = tree.root.stats.n
            data.update(checkpoint=checkpoint(tree), settings=settings, path=request.get("path") or [])
            temp.mkdir()
            with gzip.open(temp / "tree.json.gz", "wt", encoding="utf8", compresslevel=2) as f:
                json.dump(data, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            (temp / "info.json").write_text(
                json.dumps({"version": "python-1", "info": info}), encoding="utf8"
            )
        else:
            data.update(info=info, version=1)
            temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        temp.replace(path)
        return info

    def load(self, id, search):
        try:
            path = self.location(search, id)
            if search:
                with gzip.open(path / "tree.json.gz", "rt", encoding="utf-8-sig") as f:
                    data = json.load(f)
            else:
                data = json.loads(path.read_text(encoding="utf-8-sig"))
            s = deserialize(data)
            return s, data, restore(s, data) if search else None
        except (KeyError, ValueError, TypeError, IndexError, OSError, EOFError, StopIteration) as exc:
            raise ValueError("无法载入存档。请检查文件是否完整且与双人规则兼容。") from exc
