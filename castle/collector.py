"""Select public decisions and keep forced analysis out of policy targets."""

import heapq
import uuid
from itertools import count

from .dataset import EXACT, MIN_VISITS, PENDING, POLICY, action_key, public_state

GOALS = ("win-rate", "win-rate")


def record(tree, node, visits):
    row = {
        "state": public_state(node.state),
        "kind": PENDING,
        "source": "",
        "epoch": None,
        "counts": {},
        "value": None,
    }
    if (
        tree.modified
        or tree.legacy
        or tree.filters
        or node.restricted
        or tree.goals != GOALS
        or any(e.closed for e in node.edges.values())
    ):
        return row
    if node.exact and node.best:
        v = node.value
        value = (
            [v.win, v.own, v.opponent] if tree.own == node.state.active else [1 - v.win, v.opponent, v.own]
        )
        row.update(
            kind=EXACT,
            value=value,
            counts={action_key(e.move): int(e is node.best) for e in node.edges.values()},
        )
    elif tree.puct and not node.biased and visits >= MIN_VISITS:
        if tree.sample_source is None:
            tree.sample_source = uuid.uuid4().hex
        row.update(
            kind=POLICY,
            source=tree.sample_source,
            epoch=(getattr(tree.policy, "info", None) or {}).get("epoch"),
            counts={action_key(e.move): e.visits for e in node.edges.values()},
        )
    return row


def collect(tree, focus, limit=24):
    """Bound each capture. Only the focus may enter the reanalysis queue with a small budget."""
    serial = count()
    queue = [(0, next(serial), focus)]
    while queue and limit:
        _, _, node = heapq.heappop(queue)
        edges = node.edges.values()
        if node.kind == "decision" and len(node.edges) > 1:
            visits = sum(e.visits for e in edges)
            if node is focus or node.exact or visits >= MIN_VISITS:
                yield record(tree, node, visits)
                limit -= 1
        for edge in edges:
            child = edge.target
            if child and child.kind != "terminal" and (child.exact or child.stats.n >= MIN_VISITS):
                heapq.heappush(queue, (-child.stats.n, next(serial), child))
