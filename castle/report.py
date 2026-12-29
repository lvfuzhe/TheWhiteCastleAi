"""Serialize the visible part of a search for the existing browser client."""

from . import editor
from .search import reduced
from .state import ROUND_END, scores
from .tree import Stats


def settlement(tree, node):
    s = node.state
    if s.phase != ROUND_END:
        return None
    start = node.start or s
    before, after = scores(start), scores(s)
    own, opp = tree.own, 1 - tree.own
    advances = [
        sum(b > a for a, b in zip(p.courtiers, q.courtiers)) for p, q in zip(start.players, s.players)
    ]
    return {
        "round": s.round,
        "complete": s.roll,
        "fromRoot": start is tree.root.state,
        "beforeMargin": before[own]["total"] - before[opp]["total"],
        "own": after[own]["total"],
        "opponent": after[opp]["total"],
        "ownCourtiers": advances[own],
        "opponentCourtiers": advances[opp],
    }


def reply(tree, node, opts, first=None):
    if first and first.closed:
        return None
    current = first.target if first else node
    v = current and current.value
    exact = bool(current and current.exact)
    moves, path = [], []
    sampled = stops = False
    roll_weight = None
    opponent = coverage = None
    reviewed = False
    samples = first.visits if first else node.stats.n
    if first and current and not node.state.roll:
        moves.append(first.label)
        path.append(first.link)
    while current:
        if current.state.roll:
            stops = True
            total = current.direct.n + sum(e.natural for e in current.edges.values())
            roll_weight = current.direct.n / total if total else None
            break
        if current.kind == "chance":
            if current.exact:
                break
            sampled = True
        elif current.kind == "decision" and current.state.active != tree.own:
            edges = tree.allowed(current)
            if len(edges) > 1 and not coverage:
                target = opts["replyReviewSamples"]
                coverage = {
                    "covered": sum(e.visits >= target for e in edges),
                    "total": len(edges),
                    "target": target,
                    "conditional": sampled or node.kind == "chance",
                }
                reviewed = sum(e.visits > 0 for e in edges) > 1
            if not opponent and current.best:
                opponent = current.best.label
        edge = current.best
        if not edge:
            break
        path.append(edge.link)
        moves.append(edge.label)
        current = edge.target
    grade = None
    pending = not exact and (not v or samples < max(opts["minimumSamples"], 16))
    if exact:
        grade = "Exact"
    elif v and node.kind == "decision" and tree.hierarchy(node, opts):
        grade = "New" if samples < 16 else "Preliminary"
        chosen = first or node.best
        if reviewed and chosen and chosen.visits >= max(64, opts["minimumSamples"]):
            grade = "Trusted"
            if chosen is node.best and node.stats.n - node.streak >= 256 and chosen.reviews >= 2:
                grade = "Stable"
        pending = grade in ("New", "Preliminary")
    return {
        "winRate": v and v.win,
        "margin": v and v.margin,
        "pending": pending,
        "path": path,
        "moves": moves,
        "opponentMove": opponent,
        "sampledOutcome": sampled,
        "coverage": None if exact else coverage,
        "stopsAtRoundRoll": stops,
        "unexpandedRollWeight": roll_weight,
        "effectiveSamples": None if exact else samples,
        "refillMarginMin": v and v.low,
        "refillMarginMax": v and v.high,
        "exact": exact,
        "confidence": grade,
    }


def visible(node, selected=None):
    edges = list(node.edges.values())
    if node.state.roll:
        return sorted(edges, key=lambda e: (e is selected, e.manual, e.natural), reverse=True)[:50]
    return edges


def column(tree, node, path, selected=None):
    allowed = set(tree.allowed(node))
    return {
        "path": path,
        "seat": node.state.active,
        "kind": node.kind,
        "hand": node.state.hand,
        "roundRoll": node.state.roll,
        "actions": [
            {
                "link": e.link,
                "id": e.id,
                "label": e.label,
                "asset": e.move.asset,
                "visits": e.visits,
                "naturalVisits": e.natural,
                "closed": e.closed,
                "filteredOut": not e.closed and e not in allowed,
            }
            for e in visible(node, selected)
        ],
    }


def describe(tree, node, trail, opts, revision, pending=False):
    path = [e.link for _, e in trail]
    view = column(tree, node, path)
    allowed = tree.allowed(node)
    s = node.state
    filt = tree.filters.get(node.scope) if s.placement else None
    for a in view["actions"]:
        e = node.edges[a["link"]]
        a.update(
            networkWin=e.target.prediction.win if e.target and e.target.prediction else None,
            result=(e.target.stats if e.target else Stats()).result(e.id),
            reply=reply(tree, node, opts, e),
            reducedExploration=bool(
                not tree.puct
                and e in allowed
                and node.kind == "decision"
                and tree.goals[int(s.active != tree.own)] == "win-rate"
                and reduced(node, e, opts["minimumSamples"], tree.own)
            ),
            leadsToRoundRoll=bool(e.target and e.target.state.roll),
        )
    recommendation = None
    if node.best and node.kind == "decision":
        ranked = tree.ranking(node)
        trust = {
            a["id"]
            for a in view["actions"]
            if (a["reply"] or {}).get("confidence") in ("Exact", "Trusted", "Stable")
        }
        trusted = next((e.id for e in ranked if e.id in trust), None)
        packages = [e.id for e in ranked[:3]] if s.placement and tree.hierarchy(node, opts) else []
        recommendation = {
            "leader": node.best.id,
            "order": [node.best.id, *(edge.id for edge in ranked if edge is not node.best)],
            "trusted": trusted,
            "packages": (packages + [None] * 3)[:3],
        }
    exact = (
        {
            "winRate": node.value.win,
            "margin": node.value.margin,
            "action": node.best.label if node.best else None,
        }
        if node.exact
        else None
    )
    view.update(
        rolloutMode=tree.rollout_mode,
        terminalStats={
            "total": node.stats.n,
            "natural": node.stats.tree_terminals,
            "rollouts": node.stats.n - node.stats.tree_terminals,
            "meanDepth": node.stats.depth_sum / node.stats.n if node.stats.n else 0,
            "maxDepth": node.stats.max_depth,
            "perSecond": getattr(tree, "terminals_per_second", None),
        }
        if tree.rollout_mode
        else None,
        puct=tree.puct,
        marginWeight=tree.margin_weight,
        inferenceDevice=getattr(tree.policy, "device", None),
        inferenceWarning=getattr(tree.policy, "device_warning", None),
        inferencesPerSecond=getattr(tree, "inferences_per_second", None),
        modelInfo=getattr(tree.policy, "info", None),
        parentPath=path[:-1],
        breadcrumbs=[e.label for _, e in trail],
        rootSamples=tree.root.stats.n,
        ownSeat=tree.own,
        samples=node.stats.n,
        outgoingVisits=sum(e.visits for e in allowed),
        naturalVisits=sum(e.natural for e in node.edges.values()),
        result=node.stats.result("node"),
        reply=reply(tree, node, opts),
        exact=exact,
        roundRollOutcomes=len(node.edges) if s.roll else None,
        pathClosed=any(e.closed for _, e in trail),
        pathFiltered=any(not e.closed and e not in tree.allowed(p) for p, e in trail),
        position=editor.view(s, revision),
        placementFilter=[e.id for e in node.edges.values() if e.key in filt] if filt else None,
        canFilterPlacements=s.placement,
        ancestors=[column(tree, p, path[:i], e) for i, (p, e) in enumerate(trail)],
        settlement=settlement(tree, node),
        proofPending=pending,
        recommendations=recommendation,
        borrowedTurns=tree.borrowed,
        verifiedTurns=tree.verified,
        restoredTrials=tree.restored,
    )
    return view
