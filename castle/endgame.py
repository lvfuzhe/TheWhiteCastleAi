"""Batched exact solver for the final two moves.

Only materialize the visible actions and their principal lines. Last-hand
subtrees share results after the die has been placed, since the unplayed
bridge can no longer affect either player's rewards.
"""

from .actions import actions
from .rules import confirm, resolve, step
from .state import FINISHED


def key(s):
    players = tuple(
        (
            tuple(q.resources),
            tuple(q.courtiers),
            tuple(q.gardeners),
            tuple(q.warriors),
            q.actionCard,
            tuple(q.lanternCards),
        )
        for q in s.players
    )
    board = () if s.hand == 18 and s.placed else (tuple(s.dice), s.rightBridgeMask)
    return (
        s.turn,
        s.placed,
        s.domainBonusMask,
        s.active,
        tuple(s.order),
        tuple(s.rooms),
        tuple(s.favors),
        tuple(s.tasks),
        players,
        tuple(s.influence_order()),
        board,
    )


def evaluate(tree, s):
    """Return an exact value and move IDs up to the next unrevealed card."""
    if s.phase == FINISHED:
        return tree.terminal(s), ()
    if s.hand == 18 and s.placed and not s.tasks:
        final = s.clone()
        confirm(final)
        return tree.terminal(final), ("confirm",)
    signature = key(s)
    hit = tree.cache.get(signature)
    if hit:
        return hit
    yield
    if s.chance:
        room = s.tasks[0].arg
        values = []
        pool = s.deck(room)
        # A final refill followed solely by confirmation or an audience
        # cannot change either player's terminal score.
        if (
            s.hand == 18
            and s.placed
            and all(t.kind == "audience" or t.kind == "courtier" and t.arg & 2 for t in s.tasks[1:])
        ):
            pool = pool[:1]
        for card in pool:
            child = s.clone()
            resolve(child, card)
            v, _ = yield from evaluate(tree, child)
            values.append(v)
        result = tree.refill_value(values), ()
    else:
        moves = actions(s, collapse_cards=True)
        if s.placement:
            moves = tree.filtered_moves(s, moves)
        best = None
        for m in moves:
            child = s.clone()
            step(child, m)
            value, line = yield from evaluate(tree, child)
            score = (value.win, value.margin) if s.active == tree.own else (-value.win, -value.margin)
            if best is None or score > best:
                best = score
                result = value, (m.id,) + line
    if len(tree.cache) >= 40000:
        tree.cache.clear()
    tree.cache[signature] = result
    return result


def install(tree, node, value, line):
    """Keep the exact reply navigable, even when forced actions are folded."""
    while node.kind != "terminal":
        node.value = value
        node.exact = node.certificate = True
        if node.kind == "chance":
            node.best = None
            break
        edge = next(e for e in node.edges.values() if e.id == line[0])
        node.best = edge
        node = tree.follow(node, edge)
        line = line[1 + edge.folded :]


def prove(tree, node):
    if node.kind == "terminal":
        return
    if node.kind == "chance":
        for card in sorted(node.state.deck(node.state.tasks[0].arg)):
            tree.chance(node, card)
    for edge in tree.allowed(node):
        yield
        child = tree.follow(node, edge)
        if child.exact:
            continue
        if child.restricted or child.legacy:
            yield from prove(tree, child)
        else:
            value, line = yield from evaluate(tree, child.state)
            install(tree, child, value, line)
        tree.backup(node)
    node.certificate = False
    tree.backup(node)
