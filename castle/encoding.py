"""Public observation, from the acting seat. Never expose a shuffle, RNG state or future roll."""

from .catalog import CARDS
from .policy import COMMANDS, FEATURES, features
from .state import new_game, scores

CARD_IDS = tuple(sorted(CARDS))
COMMAND_TYPES = COMMANDS + (
    "claim-seals",
    "effect",
    "pay-effect",
    "skip-effect",
    "effect-tile",
    "round-garden",
    "reveal-room",
    "favor",
    "confirm",
)
TASK_TYPES = (
    "gain",
    "pay",
    "influence",
    "card-actions",
    "card-row",
    "all",
    "order",
    "sequence",
    "courtier",
    "audience",
    "climb",
    "gardener",
    "warrior",
    "principal-choice",
    "light",
    "domain",
    "tile-color",
    "tile-any",
    "tile-light",
    "tile-red",
    "tile-black",
    "tile-white",
    "claim-favor",
    "favor",
    "round-gardens",
    "garden-repeat",
    "yard-reward",
    "lantern",
    "well",
    "refill-room",
    "reveal-room",
)


def hot(value, size):
    row = [0] * size
    row[value] = 1
    return row


def board(s):
    seat = s.active

    def piece(i):
        # Zero means empty. The next five codes always belong to the player to move.
        return 0 if i < 0 else (1 + i % 5 + 5 * (i // 5 != seat)) / 10

    x = [
        *hot(s.phase, 4),
        *hot(s.round - 1, 3),
        s.turn / 6,
        s.placed,
        s.draftIndex / 2,
        s.order[0] == seat,
        s.influence_order()[0] == seat,
        s.current.influenceStamp > s.players[1 - seat].influenceStamp,
        s.simplify,
        s.collapse,
    ]
    for mask in (s.domainBonusMask, s.rightBridgeMask):
        x.extend((mask >> i) & 1 for i in range(3))
    totals = scores(s)
    for side in (seat, 1 - seat):
        p = s.players[side]
        x.extend(v / scale for v, scale in zip(p.resources, (7, 7, 7, 15, 5, 40, 20)))
        x.append(totals[side]["total"] / 100)
        for positions, size in ((p.courtiers, 8), (p.gardeners, 7), (p.warriors, 4)):
            for loc in positions:
                x.extend(hot(loc + 1, size))
        x.extend(hot(p.startingResource, 10))
        x.extend(p.actionCard == c for c in CARD_IDS)
        x.extend(p.lanternCards.count(c) for c in CARD_IDS)
    for card in s.rooms:
        x.extend(card == c for c in CARD_IDS)
    for deck in (s.stewardDeck, s.diplomatDeck):
        x.extend(c in deck for c in CARD_IDS)
    for items, size in (
        (s.roomColors, 3),
        (s.gardens, 11),
        (s.yards, 16),
        (s.well, 5),
        (s.draftResources, 10),
        ([s.daimyo], 10),
    ):
        for item in items:
            x.extend(hot(item, size))
    for card in s.draftActions:
        x.extend(card == c for c in (301, 302, 303))
    x.extend(map(piece, s.favors))
    for queue in (s.top, s.roundGardeners):
        x.extend(map(piece, queue))
        x.extend([0] * (10 - len(queue)))
    for die in sorted(s.dice, key=lambda d: d.id):
        space = die.space
        if space >= 8:
            space = 8 + 3 * ((space - 8) // 3 != seat) + (space - 8) % 3
        x.extend(hot(die.color, 3) + hot(die.value - 1, 6) + hot(space + 1, 15))
    return x


def tasks(s):
    """Preorder with child counts preserves the entire pending effect forest, including order."""

    def visit(e):
        yield [
            *hot(TASK_TYPES.index(e.kind), len(TASK_TYPES)),
            e.amount / 10,
            e.arg / 10,
            len(e.children) / 5,
            *(e.amount == c for c in CARD_IDS),
            *(e.arg == c for c in CARD_IDS),
        ]
        for child in e.children:
            yield from visit(child)

    return [row for task in s.tasks for row in visit(task)] or [[0] * TASK_SIZE]


def candidates(s, moves):
    # Reuse the public after-state deltas and a tempered heuristic prior for cold starts.
    rows, priors = features(s, moves)
    for move, row, prior in zip(moves, rows, priors):
        cmd, *args = move.id.split(":")
        if cmd == "place":
            die = next(d for d in s.dice if d.id == int(args[0]))
            # Never learn absolute die IDs or seat numbers.
            args = [die.value, move.endpoint, min(8, int(args[1]))]
        elif cmd in ("principal", "skip") and args:
            args = [("courtier", "gardener", "warrior", "climb").index(args[0])]
        row.extend(hot(COMMAND_TYPES.index(cmd), len(COMMAND_TYPES)))
        row.extend(move.units)
        row.extend((int(a) + 1) / 10 for a in args)
        row.extend([0] * (4 - len(args)))
        row.append(max(-4, min(4, prior * 0.5)))
    return rows


BOARD_SIZE = len(board(new_game(1)))
TASK_SIZE = len(TASK_TYPES) + 3 + 2 * len(CARD_IDS)
ACTION_SIZE = len(FEATURES) + len(COMMAND_TYPES) + 9
