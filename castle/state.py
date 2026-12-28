"""Mutable duel state. Card effects and dice are immutable across search forks."""

from dataclasses import dataclass, field
from typing import NamedTuple

from .catalog import (
    CARDS,
    DIPLOMATS,
    GARDEN_POINTS,
    INFLUENCE,
    LANTERN,
    SPACES,
    STEWARDS,
)

DRAFT, PLAYING, ROUND_END, FINISHED = range(4)
PHASES = ("Draft", "Playing", "RoundEnd", "Finished")


def check(condition, message):
    if not condition:
        raise ValueError(message)


class Die(NamedTuple):
    id: int
    color: int
    value: int
    space: int = -1


@dataclass(slots=True)
class Player:
    name: str
    influenceStamp: int = 0
    resources: list = field(default_factory=lambda: [0] * 7)
    courtiers: list = field(default_factory=lambda: [-1] * 5)
    gardeners: list = field(default_factory=lambda: [-1] * 5)
    warriors: list = field(default_factory=lambda: [-1] * 5)
    actionCard: int = 0
    startingResource: int = 0
    lanternCards: list = field(default_factory=list)

    def clone(self):
        return Player(
            self.name,
            self.influenceStamp,
            self.resources[:],
            self.courtiers[:],
            self.gardeners[:],
            self.warriors[:],
            self.actionCard,
            self.startingResource,
            self.lanternCards[:],
        )

    @property
    def lantern(self):
        return LANTERN[self.startingResource] + tuple(CARDS[i].back for i in self.lanternCards)


@dataclass(slots=True)
class State:
    random: int
    players: list
    order: list
    rooms: list
    roomColors: list
    gardens: list
    yards: list
    well: list
    daimyo: int
    draftResources: list
    draftActions: list
    stewardDeck: list
    diplomatDeck: list
    phase: int = DRAFT
    round: int = 1
    turn: int = 0
    active: int = 0
    draftIndex: int = 0
    stamp: int = 2
    nextDie: int = 0
    domainBonusMask: int = 0
    placed: bool = False
    rightBridgeMask: int = 0
    last: str = ""
    upcomingDice: list = field(default_factory=list)
    dice: list = field(default_factory=list)
    favors: list = field(default_factory=lambda: [-1] * 3)
    daimyoArrivals: list = field(default_factory=list)
    tasks: list = field(default_factory=list)
    roundGardeners: list = field(default_factory=list)
    bridgeBeforePlacement: list | None = None
    simplify: bool = True
    collapse: bool = True

    def clone(self):
        # Public tiles and future rolls are replaced wholesale when edited.
        return State(
            self.random,
            [p.clone() for p in self.players],
            self.order[:],
            self.rooms[:],
            self.roomColors,
            self.gardens,
            self.yards,
            self.well,
            self.daimyo,
            self.draftResources[:],
            self.draftActions[:],
            self.stewardDeck[:],
            self.diplomatDeck[:],
            self.phase,
            self.round,
            self.turn,
            self.active,
            self.draftIndex,
            self.stamp,
            self.nextDie,
            self.domainBonusMask,
            self.placed,
            self.rightBridgeMask,
            self.last,
            self.upcomingDice,
            self.dice[:],
            self.favors[:],
            self.daimyoArrivals[:],
            self.tasks[:],
            self.roundGardeners[:],
            self.bridgeBeforePlacement,
            self.simplify,
            self.collapse,
        )

    @property
    def current(self):
        return self.players[self.active]

    @property
    def hand(self):
        return 0 if self.phase == DRAFT else (self.round - 1) * 6 + min(6, self.turn + 1)

    @property
    def placement(self):
        return self.phase == PLAYING and not self.placed and not self.tasks

    @property
    def bridge(self):
        return [d for d in self.dice if d.space < 0]

    @property
    def roll(self):
        return self.phase == ROUND_END and not self.placed and not self.tasks and not self.roundGardeners

    @property
    def chance(self):
        return self.tasks[0].kind == "refill-room" if self.tasks else self.roll

    @property
    def top(self):
        ids = [
            seat * 5 + i for seat, p in enumerate(self.players) for i, r in enumerate(p.courtiers) if r == 6
        ]
        return [i for i in ids if i not in self.daimyoArrivals] + [
            i for i in self.daimyoArrivals if i in ids
        ]

    def deck(self, room):
        return self.stewardDeck if room < 3 else self.diplomatDeck

    def rebuild(self):
        seen = set(self.rooms)
        for p in self.players:
            seen.update([p.actionCard, *p.lanternCards])
        for deck, pool in ((self.stewardDeck, STEWARDS), (self.diplomatDeck, DIPLOMATS)):
            deck[:] = [i for i in dict.fromkeys(deck + pool) if i not in seen and i in pool]

    def influence_order(self):
        return sorted(
            self.order,
            key=lambda i: (self.players[i].resources[INFLUENCE], self.players[i].influenceStamp),
            reverse=True,
        )

    def reveal(self, faces=None):
        if faces is None:
            faces = self.upcomingDice[:9]
        self.upcomingDice = self.upcomingDice[9:]
        self.dice = [Die(self.nextDie + i, i // 3, face) for i, face in enumerate(faces)]
        self.nextDie += 9
        self.rightBridgeMask = 0
        self.bridgeBeforePlacement = None

    def place(self, die, space):
        same = sorted((d for d in self.bridge if d.color == die.color), key=die_order)
        if len(same) == 2:
            if die == same[0]:
                self.rightBridgeMask |= 1 << die.color
            else:
                self.rightBridgeMask &= ~(1 << die.color)
        self.dice.remove(die)
        self.dice.append(die._replace(space=space))

    def space_name(self, i):
        if i < 8:
            return SPACES[i]
        return self.players[(i - 8) // 3].name + SPACES[i][4:]

    def next_int(self, n):
        x = self.random
        x ^= (x << 13) & 0xFFFFFFFF
        x ^= x >> 17
        x ^= (x << 5) & 0xFFFFFFFF
        self.random = x
        return x % n

    def shuffle(self, items):
        result = list(items)
        for i in range(len(result) - 1, 0, -1):
            j = self.next_int(i + 1)
            result[i], result[j] = result[j], result[i]
        return result

    def tiles(self):
        for _ in range(1000):
            pool = self.shuffle(range(15))
            for i, c in enumerate(self.shuffle(range(3))):
                pool.remove(next(x for x in pool if x // 5 == c))
                self.roomColors[3 * i] = c
            for slot in (9, 11, 1, 4, 7, 10, 12, 2, 5, 8):
                width = {2: 2, 5: 2, 8: 2, 10: 1, 12: 1}.get(slot)
                tile = next(
                    (
                        x
                        for x in pool
                        if not width or any(c != x // 5 for c in self.roomColors[slot - width : slot])
                    ),
                    None,
                )
                if tile is None:
                    break
                pool.remove(tile)
                self.roomColors[slot] = tile // 5
            else:
                self.well = [x % 5 for x in pool]
                return
        raise ValueError("无法生成合法骰子板块布局")


def die_order(d):
    return d.value, d.id


def new_game(seed):
    s = State(seed & 0xFFFFFFFF or 1, [], [], [], [0] * 13, [], [], [], 0, [], [], [], [])
    first = s.next_int(2)
    s.order = [first, 1 - first]
    s.active = 1 - first
    s.players = [Player(f"玩家 {i + 1}", 2 if i == first else 1) for i in range(2)]
    s.stewardDeck = s.shuffle(STEWARDS)
    s.diplomatDeck = s.shuffle(DIPLOMATS)
    for _ in range(100):
        s.rooms = [s.deck(i).pop(0) for i in range(5)]
        dark = [CARDS[i].rows[CARDS[i].dark] for i in s.rooms]
        if len({e.children[0].kind if e.kind == "pay" else e.kind for e in dark}) > 1:
            break
        s.stewardDeck = s.shuffle(s.stewardDeck + s.rooms[:3])
        s.diplomatDeck = s.shuffle(s.diplomatDeck + s.rooms[3:])
    s.gardens = [i for pair in zip(s.shuffle(range(1, 6)), s.shuffle(range(6, 11))) for i in pair][:6]
    s.yards = [x + (8 if j in (0, 3) else 0) for j, x in enumerate(s.shuffle(range(8))[:4])]
    s.tiles()
    s.daimyo = 1 + s.next_int(9)
    s.draftResources = [i for i in s.shuffle(range(1, 10)) if i != 4][:3]
    s.draftActions = s.shuffle([301, 302, 303] * 3)[:3]
    s.upcomingDice = [1 + s.next_int(6) for _ in range(27)]
    s.reveal()
    return s


def floor(room):
    return 0 if room <= 0 else 1 if room <= 3 else 2 if room <= 5 else 3


def basic(n):
    return 2 if n == 7 else int(n >= 3)


def scores(s):
    result = []
    for seat, p in enumerate(s.players):
        f, i, b, c, t, v, h = p.resources
        resources = (c + t) // 5 + basic(f) + basic(i) + basic(b)
        influence = 0 if h < 6 else 3 if h < 11 else 6 if h < 15 else h - 5
        castle = sum((1, 3, 6, 10)[floor(r)] for r in p.courtiers if r >= 0)
        garden = sum(GARDEN_POINTS[s.gardens[j]] for j in p.gardeners if j >= 0)
        warrior = sum(r > 0 for r in p.courtiers) * sum(1 + (r == 2) for r in p.warriors if r >= 0)
        result.append(
            {
                "player": seat,
                "earned": v,
                "resources": resources,
                "influence": influence,
                "castle": castle,
                "garden": garden,
                "warrior": warrior,
                "total": v + resources + influence + castle + garden + warrior,
            }
        )
    return result


def outcome(s):
    a, b = scores(s)
    x, y = a["total"], b["total"]
    return x, y, int(x > y or (x == y and s.order[0] == 0))
