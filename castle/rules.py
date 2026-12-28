"""Rules shared by replay, search and training. Only generated actions may be stepped."""

from .actions import Action, actions
from .catalog import (
    CARDS,
    COIN,
    COSTS,
    CROSSING,
    FAVORS,
    FOOD,
    GARDEN_COST,
    GARDENS,
    INFLUENCE,
    IRON,
    PEARL,
    SEAL,
    STARTING,
    TILE_START,
    YARD_COST,
    YARDS,
    Effect,
)
from .rewards import begin_gardens, domain, exchange, final_exchange, gain, pump
from .state import DRAFT, FINISHED, PLAYING, ROUND_END, check, floor, new_game


def resolve(s, result=None, simple=True):
    check(s.chance, "当前没有随机事件。")
    if s.roll:
        s.round += 1
        s.turn = s.domainBonusMask = 0
        s.active = s.order[0]
        s.phase = PLAYING
        s.reveal(result)
    else:
        room = s.tasks.pop(0).arg
        deck = s.deck(room)
        s.rooms[room] = deck.pop(0 if result is None else deck.index(result))
    pump(s, simple)


def random_result(s, rng):
    if s.roll:
        return tuple(n for _ in range(3) for n in sorted(rng.randint(1, 6) for _ in range(3)))
    return rng.choice(sorted(s.deck(s.tasks[0].arg)))


def confirm(s):
    if s.phase == DRAFT:
        s.draftIndex += 1
        s.active = s.order[0]
        if s.draftIndex == 2:
            s.phase = PLAYING
    elif s.phase == PLAYING:
        if s.hand >= 17:
            exchange(s, final_exchange(s.current))
        s.turn += 1
        s.domainBonusMask = 0
        s.bridgeBeforePlacement = None
        if s.turn < 6:
            s.active = s.order[s.turn % 2]
        else:
            s.order = s.influence_order()
            if s.round == 3:
                s.phase = FINISHED
                s.active = s.order[0]
            else:
                s.placed = False
                begin_gardens(s)
                return
    s.placed = False


def place(s, move, die_id, space):
    die = next(d for d in s.bridge if d.id == die_id)
    gain(s, COIN, die.value - COSTS[space])
    s.place(die, space)
    s.bridgeBeforePlacement = [d.id for d in s.bridge] + [die_id]
    s.placed = True
    if move.endpoint % 2 == 0:
        s.tasks.append(Effect("lantern"))
    if space < 5:
        card = CARDS[s.rooms[space]]
        rows = tuple(
            Effect("card-row", j, card.id, (e,))
            for j, e in enumerate(card.rows)
            if s.roomColors[TILE_START[space] + j] == die.color
        )
        s.tasks.append(Effect("card-actions", card.id, space, rows))
    elif space < 7:
        s.tasks.append(Effect("principal-choice", space - 5))
    elif space == 7:
        s.tasks.append(Effect("well"))
    else:
        s.tasks.append(domain(s.current, die.color))


def task_step(s, cmd, args, simple):
    p = s.current
    t = s.tasks.pop(0)
    i = int(args[0]) if args and args[0].isdigit() else 0

    def push(e):
        s.tasks.insert(0, e)

    def take(index):
        remaining = t.children[:index] + t.children[index + 1 :]
        if remaining:
            push(t._replace(children=remaining))
        return t.children[index]

    def activate(e):
        if e.kind == "pay":
            gain(s, e.arg, -e.amount)
            push(e.children[0])
        else:
            push(e)

    def continue_courtier(step, gate=False):
        done = (t.arg | step) & 3
        if t.kind == "courtier" and done != 3:
            push(Effect("courtier", 1, done | (4 if gate else 0)))

    if cmd == "skip":
        if args:
            continue_courtier(2)
    elif cmd == "stop":
        return
    elif cmd == "card-row":
        row = take(next(j for j, e in enumerate(t.children) if e.amount == i))
        activate(row.children[0])
    elif cmd == "resource":
        gain(s, i, 1)
        if t.amount > 1:
            push(t._replace(amount=t.amount - 1))
    elif cmd == "resources":
        for j, n in enumerate(args):
            gain(s, j, int(n))
    elif cmd in ("trade-claim", "claim-seals"):
        gain(s, SEAL, t.amount)
    elif cmd in ("effect", "pay-effect", "skip-effect"):
        chosen = take(i)
        if cmd == "effect":
            push(chosen)
        elif cmd == "pay-effect":
            activate(GARDENS[s.gardens[chosen.arg]] if t.kind == "round-gardens" else chosen)
    elif cmd == "round-garden":
        push(take(next(j for j, e in enumerate(t.children) if e.arg == i)))
    elif cmd == "reveal-room":
        push(Effect("refill-room", 1, t.arg))
    elif cmd == "pay":
        activate(t)
    elif cmd == "cross":
        gain(s, SEAL, -CROSSING[p.resources[INFLUENCE]])
        gain(s, INFLUENCE, 1)
        if t.amount > 1:
            push(t._replace(amount=t.amount - 1))
    elif cmd == "garden":
        card = s.gardens[i]
        gain(s, FOOD, -GARDEN_COST[card])
        p.gardeners[p.gardeners.index(-1)] = i
        push(GARDENS[card])
    elif cmd == "yard":
        if t.kind == "warrior":
            gain(s, IRON, -YARD_COST[i])
            p.warriors[p.warriors.index(-1)] = min(2, i)
            if i >= 2:
                push(Effect("yard-reward", 1, 5 - i))
        push(YARDS[s.yards[i]])
    elif cmd == "audience":
        gate = simple and s.simplify and not t.arg and 0 not in p.courtiers
        gain(s, COIN, -2)
        p.courtiers[p.courtiers.index(-1)] = 0
        continue_courtier(1, gate)
    elif cmd == "climb":
        room = int(args[1])
        gain(s, PEARL, -2 if floor(room) - floor(p.courtiers[i]) == 1 else -5)
        p.courtiers[i] = room
        continue_courtier(2)
        if room == 6:
            s.daimyoArrivals.append(5 * s.active + i)
            if len(args) == 3:
                push(Effect("claim-favor", int(args[2]), i))
            push(Effect("lantern"))
        else:
            card = s.rooms[room - 1]
            if s.deck(room - 1):
                p.lanternCards.append(p.actionCard)
                p.actionCard = card
                s.rooms[room - 1] = card = 0
                push(Effect("refill-room", 1, room - 1))
            push(Effect("light", 1, card))
    elif cmd == "domain":
        s.domainBonusMask |= 1 << i
        push(domain(p, i))
    elif cmd == "light":
        push(CARDS[t.arg or p.actionCard].rows[i])
    elif cmd == "favor":
        s.favors[i] = next(j for j in reversed(s.top) if j // 5 == s.active and j not in s.favors)
        push(FAVORS[s.daimyo][i])
    elif cmd in ("tile", "effect-tile"):
        source = take(i) if cmd == "effect-tile" else t
        if source.kind == "pay":
            gain(s, source.arg, -source.amount)
        room, row = map(int, args[-2:])
        activate(CARDS[s.rooms[room]].rows[row])
    elif cmd == "principal":
        push(Effect(args[0]))
    else:
        raise ValueError("非法行动")


def step(s, move: Action, simple=True):
    cmd, *args = move.id.split(":")
    if any(move.units):
        exchange(s, move.units)
    if cmd == "draft":
        i = int(args[0])
        p = s.current
        p.startingResource = s.draftResources[i]
        p.actionCard = s.draftActions[i]
        s.draftResources[i] = 0
        s.placed = True
        s.tasks.append(STARTING[p.startingResource])
    elif cmd == "place":
        place(s, move, *map(int, args))
    elif cmd == "confirm":
        confirm(s)
    else:
        task_step(s, cmd, args, simple)
    pump(s, simple)


class SampleRandom:
    """Seeded System.Random sequence used by the original example generator."""

    def __init__(self, seed):
        self.a = a = [0] * 56
        m = 2147483647
        a[55] = prev = 161803398 - min(abs(seed), m)
        curr = 1
        for i in range(1, 55):
            a[21 * i % 55] = curr
            prev, curr = curr, (prev - curr) % m
        for _ in range(4):
            for i in range(1, 56):
                a[i] = (a[i] - a[1 + (i + 30) % 55]) % m
        self.i = 0

    def index(self, n):
        self.i = i = self.i % 55 + 1
        value = self.a[i] = (self.a[i] - self.a[1 + (i + 20) % 55]) % 2147483647
        return int(value * (1 / 2147483647) * n)


def generate(seed, hand):
    check(type(seed) is int and -(2**31) <= seed < 2**31, "无效的种子。")
    check(type(hand) is int and 0 <= hand <= 18, "请选择开局选牌或第 1–18 手。")
    s = new_game(seed)
    rng = SampleRandom(seed)
    # Original random examples used explicit, unmerged choices and excluded free trades.
    while s.hand < hand or hand and s.phase == ROUND_END:
        if s.chance:
            resolve(s, simple=False)
        else:
            moves = actions(s, simple=False)
            move = moves[rng.index(len(moves))]
            s.last = move.label
            step(s, move, simple=False)
    return s
