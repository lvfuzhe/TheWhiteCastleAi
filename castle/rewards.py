"""Reward accounting and automatic settlement between player decisions."""

from .catalog import (
    ANY,
    CARDS,
    COIN,
    CROSSING,
    FAVORS,
    GARDENS,
    INFLUENCE,
    IRON,
    LIMIT,
    RESOURCES,
    SEAL,
    WELL,
    YARDS,
    Effect,
)
from .state import ROUND_END

DOMAIN = ("domain", "tile-color")


def exchange_cost(units):
    return sum(units[:3]) * 2 + units[3]


def payment(s, *costs):
    needed = [0] * 5
    for r, n in costs:
        needed[r] += n
    missing = tuple(max(0, needed[i] - s.current.resources[i]) for i in range(4))
    if needed[SEAL] + exchange_cost(missing) <= s.current.resources[SEAL]:
        return missing
    return None


def final_exchange(p):
    f, i, b, money, seals = p.resources[:5]
    gains = [0] * 4
    if seals >= 2:
        near = [j for j, n in enumerate((f, i, b)) if n in (2, 6)]
        far = [j for j, n in enumerate((f, i, b)) if n in (1, 5)]
        old = (money + seals) // 5
        if len(near) >= 2 and seals >= 4 and 2 + (money + seals - 4) // 5 > old:
            gains[near[0]] = gains[near[1]] = 1
        elif near and 1 + (money + seals - 2) // 5 > old:
            gains[near[0]] = 1
        elif far and seals >= 4 and 1 + (money + seals - 4) // 5 > old:
            gains[far[0]] = 2
    return tuple(gains)


def gain(s, resource, n):
    p = s.current
    p.resources[resource] = min(LIMIT[resource], p.resources[resource] + n)
    if resource == INFLUENCE and n > 0:
        s.stamp += 1
        p.influenceStamp = s.stamp


def exchange(s, units):
    gain(s, SEAL, -exchange_cost(units))
    for i, n in enumerate(units):
        if n:
            gain(s, i, n)


def gains_label(units):
    return " · ".join(f"{RESOURCES[i]} +{n}" for i, n in enumerate(units) if n)


def domain(p, color):
    deployed = 5 - (p.courtiers, p.gardeners, p.warriors)[color].count(-1)
    resource = Effect("gain", 1, color)
    coins, lantern, seal = Effect("gain", 2, COIN), Effect("lantern"), Effect("gain", 1, SEAL)
    third = (coins, lantern, seal)[color]
    fifth = (seal, coins, lantern)[color]
    group = (resource, resource, resource, third, resource, fifth)[: deployed + 1]
    card = CARDS[p.actionCard]
    if len(card.rows) == 3:
        row = color
    elif len(card.rows) == 2:
        row = int(color >= (1 if card.id <= 208 else 2))
    else:
        row = 0
    return Effect("sequence", children=(Effect("all", children=group), card.rows[row]))


def expanded(s, e):
    if e.kind == "all":
        for child in e.children:
            yield from expanded(s, child)
    elif e.kind == "lantern":
        yield from s.current.lantern
    elif e.kind == "well":
        yield Effect("gain", 1, SEAL)
        for i in s.well:
            yield Effect("gain", 1, WELL[i])
    elif e.kind == "garden-repeat":
        yield from expanded(s, GARDENS[s.gardens[e.arg]])
    else:
        yield e


def fits(s, effects, *, flexible=False, iron=0, seals=0, uncapped=False):
    amounts = [0] * 8
    amounts[IRON], amounts[SEAL] = iron, seals
    for e in effects:
        for reward in expanded(s, e):
            if reward.kind != "gain" or (reward.arg == ANY and not flexible):
                return False
            if uncapped and reward.arg not in (3, 5):
                return False
            amounts[reward.arg] += reward.amount
    r = s.current.resources
    if any(n + amounts[i] > LIMIT[i] for i, n in enumerate(r)):
        return False
    if any(r[6] <= h < r[6] + amounts[6] for h in CROSSING):
        return False
    return sum(7 - r[i] - amounts[i] for i in range(3)) >= amounts[ANY]


def allocation_room(s, amount):
    def count(e, totals):
        for x in expanded(s, e):
            if x.kind == "gain":
                totals[x.arg] += x.amount
            elif x.kind == "yard-reward":
                if not count(YARDS[s.yards[x.arg]], totals):
                    return False
            elif x.kind == "claim-favor":
                if not count(FAVORS[s.daimyo][x.amount], totals):
                    return False
            elif x.kind not in (
                "sequence",
                "order",
                "card-actions",
                "card-row",
                "round-gardens",
            ) or not all(count(c, totals) for c in x.children):
                return False
        return True

    room = [7 - n for n in s.current.resources[:3]]
    totals = [0] * 8
    totals[ANY] = amount
    for t in s.tasks[1:]:
        pending = totals[:]
        if not count(t, pending):
            break
        totals = pending
    free = [x - totals[i] for i, x in enumerate(room)]
    return free if min(free) >= 0 and sum(free) >= totals[ANY] else room


def settle(s, effects):
    pending = []
    totals = [0] * 8
    for child in effects:
        for e in expanded(s, child):
            if e.kind != "gain":
                pending.append(e)
            elif e.arg in (SEAL, INFLUENCE, ANY):
                totals[e.arg] += e.amount
            else:
                gain(s, e.arg, e.amount)
    if totals[ANY]:
        pending.append(Effect("gain", totals[ANY], ANY))
    if len(pending) > 1:
        pending = [Effect("order", children=tuple(pending))]
    if totals[SEAL]:
        if s.current.resources[SEAL] + totals[SEAL] > 5:
            pending.insert(0, Effect("gain", totals[SEAL], SEAL))
        else:
            gain(s, SEAL, totals[SEAL])
    if totals[INFLUENCE]:
        pending.insert(0, Effect("influence", totals[INFLUENCE]))
    s.tasks[:0] = pending


def next_gardener(s):
    s.domainBonusMask = 0
    s.placed = True
    s.active = s.roundGardeners[0] // 5
    pending = tuple(
        Effect("garden-repeat", 1, s.current.gardeners[j % 5])
        for j in s.roundGardeners
        if j // 5 == s.active
    )
    s.roundGardeners = [j for j in s.roundGardeners if j // 5 != s.active]
    s.tasks.insert(0, Effect("round-gardens", children=pending))


def begin_gardens(s):
    s.phase = ROUND_END
    colors = {d.color for d in s.bridge}
    s.roundGardeners = [
        5 * i + j
        for i in s.order
        for j, g in enumerate(s.players[i].gardeners)
        if g >= 0 and g // 2 in colors
    ]
    if s.roundGardeners:
        next_gardener(s)


def pump(s, simplified=True):
    """Leave chance events unresolved so search never reads a hidden die or card."""
    for _ in range(512):
        if not s.tasks:
            if s.phase == ROUND_END and not s.placed and s.roundGardeners:
                next_gardener(s)
            return
        t = s.tasks[0]
        k, n, a, children = t
        if k == "gain":
            if a == ANY or (a == SEAL and s.current.resources[SEAL] + n > 5):
                return
            if a == INFLUENCE:
                s.tasks[0] = Effect("influence", n)
                continue
            gain(s, a, n)
        elif k == "influence":
            h = s.current.resources[INFLUENCE]
            if h < 20 and n > 0:
                if h in CROSSING:
                    return
                gain(s, INFLUENCE, 1)
                if n > 1:
                    s.tasks[0] = Effect("influence", n - 1)
                    continue
        elif k == "card-actions" and simplified and len(children) == 2:
            pair = [row.children[0] for row in children]
            if not fits(s, pair, flexible=True):
                return
            s.tasks.pop(0)
            settle(s, pair)
            continue
        elif k in ("all", "lantern", "well", "order"):
            if k == "order" and not any(
                e.kind in ("all", "lantern", "well", "garden-repeat") or e.kind == "gain" and e.arg != ANY
                for e in children
            ):
                return
            s.tasks.pop(0)
            settle(s, children if k in ("all", "order") else [t])
            continue
        elif k == "sequence":
            s.tasks[:1] = children
            continue
        elif k == "claim-favor":
            s.favors[n] = 5 * s.active + a
            s.tasks[0] = FAVORS[s.daimyo][n]
            continue
        elif k == "garden-repeat":
            s.tasks[0] = GARDENS[s.gardens[a]]
            continue
        elif k != "round-gardens" or children:
            return
        s.tasks.pop(0)
    raise ValueError("行动链超出安全上限")
