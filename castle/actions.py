"""Legal action generation for the editor and the training environment."""

from collections import Counter
from functools import cache
from typing import NamedTuple

from .catalog import (
    ANY,
    CARDS,
    COIN,
    COLOR_IDS,
    COLORS,
    COSTS,
    CROSSING,
    FAVORS,
    FOOD,
    GARDEN_COST,
    GARDENS,
    IRON,
    LIMIT,
    PEARL,
    RESOURCES,
    SEAL,
    SPACES,
    TILE_START,
    YARD_COST,
    YARDS,
    describe,
    front,
)
from .rewards import (
    DOMAIN,
    allocation_room,
    domain,
    exchange_cost,
    expanded,
    final_exchange,
    fits,
    gains_label,
    payment,
)
from .state import DRAFT, FINISHED, PLAYING, die_order, floor


class Action(NamedTuple):
    id: str
    label: str
    asset: str | None = None
    units: tuple = (0, 0, 0, 0)
    endpoint: int = -1

    @property
    def placement_key(self):
        return (self.endpoint, int(self.id.split(":")[2])) if self.endpoint >= 0 else None


SKIP = Action("skip", "放弃这项行动")


def placements(s, simple):
    occupied = {d.space for d in s.dice if d.space >= 0 and d.space != 7}
    coins = s.current.resources[COIN]
    budget = coins + (s.current.resources[SEAL] if simple else 0)
    for color in range(3):
        dice = sorted((d for d in s.dice if d.space < 0 and d.color == color), key=die_order)
        if not dice:
            continue
        for d in [dice[0], dice[-1]] if len(dice) > 1 else dice:
            left = d == dice[0] and (len(dice) > 1 or not (s.rightBridgeMask & 1 << color))
            for i in (*range(8), 8 + 3 * s.active + color):
                delta = d.value - COSTS[i]
                if i in occupied or delta < -budget:
                    continue
                if i < 5:
                    start = TILE_START[i]
                    if not s.rooms[i] or color not in s.roomColors[start : start + (3 if i < 3 else 2)]:
                        continue
                label = f"{COLORS[color]} {d.value} → {s.space_name(i)}"
                if delta:
                    label += f" · 钱币 +{delta}" if delta > 0 else f" · 支付 {-delta} 钱币"
                if left:
                    label += " · 灯笼"
                extra = max(0, -delta - coins)
                if extra:
                    label += f" · 补足费用：{extra} 大名印 → 钱币 +{extra}"
                yield Action(
                    f"place:{d.id}:{i}",
                    label,
                    f"Bga/components/base/dice/{COLOR_IDS[color]}-{d.value}",
                    (0, 0, 0, extra),
                    2 * color + int(not left),
                )


def allocations(s, n, simple):
    room = allocation_room(s, n) if simple else [7 - x for x in s.current.resources[:3]]
    count = min(n, sum(room))
    if not count:
        return [Action("skip", "资源已满")]
    if n == 1 or not simple:
        return [Action(f"resource:{i}", f"获得 1 {RESOURCES[i]}") for i, x in enumerate(room) if x]
    f, i, p = room
    return [
        Action(f"resources:{a}:{b}:{count - a - b}", gains_label((a, b, count - a - b)))
        for a in range(min(f, count), max(0, count - i - p) - 1, -1)
        for b in range(min(i, count - a), max(0, count - a - p) - 1, -1)
    ]


def underlying(e):
    return e.children[0] if e.kind == "pay" else e


def tile(e):
    return underlying(e).kind.startswith("tile-") and underlying(e).kind != "tile-color"


def scroll_rewards(e):
    """Keep printed symbols such as lantern and well independent of the current board."""
    gains = [0] * (ANY + 1)
    symbols = Counter()

    def add(part):
        if part.kind == "all":
            for child in part.children:
                add(child)
        elif part.kind == "gain":
            gains[part.arg] += part.amount
        else:
            symbols[part] += 1

    add(e)
    return gains, symbols


@cache
def scroll_covers(a, b):
    """Can scroll a match every allocation of b without a higher activation cost?"""
    if a.kind == "pay" and (b.kind != "pay" or a.arg != b.arg or a.amount > b.amount):
        return False
    gains, symbols = scroll_rewards(underlying(a))
    other, required = scroll_rewards(underlying(b))
    return symbols >= required and gains_cover(gains, other)


def gains_cover(gains, other):
    if any(gains[i] < other[i] for i in range(COIN, ANY)):
        return False
    spare = gains[ANY] - other[ANY]
    if spare < 0:
        # All the unmatched wild resources could go to any one of the three tracks.
        return all(gains[i] + spare >= other[i] for i in range(3))
    return sum(max(0, other[i] - gains[i]) for i in range(3)) <= spare


def preferred_tiles(rows):
    """Compare alternatives of one tile trigger, which all share the source cost."""
    choices = {}
    for e, location in rows:
        if any(scroll_covers(other, e) for other in choices):
            continue
        choices = {other: loc for other, loc in choices.items() if not scroll_covers(e, other)}
        choices[e] = location
    return choices.items()


def tile_rows(s, kind):
    for room, card_id in enumerate(s.rooms):
        if not card_id:
            continue
        card = CARDS[card_id]
        for j, e in enumerate(card.rows):
            color = COLOR_IDS[s.roomColors[TILE_START[room] + j]]
            if (kind == "tile-light" and j == card.dark) or kind not in (
                "tile-any",
                "tile-light",
                "tile-" + color,
            ):
                continue
            yield e, (room, j, card)


def favor_choices(s, collapse_cards, climb_cost=0):
    """Keep the left favor and any open alternatives it cannot match on this board."""
    favors = FAVORS[s.daimyo]
    choices = [(i, e) for i, e in enumerate(favors) if s.favors[i] < 0]
    if not collapse_cards or s.favors[0] >= 0 or len(choices) < 2:
        return choices

    left = favors[0]
    rows = (e for e, _ in tile_rows(s, left.kind)) if left.kind == "tile-light" else (left,)
    options = []
    for row in rows:
        gains = [0] * (ANY + 1)
        for reward in expanded(s, row):
            if reward.kind != "gain":
                break
            gains[reward.arg] += reward.amount
        else:
            if any(gains):
                options.append(gains)

    # All climbs pay pearls and trigger a separate lantern before claiming the favor.
    before = s.current.resources[:]
    if climb_cost:
        before[PEARL] = max(0, before[PEARL] - climb_cost)
        for reward in s.current.lantern:
            before[reward.arg] += reward.amount

    def covered(e):
        if e.kind != "gain" or e.arg == ANY:
            return False
        required = [0] * (ANY + 1)
        # Excess seals can be exchanged, so their value isn't capped by storage.
        room = max(0, LIMIT[e.arg] - before[e.arg])
        required[e.arg] = e.amount if e.arg == SEAL else min(e.amount, room)
        return any(gains_cover(gains, required) for gains in options)

    return [(i, e) for i, e in choices if i == 0 or not covered(e)]


def task_actions(s, simple, collapse_cards):
    p = s.current
    t = s.tasks[0]
    k, n, a, children = t
    out = []

    def paid(cmd, label, asset, units):
        if units is None or (not simple and any(units)):
            return
        if any(units):
            label += f" · 补足费用：{exchange_cost(units)} 大名印 → {gains_label(units)}"
        out.append(Action(cmd, label, asset, units))

    def effect(cmd, e, asset=None, source=None, prefix=""):
        if e.kind == "pay" and underlying(e).kind in DOMAIN and s.domainBonusMask == 7:
            return
        costs = [(x.arg, x.amount) for x in (source, e) if x and x.kind == "pay"]
        paid(cmd, prefix + describe(e), asset, payment(s, *costs))

    def tiles(source, cmd):
        rows = tile_rows(s, underlying(source).kind)
        if collapse_cards:
            rows = preferred_tiles(rows)
        for e, (room, j, card) in rows:
            effect(f"{cmd}:{room}:{j}", e, card.asset, source, f"房间 {room + 1} · ")

    if k == "card-actions":
        for row in children:
            effect(f"card-row:{row.amount}", row.children[0], CARDS[n].asset)
        if not out or (len(children) == 1 and children[0].children[0].kind == "pay"):
            out.append(SKIP)
        elif simple and len(children) == len(out) == 2:
            for j, row in enumerate(children):
                if fits(s, [row.children[0]]):
                    return [out[j]]
        return out
    if k == "principal-choice":
        out = [
            Action("principal:courtier", "家臣行动"),
            Action("principal:gardener", "园丁行动") if n == 0 else Action("principal:warrior", "武士行动"),
        ]
    elif k == "gain":
        if a == ANY:
            return allocations(s, n, simple)
        seals = p.resources[SEAL]
        money = min(seals, max(0, seals + n - 5)) if simple else 0
        units = [(0, 0, 0, money)] if money else []
        if simple and seals >= 2:
            units.extend(tuple(int(j == i) for j in range(4)) for i in range(3) if p.resources[i] < 7)
        for x in units:
            out.append(
                Action(
                    "trade-claim:" + ":".join(map(str, x)),
                    f"兑换 {exchange_cost(x)} 大名印 · {gains_label(x)} · 领取 {n} 大名印",
                    None,
                    x,
                )
            )
        if not money:
            out.append(Action("claim-seals", f"领取 {n} 大名印"))
        return out
    elif k in ("order", "round-gardens"):
        for i, child in enumerate(children):
            e = GARDENS[s.gardens[child.arg]] if k == "round-gardens" else child
            if k == "round-gardens" and (e.kind != "pay" or tile(e)):
                out.append(
                    Action(f"round-garden:{child.arg}", describe(e), front("garden", s.gardens[child.arg]))
                )
            elif tile(e):
                before = len(out)
                tiles(e, f"effect-tile:{i}")
                if before == len(out):
                    out.append(Action(f"skip-effect:{i}", "放弃 " + describe(e)))
            elif e.kind == "pay":
                effect(f"pay-effect:{i}", e)
                out.append(Action(f"skip-effect:{i}", "放弃 " + describe(underlying(e))))
            elif e.kind in DOMAIN and s.domainBonusMask == 7:
                out.append(Action(f"skip-effect:{i}", "放弃 " + describe(e)))
            else:
                out.append(Action(f"effect:{i}", describe(e)))
        return out
    elif k == "reveal-room":
        return [Action("reveal-room", "翻开补充房间牌")]
    elif tile(t):
        tiles(t, "tile")
    elif k == "pay":
        effect("pay", t)
    elif k == "influence":
        price = CROSSING[p.resources[6]]
        if p.resources[SEAL] >= price:
            out.append(Action("cross", f"支付 {price} 大名印，跨过检查点"))
        return out + [Action("stop", "停在检查点，放弃剩余步数")]
    elif k == "gardener" and -1 in p.gardeners:
        for i, card in enumerate(s.gardens):
            if i not in p.gardeners:
                cost = GARDEN_COST[card]
                paid(
                    f"garden:{i}",
                    f"花园 {i + 1} · 支付 {cost} 粮食 · {describe(GARDENS[card])}",
                    front("garden", card),
                    payment(s, (FOOD, cost)),
                )
    elif k == "warrior" and -1 in p.warriors:
        for i, cost in enumerate(YARD_COST):
            label = f"训练场 {min(i, 2) + 1} · 支付 {cost} 铁"
            if i >= 2:
                label += " · 双倍终局乘数 · " + describe(YARDS[s.yards[i]])
            paid(f"yard:{i}", label, None, payment(s, (IRON, cost)))
        if simple and len(out) == 4:
            units = out[2].units
            for i in (2, 3):
                if fits(
                    s,
                    [YARDS[s.yards[i]]],
                    iron=units[IRON] - 5,
                    seals=-exchange_cost(units),
                    uncapped=YARDS[s.yards[5 - i]].kind in DOMAIN,
                ):
                    out.pop(5 - i)
                    break
    elif k == "yard-reward":
        return [Action(f"yard:{a}", "训练场收益 · " + describe(YARDS[s.yards[a]]))]
    elif k in ("audience", "courtier", "climb"):
        if k != "climb" and not a & 1 and -1 in p.courtiers:
            paid("audience", "支付 2 钱币 · 家臣进入城门", None, payment(s, (COIN, 2)))
        audience = bool(out)
        represented = set()
        if k != "audience" and not a & 2:
            for i, room in enumerate(p.courtiers):
                level = floor(room)
                if room in (-1, 6) or (simple and s.simplify and a & 4 and room != 0):
                    continue
                collapse = simple and s.collapse
                if collapse and level in represented:
                    continue
                represented.add(level)
                name = ("城门家臣", "一层家臣", "二层家臣")[level] if collapse else f"家臣 {i + 1}"
                for dest in range(1, 7):
                    levels = floor(dest) - level
                    if levels not in (1, 2) or dest < 6 and not s.rooms[dest - 1]:
                        continue
                    cost = 2 if levels == 1 else 5
                    units = payment(s, (PEARL, cost))
                    if units is None:
                        continue
                    cmd = f"climb:{i}:{dest}"
                    label = (
                        name
                        + " → "
                        + ("大名房间" if dest == 6 else SPACES[dest - 1])
                        + f" · 支付 {cost} 珍珠"
                    )
                    if dest == 6 and -1 in s.favors:
                        for j, e in favor_choices(s, collapse_cards, cost):
                            paid(
                                cmd + f":{j}",
                                label + " · " + describe(e),
                                front("daimyo", s.daimyo),
                                units,
                            )
                    else:
                        paid(cmd, label, None, units)
        if (
            simple
            and s.simplify
            and audience
            and len(out) > 1
            and k == "courtier"
            and not a
            and 0 in p.courtiers
        ):
            return out[1:] + [Action("skip:climb", "跳过晋升")]
    elif k in DOMAIN:
        out = [
            Action(f"domain:{i}", c + "色领地 · " + describe(domain(p, i)))
            for i, c in enumerate(COLORS)
            if not s.domainBonusMask & (1 << i)
        ]
    elif k == "light":
        card = CARDS[a or p.actionCard]
        return [
            Action(f"light:{j}", describe(e), card.asset) for j, e in enumerate(card.rows) if j != card.dark
        ]
    elif k == "favor":
        return [
            Action(f"favor:{i}", f"大名恩惠 {i + 1} · " + describe(e), front("daimyo", s.daimyo))
            for i, e in favor_choices(s, collapse_cards)
        ]
    return out + [SKIP]


def actions(s, simple=True, collapse_cards=False):
    if s.phase == FINISHED or s.chance:
        return []
    if s.tasks:
        return task_actions(s, simple, collapse_cards)
    if s.placed:
        label = ("确定起始选择", "确定本回合", "确定轮末收益")[s.phase]
        if s.phase == PLAYING and s.hand >= 17:
            units = final_exchange(s.current)
            if any(units):
                label += f" · 终局兑换 {exchange_cost(units)} 大名印 · {gains_label(units)}"
        return [Action("confirm", label)]
    if s.phase == DRAFT:
        return [
            Action(
                f"draft:{i}",
                f"组合 {i + 1} · 起始资源 #{card} / " + describe(CARDS[s.draftActions[i]].rows[0]),
                front("starting-resources", card),
            )
            for i, card in enumerate(s.draftResources)
            if card
        ]
    return list(placements(s, simple))
