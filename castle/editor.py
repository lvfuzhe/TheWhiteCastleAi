"""Web position views, stage previews and validation. Edits are transactional."""

from dataclasses import asdict

from .actions import actions
from .catalog import CARDS, DIPLOMATS, LIMIT, STEWARDS
from .rewards import begin_gardens
from .rules import step
from .state import DRAFT, PHASES, PLAYING, ROUND_END, Die, Player, check, die_order


def editable(s):
    return s.phase == ROUND_END or s.phase in (PLAYING, DRAFT) and not s.placed and not s.tasks


def pending(s):
    result = s.roundGardeners[:]
    for t in s.tasks:
        if t.kind == "round-gardens":
            result.extend(s.active * 5 + s.current.gardeners.index(e.arg) for e in t.children)
    return result


def label(s, action):
    if not s.tasks or s.tasks[0].kind != "round-gardens":
        return action.label
    cmd, num = action.id.split(":")
    location = int(num) if cmd == "round-garden" else s.tasks[0].children[int(num)].arg
    piece = s.current.gardeners.index(location)
    return f"园丁 {piece + 1} · 花园 {location + 1} · {action.label}"


def view(s, revision):
    board = {
        "first": s.order[0],
        "rooms": s.rooms,
        "roomColors": s.roomColors,
        "gardens": s.gardens,
        "yards": s.yards,
        "well": s.well,
        "daimyo": s.daimyo,
        "rightBridgeMask": s.rightBridgeMask,
        "draftResources": s.draftResources,
        "draftActions": s.draftActions,
        "favors": s.favors,
        "dice": [d._asdict() for d in sorted(s.dice, key=lambda d: d.id)],
    }
    players = [
        {k: v for k, v in asdict(p).items() if k not in ("name", "influenceStamp")} for p in s.players
    ]
    table = {
        "bridgeBeforePlacement": s.bridgeBeforePlacement,
        "wellDice": [d.id for d in s.dice if d.space == 7],
        "daimyoCourtiers": s.top,
        "stewards": len(s.stewardDeck),
        "diplomats": len(s.diplomatDeck),
    }
    return {
        "revision": revision,
        "phase": PHASES[s.phase],
        "round": s.round,
        "hand": s.hand,
        "active": s.active,
        "editable": editable(s),
        "firstEditable": s.phase != DRAFT or s.draftIndex == 0,
        "last": s.last,
        "board": board,
        "players": players,
        "heronLeader": int(s.players[0].influenceStamp <= s.players[1].influenceStamp),
        "table": table,
        "actions": [
            {"id": m.id, "label": label(s, m), "asset": m.asset} for m in actions(s, collapse_cards=True)
        ],
        "pendingGardeners": pending(s),
        "seatNames": [p.name for p in s.players],
        "waitingForRoll": s.roll,
    }


def numbers(items, n, lo, hi):
    return (
        isinstance(items, list) and len(items) == n and all(type(i) is int and lo <= i <= hi for i in items)
    )


def unique(seq, empty=-1):
    items = [i for i in seq if i != empty]
    return len(items) == len(set(items))


def validate(s):
    check(
        len(s.players) == 2
        and sorted(s.order) == [0, 1]
        and s.active in (0, 1)
        and s.phase in range(4)
        and 1 <= s.round <= 3
        and 0 <= s.turn <= 6
        and s.domainBonusMask in range(8),
        "无效局面或轮次。",
    )
    check(numbers(s.upcomingDice, (3 - s.round) * 9, 1, 6), "预掷骰子数量或点数无效。")
    check(
        len(s.rooms) == 5
        and all(
            i in (STEWARDS if j < 3 else DIPLOMATS)
            or i == 0
            and any(t.kind in ("refill-room", "reveal-room") and t.arg == j for t in s.tasks)
            for j, i in enumerate(s.rooms)
        ),
        "房间牌必须属于对应楼层的双人牌库。",
    )
    check(
        numbers(s.roomColors, 13, 0, 2)
        and numbers(s.well, 2, 0, 4)
        and numbers(s.yards, 4, 0, 15)
        and 1 <= s.daimyo <= 9
        and numbers(s.gardens, 6, 1, 10),
        "无效的板块配置。",
    )
    check(
        len(s.dice) == len({d.id for d in s.dice}) == 9
        and all(1 <= d.value <= 6 and 0 <= d.color < 3 and -1 <= d.space < 14 for d in s.dice)
        and s.rightBridgeMask in range(8),
        "无效的骰子配置。",
    )
    for p in s.players:
        check(
            numbers(p.resources, 7, 0, 999999) and all(x <= limit for x, limit in zip(p.resources, LIMIT)),
            "资源超出上限。粮食、铁和珍珠最多 7，大名印最多 5，时间流逝轨最多 20。",
        )
        check(
            numbers(p.courtiers, 5, -1, 6)
            and numbers(p.gardeners, 5, -1, 5)
            and unique(p.gardeners)
            and numbers(p.warriors, 5, -1, 2),
            "无效家族成员，园丁不可重复占用同一花园。",
        )
        check(
            (
                p.actionCard in CARDS
                and 1 <= p.startingResource <= 9
                or s.phase == DRAFT
                and p.actionCard == p.startingResource == 0
            )
            and len(p.lanternCards) <= 23
            and all(i in CARDS for i in p.lanternCards),
            "无效的个人卡牌。",
        )


def reset_draft(s):
    slots = [0, 1, 2]
    for p in s.players:
        if p.startingResource:
            action = next((i for i in p.lanternCards + [p.actionCard] if i >= 301), 0)
            j = max(
                slots,
                key=lambda i: (
                    s.draftResources[i] == p.startingResource,
                    s.draftResources[i] == 0,
                    s.draftActions[i] == action,
                ),
            )
            slots.remove(j)
            s.draftResources[j], s.draftActions[j] = p.startingResource, action
    for j in range(3):
        if not s.draftResources[j]:
            s.draftResources[j] = next(i for i in range(1, 10) if i != 4 and i not in s.draftResources)
        if s.draftActions[j] not in (301, 302, 303):
            s.draftActions[j] = 301 + j
    s.players = [Player(p.name, s.stamp - int(i != s.order[0])) for i, p in enumerate(s.players)]
    s.favors = [-1] * 3
    s.daimyoArrivals.clear()
    s.rebuild()


def stage(s, spec):
    hand, end = spec["hand"], spec.get("roundEnd", False)
    check(type(hand) is int and 0 <= hand <= 18 and (not end or hand in (6, 12)), "请选择有效阶段。")
    check(0 not in s.rooms, "请先完成城堡补牌，再切换阶段。")
    rnd = 1 + (max(0, hand - 1) // 6)
    skip = (rnd - s.round) * 9
    if skip < 0:
        s.upcomingDice = [s.next_int(6) + 1 for _ in range(-skip)] + s.upcomingDice
    else:
        s.upcomingDice = s.upcomingDice[skip:]
    s.round = rnd
    s.turn = 6 if end else max(0, hand - 1) % 6
    s.phase = ROUND_END if end else PLAYING if hand else DRAFT
    s.domainBonusMask = 0
    s.placed = False
    s.tasks.clear()
    s.roundGardeners.clear()
    s.draftIndex = 2 if hand else 0
    if not hand:
        reset_draft(s)
    s.active = s.order[s.turn % 2 if hand else 1]


def preview_stage(s, spec):
    while s.phase == DRAFT and spec["hand"]:
        step(s, actions(s)[0])
    if spec.get("roundEnd"):
        s.order = s.influence_order()
    stage(s, spec)
    while len(s.bridge) > 9 - s.turn:
        groups = {}
        for d in s.bridge:
            groups.setdefault(d.color, []).append(d)
        s.place(max(max(groups.values(), key=len), key=die_order), 7)
    while len(s.bridge) < 9 - s.turn:
        d = max(reversed(s.dice), key=lambda d: (d.space == 7, d.space))
        s.dice.remove(d)
        s.dice.append(d._replace(space=-1))
        s.rightBridgeMask &= ~(1 << d.color)


def edit(source, data, preview=None):
    check(editable(source), "请先完成当前行动链，再编辑局面。")
    s = source.clone()
    spec = data.get("stage")
    if spec:
        stage(s, spec)
    board = data["board"]
    first = board["first"]
    check(
        first in (0, 1) and (s.phase != DRAFT or not s.draftIndex or first == s.order[0]),
        "无效的先手席位。",
    )
    s.order = [first, 1 - first]
    if s.phase != ROUND_END or spec:
        s.active = s.order[1 - s.draftIndex if s.phase == DRAFT else s.turn % 2]
    check([i == 0 for i in board["rooms"]] == [i == 0 for i in s.rooms], "无法更改空房间。")
    for key in ("rooms", "gardens", "yards", "well", "daimyo", "roomColors", "rightBridgeMask", "favors"):
        setattr(s, key, board[key])
    check(
        unique(s.gardens) and all((i > 5) == bool(j % 2) for j, i in enumerate(s.gardens)),
        "每色桥须有一张岩石花园和一张植物花园，花园牌不可重复。",
    )
    original = {d.id: d.color for d in s.dice}
    s.dice = [Die(**d) for d in board["dice"]]
    check(
        all(original.get(d.id) == d.color and type(d.value) is int and type(d.space) is int for d in s.dice)
        and unique([d.space for d in s.dice if d.space != 7])
        and all(d.space < 8 or (d.space - 8) % 3 == d.color for d in s.dice),
        "骰子颜色、领地或占位无效。",
    )
    check(preview or len(s.bridge) == 9 - s.turn, f"当前阶段应有 {s.turn} 颗骰子已经放置。")
    if s.phase == DRAFT or spec:
        resources, cols = board["draftResources"], board["draftActions"]
        check(
            numbers(resources, 3, 0, 9)
            and len(cols) == 3
            and all(x in (301, 302, 303) or x == resources[i] == 0 for i, x in enumerate(cols))
            and (s.phase != DRAFT or list(map(bool, resources)) == list(map(bool, s.draftResources))),
            "无效的起始组合。",
        )
        s.draftResources, s.draftActions = resources[:], cols[:]
    check(len(data["players"]) == 2 and data["heronLeader"] in (0, 1), "局面数据不完整。")
    locked = pending(s)
    for i, p in enumerate(s.players):
        values = data["players"][i]
        for j, g in enumerate(p.gardeners):
            check(5 * i + j not in locked or g == values["gardeners"][j], "请先结算这名园丁的轮末收益。")
        p.influenceStamp = s.stamp - int(i != data["heronLeader"])
        for key in ("resources", "courtiers", "gardeners", "warriors"):
            setattr(p, key, values[key][:])
        if s.phase != DRAFT:
            p.startingResource = values["startingResource"]
            p.lanternCards = values["lanternCards"][:]
            p.actionCard = values["actionCard"]
    validate(s)
    visible = s.rooms + [i for p in s.players for i in p.lanternCards + [p.actionCard]]
    check(unique([i for i in visible if 100 < i < 300]), "同一张城堡牌只能出现一次。")
    check(
        unique([p.startingResource for p in s.players] + (s.draftResources if s.phase == DRAFT else []), 0),
        "起始资源牌不可重复。",
    )
    check(
        numbers(s.favors, 3, -1, 9) and unique(s.favors) and all(i == -1 or i in s.top for i in s.favors),
        "每项大名恩惠只能分配给一名不同的大名房间家臣。",
    )
    s.daimyoArrivals = s.top
    s.rebuild()
    s.last = ""
    s.bridgeBeforePlacement = None
    if preview:
        preview_stage(s, preview)
    if (preview or spec or {}).get("roundEnd"):
        begin_gardens(s)
    validate(s)
    return s
