"""Translate a two-player base-game snapshot and outstanding BGA decisions."""

from .catalog import ANY, CARDS, COIN, COLOR_IDS, GARDENS, SEAL, Effect
from .editor import validate
from .rewards import pump
from .state import DRAFT, PLAYING, ROUND_END, Die, check, new_game

ROOMS = [f"main-board-{kind}-{i + 1}" for kind, n in (("steward", 3), ("diplomat", 2)) for i in range(n)]
STAGES = (15, 20, 50, 81, 82, 89)
UNSUPPORTED = "当前行动暂时无法还原。请在开局选牌、放骰前、回合确认或轮末园丁结算时导入。"
RESOURCES = ["food", "iron", "pearl", "coin", "seal"]
EFFECTS = {
    "StartCourtierActions": "courtier",
    "RequestAudienceCourtierAction": "audience",
    "SocialClimbingCourtierAction": "climb",
    "AssignGardenerAction": "gardener",
    "AssignGardenerPerformAction": "gardener",
    "AssignWarriorAction": "warrior",
    "AssignWarriorPerformAction": "warrior",
    "GainPersonalDomainRewardAction": "domain",
    "GainPersonalDomainRewardPerformAction": "domain",
    "GainWellRewardsAction": "well",
    "PlaceCourtierOnDaimyoCardAction": "favor",
}
TILES = {
    "action-light-background": "tile-light",
    **{f"action-{c}-die-tile": "tile-" + c for c in (*COLOR_IDS, "any")},
}


def location(x):
    return int(x["locationArg"])


def card(x):
    i = int(x["typeArg"]) + {"steward": 100, "diplomat": 200, "starting-action": 300}[x["type"]]
    check(i in CARDS, "BGA 盘面包含未支持的卡牌。")
    return i


def space(name, ids):
    key = name.removeprefix("action-space-")
    public = ROOMS + ["main-board-outside-the-walls-1", "main-board-outside-the-walls-2", "main-board-well"]
    if key in public:
        return public.index(key)
    for seat, id in enumerate(ids):
        for i in range(3):
            if key == f"player-{id}-{i + 1}":
                return 8 + 3 * seat + i
    raise ValueError("BGA 盘面包含未知骰子落点。")


def decisions(menu):
    if int(menu["id"]) == 81:
        return menu["args"]["actions"]
    if int(menu["id"]) == 82:
        return [menu["args"]["action"]]
    return []


def history_menus(data, history):
    through = int(data["notifications"]["last_packet_id"])
    packets = sorted(
        (p for p in history if int(p["packet_id"]) <= through), key=lambda p: int(p["packet_id"])
    )
    check(packets and int(packets[-1]["packet_id"]) == through, "BGA 行动记录不完整，请重试。")
    result = []
    undo = False
    for packet in packets:
        menus = []
        for e in packet["data"]:
            args = e.get("args")
            if not isinstance(args, dict):
                continue
            undo |= bool(args.get("isUndo"))
            if e.get("type") == "gameStateChange" and "id" in args:
                if int(args["id"]) in (50, 81, 82, 89):
                    menus = [m for m in menus if int(m["id"]) not in (50, 81, 82, 89)]
                menus.append(dict(args, undo=undo))
                if int(args["id"]) in (81, 82):
                    undo = False
        result.extend(menus)
    return result


def read_effect(s, a, cards):
    kind = a["type"]
    args = a.get("actionArgs") or {}
    if kind in EFFECTS:
        e = Effect(EFFECTS[kind])
        if kind == "GainPersonalDomainRewardPerformAction":
            columns = {int(x.split("-")[-1]) - 1 for x in args["actionSpaceIds"]}
            s.domainBonusMask = 7 & ~sum(1 << c for c in columns)
    elif kind in ("GainResourceAction", "GainSealAction", "GainCoinAction"):
        r = (
            "seal"
            if kind == "GainSealAction"
            else "coin"
            if kind == "GainCoinAction"
            else a["resourceType"]
        )
        e = Effect("gain", int(a["qty"]), ANY if r == "resource" else RESOURCES.index(r))
    elif kind == "MovePassageOfTimeAction":
        e = Effect("influence", int(a["descriptionArgs"]["numberOfSteps"]))
    elif kind == "RefillMainBoardCardAction":
        e = Effect("reveal-room", 1, ROOMS.index(f"{a['mainCardLocation']}-{a['mainCardLocationArg']}"))
    elif kind in ("GainActionsAction", "GainActionsPerformAction"):
        if a["actionType"]:
            e = Effect(TILES[a["actionType"]])
        else:
            e = Effect(
                "light", 1, card(args["mainCard"]) if "mainCard" in args else cards[int(a["mainCardId"])]
            )
    else:
        raise ValueError(UNSUPPORTED)
    for key, r in (("coinCost", COIN), ("sealCost", SEAL)):
        if int(a.get(key, 0)) > 0:
            return Effect("pay", int(a[key]), r, (e,))
    return e


def opens(parent, child):
    a, b = parent["type"], child["type"]
    if a == "GainActionsAction":
        return b == "GainActionsPerformAction" and parent["actionType"] == child["actionType"]
    if a in ("AssignGardenerAction", "AssignWarriorAction", "GainPersonalDomainRewardAction"):
        return b == a[:-6] + "PerformAction"
    return b in {
        "StartCourtierActions": ("RequestAudienceCourtierAction", "SocialClimbingCourtierAction"),
        "GainWellRewardsAction": ("GainResourceAction", "GainSealAction"),
        "SocialClimbingCourtierAction": (
            "GainActionsAction",
            "PlaceCourtierOnDaimyoCardAction",
            "RefillMainBoardCardAction",
        ),
    }.get(a, ())


def garden_tasks(s, menus, active, cards):
    """Replay nested menus, including undo, to preserve the other garden rewards."""
    observations = [m for m in menus if str(m.get("active_player")) == active and decisions(m)]
    check(observations, UNSUPPORTED)
    if (
        int(observations[-1]["id"]) == 81
        and decisions(observations[-1])[0]["stackId"] == decisions(observations[0])[0]["stackId"]
    ):
        observations = observations[-1:]
    stack, history = [], {}
    for menu in observations:
        items = decisions(menu)
        key = items[0]["stackId"]
        check(all(x["stackId"] == key for x in items), UNSUPPORTED)
        if menu.get("undo") and key in history:
            stack = history[key][:]
        existing = next((i for i, f in enumerate(stack) if f[0] == key), None)
        if existing is None:
            if stack:
                k, prev, chosen = stack[-1]
                if chosen is None:
                    parents = [a for a in prev if any(opens(a, x) for x in items)]
                    check(len(parents) == 1 or len(prev) == 1, UNSUPPORTED)
                    chosen = (parents or prev)[0]["id"]
                stack[-1] = k, [a for a in prev if a["id"] != chosen], None
            stack.append((key, [], None))
        else:
            stack = stack[: existing + 1]
        _, previous, old = stack[-1]
        selected = None
        if int(menu["id"]) == 82:
            selected = items[0]["id"]
            items = items + [a for a in previous if a["id"] not in (old, selected)]
        stack[-1] = key, items, selected
        history[key] = stack[:]
    if stack[-1][2] is not None:
        s.tasks.append(read_effect(s, stack[-1][1][0], cards))
    gardens = {
        GARDENS[s.gardens[g]]: g
        for g in s.current.gardeners
        if g >= 0 and any(d.color == g // 2 for d in s.bridge)
    }
    for i in reversed(range(len(stack))):
        _, items, chosen = stack[i]
        effects = [read_effect(s, a, cards) for a in items if a["id"] != chosen]
        if not effects:
            continue
        if i == 0 and all(e in gardens for e in effects):
            s.tasks.append(
                Effect(
                    "round-gardens", children=tuple(Effect("garden-repeat", 1, gardens[e]) for e in effects)
                )
            )
        elif {e.kind for e in effects} == {"audience", "climb"}:
            s.tasks.append(Effect("courtier"))
        else:
            s.tasks.append(effects[0] if len(effects) == 1 else Effect("order", children=tuple(effects)))
    for i, r in enumerate(s.rooms):
        if not r and not any(t.kind == "reveal-room" and t.arg == i for t in s.tasks):
            j = next(
                (
                    j
                    for j, t in enumerate(s.tasks)
                    if t.kind in ("round-gardens", "courtier", "audience", "climb")
                ),
                len(s.tasks),
            )
            s.tasks.insert(j, Effect("reveal-room", 1, i))


def read(data, history, seed):
    source = sorted(data["players"].values(), key=lambda p: int(p["playerNo"]))
    check(len(source) == 2 and "rival" not in data and not data.get("matcha"), "仅支持姬路城基础版双人局。")
    ids = [str(p["id"]) for p in source]

    def seat(x):
        return ids.index(str(x["playerId"]))

    s = new_game(seed)
    board = data["gamestate"]
    stage = int(board["id"])
    check(stage in STAGES, UNSUPPORTED)
    active = str(board["active_player"])
    s.active = ids.index(active)
    s.order = [seat(x) for x in sorted(data["herons"], key=location)]
    s.round = int(data["roundNumber"])
    check(sorted(s.order) == [0, 1] and 1 <= s.round <= 3, "BGA 行动顺序或轮次无效。")
    s.upcomingDice = [1 + s.next_int(6) for _ in range(9 * (3 - s.round))]
    tiles = {location(t): t for t in data["dieTiles"]}
    s.roomColors = [COLOR_IDS.index(tiles[i]["type"]) for i in (-3, 3, 8, -2, 4, 9, -1, 5, 10, 1, 6, 2, 7)]
    s.well = [("coin", "resource", "food", "pearl", "iron").index(tiles[i]["back"]) for i in (11, 12)]
    yards = data["trainingYards"]
    tiles = {
        location(t): int(t["typeArg"]) - 1 + 8 * (t["side"] == "back")
        for y in yards
        for t in y["yardTiles"]
    }
    s.yards = [tiles[i] for i in (4, 3, 1, 2)]
    s.rooms = [0] * 5
    rooms = data["stewardCards"] + data["diplomatCards"]
    for c in rooms:
        slot = location(c) - 1 + (0 if c["type"] == "steward" else 3)
        check(0 <= slot < 5 and not s.rooms[slot], "BGA 房间牌位置无效。")
        s.rooms[slot] = card(c)
    gardens = {
        2 * COLOR_IDS.index(g["locationArg"]) + ("plant", "rock").index(g["type"]): g
        for g in data["gardenCards"]
    }
    s.gardens = [int(gardens[i]["typeArg"]) for i in range(6)]
    s.daimyo = int(data["daimyoCard"]["typeArg"])
    favors = data["daimyoCard"]["courtiers"]
    markers = sorted(data["influenceMarkers"], key=location)
    check(sorted(map(seat, markers)) == [0, 1], "BGA 影响力标记无效。")
    for j, m in enumerate(markers):
        p = s.players[seat(m)]
        p.resources[6] = int(m["location"].removeprefix("influence-"))
        p.influenceStamp = (
            j + 1 if location(markers[0]) != location(markers[1]) else 2 - s.order.index(seat(m))
        )
    slots = {"main-board-gate": 0, "main-board-daimyo": 6, **{r: i + 1 for i, r in enumerate(ROOMS)}}
    deployed = {
        "courtiers": [(x, slots[r["id"]]) for r in data["castleRooms"] for x in r["courtiers"]]
        + [(x, 6) for x in favors],
        "gardeners": [(x, j) for j, g in gardens.items() for x in g["gardeners"]],
        "warriors": [(x, 3 - int(y["id"])) for y in yards for x in y["warriors"]],
    }
    for i, src in enumerate(source):
        p = s.players[i]
        p.name = src["name"]
        p.resources[:6] = [int(src["extra"][k]) for k in RESOURCES] + [int(src["score"])]
        if isinstance(src["actionCard"], dict):
            p.actionCard = card(src["actionCard"])
        for c in sorted(src["lanternCards"], key=location):
            if c["type"] == "starting-resources":
                p.startingResource = int(c["typeArg"])
            elif c["type"] != "decree":
                p.lanternCards.append(card(c))
        for family, placed in deployed.items():
            pieces = [(int(x["id"]), j) for x, j in placed if seat(x) == i] + [
                (int(x["id"]), -1) for x in src[family]
            ]
            pieces.sort()
            check(len({k for k, _ in pieces}) == len(pieces) == 5, "BGA 棋子数量无效。")
            setattr(p, family, [j for _, j in pieces])
            if family == "courtiers":
                for x in favors:
                    if seat(x) == i:
                        slot = location(x) - 1
                        check(0 <= slot < 3 and s.favors[slot] < 0, "BGA 大名恩惠位置无效。")
                        s.favors[slot] = 5 * i + pieces.index((int(x["id"]), 6))
    s.daimyoArrivals = s.top
    s.dice = []
    for c in dict.fromkeys(x["type"] for x in data["bridgeDice"]):
        color = COLOR_IDS.index(c)
        dice = [d for d in data["bridgeDice"] if d["type"] == c]
        if len(dice) == 1 and dice[0]["locationArg"] == "right":
            s.rightBridgeMask |= 1 << color
        for die in sorted(dice, key=lambda x: ("left", "center", "right").index(x["locationArg"])):
            s.dice.append(Die(len(s.dice), color, int(die["side"])))
    for d in sorted(data["actionSpaceDice"], key=location):
        pos = space(d["location"], ids)
        color = COLOR_IDS.index(d["type"])
        check(
            (pos == 7 or all(x.space != pos for x in s.dice)) and (pos < 8 or (pos - 8) % 3 == color),
            "BGA 骰子落点无效。",
        )
        s.dice.append(Die(len(s.dice), color, int(d["side"]), pos))
    s.nextDie = len(s.dice)
    s.turn = len(data["actionSpaceDice"])
    menus = [] if stage in (15, 20) else history_menus(data, history)

    def last(id):
        return max((i for i, m in enumerate(menus) if int(m["id"]) == id), default=-1)

    turn, end = last(20), last(91)
    decision = board
    if stage == 50:
        decision = next(
            (
                m
                for m in reversed(menus)
                if int(m["id"]) in (81, 82, 89) and str(m["active_player"]) == active
            ),
            None,
        )
        check(decision, UNSUPPORTED)
    if stage == 15 or turn < 0 and last(15) >= 0:
        s.phase = DRAFT
        s.placed = stage != 15
        s.draftIndex = int(s.active == s.order[0])
        picked = s.draftIndex + int(s.placed)
        resources = sorted(data["startingResourceCards"], key=location)
        pairs = sorted(data["startingActionCards"], key=location)
        check(
            s.round == 1
            and not s.turn
            and picked == sum(bool(p.actionCard) for p in s.players)
            and len(resources) == 3 - picked == len(set(map(location, resources)))
            and list(map(location, resources)) == list(map(location, pairs)),
            "BGA 起始组合不完整。",
        )
        s.draftResources = [int(c["typeArg"]) for c in resources] + [0] * picked
        s.draftActions = list(map(card, pairs)) + [0] * picked
        if s.placed and int(decision["id"]) != 89:
            remaining = decisions(decision)
            check(
                len(remaining) == 1
                and remaining[0]["type"] == "GainResourceAction"
                and remaining[0]["resourceType"] == "resource",
                UNSUPPORTED,
            )
            s.tasks.append(Effect("gain", int(remaining[0]["qty"]), ANY))
    else:
        s.phase = PLAYING
        s.draftIndex = 2
        if stage == 20:
            check(s.turn < 6 and s.active == s.order[s.turn % 2], "BGA 手数与行动顺序不符。")
        elif end > turn and s.turn == 6 and s.round < 3:
            check(str(menus[end]["active_player"]) == active, UNSUPPORTED)
            s.phase = ROUND_END
            s.placed = True
            if s.order[0] == s.active:
                other = s.order[1]
                s.roundGardeners = [
                    other * 5 + i
                    for i, g in enumerate(s.players[other].gardeners)
                    if g >= 0 and any(d.color == g // 2 for d in s.bridge)
                ]
            if int(decision["id"]) != 89:
                cards = {int(c["id"]): card(c) for c in rooms + [source[s.active]["actionCard"]] if c}
                garden_tasks(s, menus[end + 1 :] + [decision], active, cards)
        else:
            check(
                stage == 89
                and s.turn > 0
                and last(30) > turn >= 0
                and s.order[(s.turn - 1) % 2] == s.active,
                UNSUPPORTED,
            )
            s.turn -= 1
            s.placed = True
    s.stewardDeck, s.diplomatDeck = [], []
    s.rebuild()
    check(
        len(s.stewardDeck) == int(data["stewardCardsDeckCount"])
        and len(s.diplomatDeck) == int(data["diplomatCardsDeckCount"]),
        "BGA 牌库与双人规则不符。",
    )
    validate(s)
    pump(s)
    return s
