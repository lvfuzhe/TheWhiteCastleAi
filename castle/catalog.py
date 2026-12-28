"""Two-player card effects. Each row in effects.json is kind, amount, arg, *children."""

import json
from pathlib import Path
from typing import NamedTuple


class Effect(NamedTuple):
    kind: str
    amount: int = 1
    arg: int = 0
    children: tuple = ()

    @classmethod
    def read(cls, data):
        if isinstance(data, dict):  # AnalysisConfigurations v1
            return cls(data["kind"], data["amount"], data["arg"], tuple(map(cls.read, data["children"])))
        return cls(*data[:3], tuple(map(cls.read, data[3:])))


class Card(NamedTuple):
    id: int
    family: str
    dark: int
    back: Effect
    rows: tuple

    @property
    def asset(self):
        return front(self.family, self.id % 100)


FOOD, IRON, PEARL, COIN, SEAL, POINT, INFLUENCE, ANY = range(8)
RESOURCES = ["粮食", "铁", "珍珠", "钱币", "大名印", "家族分", "时间流逝轨", "任意资源"]
LIMIT = (7, 7, 7, 2**31 - 1, 5, 2**31 - 1, 20)
WELL = (COIN, ANY, FOOD, PEARL, IRON)
COLORS = ["红", "黑", "白"]
COLOR_IDS = ("red", "black", "white")
SPACES = [
    "一层房间 1",
    "一层房间 2",
    "一层房间 3",
    "二层房间 1",
    "二层房间 2",
    "城外 · 园丁 / 家臣",
    "城外 · 家臣 / 武士",
    "水井",
] + [f"玩家 {i} · {c}色领地" for i in (1, 2) for c in COLORS]
COSTS = (3, 3, 3, 4, 4, 5, 5, 1, 6, 6, 6, 6, 6, 6)
TILE_START = (0, 3, 6, 9, 11)
GARDEN_COST = (0, 5, 4, 4, 4, 3, 1, 1, 2, 2, 3)
GARDEN_POINTS = (0, 9, 7, 7, 7, 5, 1, 1, 3, 3, 5)
YARD_COST = (1, 3, 5, 5)
CROSSING = {5: 1, 10: 2, 14: 3}

_data = json.loads(Path(__file__).with_name("effects.json").read_text(encoding="utf8"))
CARDS = {
    i: Card(i, family, dark, Effect.read(back), tuple(map(Effect.read, rows)))
    for i, family, dark, back, rows in _data["cards"]
}
STEWARDS = [i for i in CARDS if i // 100 == 1]
DIPLOMATS = [i for i in CARDS if i // 100 == 2]
GARDENS = [None, *map(Effect.read, _data["gardens"])]
YARDS = list(map(Effect.read, _data["yards"]))
STARTING = [None, *map(Effect.read, _data["starting"])]
FAVORS = [(), *(tuple(map(Effect.read, row)) for row in _data["favors"])]
LANTERN = [(), *(tuple(map(Effect.read, row)) for row in _data["lantern"])]

NAMES = dict(
    courtier="家臣行动",
    audience="请求觐见",
    climb="晋升家臣",
    gardener="园丁行动",
    warrior="武士行动",
    lantern="灯笼收益",
    well="水井收益",
    domain="个人领地行动",
    favor="选择大名恩惠",
    light="选择新卡的白底行动",
    influence="沿时间流逝轨前进",
    **{
        "tile-any": "城堡任意骰子板块",
        "tile-light": "城堡任意白底行动",
        "tile-red": "红色骰子板块",
        "tile-black": "黑色骰子板块",
        "tile-white": "白色骰子板块",
        "tile-color": "个人领地行动",
    },
)


def describe(e):
    if e.kind == "gain":
        return f"{RESOURCES[e.arg]} +{e.amount}"
    if e.kind == "all":
        return "，".join(map(describe, e.children))
    if e.kind == "pay":
        return f"支付 {e.amount}{RESOURCES[e.arg]} → {describe(e.children[0])}"
    return NAMES.get(e.kind, "选择收益顺序")


def front(family, i):
    return f"Bga/cards/base/{family}/{i:02d}-front"


def catalog():
    def series(family, rows):
        return [
            {"id": i, "asset": front(family, i), "label": describe(rows[i])} for i in range(1, len(rows))
        ]

    return {
        "resources": RESOURCES[:7],
        "colors": COLORS,
        "playerColors": ["blue", "red"],
        "spaces": SPACES,
        "stewards": STEWARDS,
        "diplomats": DIPLOMATS,
        "cards": [
            {
                "id": i,
                "family": CARDS[i].family,
                "asset": CARDS[i].asset,
                "label": " / ".join(map(describe, CARDS[i].rows)),
            }
            for i in [301, 302, 303, *STEWARDS, *DIPLOMATS]
        ],
        "gardens": series("garden", GARDENS),
        "starting": series("starting-resources", STARTING),
        "yards": [
            {
                "id": i,
                "label": describe(e),
                "asset": f"Bga/components/base/yard-tiles/{i % 8 + 1:02d}-"
                + ("back" if i >= 8 else "front"),
            }
            for i, e in enumerate(YARDS)
        ],
        "daimyo": [
            {"id": i, "asset": front("daimyo", i), "label": " / ".join(map(describe, FAVORS[i]))}
            for i in range(1, 10)
        ],
    }
