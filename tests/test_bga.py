"""Offline BGA adapter tests. No network, login files or real player data."""

import json
import unittest
from unittest.mock import patch
from urllib.error import URLError

from castle import bga, bga_position
from castle.catalog import COLOR_IDS
from castle.state import new_game


def draft():
    s = new_game(42)

    def tiles(items):
        return [{"locationArg": i + 1, "typeArg": v} for i, v in enumerate(items)]

    def player(i):
        return dict(
            id=str(i + 1),
            playerNo=i + 1,
            name="Seat " + str(i),
            score=0,
            extra=dict.fromkeys(bga_position.RESOURCES, 0),
            lanternCards=[],
            actionCard=None,
            **{f: [{"id": j} for j in range(5)] for f in ("courtiers", "gardeners", "warriors")},
        )

    return {
        "players": {str(i + 1): player(i) for i in range(2)},
        "gamestate": {"id": 15, "active_player": str(s.active + 1)},
        "roundNumber": 1,
        "herons": [{"playerId": i + 1, "locationArg": j} for j, i in enumerate(s.order)],
        "influenceMarkers": [{"playerId": i, "location": "influence-0", "locationArg": 0} for i in (1, 2)],
        "dieTiles": [
            {"locationArg": j, "type": COLOR_IDS[c]}
            for j, c in zip((-3, 3, 8, -2, 4, 9, -1, 5, 10, 1, 6, 2, 7), s.roomColors)
        ]
        + [
            {"locationArg": 11 + i, "back": ("coin", "resource", "food", "pearl", "iron")[x]}
            for i, x in enumerate(s.well)
        ],
        "trainingYards": [
            {
                "id": 1,
                "warriors": [],
                "yardTiles": [
                    {"locationArg": j, "typeArg": y % 8 + 1, "side": "back" if y >= 8 else "front"}
                    for j, y in zip((4, 3, 1, 2), s.yards)
                ],
            }
        ],
        "castleRooms": [],
        "stewardCards": [dict(type="steward", **x) for x in tiles([v % 100 for v in s.rooms[:3]])],
        "diplomatCards": [dict(type="diplomat", **x) for x in tiles([v % 100 for v in s.rooms[3:]])],
        "gardenCards": [
            {
                "locationArg": COLOR_IDS[i // 2],
                "type": ("plant", "rock")[i % 2],
                "typeArg": j,
                "gardeners": [],
            }
            for i, j in enumerate(s.gardens)
        ],
        "daimyoCard": {"typeArg": s.daimyo, "courtiers": []},
        "bridgeDice": [
            {
                "type": COLOR_IDS[d.color],
                "side": d.value,
                "locationArg": ("left", "center", "right")[d.id % 3],
            }
            for d in s.dice
        ],
        "actionSpaceDice": [],
        "startingResourceCards": tiles(s.draftResources),
        "startingActionCards": list(
            reversed([dict(type="starting-action", **x) for x in tiles([v % 100 for v in s.draftActions])])
        ),
        "stewardCardsDeckCount": 6,
        "diplomatCardsDeckCount": 7,
    }


class BgaTests(unittest.TestCase):
    def test_allowlist(self):
        self.assertEqual(
            bga.table_id("https://en.boardgamearena.com/4/thewhitecastle?table=12345"), "12345"
        )
        for url in [
            "http://boardgamearena.com/table?table=1",
            "https://boardgamearena.com.invalid/table?table=1",
            "https://boardgamearena.com/table?table=1&table=2",
            "https://example.com/table?table=1",
        ]:
            with self.assertRaises(ValueError):
                bga.table_id(url)

    def test_draft_pairing(self):
        raw = draft()
        parsed = bga.snapshot("var data = " + json.dumps(raw) + ";")
        s = bga_position.read(parsed, [], 42)
        for k in (
            "draftActions",
            "draftResources",
            "yards",
            "gardens",
            "rooms",
            "roomColors",
            "well",
            "active",
        ):
            self.assertEqual(getattr(new_game(42), k), getattr(s, k))
        raw["matcha"] = True
        with self.assertRaises(ValueError):
            bga_position.read(raw, [], 42)

    @patch("castle.bga.request.proxy_bypass", return_value=False)
    @patch("castle.bga.request.getproxies", return_value={"https": "http://proxy.invalid"})
    def test_proxy_only_retries_anonymous_page(self, *_):
        client = bga.Client()
        page = (bga.ORIGIN, "requestToken: 'example'")
        with (
            patch.object(
                client, "get", side_effect=[URLError(ConnectionRefusedError()), page, page]
            ) as get,
            patch.object(client, "api", return_value={"success": True}) as post,
            patch.dict("os.environ", {"Bga__AllowDirectFallback": "true"}),
        ):
            client.login("test", "example")
            self.assertEqual(get.call_count, 3)
            self.assertEqual(post.call_count, 1)
        with (
            patch.object(client, "get", return_value=page),
            patch.object(client, "api", side_effect=TimeoutError) as post,
        ):
            with self.assertRaises(TimeoutError):
                client.login("test", "example")
            self.assertEqual(post.call_count, 1)
