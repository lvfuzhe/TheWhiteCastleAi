import unittest
from unittest.mock import patch

from castle import editor
from castle.actions import actions, preferred_tiles, scroll_covers
from castle.catalog import ANY, CARDS, COIN, COLOR_IDS, FOOD, INFLUENCE, IRON, PEARL, SEAL, Effect
from castle.rules import step
from castle.state import new_game
from castle.tree import decision_moves


class TileChoices(unittest.TestCase):
    def setUp(self):
        s = self.s = new_game(1)
        s.rooms = [102, 104, 105, 205, 210]
        s.current.resources[SEAL] = 1

    def test_all_card_scrolls(self):
        rows = [e for card in CARDS.values() for e in card.rows]
        self.assertEqual(len(rows), 48)  # 27 light, 18 dark, 3 starting actions.

        def gain(n, resource):
            return Effect("gain", n, resource)

        def both(a, b):
            return Effect("all", children=(a, b))

        lantern = Effect("lantern")
        time = gain(1, INFLUENCE)
        better = {
            gain(3, ANY): {
                gain(2, FOOD),
                gain(2, IRON),
                gain(2, PEARL),
                both(gain(1, FOOD), gain(1, PEARL)),
                both(gain(1, IRON), gain(1, FOOD)),
            },
            gain(2, INFLUENCE): {time},
            both(time, lantern): {time, lantern},
            both(gain(1, IRON), lantern): {lantern},
            both(gain(1, SEAL), lantern): {lantern},
            both(gain(2, COIN), lantern): {lantern},
        }
        for kind in ("courtier", "gardener", "warrior"):
            action = Effect(kind)
            better[action] = {Effect("pay", 1, SEAL, (action,))}
        expected = {(a, b) for a, weaker in better.items() for b in weaker}
        self.assertEqual({(a, b) for a in rows for b in rows if a != b and scroll_covers(a, b)}, expected)

    def test_flexible_and_compound_rewards(self):
        lantern = Effect("lantern")
        extra = Effect("all", children=(Effect("gain", 1, COIN), lantern))
        one = Effect("gain", 1, ANY)
        two = Effect("gain", 2, ANY)
        three = Effect("gain", 3, ANY)
        iron = Effect("gain", 2, IRON)
        mixed = Effect("all", children=(Effect("gain", 1, FOOD), Effect("gain", 1, PEARL)))

        def filtered(*rows):
            return [e for e, _ in preferred_tiles(zip(rows, range(len(rows))))]

        self.assertEqual(filtered(iron, mixed, two), [two])
        self.assertEqual(filtered(three, two, iron), [three])
        self.assertEqual(filtered(lantern, extra, three), [extra, three])
        self.assertEqual(filtered(iron, mixed, one), [iron, mixed, one])

    def test_two_wild_resources_cover_all_three_fixed_pairs(self):
        s = self.s
        s.rooms = [102, 107, 112, 205, 206]
        s.roomColors = [0] * 13
        for i in (2, 5, 6, 10):
            s.roomColors[i] = 1  # 2 iron, 2 food, 2 pearls, wild resources.
        s.tasks = [Effect("tile-black")]
        # The printed room card gives three. Exercise the equal-quantity case as well.
        card = CARDS[205]
        two = card._replace(rows=(card.rows[0], Effect("gain", 2, ANY)))
        with patch.dict(CARDS, {205: two}):
            self.assertEqual([m.id for m in decision_moves(s)], ["tile:3:1", "skip"])
            s.tasks = [Effect("tile-light")]
            self.assertEqual(
                [m.id for m in decision_moves(s)], ["tile:2:1", "tile:3:1", "tile:4:1", "skip"]
            )

    def test_light_scroll_and_unmerged_replay(self):
        s = self.s
        s.tasks = [Effect("tile-light")]
        expected = ["tile:0:1", "tile:1:1", "tile:2:2", "tile:3:1", "tile:4:0", "skip"]
        self.assertEqual([m.id for m in decision_moves(s)], expected)
        self.assertEqual([m["id"] for m in editor.view(s, 0)["actions"]], expected)
        for simple in (True, False):
            self.assertEqual(len(actions(s, simple=simple)), 9)

    def test_each_color_only_compares_matching_rows(self):
        s = self.s
        for color, name in enumerate(COLOR_IDS):
            with self.subTest(color=name):
                s.tasks = [Effect("tile-" + name)]
                s.roomColors = [(color + 1) % 3] * 13
                for i in (2, 5, 7, 10, 11):
                    s.roomColors[i] = color
                self.assertEqual([m.id for m in decision_moves(s)], ["tile:3:1", "tile:4:0", "skip"])
                s.roomColors[10] = (color + 1) % 3
                self.assertEqual(
                    [m.id for m in decision_moves(s)], ["tile:0:2", "tile:2:1", "tile:4:0", "skip"]
                )

    def test_well_and_lantern_are_distinct_symbols(self):
        s = self.s
        s.tasks = [Effect("tile-red")]
        s.roomColors = [1] * 13
        for i in (2, 4, 5):
            s.roomColors[i] = 0  # 2 iron, coin + well, lantern.
        s.current.startingResource = 5  # One iron.
        s.well = [1, 4]  # One wild and one iron.
        self.assertEqual([m.id for m in decision_moves(s)], ["tile:0:2", "tile:1:1", "tile:1:2", "skip"])
        s.roomColors[8] = 0  # Iron + lantern only replaces the plain lantern.
        self.assertEqual([m.id for m in decision_moves(s)], ["tile:0:2", "tile:1:1", "tile:2:2", "skip"])

    def test_free_courtier_must_match_the_trigger_color(self):
        s = self.s
        s.rooms[3] = 202
        s.tasks = [Effect("tile-black")]
        s.roomColors = [0] * 13
        s.roomColors[0] = 1  # Paid courtier.
        self.assertEqual([m.id for m in decision_moves(s)], ["tile:0:0", "skip"])
        s.roomColors[9] = 1  # Free courtier.
        self.assertEqual([m.id for m in decision_moves(s)], ["tile:3:0", "skip"])
        step(s, decision_moves(s)[0])
        self.assertEqual(s.tasks, [Effect("courtier")])
        self.assertEqual(s.current.resources[SEAL], 1)

    def test_paid_any_tile_preserves_payment_and_other_triggers(self):
        s = self.s
        s.current.resources[COIN] = 3
        s.current.resources[SEAL] = 2
        paid = Effect("pay", 4, COIN, (Effect("tile-any"),))
        s.roomColors = [1] * 13
        s.roomColors[2] = 0
        red = Effect("tile-red")
        s.tasks = [Effect("order", children=(red, paid))]
        moves = {m.id: m for m in decision_moves(s)}
        self.assertIn("effect-tile:0:0:2", moves)
        self.assertNotIn("effect-tile:1:0:2", moves)
        self.assertIn("effect-tile:1:0:0", moves)  # Paid courtier is the only courtier.
        self.assertNotIn("effect-tile:1:1:0", moves)  # Free warrior beats paid warrior.
        self.assertNotIn("effect-tile:1:4:1", moves)  # Duplicate free warrior.
        step(s, moves["effect-tile:1:3:0"])
        self.assertEqual(s.current.resources[COIN : SEAL + 1], [0, 1])
        self.assertEqual(s.tasks, [Effect("warrior"), Effect("order", children=(red,))])
