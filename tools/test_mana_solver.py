#!/usr/bin/env python3
"""Hermetic tests for the mana-base solver (tools/mana_solver.py).

No engine, no real card database: a small synthetic card-metadata fixture
stands in for atomic_cards.json. Run:
    python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mana_solver
from mana_solver import (
    ManaBaseSolver,
    SpellGenome,
    build_land_table,
    land_produces,
    parse_mana_cost,
)


def _land(subtypes, text, basic=False, identity=None):
    return {
        "manaCost": None, "manaValue": 0.0, "types": ["Land"],
        "subtypes": subtypes, "supertypes": ["Basic"] if basic else [],
        "colorIdentity": identity if identity is not None else subtypes, "text": text,
    }


def _spell(cost, mv, identity, types=("Creature",), text=None):
    return {
        "manaCost": cost, "manaValue": float(mv), "types": list(types),
        "subtypes": [], "supertypes": [], "colorIdentity": list(identity),
        "text": text,
    }


_SHOCK = ("({T}: Add {X} or {Y}.)\nAs this land enters, you may pay 2 life. "
          "If you don't, it enters tapped.")


def _shock(x, y):
    return _SHOCK.replace("{X}", "{%s}" % x).replace("{Y}", "{%s}" % y)

# A tiny synthetic card universe: the five basics, Wastes, four shocks, an
# any-color land, and spell staples across colours.
CARD_META = {
    "Swamp": _land(["Swamp"], "({T}: Add {B}.)", basic=True, identity=["B"]),
    "Mountain": _land(["Mountain"], "({T}: Add {R}.)", basic=True, identity=["R"]),
    "Forest": _land(["Forest"], "({T}: Add {G}.)", basic=True, identity=["G"]),
    "Island": _land(["Island"], "({T}: Add {U}.)", basic=True, identity=["U"]),
    "Plains": _land(["Plains"], "({T}: Add {W}.)", basic=True, identity=["W"]),
    "Wastes": _land([], "({T}: Add {1}.)", basic=True, identity=[]),
    "Overgrown Tomb": _land(["Swamp", "Forest"], _shock("B", "G"), identity=["B", "G"]),
    "Godless Shrine": _land(["Plains", "Swamp"], _shock("W", "B"), identity=["W", "B"]),
    "Sacred Foundry": _land(["Mountain", "Plains"], _shock("R", "W"), identity=["R", "W"]),
    "Stomping Ground": _land(["Mountain", "Forest"], _shock("R", "G"), identity=["R", "G"]),
    "Ancient Ziggurat": _land(["Unique Land"], "({T}: Add one mana of any color.)", identity=[]),
    # Spells.
    "Lightning Bolt": _spell("{R}", 1, ["R"], ("Instant",), "Lightning Bolt deals 3 damage."),
    "Counterspell": _spell("{U}{U}", 2, ["U"], ("Instant",), "Counter target spell."),
    "Grizzly Bears": _spell("{1}{G}", 2, ["G"]),
    "Birds of Paradise": _spell("{G}", 1, ["G"], text="Flying\n{T}: Add one mana of any color."),
    "Questing Beast": _spell("{1}{G}{G}", 3, ["G"], text="Vigilance, deathtouch, haste."),
    "Duress": _spell("{B}", 1, ["B"], ("Sorcery",), "Target opponent discards a card."),
    "Murder": _spell("{1}{B}{B}", 3, ["B"], ("Instant",), "Destroy target creature."),
    "Elder Titan": _spell("{5}{G}{G}{G}", 8, ["G"], text="Trample."),
}
# Ten synthetic green spells (MV 1/2/3 cycling) so genomes reach 33-42 spells.
for _i in range(10):
    _mv = 1 + (_i % 3)
    _cost = {1: "{G}", 2: "{1}{G}", 3: "{2}{G}"}[_mv]
    CARD_META[f"Greenling {_i}"] = _spell(_cost, _mv, ["G"])

LANDS = {n for n, c in CARD_META.items() if "Land" in c["types"]}
LAND_TABLE = build_land_table(CARD_META)
_DUALS = ("Overgrown Tomb", "Godless Shrine", "Sacred Foundry", "Stomping Ground")


def pool_for(identity):
    """land_pool entries for every dual whose colours fit `identity`."""
    out = []
    for name in _DUALS:
        produces = land_produces(name, LAND_TABLE)
        if produces <= set(identity):
            out.append({"name": name, "produces": produces,
                        "enters_tapped": LAND_TABLE[name]["enters_tapped"]})
    return out


def make_genome(card_names, target_total):
    """Cycle `card_names` (<=4 copies each) until the genome holds target_total."""
    counts: dict[str, int] = {}
    total = i = 0
    while total < target_total and i < 10_000:
        c = card_names[i % len(card_names)]
        if counts.get(c, 0) < 4:
            counts[c] = counts.get(c, 0) + 1
            total += 1
        i += 1
    return SpellGenome(counts)


class ParseManaCostTest(unittest.TestCase):
    def test_simple_and_generic(self):
        self.assertEqual(parse_mana_cost("{2}{W}{B}"), {"generic": 2, "W": 1, "B": 1})
        self.assertEqual(parse_mana_cost("{R}"), {"generic": 0, "R": 1})
        self.assertEqual(parse_mana_cost("{U}{U}"), {"generic": 0, "U": 2})

    def test_hybrid_and_x(self):
        self.assertEqual(parse_mana_cost("{2/W}")["W"], 1)
        self.assertEqual(parse_mana_cost("{X}{G}"), {"generic": 0, "G": 1})

    def test_none(self):
        self.assertEqual(parse_mana_cost(None), {"generic": 0})


class LandTableTest(unittest.TestCase):
    def test_basic_land(self):
        t = LAND_TABLE["Swamp"]
        self.assertEqual(t["produces"], {"B"})
        self.assertTrue(t["is_basic"])
        self.assertFalse(t["enters_tapped"])

    def test_shock_land_both_colors_and_tapped(self):
        t = LAND_TABLE["Overgrown Tomb"]
        self.assertEqual(t["produces"], {"B", "G"})
        self.assertTrue(t["enters_tapped"])
        self.assertFalse(t["is_basic"])

    def test_any_color_land(self):
        self.assertEqual(LAND_TABLE["Ancient Ziggurat"]["produces"], {"ANY"})

    def test_colourless_land(self):
        self.assertEqual(LAND_TABLE["Wastes"]["produces"], {"C"})

    def test_non_land_absent(self):
        self.assertNotIn("Lightning Bolt", LAND_TABLE)


class SpellGenomeTest(unittest.TestCase):
    def test_from_deck_strips_lands(self):
        deck = {"Grizzly Bears": 4, "Forest": 20, "Lightning Bolt": 2}
        g = SpellGenome.from_deck(deck, LANDS)
        self.assertEqual(g.counts, {"Grizzly Bears": 4, "Lightning Bolt": 2})
        self.assertEqual(g.total(), 6)

    def test_clone_is_independent(self):
        g = SpellGenome({"Grizzly Bears": 4})
        c = g.clone()
        c.counts["Grizzly Bears"] = 2
        self.assertEqual(g.counts["Grizzly Bears"], 4)


class CurveAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.solver = ManaBaseSolver(LANDS, land_table=LAND_TABLE)

    def test_land_count_within_band(self):
        g = make_genome(["Greenling 0", "Greenling 1", "Grizzly Bears"], 36)
        self.assertTrue(18 <= self.solver.land_count(g, CARD_META) <= 27)

    def test_land_count_clamps_low(self):
        # An all-MV1 curve drives the formula below 18; it clamps to the floor.
        g = SpellGenome({f"Greenling {i}": 4 for i in (0, 3, 6, 9)})  # all MV1
        self.assertEqual(self.solver.land_count(g, CARD_META), 18)

    def test_land_count_clamps_high(self):
        # A high-curve deck (Elder Titan MV8) drives the formula above 27.
        g = SpellGenome({"Elder Titan": 4})
        self.assertEqual(self.solver.land_count(g, CARD_META), 27)

    def test_color_demand_mono_red(self):
        d = self.solver.color_demand(SpellGenome({"Lightning Bolt": 4}), CARD_META)
        self.assertGreater(d["R"], 0)
        for c in ("W", "U", "B", "G"):
            self.assertEqual(d[c], 0.0)

    def test_color_demand_weighting(self):
        # MV1 red pips weigh 2.5 each: 4 copies x {R} x 2.5 = 10.0.
        d = self.solver.color_demand(SpellGenome({"Lightning Bolt": 4}), CARD_META)
        self.assertAlmostEqual(d["R"], 10.0)
        self.assertEqual(self.solver.color_demand(
            SpellGenome({"Questing Beast": 4}), CARD_META)["R"], 0.0)

    def test_color_identity(self):
        g = SpellGenome({"Lightning Bolt": 4, "Grizzly Bears": 2})
        self.assertEqual(self.solver.color_identity(g, CARD_META), {"R", "G"})


class BuildSixtyTest(unittest.TestCase):
    def setUp(self):
        self.solver = ManaBaseSolver(LANDS, land_table=LAND_TABLE)

    def test_total_and_land_count(self):
        g = make_genome([f"Greenling {i}" for i in range(9)], 36)
        counts = self.solver.build_60(g, CARD_META, land_pool=pool_for(["G"]))
        self.assertEqual(sum(counts.values()), 60)
        self.assertEqual(sum(n for c, n in counts.items() if c in LANDS), 24)

    def test_mono_green_only_green_sources(self):
        g = make_genome([f"Greenling {i}" for i in range(9)], 36)
        counts = self.solver.build_60(g, CARD_META, land_pool=pool_for(["G"]))
        for land in counts:
            if land in LANDS:
                produces = land_produces(land, LAND_TABLE) or {mana_solver.BASIC_COLOR.get(land)}
                self.assertTrue(produces <= {"G"}, f"{land} produces {produces} in mono-green")

    def test_copy_cap_respected_for_nonbasics(self):
        # A BG deck may use Overgrown Tomb, but never more than 4 copies.
        g = SpellGenome({f"Greenling {i}": 4 for i in range(7)} |
                        {"Questing Beast": 4} | {"Duress": 4} | {"Murder": 4})
        counts = self.solver.build_60(g, CARD_META, land_pool=pool_for(["B", "G"]))
        self.assertLessEqual(counts.get("Overgrown Tomb", 0), 4)
        self.assertEqual(sum(counts.values()), 60)

    def test_two_colour_base_covers_both(self):
        # A BG deck gets both black and green sources (duals preferred, basics fill).
        g = SpellGenome({f"Greenling {i}": 4 for i in range(7)} |
                        {"Questing Beast": 4} | {"Duress": 4} | {"Murder": 4})
        counts = self.solver.build_60(g, CARD_META, land_pool=pool_for(["B", "G"]))

        def sources(colour):
            return sum(n for land, n in counts.items() if land in LANDS
                       and colour in (land_produces(land, LAND_TABLE)
                                      or {mana_solver.BASIC_COLOR.get(land)}))

        self.assertGreater(sources("B"), 0)
        self.assertGreater(sources("G"), 0)
        self.assertEqual(sum(n for c, n in counts.items() if c in LANDS), 60 - g.total())

    def test_dual_preferred_over_single_basic(self):
        # With a BG pool, the greedy should reach for Overgrown Tomb (covers two
        # colours) before it has filled 24 single-colour basics.
        g = SpellGenome({f"Greenling {i}": 4 for i in range(7)} |
                        {"Questing Beast": 4} | {"Duress": 4} | {"Murder": 4})
        counts = self.solver.build_60(g, CARD_META, land_pool=pool_for(["B", "G"]))
        self.assertGreater(counts.get("Overgrown Tomb", 0), 0)

    def test_identity_blocks_off_colour_dual(self):
        # A mono-green deck must not receive the WB Godless Shrine even if pooled.
        pool = pool_for(["G"]) + [{"name": "Godless Shrine", "produces": {"W", "B"},
                                   "enters_tapped": True}]
        g = make_genome([f"Greenling {i}" for i in range(9)], 36)
        counts = self.solver.build_60(g, CARD_META, land_pool=pool)
        self.assertEqual(counts.get("Godless Shrine", 0), 0)


class CastabilityTest(unittest.TestCase):
    def setUp(self):
        self.solver = ManaBaseSolver(LANDS, land_table=LAND_TABLE)

    def test_coherent_deck_scores_high(self):
        g = make_genome([f"Greenling {i}" for i in range(9)], 36)
        counts = self.solver.build_60(g, CARD_META, land_pool=pool_for(["G"]))
        self.assertGreater(self.solver.castability(counts, CARD_META, g), 0.85)

    def test_off_colour_deck_scores_low(self):
        # Green spells on an all-Island base: the demanded colour is unsourced.
        g = make_genome([f"Greenling {i}" for i in range(9)], 36)
        counts = dict(g.counts)
        counts["Island"] = 24
        self.assertLess(self.solver.castability(counts, CARD_META, g), 0.5)

    def test_underlanded_deck_scores_lower(self):
        # Same green curve, but only 12 lands (below the curve's minimum): the
        # deck cannot cast on curve, so it must score below the well-landed base.
        g = make_genome([f"Greenling {i}" for i in range(9)], 36)
        under = dict(g.counts)
        under["Forest"] = 12
        good = self.solver.build_60(g, CARD_META, land_pool=pool_for(["G"]))
        self.assertLess(self.solver.castability(under, CARD_META, g),
                        self.solver.castability(good, CARD_META, g))


class CastabilityCalibrationTest(unittest.TestCase):
    """PLAN.md §9: validated against the 23 real decks. A mostly-coherent list
    with a few off-colour cards must score proportionally to its unsourced
    demand — the old multiplicative colour_fit collapsed such decks to 0.000
    (a ~90% mono-green list with four Duress read as totally uncastable)."""

    def setUp(self):
        self.solver = ManaBaseSolver(LANDS, land_table=LAND_TABLE)

    def test_off_colour_fraction_scores_proportionally(self):
        g = SpellGenome({**make_genome([f"Greenling {i}" for i in range(9)], 32).counts,
                         "Duress": 4})
        counts = dict(g.counts)
        counts["Forest"] = 24
        score = self.solver.castability(counts, CARD_META, g)
        self.assertGreaterEqual(score, 0.80)  # ~9% of the demand is unsourced
        self.assertLess(score, 1.0)

    def test_wholly_unsourced_colour_still_collapses(self):
        g = make_genome([f"Greenling {i}" for i in range(9)], 36)
        counts = dict(g.counts)
        counts["Island"] = 24
        self.assertLess(self.solver.castability(counts, CARD_META, g), 0.5)


class CastabilityScoreTest(unittest.TestCase):
    def test_module_function_matches_solver_method(self):
        solver = ManaBaseSolver(LANDS, land_table=LAND_TABLE)
        g = make_genome([f"Greenling {i}" for i in range(9)], 36)
        counts = solver.build_60(g, CARD_META, land_pool=pool_for(["G"]))
        self.assertEqual(
            mana_solver.castability_score(counts, LANDS, CARD_META,
                                          land_table=LAND_TABLE),
            solver.castability(counts, CARD_META, g))


class LandTableCacheTest(unittest.TestCase):
    def test_miss_builds_writes_then_hit_returns_cache(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "land_table.json"
            self.assertIsNone(mana_solver.load_land_table(path))  # miss
            table = mana_solver.get_or_build_land_table(CARD_META, path)
            self.assertTrue(path.is_file())  # written on the miss
            # An empty metadata dict must still return the cached table —
            # proving the hit path rather than a rebuild.
            self.assertEqual(mana_solver.get_or_build_land_table({}, path), table)

    def test_corrupt_cache_is_a_miss(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "land_table.json"
            path.write_text("{not json")
            self.assertIsNone(mana_solver.load_land_table(path))
            table = mana_solver.get_or_build_land_table(CARD_META, path)
            self.assertEqual(set(table), set(build_land_table(CARD_META)))


if __name__ == "__main__":
    unittest.main()