#!/usr/bin/env python3
"""PLAN.md §3.5/§2: three-tier generation-0 seeding — tier proportions, curve
quotas, colour-identity containment, legality, reproducibility.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import seeding
from deck_ga import norm_name
from mana_solver import SpellGenome, load_card_meta


class _FakeGraph:
    """A CardGraph stand-in with a hand-controlled neighbour map."""

    def __init__(self, neighbour_map, stem_to_name):
        self._neighbours = neighbour_map
        self._names = stem_to_name

    def neighbors(self, stem, budget):
        return list(self._neighbours.get(stem, []))

    def name_for_stem(self, stem):
        return self._names.get(stem, stem)


class SeedingTest(unittest.TestCase):
    """PLAN.md §2: three-tier gen-0 seeding — legal, diverse, reproducible."""

    def _card_meta(self):
        meta = {}
        for i in range(5):
            meta[f"G1_{i}"] = {"manaCost": "{G}", "manaValue": 1.0, "colorIdentity": ["G"],
                               "types": ["Creature"], "edhrecRank": 100 + i}
        for i in range(5):
            meta[f"G2_{i}"] = {"manaCost": "{1}{G}", "manaValue": 2.0, "colorIdentity": ["G"],
                               "types": ["Creature"], "edhrecRank": 200 + i}
        for i in range(4):
            meta[f"G3_{i}"] = {"manaCost": "{2}{G}", "manaValue": 3.0, "colorIdentity": ["G"],
                               "types": ["Creature"], "edhrecRank": 300 + i}
        for i in range(3):
            meta[f"G4_{i}"] = {"manaCost": "{3}{G}", "manaValue": 4.0, "colorIdentity": ["G"],
                               "types": ["Creature"], "edhrecRank": 400 + i}
        for i in range(3):
            meta[f"R1_{i}"] = {"manaCost": "{R}", "manaValue": 1.0, "colorIdentity": ["R"],
                               "types": ["Creature"], "edhrecRank": 500 + i}
        for i in range(3):
            meta[f"B1_{i}"] = {"manaCost": "{B}", "manaValue": 1.0, "colorIdentity": ["B"],
                               "types": ["Creature"], "edhrecRank": 600 + i}
        meta["Forest"] = {"manaCost": None, "manaValue": 0.0, "colorIdentity": ["G"],
                          "types": ["Land"], "edhrecRank": None}
        return meta

    def _graph(self, meta):
        green = [c for c in meta if c.startswith("G")]
        stem_to_name = {norm_name(c): c for c in meta}
        neighbour_map = {norm_name(c): [norm_name(x) for x in green if x != c] for c in green}
        return _FakeGraph(neighbour_map, stem_to_name)

    def test_tier_counts(self):
        self.assertEqual(seeding.tier_counts(20), (6, 10, 4))  # 30 / 50 / 20

    def test_tier_mix(self):
        meta = self._card_meta()
        seeds = [SpellGenome({"G1_0": 4, "G2_0": 4, "G3_0": 4})]
        out = seeding.generate_seeds(20, meta, self._graph(meta), random.Random(1),
                                     seed_genomes=seeds)
        self.assertEqual(len(out), 20)
        tiers = [t for _, t in out]
        self.assertEqual(tiers.count("shell"), 6)
        self.assertEqual(tiers.count("anchor"), 10)
        self.assertEqual(tiers.count("walk"), 4)

    def test_genomes_are_legal(self):
        meta = self._card_meta()
        out = seeding.generate_seeds(15, meta, self._graph(meta), random.Random(2))
        for g, _ in out:
            self.assertTrue(all(0 < n <= 4 for n in g.counts.values()))
            self.assertTrue(all(c in meta for c in g.counts))
            self.assertNotIn("Forest", g.counts)  # lands never enter a genome

    def test_genomes_are_diverse(self):
        meta = self._card_meta()
        out = seeding.generate_seeds(12, meta, self._graph(meta), random.Random(3))
        distinct = {tuple(sorted(g.counts.items())) for g, _ in out}
        self.assertGreater(len(distinct), 3)

    def test_reproducible_from_seed(self):
        meta = self._card_meta()

        def run():
            return [(dict(g.counts), t) for g, t in
                    seeding.generate_seeds(10, meta, self._graph(meta), random.Random(42))]

        self.assertEqual(run(), run())

    def test_allowed_restricts_seeding_to_playable_cards(self):
        # Regression: the C2 passes the engine's implemented set as `allowed`.
        # atomic_cards.json holds ~12k cards the engine cannot play (including
        # malformed 'X // X' duplicate-face names); a deck containing one fails
        # to load, so every game it appears in fails (run 23 gen 0 lost 174 of
        # 250 candidates this way). Seeding must never emit a card outside
        # `allowed`, even when the card database offers one.
        meta = self._card_meta()
        allowed = {c for c in meta if c.startswith("G")}  # only green is "implemented"
        self.assertNotIn("R1_0", allowed)  # R1_0 exists in meta but is not allowed
        out = seeding.generate_seeds(24, meta, self._graph(meta), random.Random(5),
                                     allowed=allowed)
        emitted = {c for g, _ in out for c in g.counts}
        self.assertTrue(emitted, "seeding emitted no cards at all")
        self.assertTrue(emitted <= allowed,
                        f"emitted unallowed cards: {sorted(emitted - allowed)}")

    def test_shell_stays_near_its_seed(self):
        # A perturbed shell keeps most of the seed genome's card mass.
        meta = self._card_meta()
        seed = SpellGenome({"G1_0": 4, "G1_1": 4, "G2_0": 4, "G2_1": 4,
                            "G3_0": 4, "G3_1": 4, "G4_0": 4, "G4_1": 4})  # 32 spells
        out = seeding.generate_seeds(6, meta, self._graph(meta), random.Random(5),
                                     seed_genomes=[seed], tier_mix=(1.0, 0.0, 0.0))
        self.assertTrue(all(t == "shell" for _, t in out))
        seed_mass = set(seed.counts)
        for g, _ in out:
            shared = sum(min(n, seed.counts.get(c, 0)) for c, n in g.counts.items())
            # At most 16 of 32 slots mutated, so most mass is retained.
            self.assertGreaterEqual(shared, 16)


class LoadCardMetaSeedingRegression(unittest.TestCase):
    """Regression for the all-land gen-0 bug (runs 19-21): the fixtures above
    carry edhrecRank by hand, which masked load_card_meta dropping the field
    in production — the seed pool came out empty and every tier-2/3 seed
    degenerated to 60 basic lands. These tests run the REAL production path
    (card database file -> load_card_meta -> generate_seeds)."""

    def _fixture_db(self) -> str:
        data = {}
        for i in range(5):
            data[f"FixtureG1_{i}"] = [{"manaCost": "{G}", "manaValue": 1,
                                       "types": ["Creature"], "colorIdentity": ["G"],
                                       "edhrecRank": 100 + i, "text": ""}]
        for i in range(5):
            data[f"FixtureG2_{i}"] = [{"manaCost": "{1}{G}", "manaValue": 2,
                                       "types": ["Creature"], "colorIdentity": ["G"],
                                       "edhrecRank": 200 + i, "text": ""}]
        # Tier-3 walks pick random colours — the fixture needs every colour
        # represented (the real card database is, a mono-colour pool is not).
        rank = 700
        for color, cost in (("R", "{R}"), ("U", "{U}"), ("B", "{B}"), ("W", "{W}")):
            for i in range(3):
                data[f"Fixture{color}1_{i}"] = [{"manaCost": cost, "manaValue": 1,
                                                 "types": ["Creature"],
                                                 "colorIdentity": [color],
                                                 "edhrecRank": rank + i, "text": ""}]
                rank += 10
        data["FixtureLand"] = [{"manaCost": None, "manaValue": 0, "types": ["Land"],
                                "colorIdentity": [], "edhrecRank": None, "text": ""}]
        return json.dumps({"data": data})

    def _load(self):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        p = Path(td.name) / "atomic_cards.json"
        p.write_text(self._fixture_db())
        return load_card_meta(p)

    def test_load_card_meta_extracts_edhrec_rank(self):
        meta = self._load()
        self.assertEqual(meta["FixtureG1_0"].get("edhrecRank"), 100)
        self.assertIsNone(meta["FixtureLand"].get("edhrecRank"))

    def test_seeding_with_loaded_meta_is_not_all_lands(self):
        meta = self._load()
        pairs = seeding.generate_seeds(12, meta, None, random.Random(42))
        self.assertEqual(len(pairs), 12)
        # No seed may be an empty spell genome — that is the 60-land
        # degenerate case build_60 would fill with basic lands.
        empty = [tier for (g, tier) in pairs if g.total() == 0]
        self.assertEqual(empty, [], f"degenerate empty genomes: {empty}")

    def test_empty_pool_raises_instead_of_seeding_junk(self):
        with self.assertRaises(ValueError):
            seeding.generate_seeds(8, {}, None, random.Random(1))


class AnchorRunawayRegression(unittest.TestCase):
    """Regression for the runaway-anchor bug (run 22 gen 0): _tier2_anchor's
    synergy sweep added EVERY vector neighbour of the anchor card. On a full
    card graph a budget-1.0 neighbourhood is thousands of cards, so anchor
    genomes hit 6k-28k spells and build_60 (which never trims) produced
    equally oversized decks. The anchor genome must stay well-formed — like the
    walk's 32-44 spells — so build_60 yields a ~60-card deck."""

    class _HugeGraph:
        """A CardGraph stand-in whose neighbourhood is every card (the real
        graphs are; that is what made the unbounded sweep run away)."""

        def __init__(self, names):
            self._names = names

        def neighbors(self, stem, budget):
            return list(self._names)

        def name_for_stem(self, stem):
            return stem

    def _meta_and_names(self):
        meta, names = {}, []
        for i in range(300):
            n = f"Anchor_{i}"
            names.append(n)
            meta[n] = {"manaCost": "{G}", "manaValue": (i % 4) + 1,
                       "colorIdentity": ["G"], "types": ["Creature"],
                       "edhrecRank": 100 + i}
        meta["Forest"] = {"manaCost": None, "manaValue": 0.0, "colorIdentity": ["G"],
                          "types": ["Land"], "edhrecRank": None}
        return meta, names

    def test_anchor_genome_is_well_formed(self):
        meta, names = self._meta_and_names()
        pool = seeding._build_pool(meta)
        graph = self._HugeGraph(names)
        rng = random.Random(7)
        for _ in range(25):
            g, _ = seeding._tier2_anchor(pool, graph, meta, rng)
            self.assertGreater(g.total(), 0)
            # Well-formed (walk range ~32-44), NOT the thousands the unbounded
            # sweep produced. 50 leaves headroom for the curve + anchor card.
            self.assertLessEqual(g.total(), 50,
                                 f"anchor genome ran away to {g.total()} spells")

    def test_anchor_scan_is_bounded_on_huge_graph(self):
        # The sweep must not iterate the whole (huge) neighbourhood even when
        # nothing fits: the scanned-neighbour cap bounds it.
        meta, _ = self._meta_and_names()
        pool = seeding._build_pool(meta)

        class _CountingGraph:
            def __init__(self):
                self.yielded = 0

            def neighbors(self, stem, budget):
                for i in range(100000):  # none playable -> synergy stays 0
                    self.yielded += 1
                    yield f"ghost_{i}"

            def name_for_stem(self, stem):
                return stem

        graph = _CountingGraph()
        rng = random.Random(11)
        g, _ = seeding._tier2_anchor(pool, graph, meta, rng)
        # Scan cap (400) + one lookahead pull; far below the 100000 neighbourhood.
        self.assertLessEqual(graph.yielded, 450, f"scanned {graph.yielded} neighbours")
        # No synergy added (none fit), but the curve fill still yields a deck.
        self.assertLessEqual(g.total(), 50)


if __name__ == "__main__":
    unittest.main(verbosity=2)
