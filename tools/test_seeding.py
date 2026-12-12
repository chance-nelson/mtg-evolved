#!/usr/bin/env python3
"""PLAN.md §3.5/§2: three-tier generation-0 seeding — tier proportions, curve
quotas, colour-identity containment, legality, reproducibility.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import seeding
from deck_ga import norm_name
from mana_solver import SpellGenome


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
