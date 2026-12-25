#!/usr/bin/env python3
"""PLAN.md §3.6/§4.2: the four vector mutation operators on a SpellGenome —
slot tuning, copy rebalance, synergy injection, colour splash/pivot.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deck_ga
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


class VectorMutatorTest(unittest.TestCase):
    """PLAN.md §4.2: the four mutation operators on a SpellGenome."""

    CARD_META = {
        "Alpha": {"manaValue": 1.0, "colorIdentity": ["G"], "types": ["Creature"]},
        "Alpha2": {"manaValue": 2.0, "colorIdentity": ["G"], "types": ["Creature"]},
        "Beta": {"manaValue": 1.0, "colorIdentity": ["U"], "types": ["Instant"]},
        "Gamma": {"manaValue": 3.0, "colorIdentity": ["R"], "types": ["Creature"]},
    }
    GRAPH = _FakeGraph(
        {"alpha": ["alpha2", "beta"], "alpha2": ["alpha", "beta"],
         "beta": ["alpha", "alpha2"], "gamma": []},
        {"alpha": "Alpha", "alpha2": "Alpha2", "beta": "Beta", "gamma": "Gamma"})

    def _mutator(self, seed=1, **kw):
        return deck_ga.VectorMutator(self.GRAPH, self.CARD_META, random.Random(seed), **kw)

    def test_slot_tuning_stays_within_identity(self):
        m = self._mutator()
        new, ops = m._slot_tuning(SpellGenome({"Alpha": 4, "Alpha2": 2}))
        # Beta (U) is a neighbour but off the green identity, so it never enters.
        self.assertNotIn("Beta", new.counts)
        self.assertTrue(all(0 < n <= 4 for n in new.counts.values()))
        self.assertTrue(all(c in self.CARD_META for c in new.counts))

    def test_copy_rebalance_is_size_neutral_and_capped(self):
        m = self._mutator()
        new, ops = m._copy_rebalance(SpellGenome({"Alpha": 4, "Alpha2": 2}))
        self.assertEqual(sum(new.counts.values()), 6)
        self.assertTrue(all(n <= 4 for n in new.counts.values()))

    def test_synergy_package_stays_legal(self):
        m = self._mutator()
        new, ops = m._synergy_package(SpellGenome({"Alpha": 4, "Alpha2": 4, "Beta": 2}))
        self.assertTrue(all(0 < n <= 4 for n in new.counts.values()))
        self.assertTrue(any(o.startswith("syn-") for o in ops))

    def test_splash_adds_off_identity_card(self):
        m = self._mutator()
        # Mono-green; Beta (U) is a neighbour outside the identity.
        new, ops = m._color_splash(SpellGenome({"Alpha": 4, "Alpha2": 2}))
        self.assertIn("Beta", new.counts)
        self.assertTrue(any(o.startswith("splash") for o in ops))

    def test_pivot_sheds_rarest_colour(self):
        m = self._mutator()
        # G/U/R with red clearly rarest (one card): the pivot prunes it.
        new, ops = m._color_splash(SpellGenome({"Alpha": 4, "Beta": 4, "Gamma": 1}))
        self.assertNotIn("Gamma", new.counts)
        self.assertTrue(any(o.startswith("pivot") for o in ops))

    def test_splash_adds_two_copies_and_is_size_neutral(self):
        m = self._mutator()
        # Mono-green; Beta (U) is an off-identity neighbour. The splash must add
        # TWO copies (a lone splash card is never drawn across a racing budget)
        # and shed two from a donor, keeping deck size constant.
        before = SpellGenome({"Alpha": 4, "Alpha2": 2})
        new, ops = m._color_splash(before.clone())
        self.assertEqual(new.counts.get("Beta"), 2)
        self.assertEqual(sum(new.counts.values()), sum(before.counts.values()))
        self.assertTrue(any(o.startswith("splash") for o in ops))

    def test_splash_donor_must_be_able_to_spare_two(self):
        m = self._mutator()
        # Alpha is a singleton (cannot spare 2); Alpha2 (4 copies) is the donor.
        new, ops = m._color_splash(SpellGenome({"Alpha": 1, "Alpha2": 4}))
        self.assertEqual(new.counts.get("Beta"), 2)
        self.assertEqual(new.counts.get("Alpha"), 1)    # singleton left intact
        self.assertEqual(new.counts.get("Alpha2"), 2)   # donor shed exactly 2

    def test_pivot_sheds_all_copies_of_rarest_colour(self):
        m = self._mutator()
        # G/U/R; red is rarest but carries two copies. The old pivot shed one
        # (leaving red in the deck); the new one strips both so the colour
        # leaves the identity entirely.
        new, ops = m._color_splash(
            SpellGenome({"Alpha": 4, "Beta": 4, "Alpha2": 2, "Gamma": 2}))
        self.assertNotIn("Gamma", new.counts)
        self.assertEqual(deck_ga.genome_identity(new, self.CARD_META), {"G", "U"})
        self.assertTrue(any(o.startswith("pivot") for o in ops))

    def test_telemetry_biases_slot_choice(self):
        # A huge removal weight on Alpha2 makes it the near-certain swap source.
        m = self._mutator(seed=3, telemetry={"Alpha2": 1000.0})
        genome = SpellGenome({"Alpha": 2, "Alpha2": 2})  # room to swap into
        swapped_from_alpha2 = 0
        for _ in range(20):
            new, ops = m._slot_tuning(genome.clone())
            if any("Alpha2->" in o for o in ops):
                swapped_from_alpha2 += 1
        self.assertGreater(swapped_from_alpha2, 15)

    def test_mutate_always_produces_a_legal_genome(self):
        m = self._mutator(seed=7)
        genome = SpellGenome({"Alpha": 4, "Alpha2": 3, "Beta": 2})
        for _ in range(50):
            new, ops = m.mutate(genome.clone())
            self.assertTrue(all(0 < n <= 4 for n in new.counts.values()))
            self.assertTrue(all(c in self.CARD_META for c in new.counts))


if __name__ == "__main__":
    unittest.main(verbosity=2)
