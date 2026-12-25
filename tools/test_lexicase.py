#!/usr/bin/env python3
"""PLAN.md §3.4/§1.2: ε-lexicase parent selection over per-opponent scores,
and the mesb-lexicase breeding strategy built on the archive.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deck_ga
from mana_solver import ManaBaseSolver, SpellGenome


class _FakeGraph:
    """A CardGraph stand-in with a hand-controlled neighbour map."""

    def __init__(self, neighbour_map, stem_to_name):
        self._neighbours = neighbour_map
        self._names = stem_to_name

    def neighbors(self, stem, budget):
        return list(self._neighbours.get(stem, []))

    def name_for_stem(self, stem):
        return self._names.get(stem, stem)


class EpsilonLexicaseTest(unittest.TestCase):
    """PLAN.md §1.2: ε-lexicase selects non-compromising parents, not just the
    aggregate leader."""

    # Rock-paper-scissors: A/B/C each dominate a different opponent, so their
    # aggregate scores tie and only the per-opponent filter tells them apart.
    RPS = {
        "A": {"opp1": 1.0, "opp2": 0.0, "opp3": 0.0},
        "B": {"opp1": 0.0, "opp2": 1.0, "opp3": 0.0},
        "C": {"opp1": 0.0, "opp2": 0.0, "opp3": 1.0},
    }
    OPPONENTS = ["opp1", "opp2", "opp3"]

    def test_selects_all_non_compromising_candidates(self):
        selected = {deck_ga.epsilon_lexicase_select(
            ["A", "B", "C"], self.RPS, self.OPPONENTS, 0.04, random.Random(s))
            for s in range(60)}
        # Aggregate ranking would tie and always pick the same one; lexicase
        # reaches every specialist depending on the shuffled opponent order.
        self.assertEqual(selected, {"A", "B", "C"})

    def test_epsilon_band_admits_near_best(self):
        scores = {"A": {"opp1": 1.0}, "B": {"opp1": 0.97}}
        wide = {deck_ga.epsilon_lexicase_select(
            ["A", "B"], scores, ["opp1"], 0.04, random.Random(s)) for s in range(20)}
        self.assertEqual(wide, {"A", "B"})  # B is within 0.03 of A -> survives
        narrow = {deck_ga.epsilon_lexicase_select(
            ["A", "B"], scores, ["opp1"], 0.01, random.Random(s)) for s in range(20)}
        self.assertEqual(narrow, {"A"})     # B is 0.03 behind, outside 0.01

    def test_empty_pool_returns_none(self):
        self.assertIsNone(deck_ga.epsilon_lexicase_select([], {}, ["opp1"], 0.04,
                                                          random.Random(0)))

    def test_single_candidate_always_wins(self):
        self.assertEqual(
            deck_ga.epsilon_lexicase_select(["only"], {"only": {"opp1": 0.1}},
                                            ["opp1", "opp2"], 0.04, random.Random(0)),
            "only")


class MesbLexicaseTest(unittest.TestCase):
    """End-to-end: mesb-lexicase breeds solver-built offspring from the archive."""

    CARD_META = {
        "Alpha": {"manaCost": "{G}", "manaValue": 1.0, "colorIdentity": ["G"], "types": ["Creature"]},
        "Beta": {"manaCost": "{1}{G}", "manaValue": 2.0, "colorIdentity": ["G"], "types": ["Creature"]},
        "Gamma": {"manaCost": "{2}{G}", "manaValue": 3.0, "colorIdentity": ["G"], "types": ["Creature"]},
        "Delta": {"manaCost": "{G}", "manaValue": 1.0, "colorIdentity": ["G"], "types": ["Creature"]},
    }
    LANDS = {"Forest", "Swamp", "Mountain", "Island", "Plains", "Wastes"}
    GENOME = SpellGenome({"Alpha": 4, "Beta": 4, "Gamma": 4, "Delta": 4})

    def _context(self, seed=0, **overrides):
        solver = ManaBaseSolver(self.LANDS)
        archive = deck_ga.MESBArchive(grid_shape=(10, 10))
        archive.recalibrate([(0, 0), (5, 5), (10, 10)])
        archive.try_insert("A", 0.5, 0.0, 0.0)
        archive.try_insert("B", 0.4, 5.0, 5.0)
        archive.try_insert("C", 0.3, 10.0, 10.0)
        fields = dict(
            ranked=[], population_size=8, elites=0, mutations_per_child=1,
            budget=0.9, graph=_FakeGraph({"alpha": []}, {"alpha": "Alpha"}),
            lands=self.LANDS, fill_universe=["Alpha"], rng=random.Random(seed),
            strategy_params={"epsilon": 0.04},
            opp_scores=EpsilonLexicaseTest.RPS,
            archive=archive,
            genomes={"A": self.GENOME.clone(), "B": self.GENOME.clone(),
                     "C": self.GENOME.clone()},
            solver=solver, card_meta=self.CARD_META, deck_size=60, land_ratio=0.4)
        fields.update(overrides)
        return deck_ga.BreedContext(**fields)

    def test_registered_in_strategies(self):
        self.assertIn("mesb-lexicase", deck_ga.BREED_STRATEGIES)

    def test_breed_produces_solver_built_offspring(self):
        children = deck_ga.breed_mesb_lexicase(self._context(seed=1))
        self.assertEqual(len(children), 8)
        for ch in children:
            self.assertIn(ch.parent_a, {"A", "B", "C"})
            self.assertGreaterEqual(ch.deck.total(), 60)
            self.assertGreater(
                sum(n for c, n in ch.deck.counts.items() if c in deck_ga.BASIC_LANDS), 0)

    def test_one_child_per_cell_gives_every_incumbent_a_child(self):
        # With the flag on, every occupied cell (incumbent) breeds at least
        # once, then the remainder goes to ε-lexicase — unlike the default,
        # where ε-lexicase alone can concentrate on a few parents.
        ctx = self._context(seed=3, strategy_params={"epsilon": 0.04,
                                                      "one_child_per_cell": True})
        children = deck_ga.breed_mesb_lexicase(ctx)
        self.assertEqual(len(children), 8)
        self.assertEqual({ch.parent_a for ch in children}, {"A", "B", "C"})
        for ch in children:
            self.assertGreaterEqual(ch.deck.total(), 60)

    def test_one_child_per_cell_false_matches_legacy(self):
        # An explicit False must be bit-identical to the default (no flag):
        # the legacy ε-lexicase path is unchanged.
        a = [c.parent_a for c in deck_ga.breed_mesb_lexicase(self._context(seed=7))]
        b = [c.parent_a for c in deck_ga.breed_mesb_lexicase(
            self._context(seed=7, strategy_params={"epsilon": 0.04,
                                                    "one_child_per_cell": False}))]
        self.assertEqual(a, b)

    def test_breed_requires_new_pipeline_fields(self):
        with self.assertRaises(SystemExit):
            deck_ga.breed_mesb_lexicase(self._context(seed=1, archive=None))


if __name__ == "__main__":
    unittest.main(verbosity=2)
