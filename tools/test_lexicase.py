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


class AdaptiveSelectionTest(unittest.TestCase):
    def test_epsilon_tracks_spread_and_noise_floor(self):
        scores = {"a": {"o1": 0.5, "o2": 0.1}, "b": {"o1": 0.5, "o2": 0.5},
                  "c": {"o1": 0.5, "o2": 0.9}}
        eps = deck_ga.adaptive_epsilons(["a", "b", "c"], scores, ["o1", "o2"], floor=0.02)
        self.assertEqual(eps["o1"], 0.02)            # no spread: only the floor
        self.assertAlmostEqual(eps["o2"], 0.4)       # MAD of {0.1, 0.5, 0.9}
        noisy = deck_ga.adaptive_epsilons(["a", "b", "c"], scores, ["o1", "o2"], floor=0.02,
                                          games={"a": 8, "b": 8, "c": 8})
        self.assertAlmostEqual(noisy["o1"], 0.35 / 2)  # 4 games/opponent -> se 0.175

    def test_per_opponent_epsilon_changes_selection(self):
        scores = {"a": {"o": 0.60}, "b": {"o": 0.50}}
        rng = random.Random(0)
        tight = {deck_ga.epsilon_lexicase_select(["a", "b"], scores, ["o"], {"o": 0.05}, rng)
                 for _ in range(30)}
        loose = {deck_ga.epsilon_lexicase_select(["a", "b"], scores, ["o"], {"o": 0.2}, rng)
                 for _ in range(30)}
        self.assertEqual(tight, {"a"})
        self.assertEqual(loose, {"a", "b"})

    def test_shrink_discounts_thin_incumbents_only(self):
        scores = {"thin": {"o": 0.9}, "thick": {"o": 0.9}, "mid": {"o": 0.3}}
        out = deck_ga.shrink_opp_scores(["thin", "thick", "mid"], scores, ["o"],
                                        {"thin": 2, "thick": 2000}, prior_games=8)
        self.assertLess(out["thin"]["o"], 0.8)
        self.assertGreater(out["thick"]["o"], 0.89)
        self.assertEqual(out["mid"]["o"], 0.3)       # unknown games: unchanged


class ExploreDialTest(MesbLexicaseTest):
    def _full_grid(self, **params):
        archive = deck_ga.MESBArchive(grid_shape=(4, 4))
        archive.bounds = [[0, 1, 2, 3, 4]] * 2
        genomes, scores = {}, {}
        for i in range(4):
            for j in range(4):
                if (i, j) == (3, 3):
                    continue
                name = f"n{i}{j}"
                archive.try_insert(name, 1.0 - 0.01 * (i * 4 + j), i + .5, j + .5,
                                   meta={"games": 100})
                genomes[name] = self.GENOME.clone()
                scores[name] = {"o": 0.5}
        return self._context(seed=2, archive=archive, genomes=genomes, opp_scores=scores,
                             population_size=20, strategy_params=params)

    def test_frontier_is_incumbents_beside_an_empty_cell(self):
        archive = self._full_grid().archive
        self.assertEqual({i["name"] for i in archive.frontier()}, {"n23", "n32"})

    def test_explore_one_breeds_only_frontier(self):
        kids = deck_ga.breed_mesb_lexicase(self._full_grid(explore=1.0))
        self.assertEqual({k.parent_a for k in kids}, {"n23", "n32"})

    def test_explore_zero_breeds_only_top_by_F(self):
        kids = deck_ga.breed_mesb_lexicase(self._full_grid(explore=0.0, exploit_top=0.1))
        self.assertEqual({k.parent_a for k in kids} - {"n00", "n01", "n02"}, set())

    def test_adaptive_and_shrink_params_run(self):
        kids = deck_ga.breed_mesb_lexicase(
            self._full_grid(epsilon="adaptive", shrink=True, explore=0.5))
        self.assertEqual(len(kids), 20)


class SwapDeltasTest(unittest.TestCase):
    def test_credits_added_and_dropped_cards(self):
        import json
        import sqlite3
        import swap_deltas
        conn = sqlite3.connect(":memory:")
        conn.executescript("""
            CREATE TABLE candidates(cand_id INTEGER PRIMARY KEY, run_id INT, name TEXT,
                parent_a TEXT, opp_scores_json TEXT);
            CREATE TABLE cards(cand_id INT, card_name TEXT, count INT, is_land INT);""")
        conn.execute("INSERT INTO candidates VALUES(1,1,'p',NULL,?)", (json.dumps({"o": 0.4}),))
        conn.execute("INSERT INTO candidates VALUES(2,1,'c','p',?)", (json.dumps({"o": 0.6}),))
        conn.executemany("INSERT INTO cards VALUES(?,?,?,0)",
                         [(1, "Bolt", 4), (1, "Shock", 4), (2, "Bolt", 4), (2, "Helix", 4)])
        out = swap_deltas.swap_deltas(conn, prior=0)
        self.assertAlmostEqual(out[("Helix", "in", "o")]["effect"], 0.1)
        self.assertAlmostEqual(out[("Shock", "out", "o")]["effect"], 0.1)
        self.assertNotIn(("Bolt", "in", "o"), out)
        shrunk = swap_deltas.swap_deltas(conn, prior=3)
        self.assertAlmostEqual(shrunk[("Helix", "in", "*")]["effect"], 0.1 / 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
