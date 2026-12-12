#!/usr/bin/env python3
"""Hermetic tests for tools/gauntlet.py — the spec's dynamic gauntlet, Nash
pruning, and hyperparameter profile. No engine, no database, no card data.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gauntlet import (SPEC_BASELINE, GauntletManager, SpecProfile,
                      nash_replicator)


class SpecProfileTest(unittest.TestCase):
    def test_baseline_defaults(self):
        p = SpecProfile()
        self.assertEqual(p.grid, (10, 10))
        self.assertEqual(p["gauntlet_size"], 10)
        self.assertEqual(p["num_seeds"], 250)
        self.assertEqual(p["stage1_batch"], 64)
        self.assertEqual(p["max_games"], 160)
        self.assertEqual(p["hof_interval"], 25)

    def test_compact_profile(self):
        p = SpecProfile({"profile": "compact"})
        self.assertEqual(p.grid, (8, 8))
        self.assertEqual(p["gauntlet_size"], 8)
        self.assertEqual(p["num_seeds"], 160)
        self.assertEqual(p["stage1_batch"], 32)
        self.assertEqual(p["max_games"], 128)
        self.assertEqual(p["lexicase_epsilon"], 0.045)

    def test_explicit_override_wins(self):
        p = SpecProfile({"gauntlet_size": 12, "profile": "compact"})
        self.assertEqual(p["gauntlet_size"], 12)   # override beats compact
        self.assertEqual(p.grid, (8, 8))           # compact still applies elsewhere

    def test_grid_list_from_json_normalised(self):
        p = SpecProfile({"grid": [10, 10]})
        self.assertEqual(p.grid, (10, 10))

    def test_overgeneration_ramp(self):
        p = SpecProfile()
        # gens 1..15: no over-generation; 16..30: 2x; 31+: 4x.
        self.assertEqual(p.stage0_batch_for_gen(1), 64)
        self.assertEqual(p.stage0_batch_for_gen(15), 64)
        self.assertEqual(p.stage0_batch_for_gen(16), 128)
        self.assertEqual(p.stage0_batch_for_gen(30), 128)
        self.assertEqual(p.stage0_batch_for_gen(31), 256)
        self.assertEqual(p.stage0_batch_for_gen(200), 256)


class NashReplicatorTest(unittest.TestCase):
    def test_empty_and_single(self):
        self.assertEqual(nash_replicator(np.zeros((0, 0))).shape, (0,))
        self.assertTrue(np.allclose(nash_replicator(np.zeros((1, 1))), [1.0]))

    def test_weights_sum_to_one(self):
        A = np.array([[0.5, 0.2, 0.9],
                      [0.8, 0.5, 0.4],
                      [0.1, 0.6, 0.5]])
        x = nash_replicator(A)
        self.assertAlmostEqual(float(x.sum()), 1.0, places=6)
        self.assertTrue(np.all(x >= 0))

    def test_dominant_deck_converges(self):
        # Deck 0 beats everyone, deck 2 loses to everyone -> deck 2 -> weight 0.
        A = np.array([[0.5, 1.0, 1.0],
                      [0.0, 0.5, 1.0],
                      [0.0, 0.0, 0.5]])
        x = nash_replicator(A)
        self.assertGreater(x[0], 0.9)
        self.assertLess(x[2], 0.05)

    def test_dominated_deck_gets_near_zero(self):
        # The property pruning depends on: a deck that never wins has ~0 weight.
        A = np.array([[0.5, 1.0, 1.0, 1.0],
                      [0.0, 0.5, 1.0, 1.0],
                      [0.0, 0.0, 0.5, 1.0],
                      [0.0, 0.0, 0.0, 0.5]])
        x = nash_replicator(A)
        self.assertLess(x[3], 0.05)
        self.assertGreater(x[0], x[3])

    def test_symmetric_game_stays_uniform(self):
        # A perfectly symmetric game has the uniform mixture as an equilibrium.
        A = np.full((4, 4), 0.5)
        np.fill_diagonal(A, 0.5)
        x = nash_replicator(A)
        self.assertTrue(np.allclose(x, 0.25, atol=0.05))


class GauntletManagerTest(unittest.TestCase):
    def _pool(self, n_core=12):
        return [{"name": f"core{i}", "path": f"/d/core{i}.dck", "is_core": True}
                for i in range(n_core)]

    def test_init_seeds_first_core_decks(self):
        g = GauntletManager(self._pool(12), gauntlet_size=10)
        self.assertEqual(len(g.active()), 10)
        self.assertEqual(g.active(), [f"core{i}" for i in range(10)])
        self.assertTrue(all(g.is_core(n) for n in g.active()))

    def test_add_hof_makes_active(self):
        g = GauntletManager(self._pool(), gauntlet_size=4)
        self.assertTrue(g.add_hof("elite_x", "/d/elite_x.dck"))    # first add wins
        self.assertFalse(g.add_hof("elite_x", "/d/elite_x.dck"))   # duplicate refused
        self.assertIn("elite_x", g.active())
        self.assertFalse(g.is_core("elite_x"))
        self.assertEqual(g.deck_path("elite_x"), "/d/elite_x.dck")

    def test_recompute_nash_sets_weights(self):
        g = GauntletManager(self._pool(3), gauntlet_size=3)
        # core0 beats core1 and core2; core1 beats core2.
        payoff = {("core0", "core1"): 1.0, ("core0", "core2"): 1.0,
                  ("core1", "core2"): 1.0}
        x = g.recompute_nash(payoff)
        self.assertEqual(len(x), 3)
        self.assertAlmostEqual(float(sum(g.members[n]["nash_weight"]
                                         for n in g.active())), 1.0, places=6)

    def test_prune_dominated_injected_deck(self):
        # 4 core decks (at capacity) + an injected deck that loses everything.
        g = GauntletManager(self._pool(4), gauntlet_size=4)
        g.add_hof("weak_elite", "/d/weak.dck")
        # Injected deck is over capacity (5 > 4) and wins nothing.
        payoff = {(f"core{i}", "weak_elite"): 1.0 for i in range(4)}
        for i in range(4):
            for j in range(i + 1, 4):
                payoff[(f"core{i}", f"core{j}")] = 0.5
        g.recompute_nash(payoff)
        self.assertNotIn("weak_elite", g.active())   # pruned
        self.assertEqual(len(g.active()), 4)

    def test_prune_never_removes_core_decks(self):
        # Over capacity with a weighted injected elite: the elite survives (it
        # carries Nash weight) and core decks are never pruning candidates.
        g = GauntletManager(self._pool(2), gauntlet_size=2)
        g.add_hof("strong_elite", "/d/strong.dck")
        payoff = {("strong_elite", "core0"): 1.0, ("strong_elite", "core1"): 1.0,
                  ("core0", "core1"): 0.5}
        g.recompute_nash(payoff)
        self.assertIn("strong_elite", g.active())
        self.assertEqual(len(g.active()), 3)
        self.assertTrue(all(g.is_core(n) for n in g.active()
                            if n != "strong_elite"))

    def test_prune_cap_delays_pruning(self):
        # prune_cap above gauntlet_size: over gauntlet_size but under prune_cap
        # means a zero-weight injected deck is kept (spec §2.3 grace band).
        g = GauntletManager(self._pool(4), gauntlet_size=4, prune_cap=6)
        g.add_hof("dead_elite", "/d/dead.dck")   # 5 active > 4 but < 6
        payoff = {(f"core{i}", "dead_elite"): 1.0 for i in range(4)}
        for i in range(4):
            for j in range(i + 1, 4):
                payoff[(f"core{i}", f"core{j}")] = 0.5
        g.recompute_nash(payoff)
        self.assertIn("dead_elite", g.active())   # 5 <= prune_cap 6: kept

    def test_state_roundtrip(self):
        g = GauntletManager(self._pool(), gauntlet_size=4)
        g.add_hof("elite_z", "/d/elite_z.dck")
        state = g.state()
        g2 = GauntletManager(self._pool(), gauntlet_size=4)
        g2.load_state(state)
        self.assertEqual(g2.active(), g.active())
        self.assertEqual(g2.gauntlet_size, g.gauntlet_size)


if __name__ == "__main__":
    unittest.main(verbosity=2)
