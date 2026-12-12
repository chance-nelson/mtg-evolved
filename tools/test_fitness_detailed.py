#!/usr/bin/env python3
"""PLAN.md §3.2: the detailed fitness model — continuous shaping, per-opponent
scores, the consistency-penalized aggregate F, and the behavioural descriptors.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deck_ga
from deck_ga import fitness_from_rows


class FitnessFromRowsDetailedTest(unittest.TestCase):
    """PLAN.md §3.1/§3.2: continuous shaping, per-opponent scores, the
    consistency-penalized aggregate F, and the two behavioural descriptors."""

    # Controlled rows: life totals, turns, and winners set for shaping maths.
    R_C0_WIN_REF0 = "c0-vs-ref0,0,c0,ref0,111,0,c0,15,320,42000,20,-3,true,0,,,h1"
    R_C1_DRAW_REF0 = "c1-vs-ref0,0,c1,ref0,222,,,12,300,20000,15,15,true,0,,,h2"
    R_C1_DRAW_REF1 = "c1-vs-ref1,1,c1,ref1,333,,,14,300,20000,15,15,true,0,,,h3"
    R_C2_WIN_REF0 = "c2-vs-ref0,0,c2,ref0,444,0,c2,10,300,20000,15,15,true,0,,,h4"
    R_C2_LOSS_REF1 = "c2-vs-ref1,1,c2,ref1,555,1,ref1,10,300,20000,15,15,true,0,,,h5"

    CARD_META = {
        "Creature A": {"types": ["Creature"], "manaValue": 2.0, "colorIdentity": ["G"]},
        "Instant B": {"types": ["Instant"], "manaValue": 1.0, "colorIdentity": ["U"]},
        "Mountain": {"types": ["Land"], "manaValue": 0.0, "colorIdentity": []},
    }

    def test_legacy_fields_match_aggregate(self):
        rows = [self.R_C0_WIN_REF0]
        legacy = fitness_from_rows(rows, ["c0"], expected_per_candidate=1)
        detailed = deck_ga.fitness_from_rows_detailed(rows, ["c0"], expected_per_candidate=1)
        for k in ("wins", "losses", "draws", "games", "fitness", "incomplete"):
            self.assertEqual(legacy["c0"][k], detailed["c0"][k], k)

    def test_continuous_shaping_win(self):
        # c0 wins with life 20 vs -3: diff 2.3 -> 0.7 + 0.3*sigmoid(2.3).
        st = deck_ga.fitness_from_rows_detailed([self.R_C0_WIN_REF0], ["c0"], 1)
        self.assertAlmostEqual(
            st["c0"]["s_per_opp"]["ref0"], 0.7 + 0.3 * deck_ga._sigmoid(2.3), places=6)

    def test_draw_with_tied_life_scores_half(self):
        # Draw, life tied: i_win 0.5, diff 0 -> 0.35 + 0.3*0.5 = 0.5.
        st = deck_ga.fitness_from_rows_detailed([self.R_C1_DRAW_REF0], ["c1"], 1)
        self.assertAlmostEqual(st["c1"]["s_per_opp"]["ref0"], 0.5, places=6)

    def test_per_opponent_grouping(self):
        rows = [self.R_C1_DRAW_REF0, self.R_C1_DRAW_REF1]
        st = deck_ga.fitness_from_rows_detailed(rows, ["c1"], 2)
        self.assertEqual(set(st["c1"]["s_per_opp"]), {"ref0", "ref1"})

    def test_F_is_mean_minus_lambda_std(self):
        rows = [self.R_C2_WIN_REF0, self.R_C2_LOSS_REF1]
        st = deck_ga.fitness_from_rows_detailed(rows, ["c2"], 2, lambda_consistency=0.35)
        arr = np.array(list(st["c2"]["s_per_opp"].values()))
        self.assertAlmostEqual(st["c2"]["F"], float(arr.mean() - 0.35 * arr.std()), places=6)

    def test_consistency_penalty_favors_stable_matchups(self):
        # Same mean (0.5): c1 draws both opponents (std 0) vs c2 wins+loses
        # (std 0.35). The stable candidate must carry the higher F.
        cons = deck_ga.fitness_from_rows_detailed(
            [self.R_C1_DRAW_REF0, self.R_C1_DRAW_REF1], ["c1"], 2)
        pol = deck_ga.fitness_from_rows_detailed(
            [self.R_C2_WIN_REF0, self.R_C2_LOSS_REF1], ["c2"], 2)
        self.assertAlmostEqual(
            float(np.mean(list(cons["c1"]["s_per_opp"].values()))),
            float(np.mean(list(pol["c2"]["s_per_opp"].values()))), places=6)
        self.assertGreater(cons["c1"]["F"], pol["c2"]["F"])

    def test_behavior_x_is_mean_turns(self):
        st = deck_ga.fitness_from_rows_detailed([self.R_C0_WIN_REF0], ["c0"], 1)
        self.assertEqual(st["c0"]["behavior_x"], 15)

    def test_behavior_y_composition(self):
        decks = {"mix": {"Creature A": 2, "Instant B": 2, "Mountain": 20},
                 "allcre": {"Creature A": 4, "Mountain": 20},
                 "allinst": {"Instant B": 4, "Mountain": 20}}
        st = deck_ga.fitness_from_rows_detailed(
            [], ["mix", "allcre", "allinst"], 0,
            decks=decks, card_meta=self.CARD_META)
        self.assertAlmostEqual(st["mix"]["behavior_y"], 0.5)
        self.assertAlmostEqual(st["allcre"]["behavior_y"], 0.0)
        self.assertAlmostEqual(st["allinst"]["behavior_y"], 1.0)

    def test_behavior_y_none_without_card_meta(self):
        st = deck_ga.fitness_from_rows_detailed([self.R_C0_WIN_REF0], ["c0"], 1)
        self.assertIsNone(st["c0"]["behavior_y"])

    def test_empty_candidate_is_incomplete(self):
        st = deck_ga.fitness_from_rows_detailed([self.R_C0_WIN_REF0], ["ghost"], 4)
        self.assertTrue(st["ghost"]["incomplete"])
        self.assertEqual(st["ghost"]["games"], 0)
        self.assertEqual(st["ghost"]["F"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
