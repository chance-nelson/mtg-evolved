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

    def test_downside_fitness_weights_opponents_equally(self):
        rows = [self.R_C2_WIN_REF0] * 3 + [self.R_C2_LOSS_REF1]
        stat = deck_ga.fitness_from_rows_detailed(
            rows, ["c2"], 4, fitness_model="downside")["c2"]
        self.assertEqual(stat["s_per_opp"], {"ref0": 1.0, "ref1": 0.0})
        self.assertAlmostEqual(stat["F"], 0.5 - 0.25 * 0.25)
        self.assertEqual(stat["fitness"], stat["F"])

    def test_downside_fitness_never_penalizes_a_better_matchup(self):
        def row(opp, winner):
            return f"m,0,c,{opp},1,0,{winner},10,0,0,15,15,true,0,,,h"

        baseline = [row(f"ref{i}", "") for i in range(21)]
        improved = baseline[:-1] + [row("ref20", "c")]
        before = deck_ga.fitness_from_rows_detailed(
            baseline, ["c"], 21, fitness_model="downside")["c"]
        after = deck_ga.fitness_from_rows_detailed(
            improved, ["c"], 21, fitness_model="downside")["c"]
        self.assertAlmostEqual(before["F"], 0.5)
        self.assertAlmostEqual(after["F"], 0.5 + 0.5 / 21)
        self.assertGreater(after["F"], before["F"])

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


class ColorEntropyTest(unittest.TestCase):
    """Shannon entropy (bits) of the colored mana-pip distribution — the
    third MESB behaviour axis (colour spread: mono- -> multi-colour)."""

    # Minimal card_meta: color_entropy reads only manaCost.
    META = {
        "Red": {"manaCost": "{R}"},
        "Blue": {"manaCost": "{U}"},
        "White": {"manaCost": "{W}"},
        "Black": {"manaCost": "{B}"},
        "Green": {"manaCost": "{G}"},
        "Colorless": {"manaCost": "{4}"},
        "Land": {"manaCost": ""},
    }

    def _h(self, counts):
        return deck_ga.color_entropy(counts, self.META)

    def test_mono_color_is_zero(self):
        self.assertAlmostEqual(self._h({"Red": 20}), 0.0)

    def test_balanced_two_color_is_one(self):
        self.assertAlmostEqual(self._h({"Red": 10, "Blue": 10}), 1.0)

    def test_balanced_three_color(self):
        self.assertAlmostEqual(
            self._h({"Red": 10, "Blue": 10, "White": 10}), float(np.log2(3)), places=6)

    def test_balanced_five_color(self):
        self.assertAlmostEqual(
            self._h({"Red": 4, "Blue": 4, "White": 4, "Black": 4, "Green": 4}),
            float(np.log2(5)), places=6)

    def test_tiny_splash_is_small_not_a_full_step(self):
        # 19 mono + 1 off-color: p=(0.95, 0.05) -> H ~= 0.29, well under 1.0.
        h = self._h({"Red": 19, "Blue": 1})
        self.assertGreater(h, 0.0)
        self.assertLess(h, 0.5)

    def test_weighted_by_copy_count(self):
        # 2x red (1 pip each) + 1x blue -> p=(2/3, 1/3).
        expected = -(2 / 3 * np.log2(2 / 3) + 1 / 3 * np.log2(1 / 3))
        self.assertAlmostEqual(self._h({"Red": 2, "Blue": 1}), float(expected), places=6)

    def test_colorless_land_and_empty_are_zero(self):
        self.assertAlmostEqual(self._h({"Colorless": 20}), 0.0)
        self.assertAlmostEqual(self._h({"Land": 20}), 0.0)
        self.assertAlmostEqual(self._h({}), 0.0)


class SizePenaltyTest(unittest.TestCase):
    """Deck-size pressure: ``F -= k * max(0, deck_size - target)``. Decks at or
    below the target are untouched; oversized decks are damped so size stops
    being a free win. Default ``k=0`` leaves F unchanged (legacy behaviour)."""

    # Two candidates that play identically (draw both opponents, life tied), so
    # their raw F is the same and only deck size differs.
    R_BIG_0 = "big-vs-ref0,0,big,ref0,222,,,12,300,20000,15,15,true,0,,,h2"
    R_BIG_1 = "big-vs-ref1,1,big,ref1,333,,,14,300,20000,15,15,true,0,,,h3"
    R_SMALL_0 = "small-vs-ref0,0,small,ref0,222,,,12,300,20000,15,15,true,0,,,h2"
    R_SMALL_1 = "small-vs-ref1,1,small,ref1,333,,,14,300,20000,15,15,true,0,,,h3"
    ROWS = [R_BIG_0, R_BIG_1, R_SMALL_0, R_SMALL_1]
    DECKS = {"big": {"Mountain": 80}, "small": {"Mountain": 65}}

    def test_no_penalty_by_default(self):
        # Default k=0: an 80-card and a 65-card deck both keep the raw F of 0.5.
        st = deck_ga.fitness_from_rows_detailed(
            self.ROWS, ["big", "small"], 2, decks=self.DECKS)
        self.assertAlmostEqual(st["big"]["F"], 0.5, places=6)
        self.assertAlmostEqual(st["small"]["F"], 0.5, places=6)

    def test_oversized_deck_damped(self):
        st = deck_ga.fitness_from_rows_detailed(
            self.ROWS, ["big", "small"], 2, decks=self.DECKS,
            size_penalty_k=0.015, size_penalty_target=70)
        # big: 80 cards -> 0.5 - 0.015*10 = 0.35; small: 65 -> untouched 0.5.
        self.assertAlmostEqual(st["big"]["F"], 0.5 - 0.015 * 10, places=6)
        self.assertAlmostEqual(st["small"]["F"], 0.5, places=6)
        self.assertLess(st["big"]["F"], st["small"]["F"])

    def test_deck_at_target_not_penalized(self):
        rows = ["c-vs-ref0,0,c,ref0,222,,,12,300,20000,15,15,true,0,,,h2"]
        st = deck_ga.fitness_from_rows_detailed(
            rows, ["c"], 1, decks={"c": {"Mountain": 70}},
            size_penalty_k=0.015, size_penalty_target=70)
        self.assertAlmostEqual(st["c"]["F"], 0.5, places=6)

    def test_penalty_skipped_without_decks(self):
        # No deck list -> size unknown -> no penalty even with k>0.
        st = deck_ga.fitness_from_rows_detailed(
            [self.R_BIG_0, self.R_BIG_1], ["big"], 2, size_penalty_k=0.015)
        self.assertAlmostEqual(st["big"]["F"], 0.5, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
