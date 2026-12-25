#!/usr/bin/env python3
"""PLAN.md §3.3/§1.1: the MAP-Elites (MESB) archive — cell binning, sliding
percentile boundaries, best-per-cell incumbent replacement.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deck_ga


class MESBArchiveTest(unittest.TestCase):
    """PLAN.md §1.1: the 2D behavioural archive, sliding boundaries, and
    best-per-cell incumbent replacement."""

    def _archive(self, grid=(2, 2), points=None):
        a = deck_ga.MESBArchive(grid_shape=grid)
        a.recalibrate(points if points is not None else
                      [(0, 0), (10, 10), (5, 5), (2, 8), (8, 2)])
        return a

    def test_insert_before_calibration_fails(self):
        a = deck_ga.MESBArchive(grid_shape=(2, 2))
        self.assertFalse(a.try_insert("x", 0.5, 5.0, 5.0))
        self.assertEqual(len(a), 0)

    def test_locate_cell_corners(self):
        a = self._archive()
        self.assertEqual(a.locate_cell(0.0, 0.0), (0, 0))
        self.assertEqual(a.locate_cell(10.0, 10.0), (1, 1))

    def test_replace_only_on_strictly_higher_F(self):
        a = self._archive()
        a.try_insert("low", 0.3, 0.0, 0.0)
        a.try_insert("higher", 0.6, 0.0, 0.0)
        a.try_insert("lower", 0.1, 0.0, 0.0)
        self.assertEqual(a.incumbents()[0]["name"], "higher")

    def test_distinct_cells_coexist(self):
        a = self._archive()
        a.try_insert("aggro", 0.7, 0.0, 0.0)
        a.try_insert("control", 0.5, 10.0, 10.0)
        self.assertEqual({i["name"] for i in a.incumbents()}, {"aggro", "control"})

    def test_recalibrate_rebins_without_losing_separated_elites(self):
        a = self._archive(points=[(0, 0), (10, 10), (5, 5)])
        a.try_insert("a", 0.7, 0.0, 0.0)
        a.try_insert("b", 0.6, 10.0, 10.0)
        # A similar distribution keeps the two extremes in distinct cells.
        a.recalibrate([(0, 0), (10, 10), (5, 5), (1, 1), (9, 9)])
        self.assertEqual({i["name"] for i in a.incumbents()}, {"a", "b"})

    def test_recalibrate_leaves_a_consistent_archive(self):
        a = self._archive(points=[(0, 0), (10, 10), (5, 5)])
        a.try_insert("a", 0.7, 0.0, 0.0)
        a.try_insert("b", 0.6, 10.0, 10.0)
        a.recalibrate([(4, 4), (6, 6), (5, 5)])  # tight new range
        for inc in a.incumbents():
            cell = a.locate_cell(*inc["coords"])
            self.assertEqual(a.cells[cell]["name"], inc["name"])
        self.assertLessEqual(len(a), 4)

    def test_sliding_boundaries_track_distribution(self):
        a = deck_ga.MESBArchive(grid_shape=(2, 2))
        a.recalibrate([(0, 0), (1, 1), (0.5, 0.5)])
        low = sum(a.bounds[0]) / len(a.bounds[0])
        a.recalibrate([(100, 100), (101, 101), (100.5, 100.5)])
        high = sum(a.bounds[0]) / len(a.bounds[0])
        self.assertGreater(high, low)

    def test_3d_archive_bins_and_locates(self):
        # Color-entropy epoch: a third axis (color spread) on top of pacing +
        # composition. Coordinates are 3-tuples; cells key by (x, y, z).
        a = deck_ga.MESBArchive(grid_shape=(2, 2, 2))
        pts = [(0, 0, 0), (10, 10, 2.3), (5, 5, 1.0), (2, 8, 0.4), (8, 2, 1.8)]
        a.recalibrate(pts)
        self.assertEqual(a.n_dim, 3)
        self.assertEqual(len(a.bounds), 3)
        self.assertEqual(a.locate_cell(0.0, 0.0, 0.0), (0, 0, 0))
        self.assertEqual(a.locate_cell(10.0, 10.0, 2.3), (1, 1, 1))
        # A 2-D coordinate list is a dimensionality mismatch -> no cell.
        self.assertIsNone(a.locate_cell(5.0, 5.0))
        self.assertFalse(a.try_insert("x", 0.5, 5.0, 5.0))
        # 3-D inserts land in the right cells; coords round-trip.
        self.assertTrue(a.try_insert("mono", 0.4, 2.0, 8.0, 0.4))
        self.assertTrue(a.try_insert("gold", 0.6, 8.0, 2.0, 1.8))
        self.assertEqual({i["name"] for i in a.incumbents()}, {"mono", "gold"})
        for inc in a.incumbents():
            self.assertEqual(len(inc["coords"]), 3)
        # coords_from reads behavior_x/y/z off a fitness stats entry.
        self.assertEqual(
            a.coords_from({"behavior_x": 2.0, "behavior_y": 8.0,
                           "behavior_z": 0.4}),
            (2.0, 8.0, 0.4))
        # A missing z axis yields None for a 3-D archive.
        self.assertIsNone(
            a.coords_from({"behavior_x": 2.0, "behavior_y": 8.0,
                           "behavior_z": None}))

    def test_simulated_generation_sequence_bounded(self):
        a = self._archive()
        rng = random.Random(1)
        for gen in range(5):
            for i in range(6):
                a.try_insert(f"g{gen}_c{i}", rng.random(),
                             rng.uniform(0, 10), rng.uniform(0, 10))
        self.assertLessEqual(len(a), 4)  # at most grid_shape[0] * grid_shape[1]
        for inc in a.incumbents():
            self.assertGreaterEqual(inc["F"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
