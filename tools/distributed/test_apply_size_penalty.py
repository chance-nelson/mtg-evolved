#!/usr/bin/env python3
"""Hermetic test for the deck-size penalty migration (apply_size_penalty).

Builds a real-schema C2State DB, seeds an epoch whose candidates share identical
per-opponent scores (so their raw F is identical) but carry different deck
sizes, runs the migration, and checks that only oversized decks are damped
(candidates + archive), the config is switched on, a dry run writes nothing, and
the migration is idempotent and retunable (recomputed from opp_scores_json, not
compounded).

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import apply_size_penalty
from c2_core import C2State


class ApplySizePenaltyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="sizepen-"))
        self.state = C2State(self.tmp / "c2.db", self.tmp / "data")
        self.conn = self.state.conn
        self.conn.execute("PRAGMA foreign_keys=OFF")
        self._seed_epoch()

    def tearDown(self):
        self.conn.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _seed_epoch(self):
        cfg = {
            "name": "test-sizepen", "seed_decks": [], "pool": [],
            "fitness_lambda": 0.35,
            "archive_grid": [10, 10, 10], "spec": {},
            "breed_params": {}, "lexicase_epsilon": 0.04,
            "breed_strategy": "mesb-lexicase",
        }
        self.conn.execute(
            "INSERT INTO epochs(run_id, name, config_json, seed_decks_json, pool_json, "
            "status, current_generation, max_generations, created_at) "
            "VALUES(1, 'test-sizepen', ?, '[]', '[]', 'running', 3, 200, '2026-01-01T00:00:00')",
            (json.dumps(cfg),))
        self.epoch_id = self.conn.execute(
            "SELECT last_insert_rowid()").fetchone()[0]

        # name -> deck size. All share the same per-opponent scores (two 0.5
        # draws -> raw F = 0.5), so only deck size differentiates them.
        scores = json.dumps({"ref0": 0.5, "ref1": 0.5})
        for i, (name, size) in enumerate(
                [("big", 80), ("mid", 70), ("small", 65)]):
            self.conn.execute(
                "INSERT INTO candidates(run_id, gen_id, name, deck_file, deck_hash, "
                "fitness_F, opp_scores_json) VALUES(1, 1, ?, 'x.dck', 'h', 0.5, ?)",
                (name, scores))
            cand_id = self.conn.execute(
                "SELECT last_insert_rowid()").fetchone()[0]
            self.conn.execute(
                "INSERT INTO cards(cand_id, card_name, count, is_land) VALUES(?,?,?,1)",
                (cand_id, "Mountain", size))
            self.conn.execute(
                "INSERT INTO archive_members(epoch_id, cell_x, cell_y, cell_z, cand_id, "
                "name, behavior_x, behavior_y, fitness_F, updated_at) "
                "VALUES(?,?,?,?,?,?,0.5,0.5,0.5, '2026-01-01T00:00:00')",
                (self.epoch_id, i, 0, 0, cand_id, name))
        self.conn.commit()

    def _cand_f(self, name):
        return self.conn.execute(
            "SELECT fitness_F FROM candidates WHERE name=?", (name,)).fetchone()[0]

    def _arch_f(self, name):
        return self.conn.execute(
            "SELECT fitness_F FROM archive_members WHERE epoch_id=? AND name=?",
            (self.epoch_id, name)).fetchone()[0]

    def _cfg(self):
        return json.loads(self.conn.execute(
            "SELECT config_json FROM epochs WHERE epoch_id=?",
            (self.epoch_id,)).fetchone()[0])

    def test_rejects_new_scoring_without_corrupting_rankings(self):
        cfg = self._cfg()
        cfg["fitness_model"] = "downside"
        self.conn.execute("UPDATE epochs SET config_json=? WHERE epoch_id=?",
                          (json.dumps(cfg), self.epoch_id))
        with self.assertRaisesRegex(SystemExit, "does not support"):
            apply_size_penalty.apply_size_penalty(
                self.conn, self.epoch_id, k=0.015, target=70)
        self.assertEqual(self._cand_f("big"), 0.5)

    def test_only_oversized_damped(self):
        summary = apply_size_penalty.apply_size_penalty(
            self.conn, self.epoch_id, k=0.015, target=70)
        self.assertEqual(summary["penalized"], 1)            # only "big" is >70
        # big: 0.5 - 0.015*(80-70) = 0.35; mid (70) and small (65) untouched.
        self.assertAlmostEqual(self._cand_f("big"), 0.35, places=6)
        self.assertAlmostEqual(self._cand_f("mid"), 0.5, places=6)
        self.assertAlmostEqual(self._cand_f("small"), 0.5, places=6)
        # archive mirrors the candidate change.
        self.assertAlmostEqual(self._arch_f("big"), 0.35, places=6)
        self.assertAlmostEqual(self._arch_f("mid"), 0.5, places=6)
        self.assertAlmostEqual(self._arch_f("small"), 0.5, places=6)

    def test_config_switched_on(self):
        apply_size_penalty.apply_size_penalty(
            self.conn, self.epoch_id, k=0.015, target=70)
        cfg = self._cfg()
        self.assertEqual(cfg["size_penalty_k"], 0.015)
        self.assertEqual(cfg["size_penalty_target"], 70)

    def test_dry_run_writes_nothing(self):
        summary = apply_size_penalty.apply_size_penalty(
            self.conn, self.epoch_id, k=0.015, target=70, dry_run=True)
        self.assertTrue(summary["dry_run"])
        self.assertEqual(summary["penalized"], 1)
        self.assertAlmostEqual(self._cand_f("big"), 0.5, places=6)   # unchanged
        self.assertAlmostEqual(self._arch_f("big"), 0.5, places=6)
        self.assertNotIn("size_penalty_k", self._cfg())

    def test_idempotent_and_retunable(self):
        apply_size_penalty.apply_size_penalty(self.conn, self.epoch_id, k=0.015, target=70)
        apply_size_penalty.apply_size_penalty(self.conn, self.epoch_id, k=0.015, target=70)
        # Second identical run recomputes from opp_scores -> same 0.35, not 0.20.
        self.assertAlmostEqual(self._cand_f("big"), 0.35, places=6)
        # Retune to a larger k: 0.5 - 0.03*10 = 0.20 (recomputed, not compounded).
        apply_size_penalty.apply_size_penalty(self.conn, self.epoch_id, k=0.03, target=70)
        self.assertAlmostEqual(self._cand_f("big"), 0.20, places=6)
        self.assertEqual(self._cfg()["size_penalty_k"], 0.03)


if __name__ == "__main__":
    unittest.main(verbosity=2)
