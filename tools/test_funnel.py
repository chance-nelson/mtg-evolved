#!/usr/bin/env python3
"""PLAN.md §3.7: the two-stage racing funnel's pure pieces — the Hoeffding
UCB bound, the race checkpoint built on it, and the schema-v2 migration
(additive, versioned, idempotent, upgrades a v1-shaped database in place).

The C2-side staging (stage columns, phase tracking, gate-driven enqueue) is
exercised end-to-end in tools/distributed/test_distributed.py.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "distributed"))

import deck_ga
from c2_core import C2State


class HoeffdingUcbTest(unittest.TestCase):
    """PLAN.md §3: the Stage-1 racing gate's upper confidence bound."""

    def test_empty_scores_are_optimistic(self):
        self.assertEqual(deck_ga.hoeffding_ucb([]), 1.0)

    def test_ucb_is_at_least_the_mean(self):
        scores = [0.1, 0.2, 0.15]
        mean = sum(scores) / len(scores)
        self.assertGreaterEqual(deck_ga.hoeffding_ucb(scores), mean)

    def test_more_samples_narrow_the_bound(self):
        self.assertLess(deck_ga.hoeffding_ucb([0.2] * 100),
                        deck_ga.hoeffding_ucb([0.2] * 4))

    def test_higher_confidence_widens_the_bound(self):
        scores = [0.2] * 10
        self.assertGreater(deck_ga.hoeffding_ucb(scores, confidence=0.99),
                           deck_ga.hoeffding_ucb(scores, confidence=0.90))

    def test_bound_is_capped_at_one(self):
        self.assertLessEqual(deck_ga.hoeffding_ucb([1.0], confidence=0.999), 1.0)


class RaceCheckpointTest(unittest.TestCase):
    """PLAN.md §3.7: the racing decision built on the UCB bound."""

    def test_no_incumbent_always_races(self):
        self.assertTrue(deck_ga.race_checkpoint([0.0], None))

    def test_clear_loser_is_culled(self):
        # 40 losses: the bound sits far below a strong incumbent.
        self.assertFalse(deck_ga.race_checkpoint([0.1] * 40, 0.85))

    def test_few_samples_keep_a_marginal_deck_racing(self):
        # Four games -> a wide bound: sampling noise alone never culls.
        self.assertTrue(deck_ga.race_checkpoint([0.5] * 4, 0.85))

    def test_confidence_moves_the_cutoff(self):
        scores = [0.4] * 10
        self.assertTrue(deck_ga.race_checkpoint(scores, 0.75, confidence=0.99))
        self.assertFalse(deck_ga.race_checkpoint(scores, 0.75, confidence=0.50))


class MigrationTest(unittest.TestCase):
    """PLAN.md §3.7/§8 + spec §2.3: the schema migrations are additive and
    versioned, idempotent across reconnects, and upgrade a v1-shaped database
    in place with no data loss."""

    def _cols(self, state, table):
        return {r[1] for r in state.conn.execute(f"PRAGMA table_info({table})")}

    def test_reconnect_is_idempotent(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "c2.db"
            s1 = C2State(db, Path(td) / "data", implemented_names=set())
            s1.conn.close()
            s2 = C2State(db, Path(td) / "data", implemented_names=set())
            self.assertEqual(
                s2.conn.execute(
                    "SELECT value FROM meta WHERE key='schema_version'").fetchone()[0],
                "5")
            self.assertIn("stage", self._cols(s2, "work_units"))
            self.assertIn("key_id", self._cols(s2, "work_units"))
            self.assertIn("fitness_F", self._cols(s2, "candidates"))
            tables = {r[0] for r in s2.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertIn("gauntlet_state", tables)
            s2.conn.close()

    def test_v1_database_upgrades_in_place(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "c2.db"
            s = C2State(db, Path(td) / "data", implemented_names=set())
            # Tear the v2 additions back down to simulate a v1 database.
            s.conn.execute("ALTER TABLE work_units DROP COLUMN stage")
            s.conn.execute("ALTER TABLE candidates DROP COLUMN fitness_F")
            s.conn.execute("DROP TABLE archive_members")
            s.conn.execute("DROP TABLE generation_funnel")
            s.conn.execute("DROP TABLE gauntlet_state")
            s.conn.execute("UPDATE meta SET value='1' WHERE key='schema_version'")
            s.conn.commit()
            s.conn.close()

            s2 = C2State(db, Path(td) / "data", implemented_names=set())
            self.assertIn("stage", self._cols(s2, "work_units"))
            self.assertIn("fitness_F", self._cols(s2, "candidates"))
            tables = {r[0] for r in s2.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertIn("archive_members", tables)
            self.assertIn("generation_funnel", tables)
            self.assertIn("gauntlet_state", tables)
            self.assertIn("api_keys", tables)
            self.assertIn("key_client_stats", tables)
            self.assertEqual(
                s2.conn.execute(
                    "SELECT value FROM meta WHERE key='schema_version'").fetchone()[0],
                "5")
            s2.conn.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
