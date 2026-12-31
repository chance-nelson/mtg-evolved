#!/usr/bin/env python3
"""Hermetic tests for the epoch purge tool (purge_epochs).

Builds a real-schema C2State DB with three epochs — one target (run 1), one
kept (run 2), one running (run 3) — plus games, candidates, generations,
champion events, archive members, a candidate note, and epoch-scoped meta
keys. Checks that a purge removes exactly the target's rows (FK-safe, all
tables), keeps everything else, writes a backup, honours --dry-run, refuses
running or shared-run targets, and fails safely on a second run.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import shutil
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

# Importable from any cwd (e.g. `unittest discover` from the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parent))

import purge_epochs
from c2_core import C2State

SILENT = lambda *_: None  # noqa: E731


class PurgeEpochsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="purge-"))
        self.db = self.tmp / "c2.db"
        st = C2State(self.db, self.tmp / "data")
        c = st.conn
        # runs 1 (target), 2 (kept), 3 (running target)
        for rid in (1, 2, 3):
            c.execute("INSERT INTO runs(run_id, run_dir, started_at, seed, agent,"
                      " population, games_per_matchup, pool_json, seed_decks_json,"
                      " config_json) VALUES(?,?,?,?,1,'a',1,'{}','{}','{}')",
                      (rid, f"r{rid}", "2026-12-01T00:00:00Z", rid))
        # epochs: 1 target (run 1), 2 kept (run 2), 3 running (run 3)
        for eid, rid, status in ((1, 1, "stopped"), (2, 2, "stopped"),
                                 (3, 3, "running")):
            c.execute("INSERT INTO epochs(epoch_id, run_id, name, status,"
                      " config_json, seed_decks_json, pool_json,"
                      " max_generations, created_at)"
                      " VALUES(?,?,?,?, '{}', '[]', '[]', 10,"
                      " '2026-12-01T00:00:00Z')",
                      (eid, rid, f"e{eid}", status))
        # one generation + one candidate per run
        for rid in (1, 2, 3):
            c.execute("INSERT INTO generations(gen_id, run_id, idx, started_at)"
                      " VALUES(?,?,0,'2026-12-01T00:00:00Z')", (rid, rid))
            c.execute("INSERT INTO candidates(cand_id, run_id, gen_id, name,"
                      " deck_file, deck_hash) VALUES(?,?,?,'c0','d.dck','h')",
                      (rid, rid, rid))
        # games: run1 x2, run2 x1 (the UNIQUE(cand,opp,seed,index) constraint
        # means each row needs a distinct seed or index)
        for gid, rid, cand, seed, gidx in ((1, 1, 1, 7, 0), (2, 1, 1, 8, 1),
                                           (3, 2, 2, 7, 0)):
            c.execute("INSERT INTO games(game_id, run_id, gen_id, cand_id,"
                      " opp_name, seed, game_index)"
                      " VALUES(?,?,?,?, 'ref0', ?, ?)",
                      (gid, rid, rid, cand, seed, gidx))
        # champion events: runs 1 and 2
        for rid in (1, 2):
            c.execute("INSERT INTO champion_events(run_id, gen_id, cand_id,"
                      " fitness, at) VALUES(?,?,?,0.5,'2026-12-01T00:00:00Z')",
                      (rid, rid, rid))
        # work units: epoch 1 x2, epoch 2 x1
        for gid, eid in (("g1a", 1), ("g1b", 1), ("g2a", 2)):
            c.execute("INSERT INTO work_units(game_id, epoch_id, generation,"
                      " candidate, opp_name, seed, deck_a_json, deck_b_json,"
                      " agent, max_turns, timeout_sec, created_at)"
                      " VALUES(?, ?, 0, 'c0', 'ref0', 7, '{}', '{}', 'a', 50,"
                      " 600, '2026-12-01T00:00:00Z')", (gid, eid))
        for eid in (1, 2):
            c.execute("INSERT INTO matchup_races(epoch_id, generation, candidate,"
                      " opp_name, opp_index, queued, status)"
                      " VALUES(?, 0, 'c0', 'ref0', 0, 8, 'running')", (eid,))
        # archive members: epochs 1 and 2 (composite PK epoch/cell_x/cell_y)
        for eid in (1, 2):
            c.execute("INSERT INTO archive_members(epoch_id, cell_x, cell_y,"
                      " name, updated_at) VALUES(?, 0, 0, 'm',"
                      " '2026-12-01T00:00:00Z')", (eid,))
        # a candidate note on the target run's candidate
        c.execute("INSERT INTO candidate_notes(cand_id, nickname, updated_at)"
                  " VALUES(1, 'fav', '2026-12-01T00:00:00Z')")
        # deck cards for one candidate per run (cards FK -> candidates)
        for cand in (1, 2):
            c.execute("INSERT INTO cards(cand_id, card_name, count, is_land)"
                      " VALUES(?, 'Mountain', 1, 1)", (cand,))
        # meta keys: two epoch-1, one epoch-2, one unrelated
        for k, v in (("spec_race_1_2", "1"), ("spec_gen0_1_0", "0"),
                     ("spec_race_2_1", "1"), ("other_key", "x")):
            c.execute("INSERT INTO meta(key, value) VALUES(?, ?)", (k, v))
        c.commit()
        st.conn.close()  # purge opens its own connection

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _conn(self):
        return sqlite3.connect(str(self.db))

    def _counts(self, conn):
        out = {}
        for t in ("epochs", "runs", "work_units", "matchup_races", "games", "candidates",
                  "generations", "champion_events", "archive_members",
                  "candidate_notes", "cards", "meta"):
            out[t] = conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        return out

    def test_dry_run_writes_nothing(self):
        conn = self._conn()
        before = self._counts(conn)
        counts = purge_epochs.purge(conn, [1], dry_run=True, log=SILENT)
        self.assertEqual(counts["epochs"], 1)
        self.assertEqual(counts["work_units"], 2)
        self.assertEqual(counts["matchup_races"], 1)
        self.assertEqual(counts["games"], 2)
        self.assertEqual(counts["candidates"], 1)
        self.assertEqual(counts["generations"], 1)
        self.assertEqual(counts["cards"], 1)
        self.assertEqual(counts["meta"], 2)  # spec_race_1_2 + spec_gen0_1_0
        self.assertEqual(self._counts(conn), before)
        conn.close()

    def test_purge_removes_target_keeps_rest(self):
        conn = self._conn()
        purge_epochs.purge(conn, [1], log=SILENT)
        self.assertEqual([r[0] for r in conn.execute("SELECT epoch_id FROM epochs")], [2, 3])
        self.assertEqual([r[0] for r in conn.execute("SELECT run_id FROM runs")], [2, 3])
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM work_units").fetchone()[0], 1)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM matchup_races").fetchone()[0], 1)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 1)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0], 2)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM generations").fetchone()[0], 2)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM champion_events").fetchone()[0], 1)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM candidate_notes").fetchone()[0], 0)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM cards").fetchone()[0], 1)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM archive_members").fetchone()[0], 1)
        keys = sorted(r[0] for r in conn.execute("SELECT key FROM meta"))
        # schema_version is C2's own meta row and must survive the purge.
        self.assertEqual(keys, ["other_key", "schema_version", "spec_race_2_1"])
        conn.close()

    def test_backup_written(self):
        conn = self._conn()
        backup = str(self.tmp / "backup.db")
        purge_epochs.purge(conn, [1], backup=backup, log=SILENT)
        self.assertTrue(Path(backup).exists())
        bconn = sqlite3.connect(backup)
        # The backup predates the purge: all three epochs are still in it.
        self.assertEqual(bconn.execute("SELECT COUNT(*) FROM epochs").fetchone()[0], 3)
        bconn.close()
        conn.close()

    def test_refuses_running_epoch(self):
        conn = self._conn()
        with self.assertRaises(ValueError):
            purge_epochs.purge(conn, [3], log=SILENT)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM epochs").fetchone()[0], 3)
        conn.close()

    def test_refuses_shared_run(self):
        conn = self._conn()
        # Point the kept epoch (2) at the target's run (1): refuse.
        conn.execute("UPDATE epochs SET run_id=1 WHERE epoch_id=2")
        conn.commit()
        with self.assertRaises(ValueError):
            purge_epochs.purge(conn, [1], log=SILENT)
        self.assertEqual(conn.execute("SELECT COUNT(*) FROM epochs").fetchone()[0], 3)
        conn.close()

    def test_second_purge_is_safe_failure(self):
        conn = self._conn()
        purge_epochs.purge(conn, [1], log=SILENT)
        with self.assertRaises(ValueError):
            purge_epochs.purge(conn, [1], log=SILENT)
        conn.close()

    def test_purge_cleans_feature_rows(self):
        """Tournament/holdout/deck-eval rows referencing the target epoch go
        with it (including their match-lane series); unrelated user matches
        survive."""
        conn = self._conn()
        # a tournament on epoch 1 with one series (user_match 1 + game)
        conn.execute(
            "INSERT INTO tournaments(tournament_id, epoch_id, size,"
            " games_per_match, status, created_at)"
            " VALUES(1, 1, 4, 2, 'running', '2026-12-01T00:00:00Z')")
        conn.execute(
            "INSERT INTO user_matches(match_id, deck_a_name, deck_a_json,"
            " deck_b_name, deck_b_json, games, agent, max_turns, timeout_sec,"
            " kind, created_at)"
            " VALUES(1, 'a', '{}', 'b', '{}', 2, 'a', 50, 600, 'tournament',"
            " '2026-12-01T00:00:00Z')")
        conn.execute(
            "INSERT INTO tournament_matches(tournament_id, round, slot, seed_a,"
            " seed_b, cand_a, cand_b, match_id)"
            " VALUES(1, 1, 0, 1, 2, 1, 2, 1)")
        conn.execute(
            "INSERT INTO match_games(game_id, match_id, game_index, candidate,"
            " opp_name, seed, deck_a_json, deck_b_json, agent, max_turns,"
            " timeout_sec, created_at)"
            " VALUES('m1-g0', 1, 0, 'a', 'b', 7, '{}', '{}', 'a', 50, 600,"
            " '2026-12-01T00:00:00Z')")
        # a holdout run on epoch 1 with its own series (user_match 2)
        conn.execute(
            "INSERT INTO holdout_runs(run_row_id, epoch_id, cand_id,"
            " holdout_name, match_id, games, created_at)"
            " VALUES(1, 1, 1, 'H', 2, 2, '2026-12-01T00:00:00Z')")
        conn.execute(
            "INSERT INTO holdout_schedules(epoch_id, generation, cand_id)"
            " VALUES(1, 10, 1)")
        conn.execute(
            "INSERT INTO user_matches(match_id, deck_a_name, deck_a_json,"
            " deck_b_name, deck_b_json, games, agent, max_turns, timeout_sec,"
            " kind, created_at)"
            " VALUES(2, 'a', '{}', 'H', '{}', 2, 'a', 50, 600, 'holdout',"
            " '2026-12-01T00:00:00Z')")
        conn.execute(
            "INSERT INTO match_games(game_id, match_id, game_index, candidate,"
            " opp_name, seed, deck_a_json, deck_b_json, agent, max_turns,"
            " timeout_sec, created_at)"
            " VALUES('m2-g0', 2, 0, 'a', 'H', 7, '{}', '{}', 'a', 50, 600,"
            " '2026-12-01T00:00:00Z')")
        # a deck eval pointing at epoch 1 (as reference)
        conn.execute(
            "INSERT INTO deck_evals(eval_id, deck_name, ref_epoch_id,"
            " eval_epoch_id, games_per_matchup, created_at)"
            " VALUES(1, 'd', 1, 2, 4, '2026-12-01T00:00:00Z')")
        # an unrelated user match that must survive
        conn.execute(
            "INSERT INTO user_matches(match_id, deck_a_name, deck_a_json,"
            " deck_b_name, deck_b_json, games, agent, max_turns, timeout_sec,"
            " kind, created_at)"
            " VALUES(3, 'x', '{}', 'y', '{}', 2, 'a', 50, 600, 'user',"
            " '2026-12-01T00:00:00Z')")
        conn.commit()

        counts = purge_epochs.purge(conn, [1], log=SILENT)
        for table in ("deck_evals", "holdout_runs", "holdout_schedules", "tournament_matches",
                      "tournaments"):
            self.assertEqual(conn.execute(
                f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0, table)
        self.assertEqual([r[0] for r in conn.execute(
            "SELECT match_id FROM match_games")], [])
        self.assertEqual([r[0] for r in conn.execute(
            "SELECT match_id FROM user_matches")], [3])
        # the dry-run count of user_matches must have included the two series
        self.assertGreaterEqual(counts.get("user_matches", 0), 2)
        conn.close()


if __name__ == "__main__":
    unittest.main()