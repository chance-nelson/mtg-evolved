#!/usr/bin/env python3
"""Tests for the deck GA tracking database (tools/deck_ga_db.py).

Run: python3 tools/test_deck_ga_db.py
"""

from __future__ import annotations

import io
import json
import sqlite3
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deck_ga_db
from deck_ga_db import GARunDB, deck_hash, parse_result_row


class Args:
    """Stand-in for the driver's argparse.Namespace."""
    seed = 20260101
    agent = "v0"
    population = 2
    games = 1
    threads = 4
    max_turns = 50
    deck_size = 60
    land_ratio = 0.4
    budget = 0.9
    elites = 1
    mutations = 2


LANDS = {"Forest", "Mountain", "Plains", "Island", "Swamp", "Wastes"}

DECK_A = {"Lightning Bolt": 4, "Forest": 20, "Mountain": 4}
DECK_B = {"Counterspell": 3, "Island": 24}

# 17-field results.csv rows: win, loss, draw (winnerSeat/winnerBot empty).
ROW_WIN = "g0_c0,0,g0_c0,ref0,123,0,g0_c0,15,320,42000,20,-3,true,0,,,hash-win"
ROW_LOSS = "g0_c0,0,g0_c0,ref1,456,1,ref1,16,360,6700,22,16,true,0,,,hash-loss"
ROW_DRAW = "g0_c0,1,g0_c0,ref0,789,,,18,400,30000,,,true,0,timeout(900s),,hash-draw"


def make_db(tmp: Path) -> GARunDB:
    db = GARunDB(tmp / "ga.db")
    db.open_run(
        tmp / "run", args=Args(), engine_root=Path("/engine"),
        pool=[Path("/pool/ref0.dck"), Path("/pool/ref1.dck")],
        seed_decks=["seedA.dck"], land_target=24,
    )
    return db


class SchemaTest(unittest.TestCase):
    def test_schema_is_idempotent_and_shared(self):
        """One database file, many runs: reopening never loses rows."""
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            db = make_db(tmp)
            run1 = db.run_id
            db.close()

            db2 = GARunDB(tmp / "ga.db")  # reopen — schema already present
            self.assertEqual(
                db2.conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0],
                deck_ga_db.SCHEMA_VERSION,
            )
            run2 = db2.open_run(
                tmp / "run2", args=Args(), engine_root=Path("/engine"),
                pool=[Path("/pool/ref0.dck")], seed_decks=["seedB.dck"], land_target=24,
            )
            self.assertEqual((run1, run2), (1, 2))  # both runs live in ONE file
            self.assertEqual(
                db2.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0], 2
            )
            db2.close()


class CandidateTest(unittest.TestCase):
    def test_candidate_cards_and_summary(self):
        with tempfile.TemporaryDirectory() as td:
            db = make_db(Path(td))
            gen = db.start_generation(0, games_planned=4)
            a = db.add_candidate(gen, "g0_c0", DECK_A, Path("a.dck"), lands=LANDS,
                                 is_seed=True, parent_a="seed:a.dck")
            b = db.add_candidate(gen, "g0_c1", DECK_B, Path("b.dck"), lands=LANDS,
                                 parent_a="g0_c0", ops=["swap(A->B)"])
            db.record_evaluation(a, {"fitness": 1.0, "wins": 2, "losses": 0, "draws": 0,
                                     "games": 2, "incomplete": False})
            db.record_evaluation(b, {"fitness": 0.0, "wins": 0, "losses": 2, "draws": 0,
                                     "games": 2, "incomplete": False})
            db.set_gen_best(gen, a)

            cards = db.conn.execute(
                "SELECT card_name, count, is_land FROM cards WHERE cand_id=? ORDER BY card_name",
                (a,)).fetchall()
            self.assertEqual(cards, [("Forest", 20, 1), ("Lightning Bolt", 4, 0), ("Mountain", 4, 1)])

            summary = db.conn.execute(
                "SELECT best_fitness, mean_fitness, wins, losses FROM gen_summary").fetchone()
            self.assertEqual(summary, (1.0, 0.5, 2, 2))

            row = db.conn.execute(
                "SELECT is_seed, parent_a, mutation_ops, deck_hash FROM candidates WHERE cand_id=?",
                (b,)).fetchone()
            self.assertEqual(row[0], 0)  # a child, not a seed
            self.assertEqual(row[1], "g0_c0")
            self.assertEqual(json.loads(row[2]), ["swap(A->B)"])
            self.assertEqual(row[3], deck_hash(DECK_B))
            db.close()

    def test_candidate_cost_is_stored_and_optional(self):
        from card_prices import deck_cost
        import gzip
        with tempfile.TemporaryDirectory() as td:
            dump = Path(td) / "oracle.jsonl.gz"
            recs = [
                {"name": "Lightning Bolt", "type_line": "Instant", "prices": {"usd": "1.50"}},
                {"name": "Mountain", "type_line": "Basic Land — Mountain", "prices": {"usd": "0.10"}},
                {"name": "Bonecrusher Giant // Stomp", "type_line": "Creature // Instant",
                 "prices": {"usd": None, "usd_foil": "3.00"}},
            ]
            with gzip.open(dump, "wt") as fp:
                fp.write("\n".join(json.dumps(r) for r in recs))
            from card_prices import load_prices
            prices = load_prices(dump)
            cost = deck_cost({"Lightning Bolt": 4, "Mountain": 20, "Bonecrusher Giant": 2,
                              "Mystery Card": 1}, prices)
            self.assertEqual(cost, (12.0, 1))  # 4*1.5 + 0 + 2*3.0; the unknown card is unpriced

            db = make_db(Path(td))
            gen = db.start_generation(0, games_planned=1)
            a = db.add_candidate(gen, "g0_c0", DECK_A, Path("a.dck"), lands=LANDS, cost=cost)
            b = db.add_candidate(gen, "g0_c1", DECK_B, Path("b.dck"), lands=LANDS)
            rows = dict(db.conn.execute(
                "SELECT cand_id, est_cost_usd FROM candidates").fetchall())
            self.assertEqual(rows[a], 12.0)
            self.assertIsNone(rows[b])
            db.close()

    def test_deck_hash_is_order_insensitive_and_content_sensitive(self):
        self.assertEqual(deck_hash({"A": 2, "B": 1}), deck_hash({"B": 1, "A": 2}))
        self.assertNotEqual(deck_hash({"A": 2}), deck_hash({"A": 3}))


class GameTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.db = make_db(self.tmp)
        self.gen = self.db.start_generation(0, games_planned=3)
        self.cand = self.db.add_candidate(self.gen, "g0_c0", DECK_A, Path("a.dck"), lands=LANDS)

    def tearDown(self):
        self.db.close()
        self._tmp.cleanup()

    def test_outcomes_seats_and_dedup(self):
        written = self.db.add_games(self.gen, [ROW_WIN, ROW_LOSS, ROW_DRAW],
                                    {"g0_c0": self.cand},
                                    [Path("/pool/ref0.dck"), Path("/pool/ref1.dck")])
        self.assertEqual(written, 3)
        rows = self.db.conn.execute(
            "SELECT opp_name, seed, seat, outcome, salvaged FROM games ORDER BY game_id").fetchall()
        self.assertEqual(rows, [
            ("ref0", 123, 0, "win", 0),
            ("ref1", 456, 0, "loss", 0),
            ("ref0", 789, 0, "draw", 0),
        ])
        # Re-adding the same games (a top-up retry) must not duplicate rows.
        self.db.add_games(self.gen, [ROW_WIN, ROW_LOSS, ROW_DRAW],
                          {"g0_c0": self.cand},
                          [Path("/pool/ref0.dck"), Path("/pool/ref1.dck")])
        self.assertEqual(self.db.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 3)

    def test_salvage_marks_rows_and_incomplete_candidates(self):
        self.db.add_games(self.gen, [ROW_WIN], {"g0_c0": self.cand},
                          [Path("/pool/ref0.dck")], salvaged=True)
        # Only 1 of the 3 planned games exists: the candidate is incomplete.
        incomplete = self.db.mark_incomplete_below(self.gen, expected_games=3)
        self.assertEqual(incomplete, ["g0_c0"])
        salvaged = self.db.conn.execute(
            "SELECT salvaged FROM games WHERE cand_id=?", (self.cand,)).fetchone()
        self.assertEqual(salvaged, (1,))  # the salvaged game is kept and marked
        row = self.db.conn.execute(
            "SELECT incomplete, fitness FROM candidates WHERE cand_id=?",
            (self.cand,)).fetchone()
        self.assertEqual(row, (1, None))  # fitness withheld until every game is in

    def test_short_row_is_skipped(self):
        self.assertIsNone(parse_result_row("too,few,fields"))
        parsed = parse_result_row(ROW_WIN.replace("g0_c0,0,", "g0_c0-vs-ref0,0,", 1))
        self.assertEqual(len(parsed), 17)
        self.assertEqual(parsed["matchup"], "g0_c0-vs-ref0")
        self.assertEqual(parsed["winnerBot"], "g0_c0")


class LineageAndChampionTest(unittest.TestCase):
    def test_lineage_walks_to_seed_and_champion_timeline(self):
        with tempfile.TemporaryDirectory() as td:
            db = make_db(Path(td))
            g0 = db.start_generation(0, 2)
            seed_cand = db.add_candidate(g0, "g0_c0", DECK_A, Path("a.dck"), lands=LANDS,
                                         is_seed=True, parent_a="seed:a.dck")
            g1 = db.start_generation(1, 2)
            db.add_candidate(g1, "g1_c0", DECK_B, Path("b.dck"), lands=LANDS,
                             parent_a="g0_c0", parent_b="g0_c0", ops=["swap(A->B)", "count+(B)"])
            db.add_champion_event(g0, seed_cand, 1.0)
            db.add_champion_event(g1, db.conn.execute(
                "SELECT cand_id FROM candidates WHERE name='g1_c0'").fetchone()[0], 0.75)

            out = io.StringIO()
            with redirect_stdout(out):
                deck_ga_db.lineage_query(db.conn, "g1_c0")
            text = out.getvalue()
            self.assertIn("g1_c0", text)
            self.assertIn("swap(A->B)", text)
            self.assertIn("g0_c0", text)  # walked back one generation
            self.assertIn("seed:a.dck", text)  # ... to the seed

            timeline = db.conn.execute(
                "SELECT generation, name, fitness FROM champion_timeline ORDER BY generation").fetchall()
            self.assertEqual(timeline, [(0, "g0_c0", 1.0), (1, "g1_c0", 0.75)])
            db.close()


class QueryCliTest(unittest.TestCase):
    def test_named_queries_and_run_listing(self):
        with tempfile.TemporaryDirectory() as td:
            db = make_db(Path(td))
            gen = db.start_generation(0, 2)
            cand = db.add_candidate(gen, "g0_c0", DECK_A, Path("a.dck"), lands=LANDS)
            db.record_evaluation(cand, {"fitness": 1.0, "wins": 2, "losses": 0, "draws": 0,
                                        "games": 2, "incomplete": False})
            db.add_games(gen, [ROW_WIN], {"g0_c0": cand}, [Path("/pool/ref0.dck")])
            db.set_gen_best(gen, cand)
            db.add_champion_event(gen, cand, 1.0)
            db.finish("complete")
            db.close()

            db_path = Path(td) / "ga.db"
            expectations = {
                ("trajectory", ()): "1.0",          # best fitness shows up
                ("champions", ()): "g0_c0",
                ("cards", ("g0_c0",)): "Lightning Bolt",
                ("games", ("g0_c0",)): "win",
                ("card-history", ("Forest",)): "g0_c0",
            }
            for (name, args), expected in expectations.items():
                buf = io.StringIO()
                with redirect_stdout(buf):
                    deck_ga_db.query(db_path, name, *args)
                self.assertIn(expected, buf.getvalue(), f"query {name} output")


if __name__ == "__main__":
    unittest.main(verbosity=2)