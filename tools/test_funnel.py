#!/usr/bin/env python3
"""PLAN.md §3.7: the two-stage racing funnel's pure pieces — the F estimate and
its racing bounds (cull / precision margin), and the schema-v2 migration
(additive, versioned, idempotent, upgrades a v1-shaped database in place).

The C2-side staging (stage columns, phase tracking, gate-driven enqueue) is
exercised end-to-end in tools/distributed/test_distributed.py.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "distributed"))

import deck_ga
from matchup_stats import matchup_confidence
from c2_core import C2State


def _stat(per_opp_games: dict[str, list[float]], size_penalty: float = 0.0) -> dict:
    """A fitness_from_rows_detailed-shaped entry built from per-game scores."""
    return {
        "s_games": [g for v in per_opp_games.values() for g in v],
        "s_per_opp": {o: sum(v) / len(v) for o, v in per_opp_games.items()},
        "s_n_per_opp": {o: len(v) for o, v in per_opp_games.items()},
        "size_penalty": size_penalty,
    }


def _inc(F: float, games: int | None = None) -> dict:
    return {"F": F, "meta": {"games": games} if games else {"cand_id": 1}}


class MatchupConfidenceTest(unittest.TestCase):
    def test_empty_and_extreme_scores(self):
        self.assertEqual(matchup_confidence([]), {
            "status": "inconclusive", "mean": None, "lower": 0.0,
            "upper": 1.0, "pairs": 0,
        })
        n = 20
        edge = (0.05 / (n + 1)) ** (1 / n)
        win = matchup_confidence([1.0] * n)
        loss = matchup_confidence([0.0] * n)
        self.assertAlmostEqual(win["lower"], edge)
        self.assertEqual(win["upper"], 1.0)
        self.assertEqual(win["status"], "advantage")
        self.assertAlmostEqual(loss["upper"], 1 - edge)
        self.assertEqual(loss["lower"], 0.0)
        self.assertEqual(loss["status"], "disadvantage")
        self.assertEqual(win["pairs"], n)

    def test_draw_and_fractional_scores(self):
        draw = matchup_confidence([0.5])
        expected_lower = (1 - math.sqrt(1 - 4 * (math.pi * 0.05 / 8) ** 2)) / 2
        self.assertAlmostEqual(draw["lower"], expected_lower)
        self.assertAlmostEqual(draw["upper"], 1 - expected_lower)
        self.assertEqual(draw["status"], "inconclusive")
        scores = [0.25, 0.5, 0.75] * 100
        result = matchup_confidence(scores)
        self.assertEqual(result["mean"], 0.5)
        self.assertEqual(result["status"], "inconclusive")
        self.assertAlmostEqual(result["lower"], 1 - result["upper"])
        self.assertEqual(result, matchup_confidence(scores))

    def test_confidence_and_advantage_parameters(self):
        scores = [1.0] * 20
        low = matchup_confidence(scores, confidence=0.8)
        high = matchup_confidence(scores, confidence=0.99)
        self.assertGreater(low["lower"], high["lower"])
        self.assertEqual(matchup_confidence(scores, advantage=0.5)["status"],
                         "inconclusive")
        margin = low["lower"] - 0.5
        self.assertEqual(0.5 + margin, low["lower"])
        self.assertEqual(matchup_confidence(scores, confidence=0.8,
                                            advantage=margin)["status"],
                         "inconclusive")

    def test_numeric_extremes(self):
        for scores in ([0.0] * 10000, [1.0] * 10000,
                       [0.5] * 10000, [5e-324, 0.0]):
            with self.subTest(first=scores[0]):
                result = matchup_confidence(scores, confidence=1 - 2**-53)
                self.assertTrue(0 <= result["lower"] <= result["mean"]
                                <= result["upper"] <= 1)

    def test_invalid_inputs(self):
        for scores in ([float("nan")], [float("inf")], [-0.01], [1.01]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                matchup_confidence(scores)
        for scores in ([True], ["0.5"], None, (0.5,)):
            with self.subTest(scores=scores), self.assertRaises(TypeError):
                matchup_confidence(scores)
        for kwargs in ({"confidence": 0}, {"confidence": 1},
                       {"confidence": float("nan")}, {"advantage": -0.01},
                       {"advantage": 0.51}, {"advantage": float("inf")}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                matchup_confidence([], **kwargs)
        for kwargs in ({"confidence": True}, {"advantage": "0.02"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(TypeError):
                matchup_confidence([], **kwargs)

    def test_optional_look_bernoulli_exact(self):
        # Track the exact fair-coin mass that first excludes its true mean.
        active = {0: 1.0}
        crossed = 0.0
        for n in range(1, 61):
            next_active = {}
            for successes, mass in active.items():
                for s in (successes, successes + 1):
                    result = matchup_confidence([1.0] * s + [0.0] * (n - s),
                                                confidence=0.8)
                    if not result["lower"] <= 0.5 <= result["upper"]:
                        crossed += mass / 2
                    else:
                        next_active[s] = next_active.get(s, 0.0) + mass / 2
            active = next_active
        self.assertGreater(crossed, 0.0)
        self.assertLessEqual(crossed, 0.2)


class RacingBoundsTest(unittest.TestCase):
    """The racing stop rules: cull on a clearly-worse F, stop at a +/- margin."""

    LAM = 0.35

    def test_unmeasured_is_optimistic(self):
        stat = {"s_games": [], "s_per_opp": {}, "s_n_per_opp": {}}
        self.assertEqual(deck_ga.f_estimate(stat, self.LAM), (1.0, 1.0))
        self.assertTrue(deck_ga.race_checkpoint(stat, _inc(0.9), self.LAM))
        self.assertFalse(deck_ga.race_precise(stat, self.LAM, 0.05))

    def test_no_incumbent_always_races(self):
        self.assertTrue(deck_ga.race_checkpoint(_stat({"a": [0.0]}), None, self.LAM))

    def test_clear_loser_is_culled(self):
        loser = _stat({o: [0.1] * 8 for o in "abcde"})
        self.assertFalse(deck_ga.race_checkpoint(loser, _inc(0.85), self.LAM))

    def test_few_games_never_cull_a_marginal_deck(self):
        self.assertTrue(deck_ga.race_checkpoint(_stat({"a": [0.5], "b": [0.5]}), _inc(0.7), self.LAM))

    def test_sampling_noise_is_not_penalised_as_inconsistency(self):
        # One game per opponent: the raw spread of single-game scores is pure
        # noise, so the debiased F must not be dragged far below the mean.
        stat = _stat({str(i): [1.0 if i % 2 else 0.0] for i in range(20)})
        f_hat, _ = deck_ga.f_estimate(stat, self.LAM)
        raw_f = 0.5 - self.LAM * 0.5
        self.assertGreater(f_hat, raw_f)

    def test_real_inconsistency_is_still_penalised(self):
        # 40 games per opponent: a deck that always beats half the field and
        # never the other half is genuinely inconsistent.
        stat = _stat({str(i): [1.0 if i % 2 else 0.0] * 40 for i in range(10)})
        f_hat, _ = deck_ga.f_estimate(stat, self.LAM)
        self.assertLess(f_hat, 0.5 - 0.1)

    def test_size_penalty_is_applied(self):
        base = _stat({"a": [0.6] * 20, "b": [0.6] * 20})
        pen = _stat({"a": [0.6] * 20, "b": [0.6] * 20}, size_penalty=0.1)
        self.assertAlmostEqual(deck_ga.f_estimate(base, self.LAM)[0]
                               - deck_ga.f_estimate(pen, self.LAM)[0], 0.1)

    def test_margin_is_reached_with_more_games(self):
        few = _stat({str(i): [0.6, 0.4] for i in range(10)})
        many = _stat({str(i): [0.6, 0.4] * 40 for i in range(10)})
        self.assertFalse(deck_ga.race_precise(few, self.LAM, 0.05))
        self.assertTrue(deck_ga.race_precise(many, self.LAM, 0.05))

    def test_wider_margin_is_reached_sooner(self):
        stat = _stat({str(i): [0.6, 0.4] * 4 for i in range(10)})
        self.assertFalse(deck_ga.race_precise(stat, self.LAM, 0.02))
        self.assertTrue(deck_ga.race_precise(stat, self.LAM, 0.15))

    def test_thin_incumbent_is_not_treated_as_exact(self):
        # The same candidate survives against a barely-measured incumbent but is
        # culled against a well-measured one with the identical F.
        stat = _stat({str(i): [0.4] * 5 for i in range(10)})
        self.assertTrue(deck_ga.race_checkpoint(stat, _inc(0.47, games=5), self.LAM))
        self.assertFalse(deck_ga.race_checkpoint(stat, _inc(0.47, games=5000), self.LAM))
        self.assertFalse(deck_ga.race_checkpoint(stat, _inc(0.47), self.LAM))  # games unknown

    def test_confidence_moves_the_cull_cutoff(self):
        stat = _stat({str(i): [0.4] * 5 for i in range(10)})
        self.assertTrue(deck_ga.race_checkpoint(stat, _inc(0.45), self.LAM, confidence=0.999))
        self.assertFalse(deck_ga.race_checkpoint(stat, _inc(0.45), self.LAM, confidence=0.55))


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
