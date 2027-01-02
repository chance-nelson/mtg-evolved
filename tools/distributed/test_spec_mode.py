#!/usr/bin/env python3
"""Hermetic tests for the spec-mode orchestration (PLAN.md hyperparameter spec).

Everything runs on the synthetic fixtures from test_distributed: stub graph,
synthetic card meta, game results synthesized by drain_epoch. No engine, no
real card DB, no network.

Run: python3 -m unittest tools.distributed.test_spec_mode -v
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from c2_core import C2Error, EpochConfig

import deck_ga

from test_distributed import CoreFixture, _ServerFixture, drain_epoch, fake_row

# A small spec profile with the same shape as the baseline: 2-deck gauntlet
# (the fixture pool), tiny batches, and a Hall-of-Fame event every generation
# so a two-generation epoch exercises injection + Nash pruning.
SPEC = {
    "grid": [4, 4],
    "gauntlet_size": 2,
    "prune_cap": 3,
    "num_seeds": 4,
    "seed_games": 8,
    "seed_race_after": 2,
    "stage0_batch": 8,
    "stage1_batch": 2,
    "stage1_games": 4,
    "race_step": 4,
    "max_games": 12,
    "empty_cell_min_games": 8,
    "hof_interval": 1,
    "warmup_gens": 0,
    "ramp_gens": 0,
    "hof_inject": 1,
    "hof_recal_games": 4,
    "hof_payoff_games": 4,
    "archive_ci_halfwidth": 0.5,   # contests settle at once unless a test tightens it
}


class SpecFixture(CoreFixture):
    def spec_config(self, **over) -> EpochConfig:
        spec = dict(SPEC)
        spec.update(over.pop("spec_over", {}))
        base = dict(
            seed_decks=self.seeds, pool=self.pool,
            breed_strategy="mesb-lexicase", seed_strategy="tiers",
            population=2, games_per_matchup=4, max_generations=2,
            archive_grid=[4, 4], spec=spec, name="spec-test",
        )
        base.update(over)
        return EpochConfig(**base)

    def _count(self, sql, *args):
        return self.state.conn.execute(sql, args).fetchone()[0]

    def _phase(self, epoch_id, gen):
        row = self.state.conn.execute(
            "SELECT phase FROM generation_funnel WHERE epoch_id=? AND generation=?",
            (epoch_id, gen)).fetchone()
        return row[0] if row else None

    def _meta(self, epoch_id, gen, kind):
        row = self.state.conn.execute(
            "SELECT value FROM meta WHERE key=?",
            (f"spec_{kind}_{epoch_id}_{gen}",)).fetchone()
        return json.loads(row[0]) if row else None


class TestArchiveReevaluation(SpecFixture):
    def _start(self, hof_interval=99, max_generations=2):
        self.config = self.spec_config(
            fitness_model="downside", population=1, max_generations=max_generations,
            spec_over={"grid": [1, 1], "num_seeds": 1, "matchup_racing": True,
                       "matchup_min_games": 4, "matchup_max_games": 4,
                       "matchup_batch_games": 2, "hof_interval": hof_interval})
        self.epoch_id = self.state.create_epoch(self.config)["epoch_id"]

    def _submit(self, where, win=lambda game_id: True):
        rows = self.state.conn.execute(
            f"""SELECT game_id,candidate,deck_a_json,deck_b_json,seed FROM work_units
                WHERE epoch_id=? AND state='pending' AND {where} ORDER BY work_id""",
            (self.epoch_id,)).fetchall()
        for game_id, candidate, deck_a, deck_b, seed in rows:
            unit = {"game_id": game_id, "seed": seed,
                    "deck_a": json.loads(deck_a), "deck_b": json.loads(deck_b)}
            seat = 0 if unit["deck_a"]["name"] == candidate else 1
            self.state.submit_result(
                game_id, "archive-test", fake_row(unit, seat if win(game_id) else 1 - seat))

    def _incumbent(self):
        return self.state._load_archive(self.epoch_id, self.config).incumbents()[0]

    def _units(self, stage=5):
        return dict(self.state.conn.execute(
            """SELECT candidate, COUNT(*) FROM work_units WHERE epoch_id=? AND stage=?
               GROUP BY candidate""", (self.epoch_id, stage)).fetchall())

    def _half_width(self, name):
        stat = self.state._archive_history_stats(self.epoch_id, self.config, [name])[name]
        return 1.96 * deck_ga.f_estimate(stat, self.config.fitness_lambda)[1]

    def _challenge(self, cap):
        """A winless-to-perfect gen 0 incumbent facing a challenger at 75%."""
        self._start()
        self._submit("generation=0")
        incumbent = self._incumbent()
        self.state.update_breed_params(self.epoch_id, {"archive_ci_halfwidth": cap})
        self._submit("generation=1 AND stage IN (1,2)",
                     lambda game_id: int(game_id.rsplit("-", 1)[1]) != 3)
        return incumbent

    def _play_contest(self, win):
        rounds = 0
        while self._phase(self.epoch_id, 1) == "archive":
            rounds += 1
            self.assertLess(rounds, 20)
            self._submit("stage=5", win)
        return rounds

    def test_overlapping_decks_both_play_until_they_separate(self):
        incumbent = self._challenge(cap=0.05)
        self.assertEqual(self._phase(self.epoch_id, 1), "archive")
        queued = self._units()
        self.assertEqual(len(queued), 2)

        self.state.conn.close()
        self.state = self.make_state()
        self.state.tick()
        self.assertEqual(self._units(), queued)

        self._play_contest(lambda game_id: f"-{incumbent['meta']['cand_id']}-" not in game_id)
        self.assertNotEqual(self._incumbent()["name"], incumbent["name"])
        self.assertEqual(self._phase(self.epoch_id, 1), "done")
        # Stopped by separation, well before either deck reached the cap.
        self.assertGreater(self._half_width(incumbent["name"]), 0.05)
        games = self.state.conn.execute(
            "SELECT games FROM candidates WHERE cand_id=?",
            (incumbent["meta"]["cand_id"],)).fetchone()[0]
        self.assertEqual(games, 8 + self._units()[incumbent["name"]])

    def test_overlap_within_cap_goes_to_higher_score(self):
        incumbent = self._challenge(cap=0.5)
        self.assertEqual(self._units(), {})
        self.assertEqual(self._incumbent()["name"], incumbent["name"])
        self.assertEqual(self._phase(self.epoch_id, 1), "done")

    def test_contest_stops_at_cap_and_tie_keeps_incumbent(self):
        self._start()
        balanced = lambda game_id: int(game_id.rsplit("-", 1)[1]) % 2 == 0
        self._submit("generation=0", balanced)
        incumbent = self._incumbent()
        self.state.update_breed_params(self.epoch_id, {"archive_ci_halfwidth": 0.2})
        self._submit("generation=1 AND stage IN (1,2)", balanced)
        self.assertGreater(self._play_contest(balanced), 1)
        self.assertEqual(self._incumbent()["name"], incumbent["name"])
        for name in self._units():
            self.assertLessEqual(self._half_width(name), 0.2)

    def test_gen0_contests_an_empty_cell_shared_by_two_seeds(self):
        self.config = self.spec_config(
            fitness_model="downside",
            spec_over={"grid": [1, 1], "num_seeds": 2, "matchup_racing": True,
                       "matchup_min_games": 4, "matchup_max_games": 4,
                       "matchup_batch_games": 2, "archive_ci_halfwidth": 0.2})
        self.epoch_id = self.state.create_epoch(self.config)["epoch_id"]
        self._submit("generation=0")
        self.assertEqual(self._phase(self.epoch_id, 0), "archive")
        self.assertEqual(len(self._units()), 2)
        winner = sorted(self._units())[1]
        cand_id = self.state.conn.execute(
            "SELECT cand_id FROM candidates WHERE name=?", (winner,)).fetchone()[0]
        while self._phase(self.epoch_id, 0) == "archive":
            self._submit("stage=5", lambda game_id: f"-{cand_id}-" in game_id)
        self.assertEqual(self._incumbent()["name"], winner)
        self.assertEqual(self.state.epoch(self.epoch_id)["current_generation"], 1)

    def test_hof_results_accumulate_instead_of_overwriting_history(self):
        self._start(hof_interval=1)
        self._submit("generation=0")
        incumbent = self._incumbent()
        self._submit("generation=1 AND stage IN (1,2)")
        self.assertEqual(self._phase(self.epoch_id, 1), "hof")
        self._submit("stage=3", lambda _: False)
        self._submit("stage=4")
        refreshed = self._incumbent()
        self.assertEqual(refreshed["name"], incumbent["name"])
        self.assertEqual(refreshed["meta"]["games"], 12)
        self.assertAlmostEqual(refreshed["F"], 2 / 3)
        games, wins, losses = self.state.conn.execute(
            "SELECT games,wins,losses FROM candidates WHERE cand_id=?",
            (incumbent["meta"]["cand_id"],)).fetchone()
        self.assertEqual((games, wins, losses), (12, 8, 4))
        self.assertEqual(self._count(
            "SELECT COUNT(*) FROM games WHERE cand_id=?", incumbent["meta"]["cand_id"]), 12)
        for opponent in ("ref0", "ref1"):
            seats = self.state.conn.execute(
                """SELECT deck_a_json FROM work_units WHERE epoch_id=?
                   AND stage=3 AND opp_name=?""", (self.epoch_id, opponent)).fetchall()
            self.assertEqual(sum(json.loads(row[0])["name"] == incumbent["name"]
                                 for row in seats), len(seats) // 2)

    def test_history_deduplicates_seeds_and_retains_inactive_opponents(self):
        self._start(max_generations=1)
        balanced = lambda game_id: int(game_id.rsplit("-", 1)[1]) % 2 == 0
        self._submit("generation=0", balanced)
        incumbent = self._incumbent()
        names = [incumbent["name"]]
        before = self.state._archive_history_stats(self.epoch_id, self.config, names)[names[0]]
        opponents = self.state._archive_opponents(self.epoch_id, self.config)
        with self.state.conn:
            self.state._enqueue_archive_measurements(
                self.epoch_id, 1, self.config, [incumbent], opponents, 4, 3, "recal-test")
        self._submit("stage=3", balanced)
        after = self.state._archive_history_stats(self.epoch_id, self.config, names)[names[0]]
        self.assertEqual((before["games"], after["games"]), (8, 16))
        self.assertLess(deck_ga.f_estimate(after, 0.35)[1],
                        deck_ga.f_estimate(before, 0.35)[1])
        with self.state.conn:
            self.state.conn.execute(
                """INSERT INTO work_units(game_id,epoch_id,generation,candidate,opp_name,
                       seed,deck_a_json,deck_b_json,agent,max_turns,timeout_sec,stage,
                       state,row_text,created_at)
                   SELECT 'duplicate-'||game_id,epoch_id,1,candidate,opp_name,seed,
                          deck_a_json,deck_b_json,agent,max_turns,timeout_sec,3,
                          state,row_text,created_at FROM work_units
                   WHERE epoch_id=? AND stage=1""", (self.epoch_id,))
        deduplicated = self.state._archive_history_stats(
            self.epoch_id, self.config, names)[names[0]]
        self.assertEqual(deduplicated["games"], 16)
        active_only = self.state._archive_history_stats(
            self.epoch_id, self.config, names, opponents[:1])[names[0]]
        self.assertEqual(active_only["games"], 8)
        self.assertEqual(self.state._archive_history_stats(
            self.epoch_id, self.config, names)[names[0]]["games"], 16)

    def test_self_play_is_neither_scheduled_nor_counted_in_archive_history(self):
        self._start()
        self._submit("generation=0")
        incumbent = self._incumbent()
        candidate, cand_id = self.state.conn.execute(
            """SELECT c.name, c.cand_id FROM candidates c
               JOIN generations g ON c.gen_id=g.gen_id
               WHERE g.run_id=(SELECT run_id FROM epochs WHERE epoch_id=?) AND g.idx=1
               LIMIT 1""", (self.epoch_id,)).fetchone()
        decks = [incumbent, {"name": candidate, "meta": {"cand_id": cand_id}}]
        opponents = [{"name": deck["name"], "cards": {}} for deck in decks]

        with self.state.conn:
            for stage in (3, 5):
                inserted = self.state._enqueue_archive_measurements(
                    self.epoch_id, 1, self.config, decks, opponents, 2, stage, f"test{stage}")
                self.assertEqual(inserted, 4)
        self.assertEqual(self._count(
            "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND stage IN (3,5) "
            "AND candidate=opp_name", self.epoch_id), 0)
        self._submit("stage IN (3,5)")

        name = incumbent["name"]
        side = {"name": name, "cards": {}}
        legacy_row = fake_row({"deck_a": side, "deck_b": side, "seed": 12345})
        with self.state.conn:
            self.state.conn.execute(
                """INSERT INTO work_units(game_id,epoch_id,generation,candidate,opp_name,
                       seed,deck_a_json,deck_b_json,agent,max_turns,timeout_sec,stage,
                       state,row_text,created_at)
                   SELECT 'legacy-self',epoch_id,generation,candidate,candidate,
                          12345,?,?,agent,max_turns,timeout_sec,3,'done',?,created_at
                   FROM work_units WHERE epoch_id=? AND candidate=? AND stage=3 LIMIT 1""",
                (json.dumps(side), json.dumps(side), legacy_row, self.epoch_id, name))

        names = [deck["name"] for deck in decks]
        history = self.state._archive_history_stats(self.epoch_id, self.config, names, opponents)
        for deck_name in names:
            stat = history[deck_name]
            self.assertEqual((stat["games"], stat["wins"], stat["losses"]), (4, 4, 0))
            self.assertFalse(stat["incomplete"])
            self.assertEqual(set(stat["s_n_per_opp"]), set(names) - {deck_name})

        missing = opponents + [{"name": "unmeasured", "cards": {}}]
        history = self.state._archive_history_stats(self.epoch_id, self.config, names, missing)
        self.assertTrue(all(stat["incomplete"] for stat in history.values()))

    def test_failed_contest_round_keeps_incumbent_and_does_not_stall(self):
        incumbent = self._challenge(cap=0.05)
        with self.state.conn:
            self.state.conn.execute(
                "UPDATE work_units SET state='failed' WHERE epoch_id=? AND stage=5",
                (self.epoch_id,))
        self.state.tick()
        self.assertEqual(self._incumbent()["name"], incumbent["name"])
        self.assertEqual(self._phase(self.epoch_id, 1), "done")


class TestSpecGen0(SpecFixture):
    def test_all_losing_seeds_still_populate_archive_and_choose_champion(self):
        epoch_id = self.state.create_epoch(
            self.spec_config(max_generations=1))["epoch_id"]
        drain_epoch(self.state, winner=lambda cand: False)
        archive = self.state.conn.execute(
            "SELECT fitness_F FROM archive_members WHERE epoch_id=?", (epoch_id,)).fetchall()
        self.assertTrue(archive)
        self.assertTrue(all(score < 0 for (score,) in archive))
        champion = self.state.conn.execute(
            "SELECT fitness FROM champion_events WHERE run_id="
            "(SELECT run_id FROM epochs WHERE epoch_id=?)", (epoch_id,)).fetchone()
        self.assertIsNotNone(champion)
        self.assertLess(champion[0], 0)

    def test_gen0_tier_seeding_and_full_race_split(self):
        # 4 seeds: the first seed_race_after=2 race the full seed_games budget
        # (4 per opp x 2 opps = 8 games each); the rest get stage-1 racing
        # (2 per opp x 2 = 4 games each). 2*8 + 2*4 = 24 units.
        epoch_id = self.state.create_epoch(self.spec_config())["epoch_id"]
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=0", epoch_id), 24)
        self.assertEqual(self._phase(epoch_id, 0), "gen0")
        meta = self._meta(epoch_id, 0, "gen0")
        self.assertEqual(meta["full_raced"], 2)
        self.assertEqual(meta["rest"], 2)
        # Seeds are solver-built 60-card decks across the tiers.
        n_seeds = self._count(
            "SELECT COUNT(*) FROM candidates c JOIN generations g ON g.gen_id=c.gen_id "
            "WHERE g.run_id=(SELECT run_id FROM epochs WHERE epoch_id=?) "
            "AND g.idx=0 AND c.is_seed=1", epoch_id)
        self.assertEqual(n_seeds, 4)

    def test_full_epoch_completes_with_gauntlet_and_hof(self):
        # Everyone wins: gen-0 seeds fill the archive, gen 1 over-generates,
        # races the gauntlet, and the gen-1 winners become Hall-of-Fame
        # injections when the gen-1 event fires (hof_interval=1).
        epoch_id = self.state.create_epoch(
            self.spec_config(max_generations=2))["epoch_id"]
        drain_epoch(self.state)
        row = self.state.conn.execute(
            "SELECT status, current_generation FROM epochs WHERE epoch_id=?",
            (epoch_id,)).fetchone()
        self.assertEqual(row[0], "complete")
        self.assertEqual(row[1], 1)
        # Gen 1 raced the over-generation ramp down to stage1_batch=2.
        self.assertEqual(
            self._count("SELECT COUNT(DISTINCT candidate) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage IN (1,2)",
                        epoch_id), 2)
        stage0 = self._meta(epoch_id, 1, "stage0")
        self.assertEqual(stage0["batch_target"], 8)   # ramp: warmup=ramp=0
        self.assertLessEqual(stage0["raced"], 2)
        # The archive persisted; the gauntlet state exists with both core decks.
        self.assertGreaterEqual(
            self._count("SELECT COUNT(*) FROM archive_members WHERE epoch_id=?",
                        epoch_id), 1)
        grow = self.state.conn.execute(
            "SELECT state_json FROM gauntlet_state WHERE epoch_id=?",
            (epoch_id,)).fetchone()
        self.assertIsNotNone(grow)
        members = json.loads(grow[0])["members"]
        self.assertIn("ref0", members)
        self.assertIn("ref1", members)
        # The Hall-of-Fame event ran: injection + recalibration + payoff games.
        hof = self._meta(epoch_id, 1, "hof")
        self.assertIsNotNone(hof)
        self.assertGreater(hof["units"], 0)
        self.assertGreater(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage=3", epoch_id), 0)
        self.assertGreater(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage=4", epoch_id), 0)
        self.assertEqual(self._phase(epoch_id, 1), "done")

    def test_hof_injects_evolved_elite(self):
        # Gen-0 seeds lose everything (F ~ 0); the gen-1 offspring win and
        # replace the incumbents, so the Hall-of-Fame event injects an evolved
        # (gen >= 1) elite into the gauntlet.
        epoch_id = self.state.create_epoch(
            self.spec_config(max_generations=2, spec_over={"hof_recal_games": 10}))["epoch_id"]
        drain_epoch(self.state, winner=lambda cand: cand.startswith("g1"))
        row = self.state.conn.execute(
            "SELECT status FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
        self.assertEqual(row[0], "complete")
        grow = self.state.conn.execute(
            "SELECT state_json FROM gauntlet_state WHERE epoch_id=?",
            (epoch_id,)).fetchone()
        members = json.loads(grow[0])["members"]
        evolved = [n for n in members if n.startswith("g1_")]
        self.assertEqual(len(evolved), 1)  # hof_inject=1
        hof = self._meta(epoch_id, 1, "hof")
        self.assertEqual(hof["injected"], evolved)
        self.assertEqual(self._count(
            "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND stage=3 "
            "AND candidate=opp_name", epoch_id), 0)
        self.assertEqual(self._count(
            "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND stage=3 "
            "AND candidate=?", epoch_id, evolved[0]), 12)
        # The Nash weights were recomputed over the (now 3-deck) gauntlet.
        self.assertAlmostEqual(
            sum(hof["nash"].values()), 1.0, places=6)


class TestSpecRacing(SpecFixture):
    def test_deck_progress_projects_settled_matchups_and_excludes_maintenance(self):
        import admin_api

        config = self.spec_config(
            max_generations=1, population=1,
            spec_over={"num_seeds": 1, "matchup_racing": True,
                       "matchup_min_games": 2, "matchup_max_games": 10,
                       "matchup_batch_games": 2})
        epoch_id = self.state.create_epoch(config)["epoch_id"]
        initial = admin_api.epoch_detail(self.state, epoch_id)["deck_progress"]
        self.assertTrue(initial["racing"])
        self.assertEqual(initial["sample_matchups"], 0)
        deck = initial["decks"][0]
        self.assertEqual((deck["done"], deck["queued"], deck["estimated_games"]), (0, 4, None))

        name, cand_id = deck["name"], deck["cand_id"]
        unit = self.state.conn.execute(
            """SELECT deck_a_json, deck_b_json FROM work_units
               WHERE epoch_id=? AND candidate=? AND opp_name='ref1' ORDER BY work_id LIMIT 1""",
            (epoch_id, name)).fetchone()
        with self.state.conn:
            self.state.conn.execute(
                """UPDATE work_units SET state='done' WHERE epoch_id=?
                   AND candidate=? AND opp_name='ref0'""", (epoch_id, name))
            self.state.conn.execute(
                """UPDATE matchup_races SET status='advantaged' WHERE epoch_id=?
                   AND candidate=? AND opp_name='ref0'""", (epoch_id, name))
            self.state.conn.execute(
                """UPDATE matchup_races SET queued=4 WHERE epoch_id=?
                   AND candidate=? AND opp_name='ref1'""", (epoch_id, name))
            self.state._insert_matchup_batch(
                epoch_id, 0, name, "ref1", 1, 2, 2, config, unit[0], unit[1])
            self.state._enqueue_archive_measurements(
                epoch_id, 0, config, [{"name": name, "meta": {"cand_id": cand_id}}],
                [{"name": "ref0", "cards": {}}], 2, 5, "maintenance")

        progress = admin_api.epoch_detail(self.state, epoch_id)["deck_progress"]
        deck = progress["decks"][0]
        self.assertEqual((progress["sample_matchups"], progress["average_games"]), (1, 2))
        self.assertEqual((deck["done"], deck["pending"], deck["queued"]), (2, 4, 6))
        self.assertEqual((deck["settled"], deck["matchups"], deck["estimated_games"]), (1, 2, 6))

        with self.state.conn:
            self.state._insert_matchup_batch(
                epoch_id, 0, name, "ref0", 0, 2, 4, config, unit[0], unit[1])
            self.state.conn.execute(
                """UPDATE work_units SET state='done' WHERE epoch_id=?
                   AND candidate=? AND opp_name='ref0' AND stage IN (1,2)""",
                (epoch_id, name))
            self.state.conn.execute(
                """UPDATE matchup_races SET queued=6 WHERE epoch_id=?
                   AND candidate=? AND opp_name='ref0'""", (epoch_id, name))
        progress = admin_api.epoch_detail(self.state, epoch_id)["deck_progress"]
        self.assertEqual(progress["average_games"], 6)
        self.assertEqual(progress["decks"][0]["estimated_games"], 12)

        self.state.update_breed_params(epoch_id, {"matchup_max_games": 4})
        progress = admin_api.epoch_detail(self.state, epoch_id)["deck_progress"]
        self.assertEqual(progress["decks"][0]["estimated_games"], 10)

        with self.state.conn:
            self.state.conn.execute(
                """UPDATE matchup_races SET status='inconclusive', reason='invalid_result'
                   WHERE epoch_id=? AND candidate=? AND opp_name='ref0'""", (epoch_id, name))
        progress = admin_api.epoch_detail(self.state, epoch_id)["deck_progress"]
        self.assertEqual(progress["sample_matchups"], 0)
        self.assertIsNone(progress["decks"][0]["estimated_games"])
        self.assertEqual(progress["decks"][0]["attention"], 1)

    def test_stage1_gate_culls_losing_offspring(self):
        # Gen-0 seeds win and seed a high-F archive; gen-1 offspring lose their
        # stage-1 games, so the UCB gate refuses to spend racing games on them.
        epoch_id = self.state.create_epoch(
            self.spec_config(max_generations=2))["epoch_id"]
        drain_epoch(self.state, winner=lambda cand: cand.startswith("g0"))
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage=1", epoch_id), 8)
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage=2", epoch_id), 0)
        self.assertEqual(
            self.state.conn.execute(
                "SELECT status FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0],
            "complete")

    def test_stage2_racing_runs_increments_and_settles(self):
        # Everyone wins: gen-1 survivors race in race_step increments until
        # their budget (empty-cell or max_games) is spent, then the generation
        # settles. Exact unit counts depend on which cells the offspring land
        # in, so assert the structural invariants.
        epoch_id = self.state.create_epoch(
            self.spec_config(max_generations=2))["epoch_id"]
        drain_epoch(self.state)
        # Stage 1: 2 candidates x 2 opps x 2 games.
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage=1", epoch_id), 8)
        # Stage 2 ran at least one increment (2 cands x 2 opps x 2 games) and
        # never exceeds the per-child cap (12 games x 2 cands).
        stage2 = self._count("SELECT COUNT(*) FROM work_units "
                             "WHERE epoch_id=? AND generation=1 AND stage=2", epoch_id)
        self.assertGreaterEqual(stage2, 8)
        self.assertLessEqual(stage2, 24)
        # Per-candidate game counts respect the racing budgets.
        for (cand,) in self.state.conn.execute(
                "SELECT DISTINCT candidate FROM work_units "
                "WHERE epoch_id=? AND generation=1 AND stage IN (1,2)",
                (epoch_id,)).fetchall():
            games = self._count(
                "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND generation=1 "
                "AND candidate=? AND state='done'", epoch_id, cand)
            self.assertLessEqual(games, 12)
        self.assertEqual(self._phase(epoch_id, 1), "done")
        self.assertEqual(
            self.state.conn.execute(
                "SELECT status FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0],
            "complete")

    def test_culled_racers_are_marked_incomplete(self):
        # A fully occupied archive (16 seeds on a 2x2 grid) forces every gen-1
        # candidate onto the max_games budget. Gen-1 offspring win stage 1 but
        # lose every racing increment, so the checkpoint culls them mid-race:
        # their game count falls short of the budget and they are recorded
        # incomplete, which also keeps them out of the archive.
        from test_distributed import fake_row
        epoch_id = self.state.create_epoch(self.spec_config(
            max_generations=2, spec_over={
                "grid": [2, 2], "num_seeds": 16, "max_games": 40}))["epoch_id"]

        def want_win(cand, game_id):
            # game_id: e{e}-g{gen}-{cand}-r{pi}-{g}; stage-1 games are g<2.
            g = int(game_id.rsplit("-", 1)[1])
            return g < 2 if cand.startswith("g1") else True

        while True:
            units = self.state.conn.execute(
                "SELECT game_id, candidate, deck_a_json, deck_b_json, seed "
                "FROM work_units WHERE state='pending'").fetchall()
            if not units:
                break
            for game_id, cand, da, db_, seed in units:
                unit = {"game_id": game_id, "seed": seed,
                        "deck_a": json.loads(da), "deck_b": json.loads(db_)}
                win = want_win(cand, game_id)
                seat = 0 if win else 1
                if unit["deck_a"]["name"] != cand:
                    seat = 1 - seat
                self.state.submit_result(game_id, "drainer", fake_row(unit, seat))
        self.assertEqual(
            self.state.conn.execute(
                "SELECT status FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0],
            "complete")
        # The archive filled all 4 cells at gen 0 -> gen-1 targets are the
        # max_games budget (40 // 2 per opp x 2 opps = 40 games).
        race = self._meta(epoch_id, 1, "race")
        self.assertTrue(race)
        for name, target in race["targets"].items():
            self.assertEqual(target, 40)
        rows = self.state.conn.execute(
            """SELECT c.name, c.incomplete FROM candidates c
               JOIN generations g ON g.gen_id=c.gen_id
               WHERE g.run_id=(SELECT run_id FROM epochs WHERE epoch_id=?)
                 AND g.idx=1""", (epoch_id,)).fetchall()
        self.assertTrue(rows)
        culled = 0
        for name, incomplete in rows:
            games = self._count(
                "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND generation=1 "
                "AND candidate=? AND state='done'", epoch_id, name)
            self.assertEqual(int(incomplete), 1 if games < 40 else 0)
            if games < 40:
                culled += 1
        self.assertGreater(culled, 0)  # the checkpoint cull actually fired


class TestSpecTopK(SpecFixture):
    def test_topk_is_diversity_preserving(self):
        import deck_ga
        config = self.spec_config()
        # 12 individuals spread over distinct behavioural points; top-K=4 must
        # return 4 from distinct cells rather than 4 clones of one region.
        inds = []
        for i in range(12):
            spell = f"PoolR{1 + (i % 4)}" if i % 3 else "Lightning Bolt"
            counts = {spell: 4, "Mountain": 20, "Forest": 36}
            inds.append(deck_ga.Individual(deck_ga.DeckState(counts, 60, 0.4)))
        out = self.state._spec_topk(inds, 4, config)
        self.assertEqual(len(out), 4)
        # With few distinct points the round-robin still fills K deterministically.
        out2 = self.state._spec_topk(inds, 20, config)
        self.assertEqual(len(out2), 12)
        # Deterministic: same input order -> same output.
        out3 = self.state._spec_topk(inds, 4, config)
        self.assertEqual([id(x) for x in out], [id(x) for x in out3])

    def test_spec_requires_mesb_lexicase(self):
        from c2_core import C2Error
        config = self.spec_config(breed_strategy="elites-plus-crossover")
        with self.assertRaises(C2Error):
            config.validate()


class TestSpecGameFloor(SpecFixture):
    """Adaptive game floor (min_games_per_gen): while a generation's projected
    game total is below the floor, the stage-1 gate breeds extra candidates and
    races them too.

    SPEC has stage1_batch=2, max_games=12, empty_cell_min_games=8 and a 2-deck
    gauntlet, so each gen-1 candidate's target is 12 (occupied cell) or 8
    (empty cell): the base batch projects to at most 2*12 = 24 games."""

    def test_floor_off_is_noop(self):
        # Default min_games_per_gen=0 leaves behaviour unchanged: gen 1 races
        # exactly stage1_batch candidates and records no top-up wave.
        epoch_id = self.state.create_epoch(self.spec_config())["epoch_id"]
        drain_epoch(self.state)
        n = self._count("SELECT COUNT(DISTINCT candidate) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage IN (1,2)", epoch_id)
        self.assertEqual(n, 2)
        self.assertNotIn("topup_wave", self._meta(epoch_id, 1, "race"))

    def test_floor_forces_topup(self):
        # A floor of 25 is unreachable by the base batch (max 24 games), so the
        # gate must breed extra candidates until the projection clears it.
        epoch_id = self.state.create_epoch(
            self.spec_config(min_games_per_gen=25))["epoch_id"]
        drain_epoch(self.state)
        status = self.state.conn.execute(
            "SELECT status FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
        self.assertEqual(status, "complete")
        n = self._count("SELECT COUNT(DISTINCT candidate) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage IN (1,2)", epoch_id)
        self.assertGreaterEqual(n, 3)  # base 2 + at least one top-up candidate
        race = self._meta(epoch_id, 1, "race")
        self.assertGreaterEqual(race.get("topup_wave", 0), 1)
        self.assertGreaterEqual(sum(race["targets"].values()), 25)

    def test_negative_floor_rejected(self):
        from c2_core import C2Error
        with self.assertRaises(C2Error):
            self.spec_config(min_games_per_gen=-1).validate()


class TestSpecContinuousRacing(SpecFixture):
    """Per-candidate racing: no stage/step barriers."""

    def test_stage1_batch_updates_live(self):
        epoch_id = self.state.create_epoch(self.spec_config())["epoch_id"]
        out = self.state.update_breed_params(epoch_id, {"stage1_batch": 6, "explore": 0.4})
        self.assertEqual(out["spec"]["stage1_batch"], 6)
        self.assertEqual(out["breed_params"]["explore"], 0.4)
        self.assertNotIn("stage1_batch", out["breed_params"])
        cfg = json.loads(self.state.conn.execute(
            "SELECT config_json FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0])
        self.assertEqual(cfg["spec"]["stage1_batch"], 6)
        for bad in ({"stage1_batch": 0}, {"stage1_batch": 1.5}, {"stage1_batch": None}):
            with self.assertRaises(C2Error):
                self.state.update_breed_params(epoch_id, bad)

    def test_over_generation_scales_with_stage1_batch(self):
        from gauntlet import SpecProfile
        p = SpecProfile({"stage1_batch": 128, "stage0_batch": 256, "warmup_gens": 0, "ramp_gens": 0})
        self.assertEqual(p.stage0_batch_for_gen(5), 512)

    def _submit(self, where, params=()):
        from test_distributed import fake_row
        units = self.state.conn.execute(
            "SELECT game_id, candidate, deck_a_json, deck_b_json, seed FROM work_units "
            "WHERE state='pending' AND " + where, params).fetchall()
        for game_id, cand, da, db_, seed in units:
            unit = {"game_id": game_id, "seed": seed,
                    "deck_a": json.loads(da), "deck_b": json.loads(db_)}
            seat = 0 if json.loads(da)["name"] == cand else 1
            self.state.submit_result(game_id, "t", fake_row(unit, seat))
        return len(units)

    def test_next_increment_queued_while_stragglers_run(self):
        epoch_id = self.state.create_epoch(self.spec_config(max_generations=3))["epoch_id"]
        self._submit("generation=0")
        self.assertEqual(self._phase(epoch_id, 1), "flow")
        cand = self.state.conn.execute(
            "SELECT DISTINCT candidate FROM work_units WHERE generation=1 "
            "ORDER BY candidate").fetchone()[0]
        stage1 = self.state.conn.execute(
            "SELECT game_id FROM work_units WHERE generation=1 AND candidate=? AND stage=1",
            (cand,)).fetchall()
        self.assertEqual(len(stage1), 4)
        # Finish all but one stage-1 game: the straggler must not hold the candidate.
        from test_distributed import fake_row
        for (game_id,) in stage1[:-1]:
            row = self.state.conn.execute(
                "SELECT game_id, candidate, deck_a_json, deck_b_json, seed FROM work_units "
                "WHERE game_id=?", (game_id,)).fetchone()
            unit = {"game_id": row[0], "seed": row[4],
                    "deck_a": json.loads(row[2]), "deck_b": json.loads(row[3])}
            self.state.submit_result(game_id, "t", fake_row(
                unit, 0 if unit["deck_a"]["name"] == cand else 1))
        self.assertEqual(self._count(
            "SELECT COUNT(*) FROM work_units WHERE generation=1 AND candidate=? "
            "AND stage=2", cand), 4)
        self.assertEqual(self._count(
            "SELECT COUNT(*) FROM work_units WHERE generation=1 AND candidate=? "
            "AND stage=1 AND state='pending'", cand), 1)
        self.assertEqual(self._phase(epoch_id, 1), "flow")

    def test_prebreeds_next_generation_before_settle(self):
        epoch_id = self.state.create_epoch(self.spec_config(
            max_generations=4, spec_over={"hof_interval": 99}))["epoch_id"]
        self._submit("generation=0")
        self.assertEqual(self._phase(epoch_id, 2), None)
        # All of gen 1's stage-1 games land; its racing increments stay pending.
        self._submit("generation=1 AND stage=1")
        cur = self._count("SELECT current_generation FROM epochs WHERE epoch_id=?", epoch_id)
        self.assertEqual(cur, 1)
        self.assertEqual(self._phase(epoch_id, 2), "flow")
        self.assertGreater(self._count(
            "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND generation=2 AND stage=1",
            epoch_id), 0)
        bred = self._count("SELECT COUNT(*) FROM candidates c JOIN generations g "
                           "ON g.gen_id=c.gen_id WHERE g.idx=2")
        drain_epoch(self.state)
        self.assertEqual(self._count(
            "SELECT status='complete' FROM epochs WHERE epoch_id=?", epoch_id), 1)
        # Advancing adopted the pre-bred batch instead of breeding a second one.
        self.assertEqual(self._count("SELECT COUNT(*) FROM candidates c JOIN generations g "
                                     "ON g.gen_id=c.gen_id WHERE g.idx=2"), bred)

    def test_prebreed_off_by_default_flag(self):
        epoch_id = self.state.create_epoch(self.spec_config(
            max_generations=4, spec_over={"hof_interval": 99,
                                          "prebreed_low_water": 0}))["epoch_id"]
        self._submit("generation=0")
        self._submit("generation=1 AND stage=1")
        self.assertIsNone(self._phase(epoch_id, 2))

    def test_barrier_mode_still_completes(self):
        epoch_id = self.state.create_epoch(
            self.spec_config(spec_over={"continuous": False}))["epoch_id"]
        drain_epoch(self.state)
        self.assertEqual(self._count(
            "SELECT status='complete' FROM epochs WHERE epoch_id=?", epoch_id), 1)
        self.assertIsNone(self._meta(epoch_id, 1, "flow"))

    def test_margin_stopped_candidate_is_complete(self):
        # A zero margin never binds; a huge one stops each racer at the first
        # judgement, and that stop must not mark the candidate incomplete.
        epoch_id = self.state.create_epoch(self.spec_config(
            spec_over={"race_margin": 10.0}))["epoch_id"]
        drain_epoch(self.state)
        self.assertEqual(self._count(
            "SELECT COUNT(*) FROM candidates c JOIN generations g ON g.gen_id=c.gen_id "
            "WHERE g.idx=1 AND c.incomplete=1"), 0)


class TestMatchupRacing(SpecFixture):
    def test_explicit_recovery_reopens_engine_failed_matchups(self):
        epoch_id = self.matchup_epoch()
        self.state.conn.execute(
            "UPDATE work_units SET state='failed',attempts=3,retries=3,error='engine error: boom' "
            "WHERE epoch_id=? AND opp_name='ref0'", (epoch_id,))
        self.state.conn.execute(
            "UPDATE matchup_races SET status='inconclusive',reason='game_failure' "
            "WHERE epoch_id=? AND opp_name='ref0'", (epoch_id,))
        self.state.conn.commit()

        self.assertEqual(self.state.recover_bad_games(epoch_id, retry_failed=True),
                         {"ok": True, "requeued": 8, "reopened_matchups": 1})
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 8))
        self.assertEqual(self.submit_batch(epoch_id, "ref0", lambda _: True), 8)

    def test_recovery_requeues_bad_games_and_reopens_their_matchups(self):
        from test_distributed import fake_row
        epoch_id = self.matchup_epoch()
        units = self.state.conn.execute(
            """SELECT game_id, candidate, seed, deck_a_json, deck_b_json FROM work_units
               WHERE epoch_id=? AND opp_name='ref0' ORDER BY work_id""",
            (epoch_id,)).fetchall()
        game_id, candidate, seed, a, b = units[0]
        unit = {"deck_a": json.loads(a), "deck_b": json.loads(b), "seed": seed}
        fields = fake_row(unit, 0).split(",")
        for index, value in ((5, ""), (6, ""), (12, "false"), (14, "stuck(turn=9;step=UPKEEP)")):
            fields[index] = value

        # A game recorded before requeuing existed, which stopped its matchup.
        with patch("c2_core.retry_kind", return_value=None):
            self.state.submit_result(game_id, "test", ",".join(fields))
            self.submit_batch(epoch_id, "ref0", lambda _: True)

        self.assertEqual(self.race(epoch_id, "ref0")[:2], ("inconclusive", "unfinished_game"))

        self.assertEqual(self.state.recover_bad_games(epoch_id),
                         {"ok": True, "requeued": 1, "reopened_matchups": 1})
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 8))
        self.assertEqual(self._count("SELECT COUNT(*) FROM games WHERE seed=?", seed), 0)

        self.assertEqual(self.submit_batch(epoch_id, "ref0", lambda _: True), 1)
        self.assertNotEqual(self.race(epoch_id, "ref0")[1], "unfinished_game")

    def matchup_epoch(self, **spec):
        opts = {"matchup_racing": True, "num_seeds": 1,
                "matchup_min_games": 8, "matchup_batch_games": 8, "matchup_max_games": 32}
        opts.update(spec)
        return self.state.create_epoch(
            self.spec_config(max_generations=1, spec_over=opts))["epoch_id"]

    def submit_batch(self, epoch_id, opponent, outcome):
        from test_distributed import fake_row
        rows = self.state.conn.execute(
            """SELECT game_id, candidate, deck_a_json, deck_b_json, seed
               FROM work_units WHERE epoch_id=? AND opp_name=? AND state='pending'
               ORDER BY work_id""", (epoch_id, opponent)).fetchall()
        for game_id, candidate, a, b, seed in rows:
            deck_a, deck_b = json.loads(a), json.loads(b)
            won = outcome(int(game_id.rsplit("-", 1)[1]))
            winner = candidate if won else opponent
            seat = 0 if deck_a["name"] == winner else 1
            unit = {"deck_a": deck_a, "deck_b": deck_b, "seed": seed}
            self.state.submit_result(game_id, "test", fake_row(unit, seat))
        return len(rows)

    def race(self, epoch_id, opponent):
        return self.state.conn.execute(
            """SELECT status, reason, queued FROM matchup_races
               WHERE epoch_id=? AND opp_name=?""", (epoch_id, opponent)).fetchone()

    def test_default_minimum_and_ten_game_increments(self):
        opts = {"matchup_racing": True, "num_seeds": 1}
        epoch_id = self.state.create_epoch(
            self.spec_config(max_generations=1, spec_over=opts))["epoch_id"]
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 16))
        self.assertEqual(self.submit_batch(epoch_id, "ref1", lambda _: True), 16)
        self.assertEqual(self.race(epoch_id, "ref1"), ("advantage", None, 16))
        self.submit_batch(epoch_id, "ref0", lambda i: i % 2 == 0)
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 26))
        for _ in range(8):
            self.assertEqual(self.submit_batch(epoch_id, "ref0", lambda i: i % 2 == 0), 10)
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 100))
        self.assertEqual(self.submit_batch(epoch_id, "ref0", lambda i: i % 2 == 0), 4)
        self.assertEqual(self.race(epoch_id, "ref0"), ("inconclusive", "game_limit", 100))
        self.assertEqual(self.state.epoch(epoch_id)["status"], "complete")

    def test_live_batch_size_applies_after_queued_games_finish(self):
        epoch_id = self.matchup_epoch()
        self.state.update_breed_params(epoch_id, {"matchup_batch_games": 6})
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 8))
        self.assertEqual(self.submit_batch(epoch_id, "ref0", lambda i: i % 2 == 0), 8)
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 14))

        self.state.update_breed_params(epoch_id, {"matchup_batch_games": 4})
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 14))
        self.assertEqual(self.submit_batch(epoch_id, "ref0", lambda i: i % 2 == 0), 6)
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 18))
        self.assertEqual(self.race(epoch_id, "ref1"), ("running", None, 8))

        for bad in (None, 0, 1, 3, 10002, True, 2.5, "10"):
            with self.subTest(bad=bad), self.assertRaises(C2Error):
                self.state.update_breed_params(epoch_id, {"matchup_batch_games": bad})
        config = json.loads(self.state.conn.execute(
            "SELECT config_json FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0])
        self.assertEqual(config["spec"]["matchup_batch_games"], 4)

    def test_strong_matchup_stops_but_close_matchup_reaches_cap(self):
        from admin_api import candidate
        epoch_id = self.matchup_epoch()
        self.assertEqual(self._phase(epoch_id, 0), "matchup")
        self.assertEqual(self.submit_batch(epoch_id, "ref0", lambda _: True), 8)
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 16))
        self.assertEqual(self.submit_batch(epoch_id, "ref0", lambda _: True), 8)
        self.assertEqual(self.race(epoch_id, "ref0"), ("advantage", None, 16))
        self.assertEqual(self.race(epoch_id, "ref1"), ("running", None, 8))

        for _ in range(4):
            self.assertEqual(self.submit_batch(epoch_id, "ref1", lambda i: i % 2 == 0), 8)
        self.assertEqual(self.race(epoch_id, "ref1"), ("inconclusive", "game_limit", 32))
        self.assertEqual(self.state.epoch(epoch_id)["status"], "complete")
        cand_id = self.state.conn.execute(
            "SELECT cand_id FROM candidates WHERE run_id=(SELECT run_id FROM epochs WHERE epoch_id=?)",
            (epoch_id,)).fetchone()[0]
        data = candidate(self.state, cand_id)
        results = {r["opp"]: r for r in data["per_opp"]}
        self.assertEqual(results["ref0"]["race"]["status"], "advantage")
        self.assertEqual(results["ref1"]["race"]["status"], "inconclusive")
        self.assertEqual(results["ref1"]["race"]["reason"], "game_limit")
        self.assertEqual(data["candidate"]["games"], 48)
        self.assertEqual(data["candidate"]["incomplete"], 0)
        self.assertAlmostEqual(data["candidate"]["fitness"], 0.75)

    def test_live_cap_increase_reopens_capped_matchup(self):
        epoch_id = self.matchup_epoch(matchup_max_games=8)
        self.submit_batch(epoch_id, "ref0", lambda _: True)
        self.assertEqual(self.race(epoch_id, "ref0"), ("inconclusive", "game_limit", 8))
        self.state.update_breed_params(epoch_id, {"matchup_max_games": 16})
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 8))
        self.state.tick()
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 16))
        self.submit_batch(epoch_id, "ref0", lambda _: True)
        self.assertEqual(self.race(epoch_id, "ref0"), ("advantage", None, 16))
        for bad in (1, 3, 0, 6, True, 2.5):
            with self.subTest(bad=bad), self.assertRaises(C2Error):
                self.state.update_breed_params(epoch_id, {"matchup_max_games": bad})

    def test_live_minimum_reopens_decision_and_waits_for_new_minimum(self):
        epoch_id = self.matchup_epoch()
        self.submit_batch(epoch_id, "ref0", lambda _: True)
        self.submit_batch(epoch_id, "ref0", lambda _: True)
        self.assertEqual(self.race(epoch_id, "ref0"), ("advantage", None, 16))
        self.state.update_breed_params(epoch_id, {"matchup_min_games": 24})
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 16))
        self.state.tick()
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 24))
        self.submit_batch(epoch_id, "ref0", lambda _: True)
        self.assertEqual(self.race(epoch_id, "ref0"), ("advantage", None, 24))
        with self.assertRaises(C2Error):
            self.state.update_breed_params(epoch_id, {"matchup_min_games": 34})
        self.state.update_breed_params(
            epoch_id, {"matchup_min_games": 34, "matchup_max_games": 40})

    def test_lowering_cap_finishes_queued_batch(self):
        epoch_id = self.matchup_epoch()
        self.submit_batch(epoch_id, "ref0", lambda i: i % 2 == 0)
        self.assertEqual(self.race(epoch_id, "ref0"), ("running", None, 16))
        self.state.update_breed_params(epoch_id, {"matchup_max_games": 8})
        self.submit_batch(epoch_id, "ref0", lambda i: i % 2 == 0)
        self.assertEqual(self.race(epoch_id, "ref0"), ("inconclusive", "game_limit", 16))

    def test_clear_loss_stops_only_that_opponent(self):
        epoch_id = self.matchup_epoch()
        self.submit_batch(epoch_id, "ref0", lambda _: False)
        self.submit_batch(epoch_id, "ref0", lambda _: False)
        self.assertEqual(self.race(epoch_id, "ref0"), ("disadvantage", None, 16))
        self.assertEqual(self.race(epoch_id, "ref1"), ("running", None, 8))

    def test_failed_game_is_inconclusive_and_recovered_by_tick(self):
        epoch_id = self.matchup_epoch()
        self.state.conn.execute(
            """UPDATE work_units SET state='failed' WHERE game_id=(
               SELECT game_id FROM work_units WHERE epoch_id=? AND opp_name='ref0'
               ORDER BY work_id LIMIT 1)""", (epoch_id,))
        self.state.conn.commit()
        self.submit_batch(epoch_id, "ref0", lambda _: False)
        self.state.tick()
        self.assertEqual(self.race(epoch_id, "ref0"), ("inconclusive", "game_failure", 8))

    def test_unfinished_game_is_not_evidence_of_a_draw(self):
        from test_distributed import fake_row
        epoch_id = self.matchup_epoch(matchup_max_games=8)
        row = self.state.conn.execute(
            """SELECT game_id, candidate, deck_a_json, deck_b_json, seed FROM work_units
               WHERE epoch_id=? AND opp_name='ref0' ORDER BY work_id LIMIT 1""",
            (epoch_id,)).fetchone()
        game_id, _, a, b, seed = row
        unit = {"deck_a": json.loads(a), "deck_b": json.loads(b), "seed": seed}
        fields = fake_row(unit).split(",")
        fields[5:7] = ["", ""]
        fields[12] = "false"
        self.state.submit_result(game_id, "test", ",".join(fields))
        self.submit_batch(epoch_id, "ref0", lambda _: True)
        self.assertEqual(self.race(epoch_id, "ref0"), ("inconclusive", "unfinished_game", 8))
        self.submit_batch(epoch_id, "ref1", lambda _: True)
        candidate = self.state.conn.execute(
            """SELECT incomplete FROM candidates WHERE run_id=(
               SELECT run_id FROM epochs WHERE epoch_id=?)""", (epoch_id,)).fetchone()
        self.assertEqual(candidate[0], 1)
        self.assertEqual(self._count(
            "SELECT COUNT(*) FROM champion_events WHERE run_id=("
            "SELECT run_id FROM epochs WHERE epoch_id=?)", epoch_id), 0)

    def test_enable_on_running_epoch_applies_to_next_generation(self):
        epoch_id = self.state.create_epoch(
            self.spec_config(spec_over={"hof_interval": 99}))["epoch_id"]
        self.state.update_breed_params(epoch_id, {"matchup_racing": True})
        self.submit_batch(epoch_id, "ref0", lambda _: True)
        self.submit_batch(epoch_id, "ref1", lambda _: True)
        self.assertEqual(self.state.epoch(epoch_id)["current_generation"], 1)
        self.assertEqual(self._phase(epoch_id, 1), "matchup")
        self.assertEqual(self._count(
            "SELECT COUNT(*) FROM matchup_races WHERE epoch_id=? AND generation=1", epoch_id), 4)


class TestSpecHTTP(_ServerFixture, unittest.TestCase):
    """The live server accepts a spec epoch over POST and plans gen 0."""

    def test_post_spec_epoch_enqueues_gen0(self):
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "breed_strategy": "mesb-lexicase", "seed_strategy": "tiers",
            "population": 2, "games_per_matchup": 4, "max_generations": 2,
            "name": "http-spec",
            "spec": {"num_seeds": 4, "seed_race_after": 2, "seed_games": 8,
                     "stage1_games": 4, "gauntlet_size": 2},
        })
        self.assertEqual(status, 200)
        epoch_id = created["epoch_id"]
        status, epoch = self._get(f"/api/epochs/{epoch_id}")
        self.assertEqual(status, 200)
        self.assertEqual(epoch["current_generation"], 0)
        # 4 seeds: 2 full (4/opp x 2 opps = 8 games) + 2 stage-1 (2/opp x 2 = 4).
        self.assertEqual(epoch["queue"].get("pending"), 24)

    def test_post_spec_with_funnel_rejected(self):
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "breed_strategy": "mesb-lexicase", "funnel": {}, "spec": {},
        })
        self.assertEqual(status, 400)
        self.assertIn("mutually exclusive", body["error"])

    def test_matchup_controls_can_be_updated_over_http(self):
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "breed_strategy": "mesb-lexicase", "seed_strategy": "tiers",
            "population": 2, "games_per_matchup": 4, "max_generations": 2,
            "spec": {"num_seeds": 2, "gauntlet_size": 2},
        })
        self.assertEqual(status, 200)
        epoch_id = created["epoch_id"]
        status, result = self._post(
            f"/admin/api/epochs/{epoch_id}/breed_params",
            {"params": {"matchup_racing": True, "matchup_min_games": 16,
                        "matchup_max_games": 32, "matchup_batch_games": 12}})
        self.assertEqual(status, 200)
        self.assertTrue(result["spec"]["matchup_racing"])
        self.assertEqual(result["spec"]["matchup_min_games"], 16)
        self.assertEqual(result["spec"]["matchup_max_games"], 32)
        self.assertEqual(result["spec"]["matchup_batch_games"], 12)
        status, _ = self._post(
            f"/admin/api/epochs/{epoch_id}/breed_params",
            {"params": {"matchup_max_games": 31}})
        self.assertEqual(status, 400)
        status, _ = self._post(
            f"/admin/api/epochs/{epoch_id}/breed_params",
            {"params": {"matchup_batch_games": 3}})
        self.assertEqual(status, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
