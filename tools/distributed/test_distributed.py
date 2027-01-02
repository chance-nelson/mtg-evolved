#!/usr/bin/env python3
"""
Tests for the distributed GA command-and-control core and client.

No engine, no vectors, no network beyond localhost: the GA machinery that needs
the 0.5 GB vector matrix is replaced with a tiny stub graph, and the HTTP tests
run the real server on an ephemeral port.

Run: python3 -m unittest discover -s tools/distributed -p 'test_*.py' -v
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

# Importable from any cwd (e.g. `unittest discover` from the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from c2_core import (MAX_GAME_RETRIES, MAX_RETRY_TIMEOUT_SEC, C2Error, C2State,
                     EpochConfig, pool_seed_for)
import deck_ga_db
from c2_server import build_server
from client import (ClientError, DryRunSession, FairShare, GameClient, PoolRunner,
                    RefillPolicy, ServerPacer)
from mana_solver import build_land_table

# A synthetic "implemented" set — small enough to reason about, realistic enough
# for DeckState repair and deck validation to behave like the real thing.
IMPLEMENTED = {
    "Lightning Bolt", "Lightning Strike", "Giant Growth", "Counterspell", "Mind Rot",
    "Mountain", "Forest", "Island", "Plains", "Swamp",
}
NONBASIC = ["Lightning Bolt", "Lightning Strike", "Giant Growth", "Counterspell", "Mind Rot"]
LANDS = {"Mountain", "Forest", "Island", "Plains", "Swamp"}


def _new_pipeline_card_meta() -> dict:
    """Scryfall-shaped metadata for the new-pipeline tests: the make_decks cards
    (so seed/pool decks resolve), a multi-colour staple pool for tier seeding,
    and the five basics with oracle text the land-table parser can read. Field
    names mirror atomic_cards.json."""
    meta: dict[str, dict] = {}
    spells = {
        "Lightning Bolt": ("{R}", 1, "Instant", ["R"]),
        "Lightning Strike": ("{R}", 2, "Sorcery", ["R"]),
        "Giant Growth": ("{G}", 1, "Instant", ["G"]),
        "Counterspell": ("{U}", 2, "Instant", ["U"]),
        "Mind Rot": ("{B}", 1, "Sorcery", ["B"]),
    }
    for rank, (name, (cost, mv, typ, idt)) in enumerate(sorted(spells.items())):
        meta[name] = {"manaCost": cost, "manaValue": mv, "types": [typ],
                      "colorIdentity": idt, "edhrecRank": 100 + rank, "text": None,
                      "supertypes": [], "subtypes": []}
    for colour in ("W", "U", "B", "R", "G"):
        for mv in (1, 2, 3, 4):
            cost = (f"{{{mv - 1}}}" if mv > 1 else "") + f"{{{colour}}}"
            meta[f"Pool{colour}{mv}"] = {
                "manaCost": cost, "manaValue": mv, "types": ["Creature"],
                "colorIdentity": [colour], "edhrecRank": 1000 + mv * 10,
                "text": None, "supertypes": [], "subtypes": []}
    for name, sym, sub in (("Mountain", "R", "Mountain"), ("Forest", "G", "Forest"),
                           ("Island", "U", "Island"), ("Plains", "W", "Plains"),
                           ("Swamp", "B", "Swamp")):
        meta[name] = {"manaCost": None, "manaValue": 0, "types": ["Land"],
                      "colorIdentity": [], "edhrecRank": None,
                      "text": f"{{T}}: Add {{{sym}}}.",
                      "supertypes": ["Basic"], "subtypes": ["Basic", sub]}
    return meta


CARD_META = _new_pipeline_card_meta()


class StubGraph:
    """Stands in for CardGraph: mutation walks cycle through the nonbasic names."""

    def __init__(self):
        self.valid_stems = list(NONBASIC)

    def name_for_stem(self, stem):
        return stem

    def neighbors(self, stem, budget):
        return [n for n in NONBASIC if n != stem]


def write_dck(path: Path, name: str, counts: dict) -> None:
    lines = ["[metadata]", f"Name={name}", "[Main]"]
    for card, n in sorted(counts.items()):
        lines.append(f"{n} {card}")
    path.write_text("\n".join(lines) + "\n")


def make_decks(root: Path) -> tuple[list[str], list[str]]:
    """Two seed decks and two pool decks, all 60 cards, all synthetic-implemented."""
    root.mkdir(parents=True, exist_ok=True)
    aggro = {"Lightning Bolt": 4, "Lightning Strike": 4, "Giant Growth": 4,
             "Mountain": 20, "Forest": 28}
    control = {"Counterspell": 4, "Mind Rot": 4, "Giant Growth": 4,
               "Island": 24, "Plains": 24}
    seeds = []
    for i, deck in enumerate([aggro, control]):
        p = root / f"seed{i}.dck"
        write_dck(p, f"seed{i}", deck)
        seeds.append(str(p))
    pool = []
    for i, deck in enumerate([aggro, control]):
        p = root / f"pool{i}.dck"
        write_dck(p, f"ref{i}", deck)
        pool.append(str(p))
    return seeds, pool


def fake_row(unit: dict, winner_seat: int = 0) -> str:
    """A syntactically valid results row for a leased work unit."""
    deck_a, deck_b = unit["deck_a"], unit["deck_b"]
    winner = deck_a["name"] if winner_seat == 0 else deck_b["name"]
    return ",".join([
        f"{deck_a['name']}-vs-{deck_b['name']}", "0",
        deck_a["name"], deck_b["name"], str(unit["seed"]),
        str(winner_seat), winner, "20", "180", "1000",
        "13", "11", "true", "0", "", "", f"hash{unit['seed']}",
    ])


def drain_epoch(state: C2State, client: str = "drainer",
                winner=lambda cand: True) -> None:
    """Submit results for every pending unit until the queue is empty.

    A generation that finishes mid-drain breeds the next one, whose units
    appear as pending and are drained in the same pass — so this runs an epoch
    to completion. `winner(candidate)` decides who wins; seat mirroring is
    respected (the candidate may sit on either seat)."""
    while True:
        units = state.conn.execute(
            "SELECT game_id, candidate, deck_a_json, deck_b_json, seed "
            "FROM work_units WHERE state='pending'").fetchall()
        if not units:
            return
        for game_id, cand, da, db_, seed in units:
            unit = {"game_id": game_id, "seed": seed,
                    "deck_a": json.loads(da), "deck_b": json.loads(db_)}
            winner_seat = 0 if winner(cand) else 1
            if unit["deck_a"]["name"] != cand:
                winner_seat = 1 - winner_seat
            state.submit_result(game_id, client, fake_row(unit, winner_seat))


class CoreFixture(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="c2test-"))
        self.seeds, self.pool = make_decks(self.tmp / "decks")
        self.state = self.make_state()

    def tearDown(self):
        self.state.conn.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def make_state(self, **kw) -> C2State:
        state = C2State(
            self.tmp / "c2.db", self.tmp / "data",
            implemented_names=IMPLEMENTED,
            lease_sec=kw.pop("lease_sec", 600.0),
            max_attempts=kw.pop("max_attempts", 3),
        )
        # Inject the GA machinery the real server would build from vectors/engine.
        state._graph = StubGraph()
        state._lands = LANDS
        state._fill_universe = list(NONBASIC)
        state._card_meta = CARD_META
        state._land_table = build_land_table(CARD_META)
        return state

    def small_config(self, **over) -> EpochConfig:
        base = dict(
            seed_decks=self.seeds, pool=self.pool,
            population=2, games_per_matchup=2, max_generations=1,
            seed=4242, name="test-epoch",
        )
        base.update(over)
        return EpochConfig(**base)

    def fake_row(self, unit: dict, winner_seat: int = 0) -> str:
        return fake_row(unit, winner_seat)


class TestQueue(CoreFixture):
    def test_create_epoch_enqueues_paired_games(self):
        result = self.state.create_epoch(self.small_config(population=2, games_per_matchup=2))
        epoch_id = result["epoch_id"]
        units = self.state.conn.execute(
            "SELECT game_id, candidate, opp_name, seed, deck_a_json, deck_b_json "
            "FROM work_units WHERE epoch_id=? ORDER BY work_id", (epoch_id,),
        ).fetchall()
        # 2 candidates x 2 pool decks x 2 games = 8 units.
        self.assertEqual(len(units), 8)
        for i, (game_id, cand, opp, seed, da, db_) in enumerate(units):
            self.assertIn(cand, ("g0_c00", "g0_c01"))
            self.assertIn(opp, ("ref0", "ref1"))
            # Seeds pair candidates: same (pool, game) -> same seed across candidates.
            pi = int(opp[3:])
            game = int(game_id.rsplit("-", 1)[1])
            self.assertEqual(seed, pool_seed_for(4242, pi, game))
            # Seat mirroring: even game -> candidate seat0 (deck_a), odd -> seat1.
            deck_a = json.loads(da)
            if game % 2 == 0:
                self.assertEqual(deck_a["name"], cand)
            else:
                self.assertEqual(deck_a["name"], opp)
            # Decks carry real card counts.
            self.assertGreater(sum(json.loads(da)["cards"].values()), 0)
            self.assertGreater(sum(json.loads(db_)["cards"].values()), 0)

    def test_assign_leases_up_to_capacity_and_requeues_on_expiry(self):
        self.state.create_epoch(self.small_config())
        first = self.state.assign_work("client-a", 4)
        self.assertEqual(len(first), 4)
        second = self.state.assign_work("client-b", 4)
        self.assertEqual(len(second), 4)
        self.assertEqual({u["game_id"] for u in first} & {u["game_id"] for u in second}, set())
        # Nothing left pending.
        self.assertEqual(self.state.assign_work("client-c", 10), [])
        # Expire client-a's lease -> its 4 units go back to the queue, attempts kept.
        self.state.conn.execute(
            "UPDATE work_units SET lease_until=? WHERE client_id='client-a'",
            (time.time() - 1,),
        )
        self.state.conn.commit()
        released = self.state.release_expired_leases()
        self.assertEqual(released, 4)
        again = self.state.assign_work("client-c", 4)
        self.assertEqual(len(again), 4)
        self.assertTrue(all(u["game_id"] in {x["game_id"] for x in first} for u in again))
        # Attempts accumulate; after MAX_ATTEMPTS expiries the unit is retried
        # with a longer timeout, and once retries run out it fails loudly.
        for _ in range(self.state.MAX_ATTEMPTS * (1 + MAX_GAME_RETRIES)):
            self.state.assign_work("client-c", 4)
            self.state.conn.execute(
                "UPDATE work_units SET lease_until=? WHERE state='assigned'",
                (time.time() - 1,),
            )
            self.state.conn.commit()
            self.state.release_expired_leases()
        failed = self.state.conn.execute(
            "SELECT COUNT(*), MIN(timeout_sec) FROM work_units WHERE state='failed'").fetchone()
        self.assertEqual(failed, (4, MAX_RETRY_TIMEOUT_SEC))

    def unfinished_row(self, unit: dict, reason: str) -> str:
        fields = self.fake_row(unit).split(",")
        for name, value in (("winnerSeat", ""), ("winnerBot", ""),
                            ("completed", "false"), ("drawReason", reason)):
            fields[deck_ga_db.RESULT_FIELDS.index(name)] = value
        return ",".join(fields)

    def stored(self, unit: dict):
        return self.state.conn.execute(
            "SELECT state, seed, timeout_sec FROM work_units WHERE game_id=?",
            (unit["game_id"],)).fetchone()

    def test_unfinished_games_are_requeued_by_kind(self):
        self.state.create_epoch(self.small_config())
        slow, looping, broken = self.state.assign_work("client-a", 3)

        for unit, reason in ((slow, "timeout(900s;watchdog)"),
                             (looping, "stuck(turn=9;step=UPKEEP)")):
            outcome = self.state.submit_result(
                unit["game_id"], "client-a", self.unfinished_row(unit, reason))
            self.assertEqual(outcome, {"accepted": True, "reason": "requeued"})

        self.state.submit_result(broken["game_id"], "client-a",
                                 self.unfinished_row(broken, "error(boom)"))

        self.assertEqual(self.stored(slow), ("pending", slow["seed"], 1800))
        self.assertEqual(self.stored(looping)[::2], ("pending", 900))
        self.assertNotEqual(self.stored(looping)[1], looping["seed"])
        self.assertEqual(self.stored(broken)[0], "done")

    def test_requeue_stops_after_the_retry_limit(self):
        self.state.create_epoch(self.small_config())
        unit = self.state.assign_work("client-a", 1)[0]
        row = self.unfinished_row(unit, "timeout(900s;watchdog)")

        for _ in range(MAX_GAME_RETRIES):
            self.state.submit_result(unit["game_id"], "client-a", row)

        self.assertEqual(self.stored(unit)[0], "pending")
        self.state.submit_result(unit["game_id"], "client-a", row)
        self.assertEqual(self.stored(unit)[0], "done")

    def test_release_requeues_own_units_without_counting_the_attempt(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        ids = [u["game_id"] for u in self.state.assign_work("client-a", 2)]

        def rows():
            return self.state.conn.execute(
                "SELECT state, client_id, lease_until, attempts FROM work_units "
                "WHERE game_id IN (?,?) ORDER BY work_id", ids).fetchall()

        self.assertEqual(self.state.release_leases("client-b", ids), 0)

        # More releases than MAX_ATTEMPTS, and the units are still not failed.
        for _ in range(self.state.MAX_ATTEMPTS + 1):
            self.assertEqual(self.state.release_leases("client-a", ids), 2)
            self.assertEqual(rows(), [("pending", None, None, 0)] * 2)
            self.state.assign_work("client-a", 2)

        # Released after its epoch stopped: dropped rather than queued again.
        self.state.stop_epoch(epoch_id)
        self.assertEqual(self.state.release_leases("client-a", ids), 2)
        self.assertEqual([r[0] for r in rows()], ["failed", "failed"])

    def test_rename_epoch(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]

        self.state.rename_epoch(epoch_id, "  Chance's run ")
        self.assertEqual(self.state.epoch(epoch_id)["name"], "Chance's run")

        for bad in ("   ", "x" * 121, None):
            with self.assertRaises(C2Error):
                self.state.rename_epoch(epoch_id, bad)

        with self.assertRaises(C2Error):
            self.state.rename_epoch(epoch_id + 1, "missing")

    def test_paused_epoch_is_not_leased_until_resumed(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        leased = self.state.assign_work("client-a", 1)[0]["game_id"]

        self.state.set_epoch_paused(epoch_id, True)
        self.assertTrue(self.state.epoch(epoch_id)["paused"])
        self.assertEqual(self.state.assign_work("client-b", 4), [])

        # A game handed back while paused stays queued.
        self.assertEqual(self.state.release_leases("client-a", [leased]), 1)
        self.assertEqual(self.state.assign_work("client-b", 4), [])

        self.state.set_epoch_paused(epoch_id, False)
        self.assertEqual(self.state.assign_work("client-b", 1)[0]["game_id"], leased)

        self.state.stop_epoch(epoch_id)
        with self.assertRaises(C2Error):
            self.state.set_epoch_paused(epoch_id, True)

    def test_engine_errors_fail_after_max_attempts_without_retries(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        bad = self.state.assign_work("client-a", 1)[0]["game_id"]

        def row():
            return self.state.conn.execute(
                "SELECT state, attempts, retries, error FROM work_units WHERE game_id=?",
                (bad,)).fetchone()

        self.assertEqual(self.state.fail_leases("client-b", [(bad, "boom")]), 0)

        for _ in range(self.state.MAX_ATTEMPTS - 1):
            self.assertEqual(self.state.fail_leases("client-a", [(bad, "boom")]), 1)
            self.assertEqual(row()[0], "pending")
            self.assertEqual(self.state.assign_work("client-a", 1)[0]["game_id"], bad)

        self.state.fail_leases("client-a", [(bad, "boom")])
        self.assertEqual(self.state.recover_bad_games(epoch_id)["requeued"], 0)
        self.assertEqual(row(), ("failed", 3, 0, "engine error: boom"))

    def test_renew_leases_extends_only_own_units(self):
        self.state.create_epoch(self.small_config())
        units = self.state.assign_work("client-a", 4)
        ids = [u["game_id"] for u in units]
        self.state.conn.execute("UPDATE work_units SET lease_until=1.0")
        self.state.conn.commit()
        renewed = self.state.renew_leases("client-a", ids)
        self.assertEqual(renewed, 4)
        future = self.state.conn.execute(
            "SELECT MIN(lease_until) FROM work_units WHERE client_id='client-a'").fetchone()[0]
        self.assertGreater(future, time.time())
        # Another client cannot renew someone else's leases.
        self.assertEqual(self.state.renew_leases("client-b", ids), 0)

    def test_submit_validates_row_against_unit(self):
        self.state.create_epoch(self.small_config())
        unit = self.state.assign_work("client-a", 1)[0]
        # Wrong seed -> rejected.
        bad = self.fake_row(unit).replace(str(unit["seed"]), "999999", 1)
        with self.assertRaises(C2Error):
            self.state.submit_result(unit["game_id"], "client-a", bad)
        # Wrong bots -> rejected (replace every occurrence, seats included).
        bad2 = self.fake_row(unit).replace(unit["deck_a"]["name"], "Bogus Deck")
        with self.assertRaises(C2Error):
            self.state.submit_result(unit["game_id"], "client-a", bad2)
        # Unknown game -> 404.
        with self.assertRaises(C2Error) as ctx:
            self.state.submit_result("nope", "client-a", self.fake_row(unit))
        self.assertEqual(ctx.exception.status, 404)
        # Good row -> accepted, unit done, duplicate rejected.
        self.assertTrue(self.state.submit_result(
            unit["game_id"], "client-a", self.fake_row(unit))["accepted"])
        self.assertEqual(
            self.state.conn.execute(
                "SELECT state FROM work_units WHERE game_id=?",
                (unit["game_id"],)).fetchone()[0], "done")
        outcome = self.state.submit_result(unit["game_id"], "client-a", self.fake_row(unit))
        self.assertFalse(outcome["accepted"])

    def test_watchdog_draw_row_settles_unit_as_draw(self):
        """A watchdog-killed game yields a draw row (empty winner, completed=false,
        drawReason=timeout(...watchdog)); once its retries are spent the
        server records it as a draw, so the unit settles instead of being
        requeued forever. Mirrors MatchSeries.watchdogDrawRow."""
        self.state.create_epoch(self.small_config())
        unit = self.state.assign_work("client-a", 1)[0]
        deck_a, deck_b = unit["deck_a"], unit["deck_b"]
        # No winner, unknown turn/action counts (the hung action never returned),
        # and the watchdog drawReason — exactly the row MatchSeries.watchdogDrawRow emits.
        row = ",".join([
            f"{deck_a['name']}-vs-{deck_b['name']}", "0",
            deck_a["name"], deck_b["name"], str(unit["seed"]),
            "", "", "0", "0", "960000",
            "", "", "false", "0", "timeout(900s;watchdog)", "", "",
        ])
        for _ in range(MAX_GAME_RETRIES + 1):
            outcome = self.state.submit_result(unit["game_id"], "client-a", row)
            self.assertTrue(outcome["accepted"], outcome)

        # Out of retries, the unit is done — it will not be requeued again.
        state = self.state.conn.execute(
            "SELECT state FROM work_units WHERE game_id=?",
            (unit["game_id"],)).fetchone()[0]
        self.assertEqual(state, "done")
        # The game landed in the tracking table as a draw with the watchdog reason.
        game = self.state.conn.execute(
            "SELECT outcome, winner_bot, draw_reason FROM games "
            "WHERE draw_reason='timeout(900s;watchdog)'").fetchone()
        self.assertIsNotNone(game, "watchdog draw row was not ingested")
        self.assertEqual(game[0], "draw")
        self.assertIsNone(game[1])
        self.assertEqual(game[2], "timeout(900s;watchdog)")


class TestEpochFlow(CoreFixture):
    def test_full_epoch_completes_with_fitness_and_champion(self):
        epoch_id = self.state.create_epoch(
            self.small_config(population=2, games_per_matchup=2, max_generations=1)
        )["epoch_id"]
        # Play every game with a deterministic pattern: g0_c00 wins its pool games,
        # g0_c01 loses all — fitness must reflect that.
        while True:
            units = self.state.conn.execute(
                "SELECT game_id, candidate, deck_a_json, deck_b_json, seed "
                "FROM work_units WHERE state='pending'").fetchall()
            if not units:
                break
            for game_id, cand, da, db_, seed in units:
                unit = {"game_id": game_id, "seed": seed,
                        "deck_a": json.loads(da), "deck_b": json.loads(db_)}
                winner_seat = 0 if cand == "g0_c00" else 1
                # Respect seat mirroring: the candidate may be on either seat.
                if unit["deck_a"]["name"] != cand:
                    winner_seat = 1 - winner_seat
                self.state.submit_result(game_id, "client-x",
                                         self.fake_row(unit, winner_seat))
        epoch = self.state.epoch(epoch_id)
        self.assertEqual(epoch["status"], "complete")
        # A zero win rate also incurs the downside penalty.
        db = self.state.conn
        stats = dict(db.execute(
            """SELECT c.name, c.fitness FROM candidates c
               JOIN generations g ON g.gen_id=c.gen_id WHERE g.run_id=?""",
            (epoch["run_id"],)).fetchall())
        self.assertAlmostEqual(stats["g0_c00"], 1.0)
        self.assertAlmostEqual(stats["g0_c01"], -0.125)
        # Games landed in the tracking table.
        games = db.execute(
            "SELECT COUNT(*) FROM games gr JOIN generations g ON g.gen_id=gr.gen_id "
            "WHERE g.run_id=?", (epoch["run_id"],)).fetchone()[0]
        self.assertEqual(games, 8)
        # Champion event + champion deck artifact.
        champ = db.execute(
            "SELECT fitness FROM champion_events WHERE run_id=?", (epoch["run_id"],)).fetchall()
        self.assertEqual(len(champ), 1)
        self.assertAlmostEqual(champ[0][0], 1.0)
        champ_decks = list(Path(self.state.conn.execute(
            "SELECT run_dir FROM runs WHERE run_id=?", (epoch["run_id"],)
        ).fetchone()[0]).glob("champion-gen*.dck"))
        self.assertEqual(len(champ_decks), 1)

    def test_existing_epoch_without_fitness_model_keeps_legacy_scoring(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        row = self.state.conn.execute(
            "SELECT config_json FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
        config = json.loads(row[0])
        self.assertEqual(config.pop("fitness_model"), "downside")
        self.state.conn.execute("UPDATE epochs SET config_json=? WHERE epoch_id=?",
                                (json.dumps(config), epoch_id))
        self.state.conn.commit()
        drain_epoch(self.state, winner=lambda cand: False)
        fitness = self.state.conn.execute(
            "SELECT fitness FROM candidates WHERE run_id=(SELECT run_id FROM epochs "
            "WHERE epoch_id=?)", (epoch_id,)).fetchall()
        self.assertTrue(all(value == 0.0 for (value,) in fitness))

    def test_candidate_rank_prioritizes_complete_evaluations(self):
        import admin_api

        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        drain_epoch(self.state)
        candidates = dict(self.state.conn.execute(
            "SELECT name, cand_id FROM candidates WHERE run_id="
            "(SELECT run_id FROM epochs WHERE epoch_id=?)", (epoch_id,)).fetchall())
        self.state.conn.execute("UPDATE candidates SET fitness=1, incomplete=1 WHERE cand_id=?",
                                (candidates["g0_c00"],))
        self.state.conn.execute("UPDATE candidates SET fitness=0, incomplete=0 WHERE cand_id=?",
                                (candidates["g0_c01"],))
        self.state.conn.commit()
        complete = admin_api.candidate(self.state, candidates["g0_c01"])
        self.assertEqual(complete["candidate"]["fitness_model"], "downside")
        self.assertEqual(complete["gen_rank"], 1)

    def test_automatic_holdout_is_atomic_and_retries(self):
        hdir = self.state.data_dir / "holdout_decks"
        hdir.mkdir(parents=True)
        for i in range(4):
            write_dck(hdir / f"hold{i}.dck", f"hold{i}", {
                "Lightning Bolt": 4, "Lightning Strike": 4, "Giant Growth": 4,
                "Mountain": 16 + i, "Forest": 32 - i,
            })
        shutil.copyfile(self.pool[0], hdir / "hold-copy.dck")
        epoch_id = self.state.create_epoch(
            self.small_config(max_generations=11, elites=1))["epoch_id"]
        drain_epoch(self.state)
        schedule = self.state.holdout_status(epoch_id)["automatic"]
        self.assertEqual([(s["generation"], s["status"]) for s in schedule], [(10, "pending")])
        training_games = self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0]
        original_create = self.state.create_match
        calls = 0

        def fail_second(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise C2Error("temporary holdout error")
            return original_create(*args, **kwargs)

        with patch.object(self.state, "create_match", side_effect=fail_second):
            self.state.tick()
        self.assertEqual(self.state.conn.execute(
            "SELECT COUNT(*) FROM holdout_runs").fetchone()[0], 0)
        self.assertEqual(self.state.conn.execute(
            "SELECT COUNT(*) FROM user_matches WHERE kind='holdout'").fetchone()[0], 0)
        pending = self.state.holdout_status(epoch_id)["automatic"][0]
        self.assertIn("temporary holdout error", pending["error"])
        self.state.conn.execute("UPDATE holdout_schedules SET next_attempt=0")
        self.state.conn.commit()

        self.state.tick()
        self.state.tick()
        status = self.state.holdout_status(epoch_id)
        self.assertEqual(status["automatic"][0]["status"], "queued")
        self.assertEqual(len(status["candidates"]), 1)
        self.assertEqual(len(status["candidates"][0]["runs"]), 4)
        self.assertEqual(status["holdout_decks"], [f"hold{i}" for i in range(4)])
        champion_id = self.state.conn.execute(
            "SELECT cand_id FROM champion_events ORDER BY fitness DESC, rowid LIMIT 1").fetchone()[0]
        self.assertEqual(status["candidates"][0]["cand_id"], champion_id)
        self.assertTrue(all(r["generation"] == 10 for r in status["candidates"][0]["runs"]))
        self.assertEqual(self.state.conn.execute(
            "SELECT COUNT(*) FROM match_games").fetchone()[0], 16)
        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0],
                         training_games)
        self.assertIsNone(status["automatic"][0]["holdout_score"])
        while units := self.state.assign_work("holdout-test", 16):
            for unit in units:
                self.state.submit_result(unit["game_id"], "holdout-test", fake_row(unit, 0))
        automatic = self.state.holdout_status(epoch_id)["automatic"][0]
        self.assertEqual(automatic["holdout_score"], 0.5)
        self.assertEqual(automatic["training_score"], 1.0)
        self.assertEqual(automatic["gap"], -0.5)
        self.state.conn.execute(
            "UPDATE match_games SET row_text='invalid' WHERE game_id=(SELECT MIN(game_id) "
            "FROM match_games)")
        self.state.conn.commit()
        automatic = self.state.holdout_status(epoch_id)["automatic"][0]
        self.assertIsNone(automatic["holdout_score"])
        self.assertEqual(automatic["invalid"], 1)
        self.assertEqual(automatic["wins"] + automatic["losses"] + automatic["draws"], 15)

    def test_second_generation_breeds_from_results(self):
        # population 3 with 1 elite forces the crossover-children path (the
        # population==elites case never breeds children — that gap hid a bug
        # where children accessed .deck on raw DeckStates).
        epoch_id = self.state.create_epoch(
            self.small_config(population=3, games_per_matchup=2, max_generations=2, elites=1)
        )["epoch_id"]
        # Complete generation 0.
        self._drain_generation(epoch_id, 0)
        epoch = self.state.epoch(epoch_id)
        self.assertEqual(epoch["current_generation"], 1)
        self.assertEqual(epoch["status"], "running")
        # Generation 1 units exist, with lineage back to generation 0 names.
        units = self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND generation=1",
            (epoch_id,)).fetchone()[0]
        self.assertEqual(units, 12)  # 3 candidates x 2 pool x 2 games
        lineage = self.state.conn.execute(
            """SELECT c.parent_a, c.parent_b FROM candidates c JOIN generations g ON g.gen_id=c.gen_id
               WHERE g.run_id=(SELECT run_id FROM epochs WHERE epoch_id=?) AND g.idx=1""",
            (epoch_id,)).fetchall()
        self.assertEqual(len(lineage), 3)
        for parent, parent_b in lineage:
            self.assertTrue(parent.startswith("g0_c"), f"bad lineage {parent}")
        # At least one generation-1 candidate is a bred child (two parents),
        # not an elite copy.
        children = [row for row in lineage if row[1] is not None]
        self.assertGreaterEqual(len(children), 1)
        # Complete generation 1 -> epoch completes.
        self._drain_generation(epoch_id, 1)
        self.assertEqual(self.state.epoch(epoch_id)["status"], "complete")

    def _drain_generation(self, epoch_id: int, gen: int) -> None:
        while True:
            units = self.state.conn.execute(
                "SELECT game_id, candidate, deck_a_json, deck_b_json, seed "
                "FROM work_units WHERE epoch_id=? AND state='pending' AND generation=?",
                (epoch_id, gen)).fetchall()
            if not units:
                break
            for game_id, cand, da, db_, seed in units:
                unit = {"game_id": game_id, "seed": seed,
                        "deck_a": json.loads(da), "deck_b": json.loads(db_)}
                # Deterministic: candidate always wins.
                winner_seat = 0 if unit["deck_a"]["name"] == cand else 1
                self.state.submit_result(game_id, "client-x",
                                         self.fake_row(unit, winner_seat))

    def test_concurrent_final_submits_finish_generation_once(self):
        # Two clients submit the generation's last units at the same instant.
        # Exactly one must finish + breed it; the other's check_generations must
        # see current_generation moved on and no-op (the claim guard).
        epoch_id = self.state.create_epoch(
            self.small_config(population=1, games_per_matchup=1, max_generations=2)
        )["epoch_id"]
        units = self.state.conn.execute(
            "SELECT game_id, candidate, deck_a_json, deck_b_json, seed FROM work_units "
            "WHERE epoch_id=? AND state='pending'", (epoch_id,)).fetchall()
        self.assertEqual(len(units), 2)  # 1 candidate x 2 pool x 1 game
        rows = []
        for game_id, cand, da, db_, seed in units:
            unit = {"game_id": game_id, "seed": seed,
                    "deck_a": json.loads(da), "deck_b": json.loads(db_)}
            winner_seat = 0 if unit["deck_a"]["name"] == cand else 1
            rows.append((game_id, self.fake_row(unit, winner_seat)))

        barrier = threading.Barrier(2)
        errors = []

        def submit(idx):
            game_id, row = rows[idx]
            barrier.wait()
            try:
                self.state.submit_result(game_id, "client-race", row)
            except Exception as exc:  # noqa: BLE001 - surfaced in the assert below
                errors.append(exc)

        threads = [threading.Thread(target=submit, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertEqual([str(e) for e in errors], [])

        epoch = self.state.epoch(epoch_id)
        self.assertEqual(epoch["current_generation"], 1)
        self.assertEqual(epoch["status"], "running")
        # Generation 1 was bred exactly once: 1 candidate x 2 pool x 1 game.
        g1 = self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND generation=1",
            (epoch_id,)).fetchone()[0]
        self.assertEqual(g1, 2)
        gens = self.state.conn.execute(
            "SELECT COUNT(*) FROM generations WHERE run_id=? AND idx=0",
            (epoch["run_id"],)).fetchone()[0]
        self.assertEqual(gens, 1)

    def test_stop_epoch_drops_pending_units(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        self.state.assign_work("client-a", 2)
        self.state.stop_epoch(epoch_id)
        epoch = self.state.epoch(epoch_id)
        self.assertEqual(epoch["status"], "stopped")
        pending = self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND state='pending'",
            (epoch_id,)).fetchone()[0]
        self.assertEqual(pending, 0)
        # In-flight units stay assigned (their results are still accepted).
        assigned = self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND state='assigned'",
            (epoch_id,)).fetchone()[0]
        self.assertEqual(assigned, 2)

    def test_update_breed_params_live(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        out = self.state.update_breed_params(epoch_id, {"explore": 0.7, "shrink": True})
        self.assertEqual(out["breed_params"]["explore"], 0.7)
        out = self.state.update_breed_params(epoch_id, {"explore": None})
        self.assertNotIn("explore", out["breed_params"])
        self.assertTrue(out["breed_params"]["shrink"])
        for bad in ({"explore": 2}, {"nope": 1}, {"epsilon": "wide"}):
            with self.assertRaises(C2Error):
                self.state.update_breed_params(epoch_id, bad)
        self.state.stop_epoch(epoch_id)
        with self.assertRaises(C2Error):
            self.state.update_breed_params(epoch_id, {"explore": 0.5})

    def test_breed_strategy_validated_at_epoch_creation(self):
        with self.assertRaises(C2Error) as ctx:
            self.state.create_epoch(self.small_config(breed_strategy="nope"))
        self.assertIn("available", str(ctx.exception))
        with self.assertRaises(C2Error):
            self.state.create_epoch(self.small_config(breed_params="not-a-dict"))

    def test_champion_ladder_strategy_through_server(self):
        # The ladder breeds around the single best deck: every generation-1
        # candidate descends from the generation-0 champion.
        epoch_id = self.state.create_epoch(
            self.small_config(population=3, games_per_matchup=1, max_generations=2,
                              elites=1, breed_strategy="champion-ladder",
                              breed_params={"max_depth": 2}))["epoch_id"]
        self._drain_generation(epoch_id, 0)
        champ = self.state.conn.execute(
            """SELECT c.name FROM candidates c JOIN generations g ON g.gen_id=c.gen_id
               WHERE g.run_id=(SELECT run_id FROM epochs WHERE epoch_id=?) AND g.idx=0
               ORDER BY c.fitness DESC, c.name LIMIT 1""", (epoch_id,)).fetchone()[0]
        lineage = self.state.conn.execute(
            """SELECT c.parent_a, c.parent_b FROM candidates c
               JOIN generations g ON g.gen_id=c.gen_id
               WHERE g.run_id=(SELECT run_id FROM epochs WHERE epoch_id=?) AND g.idx=1""",
            (epoch_id,)).fetchall()
        self.assertEqual(len(lineage), 3)  # 1 elite clone + 2 ladder children
        for parent, parent_b in lineage:
            self.assertEqual(parent, champ)  # all from the champion, none from the runner-up
            self.assertIsNone(parent_b)
        self._drain_generation(epoch_id, 1)
        self.assertEqual(self.state.epoch(epoch_id)["status"], "complete")

    def test_crowded_crossover_strategy_through_server(self):
        # crowded-crossover: generation 1 = elite + crossover child + immigrant.
        epoch_id = self.state.create_epoch(
            self.small_config(population=3, games_per_matchup=1, max_generations=2,
                              elites=1, breed_strategy="crowded-crossover",
                              breed_params={"similarity_cap": 0.9,
                                            "immigrants": 1}))["epoch_id"]
        self._drain_generation(epoch_id, 0)
        cands = self.state.conn.execute(
            """SELECT c.parent_a, c.mutation_ops FROM candidates c
               JOIN generations g ON g.gen_id=c.gen_id
               WHERE g.run_id=(SELECT run_id FROM epochs WHERE epoch_id=?) AND g.idx=1""",
            (epoch_id,)).fetchall()
        self.assertEqual(len(cands), 3)
        immigrants = [c for c in cands if "immigrant" in json.loads(c[1])]
        self.assertEqual(len(immigrants), 1)
        self.assertIsNone(immigrants[0][0])  # no parents — random deck
        self._drain_generation(epoch_id, 1)
        self.assertEqual(self.state.epoch(epoch_id)["status"], "complete")

    def test_mutation_only_strategy_through_server(self):
        # The server breeds through the same registry as the local driver:
        # mutation-only children carry a single parent each.
        epoch_id = self.state.create_epoch(
            self.small_config(population=3, games_per_matchup=1, max_generations=2,
                              elites=1, breed_strategy="mutation-only"))["epoch_id"]
        self._drain_generation(epoch_id, 0)
        lineage = self.state.conn.execute(
            """SELECT c.parent_a, c.parent_b FROM candidates c
               JOIN generations g ON g.gen_id=c.gen_id
               WHERE g.run_id=(SELECT run_id FROM epochs WHERE epoch_id=?) AND g.idx=1""",
            (epoch_id,)).fetchall()
        self.assertEqual(len(lineage), 3)  # 1 elite + 2 single-parent children
        for parent, parent_b in lineage:
            self.assertIsNotNone(parent)
            self.assertIsNone(parent_b)  # mutation-only never records a second parent
        self._drain_generation(epoch_id, 1)
        self.assertEqual(self.state.epoch(epoch_id)["status"], "complete")

    def test_config_validation(self):
        with self.assertRaises(C2Error):
            self.state.create_epoch(EpochConfig(seed_decks=[], pool=self.pool))
        with self.assertRaises(C2Error):
            self.state.create_epoch(self.small_config(seed_decks=["/nope.dck"]))
        # NB: an extreme land_ratio is no longer a config error — basic lands are
        # exempt from the copy cap, so any ratio is feasible (fitness rejects the
        # degenerate ones). The old "land target exceeds 6x4 basics" guard is gone.
        # Unknown deck (not in implemented set) fails fast at creation.
        bad = self.tmp / "decks" / "bad.dck"
        write_dck(bad, "bad", {"Black Lotus": 4, "Mountain": 56})
        with self.assertRaises(C2Error):
            self.state.create_epoch(self.small_config(seed_decks=[str(bad)]))
        # boundary_recalibrate_every must be a positive generation interval.
        with self.assertRaises(C2Error):
            self.state.create_epoch(self.small_config(boundary_recalibrate_every=0))


class _ServerFixture:
    """Shared live-server fixture: real HTTP on an ephemeral port, token auth."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="c2http-"))
        cls.seeds, cls.pool = make_decks(cls.tmp / "decks")
        cls.state = C2State(cls.tmp / "c2.db", cls.tmp / "data",
                            implemented_names=IMPLEMENTED, lease_sec=60.0)
        cls.state._graph = StubGraph()
        cls.state._lands = LANDS
        cls.state._fill_universe = list(NONBASIC)
        card_list = cls.tmp / "card-list.txt"
        card_list.write_text("\n".join(sorted(IMPLEMENTED)) + "\n")

        import argparse
        Args = argparse.Namespace(
            db=str(cls.tmp / "c2.db"), data_dir=str(cls.tmp / "data"),
            host="127.0.0.1", port=0, token="secret-token",
            tick_sec=0.5, lease_sec=60.0, max_attempts=3,
            vectors=None, engine=None, oracle=None,
            card_list=str(card_list), card_db=None,
            required_engine_commit=getattr(cls, "required_engine_commit", None),
        )

        cls.httpd = build_server(Args)
        # The server builds its own C2State; give it the same stub machinery so
        # the tests are hermetic — no vector corpus, no oracle dump, no engine
        # checkout (a fresh clone has none of those).
        cls.httpd.c2_state._graph = StubGraph()
        cls.httpd.c2_state._lands = LANDS
        cls.httpd.c2_state._fill_universe = list(NONBASIC)
        cls.httpd.c2_state._card_meta = CARD_META
        cls.httpd.c2_state._land_table = build_land_table(CARD_META)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.state.conn.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _post(self, path, body=None, token="secret-token"):
        import urllib.error
        data = json.dumps(body).encode() if body is not None else b"{}"
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data,
                                     method="POST")
        req.add_header("Content-Type", "application/json")
        if token:
            req.add_header("X-C2-Token", token)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def _get(self, path, token="secret-token"):
        import urllib.error
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}")
        if token:
            req.add_header("X-C2-Token", token)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read())

    def _get_raw(self, path, token="secret-token"):
        import urllib.error
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}")
        if token:
            req.add_header("X-C2-Token", token)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, r.read().decode(), r.headers.get("Content-Type", "")
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read().decode(), exc.headers.get("Content-Type", "")


class TestNewEpoch(_ServerFixture, unittest.TestCase):
    """The panel's new-epoch form: its options source and create failures."""

    def _status_of_newest(self):
        return self._get("/api/epochs")[1]["epochs"][-1]["status"]

    def test_options_list_decks_for_the_server_token_only(self):
        self.httpd.c2_state.deck_dir = self.tmp / "decks"
        status, body = self._get("/admin/api/epoch_options")
        self.assertEqual(status, 200)
        self.assertLessEqual(set(self.seeds + self.pool), set(body["deck_files"]))
        self.assertNotIn("seed_decks", body["defaults"])
        self.assertIn(body["defaults"]["breed_strategy"], body["breed_strategies"])

        key = self._post("/admin/api/keys", {"name": "donor"})[1]["key"]["token"]
        self.assertEqual(self._get("/admin/api/epoch_options", token=key)[0], 403)
        self.assertEqual(self._post("/api/epochs", {}, token=key)[0], 403)

    def test_wrong_typed_setting_is_rejected(self):
        status, body = self._post("/api/epochs", {"seed_decks": self.seeds, "pool": self.pool,
                                                  "population": "many"})
        self.assertEqual(status, 400)
        self.assertIn("bad epoch config", body["error"])

    def test_failed_first_generation_leaves_the_epoch_stopped(self):
        state = self.httpd.c2_state

        def boom(epoch_id):
            raise RuntimeError("seeding failed")

        state.advance_generation = boom
        self.addCleanup(delattr, state, "advance_generation")
        status, _ = self._post("/api/epochs", {"seed_decks": self.seeds, "pool": self.pool})
        self.assertEqual(status, 500)
        self.assertEqual(self._status_of_newest(), "stopped")


class TestFairShare(unittest.TestCase):
    def share(self, others=129, since=None):
        f = FairShare(43)   # a quarter of 172 slots
        f.other_slots, f._work_since = others, since
        return f

    @staticmethod
    def status(pending, assigned=0, live=15):
        return {"pending": pending, "assigned": assigned, "live_clients": live}

    def test_no_backlog_while_others_are_still_waking_up(self):
        f = self.share()
        self.assertEqual(f.limit(0, 0, 36, self.status(1200), 0.0), 43)
        self.assertEqual(f.limit(40, 0, 36, self.status(1000, 150), 59.0), 3)
        self.assertEqual(f.limit(40, 0, 36, self.status(1000, 150), 60.0), 39)
        # The next run starts over.
        self.assertEqual(f.limit(0, 0, 36, self.status(0), 900.0), 0)
        self.assertEqual(f.limit(0, 0, 36, self.status(1200), 960.0), 43)

    def test_backlog_shrinks_with_the_queue(self):
        f = self.share(since=0.0)
        got = [f.limit(43, 0, 36, self.status(p, 170), 100.0) for p in (1000, 400, 100, 10, 0)]
        self.assertEqual(got, [36, 20, 5, 0, 0])

    def test_small_runs_are_split_by_slots(self):
        f = self.share(since=0.0)
        self.assertEqual(f.limit(0, 0, 36, self.status(40), 100.0), 10)
        self.assertEqual(f.limit(10, 0, 36, self.status(20, 20), 100.0), 0)
        self.assertEqual(f.limit(0, 0, 36, self.status(1, 0), 100.0), 1)

    def test_alone_on_the_network_nothing_is_held_back(self):
        self.assertEqual(self.share(others=0).limit(0, 0, 36, self.status(1000), 0.0), 79)
        f = FairShare(43)
        self.assertEqual(f.limit(0, 0, 36, self.status(1000, live=1), 0.0), 79)
        self.assertEqual(f.limit(0, 0, 36, self.status(1000, live=2), 0.0), 43)


class TestServerPacer(unittest.TestCase):
    def test_groups_ramp_up_and_fall_back(self):
        p, sizes = ServerPacer(), []
        for _ in range(5):
            sizes.append(p.group)
            p.ok(0.1, 0.0, submitted=True)
        self.assertEqual(sizes, [1, 2, 4, 8, 8])
        p.failed(0.0)
        self.assertEqual(p.group, 1)
        p.ok(0.1, 0.0, submitted=False)  # a mere probe proves little
        self.assertEqual(p.group, 1)

    def test_waits_grow_and_slow_answers_earn_a_pause(self):
        p = ServerPacer(5.0)
        waits = [p.failed(0.0) for _ in range(8)]
        for wait, base in zip(waits, [5, 10, 20, 40, 80, 120, 120, 120]):
            self.assertTrue(base * 0.5 <= wait <= base * 1.5, waits)
        p.ok(0.5, 100.0, submitted=True)
        self.assertEqual(p.next_at, 100.0)
        p.ok(4.0, 100.0, submitted=True)
        self.assertEqual(p.next_at, 104.0)


class TestRefillPolicy(unittest.TestCase):
    def policy(self, capacity=40, mean=None, **kw):
        p = RefillPolicy(capacity, **kw)
        if mean:
            p.observe(100 * mean, 100, 0)
        return p

    def test_without_measurements_it_only_fills_the_slots(self):
        p = self.policy()
        self.assertTrue(p.due(0, 0, 0.0))
        self.assertEqual(p.want(0, 0), 40)
        p.polled(40, 40, 0.0)
        self.assertFalse(p.due(40, 0, 100.0))
        self.assertFalse(p.due(38, 0, 100.0))
        self.assertTrue(p.due(37, 0, 100.0))

    def test_backlog_covers_one_period_at_the_measured_rate(self):
        self.assertEqual(self.policy(mean=100).backlog, 48)   # 0.4 games/s x 120s
        self.assertEqual(self.policy(mean=200).backlog, 24)
        self.assertEqual(self.policy(mean=1).backlog, 80)     # capped at 2x capacity

    def test_polls_only_when_the_backlog_runs_low(self):
        p = self.policy(mean=100)
        p.polled(48, 48, 0.0)
        self.assertFalse(p.due(40, 48, 60.0))
        self.assertFalse(p.due(40, 2, 60.0))
        self.assertTrue(p.due(40, 1, 60.0))
        self.assertEqual(p.want(40, 1), 47)

    def test_undelivered_results_reduce_the_lease(self):
        p = self.policy(mean=100)  # backlog 48
        self.assertEqual([p.want(40, 0, n) for n in (0, 8, 20, 56, 90)], [48, 48, 36, 0, 0])
        self.assertFalse(p.due(40, 0, 100.0, 56))

    def test_slow_server_gets_fewer_earlier_started_polls(self):
        p = self.policy(mean=100, max_backlog=1000)
        reserve = p.reserve
        p.server_took(10.0)
        self.assertEqual(p.period, 200.0)
        self.assertGreater(p.reserve, reserve)
        p.server_took(60.0)
        self.assertEqual(p.period, 300.0)

    def test_very_short_games_still_come_in_batches(self):
        p = self.policy(mean=0.5)
        p.polled(120, 120, 0.0)
        self.assertFalse(p.due(40, 41, 60.0))
        self.assertTrue(p.due(40, 40, 60.0))

    def test_mean_counts_long_games_still_running(self):
        # 10 slots for 60s: nine games of ~7s each on one slot, nine slots still busy.
        p = RefillPolicy(10)
        p.observe(600, 9, 60)
        self.assertAlmostEqual(p.mean_game_sec, 600 / 9)

    def test_old_measurements_fade(self):
        p = self.policy(mean=100)
        for _ in range(100):
            p.observe(40 * 100, 200, 100)  # now 20s per game
        self.assertLess(p.mean_game_sec, 21)

    def test_backs_off_when_dry(self):
        p = self.policy(mean=100)
        waits = []
        for _ in range(14):
            p.polled(40, 0, 200.0)
            waits.append(p.wait_sec)
        self.assertEqual(waits[:3] + waits[-1:], [5.0, 10.0, 15.0, 60.0])
        self.assertFalse(p.due(0, 0, 259.0))
        self.assertTrue(p.due(0, 0, 260.0))
        p.reset_backoff()
        self.assertEqual(p.wait_sec, 5.0)


class TestServerHTTP(_ServerFixture, unittest.TestCase):
    """Live-server tests: full client cycle against the real HTTP server."""

    def test_token_required_on_mutating_endpoints(self):
        status, _ = self._post("/api/register", {"client_id": "x", "capacity": 1}, token=None)
        self.assertEqual(status, 401)
        status, _ = self._post("/api/epochs", {"seed_decks": [], "pool": []}, token="wrong")
        self.assertEqual(status, 401)
        # The universal gate: even the formerly-open read endpoints demand a
        # credential — missing or bad -> immediate 401.
        for token in (None, "wrong"):
            status, _ = self._get("/api/health", token=token)
            self.assertEqual(status, 401)
        status, body = self._get("/api/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])

    def test_universal_gate_covers_every_api_route(self):
        # The panel page (assets) stays public; every API route 401s on a
        # missing or bad credential — including unknown routes and admin
        # routes, where the credential check runs before the 404/403 tier.
        status, body, _ = self._get_raw("/admin", token=None)
        self.assertEqual(status, 200)
        self.assertIn("MTG Evolved", body)
        gated = ("/api/health", "/api/epochs", "/api/epochs/1",
                 "/admin/api/session", "/admin/api/overview",
                 "/admin/api/leaderboard", "/admin/api/keys", "/api/nope")
        for path in gated:
            for token in (None, "wrong"):
                status, _ = self._get(path, token=token)
                self.assertEqual(status, 401, f"{path} token={token}")
        status, _ = self._post("/api/epochs", {}, token=None)
        self.assertEqual(status, 401)  # 401, not 403 — auth precedes the tier
        # With a valid credential, an unknown route 404s as before.
        status, _ = self._get("/api/nope")
        self.assertEqual(status, 404)

    def test_unknown_epoch_field_rejected(self):
        status, body = self._post("/api/epochs", {"seed_decks": self.seeds,
                                                  "pool": self.pool, "bogus": 1})
        self.assertEqual(status, 400)
        self.assertIn("bogus", body["error"])

    def test_request_connection_reset_raises_client_error(self):
        # A server that resets the connection mid-response (like the C2
        # restarting under a worker) must surface as a ClientError the main
        # loop can retry — not kill the worker with a bare ConnectionResetError.
        import socket
        import struct
        from client import ClientError, GameClient
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)

        def _reset():
            conn, _ = srv.accept()
            # SO_LINGER with a zero timeout makes close() send an RST.
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                            struct.pack("ii", 1, 0))
            conn.close()

        t = threading.Thread(target=_reset)
        t.start()
        client = GameClient(f"http://127.0.0.1:{srv.getsockname()[1]}", "rst-test",
                            work_dir=self.tmp / "rst-client", verbose=False)
        try:
            with self.assertRaises(ClientError):
                client._request("/api/health")
        finally:
            t.join(timeout=5)
            srv.close()

    def test_full_http_cycle_with_dry_run_client(self):
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 2, "games_per_matchup": 2, "max_generations": 1,
            "seed": 777, "name": "http-epoch",
        })
        self.assertEqual(status, 200)
        epoch_id = created["epoch_id"]

        client = GameClient(
            f"http://127.0.0.1:{self.port}", "http-client", token="secret-token",
            work_dir=self.tmp / "client", capacity=8, dry_run=True, verbose=False,
        )
        submitted = client.run_cycle()
        self.assertEqual(submitted, 8)
        # Second cycle: queue empty.
        self.assertEqual(client.run_cycle(), 0)

        status, epoch = self._get(f"/api/epochs/{epoch_id}")
        self.assertEqual(status, 200)
        self.assertEqual(epoch["status"], "complete")
        self.assertEqual(epoch["queue"].get("done"), 8)
        status, listing = self._get("/api/epochs")
        self.assertEqual(status, 200)
        self.assertTrue(any(e["epoch_id"] == epoch_id for e in listing["epochs"]))

    def test_lease_synced_from_server_grant(self):
        # The keepalive interval derives from the lease the server grants, not
        # the client's constructor default — a stale longer assumption makes
        # the first renewal land after a short lease expired, requeuing the
        # batch mid-flight (surfaced by the docker smoke at C2_LEASE_SEC=120).
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 2, "games_per_matchup": 2, "max_generations": 1,
        })
        self.assertEqual(status, 200)
        client = GameClient(
            f"http://127.0.0.1:{self.port}", "lease-client", token="secret-token",
            work_dir=self.tmp / "client-lease", capacity=8, dry_run=True,
            verbose=False, lease_sec=600.0,
        )
        self.assertEqual(client.lease_sec, 600.0)
        self.assertEqual(client.run_cycle(), 8)
        self.assertEqual(client.lease_sec, 60.0)  # the server's grant wins

    def test_run_forever_survives_multiple_cycles(self):
        # Regression: the keeper thread and the main loop shared one stop event,
        # so run_forever exited (exit 0) right after the first cycle. Docker's
        # restart policy masked it in E2E; this pins the fix.
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 1, "games_per_matchup": 2, "max_generations": 1,
        })
        epoch_id = created["epoch_id"]
        client = GameClient(
            f"http://127.0.0.1:{self.port}", "loop-client", token="secret-token",
            work_dir=self.tmp / "client2", capacity=8, dry_run=True,
            poll_interval=0.05, verbose=False, mode="batch",
        )
        calls = []
        orig = client.run_cycle

        def counting_cycle():
            calls.append(1)
            return orig()

        client.run_cycle = counting_cycle
        client.run_forever(max_cycles=3)
        self.assertGreaterEqual(len(calls), 2)
        _s, epoch = self._get(f"/api/epochs/{epoch_id}")
        self.assertEqual(epoch["queue"].get("done"), 4)  # 1 cand x 2 pool x 2 games

    # -- pool mode ---------------------------------------------------------------

    def _pool_client(self, name, games, **kw):
        """A queue of `games` games and a client to drain it, with every request logged."""
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool, "population": 1,
            "games_per_matchup": games // 2, "max_generations": 1,
        })
        self.assertEqual(status, 200)
        client = GameClient(
            f"http://127.0.0.1:{self.port}", name, token="secret-token",
            work_dir=self.tmp / name, verbose=False, **{"poll_interval": 0.05, "fair_share": False, **kw})
        client.log = lambda msg: logs.append(msg)
        requests, logs = [], []
        orig = client._request

        def recording(path, body=None, timeout=60.0):
            resp = orig(path, body, timeout)
            requests.append((path, body, resp))
            return resp

        client._request = recording
        return client, created["epoch_id"], requests, logs

    def _run_until_done(self, client, epoch_id, games, timeout=20):
        t = threading.Thread(target=client.run_forever)
        t.start()
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                _s, epoch = self._get(f"/api/epochs/{epoch_id}")
                if epoch["queue"].get("done") == games:
                    return
                time.sleep(0.05)
            self.fail(f"queue not drained: {epoch['queue']}")
        finally:
            client._shutdown.set()
            t.join(timeout=20)
            self.assertFalse(t.is_alive())

    def test_pool_works_from_a_backlog(self):
        client, epoch_id, requests, _ = self._pool_client(
            "pool-client", 80, capacity=8, dry_run=True, dry_run_game_sec=0.3,
            target_poll_sec=0.6)
        self._run_until_done(client, epoch_id, 80)
        polls = [(b["capacity"], len(r["games"])) for p, b, r in requests if p == "/api/work"]
        self.assertEqual(polls[0], (8, 8))
        granted = [got for _, got in polls if got]
        # Far fewer polls than games, and topped up rather than batch by batch.
        self.assertLess(len(granted), 25, polls)
        self.assertGreater(max(granted[1:]), 8, polls)
        self.assertLess(sum(p == "/api/results" for p, _, _ in requests), 40)

    def test_pool_keeps_playing_while_the_server_is_slow(self):
        client, epoch_id, requests, _ = self._pool_client(
            "slow-client", 40, capacity=4, dry_run=True, dry_run_game_sec=0.1,
            target_poll_sec=1.0, max_backlog=40)
        recording, fed_during_call, in_call = client._request, [], threading.Event()

        def slow(path, body=None, timeout=60.0):
            in_call.set()
            time.sleep(0.4)
            try:
                return recording(path, body, timeout)
            finally:
                in_call.clear()

        client._request = slow
        orig = client._dry_run_rows
        client._dry_run_rows = lambda games: (fed_during_call.append(in_call.is_set()), orig(games))[1]
        self._run_until_done(client, epoch_id, 40)
        self.assertGreater(sum(fed_during_call), 4)

    def _stop_while_playing(self, client, requests):
        """Stop `client` once it has leased games; returns the ids it released."""
        t = threading.Thread(target=client.run_forever)
        t.start()
        try:
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline and not any(
                    p == "/api/work" and r["games"] for p, _, r in requests):
                time.sleep(0.05)
            time.sleep(0.5)
        finally:
            client._shutdown.set()
            t.join(timeout=20)
        self.assertFalse(t.is_alive())

        leased = {g["game_id"] for p, _, r in requests if p == "/api/work" for g in r["games"]}
        released = {i for p, b, _ in requests if p == "/api/release" for i in b["game_ids"]}
        self.assertTrue(leased)
        self.assertEqual(released, leased)
        held = self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE client_id=? AND state='assigned'",
            (client.client_id,)).fetchone()[0]
        self.assertEqual(held, 0)
        return released

    def test_pool_shutdown_releases_unfinished_games(self):
        client, epoch_id, requests, _ = self._pool_client(
            "release-pool", 20, capacity=4, dry_run=True, dry_run_game_sec=600.0)
        self._stop_while_playing(client, requests)
        # Drop what went back to the queue: the server is shared between tests.
        self._post(f"/api/epochs/{epoch_id}/stop")

    def test_batch_shutdown_stops_the_engine_and_releases_games(self):
        client, epoch_id, requests, _ = self._pool_client(
            "release-batch", 20, capacity=4, mode="batch",
            gradle_cmd=[sys.executable, "-c", "import time; time.sleep(600)"])
        self._stop_while_playing(client, requests)
        self._post(f"/api/epochs/{epoch_id}/stop")

    def test_batch_result_keeps_engine_revision_from_start(self):
        old_commit, new_commit = "1" * 40, "2" * 40
        client, epoch_id, requests, _ = self._pool_client(
            "batch-provenance", 4, capacity=1, mode="batch")
        self.addCleanup(self._post, f"/api/epochs/{epoch_id}/stop")
        current = [old_commit]

        def play(_spec, _batch_dir, games):
            current[0] = new_commit
            return client._dry_run_rows(games)

        handler = self.httpd.RequestHandlerClass
        with patch.object(client, "_engine_commit", side_effect=lambda: current[0]), \
                patch.object(client, "_run_engine", side_effect=play), \
                patch.object(handler, "required_engine_commit", old_commit):
            self.assertEqual(client.run_cycle(), 1)

        submitted = [body for path, body, _ in requests if path == "/api/results"]
        self.assertEqual(submitted[0]["results"][0]["metadata"]["engine_commit"], old_commit)

    def test_pool_reports_engine_errors(self):
        client, epoch_id, requests, _ = self._pool_client(
            "error-pool", 4, capacity=2, dry_run=True, dry_run_game_sec=0.05)

        def errored(session):
            games, session._running = session._running, []
            return [{"gameId": g["game_id"], "error": "boom"} for _, g in games]

        with patch.object(DryRunSession, "finished", errored):
            t = threading.Thread(target=client.run_forever)
            t.start()
            try:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline and not any(
                        p == "/api/fail" for p, _, _ in requests):
                    time.sleep(0.05)
            finally:
                client._shutdown.set()
                t.join(timeout=20)

        reports = [(b, r) for p, b, r in requests if p == "/api/fail"]
        self.assertTrue(reports)
        self.assertEqual(reports[0][1]["recorded"], len(reports[0][0]["failures"]))
        self._post(f"/api/epochs/{epoch_id}/stop")

    def test_shutdown_survives_a_server_without_release(self):
        client, epoch_id, requests, logs = self._pool_client(
            "old-server", 4, capacity=2, dry_run=True, dry_run_game_sec=600.0)
        recording = client._request

        def old_server(path, body=None, timeout=60.0):
            if path == "/api/release":
                raise ClientError("/api/release -> HTTP 404", 404)
            return recording(path, body, timeout)

        client._request = old_server
        t = threading.Thread(target=client.run_forever)
        t.start()
        time.sleep(0.5)
        client._shutdown.set()
        t.join(timeout=20)
        self.assertFalse(t.is_alive())
        self.assertTrue(any("leaving their leases to expire" in m for m in logs), logs)
        self._post(f"/api/epochs/{epoch_id}/stop")
        # They are still leased to us; hand them back for the same reason.
        ids = [g["game_id"] for p, _, r in requests if p == "/api/work" for g in r["games"]]
        self._post("/api/release", {"client_id": "old-server", "game_ids": ids})

    def test_pool_shutdown_hands_in_finished_games(self):
        client, epoch_id, requests, _ = self._pool_client(
            "stop-client", 20, capacity=4, dry_run=True, dry_run_game_sec=0.3,
            target_poll_sec=60.0)
        t = threading.Thread(target=client.run_forever)
        t.start()
        time.sleep(1.5)
        client._shutdown.set()
        t.join(timeout=20)
        self.assertFalse(t.is_alive())
        _s, epoch = self._get(f"/api/epochs/{epoch_id}")
        self.assertGreater(epoch["queue"].get("done", 0), 0)
        # Drop the games it released: the server is shared between tests.
        self._post(f"/api/epochs/{epoch_id}/stop")

    FAKE_ENGINE = """
import json, os, sys, time
spec = json.load(open(next(a for a in sys.argv if "BatchSpec" in a).split("=", 1)[1]))
feed, out = spec["feedDir"], spec["outDir"]
os.makedirs(out + "/games")
played = 0
while True:
    closing = os.path.exists(feed + "/CLOSE")
    for name in sorted(n for n in os.listdir(feed) if n.endswith(".json")):
        for g in json.load(open(f"{feed}/{name}"))["games"]:
            played += 1
            a, b = g["deckA"]["name"], g["deckB"]["name"]
            if played == int(os.environ.get("FAKE_CRASH_AT", 0)) and "-00001/" in out + "/":
                open(out + "/finished.jsonl", "a").write('{"gameId": "torn')
                sys.exit(3)
            open(f"{out}/games/{g['gameId']}.jsonl", "w").write("stream\\n")
            row = f"{a}-vs-{b},0,{a},{b},{g['seed']},0,{a},20,180,1000,13,11,true,0,,,h"
            open(out + "/finished.jsonl", "a").write(
                json.dumps({"gameId": g["gameId"], "row": row}) + "\\n")
        os.remove(f"{feed}/{name}")
    if closing:
        break
    time.sleep(0.02)
"""

    def _engine_kw(self):
        script = self.tmp / "fake_engine.py"
        script.write_text(self.FAKE_ENGINE)
        return {"mode": "pool", "gradle_cmd": [sys.executable, str(script)]}

    def test_pool_uses_one_engine_run_and_attaches_streams(self):
        client, epoch_id, requests, logs = self._pool_client(
            "feed-client", 20, capacity=4, **self._engine_kw())
        self._run_until_done(client, epoch_id, 20)
        self.assertEqual(client.batch_count, 1, logs)
        results = [r for p, b, _ in requests if p == "/api/results" for r in b["results"]]
        self.assertEqual(len(results), 20)
        self.assertTrue(all(r["metadata"]["stream"] == "stream\n" for r in results))

    def test_pool_engine_crash_keeps_finished_games_and_restarts(self):
        import os
        from unittest import mock
        client, epoch_id, requests, logs = self._pool_client(
            "crash-client", 8, capacity=4, **self._engine_kw())
        with mock.patch.dict(os.environ, FAKE_CRASH_AT="3"):
            # The first run dies on its third game. That one and the fourth are
            # replayed by the next run, so none is lost.
            self._run_until_done(client, epoch_id, 8)
        self.assertEqual(client.batch_count, 2, logs)
        self.assertTrue(any("engine exited 3 — replaying 2 games, 0 lost" in m for m in logs), logs)
        self.assertEqual(client._active_game_ids, [])

    def test_pool_leaves_other_workers_their_share(self):
        client, epoch_id, requests, logs = self._pool_client(
            "fair-client", 16, capacity=8, dry_run=True, fair_share=True)
        # Make this the only other worker, three times our size.
        self.httpd.c2_state.conn.execute("UPDATE clients SET last_heartbeat='2020-01-01T00:00:00Z'")
        self._post("/api/register", {"client_id": "neighbour", "capacity": 24})
        _s, health = self._get("/api/health")  # the queue is shared with other tests
        unfinished = health["pending"] + health["assigned"]
        client.run_forever(max_cycles=1)
        leases = [len(r["games"]) for p, _, r in requests if p == "/api/work"]
        self.assertEqual(leases, [min(8, -(-unfinished * 8 // 32))], logs)
        if leases[0] < 8:
            self.assertTrue(any("[fair share]" in m for m in logs), logs)
        client.fair_share = False  # leave nothing behind for the next test
        self._run_until_done(client, epoch_id, 16)

    def test_pool_gives_a_game_only_one_replay(self):
        client = GameClient("http://x", "again", work_dir=self.tmp / "again", verbose=False,
                            capacity=2, dry_run=True)
        runner = PoolRunner(client)

        class Dies:
            dir = games_dir = None
            feed = staticmethod(lambda games: None)
            finished = staticmethod(lambda: [])
            exit_code = staticmethod(lambda: 3)

        def play():
            runner.start_after, runner.session = 0.0, Dies()
            # _engine_expired compares monotonic() against session_started; the
            # test bypasses _start_engine (which sets it), and on a machine up
            # longer than engine_max_age_sec the stale 0.0 reads as "expired".
            runner.session_started = time.monotonic()
            runner._feed()
            fed = list(runner.running)
            runner._collect()
            return fed

        runner.queue.extend({"game_id": g} for g in "abc")
        self.assertEqual(play(), ["a", "b"])
        self.assertEqual([g["game_id"] for g in runner.queue], ["a", "b", "c"])
        runner._sync_leases()
        self.assertEqual(client._active_game_ids, ["a", "b", "c"])  # still renewed
        self.assertEqual(play(), ["a", "b"])
        self.assertEqual(play(), ["c"])
        self.assertEqual(play(), ["c"])
        self.assertFalse(runner.queue or runner.running or runner.specs or runner.replayed)

    def test_pool_does_not_replay_a_game_it_already_holds(self):
        client = GameClient("http://x", "dup", work_dir=self.tmp / "dup", verbose=False)
        runner = PoolRunner(client)
        runner.results = [({"game_id": "finished"}, None)]
        runner.running = {"playing": 0.0}
        runner.queue.append({"game_id": "waiting"})
        runner._take_games([{"game_id": g} for g in ("finished", "playing", "waiting", "new")],
                           {"want": 4, "sec": 0.1, "restricted": False}, 0.0)
        self.assertEqual([g["game_id"] for g in runner.queue], ["waiting", "new"])

    def test_pool_keeps_its_claim_on_results_after_the_engine_is_gone(self):
        from client import lock_run_dir
        client = GameClient("http://x", "claim", work_dir=self.tmp / "claim", verbose=False,
                            **self._engine_kw())
        runner = PoolRunner(client)
        runner._start_engine()
        run_dir = runner.session.dir
        runner.session.close()
        runner.session = None
        self.assertIsNone(lock_run_dir(run_dir))
        # A second run started in the same second gets a directory of its own.
        client.batch_count = 0
        self.assertNotEqual(client._new_run_dir(), run_dir)

    def test_pool_rides_out_a_database_that_keeps_locking(self):
        # The real server, with its database "locking" at random: before a result is
        # stored, after it (so the resend is a duplicate), and for heartbeats and polls.
        import random
        import sqlite3
        from unittest import mock
        client, epoch_id, requests, logs = self._pool_client(
            "locked-client", 80, capacity=8, target_poll_sec=0.5, **self._engine_kw())
        client.poll_interval = 0.02
        state, rng, locks = self.httpd.c2_state, random.Random(7), []

        def flaky(name, before, after):
            orig = getattr(state, name)

            def call(*a, **kw):
                if rng.random() < before:
                    locks.append(name)
                    raise sqlite3.OperationalError("database is locked")
                out = orig(*a, **kw)
                if rng.random() < after:
                    locks.append(name)
                    raise sqlite3.OperationalError("database is locked")
                return out
            return mock.patch.object(state, name, call)

        sent = []
        inner = client._request

        def watch(path, body=None, timeout=60.0):
            sent.append((path, len(body.get("results", []))))
            return inner(path, body, timeout)

        client._request = watch
        with flaky("submit_result", 0.1, 0.1), flaky("heartbeat", 0.2, 0):
            self._run_until_done(client, epoch_id, 80, timeout=40)
        self.assertGreater(locks.count("submit_result"), 3)
        self.assertGreater(locks.count("heartbeat"), 0)
        self.assertLessEqual(max(n for _, n in sent), ServerPacer.MAX_GROUP)
        self.assertEqual(client.batch_count, 1)

    def test_pool_after_a_failure_probes_and_does_not_poll(self):
        client, epoch_id, requests, logs = self._pool_client(
            "probe-client", 40, capacity=4, dry_run=True, target_poll_sec=0.2)
        inner, sent = client._request, []

        def down_for_a_while(path, body=None, timeout=60.0):
            sent.append((path, len(body.get("results", []))))
            if 3 <= len(sent) < 7:
                raise ClientError("locked", 500)
            return inner(path, body, timeout)

        client._request = down_for_a_while
        self._run_until_done(client, epoch_id, 40)
        self.assertEqual([p for p, _ in sent[3:7]], ["/api/heartbeat"] * 4, sent[:12])
        self.assertIn(sent[7], [("/api/results", 1), ("/api/work", 0)], sent[:12])

    def test_pool_delivers_leftovers_after_a_restart(self):
        client, epoch_id, _, _ = self._pool_client(
            "left-client", 12, capacity=4, **self._engine_kw())
        inner = client._request

        def refuse_results(path, body=None, timeout=60.0):
            if path == "/api/results":
                raise ClientError("locked", 500)
            return inner(path, body, timeout)

        client._request = refuse_results
        t = threading.Thread(target=client.run_forever)
        t.start()
        deadline = time.monotonic() + 15
        finished = lambda: sum(len(f.read_text().splitlines())  # noqa: E731
                               for f in client.work_dir.glob("*/out/finished.jsonl"))
        while finished() < 4 and time.monotonic() < deadline:
            time.sleep(0.05)
        # While that worker lives, another on the same volume leaves its results alone.
        def successor():
            c = GameClient(client.c2_url, "heir", token="secret-token", verbose=False,
                           work_dir=client.work_dir, poll_interval=0.05, capacity=4,
                           **self._engine_kw())
            return c, PoolRunner(c)
        c, runner = successor()
        runner._recover()
        self.assertEqual(runner.results, [])
        client._shutdown.set()
        t.join(timeout=20)
        for run_dir in client.work_dir.iterdir():  # flock dies with a real process
            self._release(run_dir)
        left = finished()
        self.assertGreaterEqual(left, 4)
        c, runner = successor()
        runner._recover()
        self.assertEqual(len(runner.results), left)
        for lock in runner.locks:
            lock.close()
        # Only deliver: other games of the first client still sit out their leases.
        c.run_forever(max_cycles=0)
        _s, epoch = self._get(f"/api/epochs/{epoch_id}")
        self.assertEqual(epoch["queue"].get("done"), left)
        c, runner = successor()
        for run_dir in client.work_dir.iterdir():
            self._release(run_dir)
        runner._recover()
        self.assertEqual(runner.results, [])  # everything is marked as delivered

    def test_pool_recovery_preserves_original_engine_across_upgrade(self):
        old_commit, new_commit = "1" * 40, "2" * 40
        with patch.dict("os.environ", {"ENGINE_COMMIT": old_commit}):
            client, epoch_id, _, _ = self._pool_client(
                "provenance-client", 12, capacity=4, **self._engine_kw())
            self.addCleanup(self._post, f"/api/epochs/{epoch_id}/stop")
            request = client._request

            def refuse_results(path, body=None, timeout=60.0):
                if path == "/api/results":
                    raise ClientError("server unavailable", 500)
                return request(path, body, timeout)

            client._request = refuse_results
            thread = threading.Thread(target=client.run_forever)
            thread.start()
            try:
                deadline = time.monotonic() + 15
                while time.monotonic() < deadline:
                    finished = list(client.work_dir.glob("*/out/finished.jsonl"))
                    if finished and len(finished[0].read_text().splitlines()) >= 4:
                        break
                    time.sleep(0.05)
                else:
                    self.fail("worker did not finish games")
            finally:
                client._shutdown.set()
                thread.join(timeout=20)
            self.assertFalse(thread.is_alive())

        for run_dir in client.work_dir.iterdir():
            self._release(run_dir)

        with patch.dict("os.environ", {"ENGINE_COMMIT": new_commit}):
            successor = GameClient(
                client.c2_url, "successor", token="secret-token", verbose=False,
                work_dir=client.work_dir, poll_interval=0.05, capacity=4,
                **self._engine_kw())
            runner = PoolRunner(successor)
            runner._recover()
            self.assertGreaterEqual(len(runner.results), 4)
            self.assertEqual(
                {result["metadata"]["engine_commit"] for result, _ in runner.results},
                {old_commit})
            original_results = [result for result, _ in runner.results]

            handler = self.httpd.RequestHandlerClass
            with patch.object(handler, "required_engine_commit", new_commit):
                self.assertEqual(successor._post_results(original_results, None), 0)
            self.assertEqual(self.httpd.c2_state.conn.execute(
                "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND state='done'",
                (epoch_id,)).fetchone()[0], 0)
            for lock in runner.locks:
                lock.close()

            for run_dir in client.work_dir.iterdir():
                (run_dir / "engine_commit").unlink()
            runner = PoolRunner(successor)
            runner._recover()
            self.assertEqual(
                {result["metadata"]["engine_commit"] for result, _ in runner.results},
                {None})
            with patch.object(handler, "required_engine_commit", new_commit):
                self.assertEqual(successor._post_results(
                    [result for result, _ in runner.results], None), 0)
            for lock in runner.locks:
                lock.close()
            with patch.object(handler, "required_engine_commit", old_commit):
                self.assertEqual(successor._post_results(original_results, None),
                                 len(original_results))

    @staticmethod
    def _release(run_dir):
        """Forget a lock held by an object of this very process."""
        (run_dir / "lock").unlink(missing_ok=True)

    def test_pool_max_cycles_finishes_what_it_leased(self):
        client, epoch_id, requests, _ = self._pool_client(
            "cycles-client", 20, capacity=4, dry_run=True, dry_run_game_sec=0.05)
        client.run_forever(max_cycles=1)
        _s, epoch = self._get(f"/api/epochs/{epoch_id}")
        self.assertEqual(epoch["queue"].get("done"), 4)
        self.assertFalse(epoch["queue"].get("assigned"))

    def test_mode_auto_needs_an_engine_with_feed_mode(self):
        engine = self.tmp / "some-engine"
        src = engine / "ai/src/test/kotlin/com/wingedsheep/ai/arena/MatchSeriesBenchmark.kt"
        client = GameClient("http://x", "auto", work_dir=self.tmp / "auto", engine_dir=engine)
        self.assertFalse(client._use_pool())
        src.parent.mkdir(parents=True)
        src.write_text("matchSeriesBatchSpec")
        self.assertFalse(client._use_pool())
        src.write_text("val feedDir: String? = null")
        self.assertTrue(client._use_pool())

    def test_results_endpoint_reports_rejections(self):
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 1, "games_per_matchup": 1, "max_generations": 1,
        })
        epoch_id = created["epoch_id"]
        _s, work = self._post("/api/work", {"client_id": "c1", "capacity": 4})
        unit = work["games"][0]
        # One good row, one unknown game, one malformed row.
        good = ",".join([
            f"{unit['deck_a']['name']}-vs-{unit['deck_b']['name']}", "0",
            unit["deck_a"]["name"], unit["deck_b"]["name"], str(unit["seed"]),
            "0", unit["deck_a"]["name"], "20", "180", "1000", "13", "11",
            "true", "0", "", "", "h1",
        ])
        status, body = self._post("/api/results", {
            "client_id": "c1",
            "results": [
                {"game_id": unit["game_id"], "row": good},
                {"game_id": "ghost", "row": good},
                {"game_id": unit["game_id"] + "-x", "row": "not,a,row"},
            ],
        })
        self.assertEqual(status, 200)
        self.assertEqual(body["accepted"], [unit["game_id"]])
        self.assertEqual(len(body["rejected"]), 2)

    def test_create_epoch_accepts_pipeline_options(self):
        # §3.8: POST /api/epochs admits the new pipeline fields (they are
        # EpochConfig dataclass fields, so EPOCH_CONFIG_FIELDS passes them to
        # the constructor) and they ride through to the stored epoch config.
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 2, "games_per_matchup": 2, "max_generations": 1,
            "breed_strategy": "mesb-lexicase", "seed_strategy": "files",
            "funnel": {"stage1_games_per_opp": 1},
            "archive_grid": [5, 5], "fitness_lambda": 0.5,
            "lexicase_epsilon": 0.05, "boundary_recalibrate_every": 3,
            "name": "pipeline-epoch",
        })
        self.assertEqual(status, 200, created)
        epoch_id = created["epoch_id"]
        status, det = self._get(f"/admin/api/epoch/{epoch_id}")
        self.assertEqual(status, 200)
        cfg = det["config"]
        self.assertEqual(cfg["breed_strategy"], "mesb-lexicase")
        self.assertEqual(cfg["seed_strategy"], "files")
        self.assertEqual(cfg["funnel"], {"stage1_games_per_opp": 1})
        self.assertEqual(cfg["archive_grid"], [5, 5])
        self.assertEqual(cfg["fitness_lambda"], 0.5)
        self.assertEqual(cfg["lexicase_epsilon"], 0.05)
        self.assertEqual(cfg["boundary_recalibrate_every"], 3)
        # Cleanup: drop this epoch's pending units so they don't leak into
        # other tests sharing the server fixture's queue.
        status, _ = self._post(f"/api/epochs/{epoch_id}/stop")
        self.assertEqual(status, 200)


class TestAdminHTTP(_ServerFixture, unittest.TestCase):
    """Admin panel endpoints against the live server: the page, token auth,
    and the full data path (overview -> epoch -> lineage -> candidate)."""

    def test_recovery_explicitly_requeues_engine_failures(self):
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 1, "games_per_matchup": 2, "max_generations": 1,
            "elites": 1, "name": "retry-failed"})
        self.assertEqual(status, 200)
        epoch_id = body["epoch_id"]
        before = self.state.conn.execute(
            "SELECT work_id,seed,deck_a_json,deck_b_json,agent,max_turns,timeout_sec "
            "FROM work_units WHERE epoch_id=? ORDER BY work_id LIMIT 1", (epoch_id,)).fetchone()
        self.state.conn.execute(
            "UPDATE work_units SET state='failed',attempts=3,retries=3,error='engine error: boom' "
            "WHERE work_id=?", (before[0],))
        self.state.conn.commit()
        endpoint = f"/admin/api/epochs/{epoch_id}/recover"

        status, body = self._post(endpoint)
        self.assertEqual((status, body["requeued"]), (200, 0))
        status, body = self._post(endpoint, {"retry_failed": "true"})
        self.assertEqual(status, 400)
        self.assertIn("boolean", body["error"])
        status, body = self._post(endpoint, {"retry_failed": True})
        self.assertEqual((status, body["requeued"]), (200, 1))

        after = self.state.conn.execute(
            "SELECT work_id,seed,deck_a_json,deck_b_json,agent,max_turns,timeout_sec "
            "FROM work_units WHERE work_id=?", (before[0],)).fetchone()
        self.assertEqual(after, before)
        self.assertEqual(self.state.conn.execute(
            "SELECT state,attempts,retries FROM work_units WHERE work_id=?",
            (before[0],)).fetchone(), ("pending", 0, 0))

    def test_admin_page_served_without_token(self):
        status, body, ctype = self._get_raw("/admin")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn("MTG Evolved", body)
        # The mobile nav drawer is part of the served panel.
        self.assertIn("hamburger", body)
        self.assertIn("navbackdrop", body)
        # Desktop sidebar collapse + the live-feed overview shipped with it;
        # the Clients sidebar section is gone.
        self.assertIn("navclosed", body)
        self.assertIn("/admin/api/feed", body)
        self.assertIn("/admin/api/card_types", body)
        self.assertIn("arch3dfmin", body)  # 3D archive fitness filter
        self.assertNotIn("clientlist", body)
        self.assertNotIn("<h2>Clients</h2>", body)

    def test_admin_api_requires_token(self):
        for path in ("/admin/api/overview", "/admin/api/epoch/1",
                     "/admin/api/run/1/lineage", "/admin/api/candidate/1",
                     "/admin/api/feed"):
            status, _ = self._get(path, token=None)
            self.assertEqual(status, 401, path)
            status, _ = self._get(path, token="wrong")
            self.assertEqual(status, 401, path)

    def test_missing_ids_404(self):
        for path in ("/admin/api/epoch/999", "/admin/api/run/999/lineage",
                     "/admin/api/candidate/99999"):
            status, body = self._get(path)
            self.assertEqual(status, 404, path)
            self.assertIn("error", body)

    def test_live_feed(self):
        # Epoch games through the real drain path, plus one user-match game
        # row and a second running epoch for the progress bar.
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 3, "games_per_matchup": 2, "max_generations": 1,
            "elites": 1, "name": "feed-epoch"})
        self.assertEqual(status, 200)
        epoch_id = body["epoch_id"]
        self._post("/api/register", {"client_id": "feed-test", "capacity": 2,
                                     "engine_commit": "feedbeef1"})
        drain_epoch(self.state, client="feed-test",
                    winner=lambda cand: cand == "g0_c00")
        # A second epoch left running with pending units (created after the
        # drain — drain_epoch empties every pending unit, not just one epoch).
        status, body2 = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 3, "games_per_matchup": 2, "max_generations": 1,
            "elites": 1, "name": "feed-running"})
        self.assertEqual(status, 200)
        running_id = body2["epoch_id"]
        # A user-match game, inserted the way the match path writes results
        # (parent match row first — match_games.match_id is a real FK).
        self.state.conn.execute(
            "INSERT INTO user_matches (deck_a_name, deck_a_json, deck_b_name,"
            " deck_b_json, games, agent, max_turns, timeout_sec, created_at)"
            " VALUES ('deckA', '{}', 'deckB', '{}', 1, 'x', 50, 600,"
            " '2026-12-28T00:00:00Z')")
        match_id = self.state.conn.execute(
            "SELECT last_insert_rowid()").fetchone()[0]
        match_row = fake_row({"game_id": "fm1-g0", "seed": 7,
                              "deck_a": {"name": "deckA"},
                              "deck_b": {"name": "deckB"}}, 0)
        self.state.conn.execute(
            "INSERT INTO match_games (game_id, match_id, game_index, candidate,"
            " opp_name, seed, deck_a_json, deck_b_json, agent, max_turns,"
            " timeout_sec, state, client_id, attempts, created_at, assigned_at,"
            " completed_at, row_text, metadata_json) VALUES"
            " ('fm1-g0', ?, 0, 'deckA', 'deckB', 7, '{}', '{}', 'x', 50, 600,"
            " 'done', 'feed-test', 1, '2026-12-28T00:00:00Z',"
            " '2026-12-28T00:00:01Z', '2026-12-28T00:05:00Z', ?, ?)",
            (match_id, match_row,
             '{"client": "feed-test", "engine_commit": "feedbeef1"}'))
        self.state.conn.commit()

        status, feed = self._get("/admin/api/feed")
        self.assertEqual(status, 200)
        games = feed["games"]
        self.assertTrue(games)
        stamps = [g["completed_at"] for g in games]
        self.assertEqual(stamps, sorted(stamps, reverse=True))
        self.assertEqual({g["source"] for g in games}, {"epoch", "match"})

        # Select this test's own game by id: the shared class-level DB may
        # hold match games from earlier tests (tournaments), and the feed is
        # sorted by completed_at, so "first match game" is order-dependent.
        mg = next(g for g in games if g["game_id"] == "fm1-g0")
        self.assertEqual(mg["source"], "match")
        self.assertEqual(mg["turns"], 20)
        self.assertEqual(mg["duration_ms"], 1000)
        self.assertEqual(mg["client"], "feed-test")
        self.assertTrue(mg["candidate_won"])  # deckA (seat 0) won

        # The feed is global — other tests' epochs may appear too — so
        # scope the per-epoch assertions to this test's epoch.
        epoch_games = [g for g in games
                       if g["source"] == "epoch" and g["epoch_id"] == epoch_id]
        self.assertTrue(epoch_games)
        for g in epoch_games:
            self.assertEqual(g["candidate_won"], g["candidate"] == "g0_c00")

        # The running epoch shows up in the progress bar.
        prog = {p["epoch_id"]: p for p in feed["progress"]}
        self.assertIn(running_id, prog)
        self.assertGreater(prog[running_id]["total"], 0)
        self.assertEqual(prog[running_id]["done"], 0)

        # limit is honoured.
        status, feed = self._get("/admin/api/feed?limit=3")
        self.assertEqual(status, 200)
        self.assertLessEqual(len(feed["games"]), 3)

        # Cleanup: stop the running epoch so its pending units don't leak
        # into other tests sharing the server fixture's queue.
        status, _ = self._post(f"/api/epochs/{running_id}/stop")
        self.assertEqual(status, 200)

    def test_card_types_endpoint(self):
        # The replay battlefield split needs card types; the C2 answers from
        # the card database it already loads for the mana solver. Pre-seed
        # the SERVER state's cache — the fixture has no card database on
        # disk, and HTTP requests run against httpd.c2_state, not self.state.
        srv = self.httpd.c2_state
        srv._card_meta = {
            "Mountain": {"types": ["Land"], "subtypes": ["Mountain"]},
            "Grizzly Bears": {"types": ["Creature"], "subtypes": ["Bear"]},
            "Wall of Stone": {"types": ["Artifact"], "subtypes": ["Wall"]},
            "Ajani, Nacatl Pariah // Ajani, Nacatl Avenger":
                {"types": ["Planeswalker"], "subtypes": []},
        }
        try:
            status, body = self._get(
                "/admin/api/card_types?names=Mountain&names=Grizzly%20Bears"
                "&names=Wall%20of%20Stone&names=Ajani%2C%20Nacatl%20Pariah"
                "%20%2F%2F%20Ajani%2C%20Nacatl%20Avenger&names=Unknown%20Token")
            self.assertEqual(status, 200)
            t = body["types"]
            self.assertEqual(t["Mountain"]["types"], ["Land"])
            self.assertEqual(t["Grizzly Bears"]["types"], ["Creature"])
            self.assertEqual(t["Wall of Stone"]["types"], ["Artifact"])
            self.assertEqual(
                t["Ajani, Nacatl Pariah // Ajani, Nacatl Avenger"]["types"],
                ["Planeswalker"])
            self.assertNotIn("Unknown Token", t)
        finally:
            # Restore the fixture meta (setUpClass), not None: with None the
            # server silently falls back to the real card database, which
            # breaks any later test that reads card metadata over HTTP.
            srv._card_meta = CARD_META

    def test_deck_analytics_and_nearest_decks(self):
        # deck_analytics: exact composition numbers for the aggro seed deck
        # (deterministic fixture), plus the graceful no-vector path of
        # nearest_decks on the test server.
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 3, "games_per_matchup": 2, "max_generations": 2,
            "elites": 1, "name": "analytics-epoch"})
        self.assertEqual(status, 200)
        epoch_id = body["epoch_id"]
        self._post("/api/register", {"client_id": "analytics-test", "capacity": 2,
                                     "engine_commit": "analytics1"})
        drain_epoch(self.state, client="analytics-test")

        # Find the gen-0 candidate that is the aggro seed deck.
        rows = self.state.conn.execute(
            "SELECT c.cand_id, cc.card_name, cc.count FROM candidates c "
            "JOIN cards cc ON cc.cand_id=c.cand_id "
            "JOIN generations g ON g.gen_id=c.gen_id "
            "WHERE c.run_id=(SELECT run_id FROM epochs WHERE epoch_id=?) "
            "AND g.idx=0", (epoch_id,)).fetchall()
        by_cand: dict = {}
        for cid, name, count in rows:
            by_cand.setdefault(cid, {})[name] = count
        # Exact deck-set match: the synthetic third seed (random per run)
        # can share Bolt/Mountain counts but never the whole list.
        aggro_deck = {"Lightning Bolt": 4, "Lightning Strike": 4,
                      "Giant Growth": 4, "Mountain": 20, "Forest": 28}
        aggro = next(cid for cid, cards in by_cand.items()
                     if cards == aggro_deck)

        status, d = self._get(f"/admin/api/deck_analytics?epoch={epoch_id}&cand={aggro}")
        self.assertEqual(status, 200)
        self.assertEqual(d["total"], 60)
        self.assertEqual(d["spells"], 12)
        self.assertEqual(d["lands"], 48)
        self.assertEqual(d["curve"]["1"], 8)  # Bolt x4 + Giant Growth x4
        self.assertEqual(d["curve"]["2"], 4)  # Lightning Strike x4
        self.assertEqual(sum(d["curve"].values()), 12)
        self.assertEqual(d["colors"]["R"], 8)
        self.assertEqual(d["colors"]["G"], 4)
        self.assertEqual(d["identity"], ["G", "R"])
        self.assertEqual(d["types"]["Land"], 48)
        self.assertEqual(d["types"]["Instant"], 8)
        self.assertEqual(d["types"]["Sorcery"], 4)
        # 16 + 3.14*avg(1.33) - 0.5*cheap(12) = 14.2 -> clamped to 18;
        # build_60 formula: projected 30 <= 60 -> max(60-12, 18) = 48.
        self.assertEqual(d["recommended_lands"], 18)
        self.assertEqual(d["engine_lands"], 48)
        # -(2/3 log2 2/3 + 1/3 log2 1/3) for the R=8/G=4 pip split.
        self.assertAlmostEqual(d["color_entropy"], 0.9183, places=3)
        self.assertTrue(d["archive_cell"] is None or "x" in d["archive_cell"])
        self.assertEqual(d["size_penalty"], 0.0)
        # The fixture's synthetic third seed runs oversized, so the epoch
        # mean is not 60 — the field just has to be a sane positive number.
        self.assertGreater(d["epoch_mean_size"], 0)

        status, _ = self._get(f"/admin/api/deck_analytics?epoch={epoch_id}&cand=999999")
        self.assertEqual(status, 404)

        # The test server's stub graph carries no vectors: graceful empty.
        status, nd = self._get(f"/admin/api/nearest_decks?epoch={epoch_id}&cand={aggro}")
        self.assertEqual(status, 200)
        self.assertEqual(nd["decks"], [])
        self.assertIn("note", nd)

    def test_pool_deck_endpoint(self):
        # The game view's deck panel reads one pool deck straight from its
        # .dck file — by ref label or by resolved name; unknown refs 404.
        import urllib.parse
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 1, "games_per_matchup": 1, "max_generations": 1,
            "elites": 0, "name": "pooldeck-epoch"})
        self.assertEqual(status, 200)
        epoch_id = body["epoch_id"]

        status, d = self._get(f"/admin/api/pool_deck?epoch={epoch_id}&ref=ref0")
        self.assertEqual(status, 200)
        self.assertEqual(d["ref"], "ref0")
        self.assertEqual(d["epoch_id"], epoch_id)
        self.assertTrue(d["name"])
        self.assertTrue(d["cards"])
        self.assertTrue(all(c["count"] >= 1 for c in d["cards"]))
        self.assertGreaterEqual(sum(c["count"] for c in d["cards"]), 40)

        # Lookup by the deck's resolved name returns the same decklist.
        q = urllib.parse.quote(d["name"])
        status, d2 = self._get(f"/admin/api/pool_deck?epoch={epoch_id}&ref={q}")
        self.assertEqual(status, 200)
        self.assertEqual(d2["ref"], "ref0")
        self.assertEqual(d2["cards"], d["cards"])

        status, _ = self._get(f"/admin/api/pool_deck?epoch={epoch_id}&ref=ref99")
        self.assertEqual(status, 404)
        status, _ = self._get("/admin/api/pool_deck?epoch=x&ref=ref0")
        self.assertEqual(status, 400)

    def test_pool_insights_aggregate_from_pool_perspective(self):
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 1, "games_per_matchup": 4, "max_generations": 1,
            "elites": 0})
        self.assertEqual(status, 200)
        epoch_id = created["epoch_id"]
        rows = self.state.conn.execute(
            "SELECT game_id, candidate, seed, deck_a_json, deck_b_json FROM work_units "
            "WHERE epoch_id=? AND opp_name='ref0' ORDER BY work_id LIMIT 3",
            (epoch_id,)).fetchall()
        self.assertEqual(len(rows), 3)
        for i, (gid, candidate, seed, da, db) in enumerate(rows):
            decks = [json.loads(da), json.loads(db)]
            cand_deck = next(d for d in decks if d["name"] == candidate)
            pool_deck = next(d for d in decks if d["name"] == "ref0")
            ordered = [cand_deck, pool_deck] if i != 1 else [pool_deck, cand_deck]
            unit = {"game_id": gid, "seed": seed, "deck_a": ordered[0], "deck_b": ordered[1]}
            row = fake_row(unit, winner_seat=0)
            if i == 2:
                parts = row.split(",")
                parts[5:7] = ["", ""]
                parts[14] = "test draw"
                row = ",".join(parts)
            result = self.state.submit_result(gid, "pool-test", row,
                                              metadata={"stream": "{}\n"} if i == 0 else None)
            self.assertTrue(result["accepted"])

        status, d = self._get(f"/admin/api/pool_insights?epoch={epoch_id}&ref=ref0")
        self.assertEqual(status, 200)
        self.assertEqual({k: d["summary"][k] for k in ("games", "wins", "losses", "draws", "unknown")},
                         {"games": 3, "wins": 1, "losses": 1, "draws": 1, "unknown": 0})
        self.assertEqual(d["summary"]["seats"], [{"wins": 1, "losses": 0}, {"wins": 0, "losses": 1}])
        self.assertEqual(d["summary"]["turns"], [0, 2, 0, 0, 0])
        self.assertEqual(d["summary"]["draw_reasons"], [{"reason": "test draw", "n": 1}])
        self.assertEqual(d["composition"]["total"], 60)
        self.assertEqual(d["opponent_count"], 1)
        self.assertEqual(d["opponents"][0]["wins"], 1)
        self.assertEqual(len(d["games"]), 3)
        first = next(g for g in d["games"] if g["unit_game_id"] == rows[0][0])
        self.assertEqual((first["seat"], first["outcome"], first["has_stream"]), (1, "loss", True))

        status, other = self._get(f"/admin/api/pool_insights?epoch={epoch_id}&ref=ref1")
        self.assertEqual(status, 200)
        self.assertEqual(other["summary"]["games"], 0)
        self.assertEqual(self._get(f"/admin/api/pool_insights?epoch={epoch_id}&ref=ref99")[0], 404)
        status, nearest = self._get(f"/admin/api/nearest_decks?epoch={epoch_id}&ref=ref0")
        self.assertEqual(status, 200)
        self.assertEqual(nearest["decks"], [])
        self.assertIn("note", nearest)
        self.assertEqual(self._get(f"/admin/api/nearest_decks?epoch={epoch_id}&ref=ref99")[0], 404)

        with self.state._lock:
            for offset in range(101):
                self.state.conn.execute("""
                    INSERT INTO games(run_id, gen_id, cand_id, opp_name, seed, game_index,
                                      seat, outcome, turns)
                    SELECT run_id, gen_id, cand_id, opp_name, seed + ?, game_index,
                           seat, outcome, turns FROM games
                     WHERE run_id=? AND opp_name='ref0' AND outcome='win' LIMIT 1
                """, (100000 + offset, created["run_id"]))
            self.state.conn.commit()
        status, bounded = self._get(f"/admin/api/pool_insights?epoch={epoch_id}&ref=ref0")
        self.assertEqual(status, 200)
        self.assertEqual(bounded["summary"]["games"], 104)
        self.assertEqual(len(bounded["games"]), 100)

        with self.state._lock:
            self.state.conn.execute("""
                INSERT INTO epochs(run_id, name, status, config_json, seed_decks_json,
                                   pool_json, current_generation, max_generations, created_at)
                SELECT run_id, 'shared-run', 'stopped', config_json, seed_decks_json,
                       pool_json, current_generation, max_generations, created_at
                  FROM epochs WHERE epoch_id=?
            """, (epoch_id,))
            self.state.conn.commit()
        status, shared = self._get(f"/admin/api/pool_insights?epoch={epoch_id}&ref=ref0")
        self.assertEqual(status, 200)
        self.assertTrue(shared["summary"]["shared_run"])
        self.assertEqual(shared["summary"]["games"], 3)

        path = Path(self.pool[0])
        renamed = path.with_suffix(".missing")
        path.rename(renamed)
        try:
            status, snapshot = self._get(f"/admin/api/pool_deck?epoch={epoch_id}&ref=ref0")
            self.assertEqual(status, 200)
            self.assertEqual(snapshot["cards"], d["deck"]["cards"])
        finally:
            renamed.rename(path)

    def test_pool_history_uses_file_and_per_game_snapshot_across_epochs(self):
        source = Path(self.pool[0]).with_name("history-target.dck")
        original = Path(self.pool[0]).read_text()
        source.write_text(original)
        pool = [str(source), *self.pool[1:]]
        other_file = source.with_name("same-cards-other-file.dck")
        other_file.write_text(original)

        def create(pool):
            status, body = self._post("/api/epochs", {
                "seed_decks": self.seeds, "pool": pool, "population": 1,
                "games_per_matchup": 2, "max_generations": 1, "elites": 0})
            self.assertEqual(status, 200)
            return body["epoch_id"]

        def submit(epoch_id, ref, winner=0):
            gid, seed, da, db = self.state.conn.execute(
                """SELECT game_id,seed,deck_a_json,deck_b_json FROM work_units
                   WHERE epoch_id=? AND opp_name=? AND state='pending'
                   ORDER BY work_id LIMIT 1""", (epoch_id, ref)).fetchone()
            unit = {"game_id": gid, "seed": seed, "deck_a": json.loads(da),
                    "deck_b": json.loads(db)}
            result = self.state.submit_result(gid, "history-test", fake_row(unit, winner))
            self.assertTrue(result["accepted"])
            return gid

        try:
            first = create(pool)
            first_game = submit(first, "ref0", 0)
            reordered = create(list(reversed(pool)))
            second_game = submit(reordered, "ref1", 1)

            source.write_text(original.replace("4 Lightning Bolt", "3 Lightning Bolt"))
            revised = create(pool)
            submit(revised, "ref0")
            source.write_text(original)
            copied = create([str(other_file)])
            submit(copied, "ref0")

            changed_id, da, db = self.state.conn.execute(
                """SELECT game_id,deck_a_json,deck_b_json FROM work_units
                   WHERE epoch_id=? AND opp_name='ref1' AND state='pending' LIMIT 1""",
                (reordered,)).fetchone()
            sides = [json.loads(da), json.loads(db)]
            changed = next(side for side in sides if side["name"] == "ref1")
            changed["cards"]["Lightning Bolt"] = 3
            row = fake_row({"game_id": changed_id, "seed": 123,
                            "deck_a": sides[0], "deck_b": sides[1]})
            with self.state.conn:
                self.state.conn.execute(
                    """UPDATE work_units SET deck_a_json=?,deck_b_json=?,row_text=?,state='done'
                       WHERE game_id=?""", (json.dumps(sides[0]), json.dumps(sides[1]),
                                             row, changed_id))

            selected = self.state.conn.execute(
                """SELECT deck_a_json,deck_b_json FROM work_units WHERE game_id=?""",
                (first_game,)).fetchone()
            pool_side = next(side for side in map(json.loads, selected) if side["name"] == "ref0")
            other_side = {"name": "ref1", "cards": {"Island": 60}}
            payoff = fake_row({"deck_a": pool_side, "deck_b": other_side, "seed": 777}, 1)
            self_play = fake_row({"deck_a": pool_side, "deck_b": pool_side, "seed": 778}, 0)
            same_name = {"name": "ref0", "cards": {"Island": 60}}
            unknown = fake_row({"deck_a": pool_side, "deck_b": same_name, "seed": 779}, 0)
            unknown_parts = unknown.split(",")
            unknown_parts[6] = "unexpected-winner"
            malformed = {"name": "ref0", "cards": {"Island": "not a count"}}
            malformed_result = fake_row({"deck_a": malformed, "deck_b": other_side, "seed": 780})
            with self.state.conn:
                for gid, opponent, first_side, other, seed, text in (
                        ("history-payoff", "ref1", pool_side, other_side, 777, payoff),
                        ("history-self", "ref0", pool_side, pool_side, 778, self_play),
                        ("history-unknown", "ref0", pool_side, same_name, 779,
                         ",".join(unknown_parts)),
                        ("history-malformed", "ref1", malformed, other_side, 780,
                         malformed_result)):
                    self.state.conn.execute(
                        """INSERT INTO work_units(game_id,epoch_id,generation,candidate,opp_name,
                               seed,deck_a_json,deck_b_json,agent,max_turns,timeout_sec,stage,
                               state,row_text,created_at)
                           SELECT ?,epoch_id,generation,'ref0',?, ?,?,?,agent,max_turns,timeout_sec,
                                  4,'done',?,created_at FROM work_units WHERE game_id=?""",
                        (gid, opponent, seed, json.dumps(first_side), json.dumps(other), text,
                         first_game))

            status, history = self._get(
                f"/admin/api/pool_insights?epoch={first}&ref=ref0&scope=history")
            self.assertEqual(status, 200)
            summary = history["summary"]
            self.assertEqual((summary["games"], summary["epoch_count"], summary["skipped_self"]),
                             (4, 2, 1))
            self.assertEqual((summary["wins"], summary["losses"], summary["draws"]), (1, 2, 0))
            self.assertEqual(summary["unknown"], 1)
            self.assertEqual({e["epoch_id"] for e in history["epochs"]}, {first, reordered})
            self.assertEqual({g["unit_game_id"] for g in history["games"]},
                             {first_game, second_game, "history-payoff", "history-unknown"})
            self.assertTrue(any(o["pool_ref"] == "ref1" and o["cand_id"] is None
                                for o in history["opponents"]))

            status, revised_history = self._get(
                f"/admin/api/pool_insights?epoch={revised}&ref=ref0&scope=history")
            self.assertEqual(status, 200)
            self.assertEqual(revised_history["summary"]["games"], 2)
            self.assertEqual({e["epoch_id"] for e in revised_history["epochs"]},
                             {reordered, revised})
            self.assertEqual(self._get(
                f"/admin/api/pool_insights?epoch={first}&ref=ref0&scope=invalid")[0], 400)
        finally:
            source.unlink(missing_ok=True)
            other_file.unlink(missing_ok=True)

    def test_activity_window_http_validation(self):
        status, epoch = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 1, "games_per_matchup": 1, "max_generations": 1})
        self.assertEqual(status, 200)
        paths = ("/admin/api/leaderboard", f"/admin/api/epoch/{epoch['epoch_id']}")
        for path in paths:
            for hours in (0, 1, 24, 168, 720):
                status, body = self._get(f"{path}?hours={hours}")
                self.assertEqual(status, 200, body)
                field = "hours" if path.endswith("leaderboard") else "activity_hours"
                self.assertEqual(body[field], hours)
            for invalid in ("", "invalid", "2", "-1"):
                self.assertEqual(self._get(f"{path}?hours={invalid}")[0], 400)

    def test_feed_series_window_aggregation(self):
        # Series endpoint: SQL-bucketed throughput over a selectable window,
        # client stats, and a parsed rolling win-rate series — including the
        # window clamp, zero-fill, and short-lived cache the panel relies on.
        # The test server is shared with other tests, so every count is a
        # delta against a pre-insert baseline, and the fixture games sit ~58
        # minutes into the 1h window (other tests' drains are seconds old),
        # which also puts them first in the chronological win-rate series.
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 1, "games_per_matchup": 1, "max_generations": 1,
            "elites": 0, "name": "series-epoch"})
        self.assertEqual(status, 200)
        epoch_id = body["epoch_id"]
        now = time.time()
        import admin_api

        def iso(ts):
            return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))

        def unit(game_id, candidate, completed, row):
            self.state.conn.execute(
                "INSERT INTO work_units (game_id, epoch_id, generation,"
                " candidate, opp_name, seed, deck_a_json, deck_b_json, agent,"
                " max_turns, timeout_sec, state, client_id, attempts,"
                " created_at, assigned_at, completed_at, row_text,"
                " metadata_json) VALUES (?,?,0,?,?,?,'{}','{}','x',50,600,"
                " 'done','series-test',1,?,?,?,?,?)",
                (game_id, epoch_id, candidate, "poolA", 11,
                 iso(now - 3600), iso(now - 3600), iso(completed), row,
                 '{"client": "series-test"}'))

        win_unit = {"deck_a": {"name": "g0_c00"},
                    "deck_b": {"name": "poolA"}, "seed": 11}
        draw_parts = fake_row(win_unit, 0).split(",")
        draw_parts[5] = ""
        draw_parts[6] = ""

        def clear_series_cache():
            c = getattr(self.state, "_series_cache", None)
            if c is not None:
                c.clear()

        clear_series_cache()
        base1 = admin_api.feed_series(self.state, 1)
        clear_series_cache()
        base6 = admin_api.feed_series(self.state, 6)
        base1_sum = sum(b["n"] for b in base1["throughput"])
        base6_sum = sum(b["n"] for b in base6["throughput"])

        # ~58 minutes into the window: isolated from other tests' fresh games.
        unit("sv-win", "g0_c00", now - 3530, fake_row(win_unit, 0))
        unit("sv-loss", "g0_c00", now - 3520, fake_row(win_unit, 1))
        unit("sv-draw", "g0_c00", now - 3510, ",".join(draw_parts))
        # Outside the 1h window but inside 6h.
        unit("sv-old", "g0_c00", now - 7200, fake_row(win_unit, 0))
        # A match game in the same window (throughput only — the win-rate
        # series tracks evolved-deck games).
        self.state.conn.execute(
            "INSERT INTO user_matches (deck_a_name, deck_a_json, deck_b_name,"
            " deck_b_json, games, agent, max_turns, timeout_sec, created_at)"
            " VALUES ('deckA', '{}', 'deckB', '{}', 1, 'x', 50, 600, ?)",
            (iso(now - 3505),))
        match_id = self.state.conn.execute(
            "SELECT last_insert_rowid()").fetchone()[0]
        self.state.conn.execute(
            "INSERT INTO match_games (game_id, match_id, game_index, candidate,"
            " opp_name, seed, deck_a_json, deck_b_json, agent, max_turns,"
            " timeout_sec, state, client_id, attempts, created_at, assigned_at,"
            " completed_at, row_text, metadata_json) VALUES"
            " ('sv-m0', ?, 0, 'deckA', 'deckB', 7, '{}', '{}', 'x', 50, 600,"
            " 'done', 'series-test', 1, ?, ?, ?, ?, ?)",
            (match_id, iso(now - 3505), iso(now - 3505), iso(now - 3505),
             fake_row({"deck_a": {"name": "deckA"},
                       "deck_b": {"name": "deckB"}, "seed": 7}, 0),
             '{"client": "series-test"}'))
        # Don't let later tests' drain_epoch pick up this epoch's units.
        self.state.conn.execute(
            "UPDATE work_units SET state='failed' WHERE epoch_id=? "
            "AND state='pending'", (epoch_id,))
        self.state.conn.commit()

        clear_series_cache()
        status, s = self._get("/admin/api/feed_series?hours=1")
        self.assertEqual(status, 200)
        self.assertEqual(s["hours"], 1)
        self.assertEqual(s["bucket_sec"], 60)
        # Zero-filled: one bucket per minute across the hour.
        self.assertEqual(len(s["throughput"]), 61)
        ts = [b["t"] for b in s["throughput"]]
        self.assertEqual(ts, sorted(set(ts)))
        # 3 recent epoch games + 1 match game added on top of the baseline.
        self.assertEqual(sum(b["n"] for b in s["throughput"]), base1_sum + 4)
        self.assertEqual(s["stats"]["n"], base1["stats"]["n"] + 4)
        self.assertEqual(s["stats"]["clients"], base1["stats"]["clients"] + 1)
        self.assertEqual(s["clients_map"].get("series-test"), 4)
        # W-L-D covers epoch games only: win, loss, draw added.
        self.assertEqual(s["wld"]["wins"] - base1["wld"]["wins"], 1)
        self.assertEqual(s["wld"]["losses"] - base1["wld"]["losses"], 1)
        self.assertEqual(s["wld"]["draws"] - base1["wld"]["draws"], 1)
        # The fixture games are the oldest in the window, so they lead the
        # chronological rolling-10 series: win, then loss.
        self.assertEqual(s["winrate"][0], {"wr": 100.0, "n": 1})
        self.assertEqual(s["winrate"][1], {"wr": 50.0, "n": 2})
        self.assertEqual(s["winrate_n"] - base1["winrate_n"], 2)
        self.assertFalse(s["winrate_capped"])

        # Window clamps to the nearest supported size.
        self.assertEqual(self._get("/admin/api/feed_series?hours=3")[1]["hours"], 1)
        self.assertEqual(self._get("/admin/api/feed_series?hours=100")[1]["hours"], 168)
        # The 6h window picks the old game back up (73 five-minute buckets).
        clear_series_cache()
        s6 = self._get("/admin/api/feed_series?hours=6")[1]
        self.assertEqual(len(s6["throughput"]), 73)
        self.assertEqual(sum(b["n"] for b in s6["throughput"]), base6_sum + 5)

        # Short-lived cache: an immediate re-call returns the same object.
        p1 = admin_api.feed_series(self.state, 1)
        p2 = admin_api.feed_series(self.state, 1)
        self.assertIs(p1, p2)

    def test_ref_names_endpoint_and_feed_resolution(self):
        # The engine labels pool opponents ref{i} everywhere; every view
        # should show the pool deck's real Name= line instead.
        from deck_ga import read_dck
        pool2 = []
        for i, p in enumerate(self.pool):
            _, counts = read_dck(Path(p), IMPLEMENTED)
            q = self.tmp / f"named{i}.dck"
            write_dck(q, f"[Test] Named Deck {i}", counts)
            pool2.append(str(q))
        # A pool file without a Name= line falls back to its filename.
        _, counts = read_dck(Path(self.pool[0]), IMPLEMENTED)
        bare = self.tmp / "bare_pool.dck"
        bare.write_text("[metadata]\n[Main]\n"
                        + "\n".join(f"{n} {c}" for c, n in sorted(counts.items()))
                        + "\n")
        pool2.append(str(bare))

        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": pool2,
            "population": 3, "games_per_matchup": 2, "max_generations": 1,
            "elites": 1, "name": "refnames-epoch"})
        self.assertEqual(status, 200)
        epoch_id = body["epoch_id"]
        self._post("/api/register", {"client_id": "refnames-test", "capacity": 2,
                                     "engine_commit": "refnames1"})
        drain_epoch(self.state, client="refnames-test")

        # Endpoint: real names + filename fallback.
        status, rn = self._get(f"/admin/api/ref_names?epoch={epoch_id}")
        self.assertEqual(status, 200)
        self.assertEqual(rn["names"]["ref0"], "[Test] Named Deck 0")
        self.assertEqual(rn["names"][f"ref{len(pool2) - 1}"], "bare_pool")

        # Feed: seats + opponent resolve to the same names.
        status, feed = self._get("/admin/api/feed?limit=500")
        self.assertEqual(status, 200)
        games = [g for g in feed["games"] if g.get("epoch_id") == epoch_id]
        self.assertTrue(games)
        g0 = games[0]
        self.assertTrue(
            g0["opponent_name"].startswith(("[Test] Named Deck", "bare_pool")),
            g0["opponent_name"])
        self.assertIn(g0["seat0_name"], (g0["candidate"], g0["opponent_name"]))
        self.assertIn(g0["seat1_name"], (g0["candidate"], g0["opponent_name"]))

        # Cleanup: stop the epoch so pending units don't leak.
        status, _ = self._post(f"/api/epochs/{epoch_id}/stop")
        self.assertEqual(status, 200)

    def test_full_admin_flow(self):
        # An epoch through two generations, drained deterministically: the
        # first seed candidate wins everything it plays.
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 3, "games_per_matchup": 2, "max_generations": 2,
            "elites": 1, "name": "admin-epoch"})
        self.assertEqual(status, 200)
        epoch_id, run_id = body["epoch_id"], body["run_id"]
        self._post("/api/register", {"client_id": "admin-test", "capacity": 2,
                                     "engine_commit": "deadbeef123"})
        drain_epoch(self.state, client="admin-test",
                    winner=lambda cand: cand == "g0_c00")

        # Overview: progress complete, strategy + client visible, client work
        # stats from the results rows (fake_row writes durationMs=1000).
        status, ov = self._get("/admin/api/overview")
        self.assertEqual(status, 200)
        ep = next(e for e in ov["epochs"] if e["epoch_id"] == epoch_id)
        self.assertEqual(ep["status"], "complete")
        self.assertEqual(ep["units"]["done"], ep["units"]["total"])
        self.assertAlmostEqual(ep["progress"], 1.0)
        self.assertEqual(ep["breed_strategy"], "elites-plus-crossover")
        client = next(c for c in ov["clients"] if c["client_id"] == "admin-test")
        self.assertEqual(client["engine_commit"], "deadbeef123")
        self.assertEqual(client["games"], 20)  # 8 gen-0 + 12 gen-1 units
        self.assertEqual(client["avg_game_ms"], 1000)

        # Epoch detail: two generations with fitness + diversity + champion.
        status, det = self._get(f"/admin/api/epoch/{epoch_id}")
        self.assertEqual(status, 200)
        self.assertEqual([g["idx"] for g in det["generations"]], [0, 1])
        gen0, gen1 = det["generations"]
        self.assertEqual(gen1["candidates"], 3)  # 1 elite + 2 crossover children
        self.assertIsNotNone(gen1["best"])
        self.assertEqual(gen0["distinct"], 2)  # two distinct seed decks
        self.assertIsInstance(gen0["pairsim"], float)
        self.assertTrue(det["champions"])
        # The champion track links every champion to its candidate.
        for ch in det["champions"]:
            self.assertIsInstance(ch["cand_id"], int)
        # Top-decile card: the best 10% of the epoch's ranked decks.
        top = det["top_decks"]
        self.assertTrue(top)
        self.assertEqual(len(top), max(1, round(0.10 * det["top_decks_total"])))
        fits = [t["fitness"] for t in top]
        self.assertEqual(fits, sorted(fits, reverse=True))
        self.assertEqual(det["top_decks_cutoff"], fits[-1])
        best = max(g["best"] for g in det["generations"] if g["best"] is not None)
        self.assertAlmostEqual(top[0]["fitness"], best)
        self.assertIsNotNone(det["run_info"])
        # Per-client work stats for this epoch.
        cs = next(c for c in det["client_stats"] if c["client_id"] == "admin-test")
        self.assertEqual(cs["games"], 20)
        self.assertEqual(cs["avg_game_ms"], 1000)
        # Seed + pool decklists (pool decks recovered from the unit JSONs).
        self.assertEqual(len(det["seed_decklists"]), 2)
        self.assertTrue(all(s["cards"] for s in det["seed_decklists"]))
        self.assertEqual([p["name"] for p in det["pool_decklists"]], ["ref0", "ref1"])
        self.assertTrue(all(p["cards"] for p in det["pool_decklists"]))
        self.assertEqual(det["problem_units"], [])

        # Lineage: 2 seeds + 3 children; the children carry both parents;
        # per-generation diversity accompanies the tree.
        status, lin = self._get(f"/admin/api/run/{run_id}/lineage")
        self.assertEqual(status, 200)
        self.assertEqual(len(lin["candidates"]), 5)
        self.assertEqual([g["idx"] for g in lin["generations"]], [0, 1])
        self.assertTrue(all(g["pairsim"] is not None for g in lin["generations"]))
        children = [c for c in lin["candidates"] if c["gen"] == 1 and c["parent_b"]]
        self.assertEqual(len(children), 2)
        self.assertTrue(all(c["mutation_ops"] for c in children))

        # Candidate detail: decklist, expanded per-game record, per-opponent
        # breakdown, generation rank, ancestors, children.
        child = children[0]
        status, det2 = self._get(f"/admin/api/candidate/{child['cand_id']}")
        self.assertEqual(status, 200)
        self.assertEqual(sum(x["count"] for x in det2["decklist"]),
                         det2["candidate"]["total_cards"])
        self.assertEqual(len(det2["games"]), 4)  # 2 pool decks x 2 games
        self.assertIn("actions", det2["games"][0])
        self.assertIn("duration_ms", det2["games"][0])
        self.assertEqual(len(det2["per_opp"]), 2)
        self.assertTrue(all(o["games"] == 2 for o in det2["per_opp"]))
        self.assertIn(det2["gen_rank"], (1, 2, 3))
        self.assertEqual(det2["gen_size"], 3)
        self.assertEqual(sorted(det2["pool_names"]), ["ref0", "ref1"])
        self.assertEqual(len(det2["ancestors"]), 2)  # both gen-0 parents
        self.assertEqual(det2["children"], [])  # final generation
        # The ancestor walk reaches the seed candidates by name.
        self.assertEqual(sorted(a["name"] for a in det2["ancestors"]),
                         ["g0_c00", "g0_c01"])
        # unit_game_id links each game to the work unit that played it
        # (matched by opponent + seed within the run). The endpoint used to
        # compute this with a per-game correlated subquery; it now joins a
        # single bulk fetch in Python — the values must not change.
        for g in det2["games"]:
            row = self.state.conn.execute(
                "SELECT wu.game_id FROM work_units wu "
                "JOIN epochs e ON e.epoch_id = wu.epoch_id "
                "WHERE e.run_id=? AND wu.candidate=? AND wu.opp_name=? "
                "AND wu.seed=? LIMIT 1",
                (run_id, child["name"], g["opp_name"], g["seed"])).fetchone()
            self.assertEqual(g["unit_game_id"], row[0] if row else None,
                             f"unit_game_id mismatch vs {g['opp_name']} seed {g['seed']}")
        self.assertTrue(any(g["unit_game_id"] for g in det2["games"]),
                        "no game linked to a work unit")

    def test_compare_and_usage_endpoints(self):
        """Deck compare + card-usage analytics over a drained epoch."""
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 3, "games_per_matchup": 2, "max_generations": 1,
            "elites": 1, "name": "compare-epoch"})
        self.assertEqual(status, 200)
        epoch_id = body["epoch_id"]
        self._post("/api/register", {"client_id": "cmp-test", "capacity": 2,
                                     "engine_commit": "cmp1"})
        drain_epoch(self.state, client="cmp-test", winner=lambda c: c == "g0_c00")

        status, cl = self._get(f"/admin/api/candidate_list?epoch={epoch_id}")
        self.assertEqual(status, 200)
        cands = cl["candidates"]
        self.assertGreaterEqual(len(cands), 2)
        a, b = cands[0]["cand_id"], cands[1]["cand_id"]

        status, cmp_ = self._get(f"/admin/api/compare?epoch={epoch_id}&a={a}&b={b}")
        self.assertEqual(status, 200)
        self.assertEqual(cmp_["a"]["cand_id"], a)
        self.assertEqual(cmp_["b"]["cand_id"], b)
        # The candidate payload carries the epoch id so the drawer can link
        # into the compare view.
        status, cand = self._get(f"/admin/api/candidate/{a}")
        self.assertEqual(status, 200)
        self.assertEqual(cand["candidate"]["epoch_id"], epoch_id)
        self.assertIsInstance(cmp_["overlap"], float)
        # StubGraph has no vectors: embedding similarity degrades to None.
        self.assertIsNone(cmp_["embedding_similarity"])
        self.assertIsInstance(cmp_["only_a"], dict)
        self.assertIsInstance(cmp_["only_b"], dict)
        self.assertIsInstance(cmp_["count_diff"], dict)
        self.assertEqual(cmp_["h2h"]["games"], 0)  # gen-0 seeds never meet

        status, _ = self._get(f"/admin/api/compare?epoch={epoch_id}&a=x&b=1")
        self.assertEqual(status, 400)
        status, _ = self._get(f"/admin/api/compare?epoch=99999&a={a}&b={b}")
        self.assertEqual(status, 404)

        status, cu = self._get(f"/admin/api/card_usage?epoch={epoch_id}")
        self.assertEqual(status, 200)
        self.assertGreater(cu["total_decks"], 0)
        self.assertTrue(cu["usage"])
        self.assertEqual(cu["trend"]["cards"],
                         [u["card_name"] for u in cu["usage"][:5]])
        self.assertTrue(cu["trend"]["gens"])
        for c in cu["trend"]["cards"]:
            self.assertEqual(len(cu["trend"]["usage"][c]),
                             len(cu["trend"]["gens"]))
        self._post(f"/api/epochs/{epoch_id}/stop")

    def test_evaluate_deck_flow(self):
        """Evaluate-my-deck: the eval epoch mirrors the reference config, the
        deck plays out through the normal machinery, and the result comes back
        as a percentile against the reference epoch's ranked decks."""
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 3, "games_per_matchup": 2, "max_generations": 1,
            "elites": 1, "name": "ref-epoch", "size_penalty_k": 0.02,
            "size_penalty_target": 70})
        self.assertEqual(status, 200)
        ref_id = body["epoch_id"]
        self._post("/api/register", {"client_id": "ev-test", "capacity": 2,
                                     "engine_commit": "ev1"})
        drain_epoch(self.state, client="ev-test", winner=lambda c: c == "g0_c00")

        # Upload a deck to evaluate (the .dck text path). Includes a DFC
        # export-style name: the engine declares one face, so validation
        # must resolve "A // B" the way read_dck does.
        dck = ("[metadata]\nName=Test Homebrew\n\n[Main]\n"
               "4 Lightning Bolt\n4 Counterspell // Fake Back Face\n"
               "4 Giant Growth\n20 Mountain\n28 Forest\n")
        status, up = self._post("/api/decks", {"name": "Test Homebrew", "dck": dck})
        self.assertEqual(status, 200)
        deck_id = up["deck"]["deck_id"]

        status, ev = self._post("/admin/api/evaluate_deck", {
            "deck_id": deck_id, "ref_epoch_id": ref_id, "games_per_matchup": 2})
        self.assertEqual(status, 200)
        eval_epoch = ev["eval"]["eval_epoch_id"]
        self.assertEqual(ev["eval"]["epoch_name"],
                         f"eval: Test Homebrew vs epoch {ref_id}")

        # The eval epoch mirrors the reference: same pool and size penalty,
        # one candidate, one generation, no game floor.
        status, det = self._get(f"/admin/api/epoch/{eval_epoch}")
        self.assertEqual(status, 200)
        cfg = det["config"]
        self.assertEqual(cfg["size_penalty_k"], 0.02)
        self.assertEqual(cfg["population"], 1)
        self.assertEqual(cfg["max_generations"], 1)
        self.assertEqual(cfg["min_games_per_gen"], 0)
        ref_det = self._get(f"/admin/api/epoch/{ref_id}")[1]
        self.assertEqual([Path(p).name for p in cfg["pool"]],
                         [Path(p).name for p in ref_det["config"]["pool"]])
        # The deck was written as a .dck under data_dir/eval_decks.
        eval_files = list((self.state.data_dir / "eval_decks").glob("*.dck"))
        self.assertTrue(any("Test_Homebrew" in f.name for f in eval_files))

        # Play it out, then read the result back.
        drain_epoch(self.state, client="ev-test", winner=lambda c: True)
        status, lst = self._get("/admin/api/evaluations")
        self.assertEqual(status, 200)
        e = lst["evaluations"][0]
        self.assertEqual(e["eval_id"], ev["eval"]["eval_id"])
        self.assertEqual(e["deck_name"], "Test Homebrew")
        self.assertEqual(e["status"], "complete")
        self.assertIsNotNone(e["fitness"])
        self.assertIsNotNone(e["beats_pct"])
        self.assertGreaterEqual(e["beats_pct"], 0.0)
        self.assertLessEqual(e["beats_pct"], 100.0)
        self.assertGreater(e["ref_total"], 0)

        # Validation: unknown reference epoch, bad game count, missing deck.
        status, _ = self._post("/admin/api/evaluate_deck", {
            "deck_id": deck_id, "ref_epoch_id": 99999, "games_per_matchup": 2})
        self.assertEqual(status, 404)
        status, _ = self._post("/admin/api/evaluate_deck", {
            "deck_id": deck_id, "ref_epoch_id": ref_id, "games_per_matchup": 0})
        self.assertEqual(status, 400)
        status, _ = self._post("/admin/api/evaluate_deck", {
            "ref_epoch_id": ref_id, "games_per_matchup": 2})
        self.assertEqual(status, 400)
        self._post(f"/api/epochs/{ref_id}/stop")

    def _drain_matches(self, client, capacity=64):
        """Lease and submit every pending match-lane game (seat 0 wins)."""
        while True:
            units = self.state.assign_work(client, capacity)
            if not units:
                return
            for u in units:
                if u["epoch_id"] is not None:
                    continue  # epoch unit, not a match game
                self.state.submit_result(u["game_id"], client, fake_row(u, 0))

    def test_tournament_bracket_flow(self):
        """Tournament: fitness-seeded bracket, match-lane series, automatic
        advancement, champion crown — and no pollution of the user-match list."""
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 8, "games_per_matchup": 2, "max_generations": 2,
            "elites": 1, "name": "tour-epoch"})
        self.assertEqual(status, 200)
        epoch_id = body["epoch_id"]
        self._post("/api/register", {"client_id": "t-test", "capacity": 8,
                                     "engine_commit": "t1"})
        drain_epoch(self.state, client="t-test", winner=lambda c: c == "g0_c00")
        ranked = self.state.conn.execute(
            """SELECT cand_id, name FROM candidates
               WHERE run_id = (SELECT run_id FROM epochs WHERE epoch_id=?)
                 AND fitness IS NOT NULL
               ORDER BY fitness DESC, cand_id ASC""", (epoch_id,)).fetchall()
        self.assertGreaterEqual(len(ranked), 8)

        t = self.state.create_tournament(epoch_id, size=8, games_per_match=2)
        self.assertEqual(t["status"], "running")
        status, feed = self._get("/admin/api/feed")
        self.assertEqual(status, 200)
        tournament = next(p for p in feed["tournament_progress"]
                          if p["tournament_id"] == t["tournament_id"])
        self.assertEqual((tournament["done"], tournament["total"]), (0, 14))
        self.assertTrue(all(p["kind"] != "tournament" for p in feed["match_progress"]))
        units = self.state.assign_work("t-test", 2)
        self.state.submit_result(units[0]["game_id"], "t-test", fake_row(units[0], 0))
        _, feed = self._get("/admin/api/feed")
        tournament = next(p for p in feed["tournament_progress"]
                          if p["tournament_id"] == t["tournament_id"])
        self.assertEqual((tournament["done"], tournament["assigned"]), (1, 1))
        self.state.submit_result(units[1]["game_id"], "t-test", fake_row(units[1], 0))
        r1 = [m for m in t["matches"] if m["round"] == 1]
        self.assertEqual(len(r1), 4)
        # Standard seed order [1,8,4,5,2,7,3,6] -> pairs (1,8),(4,5),(2,7),(3,6)
        self.assertEqual([(m["a"]["seed"], m["b"]["seed"]) for m in r1],
                         [(1, 8), (4, 5), (2, 7), (3, 6)])
        self.assertEqual([(m["a"]["cand_id"], m["b"]["cand_id"]) for m in r1],
                         [(ranked[s - 1][0], ranked[k - 1][0])
                          for s, k in ((1, 8), (4, 5), (2, 7), (3, 6))])
        # Tournament series stay out of the user-match list.
        self.assertTrue(all(m["kind"] != "tournament"
                            for m in self.state.list_matches()))

        # Two-game series where seat 0 always wins end 1-1, so the better
        # seed advances every round — the #1 seed must win the whole bracket.
        self._drain_matches("t-test")
        self._drain_matches("t-test")
        t = self.state.tournaments(epoch_id)[0]
        self.assertEqual(t["status"], "complete")
        status, feed = self._get("/admin/api/feed")
        self.assertNotIn(t["tournament_id"],
                         {p["tournament_id"] for p in feed["tournament_progress"]})
        self.assertEqual(t["champion_cand_id"], ranked[0][0])
        self.assertEqual(t["champion"]["name"], ranked[0][1])
        # 8 -> 4 -> 2 -> 1: seven series, every one with a winner.
        self.assertEqual(len(t["matches"]), 7)
        self.assertTrue(all(m["winner_cand_id"] is not None for m in t["matches"]))
        self.assertEqual([m["round"] for m in t["matches"]],
                         [1, 1, 1, 1, 2, 2, 3])

        # Validation.
        with self.assertRaises(C2Error):
            self.state.create_tournament(epoch_id, size=5)
        with self.assertRaises(C2Error):
            self.state.create_tournament(epoch_id, size=32)  # only 8 ranked
        with self.assertRaises(C2Error):
            self.state.create_tournament(99999)

    def test_holdout_generalization_flow(self):
        """Holdout eval: top candidates play non-pool decks through the match
        lane (no fitness contamination), and the status reports the pool-vs-
        holdout win-rate gap."""
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 4, "games_per_matchup": 2, "max_generations": 1,
            "elites": 1, "name": "hold-epoch"})
        self.assertEqual(status, 200)
        epoch_id = body["epoch_id"]
        self._post("/api/register", {"client_id": "h-test", "capacity": 4,
                                     "engine_commit": "h1"})
        drain_epoch(self.state, client="h-test", winner=lambda c: c == "g0_c00")

        # Two real holdout decks in data_dir/holdout_decks (not pool decks).
        hdir = self.state.data_dir / "holdout_decks"
        hdir.mkdir(parents=True, exist_ok=True)
        (hdir / "HoldoutA.dck").write_text(
            "[metadata]\nName=HoldoutA\n\n[Main]\n4 Lightning Bolt\n"
            "4 Lightning Strike\n3 Giant Growth\n21 Mountain\n28 Forest\n")
        (hdir / "HoldoutB.dck").write_text(
            "[metadata]\nName=HoldoutB\n\n[Main]\n4 Counterspell\n"
            "4 Mind Rot\n3 Giant Growth\n25 Island\n24 Plains\n")

        result = self.state.create_holdout(epoch_id, top_n=2, games=2, decks=2)
        self.assertEqual(result["runs"], 4)   # 2 candidates x 2 decks
        self.assertEqual(sorted(result["holdout_decks"]), ["HoldoutA", "HoldoutB"])
        # Holdout series stay out of the user-match list.
        self.assertTrue(all(m["kind"] != "holdout"
                            for m in self.state.list_matches()))

        # Seat 0 wins every game: each 2-game series splits 1-1, so every
        # candidate goes 2-2 against the holdouts.
        self._drain_matches("h-test")
        st = self.state.holdout_status(epoch_id)
        self.assertEqual(len(st["candidates"]), 2)
        for c in st["candidates"]:
            self.assertEqual(len(c["runs"]), 2)
            self.assertEqual(c["holdout"]["wins"], 2)
            self.assertEqual(c["holdout"]["losses"], 2)
            self.assertEqual(c["holdout"]["win_rate"], 0.5)
            self.assertIsNotNone(c["gap"])
            self.assertEqual(c["pool"]["games"] > 0, True)
        self.assertEqual(st["holdout_decks"], ["HoldoutA", "HoldoutB"])

        # Validation.
        with self.assertRaises(C2Error):
            self.state.create_holdout(epoch_id, top_n=0)
        with self.assertRaises(C2Error):
            self.state.create_holdout(99999)

    def test_delete_epoch_flow(self):
        """Admin epoch deletion: preview counts, FK-safe delete, stream +
        run-dir cleanup, and the running-epoch refusal."""
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 3, "games_per_matchup": 2, "max_generations": 1,
            "elites": 1, "name": "delete-me"})
        self.assertEqual(status, 200)
        aid = body["epoch_id"]
        self._post("/api/register", {"client_id": "d-test", "capacity": 2,
                                     "engine_commit": "d1"})
        drain_epoch(self.state, client="d-test", winner=lambda c: c == "g0_c00")
        self._post(f"/api/epochs/{aid}/stop")
        # Fake stream files for the epoch's units.
        sdir = self.state.data_dir / "streams"
        sdir.mkdir(parents=True, exist_ok=True)
        gids = [r[0] for r in self.state.conn.execute(
            "SELECT game_id FROM work_units WHERE epoch_id=?", (aid,))]
        self.assertTrue(gids)
        for gid in gids:
            (sdir / f"{gid}.jsonl").write_text("{}\n")
        (sdir / f"{gids[0]}.jsonl.gz").write_bytes(b"compressed")

        # Preview: counts, writes nothing.
        status, prev = self._get(f"/admin/api/epochs/{aid}/delete?preview=1")
        self.assertEqual(status, 200)
        self.assertTrue(prev["preview"])
        self.assertEqual(prev["counts"]["epochs"], 1)
        self.assertEqual(prev["counts"]["work_units"], len(gids))
        self.assertIsNotNone(self.state.conn.execute(
            "SELECT epoch_id FROM epochs WHERE epoch_id=?",
            (aid,)).fetchone())

        # Delete.
        status, r = self._post(f"/admin/api/epochs/{aid}/delete", {})
        self.assertEqual(status, 200)
        self.assertTrue(r["ok"])
        self.assertEqual(r["streams_removed"], len(gids) + 1)
        self.assertTrue(r["run_dir_removed"])
        for gid in gids:
            self.assertFalse((sdir / f"{gid}.jsonl").exists())
            self.assertFalse((sdir / f"{gid}.jsonl.gz").exists())
        self.assertIsNone(self.state.conn.execute(
            "SELECT epoch_id FROM epochs WHERE epoch_id=?",
            (aid,)).fetchone())
        self.assertIsNone(self.state.conn.execute(
            "SELECT run_id FROM runs WHERE run_id=?",
            (body["run_id"],)).fetchone())
        self.assertEqual(self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE epoch_id=?",
            (aid,)).fetchone()[0], 0)

        # A running epoch is refused.
        status, body2 = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 3, "games_per_matchup": 2, "max_generations": 2,
            "elites": 1, "name": "running-one"})
        self.assertEqual(status, 200)
        bid = body2["epoch_id"]
        status, err = self._post(f"/admin/api/epochs/{bid}/delete", {})
        self.assertEqual(status, 400)
        self.assertIn("running", err["error"])
        self._post(f"/api/epochs/{bid}/stop")


class TestNewPipeline(CoreFixture):
    """The PLAN.md pipeline through the C2: MESB archive, ε-lexicase breeding,
    two-stage funnel, tier seeding. Hermetic — stub graph + synthetic card meta,
    game results synthesized by drain_epoch."""

    def _count(self, sql, *args):
        return self.state.conn.execute(sql, args).fetchone()[0]

    def test_mesb_lexicase_from_files_seeding_runs_two_generations(self):
        config = self.small_config(breed_strategy="mesb-lexicase",
                                   seed_strategy="files", max_generations=2,
                                   population=2, games_per_matchup=4)
        epoch_id = self.state.create_epoch(config)["epoch_id"]
        # Gen 0: 2 seeds x 2 pool decks x 4 games, all at once (funnel off).
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=0", epoch_id), 16)
        drain_epoch(self.state)
        row = self.state.conn.execute(
            "SELECT status, current_generation FROM epochs WHERE epoch_id=?",
            (epoch_id,)).fetchone()
        self.assertEqual(row[0], "complete")
        self.assertEqual(row[1], 1)
        # Gen 1 was bred from the persisted archive (2 candidates).
        self.assertEqual(
            self._count("SELECT COUNT(DISTINCT candidate) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage IN (1,2)", epoch_id), 2)
        # The archive persisted incumbents and the detailed fitness fields were
        # stored, including the per-opponent scores lexicase selects on.
        self.assertGreaterEqual(
            self._count("SELECT COUNT(*) FROM archive_members WHERE epoch_id=?",
                        epoch_id), 1)
        self.assertGreaterEqual(
            self._count("SELECT COUNT(*) FROM candidates WHERE fitness_F IS NOT NULL"),
            2)
        self.assertGreaterEqual(
            self._count("SELECT COUNT(*) FROM candidates "
                        "WHERE opp_scores_json IS NOT NULL"), 2)

    def test_funnel_runs_stage1_then_stage2_for_survivors(self):
        config = self.small_config(breed_strategy="mesb-lexicase",
                                   seed_strategy="files", max_generations=1,
                                   population=2, games_per_matchup=4,
                                   funnel={"stage1_games_per_opp": 1})
        epoch_id = self.state.create_epoch(config)["epoch_id"]
        # Only stage 1 is queued at first: 2 candidates x 2 pool x 1 game.
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND stage=1", epoch_id), 4)
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND stage=2", epoch_id), 0)
        drain_epoch(self.state)
        # The gate let both through (empty archive at gen 0), so stage 2 ran the
        # remaining 3 games per matchup.
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND stage=2", epoch_id), 12)
        phase = self.state.conn.execute(
            "SELECT phase FROM generation_funnel WHERE epoch_id=? AND generation=0",
            (epoch_id,)).fetchone()[0]
        self.assertEqual(phase, "done")
        self.assertEqual(
            self.state.conn.execute(
                "SELECT status FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0],
            "complete")

    def test_funnel_gate_discards_offspring_below_incumbent(self):
        # Gen 0 winners seed a high-F archive incumbent; gen 1 offspring (bred
        # from it) lose their stage-1 games, so their Hoeffding UCB falls below
        # the incumbent and the gate refuses to spend stage-2 games on them.
        config = self.small_config(breed_strategy="mesb-lexicase",
                                   seed_strategy="files", max_generations=2,
                                   population=2, games_per_matchup=8,
                                   funnel={"stage1_games_per_opp": 6})
        epoch_id = self.state.create_epoch(config)["epoch_id"]
        drain_epoch(self.state, winner=lambda cand: cand.startswith("g0"))
        # Gen 0 passed the gate (empty archive) and ran its stage 2.
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=0 AND stage=2", epoch_id), 8)
        # Gen 0 ran its stage-1 gauntlet before stage 2, and its winners were
        # inserted into the archive — the incumbent gen 1 races against.
        self.assertGreater(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=0 AND stage=1", epoch_id), 0)
        self.assertGreaterEqual(
            self._count("SELECT COUNT(*) FROM archive_members WHERE epoch_id=?",
                        epoch_id), 1)
        # Gen 1 was bred + stage-1 gauntleted, but every offspring was dropped.
        self.assertGreater(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage=1", epoch_id), 0)
        self.assertEqual(
            self._count("SELECT COUNT(*) FROM work_units "
                        "WHERE epoch_id=? AND generation=1 AND stage=2", epoch_id), 0)
        self.assertEqual(
            self.state.conn.execute(
                "SELECT status FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0],
            "complete")

    def test_tiers_seeding_builds_legal_solver_decks(self):
        config = self.small_config(breed_strategy="mesb-lexicase",
                                   seed_strategy="tiers", max_generations=1,
                                   population=3, games_per_matchup=2)
        result = self.state.create_epoch(config)
        epoch_id = result["epoch_id"]
        cands = self.state.conn.execute(
            """SELECT c.cand_id FROM candidates c JOIN generations g ON g.gen_id=c.gen_id
               WHERE g.run_id=? AND g.idx=0""", (result["run_id"],)).fetchall()
        self.assertEqual(len(cands), 3)
        for (cand_id,) in cands:
            cards = dict(self.state.conn.execute(
                "SELECT card_name, count FROM cards WHERE cand_id=?", (cand_id,)).fetchall())
            lands = sum(n for c, n in cards.items() if c in LANDS)
            self.assertGreaterEqual(sum(cards.values()), 60)  # 60 is a floor
            self.assertGreaterEqual(lands, 18)
            for c in cards:
                self.assertIn(c, CARD_META)
        drain_epoch(self.state)
        self.assertEqual(
            self.state.conn.execute(
                "SELECT status FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0],
            "complete")

    def test_static_gate_filters_legality_and_castability(self):
        import deck_ga
        config = self.small_config(breed_strategy="mesb-lexicase",
                                   funnel={"stage1_games_per_opp": 1})

        def gate(*count_list):
            inds = [deck_ga.Individual(deck_ga.DeckState(c, 60, 0.4))
                    for c in count_list]
            return self.state._static_gate(inds, config)

        good = {"PoolG1": 4, "PoolG2": 4, "Forest": 52}
        over = {"PoolG1": 5, "Forest": 55}                    # copy-cap violation
        uncastable = {"PoolG1": 4, "PoolG2": 4, "Island": 52}  # green on islands

        # A coherent mono-green deck passes ...
        self.assertEqual(len(gate(good)), 1)
        # ... a copy-cap violation is rejected ...
        self.assertEqual(len(gate(over)), 0)
        # ... and so is an uncastable deck.
        self.assertEqual(len(gate(uncastable)), 0)
        # Paired with a good deck, only the good one survives.
        out = gate(good, over)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].deck.counts, good)
        out = gate(good, uncastable)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].deck.counts, good)

    def test_funnel_knobs(self):
        config = self.small_config(breed_strategy="mesb-lexicase",
                                   games_per_matchup=8,
                                   funnel={"stage1_games_per_opp": 2,
                                           "stage2_max_games": 6, "ucb": 0.95})
        self.assertEqual(self.state._stage1_games(config), 2)
        # stage2_max_games=6 across the 2-deck pool caps stage 2 at 3/opp.
        self.assertEqual(self.state._stage2_games_per_opp(config), 3)
        self.assertEqual(self.state._ucb_confidence(config), 0.95)
        self.assertEqual(self.state._castability_min(config), 0.85)

    def test_boundary_recalibrate_every_gates_recalibration(self):
        # The MESB cell boundaries are recalibrated on a schedule (PLAN.md §3.3):
        # boundary_recalibrate_every=1 recalibrates every generation, =2 only the
        # even ones. A spy on MESBArchive.recalibrate counts the calls across a
        # two-generation epoch to pin the gating directly.
        import deck_ga
        calls: list[int] = []
        orig = deck_ga.MESBArchive.recalibrate

        def spy(archive, points):
            calls.append(len(points))
            return orig(archive, points)

        deck_ga.MESBArchive.recalibrate = spy
        try:
            for k, expected in ((1, 2), (2, 1)):
                calls.clear()
                config = self.small_config(breed_strategy="mesb-lexicase",
                                           seed_strategy="files", max_generations=2,
                                           population=2, games_per_matchup=4,
                                           boundary_recalibrate_every=k)
                epoch_id = self.state.create_epoch(config)["epoch_id"]
                drain_epoch(self.state)
                self.assertEqual(
                    self.state.conn.execute(
                        "SELECT status FROM epochs WHERE epoch_id=?",
                        (epoch_id,)).fetchone()[0], "complete")
                # One recalibrate per generation that hits the schedule.
                self.assertEqual(len(calls), expected, f"K={k}")
                self.assertGreaterEqual(
                    self._count("SELECT COUNT(*) FROM archive_members WHERE epoch_id=?",
                                epoch_id), 1)
        finally:
            deck_ga.MESBArchive.recalibrate = orig

    def test_admin_epoch_detail_exposes_archive_and_funnel(self):
        import admin_api
        config = self.small_config(breed_strategy="mesb-lexicase",
                                   seed_strategy="files", max_generations=1,
                                   population=2, games_per_matchup=4,
                                   funnel={"stage1_games_per_opp": 1})
        epoch_id = self.state.create_epoch(config)["epoch_id"]
        drain_epoch(self.state)
        detail = admin_api.epoch_detail(self.state, epoch_id)
        # Funnel phase + per-stage unit counts are exposed per generation.
        gen0 = detail["generations"][0]
        self.assertEqual(gen0["funnel_phase"], "done")
        self.assertEqual(gen0["stages"]["1"]["done"], 4)
        self.assertEqual(gen0["stages"]["2"]["done"], 12)
        progress = detail["deck_progress"]
        self.assertFalse(progress["racing"])
        self.assertEqual(sum(d["done"] for d in progress["decks"]), 16)
        self.assertTrue(all(d["estimated_games"] is None for d in progress["decks"]))
        # The MESB archive + the pipeline config ride along.
        self.assertGreaterEqual(detail["archive"]["size"], 1)
        # The candidate record rides along so the grid shows fitness + win rate.
        cells = detail["archive"]["cells"]
        for cell in cells:
            for field in ("wins", "losses", "draws", "games"):
                self.assertIn(field, cell)
        self.assertTrue(any(c["wins"] is not None for c in cells),
                        "expected an archive incumbent with a recorded game")
        self.assertEqual(detail["config"]["breed_strategy"], "mesb-lexicase")
        self.assertEqual(detail["config"]["funnel"], {"stage1_games_per_opp": 1})


class TestAPIKeys(_ServerFixture, unittest.TestCase):
    """Donor api keys: create/list/rename/revoke/restore + the auth split."""

    def _create(self, name="donor-1"):
        status, body = self._post("/admin/api/keys", {"name": name})
        self.assertEqual(status, 200)
        return body["key"]

    def test_concurrent_key_authentication(self):
        token = self.state.create_api_key("busy")["token"]
        results = []

        def authenticate():
            for _ in range(500):
                try:
                    results.append(self.state.authenticate_api_key(token) is not None)
                except Exception:
                    results.append(False)

        threads = [threading.Thread(target=authenticate) for _ in range(8)]
        for thread in threads:
            thread.start()

        for thread in threads:
            thread.join()

        self.assertEqual(results.count(True), 4000)

    def test_create_requires_name_and_mints_token(self):
        status, _ = self._post("/admin/api/keys", {"name": "   "})
        self.assertEqual(status, 400)
        key = self._create("alice-laptop")
        self.assertTrue(key["token"].startswith("c2k_"))
        self.assertEqual(key["name"], "alice-laptop")
        self.assertIsNone(key["revoked_at"])
        self.assertEqual(key["use_count"], 0)

    def test_duplicate_names_allowed(self):
        # Names are panel labels, not bindings — two donors may share a name.
        self._create("shared")
        self._create("shared")

    def test_key_authenticates_worker_endpoints_and_records_use(self):
        key = self._create("bob")
        for path, body in (("/api/register", {"client_id": "bob-box", "capacity": 2}),
                           ("/api/renew", {"client_id": "bob-box", "game_ids": []})):
            status, _ = self._post(path, body, token=key["token"])
            self.assertEqual(status, 200)
        status, listing = self._get("/admin/api/keys")
        row = [k for k in listing["keys"] if k["key_id"] == key["key_id"]][0]
        self.assertEqual(row["use_count"], 2)
        self.assertEqual(row["last_client_id"], "bob-box")
        self.assertIsNotNone(row["last_used_at"])

    def test_one_key_many_clients(self):
        # The donor use case: a shared key, any number of machines.
        key = self._create("family-share")
        for cid in ("alice-pc", "bob-laptop", "carol-server"):
            status, _ = self._post("/api/register",
                                   {"client_id": cid, "capacity": 4},
                                   token=key["token"])
            self.assertEqual(status, 200)
        status, listing = self._get("/admin/api/keys")
        row = [k for k in listing["keys"] if k["key_id"] == key["key_id"]][0]
        self.assertEqual(row["use_count"], 3)
        self.assertEqual(row["last_client_id"], "carol-server")

    def test_key_tier_reads_panel_admin_only_controls(self):
        key = self._create("mallory")
        # Read-only panel data is open to keys (the panel-login tier)...
        for path in ("/admin/api/overview", "/admin/api/leaderboard", "/api/health"):
            status, _ = self._get(path, token=key["token"])
            self.assertEqual(status, 200, path)
        # ...the session reports the key tier...
        status, sess = self._get("/admin/api/session", token=key["token"])
        self.assertEqual(status, 200)
        self.assertFalse(sess["admin"])
        self.assertEqual(sess["credential"], "api-key")
        self.assertEqual(sess["key_name"], "mallory")
        # ...but api-key management and epoch mutations stay server-token only.
        status, _ = self._get("/admin/api/keys", token=key["token"])
        self.assertEqual(status, 403)
        status, _ = self._post("/admin/api/keys", {"name": "x"}, token=key["token"])
        self.assertEqual(status, 403)
        status, _ = self._post("/api/epochs",
                               {"seed_decks": self.seeds, "pool": self.pool},
                               token=key["token"])
        self.assertEqual(status, 403)
        # The server token keeps full admin access.
        status, sess = self._get("/admin/api/session")
        self.assertTrue(sess["admin"])
        self.assertEqual(sess["credential"], "server-token")
        status, _ = self._get("/admin/api/overview")
        self.assertEqual(status, 200)

    def test_revoke_and_restore(self):
        key = self._create("temp")
        status, _ = self._post("/api/register", {"client_id": "c", "capacity": 1},
                               token=key["token"])
        self.assertEqual(status, 200)
        status, body = self._post(f"/admin/api/keys/{key['key_id']}/revoke")
        self.assertEqual(status, 200)
        self.assertIsNotNone(body["key"]["revoked_at"])
        # Revoked keys are rejected on worker endpoints...
        status, _ = self._post("/api/register", {"client_id": "c", "capacity": 1},
                               token=key["token"])
        self.assertEqual(status, 401)
        # ...and on panel reads too (the gate is uniform)...
        for path in ("/api/health", "/admin/api/overview"):
            status, _ = self._get(path, token=key["token"])
            self.assertEqual(status, 401, path)
        # ...and revoking twice is a no-op, not an error.
        status, body = self._post(f"/admin/api/keys/{key['key_id']}/revoke")
        self.assertEqual(status, 200)
        status, body = self._post(f"/admin/api/keys/{key['key_id']}/restore")
        self.assertEqual(status, 200)
        self.assertIsNone(body["key"]["revoked_at"])
        status, _ = self._post("/api/register", {"client_id": "c", "capacity": 1},
                               token=key["token"])
        self.assertEqual(status, 200)

    def test_rename_and_404s(self):
        key = self._create("old-name")
        status, body = self._post(f"/admin/api/keys/{key['key_id']}/rename",
                                  {"name": "new-name"})
        self.assertEqual(status, 200)
        self.assertEqual(body["key"]["name"], "new-name")
        status, _ = self._post(f"/admin/api/keys/{key['key_id']}/rename", {"name": ""})
        self.assertEqual(status, 400)
        for action in ("revoke", "restore", "rename"):
            status, _ = self._post(f"/admin/api/keys/999999/{action}", {"name": "x"})
            self.assertEqual(status, 404)

    def test_unknown_token_rejected_on_worker_endpoints(self):
        status, _ = self._post("/api/register", {"client_id": "x", "capacity": 1},
                               token="c2k_not_a_real_key")
        self.assertEqual(status, 401)

    def test_delete_requires_revoke_then_removes_key(self):
        key = self._create("temp-delete")
        # An active key cannot be deleted.
        status, body = self._post(f"/admin/api/keys/{key['key_id']}/delete")
        self.assertEqual(status, 409)
        self.assertIn("revoke", body["error"])
        status, _ = self._post(f"/admin/api/keys/{key['key_id']}/revoke")
        self.assertEqual(status, 200)
        status, body = self._post(f"/admin/api/keys/{key['key_id']}/delete")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        status, listing = self._get("/admin/api/keys")
        ids = [k["key_id"] for k in listing["keys"]]
        self.assertNotIn(key["key_id"], ids)
        # Gone from the leaderboard too; a second delete is a 404.
        status, body = self._get("/admin/api/leaderboard")
        names = [r["name"] for r in body["leaderboard"]]
        self.assertNotIn("temp-delete", names)
        status, _ = self._post(f"/admin/api/keys/{key['key_id']}/delete")
        self.assertEqual(status, 404)

    def test_delete_is_admin_only(self):
        # An ACTIVE key authenticates but is refused on admin endpoints (403).
        # (A revoked key never authenticates — it 401s before the admin check.)
        key = self._create("temp-x")
        status, _ = self._post(f"/admin/api/keys/{key['key_id']}/delete",
                               token=key["token"])
        self.assertEqual(status, 403)

    def test_leaderboard_is_panel_read_data(self):
        # The leaderboard is a panel view: api-key users can read it (it
        # carries key names and stats, never tokens), as can the server token.
        key = self._create("donor-x")
        status, _ = self._get("/admin/api/leaderboard", token=key["token"])
        self.assertEqual(status, 200)
        status, body = self._get("/admin/api/leaderboard")
        self.assertEqual(status, 200)
        names = [r["name"] for r in body["leaderboard"]]
        self.assertIn("donor-x", names)

    def test_work_through_key_stamps_key_id_on_units(self):
        key = self._create("donor-y")
        status, _ = self._post("/api/epochs",
                               {"seed_decks": self.seeds, "pool": self.pool,
                                "population": 1, "games_per_matchup": 1,
                                "max_generations": 1})
        self.assertEqual(status, 200)
        status, body = self._post("/api/work",
                                  {"client_id": "donor-box", "capacity": 4},
                                  token=key["token"])
        self.assertEqual(status, 200)
        self.assertTrue(body["games"])
        kids = {r[0] for r in self.state.conn.execute(
            "SELECT DISTINCT key_id FROM work_units WHERE state='assigned'")}
        self.assertEqual(kids, {key["key_id"]})


class TestActivityWindows(CoreFixture):
    def _fixture(self):
        self.epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        self.alice = self.state.create_api_key("window-alice")
        self.bob = self.state.create_api_key("window-bob")
        self.state.heartbeat("alice-pc", 2, "engine-test", "host capacity=13")
        now = time.time()
        for key, client, ages in ((self.alice, "alice-pc", (7200, 8 * 86400, 31 * 86400)),
                                  (self.bob, "bob-pc", (1800, 1200))):
            units = self.state.assign_work(client, len(ages), key_id=key["key_id"])
            self.assertEqual(len(units), len(ages))
            for unit, age in zip(units, ages):
                self.state.submit_result(
                    unit["game_id"], client, self.fake_row(unit),
                    {"hostname": "reported-host", "engine_commit": "result-engine",
                     "wall_ms": 1234, "custom": {"hardware": "<custom-value>"}})
                self.state.conn.execute(
                    "UPDATE work_units SET completed_at=? WHERE game_id=?",
                    (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now - age)),
                     unit["game_id"]))
        self.state.assign_work("alice-pc", 1, key_id=self.alice["key_id"])
        self.state.conn.commit()

    def test_period_counts_and_ranking(self):
        self._fixture()
        for hours, alice_count in ((1, 0), (24, 1), (168, 1), (720, 2), (0, 3)):
            rows = self.state.leaderboard(hours)
            teams = {row["name"]: row for row in rows}
            self.assertEqual(teams["window-alice"]["games_done"], alice_count)
            self.assertEqual(teams["window-bob"]["games_done"], 2)
            self.assertEqual(teams["window-alice"]["games_in_progress"], 1)
            if hours:
                self.assertEqual(teams["window-bob"]["rate_per_h"], round(2 / hours, 1))
        self.assertEqual(self.state.leaderboard(1)[0]["name"], "window-bob")
        self.assertEqual(self.state.leaderboard()[0]["name"], "window-alice")

    def test_worker_registration_and_latest_metadata_are_preserved(self):
        self._fixture()
        team = next(row for row in self.state.leaderboard(1)
                    if row["key_id"] == self.alice["key_id"])
        worker = team["clients"][0]
        self.assertEqual(worker["registration"]["info"], "host capacity=13")
        self.assertEqual(worker["registration"]["capacity"], 2)
        self.assertEqual(worker["registration"]["engine_commit"], "engine-test")
        self.assertIsNotNone(worker["registration"]["last_heartbeat"])
        self.assertEqual(worker["last_game"]["metadata"]["custom"],
                         {"hardware": "<custom-value>"})
        self.assertEqual(worker["last_game"]["metadata"]["wall_ms"], 1234)
        self.assertEqual(worker["last_game"]["source"], "epoch")

    def test_match_completion_and_live_assignment_are_included(self):
        self._fixture()
        names = [row[0] for row in self.state.conn.execute(
            """SELECT c.name FROM candidates c JOIN generations g ON g.gen_id=c.gen_id
               JOIN epochs e ON e.run_id=g.run_id WHERE e.epoch_id=? ORDER BY c.name LIMIT 2""",
            (self.epoch_id,))]
        refs = [{"epoch_id": self.epoch_id, "candidate": name} for name in names]
        self.state.create_match(self.alice["key_id"], refs[0], refs[1], 2)
        unit = self.state.assign_work("alice-pc", 1, key_id=self.alice["key_id"])[0]
        self.state.submit_result(unit["game_id"], "alice-pc", self.fake_row(unit),
                                 {"hardware": {"threads": 16}})
        self.state.assign_work("alice-pc", 1, key_id=self.alice["key_id"])
        team = next(row for row in self.state.leaderboard(1)
                    if row["key_id"] == self.alice["key_id"])
        self.assertEqual(team["games_done"], 1)
        self.assertEqual(team["games_in_progress"], 2)
        self.assertEqual(team["clients"][0]["last_game"]["source"], "match")
        self.assertEqual(team["clients"][0]["last_game"]["metadata"],
                         {"hardware": {"threads": 16}})

    def test_request_only_cross_key_records_do_not_create_workers(self):
        self._fixture()
        self.state.heartbeat("bob-pc", 4, "engine-bob", "bob-host capacity=4")
        self.state.record_key_use(self.alice["key_id"], "bob-pc")
        self.state.record_key_use(self.bob["key_id"], "alice-pc")
        for hours in (0, 1, 24, 168, 720):
            teams = {row["name"]: row for row in self.state.leaderboard(hours)}
            for name, worker in (("window-alice", "alice-pc"), ("window-bob", "bob-pc")):
                self.assertEqual([w["client_id"] for w in teams[name]["clients"]], [worker])
                self.assertEqual(teams[name]["workers"], 1)
                self.assertEqual(teams[name]["requests"], 1)
        unit = self.state.assign_work("alice-pc", 1, key_id=self.bob["key_id"])[0]
        self.state.submit_result(unit["game_id"], "alice-pc", self.fake_row(unit))
        bob = next(row for row in self.state.leaderboard()
                   if row["key_id"] == self.bob["key_id"])
        self.assertEqual({w["client_id"] for w in bob["clients"]}, {"alice-pc", "bob-pc"})

    def test_epoch_window_is_scoped_and_expires_old_games(self):
        import admin_api

        self._fixture()
        other = self.state.create_epoch(self.small_config())["epoch_id"]
        row = self.state.conn.execute(
            "SELECT row_text FROM work_units WHERE epoch_id=? AND state='done' LIMIT 1",
            (self.epoch_id,)).fetchone()[0]
        self.state.conn.execute(
            """UPDATE work_units SET state='done',client_id='other-epoch-worker',
                   completed_at=?,row_text=? WHERE work_id=(
                   SELECT MIN(work_id) FROM work_units WHERE epoch_id=?)""",
            (time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), row, other))
        self.state.conn.commit()
        detail = admin_api.epoch_detail(self.state, self.epoch_id, 1)
        self.assertEqual(detail["completion"], {"games": 2, "rate_per_h": 2.0})
        self.assertEqual([row["client_id"] for row in detail["client_stats"]], ["bob-pc"])
        self.assertEqual(admin_api.epoch_detail(
            self.state, self.epoch_id)["completion"]["games"], 5)
        with patch("admin_api.time.time", return_value=time.time() + 7200):
            expired = admin_api.epoch_detail(self.state, self.epoch_id, 1)
        self.assertEqual(expired["completion"]["games"], 0)
        self.assertFalse(expired["client_stats"])


class TestLeaderboard(CoreFixture):
    """Per-key / per-worker contribution attribution (schema v5)."""

    def test_assign_stamps_key_and_done_attributes(self):
        self.state.create_epoch(self.small_config())
        key = self.state.create_api_key("donor-a")
        units = self.state.assign_work("alice-pc", 4, key_id=key["key_id"])
        self.assertEqual(len(units), 4)
        kids = {r[0] for r in self.state.conn.execute(
            "SELECT DISTINCT key_id FROM work_units WHERE state='assigned'")}
        self.assertEqual(kids, {key["key_id"]})
        self.state.record_key_use(key["key_id"], "alice-pc")
        for u in units[:2]:
            self.state.submit_result(u["game_id"], "alice-pc", self.fake_row(u))
        lb = self.state.leaderboard()
        self.assertEqual(len(lb), 1)
        row = lb[0]
        self.assertEqual(row["name"], "donor-a")
        self.assertFalse(row["revoked"])
        self.assertEqual(row["games_done"], 2)
        self.assertEqual(row["games_in_progress"], 2)
        self.assertEqual(row["workers"], 1)
        self.assertEqual(row["requests"], 1)
        w = row["clients"][0]
        self.assertEqual(w["client_id"], "alice-pc")
        self.assertEqual(w["games_done"], 2)
        self.assertEqual(w["games_in_progress"], 2)
        self.assertIsNotNone(w["first_seen"])
        self.assertIsNotNone(w["last_seen"])

    def test_lease_expiry_failure_attributed_to_key(self):
        self.state.create_epoch(self.small_config())
        key = self.state.create_api_key("flaky")
        self.state.assign_work("bob-pc", 4, key_id=key["key_id"])
        for _ in range(self.state.MAX_ATTEMPTS * (1 + MAX_GAME_RETRIES)):
            self.state.conn.execute("UPDATE work_units SET lease_until=1.0")
            self.state.conn.commit()
            self.state.release_expired_leases()
            self.state.assign_work("bob-pc", 4, key_id=key["key_id"])
        failed = self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE state='failed'").fetchone()[0]
        self.assertEqual(failed, 4)
        lb = self.state.leaderboard()
        self.assertEqual(lb[0]["games_failed"], 4)
        self.assertEqual(lb[0]["games_done"], 0)
        self.assertEqual(lb[0]["clients"][0]["games_failed"], 4)

    def test_global_token_work_not_attributed(self):
        self.state.create_epoch(self.small_config())
        units = self.state.assign_work("legacy", 4)   # no key -> key_id NULL
        for u in units:
            self.state.submit_result(u["game_id"], "legacy", self.fake_row(u))
        self.state.create_api_key("unused")
        lb = self.state.leaderboard()
        self.assertEqual(len(lb), 1)
        self.assertEqual(lb[0]["games_done"], 0)
        self.assertEqual(lb[0]["workers"], 0)
        self.assertEqual(lb[0]["games_in_progress"], 0)

    def test_ranks_by_contribution_and_nests_workers(self):
        self.state.create_epoch(self.small_config())
        k1 = self.state.create_api_key("alice-team")
        k2 = self.state.create_api_key("bob")
        u = self.state.assign_work("alice-pc", 4, key_id=k1["key_id"])
        for x in u:
            self.state.submit_result(x["game_id"], "alice-pc", self.fake_row(x))
        u2 = self.state.assign_work("alice-laptop", 1, key_id=k1["key_id"])
        self.state.submit_result(u2[0]["game_id"], "alice-laptop", self.fake_row(u2[0]))
        u3 = self.state.assign_work("bob-pc", 1, key_id=k2["key_id"])
        self.state.submit_result(u3[0]["game_id"], "bob-pc", self.fake_row(u3[0]))
        lb = self.state.leaderboard()
        self.assertEqual([r["name"] for r in lb], ["alice-team", "bob"])
        self.assertEqual(lb[0]["games_done"], 5)
        self.assertEqual(lb[0]["workers"], 2)
        # Workers nested under the key, ranked by their own contribution.
        self.assertEqual([c["client_id"] for c in lb[0]["clients"]],
                         ["alice-pc", "alice-laptop"])
        self.assertEqual(lb[0]["clients"][0]["games_done"], 4)
        self.assertEqual(lb[1]["games_done"], 1)

    def test_delete_removes_key_stats_and_leaderboard_entry(self):
        self.state.create_epoch(self.small_config())
        key = self.state.create_api_key("gone-forever")
        u = self.state.assign_work("pc", 1, key_id=key["key_id"])
        self.state.submit_result(u[0]["game_id"], "pc", self.fake_row(u[0]))
        self.state.record_key_use(key["key_id"], "pc")
        self.assertEqual(self.state.leaderboard()[0]["games_done"], 1)
        self.state.revoke_api_key(key["key_id"])
        self.state.delete_api_key(key["key_id"])
        # Key and its stats are gone; the leaderboard no longer shows it.
        self.assertEqual(self.state.list_api_keys(), [])
        rows = self.state.conn.execute(
            "SELECT COUNT(*) FROM key_client_stats WHERE key_id=?",
            (key["key_id"],)).fetchone()[0]
        self.assertEqual(rows, 0)
        self.assertEqual(self.state.leaderboard(), [])

    def test_revoked_keys_still_listed_with_flag(self):
        self.state.create_epoch(self.small_config())
        key = self.state.create_api_key("gone")
        u = self.state.assign_work("pc", 1, key_id=key["key_id"])
        self.state.submit_result(u[0]["game_id"], "pc", self.fake_row(u[0]))
        self.state.revoke_api_key(key["key_id"])
        lb = self.state.leaderboard()
        self.assertEqual(len(lb), 1)
        self.assertTrue(lb[0]["revoked"])
        self.assertEqual(lb[0]["games_done"], 1)


@unittest.skipUnless(shutil.which("node"), "Node.js is required for panel rendering tests")
class TestOverviewCharts(unittest.TestCase):
    def test_create_and_extend_match_panel(self):
        html = (Path(__file__).parent / "admin.html").read_text()
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync(0, "utf8");
const headSource = html.slice(html.indexOf("function matchHeadHtml("), html.indexOf("function matchResult("));
const createSource = html.slice(html.indexOf("async function submitMatch("), html.indexOf("async function openMatch("));
const controls = {
  "match-add-count": {value: "900", max: "900"}, "match-add-button": {disabled: false},
  "match-add-error": {textContent: ""}, "nmerr": {textContent: ""},
};
const posts = [];
const context = vm.createContext({
  $: id => controls[id],
  esc: x => String(x), deckTotal: () => 40, deckListText: () => "",
  VIEW: {kind: "match", id: 5}, loadMatch: async () => {},
  postJSON: async (path, body) => { posts.push({path, ...body}); return {}; },
  NM: {games: 1000, a: {mode: "saved", deckId: 1}, b: {mode: "saved", deckId: 2}},
  newMatchState: () => ({}), loadMatches: async () => {},
});
vm.runInContext(headSource + createSource, context);
context.m = {match_id: 5, kind: "user", status: "complete", done: 100, failed: 0,
             total: 100, max_extended_games: 1000, agent: "x", deck_a_name: "A", deck_b_name: "B"};
let result = vm.runInContext("matchHeadHtml(m)", context);
assert.match(result, /max="900"/);
assert.match(result, /up to 900 more \(1000 total\)/);
context.m.status = "queued";
assert.doesNotMatch(vm.runInContext("matchHeadHtml(m)", context), /match-add-button/);
context.m.status = "complete"; context.m.total = 1000;
assert.doesNotMatch(vm.runInContext("matchHeadHtml(m)", context), /match-add-button/);
(async () => {
  await vm.runInContext("extendMatchUI(5)", context);
  assert.equal(posts[0].path, "/api/matches/5/extend");
  assert.equal(posts[0].games, 900);
  controls["match-add-count"].value = "901";
  await vm.runInContext("extendMatchUI(5)", context);
  assert.equal(posts.length, 1);
  assert.match(controls["match-add-error"].textContent, /1 to 900/);
  await vm.runInContext("submitMatch()", context);
  assert.equal(posts[1].path, "/api/matches");
  assert.equal(posts[1].games, 1000);
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
        result = subprocess.run(
            ["node", "-e", script], input=html, text=True, capture_output=True,
            timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_match_analysis_and_replay_facts(self):
        html = (Path(__file__).parent / "admin.html").read_text()
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync(0, "utf8");
const source = html.slice(html.indexOf("function matchResult("), html.indexOf("function matchGamesHtml("));
const target = {innerHTML: ""};
const context = vm.createContext({
  esc: x => String(x).replace(/&/g, "&amp;").replace(/</g, "&lt;"),
  $: id => id === "matchreplays" ? target : null,
  NAV_GEN: 1,
  apiText: async path => {
    if (path.includes("g1")) return context.stream;
    throw new Error("not available");
  },
});
vm.runInContext(source, context);
const row = (i, seat, turns, life0, life1, more = {}) => ({
  game_id: "g" + i, game_index: i, state: "done",
  result: {winnerSeat: seat, winnerBot: seat === "" ? "" : "winner", completed: "true",
           exception: "", drawReason: "", turns: String(turns), actions: "100",
           durationMs: "2000", seat0Life: String(life0), seat1Life: String(life1), ...more}
});
const games = [row(0, "0", 8, 10, 0), row(1, "1", 24, 0, 2),
               row(2, "1", 14, 0, 7), row(3, "", 30, 5, 6, {completed: "false", drawReason: "maxTurns"}),
               row(4, "", 10, 20, 20, {completed: "false", drawReason: "timeout(60s)"}),
               {game_id: "g5", game_index: 5, state: "failed", result: null}];
context.m = {deck_a_name: "A<", deck_b_name: "B", deck_a: {cards: {Bolt: 4, Shared: 1}},
             deck_b: {cards: {Bolt: 2, Other: 3, Shared: 1}}, games};
context.MATCH_DETAIL = context.m;
const result = vm.runInContext("matchMetricsHtml(m)", context);
assert.match(result, /4 usable games · 2 excluded/);
assert.match(result, /2–1–1/);
assert.match(result, /66\.7%/);
assert.match(result, /1–1–0/);
assert.match(result, /1–0–1/);
assert.match(result, /mean 19\.0 turns · median 19\.0 · range 8–30/);
assert.match(result, /maxTurns 1/);
assert.match(result, /Decklist differences \(2 cards\)/);
assert.match(result, /A&lt;/);
assert.equal(vm.runInContext("matchResult(m.games[4])", context), null);
assert.equal(vm.runInContext("matchResult(m.games[5])", context), null);
context.stream = [
  {type: "meta"}, {type: "setup", events: [{type: "ZoneChangeEvent", entityId: "c1", entityName: "Bolt"}]},
  {type: "action", seat: 1, action: {type: "CastSpell", cardId: "c1"},
   events: [{type: "DamageDealtEvent", targetId: "e0", sourceName: "Bolt", amount: 3}]},
  {type: "action", seat: 1, action: {type: "CastSpell", cardId: "c1"}, events: []},
  {type: "end", completed: true, winnerSeat: 1}
].map(JSON.stringify).join("\n");
const facts = vm.runInContext("matchReplayFacts(stream, m.games[1])", context);
assert.equal(facts.casts[0].size, 1);
assert.equal(facts.damage[1].Bolt, 3);
assert.equal(vm.runInContext('matchReplayFacts("{", m.games[1])', context), null);
assert.equal(vm.runInContext('matchReplayFacts("{\\"type\\":\\"meta\\"}", m.games[1])', context), null);
assert.equal(vm.runInContext("matchReplayFacts(stream, m.games[0])", context), null);
(async () => {
  await vm.runInContext("analyzeMatchReplays()", context);
  assert.match(target.innerHTML, /1\/4 usable games have readable, complete replays/);
  assert.match(target.innerHTML, /Bolt: 1 games \(1–0–0\)/);
  assert.match(target.innerHTML, /Bolt: 3/);
})().catch(err => { console.error(err); process.exitCode = 1; });
"""
        result = subprocess.run(
            ["node", "-e", script], input=html, text=True, capture_output=True,
            timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_activity_progress_rendering(self):
        html = (Path(__file__).parent / "admin.html").read_text()
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync(0, "utf8");
const source = html.slice(html.indexOf("function activityProgressHtml("), html.indexOf("function renderFeed("));
const context = vm.createContext({esc: x => String(x).replace(/&/g, "&amp;").replace(/</g, "&lt;")});
vm.runInContext(source, context);
context.feed = {
  progress: [{epoch_id: 1, name: "one<script>", generation: 0, paused: true, done: 5, assigned: 1, total: 10},
             {epoch_id: 2, name: "", generation: -1, done: 0, assigned: 0, total: 0}],
  match_progress: [{match_id: 3, kind: "user", deck_a_name: "A<", deck_b_name: "B", done: 2, assigned: 1, failed: 1, total: 8},
                   {match_id: 4, kind: "holdout", deck_a_name: "C", deck_b_name: "D", done: 0, assigned: 0, total: 2}],
  tournament_progress: [{tournament_id: 5, epoch_id: 1, size: 8, done: 2, assigned: 2, failed: 0, total: 14}],
};
const result = vm.runInContext("activityProgressHtml(feed)", context);
assert.match(result, /one&lt;script>/);
assert.match(result, /gen 0 · paused/);
assert.match(result, /preparing/);
assert.match(result, /5\/10 queued games done · 1 running/);
assert.match(result, /width:60\.0%/);
assert.match(result, /openMatch\(3\).*deck vs deck #3: A&lt; vs B/);
assert.match(result, /2\/8 games done · 1 running · 1 failed/);
assert.match(result, /holdout #4/);
assert.match(result, /openTournament\(5\).*tournament #5/);
assert.equal(vm.runInContext("activityProgressHtml({})", context), "");
"""
        result = subprocess.run(
            ["node", "-e", script], input=html, text=True, capture_output=True,
            timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_generation_deck_progress_rendering(self):
        html = (Path(__file__).parent / "admin.html").read_text()
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync(0, "utf8");
const source = html.slice(html.indexOf("function deckProgressHtml("), html.indexOf("let _archData"));
const detail = {textContent: ""};
const context = vm.createContext({
  esc: x => String(x).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/"/g, "&quot;"),
  $: () => detail,
});
vm.runInContext(source, context);
const deck = {cand_id: 4, name: "deck<1", done: 3, assigned: 1, pending: 2,
              failed: 0, queued: 6, estimated_games: 10, matchups: 2, settled: 1, attention: 0};
context.progress = {generation: 0, racing: true, sample_matchups: 3,
                    average_games: 5, decks: [deck]};
let result = vm.runInContext("deckProgressHtml(progress)", context);
assert.match(result, /3 \/ ~10 estimated games/);
assert.match(result, /1\/2 matchups settled/);
assert.match(result, /deck&lt;1/);
assert.match(result, /openCandidate\(4\)/);
assert.match(result, /class="deck-progress-tile"/);
assert.match(result, /~30%/);
assert.match(result, /1 in flight · 2 queued · 0 failed/);
assert.match(result, /aria-label="deck&lt;1/);
assert.match(result, /width:30\.00%/);
context.progress.decks.push({...deck, cand_id: 5, name: "deck2", matchups: 5, settled: 3, attention: 1});
result = vm.runInContext("deckProgressHtml(progress)", context);
assert.match(result, /4\/7 matchups settled \(57%\) · 1 need attention/);
context.progress.decks.pop();
vm.runInContext(`deckProgressInspect({dataset: {detail: "focused deck"}})`, context);
assert.equal(detail.textContent, "focused deck");
vm.runInContext("deckProgressInspect(null)", context);
assert.match(detail.textContent, /Hover or focus/);
context.progress.sample_matchups = 0;
deck.estimated_games = null;
deck.attention = 1;
result = vm.runInContext("deckProgressHtml(progress)", context);
assert.match(result, /3 \/ 6 queued games/);
assert.match(result, /estimate will appear after a matchup settles/);
assert.match(result, /1 need attention/);
assert.match(result, />50%/);
deck.done = 0; deck.assigned = 0; deck.pending = 0; deck.queued = 0;
deck.matchups = 0; deck.settled = 0; context.progress.racing = false;
result = vm.runInContext("deckProgressHtml(progress)", context);
assert.match(result, /deck-progress-percent">—/);
assert.doesNotMatch(result, /matchups settled/);
"""
        result = subprocess.run(
            ["node", "-e", script], input=html, text=True, capture_output=True,
            timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_average_lines_preserve_samples_and_tooltips(self):
        html = (Path(__file__).parent / "admin.html").read_text()
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync(0, "utf8");
const source = html.slice(html.indexOf("function chartAveragePoints("),
                          html.indexOf("// W/L/D stacked bar"));

function canvas(height) {
  const ctx = {
    path: [], strokes: [], fills: [], dots: [],
    clearRect() { this.strokes = []; this.fills = []; this.dots = []; },
    beginPath() { this.path = []; },
    moveTo(x, y) { this.path.push(["M", x, y]); },
    lineTo(x, y) { this.path.push(["L", x, y]); },
    quadraticCurveTo(...args) { this.path.push(["Q", ...args]); },
    closePath() { this.path.push(["Z"]); },
    stroke() { this.strokes.push({style: this.strokeStyle, path: this.path.slice()}); },
    fill() { this.fills.push(this.path.slice()); },
    arc(x, y, radius) { this.dots.push({x, y, radius}); },
    setLineDash() {}, fillText() {},
    measureText(text) { return {width: text.length * 6}; },
    createLinearGradient() { return {addColorStop() {}}; },
  };
  return {width: 600, height, getContext: () => ctx, ctx};
}

const canvases = {cvThroughput: canvas(300), cvWinrate: canvas(180)};
const context = vm.createContext({
  $: id => canvases[id], CHART_GEO: {},
  attachChartHover() {}, stopChartAnim() {},
  animateChart(id, duration, frame) { frame(0.5); frame(1); },
  chartEmpty(cv) { cv.ctx.clearRect(); },
});
vm.runInContext(source, context);

const samples = [0, 0, 0, 70, 0, 0, 0, 0, 0];
const points = samples.map((y, x) => ({x, y, tip: `sample ${x}`}));
context.points = points;
const original = JSON.stringify(points);
const average = vm.runInContext("chartAveragePoints(points)", context);
assert.equal(average[0].y, 17.5);
assert.equal(average[3].y, 10);
assert.equal(average[7].y, 0);
assert.equal(JSON.stringify(points), original);
assert.equal(vm.runInContext("chartAveragePoints([]).length", context), 0);
assert.equal(vm.runInContext("chartAveragePoints([{x: 1, y: 7}])[0].y", context), 7);
assert.ok(vm.runInContext(
  "chartAveragePoints([{x: 0, y: 0}, {x: 1, y: 100}]).every(p => p.y === 50)", context));

const throughput = {
  hours: 1, bucket_sec: 60,
  throughput: samples.map((n, i) => ({n, t: 1700000000000 + i * 60000})),
};
const winrate = samples.map(n => ({wr: n ? 100 : 0, n: 10}));
const games = samples.map((n, i) => ({
  source: "epoch", candidate_won: n > 0,
  completed_at: new Date(1700000000000 + i * 60000).toISOString(),
})).reverse();

for (const [id, draw, data, color] of [
  ["cvThroughput", "drawThroughput", throughput, "#3fb950"],
  ["cvWinrate", "drawWinrate", winrate, "#58a6ff"],
  ["cvThroughput", "drawThroughput", games, "#3fb950"],
  ["cvWinrate", "drawWinrate", games, "#58a6ff"],
]) {
  context.data = data;
  const input = JSON.stringify(data);
  vm.runInContext(`${draw}(data, false)`, context);
  const cv = canvases[id], geo = context.CHART_GEO[id];
  const trend = cv.ctx.strokes.find(stroke => stroke.style === color);
  assert.ok(trend.path.some(step => step[0] === "Q"));
  const expected = vm.runInContext(`chartAveragePoints(CHART_GEO.${id}.pts)`, context);
  assert.equal(trend.path[0][1], expected[0].x);
  assert.ok(Math.abs(trend.path[0][2] - expected[0].y) < 1e-9);
  assert.ok(cv.ctx.fills.some(path => path.some(step => step[0] === "Q")));
  assert.equal(cv.ctx.dots.length, geo.pts.length);

  for (let i = 0; i < geo.pts.length; i++) {
    assert.equal(cv.ctx.dots[i].x, geo.pts[i].x);
    assert.equal(cv.ctx.dots[i].y, geo.pts[i].y);
  }

  assert.equal(JSON.stringify(data), input);
  geo.redraw(3);
  assert.ok(cv.ctx.dots.some(dot =>
    dot.x === geo.pts[3].x && dot.y === geo.pts[3].y && dot.radius === 4.5));
  vm.runInContext(`${draw}(data, true)`, context);
  assert.equal(cv.ctx.dots.length, geo.pts.length);
}

context.data = throughput;
vm.runInContext("drawThroughput(data, false)", context);
assert.match(context.CHART_GEO.cvThroughput.pts[3].tip, /70 games/);
context.data = winrate;
vm.runInContext("drawWinrate(data, false)", context);
assert.match(context.CHART_GEO.cvWinrate.pts[3].tip, /100%/);
const blue = canvases.cvWinrate.ctx.strokes.find(stroke => stroke.style === "#58a6ff");
for (const step of blue.path) {
  for (let i = 2; i < step.length; i += 2) assert.ok(step[i] >= 8 && step[i] <= 172);
}

for (const draw of ["drawThroughput", "drawWinrate"]) {
  vm.runInContext(`${draw}([], false)`, context);
}
assert.equal(context.CHART_GEO.cvThroughput.pts.length, 0);
assert.equal(context.CHART_GEO.cvWinrate.pts.length, 0);

for (const [id, draw, data, color] of [
  ["cvThroughput", "drawThroughput", {throughput: [
    {n: 0, t: 1700000000000}, {n: 0, t: 1700000060000},
  ]}, "#3fb950"],
  ["cvWinrate", "drawWinrate", [{wr: 0, n: 1}, {wr: 100, n: 2}], "#58a6ff"],
]) {
  context.data = data;
  vm.runInContext(`${draw}(data, false)`, context);
  const cv = canvases[id];
  const line = cv.ctx.strokes.find(stroke => stroke.style === color).path;
  assert.equal(cv.ctx.dots.length, 2);
  assert.equal(line[0][2], line[line.length - 1][2]);
  assert.ok(Number.isFinite(line[0][2]));
}
"""
        result = subprocess.run(
            ["node", "-e", script], input=html, text=True, capture_output=True,
            timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class TestPoolPanel(unittest.TestCase):
    def test_pool_views_show_perspective_and_watchable_games(self):
        html = (Path(__file__).parent / "admin.html").read_text()
        script = r"""
const assert = require("node:assert/strict");
const vm = require("node:vm");
const html = require("node:fs").readFileSync(0, "utf8");
const helpers = "function poolSummaryHtml" + html.split("function poolSummaryHtml")[1]
  .split("async function openCandidateFull")[0];
const drawer = "function renderDeckDrawer" + html.split("function renderDeckDrawer")[1]
  .split("const _deckDrawerErr")[0];
const elements = {drawer: {innerHTML: "", classList: {add() {}}}};
const ctx = vm.createContext({
  $: id => elements[id], DECK_DL: null, HIST_DL: null,
  esc: v => String(v ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;").replaceAll('"', "&quot;"),
  deckDownloadRow: () => "", histExportRow: () => "", deckRow: c => c.card, queueCardImages: () => {},
  fmtMs: v => String(v),
});
vm.runInContext(helpers + "\n" + drawer, ctx);
const data = {deck: {name: "Pool", epoch_id: 7, ref: "ref0", cards: [
  {card: "Forest", count: 60, is_land: 1}]},
  summary: {games: 3, wins: 1, losses: 1, draws: 1, unknown: 0,
    seats: [{wins: 1, losses: 0}, {wins: 0, losses: 1}],
    turns: [0, 2, 0, 0, 0], illegal: 0, salvaged: 0, draw_reasons: []},
  opponents: [{cand_id: 4, name: "g0_c0", generation: 0,
    wins: 1, losses: 1, draws: 1, unknown: 0}], opponent_count: 1,
  games: [{opp_name: "g0_c0", generation: 0, seed: 1, seat: 1, outcome: "loss",
    turns: 20, duration_ms: 1000, unit_game_id: "e7-g0-test", has_stream: true},
    {opp_name: "g0_c0", generation: 0, seed: 2, seat: 0, outcome: "win",
     unit_game_id: "e7-g0-no-stream", has_stream: false}]};
ctx.renderDeckDrawer(data.deck, data);
assert.match(elements.drawer.innerHTML, /3 games against candidates/);
assert.match(elements.drawer.innerHTML, /50\.0% win rate/);
assert.match(elements.drawer.innerHTML, /openPoolFull\(7, &quot;ref0&quot;\)/);
assert.match(elements.drawer.innerHTML, /data-game="e7-g0-test"/);
assert.doesNotMatch(elements.drawer.innerHTML, /data-game="e7-g0-no-stream"/);
assert.match(ctx.poolGameShapeHtml(data.summary), /seat 0/);
const history = {
  summary: {...data.summary, history_scope: true, epoch_count: 2},
  opponent_count: 2,
  opponents: [
    {...data.opponents[0], epoch_id: 7},
    {cand_id: null, pool_ref: "ref1", name: "Other <pool>", epoch_id: 8,
     generation: 1, wins: 1, losses: 0, draws: 0, unknown: 0},
  ],
};
assert.match(ctx.poolSummaryHtml(history.summary, 7), /2 epochs with matching games · 3 games/);
const opponents = ctx.poolOpponentsHtml(history);
assert.match(opponents, /All matchups · 2 opponents/);
assert.match(opponents, /openPoolDeck\(8, &quot;ref1&quot;\)/);
assert.match(opponents, /Other &lt;pool&gt;/);
assert.match(ctx.poolEpochsHtml([{epoch_id: 8, name: "<epoch>", games: 1,
  wins: 1, losses: 0, draws: 0, unknown: 0}]), /#8 &lt;epoch&gt;/);
assert.match(ctx.poolGamesHtml([{...data.games[0], epoch_id: 8}]), /<th>epoch<\/th>/);
"""
        result = subprocess.run(
            ["node", "-e", script], input=html, text=True, capture_output=True,
            timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class TestLeaderboardPanel(unittest.TestCase):
    def test_window_selection_persistence_and_worker_metadata(self):
        html = (Path(__file__).parent / "admin.html").read_text()
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync(0, "utf8");
const leaderboard = html.split("// ---------- leaderboard ----------")[1]
                        .split("// ---------- epoch detail ----------")[0];
const epoch = html.split("async function openEpoch(id, keepDrawer) {")[1]
                  .split("// Live breeding and evaluation controls.")[0];
const age = html.match(/function ageIso\(iso\) \{[\s\S]*?\n\}/)[0];
const storage = new Map([["mtgLeaderboardWindow", "24"], ["mtgEpochWindow", "720"]]);
const calls = [];
const main = {innerHTML: ""};
const worker = {
  client_id: "worker", first_seen: "2026-12-31T00:00:00Z",
  last_seen: new Date().toISOString(), games_done: 8, rate_per_h: 8,
  requests: 12, games_failed: 0, registration: {info: "host capacity=13"},
  last_game: {metadata: {custom: "<custom-value>", wall_ms: 1234}},
};
const fixture = [{
  key_id: 1, name: "team", clients: [worker], games_done: 8, rate_per_h: 8,
  requests: 12, last_seen: worker.last_seen,
}];
const payload = {
  epoch_id: 7, run_id: 7, name: "epoch", status: "complete", config: {},
  seed_decks: [], pool: [], generations: [], completion: {games: 8, rate_per_h: 1.3},
  client_stats: [{client_id: "worker", games: 8, rate_per_h: 1.3}],
};
const context = vm.createContext({
  localStorage: {getItem: k => storage.get(k), setItem: (k, v) => storage.set(k, v)},
  $: () => main, fixture, NAV_GEN: 0, VIEW: {kind: "leaderboard"},
  EPOCH_CACHE_ID: null, EPOCH_CACHE_JSON: null, USAGE_HTML: {}, _arch3dOn: false,
  api: async url => { calls.push(url); return url.includes("leaderboard")
                     ? {leaderboard: fixture} : payload; },
  esc: v => String(v ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;")
                           .replace(/>/g, "&gt;").replace(/"/g, "&quot;"),
  relSec: String, fmtMs: String, renderSidebar: () => {}, syncHash: () => {},
  breedControlsHtml: () => "", trajectorySvg: () => "", championChipsHtml: () => "",
  deckProgressHtml: () => "", topDecksHtml: () => "", patchUsageCard: () => {}, detailsKey: () => "",
  epochState: e => e.status,
  fileListHtml: () => "", inFlightHtml: () => "", failedHtml: () => "", IS_ADMIN: false,
  document: {querySelectorAll: () => []}, window: {scrollY: 0, scrollTo: () => {}},
});
vm.runInContext(age + leaderboard + "\nasync function openEpoch(id, keepDrawer) {" + epoch, context);
(async () => {
  vm.runInContext("LB = fixture; LB_EXPANDED.add(1); renderLeaderboard();", context);
  assert.match(main.innerHTML, /value="24" selected/);
  assert.match(main.innerHTML, /host capacity=13/);
  assert.match(main.innerHTML, /&lt;custom-value&gt;/);
  assert.ok(!main.innerHTML.includes("<custom-value>"));
  for (const label of ["Last hour", "Last 24h", "Last 7 days", "Last 30 days", "All time"])
    assert.ok(main.innerHTML.includes(label));
  await vm.runInContext("setLeaderboardWindow('1')", context);
  assert.equal(calls.at(-1), "/admin/api/leaderboard?hours=1");
  assert.equal(storage.get("mtgLeaderboardWindow"), "1");
  assert.match(main.innerHTML, /value="1" selected/);
  vm.runInContext("setWorkerMetadataOpen('1:worker', true); renderLeaderboard();", context);
  assert.match(main.innerHTML, /data-worker="1:worker" open/);
  await vm.runInContext("VIEW = {kind: 'epoch', id: 7}; setEpochWindow(7, '168')", context);
  assert.equal(calls.at(-1), "/admin/api/epoch/7?hours=168");
  assert.equal(storage.get("mtgEpochWindow"), "168");
  assert.match(main.innerHTML, /value="168" selected/);
  assert.match(main.innerHTML, /completion rate 1.3\/h/);
  assert.match(main.innerHTML, /Worker stats \(this epoch\)/);
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        result = subprocess.run(
            ["node", "-e", script], input=html, text=True, capture_output=True,
            timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_stale_worker_filter_and_toggle(self):
        html = (Path(__file__).parent / "admin.html").read_text()
        script = r"""
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const html = fs.readFileSync(0, "utf8");
const source = html.split("// ---------- leaderboard ----------")[1]
                   .split("// ---------- epoch detail ----------")[0];
const ageSource = html.match(/function ageIso\(iso\) \{[\s\S]*?\n\}/)[0];
const now = Date.parse("2026-12-31T16:00:00Z");
const main = {innerHTML: ""};
const workers = [
  ["recent-worker", new Date(now - 1000).toISOString()],
  ["boundary-worker", new Date(now - 1800000).toISOString()],
  ["old-worker", new Date(now - 1801000).toISOString()],
  ["unseen-worker", null],
  ["invalid-worker", "invalid"],
].map(([client_id, last_seen]) => ({
  client_id, last_seen, first_seen: null, games_done: 10,
  games_failed: 0, games_in_progress: 0, requests: 1,
  registration: {last_heartbeat: new Date(now).toISOString()},
}));
const fixture = [{
  key_id: 1, name: "team", workers: workers.length, clients: workers,
  games_done: 999, games_failed: 7, games_in_progress: 3,
  requests: 101, last_seen: workers[0].last_seen,
}];
const original = JSON.stringify(fixture);
const context = vm.createContext({
  Date: class extends Date { static now() { return now; } },
  esc: String, relSec: String, $: () => main, fixture,
});
vm.runInContext(ageSource + "\n" + source, context);
vm.runInContext("LB = fixture; LB_EXPANDED.add(1); renderLeaderboard();", context);
const workerCount = () => {
  const row = main.innerHTML.match(/<tr class="clickable"[^>]*>([\s\S]*?)<\/tr>/)[1];
  return [...row.matchAll(/<td[^>]*>([\s\S]*?)<\/td>/g)][6][1].trim();
};
assert.match(main.innerHTML, /recent-worker/);
for (const name of ["boundary-worker", "old-worker", "unseen-worker", "invalid-worker"])
  assert.ok(!main.innerHTML.includes(name), name + " should be hidden");
assert.equal(workerCount(), "1");
assert.match(main.innerHTML, /type="checkbox"\s+checked/);
assert.match(main.innerHTML, /999/);
assert.equal(JSON.stringify(fixture), original);
vm.runInContext("setLeaderboardHideStale(false); renderLeaderboard();", context);
for (const worker of workers) assert.ok(main.innerHTML.includes(worker.client_id));
assert.equal(workerCount(), "5");
assert.doesNotMatch(main.innerHTML, /type="checkbox"\s+checked/);
vm.runInContext("setLeaderboardHideStale(true); LB[0].clients = LB[0].clients.slice(1); renderLeaderboard();", context);
assert.equal(workerCount(), "0");
assert.match(main.innerHTML, /No recent worker activity; stale workers are hidden/);
assert.match(main.innerHTML, /999/);
"""
        result = subprocess.run(
            ["node", "-e", script], input=html, text=True, capture_output=True,
            timeout=15, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


class TestAdminCache(CoreFixture):
    """The admin read caches must be transparent: a cached value has to equal
    a fresh computation, and a candidate-count change (a generation still
    being inserted) has to force the pairsim to recompute instead of serving
    the stale entry. These drive the real create_epoch/drain_epoch path so the
    underlying data is genuine, and each test gets a fresh state (and therefore
    a fresh cache) from CoreFixture.setUp."""

    def _drained_gen_ids(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        drain_epoch(self.state)
        run_id = self.state.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
        return [r[0] for r in self.state.conn.execute(
            "SELECT gen_id FROM generations WHERE run_id=? ORDER BY idx", (run_id,))]

    def test_pairsim_cache_hit_matches_fresh_computation(self):
        import admin_api
        gen_ids = self._drained_gen_ids()
        self.assertTrue(gen_ids)
        first = admin_api._gen_pairsim(self.state, gen_ids)
        self.assertTrue(all(v is not None for v in first.values()))
        # A second call is served from the cache and must match exactly.
        self.assertEqual(admin_api._gen_pairsim(self.state, gen_ids), first)
        for gid in gen_ids:
            self.assertIn(gid, self.state._admin_cache["pairsim"])

    def test_pairsim_count_guard_recomputes_when_generation_grows(self):
        import admin_api
        gen_ids = self._drained_gen_ids()
        fresh = admin_api._gen_pairsim(self.state, gen_ids)
        cache = self.state._admin_cache["pairsim"]
        # Simulate a generation that gained candidates after the value was
        # cached: poison the recorded count so the guard rejects the entry.
        cache[gen_ids[0]] = (fresh[0], -1)
        self.assertEqual(admin_api._gen_pairsim(self.state, gen_ids), fresh)
        real = self.state.conn.execute(
            "SELECT COUNT(*) FROM candidates WHERE gen_id=?",
            (gen_ids[0],)).fetchone()[0]
        self.assertEqual(cache[gen_ids[0]][1], real)

    def test_workstats_cache_hit_then_expiry(self):
        import admin_api
        self._drained_gen_ids()
        ws1 = admin_api._client_work_stats(self.state)
        self.assertTrue(ws1, "expected at least one client with done games")
        # A second call is served from the cache (the identical object).
        self.assertIs(admin_api._client_work_stats(self.state), ws1)
        # Expire the entry; the next call rebuilds — with no new completions
        # the incremental scan finds nothing and the values are identical.
        store = self.state._admin_cache["workstats"]
        for entry in store.values():
            entry["expires"] = 0.0
        ws2 = admin_api._client_work_stats(self.state)
        self.assertEqual(ws2, ws1)
        self.assertIsNot(ws2, ws1)

    def test_workstats_incremental_merge(self):
        """A rebuild after new games scans only the new completions and merges
        them into the cached aggregates — no double counting, nothing missed.
        The covering indexes the rebuilds rely on exist."""
        import admin_api
        idx = {r[1] for r in self.state.conn.execute(
            "PRAGMA index_list(work_units)")}
        self.assertIn("idx_wu_epoch_state", idx)
        self.assertIn("idx_wu_epoch_done", idx)

        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        drain_epoch(self.state, client="w1")
        ws1 = admin_api._client_work_stats(self.state)
        g1 = ws1["w1"]["games"]
        self.assertGreater(g1, 0)

        # A second epoch's worth of games under a different client.
        self.state.create_epoch(self.small_config())["epoch_id"]
        drain_epoch(self.state, client="w2")
        store = self.state._admin_cache["workstats"]
        for entry in store.values():
            entry["expires"] = 0.0
        ws2 = admin_api._client_work_stats(self.state)
        self.assertEqual(ws2["w1"]["games"], g1)  # kept, not doubled
        w2_done = self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE client_id='w2' "
            "AND state='done'").fetchone()[0]
        self.assertEqual(ws2["w2"]["games"], w2_done)

        # Another expiry with no new games changes nothing.
        for entry in store.values():
            entry["expires"] = 0.0
        ws3 = admin_api._client_work_stats(self.state)
        self.assertEqual(ws3, ws2)

        # The epoch-scoped variant counts only that epoch's done units.
        scoped = admin_api._client_work_stats(self.state, " AND epoch_id=?",
                                              (epoch_id,))
        total = sum(v["games"] for v in scoped.values())
        all_done = self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE state='done' "
            "AND epoch_id=?", (epoch_id,)).fetchone()[0]
        self.assertEqual(total, all_done)
        self.assertLess(total, g1 + w2_done)  # scoped, not global


if __name__ == "__main__":
    unittest.main(verbosity=2)