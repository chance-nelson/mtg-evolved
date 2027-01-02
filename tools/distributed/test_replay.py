"""Replay input persistence, result idempotence, and non-final worker interruptions."""

import json
import sqlite3
import time
import unittest
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

from c2_core import C2Error, scheduled_effort
from c2_server import build_server
from client import GameClient, PoolRunner, attach_streams, game_spec
from replay_contract import VERSION, canonical_hash
from test_distributed import CoreFixture, _ServerFixture, fake_row


class TestReplay(CoreFixture):
    def unit(self):
        self.state.create_epoch(self.small_config(effort=16))
        return self.state.assign_work("replay-worker", 1, replay_version=VERSION)[0]

    def proof(self, unit):
        spec = {
            "effortVersion": VERSION, "effort": unit["effort"], "seed": unit["seed"],
            "agent": unit["agent"], "profile": "v0", "budgetPolicy": "seed-effort-v1(16)",
            "evalWeightsId": "v0", "evalWeightsHash": "a" * 64,
            "engineFingerprint": "b" * 64, "registryFingerprint": "c" * 64,
            "setup": "1v1", "maxTurns": unit["max_turns"], "maxActions": 20_000,
            "skipMulligans": True,
            "seat0": {"name": unit["deck_a"]["name"],
                      "mainboard": unit["deck_a"]["cards"], "sideboard": {}},
            "seat1": {"name": unit["deck_b"]["name"],
                      "mainboard": unit["deck_b"]["cards"], "sideboard": {}},
        }
        fields = self.fake_row(unit).split(",")
        fields[16] = "d" * 64
        return ",".join(fields), {
            "replaySpec": spec, "replaySpecHash": canonical_hash(spec),
            "finalStateHash": "e" * 64, "actionStreamHash": fields[16],
        }

    def test_settings_are_stamped_once_and_old_workers_cannot_lease_replays(self):
        self.state.create_epoch(self.small_config(effort=16))
        self.assertEqual(self.state.assign_work("old-worker", 8), [])
        unit = self.state.assign_work("replay-worker", 1, replay_version=VERSION)[0]
        before = game_spec(unit)
        self.assertEqual(before["effort"], 16)
        self.assertEqual(before["effortVersion"], VERSION)
        self.state.conn.close()
        self.state = self.make_state()
        self.state.release_expired_leases(now=time.time() + 1000)
        again = self.state.assign_work("replay-worker", 1, replay_version=VERSION)[0]
        self.assertEqual(game_spec(again), before)

    def test_effort_switch_starts_at_the_next_generation(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        copy_unit = (
            "INSERT INTO work_units(game_id, epoch_id, generation, candidate, opp_name, seed,"
            " deck_a_json, deck_b_json, agent, max_turns, timeout_sec, stage, created_at)"
            " SELECT ?, epoch_id, ?, candidate, opp_name, seed, deck_a_json, deck_b_json,"
            " agent, max_turns, timeout_sec, stage, created_at FROM work_units LIMIT 1")

        def stamped(game_id, generation):
            self.state.conn.execute(copy_unit, (game_id, generation))
            return self.state.conn.execute(
                "SELECT effort FROM work_units WHERE game_id=?", (game_id,)).fetchone()[0]

        for bad in (None, 15, 1025, True, "32"):
            with self.assertRaises(C2Error):
                self.state.set_epoch_effort(epoch_id, bad)

        self.assertEqual(self.state.set_epoch_effort(epoch_id, 16)["from_generation"], 1)
        self.assertIsNone(stamped("current", 0))
        self.assertEqual(stamped("next", 1), 16)

        # Generation 1 is queued, so a later change waits for generation 2.
        changed = self.state.set_epoch_effort(epoch_id, 32)
        self.assertEqual(changed["effort_schedule"], {"1": 16, "2": 32})
        self.assertEqual(stamped("same-generation", 1), 16)
        self.assertEqual(stamped("later", 5), 32)

    def test_effort_value_may_differ_between_generations_but_build_may_not_within_one(self):
        first = self.unit()
        self.state.conn.execute(
            "UPDATE work_units SET generation=1, effort=32 WHERE state='pending'")
        self.state.conn.execute(
            "UPDATE epochs SET current_generation=0 WHERE epoch_id=?", (first["epoch_id"],))

        def submit(unit, fingerprint):
            row, metadata = self.proof(unit)
            metadata["replaySpec"].update(
                budgetPolicy=f"seed-effort-v1(effort={unit['effort']}, base=x)",
                engineFingerprint=fingerprint * 64)
            metadata["replaySpecHash"] = canonical_hash(metadata["replaySpec"])
            with patch.object(self.state, "_ingest_game"), \
                    patch.object(self.state, "check_generations"):
                return self.state.submit_result(unit["game_id"], "replay-worker", row, metadata)

        self.assertTrue(submit(first, "b")["accepted"])
        second = self.state.assign_work("replay-worker", 1, replay_version=VERSION)[0]
        self.assertEqual(second["effort"], 32)
        self.assertTrue(submit(second, "f")["accepted"])
        third = self.state.assign_work("replay-worker", 1, replay_version=VERSION)[0]
        with self.assertRaisesRegex(C2Error, "provenance differs"):
            submit(third, "b")

    def test_effort_games_start_with_the_longest_limit_and_holdouts_follow_the_schedule(self):
        self.assertEqual(self.unit()["timeout_sec"], 3600)
        self.assertEqual(scheduled_effort({"effort_schedule": {"2": 16, "10": 32}}, 1), None)
        self.assertEqual(scheduled_effort({"effort_schedule": {"2": 16, "10": 32}}, 9), 16)
        self.assertEqual(scheduled_effort({"effort_schedule": {"2": 16, "10": 32}}, 10), 32)

    def test_a_schedule_cannot_be_supplied_when_an_epoch_is_created(self):
        with self.assertRaisesRegex(C2Error, "set at runtime"):
            self.state.create_epoch(self.small_config(effort_schedule={"0": 2}))

    def test_explicit_failed_recovery_preserves_replay_inputs(self):
        unit = self.unit()
        before = game_spec(unit)
        self.state.conn.execute(
            "UPDATE work_units SET state='failed',attempts=3,retries=3,error='engine error: boom' "
            "WHERE game_id=?", (unit["game_id"],))
        self.state.conn.commit()

        self.assertEqual(self.state.recover_bad_games(unit["epoch_id"], retry_failed=True)["requeued"], 1)
        again = self.state.assign_work("replay-worker", 1, replay_version=VERSION)[0]
        self.assertEqual(game_spec(again), before)
        row, metadata = self.proof(again)
        self.assertTrue(self.state.submit_result(again["game_id"], "replay-worker", row, metadata)["accepted"])
        self.assertFalse(self.state.submit_result(again["game_id"], "replay-worker", row, metadata)["accepted"])
        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 1)

    def test_duplicate_duration_is_not_a_second_fitness_sample_and_conflicts_are_rejected(self):
        unit = self.unit()
        row, metadata = self.proof(unit)
        self.assertTrue(self.state.submit_result(unit["game_id"], "replay-worker", row, metadata)["accepted"])
        fields = row.split(",")
        fields[9] = "9999"
        duplicate = self.state.submit_result(unit["game_id"], "replay-worker", ",".join(fields), metadata)
        self.assertEqual(duplicate, {"accepted": False, "reason": "already submitted"})
        conflict = dict(metadata, finalStateHash="f" * 64)
        with self.assertRaisesRegex(C2Error, "conflicting replay result"):
            self.state.submit_result(unit["game_id"], "replay-worker", row, conflict)

        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 1)
        saved = self.state.conn.execute(
            "SELECT row_text, metadata_json FROM work_units WHERE game_id=?", (unit["game_id"],),
        ).fetchone()
        self.assertEqual(saved[0], row)
        self.assertEqual(len(json.loads(saved[1])["canonicalResultHash"]), 64)

    def test_tracking_failure_rolls_back_replay_acceptance_before_retry(self):
        unit = self.unit()
        row, metadata = self.proof(unit)

        with patch.object(self.state, "_ingest_game", side_effect=RuntimeError("tracking unavailable")):
            with self.assertRaisesRegex(RuntimeError, "tracking unavailable"):
                self.state.submit_result(unit["game_id"], "replay-worker", row, metadata)

        self.assertEqual(self.state.conn.execute(
            "SELECT state FROM work_units WHERE game_id=?", (unit["game_id"],),
        ).fetchone()[0], "assigned")
        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM replay_cohorts").fetchone()[0], 0)
        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 0)
        self.assertFalse(self.state.conn.in_transaction)

        self.state.conn.close()
        self.state = self.make_state()
        self.assertTrue(self.state.submit_result(unit["game_id"], "replay-worker", row, metadata)["accepted"])
        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 1)
        self.assertEqual(self.state.submit_result(
            unit["game_id"], "replay-worker", row, metadata,
        ), {"accepted": False, "reason": "already submitted"})
        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 1)

    def test_interrupted_incomplete_or_mismatched_results_never_enter_fitness(self):
        unit = self.unit()
        row, metadata = self.proof(unit)
        timeout = row.split(",")
        timeout[12], timeout[14] = "false", "timeout: machine limit"
        wrong = deepcopy(metadata)
        wrong["replaySpec"]["seed"] += 1
        wrong["replaySpecHash"] = canonical_hash(wrong["replaySpec"])
        for attempt, proof in ((row, {}), (",".join(timeout), metadata), (row, wrong),
                               (row, dict(metadata, finalStateHash=None))):
            with self.assertRaises(C2Error):
                self.state.submit_result(unit["game_id"], "replay-worker", attempt, proof)

        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 0)
        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM replay_cohorts").fetchone()[0], 0)
        self.assertEqual(self.state.conn.execute(
            "SELECT state FROM work_units WHERE game_id=?", (unit["game_id"],),
        ).fetchone()[0], "assigned")

    def test_deterministic_turn_caps_are_valid_but_cohort_build_drift_is_not(self):
        first = self.unit()
        row, metadata = self.proof(first)
        fields = row.split(",")
        fields[12], fields[14] = "false", "maxTurns"
        self.assertTrue(self.state.submit_result(
            first["game_id"], "replay-worker", ",".join(fields), metadata,
        )["accepted"])
        second = self.state.assign_work("replay-worker", 1, replay_version=VERSION)[0]
        row, metadata = self.proof(second)
        metadata["replaySpec"]["engineFingerprint"] = "f" * 64
        metadata["replaySpecHash"] = canonical_hash(metadata["replaySpec"])
        with self.assertRaisesRegex(C2Error, "provenance differs"):
            self.state.submit_result(second["game_id"], "replay-worker", row, metadata)

        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 1)

    def test_recovery_cannot_reseed_a_completed_replay_or_remove_its_result(self):
        unit = self.unit()
        row, metadata = self.proof(unit)
        fields = row.split(",")
        fields[12], fields[14] = "false", "maxActions"
        self.assertTrue(self.state.submit_result(
            unit["game_id"], "replay-worker", ",".join(fields), metadata,
        )["accepted"])

        self.assertEqual(self.state.recover_bad_games(unit["epoch_id"])["requeued"], 0)
        saved = self.state.conn.execute(
            "SELECT state, seed, retries FROM work_units WHERE game_id=?", (unit["game_id"],),
        ).fetchone()
        self.assertEqual(saved, ("done", unit["seed"], 0))
        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 1)

    def test_an_effort_game_cut_off_by_the_clock_twice_fails(self):
        unit = self.unit()

        def cut():
            self.state.fail_leases("replay-worker", [(unit["game_id"], "timeout(3600s;turn=9)")])
            return self.state.conn.execute(
                "SELECT state FROM work_units WHERE game_id=?", (unit["game_id"],)).fetchone()[0]

        self.assertEqual(cut(), "pending")
        self.assertEqual(self.unit()["game_id"], unit["game_id"])
        self.assertEqual(cut(), "failed")

    def test_exhausted_replay_leases_do_not_enter_legacy_retry_recovery(self):
        unit = self.unit()
        self.state.conn.execute(
            "UPDATE work_units SET attempts=? WHERE game_id=?",
            (self.state.MAX_ATTEMPTS, unit["game_id"]),
        )
        self.state.conn.commit()
        self.state.release_expired_leases(now=time.time() + 1000)

        saved = self.state.conn.execute(
            "SELECT state, seed, retries, timeout_sec FROM work_units WHERE game_id=?",
            (unit["game_id"],),
        ).fetchone()
        self.assertEqual(saved, ("failed", unit["seed"], 0, unit["timeout_sec"]))
        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 0)

    def test_invalid_settings_fail_instead_of_selecting_legacy(self):
        for effort in (0, -1, True, 1025, 1.5, "16"):
            with self.assertRaises(C2Error):
                self.state.create_epoch(self.small_config(effort=effort))

        with self.assertRaises(C2Error):
            self.state.create_epoch(self.small_config(effort=16, effort_version="unknown"))

    def test_known_epoch_engine_revision_is_checked_before_pinning_a_cohort(self):
        unit = self.unit()
        self.state._engine_root = self.tmp / "engine"
        self.state.conn.execute("UPDATE runs SET engine_commit=?", ("1" * 40,))
        self.state.conn.commit()
        row, metadata = self.proof(unit)
        with self.assertRaisesRegex(C2Error, "engine_commit differs"):
            self.state.submit_result(unit["game_id"], "replay-worker", row,
                                     dict(metadata, engine_commit="2" * 40))

        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM replay_cohorts").fetchone()[0], 0)
        self.assertTrue(self.state.submit_result(unit["game_id"], "replay-worker", row,
                                                dict(metadata, engine_commit="1" * 40))["accepted"])

    def test_stream_proof_is_attached_even_when_the_action_stream_is_oversized(self):
        unit = self.unit()
        row, metadata = self.proof(unit)
        games = self.tmp / "games"
        games.mkdir()
        path = games / f"{unit['game_id']}.jsonl"
        header = dict(type="meta", replaySpec=metadata["replaySpec"],
                      replaySpecHash=metadata["replaySpecHash"])
        end = dict(type="end", finalStateHash=metadata["finalStateHash"],
                   actionStreamHash=metadata["actionStreamHash"])
        path.write_text(json.dumps(header) + "\n" + " " * (6 * 1024 * 1024)
                        + "\n" + json.dumps(end) + "\n")
        result = {"game_id": unit["game_id"], "row": row, "metadata": {}}
        self.assertEqual(attach_streams([result], games), 0)
        self.assertEqual(result["metadata"], metadata)
        self.assertTrue(self.state.submit_result(
            unit["game_id"], "replay-worker", row, result["metadata"],
        )["accepted"])

    def runner(self, units, error):
        client = GameClient("http://unused", "replay-worker", work_dir=self.tmp / "client", verbose=False)
        runner = PoolRunner(client)
        runner.session = FakeSession(self.tmp, units[0]["game_id"], error)
        runner.running = {u["game_id"]: time.monotonic() - 1 for u in units}
        runner.specs = {u["game_id"]: u for u in units}
        return runner

    def test_soft_interruption_retries_the_exact_spec_once_without_counting_a_game(self):
        unit = self.unit()
        error = "GameAttemptInterrupted: engine exception: boom: retry the same seed and effort"
        runner = self.runner([unit], error)
        with patch.object(runner.c, "_report_errors") as report:
            runner._collect()
            report.assert_not_called()
            self.assertIs(runner.queue[0], unit)
            self.assertEqual(runner.results, [])
            self.assertEqual(runner.session_games, 0)
            runner.queue.clear()
            runner.running[unit["game_id"]] = time.monotonic() - 1
            runner.session = FakeSession(self.tmp, unit["game_id"], error)
            runner._collect()
            report.assert_called_once_with([{"game_id": unit["game_id"], "error": error}])
        self.assertEqual(list(runner.queue), [])
        self.assertNotIn(unit["game_id"], runner.specs)
        self.assertEqual(runner.results, [])
        self.assertEqual(runner.session_games, 0)

    def test_watchdog_error_cannot_feed_a_dying_jvm_and_retries_all_unfinished_specs(self):
        first = self.unit()
        second = self.state.assign_work("replay-worker", 1, replay_version=VERSION)[0]
        runner = self.runner([first, second], "interrupted: watchdog; retry the same seed and effort")
        session = runner.session
        with patch.object(runner.c, "_report_errors") as report:
            runner._collect()
            report.assert_called_once()
        self.assertTrue(session.closed)
        self.assertIsNone(runner.session)
        # The game the clock cut off is reported; the rest go back unchanged.
        self.assertEqual([u["game_id"] for u in runner.queue], [second["game_id"]])
        self.assertEqual(runner.results, [])
        self.assertEqual(runner.session_games, 0)


class FakeSession:
    def __init__(self, directory, game_id, error):
        self.dir = directory
        self.games_dir = directory / "games"
        self.items = [{"gameId": game_id, "error": error}]
        self.code = None
        self.closed = False

    def exit_code(self):
        return self.code

    def finished(self):
        items, self.items = self.items, []
        return items

    def close(self, timeout=0):
        self.closed = True
        self.code = 3


class TestReplayHTTP(_ServerFixture, unittest.TestCase):
    fake_row = staticmethod(fake_row)
    proof = TestReplay.proof

    def test_http_leasing_and_results_preserve_the_replay_contract(self):
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool, "population": 1,
            "games_per_matchup": 1, "max_generations": 1, "effort": 16,
        })
        self.assertEqual(status, 200, created)
        status, old = self._post("/api/work", {"client_id": "old", "capacity": 1})
        self.assertEqual(old["games"], [])
        status, work = self._post("/api/work", {
            "client_id": "replay-worker", "capacity": 1, "replay_version": VERSION,
        })
        self.assertEqual(status, 200, work)
        unit = work["games"][0]
        row, metadata = self.proof(unit)
        result = {"game_id": unit["game_id"], "row": row, "metadata": metadata}
        status, submitted = self._post("/api/results", {
            "client_id": "replay-worker", "results": [result],
        })
        self.assertEqual(submitted["accepted"], [unit["game_id"]])
        status, duplicate = self._post("/api/results", {
            "client_id": "replay-worker", "results": [result],
        })
        self.assertEqual(duplicate["accepted"], [])
        self.assertEqual(duplicate["rejected"][0]["reason"], "already submitted")
        result["metadata"] = dict(metadata, finalStateHash="f" * 64)
        status, conflict = self._post("/api/results", {
            "client_id": "replay-worker", "results": [result],
        })
        self.assertEqual(conflict["accepted"], [])
        self.assertIn("conflicting replay result", conflict["rejected"][0]["reason"])


class TestPinnedCutoverHTTP(_ServerFixture, unittest.TestCase):
    def test_paused_legacy_epoch_drains_before_pin_and_resumes(self):
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool, "population": 1,
            "games_per_matchup": 1, "max_generations": 1,
        })
        self.assertEqual(status, 200, created)
        epoch_id = created["epoch_id"]
        old_commit, new_commit = "1" * 40, "2" * 40

        status, work = self._post("/api/work", {
            "client_id": "old-worker", "capacity": 1, "engine_commit": old_commit,
        })
        self.assertEqual(status, 200, work)
        self.assertEqual(len(work["games"]), 1)
        old_unit = work["games"][0]
        old_result = {
            "game_id": old_unit["game_id"], "row": fake_row(old_unit),
            "metadata": {"engine_commit": old_commit},
        }

        status, paused = self._post(f"/admin/api/epochs/{epoch_id}/pause")
        self.assertEqual(status, 200, paused)
        with sqlite3.connect(self.tmp / "c2.db") as conn:
            self.assertEqual(conn.execute(
                "SELECT paused FROM epochs WHERE epoch_id=?", (epoch_id,),
            ).fetchone(), (1,))
        status, work = self._post("/api/work", {
            "client_id": "old-worker", "capacity": 1, "engine_commit": old_commit,
        })
        self.assertEqual(status, 200, work)
        self.assertEqual(work["games"], [])

        status, key = self._post("/admin/api/keys", {"name": "cutover-match"})
        self.assertEqual(status, 200, key)
        status, match = self._post("/api/matches", {
            "games": 1,
            "deck_a": {"name": "A", "cards": {"Mountain": 20}},
            "deck_b": {"name": "B", "cards": {"Forest": 20}},
        }, token=key["key"]["token"])
        self.assertEqual(status, 200, match)
        status, work = self._post("/api/work", {
            "client_id": "match-worker", "capacity": 1, "engine_commit": old_commit,
        })
        self.assertEqual(status, 200, work)
        self.assertEqual(len(work["games"]), 1)
        match_unit = work["games"][0]
        self.assertIsNone(match_unit["epoch_id"])
        match_result = {
            "game_id": match_unit["game_id"], "row": fake_row(match_unit),
            "metadata": {"engine_commit": old_commit},
        }

        handler = self.httpd.RequestHandlerClass
        with patch.object(handler, "required_engine_commit", new_commit):
            status, result = self._post("/api/results", {
                "client_id": "old-worker", "results": [old_result, match_result],
            })
            self.assertEqual(status, 200, result)
            self.assertEqual(result["accepted"], [])
            self.assertEqual(len(result["rejected"]), 2)
            for entry in result["rejected"]:
                self.assertIn("engine_commit", entry["reason"])

        status, result = self._post("/api/results", {
            "client_id": "old-worker", "results": [old_result],
        })
        self.assertEqual(status, 200, result)
        self.assertEqual(result["accepted"], [old_unit["game_id"]])
        status, result = self._post("/api/results", {
            "client_id": "match-worker", "results": [match_result],
        })
        self.assertEqual(status, 200, result)
        self.assertEqual(result["accepted"], [match_unit["game_id"]])
        status, epoch = self._get(f"/api/epochs/{epoch_id}")
        self.assertEqual(epoch["queue"].get("assigned", 0), 0)
        status, health = self._get("/api/health")
        self.assertEqual(health["matches_assigned"], 0)

        with patch.object(handler, "required_engine_commit", new_commit):
            status, work = self._post("/api/work", {
                "client_id": "new-worker", "capacity": 1, "engine_commit": new_commit,
            })
            self.assertEqual(status, 200, work)
            self.assertEqual(work["games"], [])

            status, resumed = self._post(f"/admin/api/epochs/{epoch_id}/resume")
            self.assertEqual(status, 200, resumed)
            status, denied = self._post("/api/work", {
                "client_id": "old-worker", "capacity": 1, "engine_commit": old_commit,
            })
            self.assertEqual(status, 409, denied)
            status, work = self._post("/api/work", {
                "client_id": "new-worker", "capacity": 1, "engine_commit": new_commit,
            })
            self.assertEqual(status, 200, work)
            self.assertEqual(len(work["games"]), 1)

            unit = work["games"][0]
            status, result = self._post("/api/results", {
                "client_id": "new-worker",
                "results": [{
                    "game_id": unit["game_id"], "row": fake_row(unit),
                    "metadata": {"engine_commit": new_commit},
                }],
            })
            self.assertEqual(status, 200, result)
            self.assertEqual(result["accepted"], [unit["game_id"]])


class TestPinnedQueueHTTP(_ServerFixture, unittest.TestCase):
    required_engine_commit = "1" * 40
    fake_row = staticmethod(fake_row)
    proof = TestReplay.proof

    def test_only_the_pinned_engine_can_lease_from_the_queue(self):
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool, "population": 1,
            "games_per_matchup": 1, "max_generations": 1, "effort": 16,
        })
        self.assertEqual(status, 200, created)
        for i, commit in enumerate((None, "2" * 40, "1" * 11, "not-a-commit")):
            status, response = self._post("/api/work", {
                "client_id": f"incompatible-{i}", "capacity": 1,
                "replay_version": VERSION, "engine_commit": commit,
            })
            self.assertEqual(status, 409, response)

        with self.httpd.c2_state._lock:
            self.assertEqual(self.httpd.c2_state.conn.execute(
                "SELECT COUNT(*) FROM work_units WHERE state='assigned' OR attempts<>0"
            ).fetchone()[0], 0)

        status, work = self._post("/api/work", {
            "client_id": "compatible", "capacity": 1,
            "replay_version": VERSION, "engine_commit": "1" * 12,
        })
        self.assertEqual(status, 200, work)
        self.assertEqual(len(work["games"]), 1)
        unit = work["games"][0]
        row, metadata = self.proof(unit)
        for commit in (None, "2" * 40):
            status, result = self._post("/api/results", {
                "client_id": "compatible",
                "results": [{
                    "game_id": unit["game_id"], "row": row,
                    "metadata": dict(metadata, engine_commit=commit),
                }],
            })
            self.assertEqual(status, 200, result)
            self.assertEqual(result["accepted"], [])
            self.assertIn("engine_commit", result["rejected"][0]["reason"])

        status, result = self._post("/api/results", {
            "client_id": "compatible",
            "results": [{
                "game_id": unit["game_id"], "row": row,
                "metadata": dict(metadata, engine_commit="1" * 40),
            }],
        })
        self.assertEqual(status, 200, result)
        self.assertEqual(result["accepted"], [unit["game_id"]])

    def test_invalid_queue_pin_fails_before_startup(self):
        with self.assertRaisesRegex(ValueError, "required.engine.commit"):
            build_server(SimpleNamespace(required_engine_commit="not-a-commit"))
