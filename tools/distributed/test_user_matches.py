#!/usr/bin/env python3
"""Hermetic tests for on-demand user matches (deck-vs-deck series).

Covers: .dck text parsing, deck upload validation, match creation (all three
deck reference forms, game caps, per-key cap), worker lease priority
(matches ahead of epoch units), the result-submit path (no epoch ingestion),
progress/status transitions, cancellation authorization, lease expiry, and
the HTTP surface incl. the api-key auth tier.

Run: python3 -m unittest tools.distributed.test_user_matches -v
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from c2_core import (C2Error, EpochConfig, MAX_ACTIVE_MATCHES_PER_KEY,
                     MAX_USER_MATCH_GAMES, parse_dck_text, pool_seed_for)

from test_distributed import CoreFixture, _ServerFixture, fake_row, make_decks


class MatchFixture(CoreFixture):
    """CoreFixture + an api key and two small legal decks."""

    def setUp(self):
        super().setUp()
        self.key = self.state.create_api_key("donor")
        self.kid = self.key["key_id"]
        self.deck_a = {"Mountain": 20, "Lightning Bolt": 20}
        self.deck_b = {"Forest": 20, "Mountain": 20}

    def mk_match(self, games=4, **kw) -> dict:
        return self.state.create_match(
            self.kid,
            kw.pop("deck_a", {"name": "Alpha", "cards": self.deck_a}),
            kw.pop("deck_b", {"name": "Bravo", "cards": self.deck_b}),
            games,
        )

    def submit_match_game(self, game_id: str, winner_seat=0, client="w1",
                          stream=None) -> dict:
        row = self.state.conn.execute(
            "SELECT seed, deck_a_json, deck_b_json FROM match_games WHERE game_id=?",
            (game_id,)).fetchone()
        unit = {"game_id": game_id, "seed": row[0],
                "deck_a": json.loads(row[1]), "deck_b": json.loads(row[2])}
        return self.state.submit_result(game_id, client, fake_row(unit, winner_seat),
                                        {"stream": stream} if stream else None)


class TestDckParsing(unittest.TestCase):
    def test_main_only_sideboard_ignored(self):
        text = ("[metadata]\nName=Mono Red\n\n[Main]\n4 Mountain\n20 Mountain\n"
                "4 Lightning Bolt\n\n[Side]\n1 Forest\n")
        self.assertEqual(parse_dck_text(text),
                         {"Mountain": 24, "Lightning Bolt": 4})

    def test_malformed_and_empty(self):
        for bad in ("", "[metadata]\nName=X\n", "not a line", "abc Mountain",
                    "0 Mountain", "-4 Mountain"):
            with self.assertRaises(C2Error, msg=bad):
                parse_dck_text(bad)


class TestDeckUpload(MatchFixture):
    def test_upload_and_list(self):
        d = self.state.upload_deck(self.kid, "My Deck", self.deck_a)
        self.assertEqual(d["total_cards"], 40)
        self.assertEqual(d["name"], "My Deck")
        decks = self.state.list_decks()
        self.assertEqual(len(decks), 1)
        self.assertEqual(decks[0]["key_name"], "donor")
        self.assertEqual(decks[0]["cards"], self.deck_a)

    def test_validation(self):
        with self.assertRaises(C2Error):
            self.state.upload_deck(self.kid, "", self.deck_a)          # no name
        with self.assertRaises(C2Error):
            self.state.upload_deck(self.kid, "X", {})                  # empty
        with self.assertRaises(C2Error):
            self.state.upload_deck(self.kid, "X", {"Mountain": 0})     # zero count
        with self.assertRaises(C2Error):
            self.state.upload_deck(self.kid, "X", {"Mountain": True})  # bool count
        with self.assertRaises(C2Error):
            self.state.upload_deck(self.kid, "X", {"Mountain": 201})   # over cap
        with self.assertRaises(C2Error):
            self.state.upload_deck(self.kid, "X", {"Black Lotus": 4})  # unimplemented


class TestMatchCreation(MatchFixture):
    def test_enqueue_shape_and_seeding(self):
        m = self.mk_match(games=5)
        mid = m["match_id"]
        self.assertEqual((m["total"], len(m["games"]), m["status"]), (5, 5, "queued"))
        self.assertEqual(m["agent"], "production-candidate")
        rows = self.state.conn.execute(
            """SELECT game_id, game_index, seed, deck_a_json, deck_b_json,
                      candidate, opp_name
               FROM match_games WHERE match_id=? ORDER BY game_index""",
            (mid,)).fetchall()
        self.assertEqual(len(rows), 5)
        for i, (gid, idx, seed, da, dbj, cand, opp) in enumerate(rows):
            self.assertEqual(gid, f"m{mid}-g{i}")
            self.assertEqual(seed, pool_seed_for(mid, 0, i))
            self.assertEqual((cand, opp), ("Alpha", "Bravo"))
            # Seat mirroring: even game -> deck_a on seat 0, odd -> deck_b.
            first = json.loads(da)["name"]
            self.assertEqual(first, "Alpha" if i % 2 == 0 else "Bravo")
            second = json.loads(dbj)["name"]
            self.assertEqual(second, "Bravo" if i % 2 == 0 else "Alpha")

    def test_games_cap(self):
        for bad in (0, MAX_USER_MATCH_GAMES + 1, -3, True, "10", 1.5):
            with self.assertRaises(C2Error, msg=repr(bad)):
                self.state.create_match(
                    self.kid, {"name": "A", "cards": self.deck_a},
                    {"name": "B", "cards": self.deck_b}, bad)

    def test_create_maximum_user_match(self):
        match = self.mk_match(games=1000)
        self.assertEqual(match["total"], 1000)
        self.assertEqual(match["max_extended_games"], 1000)

    def test_deck_ref_forms(self):
        # upload_id
        d = self.state.upload_deck(self.kid, "Stored", self.deck_a)
        m = self.state.create_match(
            self.kid, {"upload_id": d["deck_id"]},
            {"name": "B", "cards": self.deck_b}, 2)
        self.assertEqual(m["deck_a_name"], "Stored")
        # epoch candidate
        epoch = self.state.create_epoch(self.small_config())
        eid = epoch["epoch_id"]
        names = [c["name"] for c in self.state.epoch_deck_list(eid)]
        self.assertTrue(names)
        m2 = self.state.create_match(
            self.kid, {"epoch_id": eid, "candidate": names[0]},
            {"name": "B", "cards": self.deck_b}, 2)
        self.assertEqual(m2["deck_a_name"], names[0])
        # errors
        with self.assertRaises(C2Error):
            self.state.create_match(self.kid, {"upload_id": 999},
                                    {"name": "B", "cards": self.deck_b}, 2)
        with self.assertRaises(C2Error):
            self.state.create_match(self.kid, {"epoch_id": eid, "candidate": "nope"},
                                    {"name": "B", "cards": self.deck_b}, 2)
        with self.assertRaises(C2Error):
            self.state.create_match(self.kid, "nonsense",
                                    {"name": "B", "cards": self.deck_b}, 2)

    def test_per_key_active_cap(self):
        for _ in range(MAX_ACTIVE_MATCHES_PER_KEY):
            self.mk_match(games=2)
        with self.assertRaises(C2Error):
            self.mk_match(games=2)
        # finishing/cancelling frees a slot: cancel the oldest, then create again
        oldest = min(m["match_id"] for m in self.state.list_matches())
        self.state.cancel_match(oldest, self.kid)
        self.mk_match(games=2)  # no longer raises
        # another key is unaffected by this key's cap
        other = self.state.create_api_key("other")
        self.state.create_match(other["key_id"],
                                {"name": "A", "cards": self.deck_a},
                                {"name": "B", "cards": self.deck_b}, 2)


class TestMatchLifecycle(MatchFixture):
    def test_extend_completed_match_preserves_series_and_caps_total(self):
        m = self.mk_match(games=3)
        mid = m["match_id"]
        units = self.state.assign_work("w1", 3, key_id=self.kid)
        for unit in units:
            self.submit_match_game(unit["game_id"])
        before = self.state.match_detail(mid)
        self.assertEqual(before["status"], "complete")

        updated = self.state.extend_match(mid, self.kid, 2)
        self.assertEqual((updated["status"], updated["done"], updated["total"]),
                         ("queued", 3, 5))
        self.assertEqual(updated["max_extended_games"], 1000)
        self.assertEqual(updated["games"][:3], before["games"])
        rows = self.state.conn.execute(
            """SELECT game_index, seed, deck_a_json, deck_b_json, agent,
                      max_turns, timeout_sec, effort, effort_version
               FROM match_games WHERE match_id=? ORDER BY game_index""", (mid,)).fetchall()
        for row in rows:
            idx, seed, a, b, agent, turns, timeout, effort, version = row
            self.assertEqual(seed, pool_seed_for(mid, 0, idx))
            self.assertEqual(json.loads(a)["name"], "Alpha" if idx % 2 == 0 else "Bravo")
            self.assertEqual(json.loads(b)["name"], "Bravo" if idx % 2 == 0 else "Alpha")
            self.assertEqual((agent, turns, timeout, effort, version),
                             (before["agent"], before["max_turns"], before["timeout_sec"],
                              before["effort"], before["effort_version"]))
        with self.assertRaises(C2Error):
            self.state.extend_match(mid, self.kid, 1)

        self.state.conn.execute("UPDATE match_games SET state='done' WHERE match_id=?", (mid,))
        self.state.conn.commit()
        for bad in (0, -1, True, 1.5, "1", 996):
            with self.assertRaises(C2Error, msg=repr(bad)):
                self.state.extend_match(mid, self.kid, bad)
        self.assertEqual(self.state.match_detail(mid)["total"], 5)
        updated = self.state.extend_match(mid, self.kid, 995)
        self.assertEqual(updated["total"], 1000)
        self.assertEqual(self.state.conn.execute(
            "SELECT games FROM user_matches WHERE match_id=?", (mid,)).fetchone()[0], 1000)

    def test_extend_requires_owner_and_completed_user_match(self):
        m = self.mk_match(games=1)
        mid = m["match_id"]
        other = self.state.create_api_key("another")["key_id"]
        with self.assertRaises(C2Error) as denied:
            self.state.extend_match(mid, other, 1)
        self.assertEqual(denied.exception.status, 403)
        with self.assertRaises(C2Error):
            self.state.extend_match(mid, self.kid, 1)
        self.state.cancel_match(mid, self.kid)
        with self.assertRaises(C2Error):
            self.state.extend_match(mid, self.kid, 1, is_admin=True)
        with self.assertRaises(C2Error) as missing:
            self.state.extend_match(999999, self.kid, 1)
        self.assertEqual(missing.exception.status, 404)

        holdout = self.state.create_match(
            None, {"name": "A", "cards": self.deck_a},
            {"name": "B", "cards": self.deck_b}, 1, kind="holdout")
        self.state.conn.execute("UPDATE match_games SET state='done' WHERE match_id=?",
                                (holdout["match_id"],))
        self.state.conn.commit()
        with self.assertRaises(C2Error):
            self.state.extend_match(holdout["match_id"], None, 1, is_admin=True)

    def test_extend_obeys_owner_active_match_limit(self):
        m = self.mk_match(games=1)
        self.state.conn.execute("UPDATE match_games SET state='done' WHERE match_id=?",
                                (m["match_id"],))
        self.state.conn.commit()
        for _ in range(MAX_ACTIVE_MATCHES_PER_KEY):
            self.mk_match(games=1)
        with self.assertRaises(C2Error):
            self.state.extend_match(m["match_id"], None, 1, is_admin=True)

    def test_concurrent_extensions_do_not_duplicate_games(self):
        m = self.mk_match(games=1)
        self.state.conn.execute("UPDATE match_games SET state='done' WHERE match_id=?",
                                (m["match_id"],))
        self.state.conn.commit()

        def extend():
            try:
                self.state.extend_match(m["match_id"], self.kid, 2)
                return "accepted"
            except C2Error:
                return "rejected"

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: extend(), range(2)))
        self.assertCountEqual(results, ["accepted", "rejected"])
        self.assertEqual(self.state.match_detail(m["match_id"])["total"], 3)

    def test_feed_shows_active_matches_and_all_running_epochs(self):
        import admin_api

        first = self.state.create_epoch(self.small_config())["epoch_id"]
        second = self.state.create_epoch(self.small_config())["epoch_id"]
        self.state.conn.execute(
            "UPDATE epochs SET paused=1 WHERE epoch_id=?", (first,))
        self.state.conn.execute(
            "UPDATE epochs SET current_generation=-1 WHERE epoch_id=?", (second,))
        match = self.mk_match(games=2)
        holdout = self.state.create_match(
            None, {"name": "Candidate", "cards": self.deck_a},
            {"name": "Holdout", "cards": self.deck_b}, 2, kind="holdout")
        leased = self.state.assign_work("w1", 1, key_id=self.kid)
        self.submit_match_game(leased[0]["game_id"])
        remaining = self.state.assign_work("w1", 1, key_id=self.kid)

        feed = admin_api.recent_feed(self.state)
        epochs = {p["epoch_id"]: p for p in feed["progress"]}
        self.assertTrue(epochs[first]["paused"])
        self.assertEqual(epochs[second]["generation"], -1)
        matches = {p["match_id"]: p for p in feed["match_progress"]}
        current = matches[match["match_id"]]
        self.assertEqual((current["done"], current["assigned"], current["total"]),
                         (1, 1, 2))
        self.assertEqual(matches[holdout["match_id"]]["kind"], "holdout")

        self.state.cancel_match(match["match_id"], self.kid)
        matches = {p["match_id"]: p for p in admin_api.recent_feed(self.state)["match_progress"]}
        self.assertIsNotNone(matches[match["match_id"]]["cancelled_at"])
        self.submit_match_game(remaining[0]["game_id"])
        self.assertNotIn(match["match_id"],
                         {p["match_id"] for p in admin_api.recent_feed(self.state)["match_progress"]})

    def test_priority_submit_and_completion(self):
        # An epoch's units are pending; a match must lease ahead of them.
        self.state.create_epoch(self.small_config())
        m = self.mk_match(games=4)
        ids = [g["game_id"] for g in m["games"]]
        lease = self.state.assign_work("w1", 6, key_id=self.kid)
        leased_ids = [u["game_id"] for u in lease]
        self.assertEqual(leased_ids[:4], ids)  # matches first
        self.assertTrue(all(u["epoch_id"] is None for u in lease[:4]))
        # Submitting a match game must not touch the epoch pipeline.
        wu_before = self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE state='done'").fetchone()[0]
        out = self.submit_match_game(ids[0], winner_seat=0, stream="ev\n{}\n")
        self.assertTrue(out["accepted"])
        wu_after = self.state.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE state='done'").fetchone()[0]
        self.assertEqual(wu_before, wu_after)
        # Progress + status transitions.
        det = self.state.match_detail(m["match_id"])
        self.assertEqual((det["done"], det["status"]), (1, "running"))
        self.assertEqual(det["games"][0]["result"]["winnerBot"], "Alpha")
        self.assertIsNotNone(self.state.game_stream_file(ids[0]))
        self.assertTrue(self.state.known_game(ids[0]))
        # Finish the rest -> complete.
        for gid in ids[1:]:
            self.state.assign_work("w1", 1, key_id=self.kid)
            self.submit_match_game(gid, winner_seat=1, client="w1")
        det = self.state.match_detail(m["match_id"])
        self.assertEqual((det["done"], det["status"]), (4, "complete"))
        # The key that leased the games is credited on the leaderboard.
        stats = self.state.conn.execute(
            "SELECT games_done FROM key_client_stats WHERE key_id=?", (self.kid,)
        ).fetchall()
        self.assertEqual(sum(r[0] for r in stats), 4)

    def test_cancel_semantics(self):
        m = self.mk_match(games=4)
        ids = [g["game_id"] for g in m["games"]]
        self.state.assign_work("w1", 1, key_id=self.kid)  # leases m-g0
        self.submit_match_game(ids[0])
        det = self.state.cancel_match(m["match_id"], self.kid)
        self.assertEqual(det["status"], "cancelled")
        self.assertEqual(det["pending"], 0)   # pending dropped
        self.assertEqual(det["done"], 1)      # finished game kept
        # in-flight (assigned) units survive cancellation
        assigned = self.state.conn.execute(
            "SELECT COUNT(*) FROM match_games WHERE match_id=? AND state='assigned'",
            (m["match_id"],)).fetchone()[0]
        self.assertEqual(assigned, 0)  # w1's only unit was submitted above
        # authorization: another key gets 403, the server token (is_admin) passes
        other = self.state.create_api_key("other")
        m2 = self.mk_match(games=2)
        with self.assertRaises(C2Error) as ctx:
            self.state.cancel_match(m2["match_id"], other["key_id"])
        self.assertEqual(ctx.exception.status, 403)
        self.state.cancel_match(m2["match_id"], None, is_admin=True)
        # unknown match
        with self.assertRaises(C2Error):
            self.state.match_detail(9999)

    def test_lease_expiry_and_fail(self):
        m = self.mk_match(games=2)
        ids = [g["game_id"] for g in m["games"]]
        self.state.assign_work("w1", 2, key_id=self.kid)
        self.state.conn.execute(
            "UPDATE match_games SET lease_until=?, attempts=? WHERE match_id=?",
            (time.time() - 1, 1, m["match_id"]))
        self.state.conn.commit()
        self.assertEqual(self.state.release_expired_leases(time.time() + 5), 2)
        states = dict(self.state.conn.execute(
            "SELECT game_id, state FROM match_games WHERE match_id=?",
            (m["match_id"],)).fetchall())
        self.assertEqual(states[ids[0]], "pending")  # attempt 1 -> requeued
        # one more expiry -> failed (MAX_ATTEMPTS is 3 in the fixture; burn it)
        self.state.conn.execute(
            "UPDATE match_games SET lease_until=?, attempts=2 WHERE game_id=?",
            (time.time() - 1, ids[1]))
        self.state.conn.commit()
        self.state.release_expired_leases(time.time() + 5)
        # renew works across both tables
        self.state.assign_work("w2", 2)
        got = self.state.conn.execute(
            "SELECT game_id FROM match_games WHERE state='assigned' LIMIT 1").fetchone()
        self.assertEqual(self.state.renew_leases("w2", [got[0]]), 1)

    def test_queue_summary_counts_matches(self):
        self.mk_match(games=3)
        qs = self.state.queue_summary()
        self.assertEqual(qs["matches_pending"], 3)
        self.state.assign_work("w1", 1, key_id=self.kid)
        qs = self.state.queue_summary()
        self.assertEqual((qs["matches_pending"], qs["matches_assigned"]), (2, 1))


class TestUserMatchHTTP(_ServerFixture, unittest.TestCase):
    """HTTP surface: auth tiers, deck upload, match creation, listing."""

    def _mk_key(self):
        status, body = self._post("/admin/api/keys", {"name": "donor-http"})
        assert status == 200, body
        return body["key"]["token"]

    def test_auth_tiers(self):
        for path, method in (("/api/decks", "GET"), ("/api/matches", "GET"),
                             ("/api/matches/1", "GET"), ("/api/decks", "POST"),
                             ("/api/matches", "POST")):
            for token in (None, "wrong"):
                if method == "GET":
                    status, _ = self._get(path, token=token)
                else:
                    status, _ = self._post(path, {}, token=token)
                self.assertEqual(status, 401, f"{path} {method} token={token}")
        # an api key may submit (not an admin endpoint)
        key = self._mk_key()
        status, body = self._post("/api/decks",
                                  {"name": "K", "cards": {"Mountain": 20}}, token=key)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["deck"]["key_name"] if "key_name" in body["deck"]
                         else None, None)  # deck dict has no key_name; list does
        status, body = self._get("/api/decks", token=key)
        self.assertEqual(status, 200)
        self.assertEqual(body["decks"][0]["key_name"], "donor-http")

    def test_dck_upload_and_match_flow(self):
        key = self._mk_key()
        dck = "[metadata]\nName=Red\n\n[Main]\n" + \
              "\n".join([f"{n} Mountain" for n in (20,)] +
                        [f"{n} Lightning Bolt" for n in (20,)])
        status, body = self._post("/api/decks", {"name": "Red", "dck": dck}, token=key)
        self.assertEqual(status, 200, body)
        deck_id = body["deck"]["deck_id"]
        # bad dck -> 400
        status, body = self._post("/api/decks", {"name": "X", "dck": "garbage"},
                                  token=key)
        self.assertEqual(status, 400)
        # create a match from the upload + an inline deck
        status, body = self._post("/api/matches", {
            "games": 3,
            "deck_a": {"upload_id": deck_id},
            "deck_b": {"name": "Blue", "cards": {"Island": 20, "Counterspell": 20}},
        }, token=key)
        self.assertEqual(status, 200, body)
        mid = body["match"]["match_id"]
        self.assertEqual(body["match"]["total"], 3)
        # caps
        status, _ = self._post("/api/matches", {
            "games": 1001, "deck_a": {"name": "A", "cards": {"Mountain": 1}},
            "deck_b": {"name": "B", "cards": {"Forest": 1}}}, token=key)
        self.assertEqual(status, 400)
        # listing + detail with the same key (any key sees all matches)
        status, body = self._get("/api/matches", token=key)
        self.assertEqual(status, 200)
        self.assertEqual(body["matches"][0]["match_id"], mid)
        status, body = self._get(f"/api/matches/{mid}", token=key)
        self.assertEqual(status, 200)
        self.assertEqual(len(body["match"]["games"]), 3)
        status, _ = self._get("/api/matches/999999", token=key)
        self.assertEqual(status, 404)
        # cancel: another key -> 403, server token -> 200
        other = self._mk_key()
        status, _ = self._post(f"/api/matches/{mid}/cancel", {}, token=other)
        self.assertEqual(status, 403)
        status, body = self._post(f"/api/matches/{mid}/cancel", {}, token="secret-token")
        self.assertEqual(status, 200)
        self.assertEqual(body["match"]["status"], "cancelled")

    def test_extend_match_http(self):
        key, other = self._mk_key(), self._mk_key()
        status, body = self._post("/api/matches", {
            "games": 1, "deck_a": {"name": "A", "cards": {"Mountain": 20}},
            "deck_b": {"name": "B", "cards": {"Forest": 20}}}, token=key)
        self.assertEqual(status, 200, body)
        mid = body["match"]["match_id"]
        path = f"/api/matches/{mid}/extend"
        self.assertEqual(self._post(path, {"games": 1}, token=None)[0], 401)
        self.assertEqual(self._post(path, {"games": 1}, token=other)[0], 403)
        self.assertEqual(self._post(path, {"games": 1}, token=key)[0], 400)
        self.state.conn.execute("UPDATE match_games SET state='done' WHERE match_id=?", (mid,))
        self.state.conn.commit()
        self.assertEqual(self._post(path, {"games": 1000}, token=key)[0], 400)
        status, body = self._post(path, {"games": 125}, token=key)
        self.assertEqual(status, 200, body)
        self.assertEqual((body["match"]["status"], body["match"]["total"]), ("queued", 126))
        self.assertEqual(self._post(path, {"games": 1}, token=key)[0], 400)
        self.state.conn.execute("UPDATE match_games SET state='done' WHERE match_id=?", (mid,))
        self.state.conn.commit()
        status, body = self._post(path, {"games": 1}, token="secret-token")
        self.assertEqual(status, 200, body)
        self.assertEqual(body["match"]["total"], 127)

    def test_create_thousand_games_http(self):
        key = self._mk_key()
        status, body = self._post("/api/matches", {
            "games": 1000, "deck_a": {"name": "A", "cards": {"Mountain": 20}},
            "deck_b": {"name": "B", "cards": {"Forest": 20}}}, token=key)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["match"]["total"], 1000)
        self.assertEqual(self._post(
            f"/api/matches/{body['match']['match_id']}/cancel", {}, token=key)[0], 200)

    def test_epoch_deck_picker(self):
        st = self.httpd.c2_state
        seeds, pool = make_decks(self.tmp / "decks2")
        epoch = st.create_epoch(EpochConfig(
            seed_decks=seeds, pool=pool, population=2, games_per_matchup=2,
            max_generations=1, seed=99, name="picker-test"))
        eid = epoch["epoch_id"]
        key = self._mk_key()
        status, body = self._get(f"/api/epochs/{eid}/decks", token=key)
        self.assertEqual(status, 200)
        names = [c["name"] for c in body["candidates"]]
        self.assertTrue(names)
        # and one of them is a valid match side
        status, body = self._post("/api/matches", {
            "games": 1,
            "deck_a": {"epoch_id": eid, "candidate": names[0]},
            "deck_b": {"name": "B", "cards": {"Mountain": 20}},
        }, token=key)
        self.assertEqual(status, 200, body)
        status, _ = self._get("/api/epochs/999999/decks", token=key)
        self.assertEqual(status, 404)

    def test_health_reports_match_queue(self):
        key = self._mk_key()
        status, before = self._get("/api/health", token=key)
        self.assertEqual(status, 200)
        self._post("/api/matches", {
            "games": 2, "deck_a": {"name": "A", "cards": {"Mountain": 20}},
            "deck_b": {"name": "B", "cards": {"Forest": 20}}}, token=key)
        status, body = self._get("/api/health", token=key)
        self.assertEqual(status, 200)
        # delta, not absolute: the class fixture is shared and earlier tests
        # may leave matches pending.
        self.assertEqual(body["matches_pending"] - before["matches_pending"], 2)


if __name__ == "__main__":
    unittest.main()