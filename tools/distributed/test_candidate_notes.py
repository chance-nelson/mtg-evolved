#!/usr/bin/env python3
"""Deck-annotation tests: candidate nicknames + favorites — the storage
behind the panel's rename/star controls and the favorites view.

Hermetic: synthetic decks + stubbed GA machinery — no engine, no vector
corpus, no oracle dump. Run like the rest of the suite:
    python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import admin_api
from c2_core import C2Error
from test_distributed import CoreFixture, _ServerFixture


def _first_cand_id(state) -> int:
    row = state.conn.execute(
        "SELECT cand_id FROM candidates ORDER BY cand_id LIMIT 1").fetchone()
    assert row is not None, "fixture should have created candidates"
    return row[0]


class TestCandidateNotes(CoreFixture):
    """set_candidate_note upserts; candidate_notes lists; validation holds."""

    def test_migration_is_idempotent(self):
        self.state._migrate()
        self.state._migrate()  # a second pass must not raise
        cols = {r[1] for r in
                self.state.conn.execute("PRAGMA table_info(candidate_notes)")}
        self.assertEqual(cols, {"cand_id", "nickname", "favorite", "updated_at"})

    def test_upsert_and_partial_update(self):
        self.state.create_epoch(self.small_config(population=2, games_per_matchup=2))
        cid = _first_cand_id(self.state)
        n = self.state.set_candidate_note(cid, favorite=True)
        self.assertEqual(n["favorite"], True)
        self.assertIsNone(n["nickname"])
        # nickname-only update leaves favorite alone; value is stripped
        n = self.state.set_candidate_note(cid, nickname="  my deck  ")
        self.assertEqual(n["nickname"], "my deck")
        self.assertEqual(n["favorite"], True)
        # favorite-only update leaves nickname alone
        n = self.state.set_candidate_note(cid, favorite=False)
        self.assertEqual(n["nickname"], "my deck")
        self.assertEqual(n["favorite"], False)
        # empty/whitespace nickname clears it
        n = self.state.set_candidate_note(cid, nickname="   ")
        self.assertIsNone(n["nickname"])
        notes = self.state.candidate_notes()
        self.assertIn(cid, notes)
        self.assertIsNone(notes[cid]["nickname"])
        self.assertEqual(notes[cid]["favorite"], False)

    def test_validation(self):
        self.state.create_epoch(self.small_config(population=2, games_per_matchup=2))
        cid = _first_cand_id(self.state)
        with self.assertRaises(C2Error) as ctx:
            self.state.set_candidate_note(cid)  # neither field -> 400
        self.assertEqual(ctx.exception.status, 400)
        with self.assertRaises(C2Error) as ctx:
            self.state.set_candidate_note(cid, nickname="x" * 81)
        self.assertEqual(ctx.exception.status, 400)
        with self.assertRaises(C2Error) as ctx:
            self.state.set_candidate_note(999999, favorite=True)
        self.assertEqual(ctx.exception.status, 404)

    def test_candidate_api_carries_note(self):
        self.state.create_epoch(self.small_config(population=2, games_per_matchup=2))
        cid = _first_cand_id(self.state)
        d = admin_api.candidate(self.state, cid)
        self.assertEqual(d["note"], {"nickname": None, "favorite": False})
        self.state.set_candidate_note(cid, nickname="fam deck", favorite=True)
        d = admin_api.candidate(self.state, cid)
        self.assertEqual(d["note"], {"nickname": "fam deck", "favorite": True})

    def test_favorites_join_shape(self):
        self.state.create_epoch(self.small_config(population=2, games_per_matchup=2))
        self.assertEqual(admin_api.favorites(self.state), {"favorites": []})
        cid = _first_cand_id(self.state)
        self.state.set_candidate_note(cid, nickname="star one", favorite=True)
        favs = admin_api.favorites(self.state)["favorites"]
        self.assertEqual(len(favs), 1)
        f = favs[0]
        self.assertEqual(f["cand_id"], cid)
        self.assertEqual(f["nickname"], "star one")
        # joined summary fields for the favorites view
        for k in ("name", "fitness", "wins", "losses", "games", "gen", "run_id", "agent"):
            self.assertIn(k, f)
        # unfavoriting drops it from the list
        self.state.set_candidate_note(cid, favorite=False)
        self.assertEqual(admin_api.favorites(self.state), {"favorites": []})


class TestNoteHTTP(_ServerFixture, unittest.TestCase):
    """The note/favorites endpoints through the real server: tier matrix,
    validation, and the full star -> favorites -> unstar flow."""

    def _mk_key(self, name="donor-x"):
        status, d = self._post("/admin/api/keys", {"name": name})
        self.assertEqual(status, 200)
        return d["key"]["token"]

    def _epoch_with_candidate(self):
        # The class shares one server/DB across tests, so pick the NEWEST
        # candidate (the one this test's epoch just created).
        status, body = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 2, "games_per_matchup": 2, "max_generations": 1,
            "name": "notes-epoch"})
        self.assertEqual(status, 200)
        row = self.state.conn.execute(
            "SELECT cand_id FROM candidates ORDER BY cand_id DESC LIMIT 1").fetchone()
        self.assertIsNotNone(row)
        return row[0]

    def test_note_endpoint_tier_matrix(self):
        cid = self._epoch_with_candidate()
        key = self._mk_key()
        path = f"/admin/api/candidate/{cid}/note"
        # auth precedes tier: no/bad credential -> 401
        for token in (None, "wrong"):
            status, _ = self._post(path, {"favorite": True}, token=token)
            self.assertEqual(status, 401)
        # api keys are read-only here -> 403
        status, _ = self._post(path, {"favorite": True}, token=key)
        self.assertEqual(status, 403)
        # server token -> 200
        status, d = self._post(path, {"favorite": True})
        self.assertEqual(status, 200)
        self.assertEqual(d["note"]["favorite"], True)
        # favorites is panel-read data: keys may read it
        status, d = self._get("/admin/api/favorites", token=key)
        self.assertEqual(status, 200)
        self.assertTrue(any(f["cand_id"] == cid for f in d["favorites"]))
        status, _ = self._get("/admin/api/favorites", token=None)
        self.assertEqual(status, 401)

    def test_note_validation_http(self):
        cid = self._epoch_with_candidate()
        status, _ = self._post("/admin/api/candidate/999999/note",
                               {"favorite": True})
        self.assertEqual(status, 404)
        status, _ = self._post(f"/admin/api/candidate/{cid}/note", {})
        self.assertEqual(status, 400)  # neither field
        status, _ = self._post(f"/admin/api/candidate/{cid}/note",
                               {"favorite": "yes"})
        self.assertEqual(status, 400)  # not a boolean
        status, _ = self._post(f"/admin/api/candidate/{cid}/note",
                               {"nickname": 42})
        self.assertEqual(status, 400)  # not a string
        status, _ = self._post(f"/admin/api/candidate/{cid}/note",
                               {"nickname": "x" * 81})
        self.assertEqual(status, 400)  # too long

    def test_star_rename_favorites_unstar_flow(self):
        cid = self._epoch_with_candidate()
        path = f"/admin/api/candidate/{cid}/note"
        status, d = self._post(path, {"favorite": True, "nickname": "my favorite"})
        self.assertEqual(status, 200)
        self.assertEqual(d["note"]["nickname"], "my favorite")
        # the candidate API reflects the note
        status, cand = self._get(f"/admin/api/candidate/{cid}")
        self.assertEqual(cand["note"], {"nickname": "my favorite", "favorite": True})
        # the favorites view lists it with joined summary fields
        status, d = self._get("/admin/api/favorites")
        self.assertEqual(status, 200)
        mine = [f for f in d["favorites"] if f["cand_id"] == cid]
        self.assertEqual(len(mine), 1)
        f = mine[0]
        self.assertEqual(f["nickname"], "my favorite")
        for k in ("name", "fitness", "gen", "run_id", "agent"):
            self.assertIn(k, f)
        # rename only, favorite untouched
        status, d = self._post(path, {"nickname": "renamed"})
        self.assertEqual(d["note"]["nickname"], "renamed")
        self.assertEqual(d["note"]["favorite"], True)
        # unstar drops it from the list
        status, d = self._post(path, {"favorite": False})
        self.assertEqual(d["note"]["favorite"], False)
        status, d = self._get("/admin/api/favorites")
        self.assertFalse(any(f["cand_id"] == cid for f in d["favorites"]))


if __name__ == "__main__":
    unittest.main()