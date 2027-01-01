#!/usr/bin/env python3
"""Match-view tests: game action streams ride along with results, are stored
under data_dir/streams/, and are served through the authenticated match-view
API (the panel's play-by-play view replays them).

Hermetic: synthetic decks + stubbed GA machinery — no engine, no vector
corpus, no oracle dump. Run like the rest of the suite:
    python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import admin_api
from c2_core import STREAM_MAX_BYTES
from test_distributed import CoreFixture, _ServerFixture, fake_row

STREAM_TEXT = (
    '{"type":"meta","seed":1,"seat0":{"bot":"a","size":60},"seat1":{"bot":"b","size":60}}\n'
    '{"type":"setup","seq":1,"events":[]}\n'
    '{"type":"action","seq":2,"turn":1,"step":"UPKEEP","seat":0,"bot":"a",'
    '"action":{"type":"PassPriority","playerId":"e0"},"events":[]}\n'
    '{"type":"end","winnerSeat":0,"turns":1,"actions":1,"life":[20,0],'
    '"completed":true,"drawReason":"","illegalActions":"","actionStreamHash":"h"}\n'
)


class TestStreamStorage(CoreFixture):
    """submit_result persists the stream file; lookups and caps behave."""

    def _lease_one(self):
        self.state.create_epoch(self.small_config(population=2, games_per_matchup=2))
        return self.state.assign_work("client-a", 1)[0]

    def test_submit_stores_stream_and_strips_metadata(self):
        unit = self._lease_one()
        out = self.state.submit_result(
            unit["game_id"], "client-a", self.fake_row(unit),
            metadata={"wall_ms": 5, "stream": STREAM_TEXT})
        self.assertTrue(out["accepted"])
        p = self.state.data_dir / "streams" / f"{unit['game_id']}.jsonl.gz"
        self.assertTrue(p.is_file())
        with gzip.open(p, "rt") as stream:
            self.assertEqual(stream.read(), STREAM_TEXT)
        # The DB copy of the metadata must not carry the (large) stream.
        meta_json = self.state.conn.execute(
            "SELECT metadata_json FROM work_units WHERE game_id=?",
            (unit["game_id"],)).fetchone()[0]
        self.assertNotIn("stream", json.loads(meta_json))
        self.assertEqual(json.loads(meta_json)["wall_ms"], 5)
        # Lookup helpers agree with the file on disk; bad ids are inert.
        self.assertTrue(self.state.known_game(unit["game_id"]))
        self.assertEqual(self.state.game_stream_file(unit["game_id"]), p)
        self.assertFalse(self.state.known_game("../../etc/passwd"))
        self.assertFalse(self.state.known_game("bad..id"))
        self.assertIsNone(self.state.game_stream_file("../../etc/passwd"))

    def test_oversized_stream_skipped_result_still_accepted(self):
        unit = self._lease_one()
        out = self.state.submit_result(
            unit["game_id"], "client-a", self.fake_row(unit),
            metadata={"stream": "x" * (STREAM_MAX_BYTES + 1)})
        self.assertTrue(out["accepted"])
        p = self.state.data_dir / "streams" / f"{unit['game_id']}.jsonl"
        self.assertFalse(p.is_file())
        self.assertIsNone(self.state.game_stream_file(unit["game_id"]))

    def test_no_stream_means_no_file(self):
        unit = self._lease_one()
        self.state.submit_result(unit["game_id"], "client-a", self.fake_row(unit))
        self.assertTrue(self.state.known_game(unit["game_id"]))
        self.assertIsNone(self.state.game_stream_file(unit["game_id"]))

    def test_read_falls_back_if_plain_file_is_compressed_during_lookup(self):
        unit = self._lease_one()
        gid = unit["game_id"]
        directory = self.state.data_dir / "streams"
        directory.mkdir(parents=True, exist_ok=True)
        plain = directory / f"{gid}.jsonl"
        plain.write_text(STREAM_TEXT)
        original_read = Path.read_bytes

        def move_then_read(path):
            if path == plain:
                with gzip.open(directory / f"{gid}.jsonl.gz", "wt") as stream:
                    stream.write(STREAM_TEXT)
                plain.unlink()
            return original_read(path)

        with patch.object(Path, "read_bytes", move_then_read):
            self.assertEqual(self.state.read_game_stream(gid), STREAM_TEXT.encode())


class TestCandidateStreamLinks(CoreFixture):
    """The candidate API links each game row to its work unit + stream state."""

    def test_unit_game_id_and_has_stream(self):
        self.state.create_epoch(self.small_config(population=2, games_per_matchup=2))
        units = self.state.assign_work("client-a", 4)
        by_cand = {}
        for u in units:
            by_cand.setdefault(u["candidate"], []).append(u)
        cand_name, cand_units = next(iter(by_cand.items()))
        u1, u2 = cand_units[0], cand_units[1]
        # First game: with a stream. Second: without.
        self.state.submit_result(u1["game_id"], "client-a", self.fake_row(u1),
                                 metadata={"stream": STREAM_TEXT})
        self.state.submit_result(u2["game_id"], "client-a", self.fake_row(u2))
        cand_id = self.state.conn.execute(
            "SELECT cand_id FROM candidates WHERE name=? LIMIT 1",
            (cand_name,)).fetchone()[0]
        d = admin_api.candidate(self.state, cand_id)
        self.assertGreaterEqual(len(d["games"]), 2)
        g1 = next(g for g in d["games"] if g["unit_game_id"] == u1["game_id"])
        g2 = next(g for g in d["games"] if g["unit_game_id"] == u2["game_id"])
        self.assertTrue(g1["has_stream"])
        self.assertFalse(g2["has_stream"])
        # Every game row carries the link fields.
        for g in d["games"]:
            self.assertIn("unit_game_id", g)
            self.assertIn("has_stream", g)


class TestAttachStreams(unittest.TestCase):
    """The client-side helper attaches existing, in-cap streams only."""

    def test_attach_streams(self):
        import client as client_mod
        with tempfile.TemporaryDirectory() as td:
            gd = Path(td)
            (gd / "g1.jsonl").write_text('{"type":"meta"}\n')
            (gd / "big.jsonl").write_text("x" * (client_mod.STREAM_MAX_BYTES + 1))
            results = [
                {"game_id": "g1", "row": "r", "metadata": {}},
                {"game_id": "missing", "row": "r", "metadata": {}},
                {"game_id": "big", "row": "r", "metadata": {}},
            ]
            n = client_mod.attach_streams(results, gd)
            self.assertEqual(n, 1)
            self.assertEqual(results[0]["metadata"]["stream"], '{"type":"meta"}\n')
            self.assertNotIn("stream", results[1]["metadata"])
            self.assertNotIn("stream", results[2]["metadata"])


class TestMatchViewHttp(_ServerFixture, unittest.TestCase):
    """The stream endpoint: auth tiers, 404 taxonomy, traversal, serving."""

    def _setup_one_game(self):
        status, created = self._post("/api/epochs", {
            "seed_decks": self.seeds, "pool": self.pool,
            "population": 1, "games_per_matchup": 1, "max_generations": 1,
        })
        self.assertEqual(status, 200, created)
        status, work = self._post("/api/work", {"client_id": "c1", "capacity": 1})
        self.assertEqual(status, 200)
        unit = work["games"][0]
        status, body = self._post("/api/results", {
            "client_id": "c1",
            "results": [{"game_id": unit["game_id"], "row": fake_row(unit),
                         "metadata": {"stream": STREAM_TEXT}}],
        })
        self.assertEqual(status, 200, body)
        self.assertIn(unit["game_id"], body["accepted"])
        return unit["game_id"]

    def test_stream_endpoint_auth_and_serving(self):
        gid = self._setup_one_game()
        path = f"/admin/api/game/{gid}/stream"
        # The universal gate: no / bad credential -> 401 before anything else.
        for token in (None, "wrong"):
            status, _, _ = self._get_raw(path, token=token)
            self.assertEqual(status, 401, f"token={token}")
        # Server token serves the exact stored stream.
        status, text, ctype = self._get_raw(path)
        self.assertEqual(status, 200)
        self.assertEqual(text, STREAM_TEXT)
        self.assertIn("application/x-ndjson", ctype)
        # An api key may read it (panel-read tier).
        status, body = self._post("/admin/api/keys", {"name": "viewer"})
        self.assertEqual(status, 200)
        key_token = body["key"]["token"]
        status, text, _ = self._get_raw(path, token=key_token)
        self.assertEqual(status, 200)
        self.assertEqual(text, STREAM_TEXT)

    def test_stream_endpoint_404s(self):
        gid = self._setup_one_game()
        path = f"/admin/api/game/{gid}/stream"
        # Unknown game (valid id shape, no unit).
        status, body, _ = self._get_raw("/admin/api/game/does-not-exist/stream")
        self.assertEqual(status, 404)
        self.assertIn("no such game", body)

        # Known game whose stream was never uploaded.
        status, work = self._post("/api/work", {"client_id": "c1", "capacity": 1})
        unit2 = work["games"][0]
        self.assertNotEqual(unit2["game_id"], gid)
        status, body = self._post("/api/results", {
            "client_id": "c1",
            "results": [{"game_id": unit2["game_id"], "row": fake_row(unit2)}],
        })
        self.assertEqual(status, 200, body)
        status, body, _ = self._get_raw(f"/admin/api/game/{unit2['game_id']}/stream")
        self.assertEqual(status, 404)
        self.assertIn("stream not available", body)
        # Malformed id (traversal attempt) is inert — rejected before the FS.
        status, body, _ = self._get_raw("/admin/api/game/..%2F..%2Fetc%2Fpasswd/stream")
        self.assertEqual(status, 404)
        self.assertIn("no such game", body)

    def test_plain_stream_remains_readable(self):
        gid = self._setup_one_game()
        directory = self.httpd.c2_state.data_dir / "streams"
        (directory / f"{gid}.jsonl.gz").unlink()
        (directory / f"{gid}.jsonl").write_text(STREAM_TEXT)
        status, text, ctype = self._get_raw(f"/admin/api/game/{gid}/stream")
        self.assertEqual((status, text), (200, STREAM_TEXT))
        self.assertIn("application/x-ndjson", ctype)

    def test_corrupt_compressed_stream_returns_404(self):
        gid = self._setup_one_game()
        directory = self.httpd.c2_state.data_dir / "streams"
        (directory / f"{gid}.jsonl.gz").write_bytes(b"not gzip")
        status, body, _ = self._get_raw(f"/admin/api/game/{gid}/stream")
        self.assertEqual(status, 404)
        self.assertIn("stream unreadable", body)
