"""Regression tests for the C2 database-lock pathology.

The server used to write through two SQLite connections: its own shared
`C2State.conn` plus a fresh `GARunDB` connection per GA write (per result
ingest, per generation advance, per breed). With WAL, a second connection
deadlocks against the first connection's open implicit write transaction —
the same thread holds both and can only commit one at a time — so the second
side's DDL/INSERT waited out the busy timeout and failed with "database is
locked". The failed write then left the first connection's transaction open
with a stale read snapshot, and every later write on it became an immediate
SQLITE_BUSY upgrade conflict: all writer endpoints 500ed while reads stayed
fine, until the tick watchdog restarted the process (seen 2026-12-13 as a
4.5h stall and 2026-12-29 under outside fleet load).

The fix: one shared connection for everything (`C2State._ga()`), lock errors
mapped to 503 + Retry-After, and a per-client token bucket on the worker
endpoints. These tests exercise the real paths and fail against the broken
version:

  * test_ga_writes_reuse_the_one_shared_connection — result submission must
    not open a second connection (and must still write the games rows).
  * test_open_transaction_does_not_block_ga_writes — the exact deadlock
    trigger: an uncommitted transaction on the main connection must not
    block the per-result ingest path (before the fix: 30s of "database is
    locked", then OperationalError).
  * test_lock_error_maps_to_503_with_retry_after — a residual lock wait is
    backpressure (503 + Retry-After), not a 500.
  * test_worker_rate_limit_returns_429 — a client polling far above any sane
    configuration gets throttled, not served into the DB.
"""

from __future__ import annotations

import json
import sqlite3
import sys
import unittest
import urllib.error
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import c2_core
import c2_server
from test_distributed import CoreFixture, _ServerFixture


class TestSingleConnection(CoreFixture):

    def test_ga_writes_reuse_the_one_shared_connection(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        units = self.state.assign_work("client-a", 8)
        self.assertGreaterEqual(len(units), 2)

        real_ga = c2_core.GARunDB
        built: list[bool] = []

        class CountingGARunDB(real_ga):
            def __init__(self, *a, **kw):
                # True = constructed with its own connection (the broken
                # per-call pattern); False = borrowed the shared one.
                built.append("conn" not in kw)
                super().__init__(*a, **kw)

        c2_core.GARunDB = CountingGARunDB
        try:
            for u in units[:2]:
                outcome = self.state.submit_result(
                    u["game_id"], "client-a", self.fake_row(u))
                self.assertTrue(outcome["accepted"], outcome)
        finally:
            c2_core.GARunDB = real_ga

        self.assertFalse(any(built),
                         f"{built.count(True)} per-call connection(s) opened "
                         f"during result submission — the server must write "
                         f"through its single shared connection")
        rows = self.state.conn.execute(
            "SELECT COUNT(*) FROM games WHERE run_id IN "
            "(SELECT run_id FROM epochs WHERE epoch_id=?)", (epoch_id,)).fetchone()[0]
        self.assertEqual(rows, 2)
        self.assertFalse(self.state.conn.in_transaction,
                         "a write path left a transaction open")

    def test_open_transaction_does_not_block_ga_writes(self):
        epoch_id = self.state.create_epoch(self.small_config())["epoch_id"]
        unit = self.state.assign_work("client-a", 1)[0]

        # Simulate the poison state: an uncommitted write transaction left
        # open on the main connection (failed writes never rolled back).
        self.state.conn.execute(
            "UPDATE meta SET value='dirty' WHERE key='schema_version'")
        self.assertTrue(self.state.conn.in_transaction)
        try:
            # The per-result ingest path must still work. Before the fix this
            # opened a second connection whose schema DDL waited out the busy
            # timeout on the open write transaction — same thread, deadlock —
            # and failed with "database is locked" after 30s.
            self.state._ingest_game(epoch_id, self.fake_row(unit), unit["game_id"])
        finally:
            if self.state.conn.in_transaction:
                self.state.conn.rollback()
        self.assertFalse(self.state.conn.in_transaction)
        self.assertEqual(self.state.conn.execute("SELECT COUNT(*) FROM games").fetchone()[0], 1)


class TestBackpressure(_ServerFixture, unittest.TestCase):

    def _post_h(self, path, body, token="secret-token"):
        """_post variant that also returns the response headers."""
        data = json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
                                     data=data, method="POST")
        req.add_header("Content-Type", "application/json")
        if token:
            req.add_header("X-C2-Token", token)
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                return resp.status, json.loads(resp.read()), dict(resp.headers)
        except urllib.error.HTTPError as exc:
            return exc.code, json.loads(exc.read()), dict(exc.headers)

    def test_lock_error_maps_to_503_with_retry_after(self):
        state = self.httpd.c2_state
        real_conn = state.conn

        class LockProxy:
            def execute(self, *a, **kw):
                raise sqlite3.OperationalError("database is locked")

            def __getattr__(self, name):
                return getattr(real_conn, name)

        state.conn = LockProxy()
        try:
            status, body, headers = self._post_h(
                "/api/heartbeat", {"client_id": "lock-probe", "capacity": 1})
        finally:
            state.conn = real_conn
        self.assertEqual(status, 503, body)
        self.assertIn("Retry-After", headers)

    def test_worker_rate_limit_returns_429(self):
        cid = f"ratelimit-{uuid.uuid4().hex[:8]}"
        statuses = []
        retry_after_seen = False
        for _ in range(int(c2_server._WORKER_RATE_BURST) + 40):
            status, body, headers = self._post_h(
                "/api/heartbeat", {"client_id": cid, "capacity": 1})
            statuses.append(status)
            if status == 429:
                retry_after_seen = "Retry-After" in headers
        self.assertIn(429, statuses,
                      "a client burst past the bucket ceiling was never "
                      "throttled")
        self.assertTrue(retry_after_seen, "429 responses lack Retry-After")


if __name__ == "__main__":
    unittest.main()