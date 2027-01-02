#!/usr/bin/env python3
"""
Command-and-control server: HTTP shell over `c2_core.C2State`.

Auth (when the server was started with `--token` / `$C2_TOKEN`; with no token
everything stays open, local/test mode):
  * every API request must present a valid credential in X-C2-Token — the
    server token or an unrevoked api key. Missing or bad credentials get an
    immediate 401, before any other evaluation. GET /admin (the panel page
    and its assets) is the only public route.
  * the server token is the admin credential — it works everywhere.
  * an api key (`c2k_…`, managed via /admin/api/keys) is a donor credential,
    not a per-machine binding: any client_id may present any key, and one
    key may be shared by many machines. Keys serve the worker endpoints and
    read-only panel data; api-key management and epoch mutations reject them
    with 403.

Backpressure (not faults): worker endpoints throttle each client_id's request
rate with a token bucket (429 + Retry-After when exceeded — a misconfigured
or abusive fleet must not be served into a DB stall), and a residual
database-lock wait surfaces as 503 + Retry-After. Clients already treat both
as transient and retry on their next poll.

Endpoints (all JSON):

  Worker endpoints (server token or api key):
  POST /api/register    {client_id, capacity, engine_commit?, info?}
  POST /api/heartbeat   {client_id, capacity, engine_commit?, info?}
  POST /api/work        {client_id, capacity}      -> {games: [...], lease_sec}
  POST /api/renew       {client_id, game_ids: [...]}  -> {renewed}
  POST /api/fail        {client_id, failures: [{game_id, error}]}  -> {recorded}
  POST /api/release     {client_id, game_ids: [...]}  -> {released}  (requeue
         unfinished games without counting the attempt)
  POST /api/results     {client_id, results: [{game_id, row, metadata?}, ...]}
  GET  /api/health      -> queue summary + client count
  GET  /api/epochs      -> {epochs: [...]}
  GET  /api/epochs/<id> -> epoch status + queue counts

  User-match endpoints (server token or api key — api keys may submit):
  POST /api/decks           {name, dck|cards}     -> {deck}  (store a decklist)
  GET  /api/decks                                   -> {decks: [...]}
  GET  /api/epochs/<id>/decks                       -> {candidates: [...]}  (epoch picker source)
  POST /api/matches         {games, deck_a, deck_b} -> {match}  (1..1000 games;
         each side {upload_id} | {epoch_id, candidate} | {name, cards})
  GET  /api/matches                                   -> {matches: [...]}  (all keys)
  GET  /api/matches/<id>                              -> {match + per-game record}
  POST /api/matches/<id>/cancel                       -> {match}  (creator key or server token)
  POST /api/matches/<id>/extend {games}               -> {match}  (completed user match;
                                                         creator key or server token; 1000 total)

  Read-only panel data (server token or api key):
  GET  /admin/api/session                 -> {admin, credential, key_name}
  GET  /admin/api/overview               -> epochs + progress + clients + queue
  GET  /admin/api/epoch/<id>             -> one epoch: config, per-generation
                                            progress + fitness, champion track
  GET  /admin/api/run/<run_id>/lineage   -> every candidate with parent links
  GET  /admin/api/candidate/<cand_id>    -> decklist, per-game record, family
  GET  /admin/api/pool_insights          -> pool deck composition and epoch/history results
  GET  /admin/api/game/<game_id>/stream  -> the game's jsonl action stream
         (raw ndjson; 404 when the game is unknown or its stream was not
         uploaded — the panel's match view replays these)
  GET  /admin/api/leaderboard            -> {leaderboard: [...]}  (per-key
         contribution stats, ranked, each with its workers nested)
  GET  /admin/api/favorites              -> {favorites: [...]}  (starred decks,
         most recently touched first)

  Admin endpoints (server token only — api keys get 403):
  POST /api/epochs      <EpochConfig fields>       -> {epoch_id, run_id, run_dir}
  POST /api/epochs/<id>/stop -> {ok, status}
  POST /admin/api/epochs/<id>/breed_params {params: {...}}
                                       -> {ok, breed_params}  (merge breeding
         knobs into a running epoch: epsilon, epsilon_floor, shrink,
         shrink_games, explore, exploit_top, one_child_per_cell; null removes
         a key; applies from the next breeding)
  POST /admin/api/epochs/<id>/rename {name} -> {ok, name}
  GET  /admin/api/epoch_options     -> {deck_files, defaults, breed_strategies}
          (server token only; source for the panel's new-epoch form)
  POST /admin/api/epochs/<id>/pause|resume -> {ok, paused}  (stop or restart
         leasing a running epoch's games; leased games still finish)
  POST /admin/api/epochs/<id>/recover  -> {ok, requeued, reopened_matchups}
         (requeue the current generation's timed-out, looping and lease-expired
         games, and reopen the matchups they stopped; optional
         {retry_failed: true} also resets and requeues failed games with unchanged inputs)
  POST /admin/api/candidate/<id>/note {nickname?, favorite?}
                                       -> {note}  (panel rename/star; either
         field optional — empty nickname clears it)
  GET  /admin/api/keys                       -> {keys: [...]}
  POST /admin/api/keys          {name}       -> {key}   (token in the response)
  POST /admin/api/keys/<id>/revoke           -> {key}
  POST /admin/api/keys/<id>/restore          -> {key}
  POST /admin/api/keys/<id>/delete           -> {ok, deleted}  (revoked only)
  POST /admin/api/keys/<id>/rename  {name}   -> {key}

  Public (no credential):
  GET  /admin                            -> the panel page (admin.html)

A background thread runs `C2State.tick()` every `--tick-sec` seconds: expired
leases go back to the queue and completed generations advance the epoch.

Run locally:
  python3 tools/distributed/c2_server.py --db runs/c2.db --data-dir runs \\
      --vectors vectors --engine ../argentum-engine --oracle reports/.../oracle-cards.jsonl.gz
Run in Docker: see distributed/docker/docker-compose.yml (paths arrive as env vars).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs

import admin_api
import purge_epochs
from c2_core import C2Error, C2State, EpochConfig, activity_hours, parse_dck_text

EPOCH_CONFIG_FIELDS = {
    f for f in EpochConfig.__dataclass_fields__
}

_ADMIN_HTML: str | None = None

#: Consecutive lock-failed ticks before the watchdog exits for a restart.
LOCK_STALL_EXIT_AFTER = 20

#: Per-client token bucket for the worker endpoints. Legit clients poll every
#: few seconds and burst at most their capacity in results; anything far above
#: that is a misconfigured or abusive client (seen 2026-12-29: an outside
#: fleet of containers poll-hardened into a database-lock stall) and gets
#: throttled instead of served into the DB. Generous enough that no sane
#: configuration trips it.
_WORKER_RATE_PER_SEC = 20.0
_WORKER_RATE_BURST = 256


class _TokenBucket:
    """Keyed token bucket: `allow(key)` charges one token, refilling at a
    constant rate up to a burst ceiling. Thread-safe; prunes idle keys."""

    def __init__(self, rate: float, burst: int):
        self.rate = rate
        self.burst = float(burst)
        self._lock = threading.Lock()
        self._tokens: dict[str, float] = {}
        self._last: dict[str, float] = {}

    def allow(self, key: str, n: float = 1.0) -> bool:
        now = time.monotonic()
        with self._lock:
            if len(self._last) > 1024:
                cutoff = now - 3600.0
                for k in [k for k, t in self._last.items() if t < cutoff]:
                    self._last.pop(k, None)
                    self._tokens.pop(k, None)
            last = self._last.get(key, now)
            tokens = min(self.burst, self._tokens.get(key, self.burst)
                         + (now - last) * self.rate)
            self._last[key] = now
            if tokens >= n:
                self._tokens[key] = tokens - n
                return True
            self._tokens[key] = tokens
            return False


WORKER_BUCKET = _TokenBucket(_WORKER_RATE_PER_SEC, _WORKER_RATE_BURST)


def _admin_html() -> str:
    """The panel page, read once and cached (it ships next to this file)."""
    global _ADMIN_HTML
    if _ADMIN_HTML is None:
        _ADMIN_HTML = (Path(__file__).resolve().parent / "admin.html").read_text()
    return _ADMIN_HTML


def _env_paths(defaults: dict) -> dict:
    """Resolve optional paths from env (container) or args (local), defaulting to the
    local-repo layout so the server also runs bare-metal for tests."""
    out = {}
    for key, (env, argname, default) in defaults.items():
        val = os.environ.get(env) or argname or default
        out[key] = Path(val) if val else None
    return out


class Handler(BaseHTTPRequestHandler):
    server_version = "c2/1.0"
    state: C2State
    token: str | None = None
    required_engine_commit: str | None = None
    auth_key: dict | None = None   # set per-request by _authenticate when a key is used
    is_admin: bool = False         # set per-request by _authenticate

    # -- plumbing ---------------------------------------------------------------

    def log_message(self, fmt, *args):  # quieter, one line per request
        print(f"[c2] {self.address_string()} {fmt % args}", flush=True)

    def _send(self, code: int, obj: dict, headers: dict | None = None) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, code: int, html: str) -> None:
        body = html.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_text(self, code: int, text: str, ctype: str) -> None:
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise C2Error("empty body")
        try:
            obj = json.loads(self.rfile.read(length))
        except json.JSONDecodeError as exc:
            raise C2Error(f"bad JSON: {exc}")
        if not isinstance(obj, dict):
            raise C2Error("body must be a JSON object")
        return obj

    def _authenticate(self, admin: bool = False) -> None:
        """Credential gate + tiered authorization. Every API request must
        present the server token or a valid, unrevoked api key in
        X-C2-Token — a missing or bad credential is an immediate 401, before
        any other evaluation. Tiers: api keys serve the worker endpoints and
        read-only panel data; endpoints marked admin=True (api-key
        management, epoch mutations) reject keys with 403. With no server
        token configured everything stays open (local/test mode)."""
        self.auth_key = None
        self.is_admin = False
        if not self.token:
            self.is_admin = True  # open mode: no credentials exist
            return
        provided = self.headers.get("X-C2-Token")
        if not provided:
            raise C2Error("missing X-C2-Token", 401)
        if provided == self.token:
            self.is_admin = True
            return
        key = self.state.authenticate_api_key(provided)
        if key is None:
            raise C2Error("bad X-C2-Token", 401)
        if admin:
            raise C2Error("api keys cannot access admin endpoints", 403)
        self.auth_key = key

    def _guarded(self, fn, admin: bool = False) -> None:
        try:
            self._authenticate(admin)
            fn()
        except C2Error as exc:
            self._send(exc.status, {"error": str(exc)},
                       headers={"Retry-After": "1"} if exc.status == 429 else None)
        except sqlite3.OperationalError as exc:
            # A residual lock wait (an external holder, or a future bug) is
            # backpressure, not a server fault: tell the client to retry
            # later instead of surfacing a 500 it may not retry.
            if "database is locked" in str(exc):
                self._send(503, {"error": "database busy — retry shortly"},
                           headers={"Retry-After": "2"})
            else:
                self._send(500, {"error": f"internal: {exc}"})
        except Exception as exc:  # pragma: no cover - safety net
            self._send(500, {"error": f"internal: {exc}"})

    def _note_use(self, client_id) -> None:
        """Panel bookkeeping for key usage — best effort, never fails a request."""
        if self.auth_key:
            try:
                self.state.record_key_use(self.auth_key["key_id"], client_id)
            except Exception:  # pragma: no cover
                pass

    # -- routes -------------------------------------------------------------------

    def _activity_hours(self) -> int:
        query = parse_qs(self.path.partition("?")[2], keep_blank_values=True)
        try:
            hours = int(query.get("hours", ["0"])[0])
        except ValueError:
            raise C2Error("hours must be 0 (all time), 1, 24, 168, or 720") from None
        return activity_hours(hours)

    def do_GET(self):
        path = self.path.split("?")[0].rstrip("/") or "/"
        if path == "/api/health":
            self._guarded(lambda: self._send(
                200, {"ok": True, **self.state.queue_summary()}))
            return
        if path == "/api/epochs":
            self._guarded(lambda: self._send(200, {"epochs": self.state.list_epochs()}))
            return
        if path.startswith("/api/epochs/"):
            parts = path.split("/")
            if len(parts) == 4 and parts[3].isdigit():
                def _epoch(ident=int(parts[3])):
                    epoch = self.state.epoch(ident)
                    if epoch is None:
                        self._send(404, {"error": "no such epoch"})
                    else:
                        self._send(200, epoch)
                self._guarded(_epoch)
                return
        if path == "/api/decks":
            self._guarded(lambda: self._send(200, {"decks": self.state.list_decks()}))
            return
        if path == "/api/matches":
            self._guarded(lambda: self._send(200, {"matches": self.state.list_matches()}))
            return
        if path.startswith("/api/matches/"):
            ident = path.rsplit("/", 1)[1]
            if ident.isdigit():
                self._guarded(lambda mid=int(ident):
                              self._send(200, {"match": self.state.match_detail(mid)}))
                return
        if path.startswith("/api/epochs/") and path.endswith("/decks"):
            ident = path.split("/")[3]
            if ident.isdigit():
                self._guarded(lambda eid=int(ident):
                              self._send(200, {"candidates": self.state.epoch_deck_list(eid)}))
                return
        # -- admin panel ------------------------------------------------------
        if path == "/admin":
            try:
                self._send_html(200, _admin_html())
            except OSError as exc:
                self._send(500, {"error": f"admin.html unreadable: {exc}"})
            return
        if path == "/admin/api/session":
            self._guarded(lambda: self._send(200, {
                "admin": self.is_admin,
                "credential": "server-token" if self.is_admin else "api-key",
                "key_name": self.auth_key["name"] if self.auth_key else None,
            }))
            return
        if path == "/admin/api/keys":
            self._guarded(lambda: self._send(200, {"keys": self.state.list_api_keys()}),
                          admin=True)
            return
        if path == "/admin/api/leaderboard":
            def leaderboard():
                hours = self._activity_hours()
                self._send(200, {"hours": hours, "leaderboard": self.state.leaderboard(hours)})
            self._guarded(leaderboard)
            return
        if path == "/admin/api/favorites":
            self._guarded(lambda: self._send(200, admin_api.favorites(self.state)))
            return
        if path == "/admin/api/overview":
            self._guarded(lambda: self._send(200, admin_api.overview(self.state)))
            return
        if path == "/admin/api/feed":
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            limit = 100
            for kv in qs.split("&"):
                if kv.startswith("limit="):
                    try:
                        limit = int(kv[6:])
                    except ValueError:
                        pass
            self._guarded(lambda l=limit:
                          self._send(200, admin_api.recent_feed(self.state, l)))
            return
        if path == "/admin/api/feed_series":
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            hours = 1
            for kv in qs.split("&"):
                if kv.startswith("hours="):
                    try:
                        hours = int(kv[6:])
                    except ValueError:
                        pass
            self._guarded(lambda h=hours:
                          self._send(200, admin_api.feed_series(self.state, h)))
            return
        if path == "/admin/api/pool_deck":
            qs = parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
            try:
                epoch_id = int((qs.get("epoch") or [""])[0])
            except ValueError:
                self._send(400, {"error": "epoch must be an integer"})
                return
            ref = (qs.get("ref") or [""])[0]
            self._guarded(lambda e=epoch_id, r=ref:
                          self._send(200, admin_api.pool_deck(self.state, e, r)))
            return
        if path == "/admin/api/pool_insights":
            qs = parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
            try:
                epoch_id = int((qs.get("epoch") or [""])[0])
            except ValueError:
                self._send(400, {"error": "epoch must be an integer"})
                return
            ref = (qs.get("ref") or [""])[0]
            scope = (qs.get("scope") or ["epoch"])[0]
            if scope not in ("epoch", "history"):
                self._send(400, {"error": "scope must be epoch or history"})
                return
            self._guarded(lambda e=epoch_id, r=ref:
                          self._send(200, admin_api.pool_deck_history(self.state, e, r)
                                     if scope == "history" else
                                     admin_api.pool_deck_insights(self.state, e, r)))
            return
        if path == "/admin/api/deck_analytics":
            qs = parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
            try:
                epoch_id = int((qs.get("epoch") or [""])[0])
                cand_id = int((qs.get("cand") or [""])[0])
            except ValueError:
                self._send(400, {"error": "epoch and cand must be integers"})
                return
            self._guarded(lambda e=epoch_id, c=cand_id: self._send(
                200, admin_api.deck_analytics(self.state, e, c)))
            return
        if path == "/admin/api/nearest_decks":
            qs = parse_qs(self.path.split("?", 1)[1]) if "?" in self.path else {}
            try:
                epoch_id = int((qs.get("epoch") or [""])[0])
                raw_cand = (qs.get("cand") or [""])[0]
                ref = (qs.get("ref") or [None])[0]
                if bool(raw_cand) == bool(ref):
                    raise ValueError
                cand_id = int(raw_cand) if raw_cand else None
                k = int((qs.get("k") or ["5"])[0])
            except ValueError:
                self._send(400, {"error": "epoch/k and cand must be integers; provide cand or ref"})
                return
            self._guarded(lambda e=epoch_id, c=cand_id, kk=k, r=ref: self._send(
                200, admin_api.nearest_decks(self.state, e, c, kk, ref=r)))
            return
        if path == "/admin/api/card_types":
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            names = parse_qs(qs).get("names", [])[:2000]
            self._guarded(lambda ns=names:
                          self._send(200, {"types": admin_api.card_types(self.state, ns)}))
            return
        if path == "/admin/api/ref_names":
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            vals = parse_qs(qs).get("epoch", [])
            eid = int(vals[0]) if vals and vals[0].isdigit() else -1
            self._guarded(lambda e=eid:
                          self._send(200, {"names": admin_api.ref_names(self.state, e)}))
            return
        if path == "/admin/api/candidate_list":
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            vals = parse_qs(qs).get("epoch", [])
            eid = int(vals[0]) if vals and vals[0].isdigit() else -1
            self._guarded(lambda e=eid:
                          self._send(200, admin_api.candidate_list(self.state, e)))
            return
        if path == "/admin/api/compare":
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            qp = parse_qs(qs)
            vals = [qp.get("epoch", [""])[0], qp.get("a", [""])[0], qp.get("b", [""])[0]]
            if all(v.isdigit() for v in vals):
                e, ca, cb = (int(v) for v in vals)
                self._guarded(lambda: self._send(
                    200, admin_api.compare(self.state, e, ca, cb)))
            else:
                self._guarded(lambda: self._send(
                    400, {"error": "compare needs epoch, a, b (integers)"}))
            return
        if path == "/admin/api/card_usage":
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            vals = parse_qs(qs).get("epoch", [])
            eid = int(vals[0]) if vals and vals[0].isdigit() else -1
            self._guarded(lambda e=eid:
                          self._send(200, admin_api.card_usage(self.state, e)))
            return
        if path == "/admin/api/evaluations":
            self._guarded(lambda:
                          self._send(200, {"evaluations": self.state.evaluations()}))
            return
        if path == "/admin/api/tournaments":
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            vals = parse_qs(qs).get("epoch", [])
            eid = int(vals[0]) if vals and vals[0].isdigit() else None
            self._guarded(lambda e=eid:
                          self._send(200, {"tournaments": self.state.tournaments(e)}))
            return
        if path == "/admin/api/holdout":
            qs = self.path.split("?", 1)[1] if "?" in self.path else ""
            vals = parse_qs(qs).get("epoch", [])
            eid = int(vals[0]) if vals and vals[0].isdigit() else None
            if eid is None:
                self._send(400, {"error": "holdout needs ?epoch=<id>"})
                return
            self._guarded(lambda e=eid:
                          self._send(200, self.state.holdout_status(e)))
            return
        if path.startswith("/admin/api/epochs/") and path.endswith("/delete"):
            self._guarded(lambda: self._handle_delete_epoch(preview=True),
                          admin=True)
            return
        if path == "/admin/api/epoch_options":
            self._guarded(lambda: self._send(200, admin_api.epoch_options(self.state)), admin=True)
            return
        if path.startswith("/admin/api/epoch/"):
            ident = path.rsplit("/", 1)[1]
            if ident.isdigit():
                self._guarded(lambda i=int(ident):
                              self._send(200, admin_api.epoch_detail(
                                  self.state, i, self._activity_hours())))
                return
        if path.startswith("/admin/api/run/") and path.endswith("/lineage"):
            ident = path.split("/")[4]
            if ident.isdigit():
                self._guarded(lambda i=int(ident):
                              self._send(200, admin_api.lineage(self.state, i)))
                return
        if path.startswith("/admin/api/candidate/"):
            ident = path.rsplit("/", 1)[1]
            if ident.isdigit():
                self._guarded(lambda i=int(ident):
                              self._send(200, admin_api.candidate(self.state, i)))
                return
        if path.startswith("/admin/api/game/") and path.endswith("/stream"):
            game_id = path[len("/admin/api/game/"):-len("/stream")]
            def _stream(gid=game_id):
                if not self.state.known_game(gid):
                    self._send(404, {"error": f"no such game {gid!r}"})
                    return
                try:
                    data = self.state.read_game_stream(gid)
                except (OSError, EOFError, zlib.error):
                    self._send(404, {"error": "stream unreadable"})
                    return
                if data is None:
                    self._send(404, {"error": "stream not available for this game"})
                    return
                self._send_text(200, data.decode("utf-8", "replace"),
                                "application/x-ndjson; charset=utf-8")
            self._guarded(_stream)
            return
        self._guarded(lambda: self._send(404, {"error": f"no route {path}"}))

    def do_POST(self):
        path = self.path.split("?")[0].rstrip("/") or "/"

        if path == "/api/register":
            self._guarded(self._handle_register)
        elif path == "/api/heartbeat":
            self._guarded(self._handle_register)
        elif path == "/api/work":
            self._guarded(self._handle_work)
        elif path == "/api/renew":
            self._guarded(self._handle_renew)
        elif path == "/api/release":
            self._guarded(self._handle_release)
        elif path == "/api/fail":
            self._guarded(self._handle_fail)
        elif path == "/api/results":
            self._guarded(self._handle_results)
        elif path == "/api/decks":
            self._guarded(self._handle_upload_deck)
        elif path == "/api/matches":
            self._guarded(self._handle_create_match)
        elif path.startswith("/api/matches/") and path.endswith("/cancel"):
            self._guarded(self._handle_cancel_match)
        elif path.startswith("/api/matches/") and path.endswith("/extend"):
            self._guarded(self._handle_extend_match)
        elif path == "/api/epochs":
            self._guarded(self._handle_create_epoch, admin=True)
        elif path == "/admin/api/evaluate_deck":
            self._guarded(self._handle_evaluate_deck, admin=True)
        elif path == "/admin/api/tournaments":
            self._guarded(self._handle_create_tournament, admin=True)
        elif path == "/admin/api/holdout":
            self._guarded(self._handle_create_holdout, admin=True)
        elif path.startswith("/api/epochs/") and path.endswith("/stop"):
            self._guarded(self._handle_stop_epoch, admin=True)
        elif path.startswith("/admin/api/epochs/") and path.endswith("/breed_params"):
            self._guarded(self._handle_breed_params, admin=True)
        elif path.startswith("/admin/api/epochs/") and path.endswith("/effort"):
            self._guarded(self._handle_epoch_effort, admin=True)
        elif path.startswith("/admin/api/epochs/") and path.endswith("/rename"):
            self._guarded(self._handle_rename_epoch, admin=True)
        elif path.startswith("/admin/api/epochs/") and path.endswith("/delete"):
            self._guarded(self._handle_delete_epoch, admin=True)
        elif path.startswith("/admin/api/epochs/") and path.endswith("/recover"):
            self._guarded(self._handle_recover_games, admin=True)
        elif path.startswith("/admin/api/epochs/") and path.endswith(("/pause", "/resume")):
            paused = path.endswith("/pause")
            self._guarded(lambda: self._handle_pause_epoch(paused), admin=True)
        elif path == "/admin/api/keys":
            self._guarded(self._handle_create_key, admin=True)
        elif path.startswith("/admin/api/keys/") and path.rsplit("/", 1)[1] in (
                "revoke", "restore", "rename", "delete"):
            action = path.rsplit("/", 1)[1]
            self._guarded(lambda: self._handle_key_action(action), admin=True)
        elif path.startswith("/admin/api/candidate/") and path.endswith("/note"):
            self._guarded(self._handle_candidate_note, admin=True)
        else:
            self._guarded(lambda: self._send(404, {"error": f"no route {path}"}))

    # -- handlers -------------------------------------------------------------------

    def _handle_register(self):
        body = self._read_json()
        client_id = body.get("client_id")
        capacity = body.get("capacity")
        if not client_id or not isinstance(capacity, int) or capacity < 1:
            raise C2Error("client_id and a positive integer capacity are required")
        if not WORKER_BUCKET.allow(str(client_id)):
            raise C2Error("client rate limit exceeded", 429)
        self._note_use(client_id)
        result = self.state.heartbeat(client_id, capacity, body.get("engine_commit"),
                                      body.get("info"))
        self._send(200, result)

    def _handle_work(self):
        body = self._read_json()
        client_id = body.get("client_id")
        capacity = body.get("capacity")
        if not client_id or not isinstance(capacity, int) or capacity < 1:
            raise C2Error("client_id and a positive integer capacity are required")
        if not WORKER_BUCKET.allow(str(client_id)):
            raise C2Error("client rate limit exceeded", 429)
        if self.required_engine_commit and not _matches_engine_commit(
                self.required_engine_commit, body.get("engine_commit")):
            raise C2Error("engine_commit differs from the pinned queue revision", 409)
        self._note_use(client_id)
        self.state.heartbeat(client_id, capacity, body.get("engine_commit"), body.get("info"))
        key_id = self.auth_key["key_id"] if self.auth_key else None
        games = self.state.assign_work(client_id, capacity, key_id=key_id,
                                       replay_version=body.get("replay_version"))
        self._send(200, {"games": games, "lease_sec": self.state.LEASE_SEC})

    def _handle_renew(self):
        body = self._read_json()
        client_id = body.get("client_id")
        game_ids = body.get("game_ids")
        if not client_id or not isinstance(game_ids, list):
            raise C2Error("client_id and a game_ids list are required")
        if not WORKER_BUCKET.allow(str(client_id)):
            raise C2Error("client rate limit exceeded", 429)
        self._note_use(client_id)
        renewed = self.state.renew_leases(client_id, [str(g) for g in game_ids])
        self._send(200, {"renewed": renewed})

    def _handle_release(self):
        body = self._read_json()
        client_id = body.get("client_id")
        game_ids = body.get("game_ids")

        if not client_id or not isinstance(game_ids, list):
            raise C2Error("client_id and a game_ids list are required")

        if not WORKER_BUCKET.allow(str(client_id)):
            raise C2Error("client rate limit exceeded", 429)

        self._note_use(client_id)
        released = self.state.release_leases(client_id, [str(g) for g in game_ids])
        self._send(200, {"released": released})

    def _handle_fail(self):
        body = self._read_json()
        client_id = body.get("client_id")
        failures = body.get("failures")

        if (not client_id or not isinstance(failures, list)
                or not all(isinstance(f, dict) for f in failures)):
            raise C2Error("client_id and a failures list are required")

        if not WORKER_BUCKET.allow(str(client_id)):
            raise C2Error("client rate limit exceeded", 429)

        self._note_use(client_id)
        recorded = self.state.fail_leases(
            client_id,
            [(str(f.get("game_id")), str(f.get("error"))) for f in failures])
        self._send(200, {"recorded": recorded})

    def _handle_results(self):
        body = self._read_json()
        client_id = body.get("client_id")
        results = body.get("results")
        if not client_id or not isinstance(results, list):
            raise C2Error("client_id and a results list are required")
        if not WORKER_BUCKET.allow(str(client_id)):
            raise C2Error("client rate limit exceeded", 429)
        self._note_use(client_id)
        accepted, rejected = [], []
        for entry in results:
            if not isinstance(entry, dict) or "game_id" not in entry or "row" not in entry:
                rejected.append({"game_id": entry.get("game_id") if isinstance(entry, dict) else None,
                                 "reason": "entry needs game_id and row"})
                continue
            metadata = entry.get("metadata")
            commit = metadata.get("engine_commit") if isinstance(metadata, dict) else None
            if self.required_engine_commit and not _matches_engine_commit(self.required_engine_commit, commit):
                rejected.append({"game_id": entry["game_id"],
                                 "reason": "engine_commit differs from the pinned queue revision"})
                continue
            try:
                outcome = self.state.submit_result(entry["game_id"], client_id,
                                                   entry["row"], metadata)
            except C2Error as exc:
                rejected.append({"game_id": entry["game_id"], "reason": str(exc)})
                continue
            if outcome["accepted"]:
                accepted.append(entry["game_id"])
            else:
                rejected.append({"game_id": entry["game_id"], "reason": outcome["reason"]})
        self._send(200, {"accepted": accepted, "rejected": rejected})

    def _handle_upload_deck(self):
        body = self._read_json()
        if "dck" in body:
            if not isinstance(body["dck"], str):
                raise C2Error("'dck' must be the .dck file's text")
            cards = parse_dck_text(body["dck"])
        elif "cards" in body:
            cards = body["cards"]
        else:
            raise C2Error("provide 'dck' (.dck text) or a 'cards' {name: count} map")
        key_id = self.auth_key["key_id"] if self.auth_key else None
        self._send(200, {"deck": self.state.upload_deck(key_id, body.get("name"), cards)})

    def _handle_create_match(self):
        body = self._read_json()
        key_id = self.auth_key["key_id"] if self.auth_key else None
        match = self.state.create_match(key_id, body.get("deck_a"),
                                        body.get("deck_b"), body.get("games"),
                                        effort=body.get("effort"),
                                        effort_version=body.get("effort_version"))
        self._send(200, {"match": match})

    def _handle_cancel_match(self):
        ident = self.path.split("?")[0].rstrip("/").split("/")[3]
        if not ident.isdigit():
            raise C2Error("bad match id", 404)
        key_id = self.auth_key["key_id"] if self.auth_key else None
        match = self.state.cancel_match(int(ident), key_id, self.is_admin)
        self._send(200, {"match": match})

    def _handle_extend_match(self):
        ident = self.path.split("?")[0].rstrip("/").split("/")[3]
        if not ident.isdigit():
            raise C2Error("bad match id", 404)
        body = self._read_json()
        key_id = self.auth_key["key_id"] if self.auth_key else None
        match = self.state.extend_match(int(ident), key_id, body.get("games"), self.is_admin)
        self._send(200, {"match": match})

    def _handle_evaluate_deck(self):
        body = self._read_json()
        deck_id = body.get("deck_id")
        dck = body.get("dck")
        name = str(body.get("name") or "").strip()
        if deck_id is not None:
            with self.state._lock:
                row = self.state.conn.execute(
                    "SELECT name, cards_json FROM user_decks WHERE deck_id=?",
                    (deck_id,)).fetchone()
            if row is None:
                raise C2Error(f"no such uploaded deck {deck_id}", 404)
            name, cards = row[0], json.loads(row[1])
            deck_id = int(deck_id)
        elif dck:
            cards = parse_dck_text(str(dck))
            if not name:
                raise C2Error("dck uploads need a name")
            deck_id = None
        else:
            raise C2Error("need deck_id (uploaded deck) or dck (decklist text)")
        ref_epoch_id = body.get("ref_epoch_id")
        if isinstance(ref_epoch_id, bool) or not isinstance(ref_epoch_id, int):
            raise C2Error("ref_epoch_id must be an integer")
        result = self.state.create_eval(
            name, cards, ref_epoch_id, body.get("games_per_matchup", 8), deck_id)
        self._send(200, {"eval": result})

    def _handle_create_holdout(self):
        body = self._read_json()
        epoch_id = body.get("epoch_id")
        if isinstance(epoch_id, bool) or not isinstance(epoch_id, int):
            raise C2Error("epoch_id must be an integer")
        result = self.state.create_holdout(
            epoch_id, body.get("top_n", 10), body.get("games", 4),
            body.get("decks", 8))
        self._send(200, {"holdout": result})

    def _handle_create_tournament(self):
        body = self._read_json()
        epoch_id = body.get("epoch_id")
        if isinstance(epoch_id, bool) or not isinstance(epoch_id, int):
            raise C2Error("epoch_id must be an integer")
        result = self.state.create_tournament(
            epoch_id, body.get("size", 16), body.get("games_per_match", 6))
        self._send(200, {"tournament": result})

    def _handle_create_epoch(self):
        body = self._read_json()
        unknown = set(body) - EPOCH_CONFIG_FIELDS
        if unknown:
            raise C2Error(f"unknown epoch fields: {', '.join(sorted(unknown))}")
        kwargs = {k: v for k, v in body.items() if k in EPOCH_CONFIG_FIELDS}
        if "seed_decks" in kwargs:
            kwargs["seed_decks"] = [str(p) for p in kwargs["seed_decks"]]
        if "pool" in kwargs:
            kwargs["pool"] = [str(p) for p in kwargs["pool"]]
        try:
            config = EpochConfig(**kwargs)
            config.validate()
        except (TypeError, ValueError) as exc:
            raise C2Error(f"bad epoch config: {exc}")
        result = self.state.create_epoch(config)
        self._send(200, result)

    def _handle_stop_epoch(self):
        epoch_id = int(self.path.split("/")[3])
        result = self.state.stop_epoch(epoch_id)
        self._send(200, result)

    def _handle_breed_params(self):
        try:
            epoch_id = int(self.path.split("?")[0].split("/")[4])
        except (ValueError, IndexError):
            raise C2Error("bad epoch id", 404)
        body = self._read_json()
        self._send(200, self.state.update_breed_params(epoch_id, body.get("params")))

    def _handle_epoch_effort(self):
        try:
            epoch_id = int(self.path.split("?")[0].split("/")[4])
        except (ValueError, IndexError):
            raise C2Error("bad epoch id", 404)
        body = self._read_json()
        self._send(200, self.state.set_epoch_effort(epoch_id, body.get("effort")))

    def _handle_recover_games(self):
        try:
            epoch_id = int(self.path.split("?")[0].split("/")[4])
        except (ValueError, IndexError):
            raise C2Error("bad epoch id", 404)
        body = self._read_json() if int(self.headers.get("Content-Length") or 0) > 0 else {}
        retry_failed = body.get("retry_failed", False)
        if not isinstance(retry_failed, bool):
            raise C2Error("retry_failed must be a boolean")

        self._send(200, self.state.recover_bad_games(epoch_id, retry_failed=retry_failed))

    def _handle_rename_epoch(self):
        try:
            epoch_id = int(self.path.split("?")[0].split("/")[4])
        except (ValueError, IndexError):
            raise C2Error("bad epoch id", 404)

        self._send(200, self.state.rename_epoch(epoch_id, self._read_json().get("name")))

    def _handle_pause_epoch(self, paused: bool):
        try:
            epoch_id = int(self.path.split("?")[0].split("/")[4])
        except (ValueError, IndexError):
            raise C2Error("bad epoch id", 404)

        self._send(200, self.state.set_epoch_paused(epoch_id, paused))

    def _handle_delete_epoch(self, preview: bool = False):
        """Delete one epoch and everything it owns; preview=True only counts.

        Reuses purge_epochs.purge (FK-safe order; refuses running epochs and
        runs shared with kept epochs). A real delete also removes the
        epoch's stream files and its run directory, best effort."""
        seg = self.path.split("?")[0].rstrip("/").split("/")
        try:
            epoch_id = int(seg[4])
        except (ValueError, IndexError):
            raise C2Error("bad epoch id", 404)
        # Filesystem targets must be captured before the rows go away.
        with self.state._lock:
            run_row = self.state.conn.execute(
                """SELECT r.run_dir FROM runs r
                   JOIN epochs e ON e.run_id = r.run_id
                   WHERE e.epoch_id=?""", (epoch_id,)).fetchone()
            game_ids = [g[0] for g in self.state.conn.execute(
                "SELECT game_id FROM work_units WHERE epoch_id=?",
                (epoch_id,))]
            try:
                counts = purge_epochs.purge(self.state.conn, [epoch_id],
                                            dry_run=preview,
                                            log=lambda *a: None)
            except ValueError as exc:
                raise C2Error(str(exc))
        if preview:
            self._send(200, {"preview": True, "epoch_id": epoch_id,
                             "counts": counts})
            return
        streams_removed = 0
        streams_dir = self.state.data_dir / "streams"
        if streams_dir.is_dir():
            for gid in game_ids:
                for suffix in (".jsonl", ".jsonl.gz"):
                    try:
                        (streams_dir / f"{gid}{suffix}").unlink()
                        streams_removed += 1
                    except OSError:
                        pass
        run_dir_removed = False
        if run_row and run_row[0]:
            rp = Path(run_row[0])
            try:
                if rp.is_dir() and rp.resolve().is_relative_to(
                        self.state.data_dir.resolve()):
                    shutil.rmtree(rp)
                    run_dir_removed = True
            except OSError:
                pass
        self._send(200, {"ok": True, "epoch_id": epoch_id, "counts": counts,
                         "streams_removed": streams_removed,
                         "run_dir_removed": run_dir_removed})

    def _handle_create_key(self):
        body = self._read_json()
        key = self.state.create_api_key(body.get("name"))
        self._send(200, {"key": key})

    def _handle_key_action(self, action: str):
        ident = self.path.split("/")[4]
        if not ident.isdigit():
            raise C2Error("bad key id", 404)
        key_id = int(ident)
        if action == "revoke":
            self._send(200, {"key": self.state.revoke_api_key(key_id)})
        elif action == "restore":
            self._send(200, {"key": self.state.restore_api_key(key_id)})
        elif action == "delete":
            self._send(200, self.state.delete_api_key(key_id))
        else:  # rename
            body = self._read_json()
            self._send(200, {"key": self.state.rename_api_key(key_id, body.get("name"))})

    def _handle_candidate_note(self):
        # /admin/api/candidate/<id>/note — panel annotation (nickname /
        # favorite) on one candidate. Admin-only: api keys stay read-only.
        ident = self.path.split("?")[0].rstrip("/").split("/")[4]
        if not ident.isdigit():
            raise C2Error("bad candidate id", 404)
        body = self._read_json()
        nickname = body.get("nickname")
        favorite = body.get("favorite")
        if nickname is not None and not isinstance(nickname, str):
            raise C2Error("nickname must be a string")
        if favorite is not None and not isinstance(favorite, bool):
            raise C2Error("favorite must be a boolean")
        note = self.state.set_candidate_note(int(ident), nickname, favorite)
        self._send(200, {"note": note})


def _load_card_list(path: str | None) -> set[str] | None:
    """An optional file of implemented card names (one per line) — the bare-metal
    and test alternative to rg-ing an engine checkout for them."""
    if not path:
        return None
    return {line.strip() for line in Path(path).read_text().splitlines() if line.strip()}


def _matches_engine_commit(expected: str, actual) -> bool:
    if not isinstance(actual, str) or not re.fullmatch(r"[0-9a-fA-F]{12,64}", actual):
        return False
    expected, actual = expected.lower(), actual.lower()
    return expected.startswith(actual) or actual.startswith(expected)


def build_server(args) -> ThreadingHTTPServer:
    required_commit = getattr(args, "required_engine_commit", None) or None
    if required_commit is not None and (
            not isinstance(required_commit, str) or not re.fullmatch(r"[0-9a-fA-F]{12,64}", required_commit)):
        raise ValueError("required engine commit must be 12-64 hexadecimal characters")

    paths = _env_paths({
        "vectors": ("C2_VECTORS", args.vectors, str(Path(__file__).resolve().parents[2] / "vectors")),
        "engine": ("C2_ENGINE", args.engine, None),
        "oracle": ("C2_ORACLE", args.oracle,
                   str(Path(__file__).resolve().parents[2] / "reports/scryfall-cache/oracle-cards.jsonl.gz")),
        "land_table": ("C2_LAND_TABLE", None,
                       str(Path(__file__).resolve().parents[2] / "reports/land_table.json")),
        "card_db": ("C2_CARD_DB", args.card_db,
                    str(Path(__file__).resolve().parents[2] / "card_database/atomic_cards.json")),
        "decks": ("C2_DECK_DIR", None,
                  "/deck_database" if Path("/deck_database").is_dir()
                  else str(Path(__file__).resolve().parents[2] / "deck_database")),
    })
    state = C2State(
        Path(args.db), Path(args.data_dir),
        vectors_dir=paths["vectors"], engine_root=paths["engine"], oracle_gz=paths["oracle"],
        land_table_cache=paths["land_table"], card_db_path=paths["card_db"],
        implemented_names=_load_card_list(getattr(args, "card_list", None)),
        lease_sec=args.lease_sec, max_attempts=args.max_attempts,
    )
    state.deck_dir = paths["decks"]
    handler = type("BoundHandler", (Handler,), {
        "state": state, "token": args.token, "required_engine_commit": required_commit,
    })
    httpd = ThreadingHTTPServer((args.host, args.port), handler)
    httpd.c2_state = state  # tests inject stub GA machinery through this

    def tick_loop():
        # Watchdog: a write lock held beyond busy_timeout fails every tick.
        # That state does not self-heal (seen 2026-12-13: a 4.5h stall with
        # reads fine and all writes 500ing), so after LOCK_STALL_EXIT_AFTER
        # consecutive lock failures, exit for the supervisor to restart —
        # SQLite WAL is crash-safe and expired leases requeue by themselves.
        lock_failures = 0
        while True:
            time.sleep(args.tick_sec)
            try:
                state.tick()
                lock_failures = 0
            except Exception as exc:  # keep the loop alive no matter what
                if "database is locked" in str(exc):
                    lock_failures += 1
                    print(f"[c2] tick error (lock {lock_failures}/"
                          f"{LOCK_STALL_EXIT_AFTER}): {exc}", flush=True)
                    if lock_failures >= LOCK_STALL_EXIT_AFTER:
                        print("[c2] FATAL: persistent database-lock stall — "
                              "exiting for supervisor restart", flush=True)
                        os._exit(1)
                else:
                    lock_failures = 0
                    print(f"[c2] tick error: {exc}", flush=True)

    threading.Thread(target=tick_loop, daemon=True, name="c2-tick").start()
    return httpd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--db", default=os.environ.get("C2_DB", "runs/c2.db"))
    ap.add_argument("--data-dir", default=os.environ.get("C2_DATA_DIR", "runs"),
                    help="artifact tree root (per-epoch dirs, champion decks)")
    ap.add_argument("--host", default=os.environ.get("C2_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("C2_PORT", "8080")))
    ap.add_argument("--token", default=os.environ.get("C2_TOKEN"),
                    help="shared token; required on mutating endpoints when set")
    ap.add_argument("--tick-sec", type=float, default=float(os.environ.get("C2_TICK_SEC", "15")))
    ap.add_argument("--lease-sec", type=float, default=float(os.environ.get("C2_LEASE_SEC", "600")))
    ap.add_argument("--max-attempts", type=int, default=int(os.environ.get("C2_MAX_ATTEMPTS", "3")))
    ap.add_argument("--required-engine-commit", default=os.environ.get("C2_REQUIRED_ENGINE_COMMIT"),
                    help="allow work and results only from this engine revision (12-64 hex characters)")
    ap.add_argument("--vectors", default=os.environ.get("C2_VECTORS"))
    ap.add_argument("--engine", default=os.environ.get("C2_ENGINE"),
                    help="engine checkout for implemented-card validation")
    ap.add_argument("--oracle", default=os.environ.get("C2_ORACLE"))
    ap.add_argument("--card-list", default=os.environ.get("C2_CARD_LIST"),
                    help="file of implemented card names (alternative to --engine)")
    ap.add_argument("--card-db", default=os.environ.get("C2_CARD_DB"),
                    help="atomic_cards.json for the solver / static gate (PLAN.md pipeline)")
    args = ap.parse_args()

    httpd = build_server(args)
    # Warm the admin work-stats caches before the first request lands: the
    # first build of each cache key is a full scan of the done units (seconds
    # under the server lock), and the epoch view is what users open first.
    # Best effort — a failure here only makes the first load slow.
    try:
        with httpd.c2_state._lock:
            admin_api._client_work_stats(httpd.c2_state)
            for (eid,) in httpd.c2_state.conn.execute(
                    "SELECT epoch_id FROM epochs WHERE status='running'"
                    ).fetchall():
                admin_api._client_work_stats(httpd.c2_state,
                                             " AND epoch_id=?", (eid,))
    except Exception:
        pass
    print(f"[c2] listening on {args.host}:{args.port}  db={args.db}  "
          f"token={'set' if args.token else 'NONE'}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()