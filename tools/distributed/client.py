#!/usr/bin/env python3
"""
Distributed GA worker client: pull games, play them, submit results.

One client instance owns `capacity` parallel game slots, in one of two modes.

**Pool mode** (the default) keeps one engine JVM alive and starts the next game
the moment a slot frees up, from a small local backlog. `RefillPolicy` measures
how fast the slots finish games and sizes the backlog to last until the next
poll, so polls are few and large (each one takes the server's global lock)
without slots waiting for them. Results go out in small groups, and undelivered
ones reduce how much new work is leased. When the server fails, `ServerPacer`
holds everything back and feels its way in again. Finished games stay on disk
until the server confirms them, and are picked up after a restart. Needs an engine with feed mode (`MatchSeries.playFeed`).

**Batch mode** (the fallback for engines without it) runs one JVM per batch and
polls again when the whole batch is finished. Each poll cycle:

1. POST /api/work {client_id, capacity} — the server leases up to `capacity`
   pending units (FIFO). The response carries each game's two decks as
   card->count maps, its seed, agent and caps — no deck files needed locally.
2. Write the engine's batch spec (the format `MatchSeriesBenchmark` consumes
   via `-DmatchSeriesBatchSpec`) and run it: one JVM, `capacity` threads,
   per-game logs named by game id, results.csv appended.
3. A background thread heartbeats and renews the lease on the in-flight games
   every lease/3 seconds, so a batch longer than the lease is not requeued.
4. Parse results.csv, map each row back to its game_id by (bot-name pair,
   seed), and POST /api/results with metadata (wall time, engine commit)
   plus the game's jsonl action stream (the panel's match view plays these
   back). Units whose rows are missing (crash, timeout kill) are simply not
   submitted — their leases expire server-side and the work is redone.

In both modes, stopping the client (SIGTERM, as `docker stop` sends, or Ctrl-C)
hands unfinished games back with POST /api/release, which requeues them at once
without counting the attempt. A server without that endpoint lets the leases
expire instead.

Games the engine raises an error on are reported with POST /api/fail, so they
are not mistaken for a worker dropping out. A server without that endpoint
again lets the leases expire.

`--dry-run` swaps the engine for a deterministic fake: useful for testing the
client/server loop and the Docker wiring without the engine, and for CI.

Run:
  python3 tools/distributed/client.py --c2-url http://localhost:8080 \\
      --client-id worker-1 --capacity 8 --engine-dir ../argentum-engine
"""

from __future__ import annotations

import argparse
import csv
import fcntl
import io
import itertools
import json
import math
import os
import random
import shutil
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor, wait
from pathlib import Path

if __package__:
    from .replay_contract import VERSION as REPLAY_VERSION, validate_effort
else:
    from replay_contract import VERSION as REPLAY_VERSION, validate_effort

RESULT_FIELDS = [
    "matchup", "game", "seat0Bot", "seat1Bot", "seed", "winnerSeat", "winnerBot",
    "turns", "actions", "durationMs", "seat0Life", "seat1Life", "completed",
    "illegalCount", "drawReason", "exception", "actionStreamHash",
]

# Per-game jsonl action streams ride along with results so the panel's match
# view can replay them. Streams above this size are skipped (the result is
# still submitted) — a normal game logs a few hundred KB.
STREAM_MAX_BYTES = 5 * 1024 * 1024


def attach_streams(results: list[dict], games_dir: Path) -> int:
    """Attach each finished game's jsonl action stream to its result metadata.

    Missing or oversized files are skipped silently — the result itself is
    what matters; the stream only powers the panel's match view. Returns the
    number of streams attached.
    """
    attached = 0
    for r in results:
        try:
            f = Path(games_dir) / f"{r['game_id']}.jsonl"
            if not f.is_file():
                continue

            size = f.stat().st_size
            try:
                with f.open("rb") as source:
                    first = source.readline(256 * 1024)
                    source.seek(max(0, size - 64 * 1024))
                    last = source.read().splitlines()[-1]

                header, end = json.loads(first), json.loads(last)
                if (header.get("type") == "meta" and end.get("type") == "end"
                        and "replaySpec" in header):
                    r["metadata"].update({
                        "replaySpec": header["replaySpec"],
                        "replaySpecHash": header["replaySpecHash"],
                        "finalStateHash": end["finalStateHash"],
                        "actionStreamHash": end["actionStreamHash"],
                    })
            except (ValueError, KeyError, IndexError, AttributeError):
                pass

            if size <= STREAM_MAX_BYTES:
                r["metadata"]["stream"] = f.read_text(encoding="utf-8",
                                                      errors="replace")
                attached += 1
        except OSError:
            pass
    return attached


class ClientError(Exception):
    def __init__(self, message: str, status: int | None = None):
        super().__init__(message)
        self.status = status  # HTTP status, or None when there was no response


class RefillPolicy:
    """Decides when to poll and how much to lease, from measured throughput.

    The backlog is sized to keep every slot busy for one poll period, and is
    refilled just before it runs out. Game lengths are very uneven, but only
    their mean matters here: it sets how fast the pool as a whole works through
    a backlog. While the queue is dry, polls back off instead (up to 60s).
    """

    MAX_BACKOFF_SEC = 60.0
    RESTRICTED_SEC = 15.0       # between polls while FairShare keeps the backlog short
    HALF_LIFE_SEC = 900.0       # how quickly old measurements stop counting
    MIN_GAMES = 3               # finished games before the measurement is used
    SERVER_SHARE = 0.05         # stretch the period to stay under this share of server time
    MAX_STRETCHED_SEC = 300.0

    def __init__(self, capacity: int, *, poll_sec: float = 120.0,
                 min_poll_sec: float = 5.0, max_backlog: int | None = None):
        self.capacity = capacity
        self.poll_sec = poll_sec
        self.min_poll_sec = min_poll_sec
        self.max_backlog = 2 * capacity if max_backlog is None else max_backlog
        self.server_sec = 0.0   # recent duration of one exchange with the server
        self._slot_sec = 0.0
        self._games = 0.0
        self._last_poll = -math.inf
        self._dry_polls = 0
        self._restricted = False

    # -- measurements --------------------------------------------------------------

    def observe(self, slot_sec: float, games: int, elapsed: float) -> None:
        """`games` finished while the slots together worked for `slot_sec`."""
        keep = 0.5 ** (elapsed / self.HALF_LIFE_SEC)
        self._slot_sec = self._slot_sec * keep + slot_sec
        self._games = self._games * keep + games

    def server_took(self, sec: float) -> None:
        # Believe a slowdown at once, a recovery gradually.
        self.server_sec = max(sec, 0.7 * self.server_sec + 0.3 * sec)

    @property
    def mean_game_sec(self) -> float | None:
        """Slot time per finished game. Unlike the average length of the games
        finished so far, this counts the time long games have already taken."""
        if self._games < min(self.MIN_GAMES, self.capacity) * 0.9 or self._slot_sec <= 0:
            return None
        return self._slot_sec / self._games

    # -- decisions -----------------------------------------------------------------

    @property
    def period(self) -> float:
        """Target time between polls."""
        stretched = min(self.server_sec / self.SERVER_SHARE, self.MAX_STRETCHED_SEC)
        return max(self.poll_sec, stretched)

    def _games_in(self, sec: float) -> int:
        mean = self.mean_game_sec
        if mean is None:
            return 0
        return min(math.ceil(self.capacity * sec / mean), self.max_backlog)

    @property
    def backlog(self) -> int:
        """Games to have waiting right after a poll."""
        return self._games_in(self.period)

    @property
    def reserve(self) -> int:
        """Games still waiting when the next poll should start, to outlast it."""
        # At most half the backlog, or every poll would be for a handful of games.
        return min(self._games_in(2 * self.server_sec + 2.0), self.backlog // 2)

    def want(self, busy: int, queued: int, undelivered: int = 0) -> int:
        """Games to lease now. Results the server hasn't taken count against it,
        beyond the one group that is normally on its way."""
        excess = max(0, undelivered - ServerPacer.MAX_GROUP)
        return max(0, self.capacity + self.backlog - busy - queued - excess)

    def due(self, busy: int, queued: int, now: float, undelivered: int = 0) -> bool:
        if now < self._last_poll + self.wait_sec or not self.want(busy, queued, undelivered):
            return False
        if self.mean_game_sec is None:
            return self.capacity - busy - queued >= min(self.MIN_GAMES, self.capacity)
        return queued <= self.reserve

    @property
    def dry(self) -> bool:
        return self._dry_polls > 0

    @property
    def wait_sec(self) -> float:
        """Minimum time from the last poll to the next."""
        if self._restricted:
            return max(self.min_poll_sec, self.RESTRICTED_SEC)
        return min(self.min_poll_sec * max(1, self._dry_polls), self.MAX_BACKOFF_SEC)

    def polled(self, requested: int, granted: int, now: float, restricted: bool = False) -> None:
        """`restricted`: there was work, but we chose to ask for less than we wanted."""
        self._last_poll = now
        self._restricted = restricted
        if restricted:
            self._dry_polls = 0
            return
        if granted >= requested:
            self._dry_polls = 0
        elif granted:
            self._dry_polls = 1  # got the last of the queue
        else:
            self._dry_polls += 1

    def reset_backoff(self) -> None:
        self._dry_polls = min(self._dry_polls, 1)


class FairShare:
    """Leaves work for the rest of the network when there isn't plenty.

    Workers without a backlog lease only what they can play at once, and may take
    a minute to notice a new run. So each lease is limited by what the server says
    is left: our share of all unfinished games (by slots), and a backlog that is
    empty for a run's first minute and never more than a sliver of the queue.
    """

    SETTLE_SEC = 60.0        # the longest any worker sleeps between polls
    BACKLOG_OF_QUEUE = 0.05
    REFRESH_SEC = 600.0      # how often to look up the other workers' slots

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.other_slots: int | None = None   # None: not known
        self.refresh_at = -math.inf
        self._work_since: float | None = None

    def limit(self, busy: int, queued: int, backlog: int, status: dict, now: float) -> int:
        """Games to lease, given /api/health's view of the queue."""
        pending = status.get("pending", 0) + status.get("matches_pending", 0)
        assigned = status.get("assigned", 0) + status.get("matches_assigned", 0)
        if not pending:
            self._work_since = None
            return 0
        if self._work_since is None:
            self._work_since = now
        others = self.other_slots
        if others is None:  # assume workers of our own size
            others = self.capacity * max(0, status.get("live_clients", 1) - 1)
        held = busy + queued
        if not others:
            return min(pending, max(0, self.capacity + backlog - held))
        settled = now - self._work_since >= self.SETTLE_SEC
        backlog = min(backlog, int(pending * self.BACKLOG_OF_QUEUE)) if settled else 0
        share = math.ceil((pending + assigned) * self.capacity / (self.capacity + others))
        return min(pending, max(0, min(self.capacity + backlog, share) - held))


class ServerPacer:
    """How hard to push the server: results per request, and when to send next.

    Groups start at one result and double up to MAX_GROUP while requests succeed.
    A failure (5xx, no connection) drops back to one and waits, longer each time
    and randomised so that a fleet doesn't return in step. A slow success is
    followed by an equally long pause.
    """

    MAX_GROUP = 8
    MAX_WAIT_SEC = 120.0

    def __init__(self, base_sec: float = 5.0):
        self.base_sec = base_sec
        self.failures = 0
        self.group = 1
        self.next_at = 0.0

    def ok(self, sec: float, now: float, *, submitted: bool) -> None:
        self.failures = 0
        if submitted:
            self.group = min(self.group * 2, self.MAX_GROUP)
        self.next_at = now + (min(sec, 30.0) if sec > 1.0 else 0.0)

    def failed(self, now: float) -> float:
        """Returns the wait before the next attempt."""
        self.failures += 1
        self.group = 1
        wait_sec = min(self.base_sec * 2 ** min(self.failures - 1, 10), self.MAX_WAIT_SEC)
        wait_sec *= random.uniform(0.5, 1.5)
        self.next_at = now + wait_sec
        return wait_sec


def lock_run_dir(run_dir: Path):
    """Claim a run directory for this process; None if another live one has it.
    Released when the returned file is closed or the process ends."""
    f = open(run_dir / "lock", "w")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return f
    except OSError:
        f.close()
        return None


class EngineSession:
    """One long-lived engine JVM in feed mode: games in, finished games out.

    The protocol is files under `session_dir` (engine docs/ai/match-series.md,
    "Feed mode"): specs renamed into feed/, one line per finished game appended
    to out/finished.jsonl, and a feed/CLOSE marker to end the run.
    """

    def __init__(self, session_dir: Path, *, threads: int, command, cwd, env):
        self.dir = session_dir
        self.feed_dir = session_dir / "feed"
        self.games_dir = session_dir / "out" / "games"
        self._finished = session_dir / "out" / "finished.jsonl"
        self._offset = 0
        self._fed = 0
        self.feed_dir.mkdir(parents=True)
        spec = session_dir / "feed-spec.json"
        spec.write_text(json.dumps({
            "feedDir": str(self.feed_dir), "outDir": str(session_dir / "out"),
            "threads": threads, "clientPid": os.getpid(), "games": [],
        }))
        with open(session_dir / "engine.log", "w") as log:
            self._proc = subprocess.Popen(command(spec, session_dir / "out"), cwd=cwd,
                                          env=env, stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT)

    def feed(self, games: list[dict]) -> None:
        self._fed += 1
        tmp = self.feed_dir / f"{self._fed:06d}.tmp"
        tmp.write_text(json.dumps({"games": [game_spec(g) for g in games]}))
        tmp.rename(tmp.with_suffix(".json"))

    def finished(self) -> list[dict]:
        """Games finished since the last call: {gameId, row} or {gameId, error}."""
        try:
            with open(self._finished, "rb") as f:
                f.seek(self._offset)
                data = f.read()
        except FileNotFoundError:
            return []
        data = data[:data.rfind(b"\n") + 1]  # a line still being written waits
        self._offset += len(data)
        return [json.loads(line) for line in data.splitlines()]

    def exit_code(self) -> int | None:
        return self._proc.poll()

    def close(self, timeout: float = 60.0) -> None:
        """End the run. Games still in flight are abandoned after `timeout`."""
        (self.feed_dir / "CLOSE").touch()
        try:
            self._proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # The Gradle client's death cancels the build, and with it the test JVM.
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()


class DryRunSession:
    """EngineSession's stand-in for --dry-run: fake rows after a fake game time."""

    games_dir = None

    def __init__(self, row_for, game_sec: float):
        self._row_for = row_for
        self._game_sec = game_sec
        self._running: list[tuple[float, dict]] = []

    def feed(self, games: list[dict]) -> None:
        now = time.monotonic()
        for g in games:
            # Mostly short games with a long tail, like the real ones.
            sec = random.Random(g["seed"]).lognormvariate(0, 0.7) * self._game_sec
            self._running.append((now + sec, g))

    def finished(self) -> list[dict]:
        now = time.monotonic()
        done = [g for at, g in self._running if at <= now]
        self._running = [(at, g) for at, g in self._running if at > now]
        return [{"gameId": g["game_id"], "row": self._row_for(g)} for g in done]

    def exit_code(self) -> int | None:
        return None

    def close(self, timeout: float = 0.0) -> None:
        pass


def default_heap(capacity: int) -> str:
    """Test-JVM heap: the card registry plus room for every concurrent game."""
    return f"{max(3, 2 + math.ceil(capacity / 4))}g"


def game_spec(g: dict) -> dict:
    """A leased unit in the engine's batch-spec vocabulary."""
    effort, version = validate_effort(g.get("effort"), g.get("effort_version"))
    spec = {
        "gameId": g["game_id"],
        "seed": g["seed"],
        "deckA": {"name": g["deck_a"]["name"], "cards": g["deck_a"]["cards"]},
        "deckB": {"name": g["deck_b"]["name"], "cards": g["deck_b"]["cards"]},
        "agent": g["agent"],
        "maxTurns": g["max_turns"],
        "timeoutSec": g["timeout_sec"],
    }
    if effort is not None:
        spec.update(effort=effort, effortVersion=version)
    return spec


class GameClient:
    def __init__(self, c2_url: str, client_id: str, *, token: str | None = None,
                 work_dir: Path, engine_dir: Path | None = None, capacity: int = 4,
                 poll_interval: float = 5.0, lease_sec: float = 600.0,
                 dry_run: bool = False, gradle_cmd: list[str] | None = None,
                 verbose: bool = True, mode: str = "auto",
                 target_poll_sec: float = 120.0, max_backlog: int | None = None,
                 engine_heap: str | None = None, engine_jvm_args: str | None = None,
                 engine_idle_sec: float = 600.0, engine_max_age_sec: float = 6 * 3600.0,
                 dry_run_game_sec: float = 0.0, fair_share: bool = True):
        self.c2_url = c2_url.rstrip("/")
        self.client_id = client_id
        self.token = token
        # Absolute: the engine test JVM resolves relative -DmatchSeriesDir
        # against its own module dir, not the client's cwd.
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.engine_dir = Path(engine_dir).resolve() if engine_dir else None
        self.capacity = capacity
        self.poll_interval = poll_interval
        self.lease_sec = lease_sec
        self.dry_run = dry_run
        self.gradle_cmd = gradle_cmd
        self.verbose = verbose
        self.mode = mode
        self.target_poll_sec = target_poll_sec
        self.max_backlog = max_backlog
        self.engine_heap = engine_heap or default_heap(capacity)
        self.engine_jvm_args = engine_jvm_args
        self.engine_idle_sec = engine_idle_sec
        self.engine_max_age_sec = engine_max_age_sec
        self.dry_run_game_sec = dry_run_game_sec
        self.fair_share = fair_share
        # Two separate events: _keeper_stop ends the lease-renewal thread of one
        # batch; _shutdown ends the whole client. Sharing one event made the main
        # loop exit after a single cycle.
        self._keeper_stop = threading.Event()
        self._shutdown = threading.Event()
        self._active_game_ids: list[str] = []
        self._active_lock = threading.Lock()
        self.batch_count = 0
        # Session tag keeps batch dirs unique across container restarts (the work
        # volume persists, so a restarted process must not reuse batch names).
        self._session = int(time.time())

    # -- HTTP -------------------------------------------------------------------

    def _request(self, path: str, body: dict | None = None, timeout: float = 60.0) -> dict:
        url = f"{self.c2_url}{path}"
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(url, data=data, method="GET" if data is None else "POST")
        req.add_header("Content-Type", "application/json")
        if self.token:
            req.add_header("X-C2-Token", self.token)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode(errors="replace")
            raise ClientError(f"{path} -> HTTP {exc.code}: {detail}", exc.code) from exc
        except urllib.error.URLError as exc:
            raise ClientError(f"{path} -> {exc.reason}") from exc
        except OSError as exc:
            # A connection reset mid-response (e.g. the C2 restarting under us)
            # surfaces as a bare socket error, not a URLError — without this
            # the worker dies instead of retrying the cycle.
            raise ClientError(f"{path} -> {exc}") from exc

    def log(self, msg: str) -> None:
        if self.verbose:
            print(f"[{self.client_id} {time.strftime('%H:%M:%S')}] {msg}", flush=True)

    # -- keepalive ---------------------------------------------------------------

    def _keepalive_loop(self):
        """Heartbeat + renew leases on the games we hold, until told to stop."""
        # lease_sec is re-read every time: in pool mode the server may change it
        # between grants while this thread keeps running.
        while not self._keeper_stop.wait(max(5.0, self.lease_sec / 3.0)):
            with self._active_lock:
                ids = list(self._active_game_ids)
            try:
                self._request("/api/heartbeat", {"client_id": self.client_id,
                                                 "capacity": self.capacity,
                                                 "engine_commit": self._engine_commit()})
                if ids:
                    self._request("/api/renew", {"client_id": self.client_id, "game_ids": ids})
            except ClientError as exc:
                self.log(f"keepalive failed (server may be restarting): {exc}")

    # -- one cycle -----------------------------------------------------------------

    def run_cycle(self) -> int:
        """One poll cycle. Returns the number of results submitted."""
        games = self._lease(self.capacity)
        if not games:
            return 0

        if self._shutdown.is_set():
            self._release([g["game_id"] for g in games])
            return 0

        batch_dir = self._new_run_dir()
        self.log(f"leased {len(games)} games -> {batch_dir.name} "
                 f"(lease {self.lease_sec:.0f}s)")

        spec = self._write_spec(games, batch_dir)
        with self._active_lock:
            self._active_game_ids = [g["game_id"] for g in games]
        self._keeper_stop.clear()
        keeper = threading.Thread(target=self._keepalive_loop, daemon=True)
        keeper.start()

        engine_commit = self._engine_commit()
        started = time.time()
        try:
            if self.dry_run:
                rows = self._dry_run_rows(games)
            else:
                rows = self._run_engine(spec, batch_dir, games)
        finally:
            self._keeper_stop.set()
            keeper.join(timeout=5)
            with self._active_lock:
                self._active_game_ids = []
        wall_ms = int((time.time() - started) * 1000)

        submitted = self._submit(games, rows, wall_ms,
                                 games_dir=batch_dir / "out" / "games",
                                 engine_commit=engine_commit)
        self.log(f"submitted {submitted}/{len(games)} results "
                 f"({wall_ms / 1000:.1f}s wall)")
        return submitted

    def _lease(self, count: int) -> list[dict]:
        """Ask the server for up to `count` games."""
        # /api/work doubles as a heartbeat and records `capacity` as the client's
        # size, so after a top-up the clients table shows a smaller worker until
        # the next keepalive; `info` always carries the real one.
        work = self._request("/api/work", {
            "client_id": self.client_id,
            "capacity": count,
            "engine_commit": self._engine_commit(),
            "replay_version": None if self.dry_run else REPLAY_VERSION,
            "info": f"{socket.gethostname()} capacity={self.capacity}",
        })
        # Sync to the lease the server actually granted: the keepalive interval
        # derives from this, and a stale longer assumption makes the first
        # renewal land after a short lease already expired — requeuing the
        # batch mid-flight (seen with C2_LEASE_SEC=120 in the docker smoke).
        self.lease_sec = work.get("lease_sec", self.lease_sec)
        return work.get("games", [])

    def _release(self, game_ids: list[str]) -> None:
        """Hand back games we will not finish. Best effort: whatever the server does
        not take back is requeued when its lease expires."""
        if not game_ids:
            return

        try:
            # Short: `docker stop` kills us after 10s by default.
            resp = self._request("/api/release", {"client_id": self.client_id,
                                                  "game_ids": game_ids}, timeout=5.0)
        except ClientError as exc:
            self.log(f"could not release {len(game_ids)} games, "
                     f"leaving their leases to expire: {exc}")
            return

        self.log(f"released {resp.get('released', 0)}/{len(game_ids)} unfinished games")

    def _report_errors(self, failures: list[dict]) -> None:
        """Tell the server which games raised. Best effort, like `_release`."""
        try:
            self._request("/api/fail", {"client_id": self.client_id,
                                        "failures": failures}, timeout=5.0)
        except ClientError as exc:
            self.log(f"could not report {len(failures)} failed games, "
                     f"leaving their leases to expire: {exc}")

    def _new_run_dir(self) -> Path:
        self.batch_count += 1
        # Hostname + session prefixed: scaled containers may share a work volume,
        # and restarts must not reuse batch names.
        name = f"{socket.gethostname()}-{self._session}-{self.batch_count:05d}"
        for suffix in itertools.count():  # a restart within the same second
            run_dir = self.work_dir / (f"{name}.{suffix}" if suffix else name)
            try:
                run_dir.mkdir(parents=True)
                return run_dir
            except FileExistsError:
                continue

    def _write_spec(self, games: list[dict], batch_dir: Path) -> Path:
        spec = {
            "outDir": str(batch_dir / "out"),
            "threads": self.capacity,
            "games": [game_spec(g) for g in games],
        }
        spec_path = batch_dir / "batch-spec.json"
        spec_path.write_text(json.dumps(spec))
        return spec_path

    def _gradle_cmd(self) -> list[str]:
        if self.gradle_cmd:
            return self.gradle_cmd
        assert self.engine_dir is not None, "client needs --engine-dir (or --dry-run)"
        for candidate in (self.engine_dir / "gradlew", self.engine_dir / "scripts/gradle-locked"):
            if candidate.exists():
                return [str(candidate)]
        return ["gradle"]

    def _engine_cmd(self, spec_path: Path, out_dir: Path) -> list[str]:
        cmd = self._gradle_cmd() + [
            ":ai:test", "--tests", "*.MatchSeriesBenchmark",
            "-Dbenchmark=true",
            f"-DmatchSeriesBatchSpec={spec_path}",
            f"-DmatchSeriesDir={out_dir}",
            f"-DmatchSeriesThreads={self.capacity}",
            f"-PaiTestHeap={self.engine_heap}",
            "--console=plain",
        ]
        if self.engine_jvm_args:
            cmd.append(f"-PaiTestJvmArgs={self.engine_jvm_args}")
        self.log(f"engine: {' '.join(cmd)}")
        return cmd

    def _engine_env(self) -> dict[str, str]:
        env = dict(os.environ)
        if self.engine_dir and (self.engine_dir / "gradle.properties").exists():
            # Keep the daemon's heap sane inside containers.
            env.setdefault("GRADLE_OPTS", "-Xmx3g")
        return env

    def _run_engine(self, spec_path: Path, batch_dir: Path,
                    games: list[dict]) -> list[str]:
        out_dir = batch_dir / "out"

        with open(batch_dir / "engine.log", "w") as log:
            proc = subprocess.Popen(self._engine_cmd(spec_path, out_dir), cwd=self.engine_dir,
                                    env=self._engine_env(), stdout=log,
                                    stderr=subprocess.STDOUT)

            while proc.poll() is None and not self._shutdown.is_set():
                self._shutdown.wait(0.25)

        if self._shutdown.is_set():
            finished = self._match_rows(games, self._read_results(out_dir))
            self._release([g["game_id"] for g in games if g["game_id"] not in finished])
            proc.terminate()

            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        elif proc.returncode != 0:
            # A watchdog halt (exit 3) or a compile failure: rows written before the
            # kill are still in results.csv and will be submitted; the rest requeue.
            self.log(f"engine exited {proc.returncode} — salvaging completed rows "
                     f"(see {batch_dir}/engine.log)")
        return self._read_results(out_dir)

    @staticmethod
    def _read_results(out_dir: Path) -> list[str]:
        results = out_dir / "results.csv"
        if not results.exists():
            return []
        lines = results.read_text().splitlines()
        if not lines:
            return []
        # Keep only well-formed data rows (17 fields, no embedded newlines).
        rows = []
        for line in lines[1:]:
            if line.count(",") >= 16 and line.strip():
                rows.append(line)
        return rows

    def _dry_run_rows(self, games: list[dict]) -> list[str]:
        """Deterministic fake results: winner/turns/hash derive from the seed, so
        the server-side pipeline sees plausible, reproducible data."""
        rows = []
        for g in games:
            rng = random.Random(g["seed"])
            name_a, name_b = g["deck_a"]["name"], g["deck_b"]["name"]
            winner_seat = rng.choice([0, 1])
            winner = name_a if winner_seat == 0 else name_b
            turns = 8 + rng.randrange(30)
            rows.append(",".join([
                f"{name_a}-vs-{name_b}", "0", name_a, name_b, str(g["seed"]),
                str(winner_seat), winner, str(turns), str(turns * 9), "1234",
                str(rng.randrange(5, 21)), str(rng.randrange(5, 21)), "true", "0",
                "", "", f"dryrun{g['seed']:x}",
            ]))
        return rows

    def _submit(self, games: list[dict], rows: list[str], wall_ms: int,
                games_dir: Path | None = None, *, engine_commit: str | None) -> int:
        """Map result rows back to game ids and submit."""
        results = [self._result(game_id, row, wall_ms, engine_commit=engine_commit)
                   for game_id, row in self._match_rows(games, rows).items()]
        return self._post_results(results, games_dir)

    @staticmethod
    def _match_rows(games: list[dict], rows: list[str]) -> dict[str, str]:
        """Game id -> result row, matched by (sorted bot names, seed)."""
        by_key = {
            (tuple(sorted([g["deck_a"]["name"], g["deck_b"]["name"]])), g["seed"]): g["game_id"]
            for g in games
        }
        matched = {}
        for row in rows:
            fields = next(csv.reader(io.StringIO(row)))
            if len(fields) < 17:
                continue
            key = (tuple(sorted([fields[2], fields[3]])), int(fields[4]))
            game_id = by_key.get(key)
            if game_id is not None:
                matched.setdefault(game_id, row)
        return matched

    def _result(self, game_id: str, row: str, wall_ms: int, *,
                engine_commit: str | None) -> dict:
        return {
            "game_id": game_id,
            "row": row,
            "metadata": {
                "wall_ms": wall_ms,
                "engine_commit": engine_commit,
                "client": self.client_id,
                "hostname": socket.gethostname(),
            },
        }

    def _post_results(self, results: list[dict], games_dir: Path | None) -> int:
        """Submit results with their action streams; returns how many were accepted."""
        if not results:
            return 0
        if games_dir is not None:
            n_str = attach_streams(results, games_dir)
            if n_str:
                self.log(f"attached {n_str}/{len(results)} action streams")
        resp = self._request("/api/results", {"client_id": self.client_id,
                                              "results": results}, timeout=120.0)
        for rej in resp.get("rejected", []):
            self.log(f"rejected {rej['game_id']}: {rej['reason']}")
        return len(resp.get("accepted", []))

    def _engine_commit(self) -> str | None:
        # Container images stamp the commit at build time (.git is not copied);
        # bare-metal checkouts answer from git directly.
        stamped = os.environ.get("ENGINE_COMMIT")
        if stamped and stamped != "unknown":
            return stamped
        if not self.engine_dir or not (self.engine_dir / ".git").exists():
            return None
        try:
            return subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.engine_dir,
                                  capture_output=True, text=True, timeout=10).stdout.strip()
        except Exception:
            return None

    # -- main loop -------------------------------------------------------------------

    def _use_pool(self) -> bool:
        if self.mode != "auto":
            return self.mode == "pool"
        if self.dry_run:
            return True
        # The client is often newer than the engine it is mounted into, and an
        # engine without feed mode would reject the spec: look before starting.
        source = self.engine_dir and (
            self.engine_dir / "ai/src/test/kotlin/com/wingedsheep/ai/arena/MatchSeriesBenchmark.kt")
        try:
            return bool(source) and "feedDir" in source.read_text(encoding="utf-8")
        except OSError:
            return False

    def run_forever(self, max_cycles: int | None = None) -> None:
        pool = self._use_pool()
        self.log(f"client up: c2={self.c2_url} capacity={self.capacity} "
                 f"mode={'dry-run' if self.dry_run else 'engine'}/{'pool' if pool else 'batch'}")
        if pool:
            PoolRunner(self).run(max_polls=max_cycles)
            return
        if self.mode == "auto":
            self.log("this engine has no feed mode — waiting for whole batches")
        idle = 0
        cycles = 0
        while not self._shutdown.is_set():
            try:
                n = self.run_cycle()
            except ClientError as exc:
                self.log(f"cycle failed: {exc}")
                n = 0
            cycles += 1
            if self._shutdown.is_set() or (max_cycles and cycles >= max_cycles):
                break
            if n == 0:
                idle += 1
                wait = min(self.poll_interval * idle, 60.0)
                self.log(f"queue empty — sleeping {wait:.0f}s")
                self._shutdown.wait(wait)
            else:
                idle = 0


class PoolRunner:
    """Pool mode's main loop: collect finished games, start queued ones, and
    exchange results for more work.

    Server calls run on a thread of their own, one exchange at a time, so slots
    keep being refilled from the backlog however slow the server is.
    """

    TICK_SEC = 0.25
    SUBMIT_WITHIN_SEC = 30.0       # unless a full group is ready sooner
    RECOVER_WITHIN_SEC = 24 * 3600.0

    def __init__(self, client: GameClient):
        self.c = client
        self.policy = RefillPolicy(client.capacity, poll_sec=client.target_poll_sec,
                                   min_poll_sec=client.poll_interval,
                                   max_backlog=client.max_backlog)
        self.session: EngineSession | DryRunSession | None = None
        self.session_commit: str | None = None
        self.session_started = 0.0
        self.session_games = 0
        self.failed_starts = 0
        self.start_after = 0.0
        self.last_busy = 0.0
        self.last_tick = time.monotonic()
        self.queue: deque[dict] = deque()     # leased, not yet given to the engine
        self.running: dict[str, float] = {}   # game id -> when it was fed
        self.specs: dict[str, dict] = {}      # game id -> its lease, while it is running
        self.replayed: set[str] = set()       # running or waiting for their second try
        # Finished, not yet accepted: (result, directory of its stream).
        self.results: list[tuple[dict, Path | None]] = []
        self.oldest_result = 0.0
        self.pacer = ServerPacer(client.poll_interval)
        self.fair = FairShare(client.capacity) if client.fair_share else None
        self.locks: list = []                 # run directories we hold
        self.exchange: Future | None = None

    def run(self, max_polls: int | None = None) -> None:
        c = self.c
        c._keeper_stop.clear()
        keeper = threading.Thread(target=c._keepalive_loop, daemon=True)
        keeper.start()
        server = ThreadPoolExecutor(max_workers=1, thread_name_prefix="c2")
        polls = 0
        try:
            self._recover()
            while not c._shutdown.is_set():
                self._collect()
                if self.exchange is not None and self.exchange.done():
                    self._finish_exchange()
                self._feed()
                if self.exchange is None:
                    last = max_polls is not None and polls >= max_polls
                    if not last and self._poll_due():
                        want = self.policy.want(len(self.running), len(self.queue), len(self.results))
                        self.exchange = server.submit(self._talk_to_server, [], want,
                                                      len(self.running), len(self.queue))
                        polls += 1
                    elif self._submit_due() or self._probe_due():
                        self.exchange = server.submit(self._talk_to_server, self._next_group(), 0)
                    elif last and not (self.running or self.queue or self.results):
                        break
                self._retire_engine()
                self._sync_leases()
                c._shutdown.wait(min(self.TICK_SEC, c.poll_interval))
        finally:
            self._shut_down(server)
            c._keeper_stop.set()
            keeper.join(timeout=5)

    def _shut_down(self, server: ThreadPoolExecutor) -> None:
        """Hand in what is finished. When stopped on purpose, release the rest; after
        an error it is left to its leases, so that attempts still count."""
        abandoned = False
        try:
            self._collect()
            abandoned = bool(self.running)

            # First, as a slow delivery must not use up the time we have to stop.
            if self.c._shutdown.is_set():
                self._release_unfinished()

            if self.exchange is not None:
                wait([self.exchange], timeout=5)
                if self.exchange.done():
                    self._finish_exchange()

                    if self.c._shutdown.is_set():
                        self._release_unfinished()

            deadline = time.monotonic() + 8
            # A struggling server is left alone: the results are on disk for next time.
            while (self.results and self.exchange is None and not self.pacer.failures
                   and time.monotonic() < deadline):
                self.exchange = server.submit(self._talk_to_server, self._next_group(), 0)
                wait([self.exchange], timeout=max(0.0, deadline - time.monotonic()))
                if self.exchange.done():
                    self._finish_exchange()
            self._sync_leases()
            if self.results:
                self.c.log(f"{len(self.results)} results not delivered"
                           + ("" if self.c.dry_run else " — kept on disk for the next start"))
        finally:
            server.shutdown(wait=False, cancel_futures=True)
            if self.session is not None:
                self.session.close(timeout=0 if abandoned else 60)
                self.session = None

    def _release_unfinished(self) -> None:
        ids = [*(g["game_id"] for g in self.queue), *self.running]
        self.queue.clear()
        self.running.clear()
        self.c._release(ids)

    # -- engine ------------------------------------------------------------------

    def _collect(self) -> None:
        now = time.monotonic()
        elapsed, self.last_tick = now - self.last_tick, now
        if self.session is None:
            return
        # Read the exit code first, so the last lines of a dead engine are not missed.
        code = self.session.exit_code()
        busy = len(self.running)
        slot_sec = busy * elapsed if self.session_games else 0.0
        finished = 0
        watchdog_interrupted = False
        errors = []
        for item in self.session.finished():
            game_id = item["gameId"]
            fed_at = self.running.pop(game_id, None)
            if fed_at is None:
                continue

            spec = self.specs.get(game_id)
            deterministic = spec is not None and spec.get("effort") is not None
            if "row" in item:
                self._forget(game_id)
                finished += 1
                self.session_games += 1
                if not self.results:
                    self.oldest_result = now
                self.results.append((
                    self.c._result(game_id, item["row"], int((now - fed_at) * 1000),
                                   engine_commit=self.session_commit),
                    self.session.games_dir))
                if self.session_games == 1:
                    # The slots have been playing since this game started; before
                    # that the engine was starting up, which says nothing about games.
                    slot_sec = busy * min(self._game_sec(item["row"]), now - fed_at)
            else:
                error = item.get("error", "unknown engine error")
                self.c.log(f"game {game_id} failed: {error}")
                if deterministic and "retry the same seed and effort" in error:
                    # A game cut off by the clock would only replay the same moves
                    # on the same host, so only engine errors are retried here.
                    clock_cut = ("wall-clock timeout" in error
                                 or error.startswith("interrupted: watchdog"))
                    watchdog_interrupted |= error.startswith("interrupted: watchdog")
                    if game_id not in self.replayed and not clock_cut:
                        self.queue.appendleft(spec)
                        self.replayed.add(game_id)
                        self.c.log(f"retrying {game_id} with its unchanged seed and effort")
                    else:
                        self._forget(game_id)
                        errors.append({"game_id": game_id, "error": error})
                else:
                    self._forget(game_id)
                    errors.append({"game_id": game_id, "error": error})

                if not deterministic:
                    finished += 1
                    self.session_games += 1

        if watchdog_interrupted and code is None:
            # The error is flushed just before the JVM halts; never feed its dying session.
            self.session.close(timeout=0)
            code = self.session.exit_code()
            code = 3 if code is None else code

        # Not to a struggling server: the lease expiring covers a lost report.
        if errors and not self.pacer.failures:
            self.c._report_errors(errors)
        if slot_sec or finished:
            self.policy.observe(slot_sec, finished, elapsed)
        if self.running:
            self.last_busy = now
        if code is not None:
            # A watchdog halt (exit 3), OOM or startup failure. We still hold the
            # leases, so the next engine replays the games this one was playing; the
            # network would otherwise wait for the leases to expire. Only once, though:
            # one of them may be what kills the engine.
            again = [i for i in self.running if i not in self.replayed]
            self.c.log(f"engine exited {code} — replaying {len(again)} games, "
                       f"{len(self.running) - len(again)} lost "
                       f"(see {self.session.dir}/engine.log)")
            self.queue.extendleft(reversed([self.specs[i] for i in again]))
            for game_id in self.running:
                self._forget(game_id)
            self.replayed.update(again)
            self.running.clear()
            self.session = None
            # An engine that cannot start must not race through the queue's attempts.
            self.failed_starts = 0 if self.session_games else self.failed_starts + 1
            self.start_after = now + min(self.c.poll_interval * self.failed_starts, 60.0)

    def _forget(self, game_id: str) -> None:
        self.specs.pop(game_id, None)
        self.replayed.discard(game_id)

    @staticmethod
    def _game_sec(row: str) -> float:
        try:
            return int(row.split(",")[RESULT_FIELDS.index("durationMs")]) / 1000
        except (ValueError, IndexError):
            return 0.0

    def _feed(self) -> None:
        """Start queued games in the free slots."""
        now = time.monotonic()
        free = self.c.capacity - len(self.running)
        # An engine past its age limit is drained, not topped up.
        if not self.queue or free <= 0 or now < self.start_after or self._engine_expired():
            return
        if self.session is None:
            self._start_engine()
        games = [self.queue.popleft() for _ in range(min(free, len(self.queue)))]
        self.session.feed(games)
        self.running.update((g["game_id"], now) for g in games)
        self.specs.update((g["game_id"], g) for g in games)
        self.last_busy = now

    def _start_engine(self) -> None:
        c = self.c
        self.session_commit = c._engine_commit()
        if c.dry_run:
            self.session = DryRunSession(lambda g: c._dry_run_rows([g])[0], c.dry_run_game_sec)
        else:
            run_dir = c._new_run_dir()
            # Held by us, not the session: results may be undelivered long after their
            # engine is gone, and no other worker on this volume should adopt them.
            self.locks.append(lock_run_dir(run_dir))
            (run_dir / "engine_commit").write_text(self.session_commit or "", encoding="utf-8")
            self.session = EngineSession(
                run_dir, threads=c.capacity, command=c._engine_cmd,
                cwd=c.engine_dir, env=c._engine_env())
        self.session_started = time.monotonic()
        self.session_games = 0

    def _engine_expired(self) -> bool:
        return (self.session is not None and
                time.monotonic() - self.session_started >= self.c.engine_max_age_sec)

    def _retire_engine(self) -> None:
        """Close an engine that has run dry: idle too long, or due for a fresh JVM."""
        if self.session is None or self.running:
            return
        idle = time.monotonic() - self.last_busy
        if self._engine_expired() or (not self.queue and idle >= self.c.engine_idle_sec):
            self.c.log(f"stopping the engine (idle {idle:.0f}s)")
            self.session.close()
            self.session = None

    # -- server ------------------------------------------------------------------

    def _sync_leases(self) -> None:
        """Keep renewing everything we hold: waiting, running, or to be submitted."""
        ids = [*(g["game_id"] for g in self.queue), *self.running,
               *(r["game_id"] for r, _ in self.results)]
        with self.c._active_lock:
            self.c._active_game_ids = ids

    def _poll_due(self) -> bool:
        now = time.monotonic()
        # No new work from a server that is failing, or for an engine being drained.
        return (not self.pacer.failures and now >= self.pacer.next_at
                and self.policy.due(len(self.running), len(self.queue), now, len(self.results)))

    def _submit_due(self) -> bool:
        now = time.monotonic()
        if not self.results or now < self.pacer.next_at:
            return False
        return (len(self.results) >= self.pacer.group or not (self.running or self.queue)
                or now - self.oldest_result >= self.SUBMIT_WITHIN_SEC)

    def _probe_due(self) -> bool:
        return self.pacer.failures > 0 and time.monotonic() >= self.pacer.next_at

    def _next_group(self) -> list[tuple[dict, Path | None]]:
        return self.results[:self.pacer.group]

    def _talk_to_server(self, results: list[tuple[dict, Path | None]], want: int,
                        busy: int = 0, queued: int = 0) -> dict:
        """One poll, or one group of results. Runs on the server thread; touches no
        runner state."""
        c = self.c
        out = {"results": results, "error": None, "want": want, "games": None,
               "restricted": False}
        started = time.monotonic()
        try:
            if self.pacer.failures:
                # A heartbeat is a database write that risks no result: the server
                # can lose a game's statistics when it fails in the middle of one.
                c._request("/api/heartbeat", {"client_id": c.client_id, "capacity": c.capacity,
                                              "engine_commit": c._engine_commit()})
            if results:
                for result, games_dir in results:
                    if games_dir is not None and "stream" not in result["metadata"]:
                        attach_streams([result], games_dir)
                out["accepted"] = c._post_results([r for r, _ in results], None)
            if want:
                allowed = self._fair_amount(want, busy, queued) if self.fair else want
                out["restricted"] = allowed is not None and allowed < want
                out["games"] = c._lease(allowed) if allowed else []

                # Stopped while asking: the runner may no longer be waiting for us.
                if out["games"] and c._shutdown.is_set():
                    c._release([g["game_id"] for g in out["games"]])
                    out["games"] = []
        except ClientError as exc:
            out["error"] = exc
        out["sec"] = time.monotonic() - started
        return out

    def _fair_amount(self, want: int, busy: int, queued: int) -> int | None:
        """How much of `want` to ask for; None if the queue is empty."""
        c, fair, now = self.c, self.fair, time.monotonic()
        if now >= fair.refresh_at:
            fair.refresh_at = now + fair.REFRESH_SEC
            try:
                clients = c._request("/admin/api/overview")["clients"]
                fair.other_slots = sum(
                    w["capacity"] or 0 for w in clients
                    if w["client_id"] != c.client_id and w["age_sec"] < c.lease_sec)
            except (ClientError, KeyError, TypeError) as exc:
                c.log(f"cannot see the other workers, going by their number: {exc}")
        status = c._request("/api/health")
        backlog = max(0, busy + queued + want - c.capacity)
        allowed = min(want, fair.limit(busy, queued, backlog, status, now))
        return allowed if status.get("pending") or status.get("matches_pending") else None

    def _finish_exchange(self) -> None:
        c, policy = self.c, self.policy
        out, self.exchange = self.exchange.result(), None
        now = time.monotonic()
        policy.server_took(out["sec"])
        exc, sent = out["error"], out["results"]
        if exc is not None and (exc.status is None or exc.status >= 500 or exc.status == 429):
            delay = self.pacer.failed(now)
            c.log(f"server trouble, holding {len(self.results)} results and all polls "
                  f"for {delay:.0f}s: {exc}")
            return
        if self.pacer.failures:
            c.log("server is answering again")
        self.pacer.ok(out["sec"], now, submitted=bool(sent))
        if sent:
            if exc is not None:
                c.log(f"server refused {len(sent)} results, dropping them: {exc}")
            # Anything that finished during the exchange came after these.
            self.results = self.results[len(sent):]
            self.oldest_result = now
            self._mark_delivered(sent)
            if exc is None:
                c.log(f"submitted {out['accepted']}/{len(sent)} results in {out['sec']:.1f}s"
                      + (f" — {len(self.results)} to go" if self.results else ""))
            if not (self.running or self.queue or self.results):
                # Possibly the generation's last games: look for the next one soon.
                policy.reset_backoff()
        if out["want"]:
            self._take_games(out["games"] or [], out, now)
            if exc is not None:
                c.log(f"poll refused: {exc}")

    def _take_games(self, games: list[dict], out: dict, now: float) -> None:
        c, policy = self.c, self.policy
        policy.polled(out["want"], len(games), now, out["restricted"])
        # A lease that expired in an outage, or before a restart, can come back to us
        # while we still hold the game: submitting our copy settles it.
        held_ids = {*self.running, *(g["game_id"] for g in self.queue),
                    *(r["game_id"] for r, _ in self.results)}
        self.queue.extend(g for g in games if g["game_id"] not in held_ids)
        held = f"{len(self.running)}/{c.capacity} slots busy, {len(self.queue)} games waiting"
        if not games and out["restricted"]:
            c.log(f"leaving the queue to others — {held}")
            return
        if not games:
            c.log(f"no work — {held}, next poll in {policy.wait_sec:.0f}s at the earliest")
            return
        mean = policy.mean_game_sec
        c.log(f"leased {len(games)}/{out['want']} games in {out['sec']:.1f}s — {held}"
              + (f" (~{mean:.0f}s per game)" if mean else "")
              + (" [fair share]" if out["restricted"] else ""))

    # -- results on disk ---------------------------------------------------------

    @staticmethod
    def _mark_delivered(results: list[tuple[dict, Path | None]]) -> None:
        for result, games_dir in results:
            if games_dir is not None:
                with open(games_dir.parent / "delivered.txt", "a") as f:
                    f.write(result["game_id"] + "\n")

    def _recover(self) -> None:
        """Adopt finished games that an earlier process never got to submit. The
        server takes them even after their lease, unless someone else was faster."""
        now = time.time()
        for finished in sorted(self.c.work_dir.glob("*/out/finished.jsonl")):
            if now - finished.stat().st_mtime > self.RECOVER_WITHIN_SEC:
                continue
            lock = lock_run_dir(finished.parents[1])
            if lock is None:
                continue  # a live worker's
            self.locks.append(lock)
            try:
                engine_commit = (finished.parents[1] / "engine_commit").read_text(
                    encoding="utf-8").strip() or None
            except (OSError, UnicodeError):
                engine_commit = None
            done = finished.with_name("delivered.txt")
            delivered = set(done.read_text().split()) if done.exists() else set()
            for line in finished.read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    item = json.loads(line)
                    game_id, row = item["gameId"], item.get("row")
                except (ValueError, KeyError, TypeError):
                    continue  # torn by a crash
                if row and game_id not in delivered:
                    self.results.append((
                        self.c._result(game_id, row, int(self._game_sec(row) * 1000),
                                       engine_commit=engine_commit),
                        finished.parent / "games"))
        if self.results:
            self.oldest_result = time.monotonic()
            self.c.log(f"found {len(self.results)} undelivered results from an earlier run")


def main() -> None:
    env = os.environ.get
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--c2-url", default=os.environ.get("C2_URL", "http://127.0.0.1:8080"))
    ap.add_argument("--client-id", default=os.environ.get("CLIENT_ID",
                                                          f"{socket.gethostname()}-{os.getpid()}"))
    ap.add_argument("--token", default=os.environ.get("C2_TOKEN"))
    ap.add_argument("--work-dir", default=os.environ.get("CLIENT_WORK_DIR", "runs/client"))
    ap.add_argument("--engine-dir", default=os.environ.get("ENGINE_DIR"))
    ap.add_argument("--capacity", type=int, default=int(os.environ.get("CLIENT_CONCURRENCY", "4")),
                    help="parallel game slots (what the client pulls per poll)")
    ap.add_argument("--poll-interval", type=float, default=float(os.environ.get("CLIENT_POLL_SEC", "5")))
    ap.add_argument("--mode", choices=("auto", "pool", "batch"), default=env("CLIENT_MODE", "auto"),
                    help="pool: top up free slots; batch: wait for whole batches; "
                         "auto: pool if the engine supports it")
    ap.add_argument("--target-poll-sec", type=float,
                    default=float(env("CLIENT_TARGET_POLL_SEC", "120")),
                    help="pool mode: lease enough work to go this long between polls")
    ap.add_argument("--max-backlog", type=int,
                    default=int(env("CLIENT_MAX_BACKLOG") or 0) or None,
                    help="pool mode: most games to hold waiting (default: twice the capacity)")
    ap.add_argument("--no-fair-share", action="store_true",
                    default=env("CLIENT_FAIR_SHARE", "1") == "0",
                    help="pool mode: lease as much as we like, whatever that leaves for others")
    ap.add_argument("--engine-heap", default=env("CLIENT_ENGINE_HEAP") or None,
                    help="engine JVM heap, e.g. 12g (default: scales with capacity)")
    ap.add_argument("--engine-jvm-args", default=env("CLIENT_ENGINE_JVM_ARGS") or None,
                    help="extra engine JVM flags, space-separated")
    ap.add_argument("--engine-idle-sec", type=float,
                    default=float(env("CLIENT_ENGINE_IDLE_SEC", "600")),
                    help="pool mode: stop the engine JVM after this long without work")
    ap.add_argument("--engine-max-age-sec", type=float,
                    default=float(env("CLIENT_ENGINE_MAX_AGE_SEC", "21600")),
                    help="pool mode: drain and replace the engine JVM at this age")
    ap.add_argument("--dry-run-game-sec", type=float, default=0.0,
                    help="with --dry-run: typical length of a fake game")
    ap.add_argument("--max-cycles", type=int, default=None,
                    help="stop after this many poll cycles (default: run forever)")
    ap.add_argument("--dry-run", action="store_true",
                    help="fake the engine with deterministic results (pipeline testing)")
    ap.add_argument("--gradle-cmd", default=None,
                    help="override the engine command (space-separated)")
    args = ap.parse_args()

    gradle_cmd = args.gradle_cmd.split() if args.gradle_cmd else None
    client = GameClient(
        args.c2_url, args.client_id, token=args.token,
        work_dir=Path(args.work_dir), engine_dir=args.engine_dir,
        capacity=args.capacity, poll_interval=args.poll_interval,
        dry_run=args.dry_run, gradle_cmd=gradle_cmd, mode=args.mode,
        target_poll_sec=args.target_poll_sec, max_backlog=args.max_backlog,
        engine_heap=args.engine_heap, engine_jvm_args=args.engine_jvm_args,
        engine_idle_sec=args.engine_idle_sec, engine_max_age_sec=args.engine_max_age_sec,
        dry_run_game_sec=args.dry_run_game_sec, fair_share=not args.no_fair_share,
    )
    # `docker stop`: release and hand in games instead of ignoring the signal (we are PID 1).
    def stop(*_):
        client._shutdown.set()
        # A second Ctrl-C does not wait for the cleanup.
        signal.signal(signal.SIGINT, signal.default_int_handler)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        client.run_forever(max_cycles=args.max_cycles)
    except KeyboardInterrupt:
        client._shutdown.set()


if __name__ == "__main__":
    main()