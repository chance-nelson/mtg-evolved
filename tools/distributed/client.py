#!/usr/bin/env python3
"""
Distributed GA worker client: pull games, play them, submit results.

One client instance owns `capacity` parallel game slots. Each poll cycle:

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

`--dry-run` swaps the engine for a deterministic fake: useful for testing the
client/server loop and the Docker wiring without the engine, and for CI.

Run:
  python3 tools/distributed/client.py --c2-url http://localhost:8080 \\
      --client-id worker-1 --capacity 8 --engine-dir ../argentum-engine
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import random
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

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
            if f.is_file() and f.stat().st_size <= STREAM_MAX_BYTES:
                r["metadata"]["stream"] = f.read_text(encoding="utf-8",
                                                      errors="replace")
                attached += 1
        except OSError:
            pass
    return attached


class ClientError(Exception):
    pass


class GameClient:
    def __init__(self, c2_url: str, client_id: str, *, token: str | None = None,
                 work_dir: Path, engine_dir: Path | None = None, capacity: int = 4,
                 poll_interval: float = 5.0, lease_sec: float = 600.0,
                 dry_run: bool = False, gradle_cmd: list[str] | None = None,
                 verbose: bool = True):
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
            raise ClientError(f"{path} -> HTTP {exc.code}: {detail}") from exc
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
        """Heartbeat + renew leases on in-flight games until the batch ends."""
        interval = max(5.0, self.lease_sec / 3.0)
        while not self._keeper_stop.wait(interval):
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
        work = self._request("/api/work", {
            "client_id": self.client_id,
            "capacity": self.capacity,
            "engine_commit": self._engine_commit(),
            "info": f"{socket.gethostname()} capacity={self.capacity}",
        })
        games = work.get("games", [])
        if not games:
            return 0
        lease = work.get("lease_sec", self.lease_sec)
        # Sync to the lease the server actually granted: the keepalive interval
        # derives from this, and a stale longer assumption makes the first
        # renewal land after a short lease already expired — requeuing the
        # batch mid-flight (seen with C2_LEASE_SEC=120 in the docker smoke).
        self.lease_sec = lease

        self.batch_count += 1
        # Hostname + session prefixed: scaled containers may share a work volume,
        # and restarts must not reuse batch names.
        batch_dir = self.work_dir / (
            f"{socket.gethostname()}-{self._session}-{self.batch_count:05d}")
        batch_dir.mkdir(parents=True, exist_ok=True)
        self.log(f"leased {len(games)} games -> {batch_dir.name} "
                 f"(lease {lease:.0f}s)")

        spec = self._write_spec(games, batch_dir)
        with self._active_lock:
            self._active_game_ids = [g["game_id"] for g in games]
        self._keeper_stop.clear()
        keeper = threading.Thread(target=self._keepalive_loop, daemon=True)
        keeper.start()

        started = time.time()
        try:
            if self.dry_run:
                rows = self._dry_run_rows(games)
            else:
                rows = self._run_engine(spec, batch_dir)
        finally:
            self._keeper_stop.set()
            keeper.join(timeout=5)
            with self._active_lock:
                self._active_game_ids = []
        wall_ms = int((time.time() - started) * 1000)

        submitted = self._submit(games, rows, wall_ms,
                                 games_dir=batch_dir / "out" / "games")
        self.log(f"submitted {submitted}/{len(games)} results "
                 f"({wall_ms / 1000:.1f}s wall)")
        return submitted

    def _write_spec(self, games: list[dict], batch_dir: Path) -> Path:
        spec = {
            "outDir": str(batch_dir / "out"),
            "threads": self.capacity,
            "games": [
                {
                    "gameId": g["game_id"],
                    "seed": g["seed"],
                    "deckA": {"name": g["deck_a"]["name"], "cards": g["deck_a"]["cards"]},
                    "deckB": {"name": g["deck_b"]["name"], "cards": g["deck_b"]["cards"]},
                    "agent": g["agent"],
                    "maxTurns": g["max_turns"],
                    "timeoutSec": g["timeout_sec"],
                }
                for g in games
            ],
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

    def _run_engine(self, spec_path: Path, batch_dir: Path) -> list[str]:
        out_dir = batch_dir / "out"
        cmd = self._gradle_cmd() + [
            ":ai:test", "--tests", "*.MatchSeriesBenchmark",
            "-Dbenchmark=true",
            f"-DmatchSeriesBatchSpec={spec_path}",
            f"-DmatchSeriesDir={out_dir}",
            f"-DmatchSeriesThreads={self.capacity}",
            "--console=plain",
        ]
        self.log(f"engine: {' '.join(cmd)}")
        env = dict(os.environ)
        if self.engine_dir and (self.engine_dir / "gradle.properties").exists():
            # Keep the daemon's heap sane inside containers.
            env.setdefault("GRADLE_OPTS", "-Xmx3g")
        proc = subprocess.run(cmd, cwd=self.engine_dir, env=env,
                              capture_output=True, text=True)
        (batch_dir / "engine.log").write_text(proc.stdout + "\n=== stderr ===\n" + proc.stderr)
        if proc.returncode != 0:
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
                games_dir: Path | None = None) -> int:
        """Map result rows back to game ids by (sorted bot names, seed) and submit."""
        by_key = {
            (tuple(sorted([g["deck_a"]["name"], g["deck_b"]["name"]])), g["seed"]): g["game_id"]
            for g in games
        }
        engine_commit = self._engine_commit()
        results = []
        seen = set()
        for row in rows:
            fields = next(csv.reader(io.StringIO(row)))
            if len(fields) < 17:
                continue
            key = (tuple(sorted([fields[2], fields[3]])), int(fields[4]))
            game_id = by_key.get(key)
            if game_id is None or game_id in seen:
                continue
            seen.add(game_id)
            results.append({
                "game_id": game_id,
                "row": row,
                "metadata": {
                    "wall_ms": wall_ms,
                    "engine_commit": engine_commit,
                    "client": self.client_id,
                    "hostname": socket.gethostname(),
                },
            })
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

    def run_forever(self, max_cycles: int | None = None) -> None:
        self.log(f"client up: c2={self.c2_url} capacity={self.capacity} "
                 f"mode={'dry-run' if self.dry_run else 'engine'}")
        idle = 0
        cycles = 0
        while not self._shutdown.is_set():
            try:
                n = self.run_cycle()
            except ClientError as exc:
                self.log(f"cycle failed: {exc}")
                n = 0
            cycles += 1
            if max_cycles and cycles >= max_cycles:
                break
            if n == 0:
                idle += 1
                wait = min(self.poll_interval * idle, 60.0)
                self.log(f"queue empty — sleeping {wait:.0f}s")
                self._shutdown.wait(wait)
            else:
                idle = 0


def main() -> None:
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
        dry_run=args.dry_run, gradle_cmd=gradle_cmd,
    )
    try:
        client.run_forever(max_cycles=args.max_cycles)
    except KeyboardInterrupt:
        client._shutdown.set()


if __name__ == "__main__":
    main()