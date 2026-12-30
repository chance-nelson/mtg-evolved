#!/usr/bin/env python3
"""
Tracking database for the deck GA testbed (tools/deck_ga.py).

ONE SQLite file for every run — `runs/ga.db` by default — holding all
metadata: run config, generations, candidates (deck contents, parentage,
mutation trail, fitness), per-game results, and champion changes. Every run is
a `runs` row; `run_id` keys the rest, so cross-run analysis is a plain WHERE
clause, never a file merge. The raw artifacts (.dck decks, series results.csv,
per-game JSONL logs) stay the source of truth for replay; the database is the
analysis layer on top and points at them by path (`runs.run_dir`,
`candidates.deck_file`, `games.log_path`).

Crash safety: WAL journal, one commit per generation. A run killed by the
engine's runaway watchdog leaves the rows of every completed game; the driver
salvages them (`salvaged=1`) and marks the run `failed` instead of losing the
generation. Concurrent driver processes are safe (WAL serializes writers);
the GA itself runs one process at a time.

Querying:

    python3 tools/deck_ga_db.py trajectory
    python3 tools/deck_ga_db.py champions --run 3
    python3 tools/deck_ga_db.py lineage g3_c02
    python3 tools/deck_ga_db.py cards g3_c02
    python3 tools/deck_ga_db.py card-history "Lightning Bolt"
    python3 tools/deck_ga_db.py games g3_c02 loss
    python3 tools/deck_ga_db.py --sql "SELECT ..."

`--db PATH` points at a different database; `--run N` (where the queries
accept it) narrows to one run.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = "1"

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
  run_id             INTEGER PRIMARY KEY AUTOINCREMENT,
  run_dir            TEXT NOT NULL,
  started_at         TEXT NOT NULL,
  finished_at        TEXT,
  status             TEXT NOT NULL DEFAULT 'running',  -- running|complete|failed
  seed               INTEGER NOT NULL,
  agent              TEXT NOT NULL,
  population         INTEGER NOT NULL,
  games_per_matchup  INTEGER NOT NULL,
  threads            INTEGER,
  max_turns          INTEGER,
  deck_size          INTEGER,
  land_ratio         REAL,
  land_target        INTEGER,
  budget             REAL,
  elites             INTEGER,
  mutations_per_child INTEGER,
  pool_json          TEXT NOT NULL,
  seed_decks_json    TEXT NOT NULL,
  engine_root        TEXT,
  engine_commit      TEXT,
  config_json        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS generations (
  gen_id        INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id        INTEGER NOT NULL REFERENCES runs(run_id),
  idx           INTEGER NOT NULL,
  started_at    TEXT NOT NULL,
  finished_at   TEXT,
  games_planned INTEGER,
  UNIQUE(run_id, idx)
);

CREATE TABLE IF NOT EXISTS candidates (
  cand_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id    INTEGER NOT NULL REFERENCES runs(run_id),
  gen_id    INTEGER NOT NULL REFERENCES generations(gen_id),
  name      TEXT NOT NULL,
  is_seed   INTEGER NOT NULL DEFAULT 0,
  parent_a  TEXT,
  parent_b  TEXT,
  mutation_ops TEXT,             -- JSON array of operator names
  deck_file TEXT NOT NULL,
  deck_hash TEXT NOT NULL,       -- sha256 over sorted "card*count" lines
  total_cards INTEGER,
  lands     INTEGER,
  fitness   REAL,
  wins      INTEGER,
  losses    INTEGER,
  draws     INTEGER,
  games     INTEGER,
  incomplete      INTEGER NOT NULL DEFAULT 0,
  is_gen_best     INTEGER NOT NULL DEFAULT 0,
  est_cost_usd    REAL,          -- estimated purchase cost, from Scryfall prices at creation
  cost_unpriced   INTEGER,       -- distinct cards with no price (excluded from the sum)
  UNIQUE(gen_id, name)
);

CREATE TABLE IF NOT EXISTS cards (
  cand_id   INTEGER NOT NULL REFERENCES candidates(cand_id),
  card_name TEXT NOT NULL,
  count     INTEGER NOT NULL,
  is_land   INTEGER NOT NULL,
  PRIMARY KEY (cand_id, card_name)
);

CREATE TABLE IF NOT EXISTS games (
  game_id            INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id             INTEGER NOT NULL REFERENCES runs(run_id),
  gen_id             INTEGER NOT NULL REFERENCES generations(gen_id),
  cand_id            INTEGER NOT NULL REFERENCES candidates(cand_id),
  opp_name           TEXT NOT NULL,
  opp_deck_file      TEXT,
  seed               INTEGER NOT NULL,
  game_index         INTEGER NOT NULL,
  seat               INTEGER,
  outcome            TEXT,       -- win|loss|draw|unknown
  winner_bot         TEXT,
  turns              INTEGER,
  actions            INTEGER,
  duration_ms        INTEGER,
  completed          INTEGER,
  illegal_count      INTEGER,
  draw_reason        TEXT,
  exception          TEXT,
  action_stream_hash TEXT,
  log_path           TEXT,
  salvaged           INTEGER NOT NULL DEFAULT 0,
  UNIQUE(cand_id, opp_name, seed, game_index)
);

CREATE TABLE IF NOT EXISTS champion_events (
  run_id   INTEGER NOT NULL REFERENCES runs(run_id),
  gen_id   INTEGER NOT NULL REFERENCES generations(gen_id),
  cand_id  INTEGER NOT NULL REFERENCES candidates(cand_id),
  fitness  REAL NOT NULL,
  at       TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_candidates_gen ON candidates(gen_id);
CREATE INDEX IF NOT EXISTS idx_games_cand ON games(cand_id);
CREATE INDEX IF NOT EXISTS idx_games_gen ON games(gen_id);
CREATE INDEX IF NOT EXISTS idx_cards_name ON cards(card_name);

CREATE VIEW IF NOT EXISTS gen_summary AS
  SELECT run_id, gen_id,
         (SELECT idx FROM generations g WHERE g.gen_id = c.gen_id) AS generation,
         COUNT(*)        AS candidates,
         MAX(fitness)    AS best_fitness,
         AVG(fitness)    AS mean_fitness,
         SUM(wins)       AS wins,
         SUM(losses)     AS losses,
         SUM(draws)      AS draws,
         SUM(incomplete) AS incomplete_count
  FROM candidates c
  GROUP BY run_id, gen_id;

CREATE VIEW IF NOT EXISTS champion_timeline AS
  SELECT ce.run_id, ce.gen_id, g.idx AS generation,
         c.name, ce.fitness, c.deck_file
  FROM champion_events ce
  JOIN candidates c ON c.cand_id = ce.cand_id
  JOIN generations g ON g.gen_id = ce.gen_id;
"""

RESULT_FIELDS = [
    "matchup", "game", "seat0Bot", "seat1Bot", "seed", "winnerSeat", "winnerBot",
    "turns", "actions", "durationMs", "seat0Life", "seat1Life", "completed",
    "illegalCount", "drawReason", "exception", "actionStreamHash",
]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def deck_hash(counts: dict[str, int]) -> str:
    """Stable identity for a deck list: sha256 over sorted 'card*count' lines."""
    payload = "\n".join(f"{card}*{n}" for card, n in sorted(counts.items()) if n > 0)
    return hashlib.sha256(payload.encode()).hexdigest()


def parse_result_row(row: str) -> dict | None:
    """One results.csv data row -> dict, or None when it is not a full row."""
    fields = row.split(",")
    if len(fields) != len(RESULT_FIELDS):
        return None
    return dict(zip(RESULT_FIELDS, fields))


class GARunDB:
    """Write-side of the tracking database. One instance per run; commits per
    generation so a killed run keeps everything up to the last finished generation."""

    def __init__(self, path: Path, conn: sqlite3.Connection | None = None):
        self.path = Path(path)
        if conn is not None:
            # Borrowed connection — the C2 server injects its single shared
            # connection. The caller owns schema, commits and close(). Two
            # connections to one WAL file deadlock when the borrower holds an
            # open implicit write transaction: this side's DDL/INSERT waits on
            # a lock only the same thread could release, and a transaction
            # left open by a failed write turns every later write into an
            # immediate SQLITE_BUSY upgrade conflict until process restart.
            self.conn = conn
            self._owns_conn = False
            self.run_id: int | None = None
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, timeout=30)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(SCHEMA)
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        # Commit immediately: an open write transaction here would block every
        # other connection to this file (the C2 server runs on one shared
        # connection; CLI tools keep one per process).
        self.conn.commit()
        self._owns_conn = True
        self.run_id: int | None = None

    # -- run lifecycle -------------------------------------------------------

    def open_run(
        self,
        run_dir: Path,
        *,
        args,
        engine_root: Path,
        pool: list[Path],
        seed_decks: list[str],
        land_target: int,
    ) -> int:
        """Insert the run row; returns its run_id. The database file itself is
        shared across runs — the schema is idempotent, so opening an existing
        database is a no-op beyond the new row."""
        engine_commit = None
        try:
            engine_commit = subprocess.run(
                ["git", "-C", str(engine_root), "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=10,
            ).stdout.strip() or None
        except (OSError, subprocess.SubprocessError):
            pass  # a snapshot tree without git history is fine
        cur = self.conn.execute(
            """INSERT INTO runs(run_dir, started_at, seed, agent, population,
                                games_per_matchup, threads, max_turns, deck_size, land_ratio,
                                land_target, budget, elites, mutations_per_child, pool_json,
                                seed_decks_json, engine_root, engine_commit, config_json)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                str(run_dir), _now(), args.seed, args.agent, args.population,
                args.games, args.threads, args.max_turns, args.deck_size, args.land_ratio,
                land_target, args.budget, args.elites, args.mutations,
                json.dumps([str(p) for p in pool]), json.dumps(seed_decks),
                str(engine_root), engine_commit, json.dumps(vars(args), indent=2),
            ),
        )
        self.run_id = cur.lastrowid
        self.conn.commit()
        return self.run_id

    def finish(self, status: str) -> None:
        assert self.run_id is not None
        self.conn.execute(
            "UPDATE runs SET finished_at=?, status=? WHERE run_id=?",
            (_now(), status, self.run_id),
        )
        self.conn.commit()

    def bind(self, run_id: int) -> None:
        """Attach to an existing run row. The distributed C2 server opens a run
        once (open_run) and then writes candidates/games/champions from many
        places and connections — each of those binds to the run_id instead of
        inserting a new run."""
        self.run_id = run_id

    def close(self) -> None:
        if getattr(self, "_owns_conn", True):
            self.conn.close()

    # -- generations ---------------------------------------------------------

    def start_generation(self, idx: int, games_planned: int) -> int:
        assert self.run_id is not None
        cur = self.conn.execute(
            "INSERT INTO generations(run_id, idx, started_at, games_planned) VALUES(?,?,?,?)",
            (self.run_id, idx, _now(), games_planned),
        )
        self.conn.commit()
        return cur.lastrowid

    def finish_generation(self, gen_id: int) -> None:
        self.conn.execute("UPDATE generations SET finished_at=? WHERE gen_id=?", (_now(), gen_id))
        self.conn.commit()

    # -- candidates ----------------------------------------------------------

    def add_candidate(
        self,
        gen_id: int,
        name: str,
        counts: dict[str, int],
        deck_file: Path,
        *,
        lands: set[str],
        is_seed: bool = False,
        parent_a: str | None = None,
        parent_b: str | None = None,
        ops: list[str] | None = None,
        cost: tuple[float, int] | None = None,
    ) -> int:
        assert self.run_id is not None
        cur = self.conn.execute(
            """INSERT INTO candidates(run_id, gen_id, name, is_seed, parent_a, parent_b,
                                      mutation_ops, deck_file, deck_hash, total_cards, lands)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                self.run_id, gen_id, name, int(is_seed), parent_a, parent_b,
                json.dumps(ops or []), str(deck_file), deck_hash(counts),
                sum(counts.values()), sum(n for c, n in counts.items() if c in lands),
            ),
        )
        cand_id = cur.lastrowid
        if cost is not None:
            self.conn.execute(
                "UPDATE candidates SET est_cost_usd=?, cost_unpriced=? WHERE cand_id=?",
                (cost[0], cost[1], cand_id))
        self.conn.executemany(
            "INSERT INTO cards(cand_id, card_name, count, is_land) VALUES(?,?,?,?)",
            [(cand_id, card, n, int(card in lands)) for card, n in sorted(counts.items()) if n > 0],
        )
        self.conn.commit()
        return cand_id

    def record_evaluation(self, cand_id: int, stats: dict) -> None:
        self.conn.execute(
            """UPDATE candidates SET fitness=?, wins=?, losses=?, draws=?, games=?, incomplete=?
               WHERE cand_id=?""",
            (
                stats["fitness"], stats["wins"], stats["losses"], stats["draws"],
                stats["games"], int(stats["incomplete"]), cand_id,
            ),
        )
        self.conn.commit()

    def set_gen_best(self, gen_id: int, cand_id: int) -> None:
        self.conn.execute(
            "UPDATE candidates SET is_gen_best=1 WHERE gen_id=? AND cand_id=?", (gen_id, cand_id)
        )
        self.conn.commit()

    def add_champion_event(self, gen_id: int, cand_id: int, fitness: float) -> None:
        assert self.run_id is not None
        self.conn.execute(
            "INSERT INTO champion_events(run_id, gen_id, cand_id, fitness, at) VALUES(?,?,?,?,?)",
            (self.run_id, gen_id, cand_id, fitness, _now()),
        )
        self.conn.commit()

    # -- games ---------------------------------------------------------------

    def add_games(
        self,
        gen_id: int,
        rows: list[str],
        name_to_cand: dict[str, int],
        pool_files: list[Path],
        *,
        salvaged: bool = False,
    ) -> int:
        """Record results.csv rows for the candidates in `name_to_cand`.

        Returns the number of rows written. Salvaged rows (from a killed run)
        carry salvaged=1; the UNIQUE key makes a re-run idempotent.
        """
        assert self.run_id is not None
        written = 0
        for row in rows:
            parsed = parse_result_row(row)
            if parsed is None:
                continue
            seat0, seat1 = parsed["seat0Bot"], parsed["seat1Bot"]
            cand_name = seat0 if seat0 in name_to_cand else (seat1 if seat1 in name_to_cand else None)
            if cand_name is None:
                continue  # a pool-vs-pool row (should not happen in vs-pool mode)
            cand_id = name_to_cand[cand_name]
            opp_name = seat1 if cand_name == seat0 else seat0
            opp_index = int(opp_name[3:]) if opp_name.startswith("ref") and opp_name[3:].isdigit() else None
            opp_file = str(pool_files[opp_index]) if opp_index is not None and opp_index < len(pool_files) else None
            winner = parsed["winnerBot"]
            if not winner:
                outcome = "draw"
            elif winner == cand_name:
                outcome = "win"
            elif winner == opp_name:
                outcome = "loss"
            else:
                outcome = "unknown"
            matchup = parsed["matchup"]  # e.g. "g0_c01-vs-ref0"
            game_index = int(parsed["game"]) if parsed["game"].isdigit() else 0
            self.conn.execute(
                """INSERT OR REPLACE INTO games(run_id, gen_id, cand_id, opp_name, opp_deck_file,
                        seed, game_index, seat, outcome, winner_bot, turns, actions, duration_ms,
                        completed, illegal_count, draw_reason, exception, action_stream_hash,
                        log_path, salvaged)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    self.run_id, gen_id, cand_id, opp_name, opp_file,
                    int(parsed["seed"]), game_index,
                    0 if cand_name == seat0 else 1, outcome, winner or None,
                    _int(parsed["turns"]), _int(parsed["actions"]), _int(parsed["durationMs"]),
                    _int(parsed["completed"]), _int(parsed["illegalCount"]),
                    parsed["drawReason"] or None, parsed["exception"] or None,
                    parsed["actionStreamHash"] or None,
                    f"games/game-{game_index:02d}-{matchup}.jsonl",
                    int(salvaged),
                ),
            )
            written += 1
        self.conn.commit()
        return written

    def mark_incomplete_below(self, gen_id: int, expected_games: int) -> list[str]:
        """Mark candidates whose recorded game count is below `expected_games`."""
        rows = self.conn.execute(
            """SELECT c.cand_id, c.name, COUNT(g.game_id) AS played
               FROM candidates c LEFT JOIN games g ON g.cand_id = c.cand_id
               WHERE c.gen_id=? GROUP BY c.cand_id""",
            (gen_id,),
        ).fetchall()
        incomplete = []
        for cand_id, name, played in rows:
            if played < expected_games:
                self.conn.execute(
                    "UPDATE candidates SET incomplete=1, fitness=NULL WHERE cand_id=?", (cand_id,)
                )
                incomplete.append(name)
        self.conn.commit()
        return incomplete


def _int(value: str) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


# ── query side ──────────────────────────────────────────────────────────────

DEFAULT_DB = Path(__file__).resolve().parent.parent / "runs" / "ga.db"


def _rows(conn: sqlite3.Connection, sql: str, params=()) -> tuple[list[str], list[tuple]]:
    cur = conn.execute(sql, params)
    return [d[0] for d in cur.description], cur.fetchall()


def _print_table(headers: list[str], rows: list[tuple], max_width: int = 60) -> None:
    rows = [[(str(v)[:max_width] + "…") if v is not None and len(str(v)) > max_width else v for v in r]
            for r in rows]
    widths = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h))
              for i, h in enumerate(headers)]
    line = "  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers))
    print(line)
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(str(v if v is not None else "").ljust(widths[i]) for i, v in enumerate(r)))


def query(db_path: Path, name: str, *args: str, sql: str | None = None, run: int | None = None) -> None:
    conn = sqlite3.connect(db_path)
    if sql:
        headers, rows = _rows(conn, sql)
        _print_table(headers, rows)
        return
    run_filter = " AND run_id=?" if run is not None else ""
    run_params = (run,) if run is not None else ()
    if name == "trajectory":
        headers, rows = _rows(
            conn,
            f"""SELECT run_id, generation, candidates, ROUND(best_fitness,3), ROUND(mean_fitness,3),
                       wins, losses, draws, incomplete_count
                FROM gen_summary WHERE 1=1{run_filter} ORDER BY run_id, generation""",
            run_params,
        )
        _print_table(headers, rows)
        return
    if name == "champions":
        headers, rows = _rows(
            conn,
            f"""SELECT run_id, generation, name, ROUND(fitness,3), deck_file
                FROM champion_timeline WHERE 1=1{run_filter} ORDER BY run_id, generation""",
            run_params,
        )
        _print_table(headers, rows)
        return
    if name == "lineage":
        lineage_query(conn, args[0])
        return
    if name == "cards":
        headers, rows = _rows(
            conn,
            """SELECT card_name, count, is_land FROM cards c
               JOIN candidates cd ON cd.cand_id = c.cand_id
               WHERE cd.name=? ORDER BY is_land, card_name""",
            (args[0],),
        )
        _print_table(headers, rows)
        return
    if name == "card-history":
        headers, rows = _rows(
            conn,
            """SELECT cd.run_id, g.idx AS generation, cd.name, c.count, cd.fitness, cd.deck_file
               FROM cards c JOIN candidates cd ON cd.cand_id = c.cand_id
               JOIN generations g ON g.gen_id = cd.gen_id
               WHERE c.card_name=? ORDER BY cd.run_id, g.idx, cd.name""",
            (args[0],),
        )
        _print_table(headers, rows)
        return
    if name == "games":
        sql_q = """SELECT cd.run_id, g.opp_name, g.seed, g.game_index, g.seat, g.outcome, g.turns,
                          g.actions, g.duration_ms, g.completed, g.draw_reason, g.salvaged
                   FROM games g JOIN candidates cd ON cd.cand_id = g.cand_id WHERE cd.name=?"""
        params: list = [args[0]]
        if len(args) > 1:
            sql_q += " AND g.outcome=?"
            params.append(args[1])
        sql_q += " ORDER BY cd.run_id, g.seed, g.game_index"
        headers, rows = _rows(conn, sql_q, params)
        _print_table(headers, rows)
        return
    raise SystemExit(f"unknown query '{name}' — available: trajectory, champions, "
                     "lineage, cards, card-history, games, or --sql")


def lineage_query(conn: sqlite3.Connection, cand_name: str) -> None:
    """Walk parent_a/parent_b back to the seed decks, newest first."""
    row = conn.execute(
        """SELECT cd.cand_id, cd.name, cd.gen_id, g.idx, cd.parent_a, cd.parent_b,
                  cd.mutation_ops, cd.is_seed, cd.deck_file
           FROM candidates cd JOIN generations g ON g.gen_id = cd.gen_id WHERE cd.name=?""",
        (cand_name,),
    ).fetchone()
    if row is None:
        raise SystemExit(f"no candidate named {cand_name!r}")
    cand_id, name, gen_id, gen, parent_a, parent_b, ops_json, is_seed, deck_file = row
    print(f"{name}  (generation {gen})")
    print(f"  deck: {deck_file}")
    print(f"  mutation_ops: {json.loads(ops_json or '[]')}")
    if is_seed:
        print(f"  seed deck: {parent_a}")
        return
    print(f"  parents: {parent_a} x {parent_b}")
    # The parents live in the previous generation under the same run.
    for pname in (parent_a, parent_b):
        if pname:
            lineage_query(conn, pname)


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("query_name", nargs="?", default=None,
                    help="trajectory|champions|lineage|cards|card-history|games "
                         "(omit to list runs)")
    ap.add_argument("args", nargs="*", help="query arguments (candidate name, outcome, card name)")
    ap.add_argument("--db", default=str(DEFAULT_DB), help=f"database path (default: {DEFAULT_DB})")
    ap.add_argument("--run", type=int, default=None, help="narrow trajectory/champions to one run_id")
    ap.add_argument("--sql", default=None, help="raw SQL instead of a named query")
    args = ap.parse_args()

    db_path = Path(args.db)
    if not db_path.is_file():
        raise SystemExit(f"no database at {db_path} — run tools/deck_ga.py first")
    if args.sql:
        query(db_path, "", sql=args.sql)
    elif args.query_name:
        query(db_path, args.query_name, *args.args, run=args.run)
    else:
        conn = sqlite3.connect(db_path)
        headers, rows = _rows(
            conn,
            """SELECT run_id, status, agent, seed, population, games_per_matchup,
                      started_at, finished_at, run_dir
               FROM runs ORDER BY run_id""",
        )
        _print_table(headers, rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())