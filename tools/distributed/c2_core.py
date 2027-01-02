#!/usr/bin/env python3
"""
Command-and-control core for the distributed deck GA (BOINC-style).

The server owns three things:

1. **The work queue** — every game the epoch needs is a work unit: two decks
   (as card->count maps, so clients need no deck files), a seed, an agent and
   caps. Clients pull units by capacity (as many as they can run in parallel),
   hold a lease, and submit result rows. A client that dies leaves its lease
   to expire; the units go back to the queue and are picked up by whoever is
   alive. Units retry up to a cap, then fail loudly.

2. **The epochs** — an epoch is one GA run: seed decks, a pool, a population,
   N generations. The server plans generation 0 from the seed decks, enqueues
   the games, and as results come in aggregates fitness, breeds the next
   generation (the same crossover + graph-walk mutation as the local driver —
   `deck_ga.py`'s classes, imported, not copied), enqueues those games, and
   repeats until the generation budget is spent.

3. **The tracking database** — one SQLite file holding the operational tables
   (work units, clients, epochs) on top of the `deck_ga_db` schema, so
   `tools/deck_ga_db.py --db <this>` queries distributed runs exactly like
   local ones. Candidates, generations, games and champion events are the
   same tables the local driver fills.

Everything here is HTTP-free: `c2_server.py` is a thin shell over this module,
which is what the tests drive.
"""

from __future__ import annotations

import gzip
import json
import math
import random
import re
import secrets
import sqlite3
import sys
import time
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta, timezone
from functools import wraps
from statistics import NormalDist

# Game action streams (jsonl) are stored as files under data_dir/streams/, not
# in the DB. Uploads above the cap are skipped (the result is still accepted).
STREAM_MAX_BYTES = 5 * 1024 * 1024
_GAME_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
from pathlib import Path

import numpy as np

if __package__:
    from .replay_contract import VERSION as REPLAY_VERSION, result_proof, validate_effort
else:
    from replay_contract import VERSION as REPLAY_VERSION, result_proof, validate_effort

HERE = Path(__file__).resolve().parent          # <repo>/tools/distributed
TOOLS = HERE.parent                              # <repo>/tools
REPO = TOOLS.parent                              # <repo>
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import deck_ga                                    # noqa: E402
import deck_ga_db                                 # noqa: E402
from deck_ga_db import GARunDB                    # noqa: E402

SCHEMA_VERSION = "5"

#: Operational tables, applied on top of the deck_ga_db schema.
OPERATIONAL_SCHEMA = """
CREATE INDEX IF NOT EXISTS idx_games_gen_opp ON games(gen_id, opp_name);

CREATE TABLE IF NOT EXISTS clients (
  client_id      TEXT PRIMARY KEY,
  first_seen     TEXT NOT NULL,
  last_heartbeat TEXT NOT NULL,
  capacity       INTEGER NOT NULL DEFAULT 4,
  engine_commit  TEXT,
  info           TEXT
);

CREATE TABLE IF NOT EXISTS epochs (
  epoch_id           INTEGER PRIMARY KEY AUTOINCREMENT,
  run_id             INTEGER NOT NULL REFERENCES runs(run_id),
  name               TEXT,
  status             TEXT NOT NULL DEFAULT 'running',
                     -- running|complete|stopped|failed
  config_json        TEXT NOT NULL,
  seed_decks_json    TEXT NOT NULL,
  pool_json          TEXT NOT NULL,
  current_generation INTEGER NOT NULL DEFAULT -1,
  max_generations    INTEGER NOT NULL,
  created_at         TEXT NOT NULL,
  started_at         TEXT,
  finished_at        TEXT,
  paused             INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS work_units (
  work_id            INTEGER PRIMARY KEY AUTOINCREMENT,
  game_id            TEXT NOT NULL UNIQUE,
  epoch_id           INTEGER NOT NULL REFERENCES epochs(epoch_id),
  generation         INTEGER NOT NULL,
  candidate          TEXT NOT NULL,
  opp_name           TEXT NOT NULL,
  seed               INTEGER NOT NULL,
  deck_a_json        TEXT NOT NULL,
  deck_b_json        TEXT NOT NULL,
  agent              TEXT NOT NULL,
  max_turns          INTEGER NOT NULL,
  timeout_sec        INTEGER NOT NULL,
  state              TEXT NOT NULL DEFAULT 'pending',
                     -- pending|assigned|done|failed
  client_id          TEXT,
  lease_until        REAL,
  attempts           INTEGER NOT NULL DEFAULT 0,
  created_at         TEXT NOT NULL,
  assigned_at        TEXT,
  completed_at       TEXT,
  row_text           TEXT,
  metadata_json      TEXT,
  error              TEXT
);
CREATE INDEX IF NOT EXISTS idx_wu_state ON work_units(state, work_id);
CREATE INDEX IF NOT EXISTS idx_wu_epoch_gen ON work_units(epoch_id, generation, state);
CREATE INDEX IF NOT EXISTS idx_wu_candidate_history
  ON work_units(epoch_id, candidate, work_id) WHERE state='done';
-- Partial index for the admin live feed: the newest-done query filters on
-- exactly these predicates and orders by completed_at, so it becomes an
-- index scan instead of a sort over ~200k rows (~2s -> ~1ms). recent_feed
-- references it via INDEXED BY — the sqlite 3.46 planner won't choose it
-- on its own (costing gap fixed in 3.54).
CREATE INDEX IF NOT EXISTS idx_wu_done_recent
    ON work_units(completed_at DESC)
    WHERE state='done' AND row_text IS NOT NULL;
-- Covering variant for the overview series' per-client counts: a plain
-- done+range scan can't use idx_wu_done_recent (client_id is not in it and
-- the predicate would not match), so it full-scans ~200k rows (~230ms).
CREATE INDEX IF NOT EXISTS idx_wu_done_client
    ON work_units(completed_at, client_id)
    WHERE state='done' AND row_text IS NOT NULL;
-- Covering indexes for admin reads that used to full-scan the ~200k-row
-- work_units table: overview's per-epoch unit counts (epoch_id, state) and
-- the epoch-scoped client-work-stats watermark scan (epoch_id, completed_at).
CREATE INDEX IF NOT EXISTS idx_wu_epoch_state ON work_units(epoch_id, state);
CREATE INDEX IF NOT EXISTS idx_wu_epoch_done ON work_units(epoch_id, completed_at);
CREATE INDEX IF NOT EXISTS idx_wu_matchup
    ON work_units(epoch_id, generation, candidate, opp_name, state);

CREATE TABLE IF NOT EXISTS matchup_races (
  epoch_id      INTEGER NOT NULL REFERENCES epochs(epoch_id),
  generation    INTEGER NOT NULL,
  candidate     TEXT NOT NULL,
  opp_name      TEXT NOT NULL,
  opp_index     INTEGER NOT NULL,
  queued        INTEGER NOT NULL,
  status        TEXT NOT NULL,
  reason        TEXT,
  mean          REAL,
  lower_bound   REAL,
  upper_bound   REAL,
  PRIMARY KEY (epoch_id, generation, candidate, opp_name)
);
CREATE INDEX IF NOT EXISTS idx_matchup_races_active
    ON matchup_races(epoch_id, generation, status);

CREATE TABLE IF NOT EXISTS api_keys (
  key_id         INTEGER PRIMARY KEY AUTOINCREMENT,
  name           TEXT NOT NULL,
  token          TEXT NOT NULL UNIQUE,
  created_at     TEXT NOT NULL,
  revoked_at     TEXT,
  last_used_at   TEXT,
  last_client_id TEXT,
  use_count      INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS key_client_stats (
  key_id       INTEGER NOT NULL REFERENCES api_keys(key_id),
  client_id    TEXT NOT NULL,
  first_seen   TEXT NOT NULL,
  last_seen    TEXT NOT NULL,
  requests     INTEGER NOT NULL DEFAULT 0,
  games_done   INTEGER NOT NULL DEFAULT 0,
  games_failed INTEGER NOT NULL DEFAULT 0,
  PRIMARY KEY (key_id, client_id)
);

-- v7 (user matches): on-demand deck-vs-deck series. user_decks holds
-- uploaded/submitted decklists; user_matches one submitted series; match_games
-- mirrors work_units' lease/result columns minus the epoch foreign key, so
-- the same worker protocol leases and submits them unchanged.
CREATE TABLE IF NOT EXISTS user_decks (
  deck_id     INTEGER PRIMARY KEY AUTOINCREMENT,
  key_id      INTEGER REFERENCES api_keys(key_id),
  name        TEXT NOT NULL,
  cards_json  TEXT NOT NULL,
  total_cards INTEGER NOT NULL,
  created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_matches (
  match_id    INTEGER PRIMARY KEY AUTOINCREMENT,
  key_id      INTEGER REFERENCES api_keys(key_id),
  deck_a_name TEXT NOT NULL,
  deck_a_json TEXT NOT NULL,
  deck_b_name TEXT NOT NULL,
  deck_b_json TEXT NOT NULL,
  games       INTEGER NOT NULL,
  agent       TEXT NOT NULL,
  max_turns   INTEGER NOT NULL,
  timeout_sec INTEGER NOT NULL,
  cancelled_at TEXT,
  kind        TEXT NOT NULL DEFAULT 'user',
  created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS deck_evals (
  eval_id           INTEGER PRIMARY KEY AUTOINCREMENT,
  deck_name         TEXT NOT NULL,
  deck_id           INTEGER REFERENCES user_decks(deck_id),
  ref_epoch_id      INTEGER NOT NULL REFERENCES epochs(epoch_id),
  eval_epoch_id     INTEGER NOT NULL REFERENCES epochs(epoch_id),
  games_per_matchup INTEGER NOT NULL,
  created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS holdout_runs (
  run_row_id   INTEGER PRIMARY KEY AUTOINCREMENT,
  epoch_id     INTEGER NOT NULL REFERENCES epochs(epoch_id),
  cand_id      INTEGER NOT NULL,
  holdout_name TEXT NOT NULL,
  match_id     INTEGER NOT NULL REFERENCES user_matches(match_id),
  games        INTEGER NOT NULL,
  auto_generation INTEGER,
  created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS holdout_schedules (
  epoch_id     INTEGER NOT NULL REFERENCES epochs(epoch_id),
  generation   INTEGER NOT NULL,
  cand_id      INTEGER NOT NULL REFERENCES candidates(cand_id),
  status       TEXT NOT NULL DEFAULT 'pending',
  error        TEXT,
  next_attempt REAL NOT NULL DEFAULT 0,
  PRIMARY KEY (epoch_id, generation)
);

CREATE TABLE IF NOT EXISTS tournaments (
  tournament_id    INTEGER PRIMARY KEY AUTOINCREMENT,
  epoch_id         INTEGER NOT NULL REFERENCES epochs(epoch_id),
  size             INTEGER NOT NULL,
  games_per_match  INTEGER NOT NULL,
  status           TEXT NOT NULL DEFAULT 'running',
  champion_cand_id INTEGER,
  created_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tournament_matches (
  tournament_id  INTEGER NOT NULL REFERENCES tournaments(tournament_id),
  round          INTEGER NOT NULL,
  slot           INTEGER NOT NULL,
  seed_a         INTEGER NOT NULL,
  seed_b         INTEGER NOT NULL,
  cand_a         INTEGER,
  cand_b         INTEGER,
  winner_cand_id INTEGER,
  match_id       INTEGER REFERENCES user_matches(match_id),
  PRIMARY KEY (tournament_id, round, slot)
);

CREATE TABLE IF NOT EXISTS match_games (
  game_id       TEXT PRIMARY KEY,
  match_id      INTEGER NOT NULL REFERENCES user_matches(match_id),
  game_index    INTEGER NOT NULL,
  candidate     TEXT NOT NULL,
  opp_name      TEXT NOT NULL,
  seed          INTEGER NOT NULL,
  deck_a_json   TEXT NOT NULL,
  deck_b_json   TEXT NOT NULL,
  agent         TEXT NOT NULL,
  max_turns     INTEGER NOT NULL,
  timeout_sec   INTEGER NOT NULL,
  state         TEXT NOT NULL DEFAULT 'pending',
                    -- pending|assigned|done|failed (same vocabulary as work_units)
  client_id     TEXT,
  lease_until   REAL,
  attempts      INTEGER NOT NULL DEFAULT 0,
  created_at    TEXT NOT NULL,
  assigned_at   TEXT,
  completed_at  TEXT,
  row_text      TEXT,
  metadata_json TEXT,
  error         TEXT,
  key_id        INTEGER
);
CREATE INDEX IF NOT EXISTS idx_mg_state ON match_games(state, game_id);
CREATE INDEX IF NOT EXISTS idx_mg_match ON match_games(match_id, state);
"""

#: Game seeds follow the engine's vs-pool pairing (MatchSeriesConfig.poolSeedFor),
#: so a distributed run pairs candidates exactly like a local one.
def pool_seed_for(base: int, pool_index: int, game: int) -> int:
    return base * 131 + pool_index * 7919 + game * 17 + 3


#: On-demand user matches (deck-vs-deck, submitted via the API): caps and
#: defaults. Both seats are played by the fleet's production agent.
MAX_MATCH_GAMES = 100           # games per tournament or holdout series
MAX_USER_MATCH_GAMES = 1000     # total games per user-submitted match
MAX_ACTIVE_MATCHES_PER_KEY = 5  # open (queued/running) matches one key may hold
MATCH_DECK_MAX_CARDS = 200      # sanity cap on a submitted decklist
MATCH_AGENT = "production-candidate"
MATCH_MAX_TURNS = 50
MATCH_TIMEOUT_SEC = 900

# Extra tries an epoch game gets after running out of time, looping or losing its worker.
MAX_GAME_RETRIES = 3
MAX_RETRY_TIMEOUT_SEC = 3600
# Lowest effort a running epoch may be moved to: the clock-limited bot's own search counts.
EFFORT_FLOOR = 16
# How the engine and client word a game cut off by wall-clock time.
CLOCK_CUT_RE = re.compile(r"timeout\(\d+s|wall-clock timeout|interrupted: watchdog")


def scheduled_effort(config: dict, generation: int) -> int | None:
    """The effort an epoch's games of `generation` are played at; None is clock-limited."""
    started = [(int(first), effort) for first, effort
               in (config.get("effort_schedule") or {}).items() if int(first) <= generation]
    return max(started)[1] if started else config.get("effort")


def retry_kind(result: dict) -> str | None:
    """How to replay a result row, or None when it stands (finished games,
    turn-cap draws and engine errors)."""
    if result["completed"].lower() == "true" or result["exception"]:
        return None

    if result["drawReason"].startswith("timeout"):
        return "timeout"

    # The action limits are deterministic, so the same seed would loop again.
    if result["drawReason"].startswith(("stuck", "maxActions")):
        return "reseed"

    return None


def result_counts(result: dict) -> bool:
    """Whether a row is a usable result: a finished game or a turn-cap draw."""
    return (not result["exception"]
            and (result["completed"].lower() == "true"
                 or result["drawReason"].startswith("maxTurns")))


def valid_ci_halfwidth(value) -> bool:
    # The floor keeps a typo from queueing millions of games per contest.
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and 0.005 <= value <= 0.5)


def parse_dck_text(text: str) -> dict[str, int]:
    """Parse uploaded .dck decklist text into {card name: count}.

    Only the [Main] section counts (the sideboard is ignored, matching
    `deck_ga.read_dck`); [metadata] lines like `Name=...` are skipped. Raises
    C2Error on malformed input or an empty main deck."""
    cards: dict[str, int] = {}
    section = None
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line[1:-1].strip().lower()
            continue
        if section not in (None, "main"):
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            raise C2Error(f"bad decklist line: {line!r}")
        try:
            count = int(parts[0])
        except ValueError:
            raise C2Error(f"bad decklist line: {line!r}")
        if count <= 0:
            raise C2Error(f"card count must be positive: {line!r}")
        cards[parts[1].strip()] = cards.get(parts[1].strip(), 0) + count
    if not cards:
        raise C2Error("decklist has no [Main] cards")
    return cards


class C2Error(Exception):
    """A client-facing error with an HTTP-ish status."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


ACTIVITY_HOURS = (0, 1, 24, 168, 720)


def activity_hours(value: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value not in ACTIVITY_HOURS:
        raise C2Error("hours must be 0 (all time), 1, 24, 168, or 720")
    return value


def activity_rate(games: int, hours: int, started: str | None,
                  finished: str | None = None) -> float | None:
    if not games:
        return 0.0
    if not hours:
        try:
            start = datetime.fromisoformat(started)
            end = datetime.fromisoformat(finished) if finished else datetime.now(UTC)
            start = start.replace(tzinfo=start.tzinfo or UTC)
            end = end.replace(tzinfo=end.tzinfo or UTC)
            hours = max(1.0, (end - start).total_seconds()) / 3600
        except (AttributeError, TypeError, ValueError):
            return None
    return round(games / hours, 1)


def _bracket_seed_order(size: int) -> list[int]:
    """Standard single-elimination seed order: order(2)=[1,2],
    order(2n)=[s, 2n+1-s for s in order(n)] — top seeds meet late.
    size must be a power of two >= 4."""
    order = [1, 2]
    while len(order) < size:
        n = len(order) * 2
        order = [x for sd in order for x in (sd, n + 1 - sd)]
    return order


@dataclass
class EpochConfig:
    """Everything an epoch needs, all serialisable."""
    seed_decks: list[str]
    pool: list[str]
    population: int = 8
    games_per_matchup: int = 4
    max_generations: int = 3
    seed: int = 20260101            # base for game seeds (pairing)
    breeding_seed: int = 0          # 0 = derive from `seed`
    agent: str = "v0"
    max_turns: int = 50
    timeout_sec: int = 900
    deck_size: int = 60
    land_ratio: float = 0.4
    budget: float = 0.9
    elites: int = 2
    mutations_per_child: int = 2
    breed_strategy: str = "elites-plus-crossover"
    breed_params: dict = field(default_factory=dict)
    # -- PLAN.md pipeline (opt-in; legacy epochs keep the defaults) ----------
    seed_strategy: str = "files"       # "files" (read .dck) | "tiers" (seeding.py)
    funnel: dict | None = None         # staged-evaluation knobs, or None (off)
    fitness_lambda: float = 0.35       # consistency penalty (PLAN.md §3.2)
    fitness_model: str | None = None  # absent in existing epochs: legacy scoring
    size_penalty_k: float = 0.0        # deck-size pressure: F -= k*max(0, size-target); 0 = off
    size_penalty_target: int = 70      # deck size (cards, lands incl.) above which the penalty starts
    min_games_per_gen: int = 0         # adaptive game floor (spec mode): breed extra candidates while
                                       # a generation's projected games are below this; 0 = off
    lexicase_epsilon: float = 0.04     # ε-lexicase band (PLAN.md §1.2)
    archive_grid: list = field(default_factory=lambda: [10, 10])
    boundary_recalibrate_every: int = 1  # recalibrate MESB boundaries every K gens (PLAN.md §3.3)
    spec: dict | None = None            # PLAN.md hyperparameter spec profile (opt-in; supersedes funnel)
    name: str | None = None
    effort: int | None = None          # null retains historical clock-limited execution
    effort_version: str | None = None
    effort_schedule: dict | None = None  # {"first generation": effort}, set at runtime

    def validate(self) -> None:
        try:
            self.effort, self.effort_version = validate_effort(self.effort, self.effort_version)
        except ValueError as exc:
            raise C2Error(str(exc)) from exc

        if self.fitness_model not in (None, "legacy", "downside"):
            raise C2Error("fitness_model must be 'legacy' or 'downside'")
        if not self.seed_decks:
            raise C2Error("epoch needs at least one seed deck")
        if not self.pool:
            raise C2Error("epoch needs at least one pool deck")
        if self.population < 1:
            raise C2Error("population must be >= 1")
        if self.games_per_matchup < 1:
            raise C2Error("games_per_matchup must be >= 1")
        if self.max_generations < 1:
            raise C2Error("max_generations must be >= 1")
        # Basic lands are exempt from the copy cap, so any land_ratio is
        # satisfiable at any deck size — no land-target feasibility guard needed.
        if self.breed_strategy not in deck_ga.BREED_STRATEGIES:
            raise C2Error(
                f"unknown breed_strategy {self.breed_strategy!r}; available: "
                f"{', '.join(sorted(deck_ga.BREED_STRATEGIES))}")
        if not isinstance(self.breed_params, dict):
            raise C2Error("breed_params must be a JSON object")
        if self.seed_strategy not in ("files", "tiers"):
            raise C2Error("seed_strategy must be 'files' or 'tiers'")
        if (not isinstance(self.archive_grid, list)
                or len(self.archive_grid) not in (2, 3)):
            raise C2Error("archive_grid must be a [x, y] or [x, y, z] pair")
        if self.boundary_recalibrate_every < 1:
            raise C2Error("boundary_recalibrate_every must be >= 1")
        if self.min_games_per_gen < 0:
            raise C2Error("min_games_per_gen must be >= 0")
        if self.funnel is not None:
            if not isinstance(self.funnel, dict):
                raise C2Error("funnel must be a JSON object or null")
            if self.breed_strategy != "mesb-lexicase":
                raise C2Error("funnel requires breed_strategy='mesb-lexicase'")
        if self.spec is not None:
            if not isinstance(self.spec, dict):
                raise C2Error("spec must be a JSON object or null")
            if self.funnel is not None:
                raise C2Error("spec and funnel are mutually exclusive")
            if self.breed_strategy != "mesb-lexicase":
                raise C2Error("spec requires breed_strategy='mesb-lexicase'")
            if "matchup_racing" in self.spec and not isinstance(self.spec["matchup_racing"], bool):
                raise C2Error("spec.matchup_racing must be a boolean")
            for key, low, high in (("matchup_confidence", 0.0, 1.0),
                                   ("matchup_advantage", 0.0, 0.5)):
                if key not in self.spec:
                    continue
                value = self.spec[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise C2Error(f"invalid spec.{key}")
                valid_lower = value > low if key == "matchup_confidence" else value >= low
                if not valid_lower or not value < high:
                    raise C2Error(f"invalid spec.{key}")
            if ("archive_ci_halfwidth" in self.spec
                    and not valid_ci_halfwidth(self.spec["archive_ci_halfwidth"])):
                raise C2Error("spec.archive_ci_halfwidth must be between 0.005 and 0.5")
            for key in ("matchup_min_games", "matchup_max_games", "matchup_batch_games"):
                if key not in self.spec:
                    continue
                value = self.spec[key]
                if (isinstance(value, bool) or not isinstance(value, int)
                        or value < 2 or value % 2):
                    raise C2Error(f"spec.{key} must be a positive even integer")
            if self.spec.get("matchup_min_games", 16) > self.spec.get("matchup_max_games", 100):
                raise C2Error("spec.matchup_min_games cannot exceed matchup_max_games")
        for p in self.seed_decks + self.pool:
            if not Path(p).is_file():
                raise C2Error(f"deck file not found: {p}")


def _locked(method):
    """Hold the state lock for the whole call. Request threads share one sqlite
    connection, so unlocked queries can corrupt each other's results."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class C2State:
    """The server's state: queue, clients, epochs, and the GA results DB."""

    LEASE_SEC = 600.0
    MAX_ATTEMPTS = 3

    def __init__(self, db_path: Path, data_dir: Path, *, vectors_dir: Path | None = None,
                 engine_root: Path | None = None, oracle_gz: Path | None = None,
                 card_db_path: Path | None = None,
                 land_table_cache: Path | None = None,
                 implemented_names: set[str] | None = None, lease_sec: float | None = None,
                 max_attempts: int | None = None):
        self.db_path = Path(db_path)
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        if lease_sec is not None:
            self.LEASE_SEC = lease_sec
        if max_attempts is not None:
            self.MAX_ATTEMPTS = max_attempts

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # One shared connection for the whole server (HTTP threads + tick).
        # The busy timeout only matters for an external lock holder now — with
        # a single connection no legitimate statement ever waits on another —
        # so fail fast (5s) and let the tick watchdog restart on a true stall
        # instead of pinning threads for 30s per request.
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=5)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(deck_ga_db.SCHEMA)
        self.conn.executescript(OPERATIONAL_SCHEMA)
        # The live-feed partial index is only chosen by the query planner
        # once table statistics exist; refresh them once per database.
        # (sqlite_stat1 itself only appears after the first ANALYZE.)
        try:
            has_stat = self.conn.execute(
                "SELECT 1 FROM sqlite_stat1 WHERE idx='idx_wu_done_recent'"
            ).fetchone()
        except sqlite3.OperationalError:
            has_stat = None
        if not has_stat:
            self.conn.execute("ANALYZE work_units")
        self._migrate()
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES('schema_version', ?)",
            (SCHEMA_VERSION,),
        )
        self.conn.commit()

        # GA machinery — built lazily (the vector matrix is ~0.5 GB to load) and
        # cached for the life of the process.
        self._vectors_dir = vectors_dir
        self._engine_root = engine_root
        self._oracle_gz = oracle_gz
        self._card_db_path = card_db_path
        self._land_table_cache = land_table_cache
        self._implemented_override = implemented_names
        self._graph = None
        self._lands = None
        self._card_prices = None
        self._implemented = None
        self._fill_universe = None
        self._card_meta = None
        self._land_table = None
        self._solver = None
        self._lock = __import__("threading").RLock()
        # Cached tracking-DB writer bound to the shared connection — see _ga().
        self._ga_db: "GARunDB | None" = None

    # -- GA machinery (lazy) -------------------------------------------------

    @property
    def implemented(self) -> set[str]:
        if self._implemented is None:
            if self._implemented_override is not None:
                self._implemented = self._implemented_override
            else:
                import argentum_coverage
                assert self._engine_root is not None, "server needs an engine checkout or card list"
                self._implemented = argentum_coverage.implemented_names(str(self._engine_root))
        return self._implemented

    @property
    def graph(self) -> deck_ga.CardGraph:
        if self._graph is None:
            assert self._vectors_dir is not None, "server needs the vector directory for mutation"
            self._graph = deck_ga.CardGraph(self._vectors_dir, self.implemented)
        return self._graph

    @property
    def lands(self) -> set[str]:
        if self._lands is None:
            assert self._oracle_gz is not None and Path(self._oracle_gz).is_file(), \
                "server needs the Scryfall oracle dump (type lines) for land classification"
            self._lands = deck_ga.land_names(Path(self._oracle_gz)) & self.implemented
        return self._lands

    @property
    def card_prices(self) -> dict | None:
        """card name -> USD price from the Scryfall oracle dump; None when the
        dump is unavailable (cost tracking is then skipped, never fatal)."""
        if self._card_prices is None:
            try:
                from card_prices import load_prices
                self._card_prices = load_prices(Path(self._oracle_gz))
            except (OSError, TypeError, ValueError):
                self._card_prices = False
        return self._card_prices or None

    def deck_cost(self, counts: dict[str, int]):
        """(estimated USD cost, unpriced distinct cards), or None if unknown."""
        prices = self.card_prices
        if prices is None:
            return None
        from card_prices import deck_cost
        return deck_cost(counts, prices)

    @property
    def fill_universe(self) -> list[str]:
        if self._fill_universe is None:
            self._fill_universe = [self.graph.name_for_stem(s) for s in self.graph.valid_stems]
        return self._fill_universe

    # -- PLAN.md pipeline machinery (lazy) ------------------------------------

    @property
    def card_meta(self) -> dict[str, dict]:
        """card name -> Scryfall fields, for the solver and vector mutation."""
        if self._card_meta is None:
            from mana_solver import load_card_meta
            assert self._card_db_path is not None and Path(self._card_db_path).is_file(), \
                "server needs the card database (atomic_cards.json) for the mana solver"
            self._card_meta = load_card_meta(Path(self._card_db_path))
        return self._card_meta

    @property
    def land_table(self) -> dict[str, dict]:
        if self._land_table is None:
            from mana_solver import get_or_build_land_table
            self._land_table = get_or_build_land_table(self.card_meta,
                                                       self._land_table_cache)
        return self._land_table

    @property
    def solver(self):
        if self._solver is None:
            from mana_solver import ManaBaseSolver
            self._solver = ManaBaseSolver(self.lands, land_table=self.land_table)
        return self._solver

    def _migrate(self) -> None:
        """Idempotent schema upgrades, applied on every connect.

        v2 (PLAN.md pipeline): a funnel `stage` on work units, the MESB
        archive's behavioural columns + per-opponent scores on candidates, and
        an archive_members table holding one incumbent per occupied cell.
        v3 (hyperparameter spec): a gauntlet_state table holding the dynamic
        gauntlet's membership. Existing rows keep their defaults, so legacy
        epochs are untouched.
        v4 (donor auth): an api_keys table (in OPERATIONAL_SCHEMA) holding
        per-donor worker tokens. The server token keeps working as the admin
        credential; keys authenticate worker endpoints only.
        v5 (leaderboard): a key_client_stats table (per key+worker
        contribution counters) and a work_units.key_id stamp recording which
        key leased each unit, so done/failed games attribute to a key.
        v6 (deck annotations): a candidate_notes table holding user-assigned
        nicknames and favorites, powering the panel's rename/star controls
        and the favorites view. Additive; un-annotated candidates simply
        have no row.
        v7 (user matches): user_decks / user_matches / match_games tables
        (in OPERATIONAL_SCHEMA, so CREATE TABLE IF NOT EXISTS covers the
        upgrade). Additive; the epoch pipeline never reads them.
        v8 (replay): nullable effort/version on units and series, an enqueue
        stamp for epoch units, and immutable build/card/profile cohort provenance.
        """
        epoch_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(epochs)")}
        if "paused" not in epoch_cols:
            self.conn.execute("ALTER TABLE epochs ADD COLUMN paused INTEGER NOT NULL DEFAULT 0")

        wu_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(work_units)")}
        if "stage" not in wu_cols:
            self.conn.execute(
                "ALTER TABLE work_units ADD COLUMN stage INTEGER NOT NULL DEFAULT 1")
        if "key_id" not in wu_cols:
            self.conn.execute("ALTER TABLE work_units ADD COLUMN key_id INTEGER")
        if "retries" not in wu_cols:
            self.conn.execute(
                "ALTER TABLE work_units ADD COLUMN retries INTEGER NOT NULL DEFAULT 0")
        for table in ("work_units", "match_games"):
            cols = {r[1] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            for col, decl in (("effort", "INTEGER"), ("effort_version", "TEXT")):
                if col not in cols:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")

            self.conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table}_key_client_done "
                f"ON {table}(key_id,client_id,completed_at) WHERE state='done'")
            order = "work_id" if table == "work_units" else "match_id,game_index"
            self.conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{table}_legacy_pending ON {table}({order}) "
                "WHERE state='pending' AND effort IS NULL")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS replay_cohorts (
              kind TEXT NOT NULL,
              cohort_id INTEGER NOT NULL,
              provenance_json TEXT NOT NULL,
              PRIMARY KEY (kind, cohort_id)
            )""")
        # Stamp every enqueue path once; existing units keep their historical inputs.
        # A scheduled effort applies from its first generation on. An effort game cut
        # off by the clock replays identically, so it starts with the longest limit.
        stamped_effort = """
            SELECT COALESCE(
              (SELECT s.value FROM json_each(e.config_json, '$.effort_schedule') AS s
               WHERE CAST(s.key AS INTEGER) <= NEW.generation
               ORDER BY CAST(s.key AS INTEGER) DESC LIMIT 1),
              json_extract(e.config_json, '$.effort'))
            FROM epochs AS e WHERE e.epoch_id=NEW.epoch_id"""
        self.conn.execute("DROP TRIGGER IF EXISTS stamp_epoch_replay")
        self.conn.execute(f"""
            CREATE TRIGGER IF NOT EXISTS stamp_epoch_effort
            AFTER INSERT ON work_units
            WHEN NEW.effort IS NULL AND ({stamped_effort}) IS NOT NULL
            BEGIN
              UPDATE work_units SET
                effort=({stamped_effort}),
                timeout_sec=MAX(timeout_sec, {MAX_RETRY_TIMEOUT_SEC}),
                effort_version=COALESCE(
                  (SELECT json_extract(config_json, '$.effort_version')
                   FROM epochs WHERE epoch_id=NEW.epoch_id), '{REPLAY_VERSION}')
              WHERE work_id=NEW.work_id;
            END""")
        um_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(user_matches)")}
        for col, decl in (("effort", "INTEGER"), ("effort_version", "TEXT")):
            if col not in um_cols:
                self.conn.execute(f"ALTER TABLE user_matches ADD COLUMN {col} {decl}")

        if "kind" not in um_cols:
            self.conn.execute(
                "ALTER TABLE user_matches ADD COLUMN kind TEXT NOT NULL DEFAULT 'user'")
        holdout_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(holdout_runs)")}
        if "auto_generation" not in holdout_cols:
            self.conn.execute("ALTER TABLE holdout_runs ADD COLUMN auto_generation INTEGER")
        cand_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(candidates)")}
        for col, decl in (("behavior_x", "REAL"), ("behavior_y", "REAL"),
                          ("behavior_z", "REAL"),
                          ("cell_x", "INTEGER"), ("cell_y", "INTEGER"),
                          ("cell_z", "INTEGER"),
                          ("fitness_F", "REAL"), ("opp_scores_json", "TEXT"),
                          ("est_cost_usd", "REAL"), ("cost_unpriced", "INTEGER")):
            if col not in cand_cols:
                self.conn.execute(f"ALTER TABLE candidates ADD COLUMN {col} {decl}")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS archive_members (
              epoch_id    INTEGER NOT NULL REFERENCES epochs(epoch_id),
              cell_x      INTEGER NOT NULL,
              cell_y      INTEGER NOT NULL,
              cell_z      INTEGER NOT NULL DEFAULT 0,
              cand_id     INTEGER,
              name        TEXT NOT NULL,
              behavior_x  REAL,
              behavior_y  REAL,
              behavior_z  REAL,
              fitness_F   REAL,
              updated_at  TEXT NOT NULL,
              PRIMARY KEY (epoch_id, cell_x, cell_y, cell_z)
            )""")
        # Additive migration: a pre-entropy (2D) archive_members lacks the z
        # axis. SQLite cannot ALTER a primary key, so rebuild the table to add
        # cell_z (old rows default to z-cell 0) + behavior_z. Idempotent: once
        # cell_z exists this is a no-op.
        am_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(archive_members)")}
        if "cell_z" not in am_cols:
            self.conn.execute("""
                CREATE TABLE archive_members_3d (
                  epoch_id    INTEGER NOT NULL REFERENCES epochs(epoch_id),
                  cell_x      INTEGER NOT NULL,
                  cell_y      INTEGER NOT NULL,
                  cell_z      INTEGER NOT NULL DEFAULT 0,
                  cand_id     INTEGER,
                  name        TEXT NOT NULL,
                  behavior_x  REAL,
                  behavior_y  REAL,
                  behavior_z  REAL,
                  fitness_F   REAL,
                  updated_at  TEXT NOT NULL,
                  PRIMARY KEY (epoch_id, cell_x, cell_y, cell_z)
                )""")
            self.conn.execute("""
                INSERT INTO archive_members_3d(epoch_id, cell_x, cell_y, cell_z, cand_id,
                      name, behavior_x, behavior_y, behavior_z, fitness_F, updated_at)
                SELECT epoch_id, cell_x, cell_y, 0, cand_id, name, behavior_x, behavior_y,
                       NULL, fitness_F, updated_at
                FROM archive_members""")
            self.conn.execute("DROP TABLE archive_members")
            self.conn.execute("ALTER TABLE archive_members_3d RENAME TO archive_members")
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS generation_funnel (
              epoch_id    INTEGER NOT NULL,
              generation  INTEGER NOT NULL,
              phase       TEXT NOT NULL DEFAULT 'stage1',
              PRIMARY KEY (epoch_id, generation)
            )""")
        # v3 (PLAN.md hyperparameter spec): the dynamic gauntlet's membership
        # state (active decks, core-vs-injected, Nash weights) as a JSON blob.
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS gauntlet_state (
              epoch_id    INTEGER NOT NULL PRIMARY KEY REFERENCES epochs(epoch_id),
              state_json  TEXT NOT NULL,
              updated_at  TEXT NOT NULL
            )""")
        # v6 (deck annotations): panel nicknames + favorites per candidate.
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS candidate_notes (
              cand_id    INTEGER PRIMARY KEY REFERENCES candidates(cand_id),
              nickname   TEXT,
              favorite   INTEGER NOT NULL DEFAULT 0,
              updated_at TEXT NOT NULL
            )""")

    # -- API keys (donor/worker auth) ------------------------------------------

    _API_KEY_COLS = ("key_id, name, token, created_at, revoked_at,"
                     " last_used_at, last_client_id, use_count")

    @staticmethod
    def _api_key_dict(row) -> dict:
        return dict(zip(("key_id", "name", "token", "created_at", "revoked_at",
                         "last_used_at", "last_client_id", "use_count"), row))

    def create_api_key(self, name: str) -> dict:
        """Mint a worker token.

        Keys are credentials for donors/hosts, not bindings to a client_id:
        any number of machines may share one key, and a key authenticates the
        worker endpoints (register/heartbeat/work/renew/results) only — admin
        endpoints stay on the server token. Names are labels for the panel.
        """
        name = (name or "").strip()
        if not name:
            raise C2Error("key name is required")
        token = "c2k_" + secrets.token_urlsafe(24)
        with self._lock:
            self.conn.execute(
                "INSERT INTO api_keys(name, token, created_at) VALUES (?, ?, ?)",
                (name, token, deck_ga_db._now()))
            self.conn.commit()
            return self._api_key_dict(self.conn.execute(
                f"SELECT {self._API_KEY_COLS} FROM api_keys WHERE token = ?",
                (token,)).fetchone())

    @_locked
    def list_api_keys(self) -> list[dict]:
        rows = self.conn.execute(
            f"SELECT {self._API_KEY_COLS} FROM api_keys ORDER BY key_id").fetchall()
        return [self._api_key_dict(r) for r in rows]

    @_locked
    def authenticate_api_key(self, token: str) -> dict | None:
        """The row for a valid, unrevoked key, else None."""
        row = self.conn.execute(
            f"SELECT {self._API_KEY_COLS} FROM api_keys"
            " WHERE token = ? AND revoked_at IS NULL", (token,)).fetchone()
        return self._api_key_dict(row) if row else None

    @_locked
    def _api_key_or_404(self, key_id: int) -> dict:
        row = self.conn.execute(
            f"SELECT {self._API_KEY_COLS} FROM api_keys WHERE key_id = ?",
            (key_id,)).fetchone()
        if row is None:
            raise C2Error(f"no such key {key_id}", 404)
        return self._api_key_dict(row)

    def revoke_api_key(self, key_id: int) -> dict:
        key = self._api_key_or_404(key_id)
        if not key["revoked_at"]:
            now = deck_ga_db._now()
            with self._lock:
                self.conn.execute("UPDATE api_keys SET revoked_at = ? WHERE key_id = ?",
                                  (now, key_id))
                self.conn.commit()
            key["revoked_at"] = now
        return key

    def restore_api_key(self, key_id: int) -> dict:
        key = self._api_key_or_404(key_id)
        if key["revoked_at"]:
            with self._lock:
                self.conn.execute("UPDATE api_keys SET revoked_at = NULL WHERE key_id = ?",
                                  (key_id,))
                self.conn.commit()
            key["revoked_at"] = None
        return key

    def delete_api_key(self, key_id: int) -> dict:
        """Remove a key's records entirely (panel/leaderboard no longer show
        it). Only revoked keys can be deleted — revoke first, so an active
        key (e.g. one the fleet is running on) cannot be removed by accident.
        The key's per-(key, client) stats go with it; work_units keeps its
        historical key_id stamp (no FK; the leaderboard ignores unknown ids).
        """
        key = self._api_key_or_404(key_id)
        if not key["revoked_at"]:
            raise C2Error("revoke the key before deleting it", 409)
        with self._lock:
            self.conn.execute("DELETE FROM key_client_stats WHERE key_id = ?",
                              (key_id,))
            self.conn.execute("DELETE FROM api_keys WHERE key_id = ?", (key_id,))
            self.conn.commit()
        return {"ok": True, "deleted": key}

    def rename_api_key(self, key_id: int, name: str) -> dict:
        name = (name or "").strip()
        if not name:
            raise C2Error("key name is required")
        self._api_key_or_404(key_id)
        with self._lock:
            self.conn.execute("UPDATE api_keys SET name = ? WHERE key_id = ?",
                              (name, key_id))
            self.conn.commit()
        return self._api_key_or_404(key_id)

    # -- candidate notes (panel nickname / favorite) ----------------------------

    def set_candidate_note(self, cand_id: int, nickname: str | None = None,
                           favorite: bool | None = None) -> dict:
        """Upsert a candidate's panel annotation. Either field may be None
        (leave it unchanged); an empty/whitespace nickname clears it.
        Returns the stored note."""
        if nickname is None and favorite is None:
            raise C2Error("nickname and/or favorite required")
        # Capture "provided" before normalizing: an empty nickname becomes
        # None (clear), which must not be confused with the leave-unchanged
        # sentinel.
        set_nickname = nickname is not None
        if set_nickname:
            nickname = nickname.strip()
            if len(nickname) > 80:
                raise C2Error("nickname too long (max 80 characters)")
            if not nickname:
                nickname = None
        now = deck_ga_db._now()
        with self._lock:
            if not self.conn.execute(
                    "SELECT 1 FROM candidates WHERE cand_id=?",
                    (cand_id,)).fetchone():
                raise C2Error(f"no such candidate {cand_id}", 404)
            row = self.conn.execute(
                "SELECT nickname, favorite FROM candidate_notes WHERE cand_id=?",
                (cand_id,)).fetchone()
            new_nick = (row[0] if row else None) if not set_nickname else nickname
            new_fav = ((row[1] if row else 0) if favorite is None
                       else (1 if favorite else 0))
            self.conn.execute("""
                INSERT INTO candidate_notes(cand_id, nickname, favorite, updated_at)
                VALUES(?,?,?,?)
                ON CONFLICT(cand_id) DO UPDATE SET
                  nickname=excluded.nickname, favorite=excluded.favorite,
                  updated_at=excluded.updated_at""",
                (cand_id, new_nick, new_fav, now))
            self.conn.commit()
        return {"cand_id": cand_id, "nickname": new_nick,
                "favorite": bool(new_fav), "updated_at": now}

    def candidate_notes(self) -> dict:
        """All stored notes keyed by cand_id (panel reads)."""
        with self._lock:
            rows = self.conn.execute(
                "SELECT cand_id, nickname, favorite, updated_at"
                " FROM candidate_notes").fetchall()
        return {r[0]: {"nickname": r[1], "favorite": bool(r[2]),
                       "updated_at": r[3]} for r in rows}

    def record_key_use(self, key_id: int, client_id: str | None = None) -> None:
        """Panel bookkeeping: when a key was last seen and from which client,
        plus the per-(key, client) request counter behind the leaderboard."""
        now = deck_ga_db._now()
        with self._lock:
            if client_id:
                self.conn.execute(
                    "UPDATE api_keys SET last_used_at = ?, last_client_id = ?,"
                    " use_count = use_count + 1 WHERE key_id = ?",
                    (now, client_id, key_id))
                self.conn.execute(
                    """INSERT INTO key_client_stats(key_id, client_id, first_seen,
                                                     last_seen, requests)
                       VALUES (?, ?, ?, ?, 1)
                       ON CONFLICT(key_id, client_id) DO UPDATE SET
                         requests = requests + 1, last_seen = excluded.last_seen""",
                    (key_id, client_id, now, now))
            else:
                self.conn.execute(
                    "UPDATE api_keys SET last_used_at = ?, use_count = use_count + 1"
                    " WHERE key_id = ?", (now, key_id))
            self.conn.commit()

    def _bump_key_stat(self, key_id: int, client_id: str, column: str) -> None:
        """Increment one cumulative leaderboard counter on a (key, client) row.
        Caller holds the lock."""
        assert column in ("games_done", "games_failed")
        now = deck_ga_db._now()
        self.conn.execute(
            f"""INSERT INTO key_client_stats(key_id, client_id, first_seen,
                                             last_seen, {column})
                VALUES (?, ?, ?, ?, 1)
                ON CONFLICT(key_id, client_id) DO UPDATE SET
                  {column} = {column} + 1, last_seen = excluded.last_seen""",
            (key_id, client_id, now, now))

    def leaderboard(self, hours: int = 0) -> list[dict]:
        with self._lock:
            return self._leaderboard(activity_hours(hours))

    def _leaderboard(self, hours: int) -> list[dict]:
        """Per-api-key contribution stats, ranked by games done, each carrying
        the individual workers (client_ids) that ran under it with their own
        counters. Units leased without a key (shared server token) are not
        attributed; counters start from the v5 deploy."""
        stats: dict[tuple[int, str], dict] = {}
        work_pairs = set()
        for row in self.conn.execute(
                "SELECT key_id, client_id, first_seen, last_seen, requests,"
                " games_done, games_failed FROM key_client_stats"):
            stats[(row[0], row[1])] = {
                "client_id": row[1], "first_seen": row[2], "last_seen": row[3],
                "requests": row[4], "games_done": row[5], "games_failed": row[6],
                "games_in_progress": 0,
            }
            if row[5] or row[6]:
                work_pairs.add((row[0], row[1]))
        if hours:
            cutoff = datetime.fromtimestamp(
                time.time() - hours * 3600, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
            for worker in stats.values():
                worker["games_done"] = 0
            for table in ("work_units", "match_games"):
                for key_id, client_id, count in self.conn.execute(
                        f"SELECT key_id,client_id,COUNT(*) FROM {table} "
                        "WHERE state='done' AND completed_at>=? AND key_id IS NOT NULL "
                        "AND client_id IS NOT NULL GROUP BY key_id,client_id", (cutoff,)):
                    pair = stats.setdefault(
                        (key_id, client_id),
                        {"client_id": client_id, "first_seen": None, "last_seen": None,
                         "requests": 0, "games_done": 0, "games_failed": 0,
                         "games_in_progress": 0})
                    pair["games_done"] += count
                    work_pairs.add((key_id, client_id))
        # Live queue: units currently assigned, per (key, client).
        for table in ("work_units", "match_games"):
            for key_id, client_id, n in self.conn.execute(
                    f"SELECT key_id, client_id, COUNT(*) FROM {table}"
                    " WHERE state='assigned' AND key_id IS NOT NULL"
                    " GROUP BY key_id, client_id"):
                pair = stats.setdefault(
                    (key_id, client_id),
                    {"client_id": client_id, "first_seen": None, "last_seen": None,
                     "requests": 0, "games_done": 0, "games_failed": 0,
                     "games_in_progress": 0})
                pair["games_in_progress"] += n
                work_pairs.add((key_id, client_id))
        columns = ("client_id", "first_seen", "last_heartbeat", "capacity",
                   "engine_commit", "info")
        registrations = {
            row[0]: dict(zip(columns, row)) for row in self.conn.execute(
                "SELECT client_id,first_seen,last_heartbeat,capacity,engine_commit,info "
                "FROM clients")}
        out = []
        for k in self.list_api_keys():
            activity = sorted(
                (s for (kid, _), s in stats.items() if kid == k["key_id"]),
                key=lambda s: (-s["games_done"], s["client_id"]))
            workers = []
            agg = {"games_done": 0, "games_failed": 0, "games_in_progress": 0,
                   "requests": 0, "last_seen": None}
            for w in activity:
                for col in ("games_done", "games_failed", "games_in_progress", "requests"):
                    agg[col] += w[col]
                if w["last_seen"] and (agg["last_seen"] is None
                                       or w["last_seen"] > agg["last_seen"]):
                    agg["last_seen"] = w["last_seen"]
                if (k["key_id"], w["client_id"]) not in work_pairs:
                    continue
                w["rate_per_h"] = activity_rate(w["games_done"], hours, w["first_seen"])
                w["registration"] = registrations.get(w["client_id"], {})
                w["last_game"] = self._worker_last_game(k["key_id"], w["client_id"])
                workers.append(w)
            out.append({"key_id": k["key_id"], "name": k["name"],
                        "revoked": bool(k["revoked_at"]), "workers": len(workers),
                        "rate_per_h": activity_rate(agg["games_done"], hours, k["created_at"]),
                        **agg, "clients": workers})
        out.sort(key=lambda r: (-r["games_done"], -r["requests"], r["key_id"]))
        return out

    def _worker_last_game(self, key_id: int, client_id: str) -> dict | None:
        latest = None
        for table, source in (("work_units", "epoch"), ("match_games", "match")):
            row = self.conn.execute(
                f"SELECT game_id,completed_at,metadata_json FROM {table} "
                "WHERE key_id=? AND client_id=? AND state='done' "
                "ORDER BY completed_at DESC LIMIT 1", (key_id, client_id)).fetchone()
            if row is None or (latest and (row[1] or "") <= (latest["completed_at"] or "")):
                continue
            try:
                metadata = json.loads(row[2]) if row[2] else {}
            except (TypeError, ValueError):
                metadata = row[2]
            latest = {"game_id": row[0], "source": source,
                      "completed_at": row[1], "metadata": metadata}
        return latest

    # -- PLAN.md new pipeline: helpers ----------------------------------------

    def _use_new_pipeline(self, config: EpochConfig) -> bool:
        """True when this epoch runs the PLAN.md MESB/lexicase pipeline."""
        return config.breed_strategy == "mesb-lexicase"

    def _use_funnel(self, config: EpochConfig) -> bool:
        return config.funnel is not None

    def _use_spec(self, config: EpochConfig) -> bool:
        """True when this epoch runs the PLAN.md hyperparameter spec profile
        (dynamic gauntlet, over-generation, incremental racing, Hall-of-Fame)."""
        return config.spec is not None

    def _spec_profile(self, config: EpochConfig):
        from gauntlet import SpecProfile
        return SpecProfile(config.spec)

    def _combatant_pool(self, config: EpochConfig) -> list[dict]:
        """The combatant reservoir for the spec gauntlet: the epoch's pool decks,
        all core (human benchmark) decks that Nash pruning never removes."""
        pool = []
        for p in config.pool:
            pool.append({"name": f"ref{len(pool)}", "path": str(p), "is_core": True})
        return pool

    def _load_gauntlet(self, epoch_id: int, config: EpochConfig):
        """Restore an epoch's GauntletManager, or build it fresh from the pool."""
        import gauntlet as gauntlet_mod
        profile = self._spec_profile(config)
        mgr = gauntlet_mod.GauntletManager(self._combatant_pool(config),
                                           profile["gauntlet_size"],
                                           prune_cap=profile.get("prune_cap"))
        row = self.conn.execute(
            "SELECT state_json FROM gauntlet_state WHERE epoch_id=?",
            (epoch_id,)).fetchone()
        if row is not None:
            mgr.load_state(json.loads(row[0]))
        return mgr

    def _save_gauntlet(self, epoch_id: int, mgr) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO gauntlet_state(epoch_id, state_json, updated_at)
               VALUES(?,?,?)""",
            (epoch_id, json.dumps(mgr.state()), deck_ga_db._now()))
        self.conn.commit()

    def _stage1_games(self, config: EpochConfig) -> int:
        """Stage 1 games per (candidate, opponent); the remainder of
        games_per_matchup is Stage 2, raced only by gate survivors."""
        if not self._use_funnel(config):
            return config.games_per_matchup
        n = int((config.funnel or {}).get("stage1_games_per_opp", 2))
        return max(1, min(n, config.games_per_matchup))

    def _funnel_knob(self, config: EpochConfig, key: str, default):
        return (config.funnel or {}).get(key, default)

    def _castability_min(self, config: EpochConfig) -> float:
        """Stage 0 castability threshold (PLAN.md §3.7 funnel knob)."""
        return float(self._funnel_knob(config, "castability_min", 0.85))

    def _ucb_confidence(self, config: EpochConfig) -> float:
        """Stage 1 gate confidence (PLAN.md default: UCB90)."""
        return float(self._funnel_knob(config, "ucb", 0.90))

    def _stage2_games_per_opp(self, config: EpochConfig) -> int:
        """Stage 2 games per (candidate, opponent): the matchup remainder,
        optionally capped by funnel.stage2_max_games — a per-candidate
        gauntlet budget spread evenly across the pool."""
        rest = config.games_per_matchup - self._stage1_games(config)
        cap = self._funnel_knob(config, "stage2_max_games", None)
        if cap is not None and config.pool:
            rest = min(rest, max(0, int(cap)) // len(config.pool))
        return rest

    def _static_gate(self, individuals: list, config: EpochConfig) -> list:
        """PLAN.md §3.7 Stage 0: deterministic legality + castability filter on
        solver-built candidates, before any game is queued. Legality = size
        floor + the non-basic copy cap; castability = the solver score at or
        above funnel.castability_min (default 0.85). User-supplied file seeds
        bypass the gate — they are curated, engine-validated inputs.

        Solver-built decks are castable and legal by construction, so this is
        a safety net that never empties a normal population; it exists so a
        generator bug cannot spend games on an uncastable deck. A fully
        rejected population is returned empty — the epoch errors if it cannot
        breed, rather than racing a deck the gate rejected."""
        return [ind for ind in individuals if self._static_gate_ok(ind.deck.counts, config)]

    def _static_gate_ok(self, counts: dict, config: EpochConfig) -> bool:
        """The per-deck half of :meth:`_static_gate` (same rule, reusable when
        side information — like a seed tier — must ride along through the gate)."""
        from mana_solver import BASIC_LANDS, castability_score
        cmin = self._castability_min(config)
        total = sum(counts.values())
        if total < config.deck_size:
            return False
        if any(n > 4 for c, n in counts.items() if c not in BASIC_LANDS):
            return False
        score = castability_score(counts, self.lands, self.card_meta,
                                  land_table=self.land_table)
        return score >= cmin

    def _genome_by_cand(self, cand_id: int):
        """SpellGenome of a recorded candidate (lands removed)."""
        from mana_solver import SpellGenome
        cards = dict(self.conn.execute(
            "SELECT card_name, count FROM cards WHERE cand_id=?", (cand_id,)).fetchall())
        return SpellGenome.from_deck(cards, self.lands)

    def _opp_scores_by_cand(self, cand_id: int) -> dict[str, float]:
        """{opponent: mean continuous score} stored for a candidate."""
        row = self.conn.execute(
            "SELECT opp_scores_json FROM candidates WHERE cand_id=?", (cand_id,)).fetchone()
        if row and row[0]:
            try:
                return {str(k): float(v) for k, v in json.loads(row[0]).items()}
            except (TypeError, ValueError):
                return {}
        return {}

    def _cand_id(self, gen_id: int, name: str) -> int | None:
        row = self.conn.execute(
            "SELECT cand_id FROM candidates WHERE gen_id=? AND name=?", (gen_id, name)).fetchone()
        return row[0] if row else None

    def _load_archive(self, epoch_id: int, config: EpochConfig):
        """Rebuild the epoch's MESB archive from archive_members + stored cell
        boundaries. An epoch with no stored archive gets an uncalibrated one."""
        grid = (self._spec_profile(config).grid if self._use_spec(config)
                else tuple(config.archive_grid))
        archive = deck_ga.MESBArchive(grid_shape=grid)
        bounds = self.conn.execute(
            "SELECT value FROM meta WHERE key=?", (f"archive_bounds_{epoch_id}",)).fetchone()
        rows = self.conn.execute(
            "SELECT a.cell_x, a.cell_y, a.cell_z, a.cand_id, a.name, a.behavior_x, "
            "a.behavior_y, a.behavior_z, a.fitness_F, c.games FROM archive_members a "
            "LEFT JOIN candidates c ON c.cand_id = a.cand_id WHERE a.epoch_id=?",
            (epoch_id,)).fetchall()
        if bounds is None or not rows:
            return archive
        b = json.loads(bounds[0])
        # New epochs store {"bounds": [[..], ..]}; pre-entropy epochs stored
        # {"x": [..], "y": [..]}. Normalize to the N-dim bounds list.
        archive.bounds = ([list(x) for x in b["bounds"]] if "bounds" in b
                          else [b["x"], b["y"]])
        n_dim = archive.n_dim
        for cx, cy, cz, cand_id, name, bx, by, bz, f, games in rows:
            # games is NULL for rows whose candidate is missing; the incumbent's
            # uncertainty is then simply unknown (race_checkpoint treats F as exact).
            meta = {"cand_id": cand_id}
            if games:
                meta["games"] = int(games)
            if n_dim == 2:
                archive.cells[(cx, cy)] = {"name": name, "F": f, "coords": (bx, by),
                                           "meta": meta}
            else:
                archive.cells[(cx, cy, cz)] = {"name": name, "F": f,
                                               "coords": (bx, by, bz), "meta": meta}
        return archive

    def _save_archive(self, epoch_id: int, archive) -> None:
        now = deck_ga_db._now()
        self.conn.execute("DELETE FROM archive_members WHERE epoch_id=?", (epoch_id,))
        for cell, inc in archive.cells.items():
            coords = inc.get("coords") or ()
            cz = cell[2] if len(cell) > 2 else 0
            self.conn.execute(
                """INSERT INTO archive_members(epoch_id, cell_x, cell_y, cell_z, cand_id,
                      name, behavior_x, behavior_y, behavior_z, fitness_F, updated_at)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
                (epoch_id, cell[0], cell[1], cz, (inc.get("meta") or {}).get("cand_id"),
                 inc["name"],
                 coords[0] if len(coords) > 0 else None,
                 coords[1] if len(coords) > 1 else None,
                 coords[2] if len(coords) > 2 else None,
                 inc["F"], now))
        if archive.bounds is not None:
            self.conn.execute(
                "INSERT OR REPLACE INTO meta(key, value) VALUES(?,?)",
                (f"archive_bounds_{epoch_id}", json.dumps({"bounds": archive.bounds})))
        self.conn.commit()

    # -- clients ---------------------------------------------------------------

    def heartbeat(self, client_id: str, capacity: int, engine_commit: str | None = None,
                  info: str | None = None) -> dict:
        now = deck_ga_db._now()
        with self._lock:
            self.conn.execute(
                """INSERT INTO clients(client_id, first_seen, last_heartbeat, capacity, engine_commit, info)
                   VALUES(?,?,?,?,?,?)
                   ON CONFLICT(client_id) DO UPDATE SET
                     last_heartbeat=excluded.last_heartbeat,
                     capacity=excluded.capacity,
                     engine_commit=COALESCE(excluded.engine_commit, clients.engine_commit),
                     info=COALESCE(excluded.info, clients.info)""",
                (client_id, now, now, capacity, engine_commit, info),
            )
            self.conn.commit()
        return {"ok": True, "lease_sec": self.LEASE_SEC, "max_attempts": self.MAX_ATTEMPTS}

    # -- queue ------------------------------------------------------------------

    def _release_expired_in(self, table: str, id_col: str, now: float) -> int:
        """Expiry handling for one lease table (work_units or match_games).
        Caller holds the lock."""
        expired = self.conn.execute(
            f"""SELECT {id_col}, attempts, client_id, key_id FROM {table}
               WHERE state='assigned' AND lease_until IS NOT NULL AND lease_until < ?""",
            (now,),
        ).fetchall()
        for ident, attempts, expired_client, expired_key in expired:
            if attempts >= self.MAX_ATTEMPTS:
                if (table == "work_units"
                        and self._retry_unit(ident, "timeout", "lease expired")):
                    continue

                self.conn.execute(
                    f"UPDATE {table} SET state='failed', error=?, "
                    f"client_id=NULL, lease_until=NULL WHERE {id_col}=?",
                    (f"lease expired after {attempts} attempts", ident),
                )
                if expired_key is not None and expired_client is not None:
                    self._bump_key_stat(expired_key, expired_client,
                                        "games_failed")
            else:
                self.conn.execute(
                    f"""UPDATE {table} SET state='pending', client_id=NULL, lease_until=NULL,
                       assigned_at=NULL WHERE {id_col}=?""",
                    (ident,),
                )
        return len(expired)

    def _retry_unit(self, work_id: int, kind: str, why: str) -> bool:
        """Requeue a legacy epoch unit with a longer timeout or a fresh seed.
        False for immutable replays, spent retries or a finished generation.
        Caller holds the lock and commits."""
        unit = self.conn.execute(
            """SELECT w.seed, w.timeout_sec FROM work_units w
               JOIN epochs e ON e.epoch_id=w.epoch_id
               WHERE w.work_id=? AND w.effort IS NULL
                 AND w.retries<? AND e.status='running'
                 AND w.generation>=e.current_generation""",
            (work_id, MAX_GAME_RETRIES)).fetchone()
        if unit is None:
            return False

        seed, timeout_sec = unit
        if kind == "reseed":
            seed = secrets.randbits(63)
        else:
            timeout_sec = max(timeout_sec, min(timeout_sec * 2, MAX_RETRY_TIMEOUT_SEC))

        self.conn.execute(
            """UPDATE work_units SET state='pending', seed=?, timeout_sec=?,
                   retries=retries+1, attempts=0, client_id=NULL, lease_until=NULL,
                   assigned_at=NULL, completed_at=NULL, row_text=NULL,
                   metadata_json=NULL, error=?
               WHERE work_id=?""",
            (seed, timeout_sec, f"requeued: {why}", work_id))

        return True

    def recover_bad_games(self, epoch_id: int, *, retry_failed: bool = False) -> dict:
        """Requeue the current generation's retryable games that were already
        recorded or failed, and reopen the matchups they had stopped.
        Explicit failed-game retries reset attempt limits without changing inputs."""
        with self._lock:
            epoch = self.conn.execute(
                "SELECT run_id, status, current_generation FROM epochs WHERE epoch_id=?",
                (epoch_id,)).fetchone()
            if epoch is None:
                raise C2Error(f"no epoch {epoch_id}", 404)

            run_id, status, gen = epoch
            if status != "running":
                raise C2Error(f"epoch {epoch_id} is not running", 409)

            requeued = 0
            units = self.conn.execute(
                """SELECT work_id, state, candidate, opp_name, seed, row_text, error
                   FROM work_units WHERE epoch_id=? AND generation=?
                     AND state IN ('done','failed')""", (epoch_id, gen)).fetchall()
            for work_id, state, candidate, opponent, seed, text, error in units:
                if state == "failed":
                    failed_result = deck_ga_db.parse_result_row(text or "") if retry_failed else None
                    if retry_failed and (not failed_result or not result_counts(failed_result)):
                        self.conn.execute(
                            """UPDATE work_units SET state='pending', attempts=0, retries=0,
                                   client_id=NULL, lease_until=NULL, assigned_at=NULL,
                                   completed_at=NULL, row_text=NULL, metadata_json=NULL,
                                   error='requeued: operator requested failed-game retry'
                               WHERE work_id=?""", (work_id,))
                        requeued += 1
                        if text:
                            self.conn.execute(
                                """DELETE FROM games WHERE opp_name=? AND seed=? AND cand_id IN (
                                       SELECT c.cand_id FROM candidates c
                                       JOIN generations g ON g.gen_id=c.gen_id
                                       WHERE g.run_id=? AND c.name=?)""",
                                (opponent, seed, run_id, candidate))
                    elif (error or "").startswith("lease expired"):
                        requeued += self._retry_unit(work_id, "timeout", "lease expired")
                    continue

                result = deck_ga_db.parse_result_row(text or "")
                kind = result and retry_kind(result)
                if not kind or not self._retry_unit(work_id, kind, result["drawReason"]):
                    continue

                requeued += 1
                self.conn.execute(
                    """DELETE FROM games WHERE opp_name=? AND seed=? AND cand_id IN (
                           SELECT c.cand_id FROM candidates c
                           JOIN generations g ON g.gen_id=c.gen_id
                           WHERE g.run_id=? AND c.name=?)""",
                    (opponent, seed, run_id, candidate))

            reopened = 0
            stopped = self.conn.execute(
                """SELECT candidate, opp_name FROM matchup_races
                   WHERE epoch_id=? AND generation=? AND status='inconclusive'
                     AND reason IN ('game_failure','unfinished_game')""",
                (epoch_id, gen)).fetchall()
            for candidate, opponent in stopped:
                rows = self.conn.execute(
                    """SELECT state, row_text FROM work_units WHERE epoch_id=?
                       AND generation=? AND candidate=? AND opp_name=?""",
                    (epoch_id, gen, candidate, opponent)).fetchall()
                if any(state == "failed"
                       or (state == "done" and not result_counts(
                           deck_ga_db.parse_result_row(text)))
                       for state, text in rows):
                    continue

                reopened += 1
                self.conn.execute(
                    """UPDATE matchup_races SET status='running', reason=NULL
                       WHERE epoch_id=? AND generation=? AND candidate=? AND opp_name=?""",
                    (epoch_id, gen, candidate, opponent))

            self.conn.commit()

        return {"ok": True, "requeued": requeued, "reopened_matchups": reopened}

    def release_expired_leases(self, now: float | None = None) -> int:
        """Assigned units whose lease ran out go back to the queue — or fail after
        MAX_ATTEMPTS. Returns the number of units touched (epoch + match)."""
        now = now if now is not None else time.time()
        with self._lock:
            n = self._release_expired_in("work_units", "work_id", now)
            n += self._release_expired_in("match_games", "game_id", now)
            if n:
                self.conn.commit()
            # A permanently failed game can be the last game of a tournament
            # series; make sure those still advance.
            for (mid,) in self.conn.execute(
                    """SELECT DISTINCT match_id FROM match_games
                       WHERE state='failed' AND match_id IS NOT NULL"""):
                self._advance_tournaments_for_match(mid)
        return n

    def assign_work(self, client_id: str, capacity: int,
                    key_id: int | None = None, replay_version: str | None = None) -> list[dict]:
        """Lease up to `capacity` pending units (FIFO) to `client_id`.

        `key_id` (when the requester authenticated with an api key) is stamped
        on the unit so its outcome attributes to that key on the leaderboard.
        """
        if replay_version not in (None, REPLAY_VERSION):
            raise C2Error("unsupported worker replay_version")

        eligible = "effort IS NULL" if replay_version is None else "(effort IS NULL OR effort_version=?)"
        with self._lock:
            self.release_expired_leases()
            out: list[dict] = []
            now = time.time()
            lease_until = now + self.LEASE_SEC
            now_iso = deck_ga_db._now()
            # On-demand user matches lease ahead of epoch units, so a submitted
            # series starts playing without waiting for the evolution backlog.
            mrows = self.conn.execute(
                f"""SELECT game_id, match_id, game_index, candidate, opp_name, seed,
                          deck_a_json, deck_b_json, agent, max_turns, timeout_sec,
                          effort, effort_version
                   FROM match_games WHERE state='pending'
                     AND {eligible}
                   ORDER BY match_id, game_index LIMIT ?""",
                (capacity,) if replay_version is None else (replay_version, capacity),
            ).fetchall()
            for r in mrows:
                self.conn.execute(
                    """UPDATE match_games SET state='assigned', client_id=?, lease_until=?,
                       assigned_at=?, attempts=attempts+1, key_id=? WHERE game_id=?""",
                    (client_id, lease_until, now_iso, key_id, r[0]),
                )
                out.append({
                    "game_id": r[0], "epoch_id": None, "generation": None,
                    "candidate": r[3], "opponent": r[4], "seed": r[5],
                    "deck_a": json.loads(r[6]), "deck_b": json.loads(r[7]),
                    "agent": r[8], "max_turns": r[9], "timeout_sec": r[10],
                    "effort": r[11], "effort_version": r[12],
                    "lease_sec": self.LEASE_SEC,
                })
            rows = self.conn.execute(
                f"""SELECT work_id, game_id, epoch_id, generation, candidate, opp_name, seed,
                          deck_a_json, deck_b_json, agent, max_turns, timeout_sec,
                          effort, effort_version
                   FROM work_units WHERE state='pending'
                     AND {eligible}
                     AND epoch_id NOT IN (SELECT epoch_id FROM epochs WHERE paused=1)
                   ORDER BY work_id LIMIT ?""",
                (capacity - len(mrows),) if replay_version is None
                else (replay_version, capacity - len(mrows)),
            ).fetchall()
            for r in rows:
                self.conn.execute(
                    """UPDATE work_units SET state='assigned', client_id=?, lease_until=?,
                       assigned_at=?, attempts=attempts+1, key_id=? WHERE work_id=?""",
                    (client_id, lease_until, now_iso, key_id, r[0]),
                )
            self.conn.commit()
        return out + [
            {
                "game_id": r[1], "epoch_id": r[2], "generation": r[3],
                "candidate": r[4], "opponent": r[5], "seed": r[6],
                "deck_a": json.loads(r[7]), "deck_b": json.loads(r[8]),
                "agent": r[9], "max_turns": r[10], "timeout_sec": r[11],
                "effort": r[12], "effort_version": r[13],
                "lease_sec": self.LEASE_SEC,
            }
            for r in rows
        ]

    def renew_leases(self, client_id: str, game_ids: list[str]) -> int:
        """Extend the lease on units a client is still working through (called by the
        client's heartbeat thread so long batches are not requeued mid-flight)."""
        lease_until = time.time() + self.LEASE_SEC
        renewed = 0
        with self._lock:
            for game_id in game_ids:
                for table, id_col in (("work_units", "game_id"), ("match_games", "game_id")):
                    cur = self.conn.execute(
                        f"UPDATE {table} SET lease_until=? WHERE {id_col}=? AND client_id=? "
                        "AND state='assigned'",
                        (lease_until, game_id, client_id),
                    )
                    renewed += cur.rowcount
            self.conn.commit()
        return renewed

    def release_leases(self, client_id: str, game_ids: list[str]) -> int:
        """Requeue units a client will not finish (it is shutting down). Unlike an
        expired lease, a released one does not count towards the unit's attempts."""
        released = 0

        with self._lock:
            for game_id in game_ids:
                for table in ("work_units", "match_games"):
                    cur = self.conn.execute(
                        f"""UPDATE {table} SET state='pending', client_id=NULL,
                           lease_until=NULL, assigned_at=NULL, attempts=MAX(attempts-1, 0)
                           WHERE game_id=? AND client_id=? AND state='assigned'""",
                        (game_id, client_id),
                    )

                    if not cur.rowcount:
                        continue

                    released += cur.rowcount
                    self._drop_if_cancelled(table, game_id)

            self.conn.commit()

        return released

    def _drop_if_cancelled(self, table: str, game_id: str) -> None:
        """Stopping an epoch or cancelling a match drops only what was pending
        then, so a unit requeued afterwards is dropped here. Caller holds the lock."""
        if table == "work_units":
            self.conn.execute(
                """UPDATE work_units SET state='failed', error='epoch stopped'
                   WHERE game_id=? AND state='pending' AND epoch_id IN
                   (SELECT epoch_id FROM epochs WHERE status='stopped')""",
                (game_id,),
            )
        else:
            self.conn.execute(
                """DELETE FROM match_games WHERE game_id=? AND state='pending'
                   AND match_id IN (SELECT match_id FROM user_matches
                                    WHERE cancelled_at IS NOT NULL)""",
                (game_id,),
            )

    def fail_leases(self, client_id: str, failures: list[tuple[str, str]]) -> int:
        """Record games the engine raised an error on. Each is tried again at once,
        up to MAX_ATTEMPTS, then fails for good without the timeout retries."""
        recorded = 0

        with self._lock:
            for game_id, error in failures:
                for table in ("work_units", "match_games"):
                    unit = self.conn.execute(
                        f"""SELECT attempts, key_id, effort FROM {table}
                            WHERE game_id=? AND client_id=? AND state='assigned'""",
                        (game_id, client_id),
                    ).fetchone()

                    if unit is None:
                        continue

                    attempts, key_id, effort = unit
                    state = "failed" if attempts >= self.MAX_ATTEMPTS else "pending"

                    # An effort game cut off by the clock replays the same moves, so
                    # it gets one more try, in case a faster host takes it.
                    if effort is not None and CLOCK_CUT_RE.search(error):
                        attempts = max(attempts, self.MAX_ATTEMPTS - 1)

                    self.conn.execute(
                        f"""UPDATE {table} SET state=?, error=?, client_id=NULL,
                           attempts=?, lease_until=NULL, assigned_at=NULL
                           WHERE game_id=?""",
                        (state, f"engine error: {error[:500]}", attempts, game_id),
                    )
                    recorded += 1

                    if state == "failed" and key_id is not None:
                        self._bump_key_stat(key_id, client_id, "games_failed")

                    self._drop_if_cancelled(table, game_id)

            self.conn.commit()

            # Advances any tournament waiting on a match game that just failed.
            self.release_expired_leases()

        return recorded

    def submit_result(self, game_id: str, client_id: str, row: str,
                      metadata: dict | None = None) -> dict:
        """Record one finished game. Returns {"accepted": bool, "reason": ...}."""
        metadata = dict(metadata or {})
        # The jsonl action stream rides in metadata; it is persisted as a file
        # (data_dir/streams/) and stripped before the DB row is written.
        stream = metadata.pop("stream", None)
        with self._lock:
            unit = self.conn.execute(
                "SELECT work_id, epoch_id, state, candidate, opp_name, seed, key_id, "
                "effort, effort_version, row_text, metadata_json "
                "FROM work_units WHERE game_id=?", (game_id,),
            ).fetchone()
            table, id_val = "work_units", None
            epoch_id = None
            tourney_match_id = None
            if unit is None:
                # User-match games live in match_games (no epoch machinery).
                munit = self.conn.execute(
                    "SELECT game_id, state, candidate, opp_name, seed, key_id, match_id, "
                    "effort, effort_version, row_text, metadata_json "
                    "FROM match_games WHERE game_id=?", (game_id,),
                ).fetchone()
                if munit is None:
                    raise C2Error(f"unknown game_id {game_id!r}", 404)
                table, id_val = "match_games", munit[0]
                unit = (munit[0], None, munit[1], munit[2], munit[3], munit[4], munit[5],
                        *munit[7:])
                tourney_match_id = munit[6]
            id_col = "work_id" if table == "work_units" else "game_id"
            (work_id, epoch_id, state, candidate, opp_name, seed, unit_key_id,
             effort, effort_version, prior_row, prior_metadata) = unit
            if table == "work_units":
                id_val = work_id
            if state == "done" and effort is None:
                return {"accepted": False, "reason": "already submitted"}
            parsed = deck_ga_db.parse_result_row(row)
            if parsed is None:
                raise C2Error("row is not a full 17-field results row", 422)
            # The row must describe THIS unit: same two bots (seat order may mirror)
            # and the same seed.
            bots = {parsed["seat0Bot"], parsed["seat1Bot"]}
            if bots != {candidate, opp_name} or int(parsed["seed"]) != seed:
                raise C2Error(
                    f"row does not match unit {game_id}: bots {sorted(bots)} seed {parsed['seed']}",
                    422,
                )
            if effort is None:
                kind = retry_kind(parsed)
                if (table == "work_units" and kind
                        and self._retry_unit(work_id, kind, parsed["drawReason"])):
                    self.conn.commit()
                    return {"accepted": True, "reason": "requeued"}

            cohort = None
            if effort is not None:
                if table == "work_units" and self._engine_root is not None:
                    expected_commit = self.conn.execute(
                        "SELECT r.engine_commit FROM runs r JOIN epochs e ON e.run_id=r.run_id "
                        "WHERE e.epoch_id=?", (epoch_id,),
                    ).fetchone()[0]
                    actual_commit = metadata.get("engine_commit")
                    if expected_commit and re.fullmatch(r"[0-9a-fA-F]{12,64}", expected_commit):
                        if (not isinstance(actual_commit, str)
                                or not re.fullmatch(r"[0-9a-fA-F]{12,64}", actual_commit)
                                or not (actual_commit.lower().startswith(expected_commit.lower())
                                        or expected_commit.lower().startswith(actual_commit.lower()))):
                            raise C2Error("replay engine_commit differs from epoch revision", 422)

                deck_a, deck_b, agent, max_turns = self.conn.execute(
                    f"SELECT deck_a_json, deck_b_json, agent, max_turns "
                    f"FROM {table} WHERE {id_col}=?", (id_val,),
                ).fetchone()
                try:
                    canonical_result, provenance = result_proof({
                        "effort": effort, "effort_version": effort_version, "seed": seed,
                        "deck_a": json.loads(deck_a), "deck_b": json.loads(deck_b),
                        "agent": agent, "max_turns": max_turns,
                    }, row, metadata)
                except (ValueError, TypeError, KeyError) as exc:
                    raise C2Error(str(exc), 422) from exc

                metadata["canonicalResultHash"] = canonical_result
                if state == "done":
                    if json.loads(prior_metadata or "{}").get("canonicalResultHash") != canonical_result:
                        raise C2Error("conflicting replay result for completed game", 422)
                    return {"accepted": False, "reason": "already submitted"}

                kind, cohort_id = "match", tourney_match_id
                if table == "work_units":
                    # Builds may change between generations, and so may effort.
                    generation = self.conn.execute(
                        "SELECT generation FROM work_units WHERE work_id=?", (work_id,),
                    ).fetchone()[0]
                    kind, cohort_id = f"epoch-g{generation}", epoch_id
                    provenance["budgetPolicy"] = re.sub(
                        r"effort=\d+", "effort=*", provenance["budgetPolicy"])
                existing = self.conn.execute(
                    "SELECT provenance_json FROM replay_cohorts WHERE kind=? AND cohort_id=?",
                    (kind, cohort_id),
                ).fetchone()
                if existing is not None and json.loads(existing[0]) != provenance:
                    raise C2Error("replay build/card/profile provenance differs from cohort", 422)

                if existing is None:
                    cohort = (kind, cohort_id, json.dumps(provenance))

            with (self.conn if effort is not None else nullcontext()):
                if cohort is not None:
                    self.conn.execute(
                        "INSERT INTO replay_cohorts(kind,cohort_id,provenance_json) VALUES(?,?,?)",
                        cohort,
                    )

                self.conn.execute(
                    f"""UPDATE {table} SET state='done', completed_at=?, row_text=?,
                       metadata_json=?, client_id=?, error=NULL WHERE {id_col}=?""",
                    (deck_ga_db._now(), row, json.dumps(metadata), client_id, id_val),
                )

                if unit_key_id is not None:
                    # Attribute the finished game to the key that leased the unit.
                    self._bump_key_stat(unit_key_id, client_id, "games_done")

                if epoch_id is not None and effort is not None:
                    self._ingest_game(epoch_id, row, game_id)

                self.conn.commit()

            if isinstance(stream, str) and stream:
                self._store_stream(game_id, stream)
            if table == "match_games":
                # A finished series game may complete a tournament matchup.
                self._advance_tournaments_for_match(tourney_match_id)
            if epoch_id is not None:
                if effort is None:
                    self._ingest_game(epoch_id, row, game_id)
                self.check_generations(epoch_id, candidate=candidate, opponent=opp_name)
        return {"accepted": True, "reason": "ok"}

    def _ga(self) -> "GARunDB":
        """Tracking-DB write side on the server's single shared connection.

        Every GA write used to open its own GARunDB connection per call. With
        WAL, a second connection deadlocks against this connection's open
        implicit write transactions: the same thread holds both and can only
        commit one at a time, so the second side's DDL/INSERT waits out the
        busy timeout and fails with "database is locked" (seen 2026-12-13 as a
        4.5h stall and again 2026-12-29 under fleet load). Worse, the failed
        write leaves the first connection's transaction open with a stale read
        snapshot, and every later write on it becomes an immediate SQLITE_BUSY
        upgrade conflict — all writer endpoints 500 while reads stay fine,
        until the tick watchdog restarts the process. One connection removes
        both failure modes. The tracking tables are derived data, so the
        per-call commits inside GARunDB methods are fine on the shared
        connection (they also make each write crash-safe immediately).
        """
        if self._ga_db is None:
            self._ga_db = GARunDB(self.db_path, conn=self.conn)
        return self._ga_db

    def _ingest_game(self, epoch_id: int, row: str, game_id: str) -> None:
        """Feed one finished game into the tracking tables (candidates/games)."""
        epoch = self.conn.execute(
            """SELECT e.run_id,w.generation,w.candidate FROM epochs e
               JOIN work_units w ON w.epoch_id=e.epoch_id
               WHERE e.epoch_id=? AND w.game_id=?""", (epoch_id, game_id)
        ).fetchone()
        run_id, generation, candidate = epoch
        db = self._ga()  # single shared connection — see _ga()
        try:
            db.bind(run_id)
            gen_row = db.conn.execute(
                "SELECT gen_id FROM generations WHERE run_id=? AND idx=?", (run_id, generation)
            ).fetchone()
            if gen_row is None:
                return  # generation not planned through the tracking db yet (should not happen)
            gen_id = gen_row[0]
            cands = dict(db.conn.execute(
                """SELECT c.name,c.cand_id FROM candidates c
                   JOIN generations g ON g.gen_id=c.gen_id
                   WHERE g.run_id=? AND c.name=?""", (run_id, candidate)
            ).fetchall())
            config = json.loads(self.conn.execute(
                "SELECT config_json FROM epochs WHERE epoch_id=?", (epoch_id,)
            ).fetchone()[0])
            pool_files = [Path(p) for p in json.loads(self.conn.execute(
                "SELECT pool_json FROM epochs WHERE epoch_id=?", (epoch_id,)
            ).fetchone()[0])]
            db.add_games(gen_id, [row], cands, pool_files)
        finally:
            db.close()

    # -- game action streams ---------------------------------------------------

    def known_game(self, game_id: str) -> bool:
        """True if game_id is a real work unit — the match-view API uses this to
        tell 'no such game' from 'stream not stored'."""
        if not _GAME_ID_RE.fullmatch(game_id or ""):
            return False
        with self._lock:
            for table in ("work_units", "match_games"):
                if self.conn.execute(
                    f"SELECT 1 FROM {table} WHERE game_id=?", (game_id,),
                ).fetchone() is not None:
                    return True
        return False

    def game_stream_file(self, game_id: str) -> Path | None:
        """Path to a game's stored action stream, or None if not stored.
        Callers should check known_game() first for a precise error."""
        if not _GAME_ID_RE.fullmatch(game_id or ""):
            return None
        for suffix in (".jsonl.gz", ".jsonl", ".jsonl.gz"):
            p = self.data_dir / "streams" / f"{game_id}{suffix}"
            if p.is_file():
                return p
        return None

    def read_game_stream(self, game_id: str) -> bytes | None:
        if not _GAME_ID_RE.fullmatch(game_id or ""):
            return None
        for suffix in (".jsonl.gz", ".jsonl", ".jsonl.gz"):
            p = self.data_dir / "streams" / f"{game_id}{suffix}"
            try:
                if suffix.endswith(".gz"):
                    with gzip.open(p, "rb") as stream:
                        return stream.read()
                return p.read_bytes()
            except FileNotFoundError:
                continue
        return None

    def _store_stream(self, game_id: str, text: str) -> None:
        """Persist a game's action stream under data_dir/streams/. Best effort:
        never fails the submit that carries it (the result is already committed)."""
        try:
            if not _GAME_ID_RE.fullmatch(game_id or ""):
                return
            data = text.encode("utf-8")
            if len(data) > STREAM_MAX_BYTES:
                print(f"[c2] stream for {game_id} too large ({len(data)} bytes) — skipped",
                      flush=True)
                return
            sdir = self.data_dir / "streams"
            sdir.mkdir(parents=True, exist_ok=True)
            tmp = sdir / f"{game_id}.jsonl.gz.tmp"
            with gzip.open(tmp, "wb", compresslevel=1) as stream:
                stream.write(data)
            tmp.replace(sdir / f"{game_id}.jsonl.gz")
        except OSError as exc:
            print(f"[c2] stream store failed for {game_id}: {exc}", flush=True)

    # -- epochs -------------------------------------------------------------------

    def create_epoch(self, config: EpochConfig) -> dict:
        if config.fitness_model is None:
            config.fitness_model = "downside"
        config.validate()
        if config.effort_schedule is not None:
            raise C2Error("effort_schedule is set at runtime, through the epoch effort endpoint")

        # Seed and pool decks must be playable: resolve DFC names, reject the rest
        # before any work is queued.
        for p in config.seed_decks + config.pool:
            _, counts = deck_ga.read_dck(Path(p), self.implemented)
            if not counts:
                raise C2Error(f"deck {p} is empty")
            unknown = sorted(c for c in counts if c not in self.implemented)
            if unknown:
                raise C2Error(f"deck {Path(p).name} has cards the engine does not implement: "
                              f"{', '.join(unknown[:5])}{'…' if len(unknown) > 5 else ''}")

        with self._lock:
            run_dir = self.data_dir / time.strftime("%Y%m%d-%H%M%S")
            run_dir.mkdir(parents=True, exist_ok=True)
            args = _ArgsForRun(
                seed=config.seed, agent=config.agent, population=config.population,
                games=config.games_per_matchup, threads=0, max_turns=config.max_turns,
                deck_size=config.deck_size, land_ratio=config.land_ratio, budget=config.budget,
                elites=config.elites, mutations=config.mutations_per_child,
            )
            db = self._ga()
            run_id = db.open_run(
                run_dir, args=args,
                engine_root=self._engine_root or Path("."),
                pool=[Path(p) for p in config.pool],
                seed_decks=config.seed_decks,
                land_target=round(config.deck_size * config.land_ratio),
            )
            db.close()
            cur = self.conn.execute(
                """INSERT INTO epochs(run_id, name, config_json, seed_decks_json, pool_json,
                                      max_generations, created_at, started_at)
                   VALUES(?,?,?,?,?,?,?,?)""",
                (run_id, config.name, json.dumps(config.__dict__),
                 json.dumps(config.seed_decks), json.dumps(config.pool),
                 config.max_generations, deck_ga_db._now(), deck_ga_db._now()),
            )
            epoch_id = cur.lastrowid
            self.conn.commit()

            # Seed under the lock so the tick and request threads never see a
            # half-built epoch or share the connection mid-write.
            try:
                self.advance_generation(epoch_id)
            except Exception:
                self.conn.rollback()
                self.conn.execute("UPDATE epochs SET status='stopped', finished_at=? WHERE epoch_id=?",
                                  (deck_ga_db._now(), epoch_id))
                self.conn.execute(
                    """UPDATE work_units SET state='failed', error='epoch stopped'
                       WHERE epoch_id=? AND state='pending'""", (epoch_id,))
                self.conn.commit()
                raise

        return {"epoch_id": epoch_id, "run_id": run_id, "run_dir": str(run_dir)}

    @_locked
    def epoch(self, epoch_id: int) -> dict | None:
        row = self.conn.execute(
            """SELECT epoch_id, run_id, name, status, current_generation, max_generations,
                      created_at, finished_at, paused FROM epochs WHERE epoch_id=?""",
            (epoch_id,),
        ).fetchone()
        if row is None:
            return None
        counts = dict(self.conn.execute(
            """SELECT state, COUNT(*) FROM work_units WHERE epoch_id=? AND generation=?
               GROUP BY state""", (epoch_id, row[4]),
        ).fetchall()) if row[4] >= 0 else {}
        return {
            "epoch_id": row[0], "run_id": row[1], "name": row[2], "status": row[3],
            "current_generation": row[4], "max_generations": row[5],
            "created_at": row[6], "finished_at": row[7],
            "paused": bool(row[8]),
            "queue": counts,
        }

    @_locked
    def list_epochs(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT epoch_id FROM epochs ORDER BY epoch_id"
        ).fetchall()
        return [e for e in (self.epoch(r[0]) for r in rows) if e]

    #: Breeding knobs that may be changed on a running epoch, with their checks.
    LIVE_BREED_PARAMS = {
        "epsilon": lambda v: v == "adaptive" or (isinstance(v, (int, float)) and 0 <= v <= 1),
        "epsilon_floor": lambda v: isinstance(v, (int, float)) and 0 <= v <= 1,
        "shrink": lambda v: isinstance(v, bool),
        "shrink_games": lambda v: isinstance(v, (int, float)) and v >= 0,
        "explore": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1,
        "exploit_top": lambda v: isinstance(v, (int, float)) and 0 < v <= 1,
        "one_child_per_cell": lambda v: isinstance(v, bool),
    }

    #: Spec-profile knobs that may be changed live; they live in `config.spec`.
    LIVE_SPEC_PARAMS = {
        "stage1_batch": lambda v: isinstance(v, int) and not isinstance(v, bool) and 1 <= v <= 1000,
        "matchup_racing": lambda v: isinstance(v, bool),
        "matchup_min_games": lambda v: isinstance(v, int) and not isinstance(v, bool)
                                        and 2 <= v <= 10000 and v % 2 == 0,
        "matchup_max_games": lambda v: isinstance(v, int) and not isinstance(v, bool)
                                        and 2 <= v <= 10000 and v % 2 == 0,
        "matchup_batch_games": lambda v: isinstance(v, int) and not isinstance(v, bool)
                                          and 2 <= v <= 10000 and v % 2 == 0,
        "archive_ci_halfwidth": valid_ci_halfwidth,
    }

    def update_breed_params(self, epoch_id: int, params: dict) -> dict:
        """Merge `params` into a running epoch's `breed_params`; a null value
        removes the key. Breeding changes apply to the next generation;
        matchup controls apply at the next batch. Spec-profile controls
        require a spec-mode epoch."""
        if not isinstance(params, dict) or not params:
            raise C2Error("params must be a non-empty JSON object")
        for k, v in params.items():
            check = self.LIVE_BREED_PARAMS.get(k) or self.LIVE_SPEC_PARAMS.get(k)
            if check is None:
                raise C2Error(f"breed param {k!r} cannot be changed live; allowed: "
                              f"{sorted(set(self.LIVE_BREED_PARAMS) | set(self.LIVE_SPEC_PARAMS))}")
            if v is None and k in self.LIVE_SPEC_PARAMS:
                raise C2Error(f"{k!r} cannot be removed; set a value")
            if v is not None and not check(v):
                raise C2Error(f"bad value for breed param {k!r}: {v!r}")
        with self._lock:
            row = self.conn.execute(
                "SELECT status, config_json FROM epochs WHERE epoch_id=?",
                (epoch_id,)).fetchone()
            if row is None:
                raise C2Error(f"no epoch {epoch_id}", 404)
            if row[0] != "running":
                raise C2Error(f"epoch {epoch_id} is {row[0]}, not running", 409)
            cfg = json.loads(row[1])
            merged = dict(cfg.get("breed_params") or {})
            spec_vals = {k: v for k, v in params.items() if k in self.LIVE_SPEC_PARAMS}
            if spec_vals:
                if cfg.get("spec") is None:
                    raise C2Error(f"epoch {epoch_id} is not a spec-mode epoch; "
                                  f"{sorted(spec_vals)} cannot be changed", 409)
                cfg["spec"] = {**cfg["spec"], **spec_vals}
                if cfg["spec"].get("matchup_min_games", 16) > cfg["spec"].get("matchup_max_games", 100):
                    raise C2Error("matchup_min_games cannot exceed matchup_max_games")
            for k, v in params.items():
                if k in self.LIVE_SPEC_PARAMS:
                    continue
                if v is None:
                    merged.pop(k, None)
                else:
                    merged[k] = v
            cfg["breed_params"] = merged
            self.conn.execute("UPDATE epochs SET config_json=? WHERE epoch_id=?",
                              (json.dumps(cfg), epoch_id))
            if "matchup_max_games" in spec_vals:
                self.conn.execute(
                    """UPDATE matchup_races SET status='running', reason=NULL
                       WHERE epoch_id=? AND generation=(
                           SELECT current_generation FROM epochs WHERE epoch_id=?)
                         AND status='inconclusive' AND reason='game_limit' AND queued<?""",
                    (epoch_id, epoch_id, spec_vals["matchup_max_games"]))
            if "matchup_min_games" in spec_vals:
                self.conn.execute(
                    """UPDATE matchup_races SET status='running', reason=NULL
                       WHERE epoch_id=? AND generation=(
                           SELECT current_generation FROM epochs WHERE epoch_id=?)
                         AND status IN ('advantage','disadvantage')
                         AND queued<?""",
                    (epoch_id, epoch_id, spec_vals["matchup_min_games"]))
            self.conn.commit()
        return {"ok": True, "breed_params": merged, "spec": cfg.get("spec")}

    def set_epoch_effort(self, epoch_id: int, effort: int) -> dict:
        """Change a running epoch's search effort from its next generation on.

        Games of one generation are compared with each other, so queued and
        running generations keep the effort (or clock limit) they started with.
        """
        if type(effort) is not int or effort < EFFORT_FLOOR:
            raise C2Error(f"effort must be an integer of at least {EFFORT_FLOOR}")

        try:
            effort, _ = validate_effort(effort, None)
        except ValueError as exc:
            raise C2Error(str(exc)) from exc

        with self._lock:
            row = self.conn.execute(
                "SELECT status, current_generation, config_json FROM epochs WHERE epoch_id=?",
                (epoch_id,)).fetchone()
            if row is None:
                raise C2Error(f"no epoch {epoch_id}", 404)

            status, current_generation, config_json = row
            if status != "running":
                raise C2Error(f"epoch {epoch_id} is {status}, not running", 409)

            queued_generation = self.conn.execute(
                "SELECT MAX(generation) FROM work_units WHERE epoch_id=?", (epoch_id,),
            ).fetchone()[0]
            first = 1 + max(current_generation,
                            -1 if queued_generation is None else queued_generation)

            cfg = json.loads(config_json)
            # A change that has not started yet is replaced; history stays.
            schedule = {gen: value for gen, value in (cfg.get("effort_schedule") or {}).items()
                        if int(gen) < first}
            schedule[str(first)] = effort
            cfg["effort_schedule"] = schedule

            self.conn.execute("UPDATE epochs SET config_json=? WHERE epoch_id=?",
                              (json.dumps(cfg), epoch_id))
            self.conn.commit()

        return {"ok": True, "effort": effort, "from_generation": first,
                "effort_schedule": schedule}

    def set_epoch_paused(self, epoch_id: int, paused: bool) -> dict:
        """Hold back, or hand out again, a running epoch's games. Games already
        leased finish and are recorded."""
        with self._lock:
            row = self.conn.execute(
                "SELECT status FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
            if row is None:
                raise C2Error(f"no epoch {epoch_id}", 404)

            if row[0] != "running":
                raise C2Error(f"epoch {epoch_id} is {row[0]}, not running", 409)

            self.conn.execute(
                "UPDATE epochs SET paused=? WHERE epoch_id=?", (int(paused), epoch_id))
            self.conn.commit()

        return {"ok": True, "paused": paused}

    def rename_epoch(self, epoch_id: int, name: str) -> dict:
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 120:
            raise C2Error("name must be 1-120 characters")

        name = name.strip()

        with self._lock:
            cur = self.conn.execute("UPDATE epochs SET name=? WHERE epoch_id=?", (name, epoch_id))
            if not cur.rowcount:
                raise C2Error(f"no epoch {epoch_id}", 404)

            self.conn.commit()

        return {"ok": True, "name": name}

    def stop_epoch(self, epoch_id: int) -> dict:
        with self._lock:
            row = self.conn.execute("SELECT status FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
            if row is None:
                raise C2Error(f"no epoch {epoch_id}", 404)
            if row[0] != "running":
                return {"ok": True, "status": row[0]}
            self.conn.execute(
                "UPDATE epochs SET status='stopped', finished_at=? WHERE epoch_id=?",
                (deck_ga_db._now(), epoch_id),
            )
            # Units still in flight stay with their clients (results are still accepted);
            # pending units are dropped.
            self.conn.execute(
                "UPDATE work_units SET state='failed', error='epoch stopped' "
                "WHERE epoch_id=? AND state='pending'", (epoch_id,),
            )
            self.conn.commit()
            return {"ok": True, "status": "stopped"}

    # -- the GA loop, server-side ---------------------------------------------------

    def advance_generation(self, epoch_id: int) -> None:
        """Plan (and enqueue) the epoch's next generation: seed decks at gen 0,
        bred children afterwards. Caller holds no lock; this is called from
        create_epoch and from check_generations under the state lock."""
        epoch = self.conn.execute(
            """SELECT e.current_generation, e.max_generations, e.config_json, e.run_id, e.status
               FROM epochs e WHERE epoch_id=?""", (epoch_id,),
        ).fetchone()
        if epoch is None or epoch[4] != "running":
            return
        current_gen, max_gens, config_json, run_id, status = epoch
        config = EpochConfig(**json.loads(config_json))
        next_gen = current_gen + 1
        if next_gen >= max_gens:
            self._finish_epoch(epoch_id, run_id, "complete")
            return

        run_dir = Path(self.conn.execute(
            "SELECT run_dir FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
        cand_dir = run_dir / f"gen-{next_gen}" / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        if self._use_spec(config):
            # Spec mode plans + enqueues the generation itself (over-generation
            # ramp, gauntlet racing, gen-0 tier seeds); the shared block below
            # is the legacy/funnel path.
            prebred = self._spec_meta_get(epoch_id, next_gen, "prebred") is not None
            if not prebred:
                self._advance_spec_generation(epoch_id, current_gen, next_gen,
                                              config, run_id, cand_dir)
            self.conn.execute(
                "UPDATE epochs SET current_generation=? WHERE epoch_id=?",
                (next_gen, epoch_id))
            self.conn.commit()
            if prebred:
                # Its games may already be done: judge its own recorded phase.
                self._check_spec_generation(epoch_id, next_gen, config)
            return

        population = self._population_for(epoch_id, run_id, config, current_gen, next_gen)

        db = self._ga()
        try:
            db.bind(run_id)
            gen_id = db.start_generation(next_gen,
                                         len(population) * len(config.pool) * config.games_per_matchup)
            names = [f"g{next_gen}_c{i:02d}" for i in range(len(population))]
            name_to_cand = {}
            for name, ind in zip(names, population):
                deck_file = cand_dir / f"{name}.dck"
                deck_ga.write_dck(deck_file, name, ind.deck.counts)
                name_to_cand[name] = db.add_candidate(
                    gen_id, name, ind.deck.counts, deck_file, lands=self.lands,
                    is_seed=ind.is_seed, parent_a=ind.parent_a, parent_b=ind.parent_b,
                    ops=ind.ops, cost=self.deck_cost(ind.deck.counts),
                )
            db.finish_generation(gen_id)
        finally:
            db.close()

        if self._use_funnel(config):
            self._enqueue_games(epoch_id, next_gen, names, config, stage=1,
                                n_games=self._stage1_games(config), offset=0)
            self._set_funnel_phase(epoch_id, next_gen, "stage1")
        else:
            self._enqueue_games(epoch_id, next_gen, names, config)
        self.conn.execute(
            "UPDATE epochs SET current_generation=? WHERE epoch_id=?", (next_gen, epoch_id))
        self.conn.commit()

    def _population_for(self, epoch_id: int, run_id: int, config: EpochConfig,
                        current_gen: int, next_gen: int) -> list["deck_ga.Individual"]:
        """Gen 0 from the seed decks; later generations bred from the ranked
        previous generation (elites + crossover children of the top half)."""
        rng = random.Random((config.breeding_seed or config.seed) + next_gen * 1009)
        if self._use_new_pipeline(config):
            return self._population_new_pipeline(epoch_id, run_id, config,
                                                 current_gen, next_gen, rng)
        if current_gen < 0:
            paths = sorted(config.seed_decks)[: max(config.population, config.elites)]
            population = []
            for p in paths:
                _, counts = deck_ga.read_dck(Path(p), self.implemented)
                population.append(deck_ga.Individual(
                    deck_ga.DeckState(counts, config.deck_size, config.land_ratio),
                    parent_a=f"seed:{Path(p).name}", is_seed=True,
                ))
            return population[: config.population]

        # Breed from the previous generation's recorded fitness.
        db = self._ga()
        try:
            gen_row = db.conn.execute(
                "SELECT gen_id FROM generations WHERE run_id=? AND idx=?", (run_id, current_gen)
            ).fetchone()
            gen_id = gen_row[0]
            prev = db.conn.execute(
                """SELECT name, fitness, incomplete, mutation_ops FROM candidates WHERE gen_id=?
                   ORDER BY fitness DESC, name""", (gen_id,),
            ).fetchall()
        finally:
            db.close()
        if not prev:
            raise C2Error(f"generation {current_gen} has no recorded candidates — cannot breed")

        # Rebuild the previous decks from their recorded card lists.
        db = self._ga()
        try:
            decks = {}
            ops_by_name: dict[str, list[str]] = {}
            for name, _fitness, _incomplete, mutation_ops in prev:
                cand_row = db.conn.execute(
                    "SELECT cand_id FROM candidates WHERE gen_id=? AND name=?", (gen_id, name)
                ).fetchone()
                cards = dict(db.conn.execute(
                    "SELECT card_name, count FROM cards WHERE cand_id=?", (cand_row[0],)
                ).fetchall())
                decks[name] = deck_ga.DeckState(cards, config.deck_size, config.land_ratio)
                try:
                    ops_by_name[name] = json.loads(mutation_ops) if mutation_ops else []
                except (TypeError, ValueError):
                    ops_by_name[name] = []
        finally:
            db.close()

        ranked = [name for name, _f, _i, _o in prev]
        # The offspring criterion is pluggable — same registry as the local
        # driver (deck_ga.BREED_STRATEGIES); the strategy owns lineage fields.
        ranked_pairs = [(n, deck_ga.Individual(decks[n], name=n,
                                                  ops=ops_by_name.get(n) or []))
                        for n in ranked]
        return deck_ga.breed_population(config.breed_strategy, deck_ga.BreedContext(
            ranked=ranked_pairs,
            population_size=config.population,
            elites=config.elites,
            mutations_per_child=config.mutations_per_child,
            budget=config.budget,
            graph=self.graph,
            lands=self.lands,
            fill_universe=self.fill_universe,
            rng=rng,
            strategy_params=config.breed_params,
        ))

    def _population_new_pipeline(self, epoch_id: int, run_id: int, config: EpochConfig,
                                 current_gen: int, next_gen: int,
                                 rng: random.Random) -> list["deck_ga.Individual"]:
        """PLAN.md generation model: tier-seeded gen 0, then ε-lexicase
        offspring bred from the persisted MESB archive (§1.1-1.2, §3.5)."""
        if current_gen < 0:
            if config.seed_strategy == "tiers":
                from mana_solver import SpellGenome
                from seeding import generate_seeds
                seed_genomes = []
                for p in sorted(config.seed_decks):
                    _, counts = deck_ga.read_dck(Path(p), self.implemented)
                    seed_genomes.append(SpellGenome.from_deck(counts, self.lands))
                pairs = generate_seeds(config.population, self.card_meta, self.graph, rng,
                                       seed_genomes=seed_genomes or None,
                                       allowed=self.implemented)
                population = []
                for genome, tier in pairs:
                    counts = self.solver.build_60(genome, self.card_meta)
                    population.append(deck_ga.Individual(
                        deck_ga.DeckState(counts, config.deck_size, config.land_ratio),
                        parent_a=f"seed:tier-{tier}", is_seed=True))
                return self._static_gate(population, config)
            paths = sorted(config.seed_decks)[: max(config.population, config.elites)]
            population = []
            for p in paths:
                _, counts = deck_ga.read_dck(Path(p), self.implemented)
                population.append(deck_ga.Individual(
                    deck_ga.DeckState(counts, config.deck_size, config.land_ratio),
                    parent_a=f"seed:{Path(p).name}", is_seed=True))
            return population[: config.population]

        archive = self._load_archive(epoch_id, config)
        incumbents = archive.incumbents()
        if not incumbents:
            raise C2Error(f"generation {next_gen}: MESB archive is empty — cannot breed")
        genomes: dict[str, object] = {}
        opp_scores: dict[str, dict[str, float]] = {}
        for inc in incumbents:
            cand_id = (inc.get("meta") or {}).get("cand_id")
            if cand_id is None:
                continue
            genomes[inc["name"]] = self._genome_by_cand(cand_id)
            opp_scores[inc["name"]] = self._opp_scores_by_cand(cand_id)
        params = dict(config.breed_params)
        params.setdefault("epsilon", config.lexicase_epsilon)
        offspring = deck_ga.breed_mesb_lexicase(deck_ga.BreedContext(
            ranked=[],
            population_size=config.population,
            elites=config.elites,
            mutations_per_child=config.mutations_per_child,
            budget=config.budget,
            graph=self.graph,
            lands=self.lands,
            fill_universe=self.fill_universe,
            rng=rng,
            strategy_params=params,
            opp_scores=opp_scores,
            archive=archive,
            genomes=genomes,
            solver=self.solver,
            card_meta=self.card_meta,
            deck_size=config.deck_size,
            land_ratio=config.land_ratio,
        ))
        return self._static_gate(offspring, config)

    def _candidate_decks(self, run_id: int, gen: int, names: list[str]) -> dict[str, dict]:
        """{candidate name: card counts} from the cards table — the deck lists
        the detailed fitness needs for its composition axis."""
        decks: dict[str, dict] = {}
        for name in names:
            row = self.conn.execute(
                """SELECT c.cand_id FROM candidates c JOIN generations g ON g.gen_id=c.gen_id
                   WHERE g.run_id=? AND g.idx=? AND c.name=?""", (run_id, gen, name)).fetchone()
            if row:
                decks[name] = dict(self.conn.execute(
                    "SELECT card_name, count FROM cards WHERE cand_id=?", (row[0],)).fetchall())
        return decks

    def _enqueue_games(self, epoch_id: int, gen: int, names: list[str],
                       config: EpochConfig, stage: int = 1,
                       n_games: int | None = None, offset: int = 0) -> None:
        """One work unit per candidate x pool deck x game, on the engine's paired
        seeds; seats mirror on odd games (candidate seat0 on even), exactly like
        the engine's vs-pool mode.

        With the funnel on this runs twice per generation: stage 1 for every
        candidate, then stage 2 (the remaining game indices) for gate survivors
        only. `offset` keeps stage 2's seeds distinct from stage 1's so the
        engine's common-random-number pairing still lines up per game index.
        """
        n_games = config.games_per_matchup if n_games is None else n_games
        pool_paths = [Path(p) for p in config.pool]
        pool_decks = []
        for i, p in enumerate(pool_paths):
            _, counts = deck_ga.read_dck(p, self.implemented)
            pool_decks.append({"name": f"ref{i}", "cards": counts, "path": str(p)})
        now_iso = deck_ga_db._now()
        run_row = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
        db = self._ga()
        try:
            with self._lock:
                for ci, cand_name in enumerate(names):
                    # Candidate deck contents come from the cards table (just written).
                    cand_row = db.conn.execute(
                        """SELECT c.cand_id FROM candidates c JOIN generations g ON g.gen_id=c.gen_id
                           WHERE g.run_id=? AND g.idx=? AND c.name=?""",
                        (run_row[0], gen, cand_name),
                    ).fetchone()
                    cards = dict(db.conn.execute(
                        "SELECT card_name, count FROM cards WHERE cand_id=?", (cand_row[0],)
                    ).fetchall())
                    cand_side = {"name": cand_name, "cards": cards}
                    for pi, pool in enumerate(pool_decks):
                        for g in range(offset, offset + n_games):
                            game_id = f"e{epoch_id}-g{gen}-{cand_name}-r{pi}-{g}"
                            seed = pool_seed_for(config.seed, pi, g)
                            candidate_seat0 = (g % 2 == 0)
                            deck_a = cand_side if candidate_seat0 else pool
                            deck_b = pool if candidate_seat0 else cand_side
                            self.conn.execute(
                                """INSERT INTO work_units(game_id, epoch_id, generation, candidate,
                                      opp_name, seed, deck_a_json, deck_b_json, agent, max_turns,
                                      timeout_sec, stage, created_at)
                                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                (game_id, epoch_id, gen, cand_name, pool["name"], seed,
                                 json.dumps(deck_a), json.dumps(deck_b), config.agent,
                                 config.max_turns, config.timeout_sec, stage, now_iso),
                            )
                self.conn.commit()
        finally:
            db.close()

    def check_generations(self, epoch_id: int, candidate: str | None = None,
                          opponent: str | None = None) -> None:
        """If the current generation has no unsettled units left, finish it
        (fitness, champion, breed) — which enqueues the next generation.

        With the funnel on, a generation settles in two stages (stage 1 for all,
        then stage 2 for UCB-gate survivors); `_check_funnel_generation` drives
        that. The legacy single-stage path below is unchanged.
        """
        epoch = self.conn.execute(
            "SELECT status, current_generation, config_json FROM epochs WHERE epoch_id=?",
            (epoch_id,)
        ).fetchone()
        if epoch is None or epoch[0] != "running" or epoch[1] < 0:
            return
        gen = epoch[1]
        config = EpochConfig(**json.loads(epoch[2]))
        if self._use_spec(config):
            self._check_spec_generation(epoch_id, gen, config, candidate, opponent)
            return
        if self._use_funnel(config):
            self._check_funnel_generation(epoch_id, gen, config)
            return
        unsettled = self.conn.execute(
            """SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND generation=?
               AND state IN ('pending','assigned')""", (epoch_id, gen),
        ).fetchone()[0]
        if unsettled > 0:
            return
        with self._lock:
            # Re-check under the lock: a result may have landed between the check
            # above and here. Also verify this generation is still the current
            # one — a concurrent submitter that got here first may have already
            # finished it and advanced (current_generation is the claim; without
            # this, two threads could breed the same generation twice).
            row = self.conn.execute(
                "SELECT status, current_generation FROM epochs WHERE epoch_id=?",
                (epoch_id,),
            ).fetchone()
            if row is None or row[0] != "running" or row[1] != gen:
                return
            unsettled = self.conn.execute(
                """SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND generation=?
                   AND state IN ('pending','assigned')""", (epoch_id, gen),
            ).fetchone()[0]
            if unsettled > 0:
                return
            self._finish_generation(epoch_id, gen)

    # -- two-stage racing funnel (PLAN.md §3.7) --------------------------------

    def _unsettled(self, epoch_id: int, gen: int) -> int:
        return self.conn.execute(
            """SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND generation=?
               AND state IN ('pending','assigned')""", (epoch_id, gen)).fetchone()[0]

    def _set_funnel_phase(self, epoch_id: int, gen: int, phase: str) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO generation_funnel(epoch_id, generation, phase)
               VALUES(?,?,?)""", (epoch_id, gen, phase))
        self.conn.commit()

    def _check_funnel_generation(self, epoch_id: int, gen: int, config: EpochConfig) -> None:
        """Drive a funnel generation through its stages. Stage 1 settles for
        every candidate; the UCB gate then enqueues stage 2 for the survivors —
        or finishes the generation when none survive. Caller holds no lock."""
        phase = self.conn.execute(
            "SELECT phase FROM generation_funnel WHERE epoch_id=? AND generation=?",
            (epoch_id, gen)).fetchone()
        phase = phase[0] if phase else "stage1"
        if phase == "done" or self._unsettled(epoch_id, gen) > 0:
            return
        with self._lock:
            row = self.conn.execute(
                "SELECT status, current_generation FROM epochs WHERE epoch_id=?",
                (epoch_id,)).fetchone()
            if row is None or row[0] != "running" or row[1] != gen:
                return
            if self._unsettled(epoch_id, gen) > 0:
                return
            if phase == "stage1":
                survivors = self._funnel_gate(epoch_id, gen, config)
                if survivors:
                    stage1 = self._stage1_games(config)
                    self._enqueue_games(epoch_id, gen, survivors, config, stage=2,
                                        n_games=self._stage2_games_per_opp(config),
                                        offset=stage1)
                    self._set_funnel_phase(epoch_id, gen, "stage2")
                else:
                    self._set_funnel_phase(epoch_id, gen, "done")
                    self._finish_generation(epoch_id, gen)
            elif phase in ("stage2", "archive"):
                self._set_funnel_phase(epoch_id, gen, "done")
                self._finish_generation(epoch_id, gen)

    def _funnel_gate(self, epoch_id: int, gen: int, config: EpochConfig) -> list[str]:
        """Stage 1 -> stage 2 gate: keep candidates whose stage-1 Hoeffding UCB
        is not below their target archive cell's incumbent. An empty cell — or an
        uncalibrated archive, as at gen 0 — always advances."""
        rows = [r[0] for r in self.conn.execute(
            """SELECT row_text FROM work_units
               WHERE epoch_id=? AND generation=? AND stage=1 AND state='done'
                 AND row_text IS NOT NULL""", (epoch_id, gen)).fetchall()]
        run_id = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
        names = [r[0] for r in self.conn.execute(
            "SELECT name FROM candidates c JOIN generations g ON g.gen_id=c.gen_id "
            "WHERE g.run_id=? AND g.idx=? ORDER BY c.name", (run_id, gen)).fetchall()]
        decks = self._candidate_decks(run_id, gen, names)
        stats = deck_ga.fitness_from_rows_detailed(
            rows, names, expected_per_candidate=self._stage1_games(config) * len(config.pool),
            decks=decks, card_meta=self.card_meta, lambda_consistency=config.fitness_lambda,
            size_penalty_k=config.size_penalty_k, size_penalty_target=config.size_penalty_target,
            fitness_model=config.fitness_model)
        archive = self._load_archive(epoch_id, config)
        confidence = self._ucb_confidence(config)
        survivors = []
        for name in names:
            s = stats[name]
            coords = archive.coords_from(s)
            cell = archive.locate_cell(*coords) if coords is not None else None
            incumbent = archive.cells.get(cell) if cell is not None else None
            if deck_ga.race_checkpoint(s, incumbent, config.fitness_lambda, confidence):
                survivors.append(name)
        return survivors

    # -- spec mode: the PLAN.md hyperparameter orchestration -------------------
    #
    # Flag-gated behind EpochConfig.spec; the legacy and funnel paths above are
    # untouched. A spec generation walks the phase state machine stored in
    # generation_funnel.phase: gen 0 is one batch (`gen0`); generations >= 1
    # run `stage1` (the over-generated, gate-surviving batch vs the active
    # gauntlet) then `race:<n>` (incremental UCB90 racing checkpoints), then
    # optionally `hof` (Hall-of-Fame injection + Nash re-prune) before the
    # generation settles and the next is bred.

    def _spec_meta_get(self, epoch_id: int, gen: int, kind: str):
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key=?",
            (f"spec_{kind}_{epoch_id}_{gen}",)).fetchone()
        return json.loads(row[0]) if row else None

    def _spec_meta_put(self, epoch_id: int, gen: int, kind: str, value) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES(?,?)",
            (f"spec_{kind}_{epoch_id}_{gen}", json.dumps(value)))
        self.conn.commit()

    def _resolve_gauntlet_deck(self, name: str, config: EpochConfig) -> dict:
        """Deck contents for a gauntlet member by name: `ref{i}` reads pool file
        i; an evolved Hall-of-Fame elite (`gX_cY`) reads its recorded cards."""
        if name.startswith("ref") and name[3:].isdigit():
            i = int(name[3:])
            if i >= len(config.pool):
                raise C2Error(f"gauntlet member {name!r} has no pool deck")
            _, counts = deck_ga.read_dck(Path(config.pool[i]), self.implemented)
            return counts
        row = self.conn.execute(
            """SELECT c.cand_id FROM candidates c JOIN generations g ON g.gen_id=c.gen_id
               WHERE c.name=? ORDER BY g.idx LIMIT 1""", (name,)).fetchone()
        if row is None:
            raise C2Error(f"gauntlet member {name!r} has no recorded deck")
        return dict(self.conn.execute(
            "SELECT card_name, count FROM cards WHERE cand_id=?", (row[0],)).fetchall())

    def _gauntlet_opponents(self, config: EpochConfig, mgr) -> list[dict]:
        """[{"name", "cards"}] for the gauntlet's active members, in order."""
        return [{"name": n, "cards": self._resolve_gauntlet_deck(n, config)}
                for n in mgr.active()]

    def _enqueue_gauntlet_games(self, epoch_id: int, gen: int, names: list[str],
                                config: EpochConfig, opp_decks: list[dict], stage: int,
                                games_per_opp: int, offset: int = 0) -> None:
        """One work unit per candidate x gauntlet deck x game index, on the
        engine's paired seeds; seats mirror on odd game indices exactly like
        `_enqueue_games`. `offset` continues the per-opponent game-index series
        so racing increments never reuse a seed."""
        now_iso = deck_ga_db._now()
        run_row = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
        db = self._ga()
        try:
            with self._lock:
                for cand_name in names:
                    cand_row = db.conn.execute(
                        """SELECT c.cand_id FROM candidates c JOIN generations g
                           ON g.gen_id=c.gen_id
                           WHERE g.run_id=? AND g.idx=? AND c.name=?""",
                        (run_row[0], gen, cand_name),
                    ).fetchone()
                    cards = dict(db.conn.execute(
                        "SELECT card_name, count FROM cards WHERE cand_id=?",
                        (cand_row[0],)).fetchall())
                    cand_side = {"name": cand_name, "cards": cards}
                    for pi, opp in enumerate(opp_decks):
                        for g in range(offset, offset + games_per_opp):
                            game_id = f"e{epoch_id}-g{gen}-{cand_name}-r{pi}-{g}"
                            seed = pool_seed_for(config.seed, pi, g)
                            candidate_seat0 = (g % 2 == 0)
                            deck_a = cand_side if candidate_seat0 else opp
                            deck_b = opp if candidate_seat0 else cand_side
                            self.conn.execute(
                                """INSERT INTO work_units(game_id, epoch_id, generation, candidate,
                                      opp_name, seed, deck_a_json, deck_b_json, agent, max_turns,
                                      timeout_sec, stage, created_at)
                                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                                (game_id, epoch_id, gen, cand_name, opp["name"], seed,
                                 json.dumps(deck_a), json.dumps(deck_b), config.agent,
                                 config.max_turns, config.timeout_sec, stage, now_iso),
                            )
                self.conn.commit()
        finally:
            db.close()

    def _insert_matchup_batch(self, epoch_id: int, gen: int, candidate: str,
                              opponent: str, opp_index: int,
                              offset: int, count: int, config: EpochConfig,
                              cand_json: str, opp_json: str) -> None:
        now = deck_ga_db._now()
        units = []
        for game in range(offset, offset + count):
            seed = secrets.randbits(63)
            deck_a, deck_b = ((cand_json, opp_json) if game % 2 == 0
                              else (opp_json, cand_json))
            units.append((f"e{epoch_id}-g{gen}-{candidate}-r{opp_index}-{game}",
                          epoch_id, gen, candidate, opponent, seed, deck_a, deck_b,
                          config.agent, config.max_turns, config.timeout_sec,
                          1 if offset == 0 else 2, now))
        self.conn.executemany(
            """INSERT INTO work_units(game_id, epoch_id, generation, candidate,
                   opp_name, seed, deck_a_json, deck_b_json, agent, max_turns,
                   timeout_sec, stage, created_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""", units)

    def _start_matchup_racing(self, epoch_id: int, gen: int, names: list[str],
                              config: EpochConfig, mgr, profile) -> None:
        """Queue balanced, independently seeded matches for every candidate."""
        opponents = self._gauntlet_opponents(config, mgr)
        run_id = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
        decks = self._candidate_decks(run_id, gen, names)
        batch = int(profile["matchup_min_games"])
        opp_jsons = [json.dumps(opp) for opp in opponents]

        with self.conn:
            for name in names:
                cand_json = json.dumps({"name": name, "cards": decks[name]})
                for index, (opp, opp_json) in enumerate(zip(opponents, opp_jsons)):
                    self.conn.execute(
                        """INSERT INTO matchup_races(epoch_id, generation, candidate, opp_name,
                               opp_index, queued, status)
                           VALUES(?,?,?,?,?,?, 'running')""",
                        (epoch_id, gen, name, opp["name"], index, batch))
                    self._insert_matchup_batch(epoch_id, gen, name, opp["name"], index,
                                               0, batch, config, cand_json, opp_json)
            self.conn.execute(
                """INSERT OR REPLACE INTO generation_funnel(epoch_id, generation, phase)
                   VALUES(?,?,'matchup')""", (epoch_id, gen))

    def _matchup_flow(self, epoch_id: int, gen: int, config: EpochConfig,
                      candidate: str | None = None, opponent: str | None = None) -> None:
        """Advance settled matchup batches without waiting on other opponents."""
        if candidate is not None and opponent is not None:
            matchups = self.conn.execute(
                """SELECT candidate, opp_name, opp_index, queued
                   FROM matchup_races WHERE epoch_id=? AND generation=?
                     AND candidate=? AND opp_name=? AND status='running'""",
                (epoch_id, gen, candidate, opponent)).fetchall()
        else:
            matchups = self.conn.execute(
                """SELECT r.candidate, r.opp_name, r.opp_index, r.queued
                   FROM matchup_races r
                   WHERE r.epoch_id=? AND r.generation=? AND r.status='running'
                     AND NOT EXISTS (
                       SELECT 1 FROM work_units w
                       WHERE w.epoch_id=r.epoch_id AND w.generation=r.generation
                         AND w.candidate=r.candidate AND w.opp_name=r.opp_name
                         AND w.state IN ('pending','assigned'))""",
                (epoch_id, gen)).fetchall()

        for name, opp, index, queued in matchups:
            self._judge_matchup(epoch_id, gen, config, name, opp, index, queued)

        remaining = self.conn.execute(
            """SELECT 1 FROM matchup_races
               WHERE epoch_id=? AND generation=? AND status='running' LIMIT 1""",
            (epoch_id, gen)).fetchone()
        if remaining is None and self._unsettled(epoch_id, gen) == 0:
            targets = dict(self.conn.execute(
                """SELECT candidate, SUM(queued) + SUM(
                       CASE WHEN reason IN ('game_failure', 'invalid_result', 'unfinished_game')
                            THEN 1 ELSE 0 END) FROM matchup_races
                   WHERE epoch_id=? AND generation=? GROUP BY candidate""",
                (epoch_id, gen)).fetchall())
            self._spec_meta_put(epoch_id, gen, "race", {"targets": targets, "active": []})
            self._settle_spec_generation(epoch_id, gen, config)

    def _judge_matchup(self, epoch_id: int, gen: int, config: EpochConfig,
                       candidate: str, opponent: str, opp_index: int,
                       queued: int) -> None:
        from matchup_stats import matchup_confidence

        units = self.conn.execute(
            """SELECT game_id, state, row_text, deck_a_json, deck_b_json
               FROM work_units WHERE epoch_id=? AND generation=?
                 AND candidate=? AND opp_name=? ORDER BY work_id""",
            (epoch_id, gen, candidate, opponent)).fetchall()
        if any(unit[1] in ("pending", "assigned") for unit in units):
            return

        scores = []
        reason = None
        if len(units) != queued or any(unit[1] != "done" for unit in units):
            reason = "game_failure"
        else:
            for index, (game_id, _, text, _, _) in enumerate(units):
                result = deck_ga_db.parse_result_row(text or "")
                if (game_id.rsplit("-", 1)[-1] != str(index) or result is None or
                        result["seat0Bot"] != (candidate if index % 2 == 0 else opponent) or
                        result["seat1Bot"] != (opponent if index % 2 == 0 else candidate) or
                        result["winnerBot"] not in ("", candidate, opponent)):
                    reason = "invalid_result"
                    break
                if not result_counts(result):
                    reason = "unfinished_game"
                    break
                scores.append(0.5 if not result["winnerBot"]
                              else float(result["winnerBot"] == candidate))

        profile = self._spec_profile(config)
        estimate = None
        if reason is None:
            pairs = [(scores[i] + scores[i + 1]) / 2.0 for i in range(0, len(scores), 2)]
            estimate = matchup_confidence(pairs, float(profile["matchup_confidence"]),
                                          float(profile["matchup_advantage"]))
            minimum = int(profile["matchup_min_games"])
            status = estimate["status"] if queued >= minimum else "inconclusive"
            if status == "inconclusive" and queued >= int(profile["matchup_max_games"]):
                reason = "game_limit"
            elif status == "inconclusive":
                count = min(max(int(profile["matchup_batch_games"]), minimum - queued),
                            int(profile["matchup_max_games"]) - queued)
                self._insert_matchup_batch(epoch_id, gen, candidate, opponent, opp_index,
                                           queued, count, config, units[0][3],
                                           units[0][4])
                queued += count
                status = "running"
        else:
            status = "inconclusive"

        self.conn.execute(
            """UPDATE matchup_races SET queued=?, status=?, reason=?,
                   mean=?, lower_bound=?, upper_bound=?
               WHERE epoch_id=? AND generation=? AND candidate=? AND opp_name=?""",
            (queued, status, reason, estimate["mean"] if estimate else None,
             estimate["lower"] if estimate else None, estimate["upper"] if estimate else None,
             epoch_id, gen, candidate, opponent))
        self.conn.commit()

    def _advance_spec_generation(self, epoch_id: int, current_gen: int, next_gen: int,
                                 config: EpochConfig, run_id: int, cand_dir: Path) -> None:
        """Plan + enqueue one spec-mode generation.

        Gen 0 scales to `num_seeds` tier-seeded decks (curated tiers race first,
        random walks after `seed_race_after` get only Stage-1 racing). Later
        generations over-generate on the ramp (`stage0_batch_for_gen`), pass the
        static gate, keep a diversity-preserving top-K, and race the active
        gauntlet's Stage-1 batch."""
        profile = self._spec_profile(config)
        mgr = self._load_gauntlet(epoch_id, config)
        rng = random.Random((config.breeding_seed or config.seed) + next_gen * 1009)
        if next_gen == 0:
            population, _tiers = self._spec_gen0_population(config, rng, profile)
        else:
            batch = profile.stage0_batch_for_gen(next_gen)
            breed_cfg = replace(config, population=batch)
            population = self._population_new_pipeline(epoch_id, run_id, breed_cfg,
                                                       current_gen, next_gen, rng)
            population = self._spec_topk(population, int(profile["stage1_batch"]), config)
            self._spec_meta_put(epoch_id, next_gen, "stage0", {
                "batch_target": batch, "raced": len(population)})
        db = self._ga()
        try:
            db.bind(run_id)
            gen_id = db.start_generation(next_gen, 0)
            names = [f"g{next_gen}_c{i:03d}" for i in range(len(population))]
            for name, ind in zip(names, population):
                deck_file = cand_dir / f"{name}.dck"
                deck_ga.write_dck(deck_file, name, ind.deck.counts)
                db.add_candidate(gen_id, name, ind.deck.counts, deck_file, lands=self.lands,
                                 is_seed=ind.is_seed, parent_a=ind.parent_a,
                                 parent_b=ind.parent_b, ops=ind.ops,
                                 cost=self.deck_cost(ind.deck.counts))
            db.finish_generation(gen_id)
        finally:
            db.close()
        if profile["matchup_racing"]:
            self._start_matchup_racing(epoch_id, next_gen, names, config, mgr, profile)
        elif next_gen == 0:
            self._enqueue_spec_gen0(epoch_id, 0, names, config, mgr, profile)
            self._set_funnel_phase(epoch_id, 0, "gen0")
        else:
            opps = self._gauntlet_opponents(config, mgr)
            per_opp = max(1, int(profile["stage1_games"]) // max(1, len(opps)))
            self._enqueue_gauntlet_games(epoch_id, next_gen, names, config, opps,
                                         stage=1, games_per_opp=per_opp)
            if profile["continuous"]:
                self._spec_flow_init(epoch_id, next_gen, config, names, mgr, profile)
                self._set_funnel_phase(epoch_id, next_gen, "flow")
            else:
                self._set_funnel_phase(epoch_id, next_gen, "stage1")

    def _spec_gen0_population(self, config: EpochConfig, rng: random.Random,
                              profile) -> tuple[list, list[str]]:
        """Gen 0 across the three seeding tiers (§2), walks ordered last so the
        `seed_race_after` cutoff lands on them; static-gated with the tier
        label preserved."""
        from mana_solver import SpellGenome
        from seeding import generate_seeds
        seed_genomes = []
        for p in sorted(config.seed_decks):
            _, counts = deck_ga.read_dck(Path(p), self.implemented)
            seed_genomes.append(SpellGenome.from_deck(counts, self.lands))
        pairs = generate_seeds(int(profile["num_seeds"]), self.card_meta, self.graph, rng,
                               seed_genomes=seed_genomes or None,
                               allowed=self.implemented)
        rank = {"shell": 0, "anchor": 1, "walk": 2}
        pairs.sort(key=lambda t: rank.get(t[1], 3))  # stable: walks end up last
        population: list = []
        tiers: list[str] = []
        for genome, tier in pairs:
            counts = self.solver.build_60(genome, self.card_meta)
            if not self._static_gate_ok(counts, config):
                continue
            population.append(deck_ga.Individual(
                deck_ga.DeckState(counts, config.deck_size, config.land_ratio),
                parent_a=f"seed:tier-{tier}", is_seed=True))
            tiers.append(tier)
        return population, tiers

    def _enqueue_spec_gen0(self, epoch_id: int, gen: int, names: list[str],
                           config: EpochConfig, mgr, profile) -> None:
        """Race the first `seed_race_after` seeds for the full `seed_games`
        budget; the remaining (random-walk-heavy) seeds get Stage-1 racing only."""
        opps = self._gauntlet_opponents(config, mgr)
        a = max(1, len(opps))
        full_per_opp = max(1, int(profile["seed_games"]) // a)
        rest_per_opp = max(1, int(profile["stage1_games"]) // a)
        n_full = min(len(names), int(profile["seed_race_after"]))
        if names[:n_full]:
            self._enqueue_gauntlet_games(epoch_id, gen, names[:n_full], config, opps,
                                         stage=1, games_per_opp=full_per_opp, offset=0)
        if names[n_full:]:
            self._enqueue_gauntlet_games(epoch_id, gen, names[n_full:], config, opps,
                                         stage=1, games_per_opp=rest_per_opp,
                                         offset=full_per_opp)
        self._spec_meta_put(epoch_id, gen, "gen0", {
            "full_raced": n_full, "rest": len(names) - n_full,
            "full_per_opp": full_per_opp, "rest_per_opp": rest_per_opp, "gauntlet": a})

    def _spec_topk(self, individuals: list, k: int, config: EpochConfig) -> list:
        """Diversity-preserving top-K (spec Stage 0 — no surrogate): bin the
        batch on genome-predicted behaviour (mean spell mana value as the
        pacing proxy, non-creature ratio as composition) over the batch's own
        percentile edges, then round-robin one candidate per occupied cell
        until K are chosen — the racing budget covers the batch's behavioural
        spread instead of clustering in one region."""
        if k <= 0 or len(individuals) <= k:
            return list(individuals)
        pts = []
        for ind in individuals:
            counts = ind.deck.counts
            y = deck_ga.composition_ratio(counts, self.card_meta)
            mvs = [float((self.card_meta.get(c) or {}).get("manaValue") or 0.0)
                   for c, n in counts.items() if n > 0 and c not in self.lands]
            x = (sum(mvs) / len(mvs)) if mvs else 0.0
            pts.append((x, y))
        # _spec_topk bins on its own two descriptors (mean spell MV x
        # composition), independent of the archive's axis count; use the first
        # two grid dimensions so a 3D archive_grid does not break the unpack.
        gx, gy = self._spec_profile(config).grid[:2]
        xs = np.percentile([p[0] for p in pts], np.linspace(0, 100, gx + 1))
        ys = np.percentile([p[1] for p in pts], np.linspace(0, 100, gy + 1))

        def _bin(v, bounds, n):
            i = int(np.searchsorted(bounds, v, side="right")) - 1
            return max(0, min(n - 1, i))

        cells: dict = {}
        for ind, (x, y) in zip(individuals, pts):
            cells.setdefault((_bin(x, xs, gx), _bin(y, ys, gy)), []).append(ind)
        buckets = [cells[c] for c in sorted(cells)]
        out: list = []
        while len(out) < k and any(buckets):
            for b in buckets:
                if b:
                    out.append(b.pop(0))
                    if len(out) >= k:
                        break
        return out

    def _check_spec_generation(self, epoch_id: int, gen: int, config: EpochConfig,
                               candidate: str | None = None,
                               opponent: str | None = None) -> None:
        """Drive a spec-mode generation through its phase state machine. Caller
        holds no lock (same contract as `_check_funnel_generation`)."""
        phase = self.conn.execute(
            "SELECT phase FROM generation_funnel WHERE epoch_id=? AND generation=?",
            (epoch_id, gen)).fetchone()
        phase = phase[0] if phase else "stage1"
        if phase == "matchup":
            with self._lock:
                row = self.conn.execute(
                    "SELECT status, current_generation FROM epochs WHERE epoch_id=?",
                    (epoch_id,)).fetchone()
                if row is not None and row[0] == "running" and row[1] == gen:
                    self._matchup_flow(epoch_id, gen, config, candidate, opponent)
            return
        if phase == "flow":
            with self._lock:
                row = self.conn.execute(
                    "SELECT status, current_generation FROM epochs WHERE epoch_id=?",
                    (epoch_id,)).fetchone()
                if row is not None and row[0] == "running" and row[1] == gen:
                    self._spec_flow(epoch_id, gen, config, candidate)
            return
        if phase == "done" or self._unsettled(epoch_id, gen) > 0:
            return
        with self._lock:
            row = self.conn.execute(
                "SELECT status, current_generation FROM epochs WHERE epoch_id=?",
                (epoch_id,)).fetchone()
            if row is None or row[0] != "running" or row[1] != gen:
                return
            if self._unsettled(epoch_id, gen) > 0:
                return
            if phase == "gen0":
                self._spec_gen0_complete(epoch_id, gen, config)
            elif phase == "stage1":
                self._spec_stage1_gate(epoch_id, gen, config)
            elif phase.startswith("race:"):
                self._spec_race_checkpoint(epoch_id, gen, config, int(phase[5:]))
            elif phase == "hof":
                self._spec_hof_complete(epoch_id, gen, config)
            elif phase == "archive":
                recheck = self._spec_meta_get(epoch_id, gen, "archive_recheck")
                if self._finish_generation(
                        epoch_id, gen, race_targets=recheck["targets"], advance=False):
                    self._spec_after_evaluation(epoch_id, gen, config)

    def _spec_gen0_complete(self, epoch_id: int, gen: int, config: EpochConfig) -> None:
        """Gen 0 settled: record fitness, fill the archive, calibrate the cell
        boundaries, then breed gen 1. No Hall-of-Fame at gen 0."""
        enq = dict(self.conn.execute(
            "SELECT candidate, COUNT(*) FROM work_units WHERE epoch_id=? AND generation=? "
            "GROUP BY candidate", (epoch_id, gen)).fetchall())
        if self._finish_generation(epoch_id, gen, race_targets=enq, advance=False):
            self._spec_post_advance(epoch_id, gen, config)

    def _spec_breed_topup(self, epoch_id: int, gen: int, config: EpochConfig,
                          n: int, run_id: int) -> list[str]:
        """Breed and persist up to `n` extra candidates for the current
        generation — the adaptive game-floor top-up (see `_spec_stage1_gate`).

        The batch is bred from the same archive the base generation used, with a
        salted rng so its stream differs from the base batch's; names continue on
        from the generation's existing candidate count and are returned so the
        caller can queue their stage-1 games. Returns [] if the static gate
        rejects every proposal (the caller then races what it has)."""
        run_dir = Path(self.conn.execute(
            "SELECT run_dir FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
        cand_dir = run_dir / f"gen-{gen}" / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        rng = random.Random((config.breeding_seed or config.seed) + gen * 1009 + 7919)
        breed_cfg = replace(config, population=n)
        population = self._population_new_pipeline(epoch_id, run_id, breed_cfg,
                                                   gen - 1, gen, rng)
        if not population:
            return []
        db = self._ga()
        try:
            db.bind(run_id)
            gen_id = db.conn.execute(
                "SELECT gen_id FROM generations WHERE run_id=? AND idx=?",
                (run_id, gen)).fetchone()[0]
            existing = db.conn.execute(
                "SELECT COUNT(*) FROM candidates WHERE gen_id=?", (gen_id,)).fetchone()[0]
            names = [f"g{gen}_c{i:03d}" for i in range(existing, existing + len(population))]
            for name, ind in zip(names, population):
                deck_file = cand_dir / f"{name}.dck"
                deck_ga.write_dck(deck_file, name, ind.deck.counts)
                db.add_candidate(gen_id, name, ind.deck.counts, deck_file, lands=self.lands,
                                 is_seed=ind.is_seed, parent_a=ind.parent_a,
                                 parent_b=ind.parent_b, ops=ind.ops,
                                 cost=self.deck_cost(ind.deck.counts))
        finally:
            db.close()
        return names

    # -- continuous racing (spec "continuous": True) ------------------------------
    # No phase barriers: every candidate advances on its own. Whenever its
    # in-flight games drop to a fraction of the last increment it is judged on
    # the games already finished, then either stopped or handed its next
    # increment while the stragglers are still running. The generation settles
    # once every candidate has stopped and no unit is unsettled.

    FLOW_TRIGGER = 0.25  # judge a candidate when <= this share of its last increment is in flight

    def _spec_flow_init(self, epoch_id: int, gen: int, config: EpochConfig,
                        names: list[str], mgr, profile) -> None:
        a = max(1, len(mgr.active()))
        state = {
            "a": a,
            "s1_per_opp": max(1, int(profile["stage1_games"]) // a),
            "step_per_opp": max(1, int(profile["race_step"]) // a),
            "max_per_opp": max(1, int(profile["max_games"]) // a),
            "empty_per_opp": max(1, int(profile["empty_cell_min_games"]) // a),
            "topup_wave": 0,
            "cands": {},
        }
        for n in names:
            state["cands"][n] = {"enq": state["s1_per_opp"], "last": state["s1_per_opp"] * a,
                                 "target": None, "st": "s1", "out": None}
        self._spec_meta_put(epoch_id, gen, "flow", state)

    def _spec_flow_inflight(self, epoch_id: int, gen: int, name: str) -> int:
        return self.conn.execute(
            """SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND generation=?
               AND candidate=? AND state IN ('pending','assigned')""",
            (epoch_id, gen, name)).fetchone()[0]

    def _spec_flow(self, epoch_id: int, gen: int, config: EpochConfig,
                   candidate: str | None = None) -> None:
        """Advance a continuous-racing generation. Caller holds the lock.
        `candidate` is the one whose result just landed; None (the server tick)
        sweeps every candidate, which also recovers from a missed trigger."""
        state = self._spec_meta_get(epoch_id, gen, "flow")
        if state is None:
            return
        cands = state["cands"]
        if candidate is not None and candidate not in cands:
            return  # a pre-bred next-generation game: its generation is not current yet
        names = [candidate] if candidate is not None else list(cands)
        changed = False
        for name in names:
            c = cands[name]
            if c["st"] == "done":
                continue
            if self._spec_flow_inflight(epoch_id, gen, name) > self.FLOW_TRIGGER * c["last"]:
                continue
            self._spec_flow_judge(epoch_id, gen, config, state, name)
            changed = True
        if changed or candidate is None:
            if self._spec_flow_topup(epoch_id, gen, config, state):
                changed = True
        if changed:
            self._spec_meta_put(epoch_id, gen, "flow", state)
        self._spec_prebreed(epoch_id, gen, config, state)
        if (all(c["st"] == "done" for c in cands.values())
                and self._unsettled(epoch_id, gen) == 0):
            # Settlement reads the legacy "race" record: a candidate is complete
            # when its games meet its target, so stops short of the budget (stage-1
            # culls, margin stops) record what was actually queued.
            targets = {n: (c["target"] if c["out"] in ("culled", "budget") and c["target"]
                           else c["enq"] * state["a"]) for n, c in cands.items()
                       if not (c["out"] == "culled" and c["target"] is None)}
            record = {"targets": targets, "active": [], "a": state["a"]}
            if state["topup_wave"]:
                record["topup_wave"] = state["topup_wave"]
            self._spec_meta_put(epoch_id, gen, "race", record)
            self._settle_spec_generation(epoch_id, gen, config)

    def _spec_prebreed(self, epoch_id: int, gen: int, config: EpochConfig,
                       state: dict) -> None:
        """Pipelined breeding: once the current generation's unassigned queue runs
        low (`prebreed_low_water` units) and every candidate has been through the
        stage-1 gate, breed and queue the next generation's stage 1 so workers
        have work while the tail finishes. Children come from the archive as it
        stands (without this generation's last settlements). Skipped before a
        Hall-of-Fame event, since that changes the gauntlet the children would
        race."""
        profile = self._spec_profile(config)
        low_water = int(profile["prebreed_low_water"])
        nxt = gen + 1
        if (low_water <= 0 or nxt >= config.max_generations
                or profile["matchup_racing"]
                or any(c["st"] == "s1" for c in state["cands"].values())
                or (gen > 0 and gen % int(profile["hof_interval"]) == 0)
                or self._spec_meta_get(epoch_id, nxt, "prebred") is not None):
            return
        pending = self.conn.execute(
            "SELECT COUNT(*) FROM work_units WHERE epoch_id=? AND generation=? "
            "AND state='pending'", (epoch_id, gen)).fetchone()[0]
        if pending > low_water:
            return
        run_id = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
        run_dir = Path(self.conn.execute(
            "SELECT run_dir FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
        cand_dir = run_dir / f"gen-{nxt}" / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        self._spec_meta_put(epoch_id, nxt, "prebred", True)
        self._advance_spec_generation(epoch_id, gen, nxt, config, run_id, cand_dir)

    def _spec_flow_judge(self, epoch_id: int, gen: int, config: EpochConfig,
                         state: dict, name: str) -> None:
        """Stage-1 gate or racing checkpoint for one candidate; either stops it or
        queues its next increment."""
        c = state["cands"][name]
        profile = self._spec_profile(config)
        ucb = float(profile["ucb"])
        margin = float(profile["race_margin"])
        a = state["a"]
        run_id = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
        rows = [r[0] for r in self.conn.execute(
            """SELECT row_text FROM work_units
               WHERE epoch_id=? AND generation=? AND candidate=? AND state='done'
                 AND row_text IS NOT NULL""", (epoch_id, gen, name)).fetchall()]
        stats = deck_ga.fitness_from_rows_detailed(
            rows, [name], expected_per_candidate=0,
            decks=self._candidate_decks(run_id, gen, [name]),
            card_meta=self.card_meta, lambda_consistency=config.fitness_lambda,
            size_penalty_k=config.size_penalty_k,
            size_penalty_target=config.size_penalty_target, fitness_model=config.fitness_model)
        s = stats[name]
        archive = self._load_archive(epoch_id, config)
        coords = archive.coords_from(s)
        cell = archive.locate_cell(*coords) if coords is not None else None
        inc = archive.cells.get(cell) if cell is not None else None
        if not deck_ga.race_checkpoint(s, inc, config.fitness_lambda, ucb):
            c["st"], c["out"] = "done", "culled"
            return
        if c["st"] == "s1":
            c["st"] = "race"
            c["target"] = (state["empty_per_opp"] if inc is None else state["max_per_opp"]) * a
        elif c["enq"] * a >= c["target"]:
            c["st"], c["out"] = "done", "budget"
            return
        elif deck_ga.race_precise(s, config.fitness_lambda, margin, ucb):
            c["st"], c["out"] = "done", "precise"
            return
        if c["enq"] * a >= c["target"]:
            c["st"], c["out"] = "done", "budget"
            return
        step = state["step_per_opp"]
        opps = self._gauntlet_opponents(config, self._load_gauntlet(epoch_id, config))
        self._enqueue_gauntlet_games(epoch_id, gen, [name], config, opps, stage=2,
                                     games_per_opp=step, offset=c["enq"])
        c["enq"] += step
        c["last"] = step * a

    def _spec_flow_topup(self, epoch_id: int, gen: int, config: EpochConfig,
                         state: dict) -> bool:
        """Game-floor top-up: once every candidate has been through the stage-1
        gate, breed an extra batch while the racers' projected total is short."""
        cands = state["cands"]
        floor = int(getattr(config, "min_games_per_gen", 0) or 0)
        if floor <= 0 or state["topup_wave"] >= 3 or any(c["st"] == "s1" for c in cands.values()):
            return False
        a = state["a"]
        projected = sum(c["target"] for c in cands.values() if c["target"])
        if projected >= floor:
            return False
        empty_target = state["empty_per_opp"] * a
        run_id = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
        mgr = self._load_gauntlet(epoch_id, config)
        new_names = self._spec_breed_topup(
            epoch_id, gen, config, max(1, -(-(floor - projected) // empty_target)), run_id)
        state["topup_wave"] += 1
        if not new_names:
            state["topup_wave"] = 3
            return True
        opps = self._gauntlet_opponents(config, mgr)
        self._enqueue_gauntlet_games(epoch_id, gen, new_names, config, opps, stage=1,
                                     games_per_opp=state["s1_per_opp"])
        for n in new_names:
            cands[n] = {"enq": state["s1_per_opp"], "last": state["s1_per_opp"] * a,
                        "target": None, "st": "s1", "out": None}
        return True

    def _spec_stage1_gate(self, epoch_id: int, gen: int, config: EpochConfig) -> None:
        """Stage 1 -> Stage 2 gate: keep candidates whose stage-1 Hoeffding UCB
        is not below their target cell's incumbent, then start incremental
        racing. Empty-cell targets race the shorter `empty_cell_min_games`
        budget; occupied-cell targets race to the `max_games` cap."""
        profile = self._spec_profile(config)
        mgr = self._load_gauntlet(epoch_id, config)
        rows = [r[0] for r in self.conn.execute(
            """SELECT row_text FROM work_units
               WHERE epoch_id=? AND generation=? AND stage=1 AND state='done'
                 AND row_text IS NOT NULL""", (epoch_id, gen)).fetchall()]
        run_id = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
        names = [r[0] for r in self.conn.execute(
            "SELECT name FROM candidates c JOIN generations g ON g.gen_id=c.gen_id "
            "WHERE g.run_id=? AND g.idx=? ORDER BY c.name", (run_id, gen)).fetchall()]
        decks = self._candidate_decks(run_id, gen, names)
        stats = deck_ga.fitness_from_rows_detailed(
            rows, names, expected_per_candidate=0, decks=decks,
            card_meta=self.card_meta, lambda_consistency=config.fitness_lambda,
            size_penalty_k=config.size_penalty_k, size_penalty_target=config.size_penalty_target,
            fitness_model=config.fitness_model)
        archive = self._load_archive(epoch_id, config)
        a = max(1, len(mgr.active()))
        step_per_opp = max(1, int(profile["race_step"]) // a)
        s1_per_opp = max(1, int(profile["stage1_games"]) // a)
        max_per_opp = max(1, int(profile["max_games"]) // a)
        empty_per_opp = max(1, int(profile["empty_cell_min_games"]) // a)
        ucb = float(profile["ucb"])
        # Re-entrant: a prior game-floor top-up wave may have left race state
        # behind. Gate only the candidates not already in it (the new batch).
        state = self._spec_meta_get(epoch_id, gen, "race")
        targets: dict[str, int] = dict(state["targets"]) if state else {}
        survivors: list[str] = list(state["active"]) if state else []
        known = set(survivors)
        for name in names:
            if name in known:
                continue
            s = stats[name]
            coords = archive.coords_from(s)
            cell = archive.locate_cell(*coords) if coords is not None else None
            inc = archive.cells.get(cell) if cell is not None else None
            if not deck_ga.race_checkpoint(s, inc, config.fitness_lambda, ucb):
                continue  # culled on stage-1 noise vs the cell incumbent
            survivors.append(name)
            targets[name] = (empty_per_opp if inc is None else max_per_opp) * a
        if not survivors and state is None:
            self._settle_spec_generation(epoch_id, gen, config)
            return
        # Adaptive game floor (min_games_per_gen): while the survivors' projected
        # total is short, breed an extra batch, persist it, and run it through this
        # same stage-1 gate (re-entering via the "stage1" phase) until the floor is
        # met or the small wave cap is hit.
        floor = int(getattr(config, "min_games_per_gen", 0) or 0)
        wave = int((state or {}).get("topup_wave", 0))
        empty_target = empty_per_opp * a
        if floor > 0 and wave < 3 and sum(targets.values()) < floor:
            gap = floor - sum(targets.values())
            new_names = self._spec_breed_topup(
                epoch_id, gen, config, max(1, -(-gap // empty_target)), run_id)
            if new_names:
                opps = self._gauntlet_opponents(config, mgr)
                per_opp = max(1, int(profile["stage1_games"]) // max(1, len(opps)))
                self._enqueue_gauntlet_games(epoch_id, gen, new_names, config, opps,
                                             stage=1, games_per_opp=per_opp)
                merged = dict(state or {})
                merged.update({"targets": targets, "active": survivors, "a": a,
                               "step_per_opp": step_per_opp, "s1_per_opp": s1_per_opp,
                               "topup_wave": wave + 1})
                self._spec_meta_put(epoch_id, gen, "race", merged)
                self._set_funnel_phase(epoch_id, gen, "stage1")
                return
        final = {"targets": targets, "active": survivors, "a": a,
                 "step_per_opp": step_per_opp, "s1_per_opp": s1_per_opp}
        if wave:
            final["topup_wave"] = wave
        self._spec_meta_put(epoch_id, gen, "race", final)
        opps = self._gauntlet_opponents(config, mgr)
        self._enqueue_gauntlet_games(epoch_id, gen, survivors, config, opps,
                                     stage=2, games_per_opp=step_per_opp,
                                     offset=s1_per_opp)
        self._set_funnel_phase(epoch_id, gen, "race:1")

    def _spec_race_checkpoint(self, epoch_id: int, gen: int, config: EpochConfig,
                              step_no: int) -> None:
        """One racing increment settled: UCB90-checkpoint every active racer
        against its target cell's incumbent, enqueue the next increment for the
        survivors still under budget, or settle the generation."""
        state = self._spec_meta_get(epoch_id, gen, "race")
        if state is None:
            self._settle_spec_generation(epoch_id, gen, config)
            return
        active = list(state["active"])
        targets = dict(state["targets"])
        step_per_opp = int(state["step_per_opp"])
        s1_per_opp = int(state["s1_per_opp"])
        profile = self._spec_profile(config)
        ucb = float(profile["ucb"])
        margin = float(profile["race_margin"])
        rows = [r[0] for r in self.conn.execute(
            """SELECT row_text FROM work_units
               WHERE epoch_id=? AND generation=? AND stage IN (1,2) AND state='done'
                 AND row_text IS NOT NULL""", (epoch_id, gen)).fetchall()]
        run_id = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
        decks = self._candidate_decks(run_id, gen, active)
        stats = deck_ga.fitness_from_rows_detailed(
            rows, active, expected_per_candidate=0, decks=decks,
            card_meta=self.card_meta, lambda_consistency=config.fitness_lambda,
            size_penalty_k=config.size_penalty_k, size_penalty_target=config.size_penalty_target,
            fitness_model=config.fitness_model)
        archive = self._load_archive(epoch_id, config)
        racing: list[str] = []
        for name in active:
            s = stats[name]
            if s["games"] >= targets.get(name, 0):
                continue  # budget reached (empty-cell racers finish early)
            coords = archive.coords_from(s)
            cell = archive.locate_cell(*coords) if coords is not None else None
            inc = archive.cells.get(cell) if cell is not None else None
            if not deck_ga.race_checkpoint(s, inc, config.fitness_lambda, ucb):
                continue  # culled at this checkpoint
            if deck_ga.race_precise(s, config.fitness_lambda, margin, ucb):
                # F is pinned to within +/- margin: more games add little. The
                # candidate is complete at the games it played, not its budget.
                targets[name] = s["games"]
                continue
            racing.append(name)
        state["targets"] = targets
        if racing:
            mgr = self._load_gauntlet(epoch_id, config)
            opps = self._gauntlet_opponents(config, mgr)
            self._enqueue_gauntlet_games(
                epoch_id, gen, racing, config, opps, stage=2,
                games_per_opp=step_per_opp, offset=s1_per_opp + step_no * step_per_opp)
            state["active"] = racing
            self._spec_meta_put(epoch_id, gen, "race", state)
            self._set_funnel_phase(epoch_id, gen, f"race:{step_no + 1}")
        else:
            self._settle_spec_generation(epoch_id, gen, config)

    def _settle_spec_generation(self, epoch_id: int, gen: int, config: EpochConfig) -> None:
        """A generation's racing is over: record it (per-candidate racing
        budgets judge completeness), then run the Hall-of-Fame event when due
        or breed the next generation."""
        state = self._spec_meta_get(epoch_id, gen, "race") or {}
        targets = dict(state.get("targets", {}))
        enq = dict(self.conn.execute(
            "SELECT candidate, COUNT(*) FROM work_units WHERE epoch_id=? AND generation=? "
            "GROUP BY candidate", (epoch_id, gen)).fetchall())
        if not self._finish_generation(
            epoch_id, gen,
            race_targets={n: targets.get(n, c) for n, c in enq.items()},
            advance=False):
            return
        self._spec_after_evaluation(epoch_id, gen, config)

    def _spec_after_evaluation(self, epoch_id: int, gen: int, config: EpochConfig) -> None:
        profile = self._spec_profile(config)
        if gen > 0 and gen % int(profile["hof_interval"]) == 0:
            self._start_hof_event(epoch_id, gen, config)
        else:
            self._spec_post_advance(epoch_id, gen, config)

    def _spec_post_advance(self, epoch_id: int, gen: int, config: EpochConfig) -> None:
        """Mark the generation done and finish-or-breed (the epilogue the
        funnel/legacy path runs inline in `_finish_generation`)."""
        self._set_funnel_phase(epoch_id, gen, "done")
        if gen + 1 >= config.max_generations:
            run_id = self.conn.execute(
                "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
            self._finish_epoch(epoch_id, run_id, "complete")
        else:
            self.advance_generation(epoch_id)

    def _start_hof_event(self, epoch_id: int, gen: int, config: EpochConfig) -> None:
        """Hall-of-Fame injection (§1.3): add the highest-F evolved elites from
        distinct archive cells to the gauntlet, then queue the two maintenance
        batches — recalibration games for the occupied incumbents on the new
        gauntlet (stage 3) and the round-robin payoff matrix over the active
        gauntlet (stage 4). Nash re-pruning runs when those settle."""
        profile = self._spec_profile(config)
        mgr = self._load_gauntlet(epoch_id, config)
        archive = self._load_archive(epoch_id, config)

        def gen_idx(name: str) -> int:
            row = self.conn.execute(
                """SELECT g.idx FROM candidates c JOIN generations g ON g.gen_id=c.gen_id
                   WHERE c.name=? ORDER BY g.idx LIMIT 1""", (name,)).fetchone()
            return row[0] if row else -1

        elites = [inc for inc in archive.incumbents()
                  if (inc.get("meta") or {}).get("cand_id") is not None
                  and gen_idx(inc["name"]) >= 1          # evolved, not gen-0 seeds
                  and inc["name"] not in mgr.members]
        elites.sort(key=lambda inc: (-inc["F"], inc["name"]))
        injected: list[str] = []
        for inc in elites:
            if len(injected) >= int(profile["hof_inject"]):
                break
            if mgr.add_hof(inc["name"]):
                injected.append(inc["name"])  # distinct cells by construction
        self._save_gauntlet(epoch_id, mgr)
        opps = self._gauntlet_opponents(config, mgr)  # includes the injections
        a = max(1, len(opps))
        now_iso = deck_ga_db._now()
        inserted = 0
        with self._lock:
            for inc in archive.incumbents():
                n_opponents = sum(opp["name"] != inc["name"] for opp in opps)
                if not n_opponents:
                    continue

                per_opp = max(2, 2 * (
                    (int(profile["hof_recal_games"]) + 2 * n_opponents - 1)
                    // (2 * n_opponents)))
                inserted += self._enqueue_archive_measurements(
                    epoch_id, gen, config, [inc], opps, per_opp, 3, "recal")

            # Payoff matrix: round-robin the active gauntlet, seats alternating.
            pairs = [(i, j) for i in range(a) for j in range(i + 1, a)]
            for pi, (i, j) in enumerate(pairs):
                da, db_ = opps[i], opps[j]
                for g in range(int(profile["hof_payoff_games"])):
                    a_seat0 = (g % 2 == 0)
                    self.conn.execute(
                        """INSERT INTO work_units(game_id, epoch_id, generation, candidate,
                              opp_name, seed, deck_a_json, deck_b_json, agent, max_turns,
                              timeout_sec, stage, created_at)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (f"e{epoch_id}-g{gen}-pay-{i}-{j}-{g}", epoch_id, gen,
                         da["name"], db_["name"], pool_seed_for(config.seed, 700 + pi, g),
                         json.dumps(da if a_seat0 else db_),
                         json.dumps(db_ if a_seat0 else da), config.agent,
                         config.max_turns, config.timeout_sec, 4, now_iso),
                    )
                    inserted += 1
            self.conn.commit()
        self._spec_meta_put(epoch_id, gen, "hof", {
            "injected": injected, "gauntlet": mgr.active(), "units": inserted})
        self._set_funnel_phase(epoch_id, gen, "hof")

    def _spec_hof_complete(self, epoch_id: int, gen: int, config: EpochConfig) -> None:
        """The Hall-of-Fame maintenance games settled: refresh the incumbents'
        fitness on the new gauntlet, recompute the Nash mixture from the
        round-robin payoff matrix, prune, then breed the next generation."""
        units = self.conn.execute(
            """SELECT candidate, opp_name, row_text, game_id FROM work_units
               WHERE epoch_id=? AND generation=? AND stage IN (3,4) AND state='done'
                 AND row_text IS NOT NULL""", (epoch_id, gen)).fetchall()
        recal: dict[str, list[str]] = {}
        payoff: dict[tuple[str, str], list[float]] = {}
        for cand, opp, row, game_id in units:
            if "-recal-" in game_id:
                recal.setdefault(cand, []).append(row)
                continue
            winner = row.split(",")[6]
            ent = payoff.setdefault((cand, opp), [0.0, 0.0])
            ent[1] += 1
            if winner == cand:
                ent[0] += 1.0
            elif not winner:
                ent[0] += 0.5
        matrix = {(x, y): w / g for (x, y), (w, g) in payoff.items() if g}
        mgr = self._load_gauntlet(epoch_id, config)
        before = mgr.active()
        mgr.recompute_nash(matrix)
        self._save_gauntlet(epoch_id, mgr)
        after = mgr.active()
        if recal:
            archive = self._load_archive(epoch_id, config)
            self._refresh_archive_history(
                epoch_id, config, archive, [inc["name"] for inc in archive.incumbents()])
            self._save_archive(epoch_id, archive)
        hof_meta = self._spec_meta_get(epoch_id, gen, "hof") or {}
        hof_meta["pruned"] = [n for n in before if n not in after]
        hof_meta["nash"] = {n: mgr.members[n]["nash_weight"] for n in after}
        self._spec_meta_put(epoch_id, gen, "hof", hof_meta)
        self._spec_post_advance(epoch_id, gen, config)

    def _archive_opponents(self, epoch_id: int, config: EpochConfig) -> list[dict]:
        if self._use_spec(config):
            return self._gauntlet_opponents(config, self._load_gauntlet(epoch_id, config))
        return [{"name": f"ref{i}", "cards": deck_ga.read_dck(Path(p), self.implemented)[1]}
                for i, p in enumerate(config.pool)]

    def _archive_history_stats(self, epoch_id: int, config: EpochConfig,
                               names: list[str], opponents: list[dict] | None = None) -> dict:
        """Combine independent, completed training games against the active corpus."""
        if not names:
            return {}
        opponents = self._archive_opponents(epoch_id, config) if opponents is None else opponents
        active = {opp["name"] for opp in opponents}
        placeholders = ",".join("?" for _ in names)
        units = self.conn.execute(
            f"""SELECT candidate, opp_name, seed, row_text FROM work_units
                WHERE epoch_id=? AND candidate IN ({placeholders}) AND state='done'
                  AND stage IN (1,2,3,5) AND agent=? AND max_turns=? AND timeout_sec>=?
                ORDER BY work_id""",
            (epoch_id, *names, config.agent, config.max_turns, config.timeout_sec)).fetchall()
        seen = set()
        rows = {name: [] for name in names}
        for name, opp, seed, text in units:
            result = deck_ga_db.parse_result_row(text or "")
            if (opp == name or opp not in active or result is None or not result_counts(result)
                    or result["winnerBot"] not in ("", name, opp)):
                continue
            seat0 = result["seat0Bot"] == name
            if ((result["seat1Bot"] if seat0 else result["seat0Bot"]) != opp
                    or (not seat0 and result["seat1Bot"] != name)):
                continue
            key = (name, opp, seed, seat0)
            if key not in seen:
                seen.add(key)
                rows[name].append(text)

        run_id = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()[0]
        decks = {name: {} for name in names}
        for name, card, count in self.conn.execute(
                f"""SELECT c.name, a.card_name, a.count FROM cards a
                    JOIN candidates c ON c.cand_id=a.cand_id
                    JOIN generations g ON g.gen_id=c.gen_id
                    WHERE g.run_id=? AND c.name IN ({placeholders})""", (run_id, *names)):
            decks[name][card] = count
        stats = {}
        for name in names:
            stat = deck_ga.fitness_from_rows_detailed(
                rows[name], [name], expected_per_candidate=0, decks=decks,
                card_meta=self.card_meta, lambda_consistency=config.fitness_lambda,
                size_penalty_k=config.size_penalty_k, size_penalty_target=config.size_penalty_target,
                fitness_model=config.fitness_model)[name]
            stat["incomplete"] = set(stat["s_n_per_opp"]) != active - {name}
            stats[name] = stat
        return stats

    def _refresh_archive_history(self, epoch_id: int, config: EpochConfig,
                                 archive, names: list[str]) -> None:
        stats = self._archive_history_stats(epoch_id, config, names)
        for inc in archive.incumbents():
            stat = stats.get(inc["name"])
            if stat is None or stat["incomplete"] or not stat["games"]:
                continue
            inc["F"] = stat["F"]
            inc["meta"]["games"] = stat["games"]
            self.conn.execute(
                """UPDATE candidates SET fitness=?, fitness_F=?, opp_scores_json=?,
                       wins=?, losses=?, draws=?, games=? WHERE cand_id=?""",
                (stat["fitness"], stat["F"], json.dumps(stat["s_per_opp"]), stat["wins"],
                 stat["losses"], stat["draws"], stat["games"], inc["meta"].get("cand_id")))
        self.conn.commit()

    def _enqueue_archive_measurements(self, epoch_id: int, gen: int, config: EpochConfig,
                                      incumbents: list[dict], opponents: list[dict],
                                      count: int, stage: int, tag: str) -> int:
        inserted = 0
        now = deck_ga_db._now()
        for inc in incumbents:
            cand_id = inc["meta"].get("cand_id")
            if cand_id is None:
                continue
            cards = dict(self.conn.execute(
                "SELECT card_name, count FROM cards WHERE cand_id=?", (cand_id,)).fetchall())
            side = json.dumps({"name": inc["name"], "cards": cards})
            for index, opponent in enumerate(opponents):
                if opponent["name"] == inc["name"]:
                    continue

                opp = json.dumps(opponent)
                for game in range(count):
                    deck_a, deck_b = (side, opp) if game % 2 == 0 else (opp, side)
                    self.conn.execute(
                        """INSERT INTO work_units(game_id, epoch_id, generation, candidate,
                               opp_name, seed, deck_a_json, deck_b_json, agent, max_turns,
                               timeout_sec, stage, created_at)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (f"e{epoch_id}-g{gen}-{tag}-{cand_id}-{index}-{game}", epoch_id, gen,
                         inc["name"], opponent["name"], secrets.randbits(63), deck_a, deck_b,
                         config.agent, config.max_turns, config.timeout_sec, stage, now))
                    inserted += 1
        return inserted

    def _prepare_archive_recheck(self, epoch_id: int, gen: int, config: EpochConfig,
                                 stats: dict, targets: dict | None) -> bool:
        """Re-measure each competitively challenged incumbent once before replacement.
        Spec-mode epochs run full cell contests instead."""
        if self._use_spec(config):
            return self._prepare_archive_contest(epoch_id, gen, config, stats, targets)

        recheck = self._spec_meta_get(epoch_id, gen, "archive_recheck") or {}
        checked = recheck.get("incumbents", [])
        archive = self._load_archive(epoch_id, config)
        complete = {name: stat for name, stat in stats.items()
                    if not stat["incomplete"] and archive.coords_from(stat) is not None}
        if not archive.cells or not complete:
            return False
        opponents = self._archive_opponents(epoch_id, config)
        refreshed = self._archive_history_stats(epoch_id, config, checked, opponents)
        for inc in archive.incumbents():
            prior = refreshed.get(inc["name"])
            if prior is not None and not prior["incomplete"]:
                inc["F"] = prior["F"]
        if gen % config.boundary_recalibrate_every == 0:
            archive = archive.preview_recalibration(
                [archive.coords_from(stat) for stat in complete.values()])
        challengers = {}
        for name, stat in complete.items():
            cell = archive.locate_cell(*archive.coords_from(stat))
            incumbent = archive.cells.get(cell)
            if incumbent is None or incumbent["name"] == name or incumbent["name"] in checked:
                continue
            if cell not in challengers or stat["F"] > challengers[cell][1]["F"]:
                challengers[cell] = (name, stat)
        names = [archive.cells[cell]["name"] for cell in challengers]
        history = self._archive_history_stats(epoch_id, config, names, opponents)
        z = NormalDist().inv_cdf(0.975)
        incumbents = []
        for cell, (_, challenger) in challengers.items():
            inc = archive.cells[cell]
            prior = history[inc["name"]]
            _, candidate_se = deck_ga.f_estimate(challenger, config.fitness_lambda)
            _, incumbent_se = deck_ga.f_estimate(prior, config.fitness_lambda)
            fitness = prior["F"] if not prior["incomplete"] else inc["F"]
            if (prior["incomplete"]
                    or challenger["F"] + z * candidate_se >= fitness - z * incumbent_se):
                incumbents.append(inc)
        if not incumbents:
            return False
        count = (int(self._spec_profile(config)["matchup_min_games"])
                 if self._use_spec(config) else config.games_per_matchup)
        count = max(2, count + count % 2)
        with self.conn:
            self._enqueue_archive_measurements(
                epoch_id, gen, config, incumbents, opponents, count, 5, "archive")
            self.conn.execute(
                "INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
                (f"spec_archive_recheck_{epoch_id}_{gen}",
                 json.dumps({"targets": targets, "incumbents": checked + [i["name"] for i in incumbents]})))
            self.conn.execute(
                """INSERT OR REPLACE INTO generation_funnel(epoch_id,generation,phase)
                   VALUES(?,?,'archive')""", (epoch_id, gen))
        return True

    def _prepare_archive_contest(self, epoch_id: int, gen: int, config: EpochConfig,
                                 stats: dict, targets: dict | None) -> bool:
        """Queue one more round of games for every cell whose top two decks are
        still too close to call. Returns False once every cell is decided.

        A cell's contenders are its incumbent (if any) and this generation's
        candidates. The top two by score play on until their 95% intervals
        separate, or both are within +/- `archive_ci_halfwidth`; the higher
        score then takes the cell (a tie keeps the incumbent)."""
        recheck = self._spec_meta_get(epoch_id, gen, "archive_recheck") or {}
        archive = self._load_archive(epoch_id, config)
        complete = {name: stat for name, stat in stats.items()
                    if not stat["incomplete"] and archive.coords_from(stat) is not None}
        if not complete:
            return False

        opponents = self._archive_opponents(epoch_id, config)
        refreshed = self._archive_history_stats(
            epoch_id, config, recheck.get("incumbents", []), opponents)
        for inc in archive.incumbents():
            prior = refreshed.get(inc["name"])
            if prior is not None and not prior["incomplete"]:
                inc["F"] = prior["F"]

        if gen % config.boundary_recalibrate_every == 0:
            archive = archive.preview_recalibration(
                [archive.coords_from(stat) for stat in complete.values()])

        cells: dict = {}
        for name, stat in complete.items():
            cell = archive.locate_cell(*archive.coords_from(stat))
            if cell is not None:
                cells.setdefault(cell, []).append(name)
        incumbents = {cell: inc for cell, inc in archive.cells.items() if cell in cells}
        contested = {cell: names for cell, names in cells.items()
                     if len(names) + (cell in incumbents) > 1}
        if not contested:
            return False

        history = self._archive_history_stats(
            epoch_id, config,
            sorted({n for names in contested.values() for n in names}
                   | {incumbents[c]["name"] for c in contested if c in incumbents}),
            opponents)

        # Drop decks whose last round added no usable game, or still left an
        # opponent unmeasured, so a failing matchup can't loop forever.
        stalled = set(recheck.get("stalled", []))
        stalled.update(
            name for name, (games, incomplete) in recheck.get("queued", {}).items()
            if name in history and (history[name]["games"] <= games
                                    or (incomplete and history[name]["incomplete"])))

        profile = self._spec_profile(config)
        cap = float(profile["archive_ci_halfwidth"])
        z = NormalDist().inv_cdf(0.975)
        cand_ids = dict(self.conn.execute(
            """SELECT c.name, c.cand_id FROM candidates c
               JOIN generations g ON g.gen_id=c.gen_id
               JOIN epochs e ON e.run_id=g.run_id
               WHERE e.epoch_id=? AND g.idx=?""", (epoch_id, gen)).fetchall())

        needed: dict[str, tuple[int, dict]] = {}
        for cell, names in contested.items():
            inc = incumbents.get(cell)
            holder = inc["name"] if inc else None
            if holder in stalled:
                continue

            contenders = [n for n in names if n != holder and n not in stalled]
            contenders.sort(key=lambda n: (-history[n]["F"], n))
            if holder is not None:
                # An incumbent not yet measured against every opponent has no
                # comparable score, so it stays in the pair until it does.
                if history[holder]["incomplete"]:
                    contenders.insert(0, holder)
                else:
                    contenders.append(holder)
                    contenders.sort(key=lambda n: (-history[n]["F"], n != holder))
            if len(contenders) < 2:
                continue

            pair = contenders[:2]
            widths = [z * deck_ga.f_estimate(history[n], config.fitness_lambda)[1]
                      for n in pair]
            measured = not any(history[n]["incomplete"] for n in pair)
            if measured and abs(history[pair[0]]["F"] - history[pair[1]]["F"]) > sum(widths):
                continue

            for name, width in zip(pair, widths):
                stat = history[name]
                if not stat["incomplete"] and width <= cap:
                    continue
                games = stat["games"]
                if stat["incomplete"] or not games:
                    per_opp = int(profile["matchup_min_games"])
                else:
                    # Aim for the cap, but grow by at most half per round so
                    # a pair that separates early stops early.
                    wanted = math.ceil(games * ((width / cap) ** 2 - 1) / len(opponents))
                    ceiling = max(int(profile["matchup_batch_games"]),
                                  games // (2 * len(opponents)))
                    per_opp = max(2, min(wanted, ceiling))
                cand_id = inc["meta"].get("cand_id") if name == holder else cand_ids.get(name)
                if cand_id is not None:
                    needed[name] = (per_opp + per_opp % 2,
                                    {"name": name, "meta": {"cand_id": cand_id}})

        round_no = recheck.get("round", 0) + bool(needed)
        meta = {
            "targets": targets,
            "round": round_no,
            "incumbents": sorted(set(recheck.get("incumbents", []))
                                 | {i["name"] for i in incumbents.values()}),
            "played": sorted(set(recheck.get("played", [])) | set(needed)),
            "queued": {name: [history[name]["games"], history[name]["incomplete"]]
                       for name in needed},
            "stalled": sorted(stalled),
        }
        with self.conn:
            for count, deck in needed.values():
                self._enqueue_archive_measurements(
                    epoch_id, gen, config, [deck], opponents, count, 5, f"contest{round_no}")
            self.conn.execute(
                "INSERT OR REPLACE INTO meta(key,value) VALUES(?,?)",
                (f"spec_archive_recheck_{epoch_id}_{gen}", json.dumps(meta)))
            if needed:
                self.conn.execute(
                    """INSERT OR REPLACE INTO generation_funnel(epoch_id,generation,phase)
                       VALUES(?,?,'archive')""", (epoch_id, gen))
        return bool(needed)

    def _apply_contest_scores(self, epoch_id: int, gen: int, config: EpochConfig,
                              stats: dict) -> None:
        """Score candidates that played contest games on all of their games. Their
        play-style axes stay as first measured, so they don't change cells."""
        recheck = self._spec_meta_get(epoch_id, gen, "archive_recheck") or {}
        names = [n for n in recheck.get("played", []) if n in stats and not stats[n]["incomplete"]]
        for name, pooled in self._archive_history_stats(epoch_id, config, names).items():
            if pooled["incomplete"]:
                continue
            axes = {k: stats[name][k] for k in ("behavior_x", "behavior_y", "behavior_z")}
            stats[name] = {**pooled, **axes, "incomplete": False}

    def _finish_generation(self, epoch_id: int, gen: int,
                           race_targets: dict[str, int] | None = None,
                           advance: bool = True) -> bool:
        """Settle one generation: fitness, champion, archive, breed the next.

        `race_targets` (spec mode) overrides the completeness judgment: a
        candidate is incomplete when it played fewer games than its own racing
        budget (culled racers), not one shared expected count. `advance=False`
        defers the finish-or-breed epilogue to the caller (spec mode runs the
        Hall-of-Fame event in between). Returns False while an archive recheck
        is pending, otherwise True after recording the generation."""
        epoch = self.conn.execute(
            "SELECT run_id, config_json FROM epochs WHERE epoch_id=?", (epoch_id,)
        ).fetchone()
        run_id, config_json = epoch
        config = EpochConfig(**json.loads(config_json))
        run_dir = Path(self.conn.execute(
            "SELECT run_dir FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
        rows = [r[0] for r in self.conn.execute(
            """SELECT row_text FROM work_units
               WHERE epoch_id=? AND generation=? AND stage IN (1,2)
                 AND state='done' AND row_text IS NOT NULL""",
            (epoch_id, gen),
        ).fetchall()]
        if race_targets is not None:
            # Spec mode: per-candidate racing budgets decide completeness.
            expected = 0
        elif self._use_funnel(config):
            # Completeness is judged against what the funnel actually queues
            # (stage 1 + the capped stage 2), not the ungated matchup size.
            expected = ((self._stage1_games(config)
                         + self._stage2_games_per_opp(config)) * len(config.pool))
        else:
            expected = config.games_per_matchup * len(config.pool)
        names = [r[0] for r in self.conn.execute(
            "SELECT name FROM candidates c JOIN generations g ON g.gen_id=c.gen_id "
            "WHERE g.run_id=? AND g.idx=? ORDER BY c.name", (run_id, gen),
        ).fetchall()]
        new_pipeline = self._use_new_pipeline(config)
        matchup_mode = self.conn.execute(
            """SELECT 1 FROM matchup_races WHERE epoch_id=? AND generation=? LIMIT 1""",
            (epoch_id, gen)).fetchone() is not None
        if new_pipeline or config.fitness_model == "downside":
            decks = self._candidate_decks(run_id, gen, names)
            stats = deck_ga.fitness_from_rows_detailed(
                rows, names, expected_per_candidate=expected, decks=decks,
                card_meta=self.card_meta if new_pipeline else None,
                lambda_consistency=config.fitness_lambda,
                size_penalty_k=config.size_penalty_k, size_penalty_target=config.size_penalty_target,
                fitness_model=config.fitness_model)
            if race_targets is not None:
                for n in names:
                    stats[n]["incomplete"] = stats[n]["games"] < race_targets.get(n, 0)
                    if (matchup_mode and config.fitness_model != "downside"
                            and stats[n]["win_rate_per_opp"]):
                        rates = stats[n]["win_rate_per_opp"].values()
                        stats[n]["fitness"] = sum(rates) / len(rates)
        else:
            stats = deck_ga.fitness_from_rows(rows, names, expected_per_candidate=expected)

        if new_pipeline and self._prepare_archive_recheck(
                epoch_id, gen, config, stats, race_targets):
            return False

        if new_pipeline and self._use_spec(config):
            self._apply_contest_scores(epoch_id, gen, config, stats)

        db = self._ga()
        try:
            db.bind(run_id)
            gen_row = db.conn.execute(
                "SELECT gen_id FROM generations WHERE run_id=? AND idx=?", (run_id, gen)
            ).fetchone()
            gen_id = gen_row[0]
            name_to_cand = dict(db.conn.execute(
                "SELECT name, cand_id FROM candidates WHERE gen_id=?", (gen_id,)
            ).fetchall())
            for name in names:
                db.record_evaluation(name_to_cand[name], stats[name])
            if new_pipeline:
                self._store_pipeline_eval(db, epoch_id, config, gen_id, gen, name_to_cand, stats)
            ranked = sorted(names, key=lambda n: (
                bool(stats[n]["incomplete"])
                if matchup_mode or config.fitness_model == "downside" else False,
                -stats[n]["fitness"], n))
            db.set_gen_best(gen_id, name_to_cand[ranked[0]])

            # Champion: strict improvement over the run's best so far.
            best = ranked[0]
            champ_row = db.conn.execute(
                "SELECT MAX(fitness) FROM champion_events WHERE run_id=?", (run_id,)
            ).fetchone()
            champ_fitness = champ_row[0] if champ_row[0] is not None else float("-inf")
            if (not ((matchup_mode or config.fitness_model == "downside")
                     and stats[best]["incomplete"])
                    and stats[best]["fitness"] > champ_fitness):
                db.add_champion_event(gen_id, name_to_cand[best], stats[best]["fitness"])
                run_dir.mkdir(parents=True, exist_ok=True)
                counts = dict(db.conn.execute(
                    "SELECT card_name, count FROM cards WHERE cand_id=?",
                    (name_to_cand[best],),
                ).fetchall())
                deck_ga.write_dck(run_dir / f"champion-gen{gen}.dck",
                                  f"champion-gen{gen}", counts)

            # fitness.csv for artifact-tree parity with the local driver.
            gen_dir = run_dir / f"gen-{gen}"
            gen_dir.mkdir(parents=True, exist_ok=True)
            import csv as _csv
            with open(gen_dir / "fitness.csv", "w", newline="") as fp:
                w = _csv.writer(fp)
                w.writerow(["candidate", "fitness", "wins", "losses", "draws", "games",
                            "incomplete"])
                for n in ranked:
                    s = stats[n]
                    w.writerow([n, f"{s['fitness']:.3f}", s["wins"], s["losses"], s["draws"],
                                s["games"], s["incomplete"]])
        finally:
            db.close()

        if config.fitness_model == "downside" and gen > 0 and gen % 10 == 0:
            champion = self.conn.execute(
                """SELECT cand_id FROM champion_events WHERE run_id=?
                   ORDER BY fitness DESC, rowid ASC LIMIT 1""", (run_id,)).fetchone()
            if champion:
                self.conn.execute(
                    """INSERT OR IGNORE INTO holdout_schedules(epoch_id, generation, cand_id)
                       VALUES(?,?,?)""", (epoch_id, gen, champion[0]))
                self.conn.commit()

        if not advance:
            return True
        if gen + 1 >= config.max_generations:
            self._finish_epoch(epoch_id, run_id, "complete")
        else:
            self.advance_generation(epoch_id)
        return True

    def _store_pipeline_eval(self, db, epoch_id: int, config: EpochConfig, gen_id: int,
                             gen: int, name_to_cand: dict, stats: dict) -> None:
        """Persist the detailed fitness fields (PLAN.md §3.2) and update the
        MESB archive with this generation's fully evaluated candidates. Only a
        strictly higher F replaces a cell's incumbent, so the archive is the
        run's persistent record of per-cell quality."""
        for name, s in stats.items():
            cand_id = name_to_cand.get(name)
            if cand_id is None:
                continue
            db.conn.execute(
                """UPDATE candidates SET fitness_F=?, behavior_x=?, behavior_y=?,
                      behavior_z=?, opp_scores_json=? WHERE cand_id=?""",
                (s["F"], s["behavior_x"], s["behavior_y"], s.get("behavior_z"),
                 json.dumps(s["s_per_opp"]), cand_id))
        db.conn.commit()
        archive = self._load_archive(epoch_id, config)
        recheck = self._spec_meta_get(epoch_id, gen, "archive_recheck") or {}
        blocked = set()
        stalled = set(recheck.get("stalled", []))
        if recheck:
            self._refresh_archive_history(epoch_id, config, archive, recheck["incumbents"])
        if recheck and self._use_spec(config):
            blocked = stalled
        elif recheck:
            for name, opponent, state, text in self.conn.execute(
                    """SELECT candidate,opp_name,state,row_text FROM work_units
                       WHERE epoch_id=? AND generation=? AND stage=5""", (epoch_id, gen)):
                result = deck_ga_db.parse_result_row(text or "")
                if (state != "done" or result is None or not result_counts(result)
                        or result["winnerBot"] not in ("", name, opponent)
                        or (result["seat0Bot"], result["seat1Bot"])
                        not in ((name, opponent), (opponent, name))):
                    blocked.add(name)
        # A candidate is archivable only if every axis this archive bins on is
        # measured (coords_from returns None when an axis is missing).
        complete = [n for n in stats if not stats[n]["incomplete"]
                    and name_to_cand.get(n) is not None
                    and archive.coords_from(stats[n]) is not None]
        if complete:
            # Recalibrate the sliding cell boundaries on a schedule (PLAN.md
            # §3.3): every boundary_recalibrate_every generations. Gen 0 always
            # recalibrates (0 % K == 0) to set the initial boundaries; in between,
            # candidates are binned with the standing boundaries for stability.
            if gen % config.boundary_recalibrate_every == 0:
                archive.recalibrate([archive.coords_from(stats[n]) for n in complete])
            for n in complete:
                coords = archive.coords_from(stats[n])
                cell = archive.locate_cell(*coords)
                if cell is None or n in stalled:
                    continue
                incumbent = archive.cells.get(cell)
                if incumbent is not None and incumbent["name"] in blocked:
                    continue
                if incumbent is not None and incumbent["name"] == n:
                    continue
                archive.try_insert(n, stats[n]["F"], *coords,
                                   meta={"cand_id": name_to_cand[n], "games": stats[n]["games"]})
                db.conn.execute(
                    "UPDATE candidates SET cell_x=?, cell_y=?, cell_z=? WHERE cand_id=?",
                    (cell[0], cell[1], cell[2] if len(cell) > 2 else None, name_to_cand[n]))
        # Commit before touching archive_members through self.conn: the two
        # connections are separate SQLite sessions, and an open write
        # transaction here would block (and deadlock, single-threaded) the
        # archive save that follows.
        db.conn.commit()
        self._save_archive(epoch_id, archive)

    def _finish_epoch(self, epoch_id: int, run_id: int, status: str) -> None:
        self.conn.execute(
            "UPDATE epochs SET status=?, finished_at=? WHERE epoch_id=?",
            (status, deck_ga_db._now(), epoch_id),
        )
        self.conn.commit()
        db = self._ga()
        try:
            db.bind(run_id)
            db.finish(status)
        finally:
            db.close()

    def tick(self) -> dict:
        """One server-loop pass: expire leases, advance any completed generation."""
        released = self.release_expired_leases()
        advanced = []
        epoch_ids = [r[0] for r in self.conn.execute(
            "SELECT epoch_id FROM epochs WHERE status='running'").fetchall()]
        for epoch_id in epoch_ids:
            before = self.conn.execute(
                "SELECT current_generation FROM epochs WHERE epoch_id=?", (epoch_id,)
            ).fetchone()[0]
            self.check_generations(epoch_id)
            after = self.conn.execute(
                "SELECT current_generation FROM epochs WHERE epoch_id=?", (epoch_id,)
            ).fetchone()[0]
            if after != before:
                advanced.append(epoch_id)
        self._process_holdout_schedules()
        return {"released": released, "advanced": advanced}

    # -- user matches (on-demand deck-vs-deck series) --------------------------

    def _validate_deck_cards(self, cards) -> dict[str, int]:
        """Sanity-check a submitted {name: count} decklist. Card names are
        checked against the implemented set when the server has one configured
        (it is loaded lazily and cached); without one, name validation is
        skipped and the engine rejects bad cards at play time."""
        if not isinstance(cards, dict) or not cards:
            raise C2Error("deck cards must be a non-empty {name: count} map")
        total = 0
        for name, count in cards.items():
            if not isinstance(name, str) or not name.strip():
                raise C2Error("card names must be non-empty strings")
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
                raise C2Error(f"card count for {name!r} must be a positive integer")
            total += count
        if total > MATCH_DECK_MAX_CARDS:
            raise C2Error(f"deck exceeds the {MATCH_DECK_MAX_CARDS}-card sanity cap")
        try:
            implemented = self.implemented
        except Exception:
            return cards  # no engine/card-list configured: skip name validation
        unknown = sorted(n for n in cards
                         if deck_ga.resolve_to_engine(n, implemented) not in implemented)
        if unknown:
            shown = ", ".join(unknown[:5]) + (" ..." if len(unknown) > 5 else "")
            raise C2Error(f"unimplemented cards: {shown}")
        return cards

    def upload_deck(self, key_id: int | None, name, cards) -> dict:
        """Store a submitted decklist (inline cards or parsed .dck text) for
        reuse as a match side. Returns the stored deck row."""
        if not isinstance(name, str) or not name.strip():
            raise C2Error("deck name is required")
        name = name.strip()[:120]
        self._validate_deck_cards(cards)
        total = sum(cards.values())
        with self._lock:
            cur = self.conn.execute(
                """INSERT INTO user_decks(key_id, name, cards_json, total_cards, created_at)
                   VALUES(?,?,?,?,?)""",
                (key_id, name, json.dumps(cards), total, deck_ga_db._now()),
            )
            self.conn.commit()
            return self._deck_dict(self.conn.execute(
                "SELECT deck_id, key_id, name, cards_json, total_cards, created_at"
                " FROM user_decks WHERE deck_id=?", (cur.lastrowid,)).fetchone())

    @staticmethod
    def _deck_dict(row) -> dict:
        d = dict(zip(("deck_id", "key_id", "name", "cards_json",
                      "total_cards", "created_at"), row))
        d["cards"] = json.loads(d.pop("cards_json"))
        return d

    @_locked
    def list_decks(self) -> list[dict]:
        rows = self.conn.execute(
            """SELECT d.deck_id, d.key_id, d.name, d.cards_json, d.total_cards,
                      d.created_at, k.name
               FROM user_decks d LEFT JOIN api_keys k ON k.key_id = d.key_id
               ORDER BY d.deck_id DESC LIMIT 200""").fetchall()
        out = []
        for r in rows:
            d = self._deck_dict(r[:6])
            d["key_name"] = r[6]
            out.append(d)
        return out

    @_locked
    def epoch_deck_list(self, epoch_id: int) -> list[dict]:
        """Every candidate of an epoch (newest generation first) — the picker
        source for 'race a deck from one of our epochs'."""
        run = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
        if run is None:
            raise C2Error(f"no such epoch {epoch_id}", 404)
        rows = self.conn.execute(
            """SELECT c.name, g.idx, c.total_cards, c.lands, c.fitness_F, c.is_gen_best
               FROM candidates c JOIN generations g ON g.gen_id = c.gen_id
               WHERE g.run_id = ?
               ORDER BY g.idx DESC, c.name LIMIT 2000""", (run[0],)).fetchall()
        return [{"name": r[0], "generation": r[1], "total_cards": r[2],
                 "lands": r[3], "fitness_F": r[4], "is_gen_best": bool(r[5])}
                for r in rows]

    EVAL_MAX_GAMES = 32

    def create_eval(self, deck_name: str, cards, ref_epoch_id: int,
                    games_per_matchup: int, deck_id: int | None = None) -> dict:
        """Evaluate one deck against an existing epoch's pool.

        Creates a one-generation, single-candidate epoch that mirrors the
        reference epoch's configuration (same pool, agent, turn limit and
        size-penalty knobs, so fitness is comparable), records it in
        `deck_evals`, and lets the normal epoch machinery play it out. The
        result is read back as a percentile against the reference epoch's
        ranked decks (see evaluations())."""
        if isinstance(games_per_matchup, bool) or not isinstance(games_per_matchup, int) \
                or not (1 <= games_per_matchup <= self.EVAL_MAX_GAMES):
            raise C2Error(f"games_per_matchup must be an integer 1..{self.EVAL_MAX_GAMES}")
        deck_name = str(deck_name or "").strip()[:120]
        if not deck_name:
            raise C2Error("deck needs a name")
        cards = self._validate_deck_cards(cards)
        with self._lock:
            ref = self.conn.execute(
                "SELECT config_json FROM epochs WHERE epoch_id=?",
                (ref_epoch_id,)).fetchone()
            if ref is None:
                raise C2Error(f"no such epoch {ref_epoch_id}", 404)
            ref_cfg = json.loads(ref[0])
        fields = set(EpochConfig.__dataclass_fields__)
        cfg = {k: v for k, v in ref_cfg.items() if k in fields}
        # Mirror the reference config, except: one seed deck, one generation,
        # one candidate, no breeding, no spec/funnel machinery, and the
        # user-chosen game count.
        cfg.update(population=1, max_generations=1, elites=0,
                   mutations_per_child=0, games_per_matchup=games_per_matchup,
                   min_games_per_gen=0, funnel=None, spec=None, breeding_seed=0,
                   name=f"eval: {deck_name} vs epoch {ref_epoch_id}")
        # Write the deck as a .dck the epoch machinery can read; create_epoch
        # validates it against the engine before anything is queued.
        eval_dir = Path(self.data_dir) / "eval_decks"
        eval_dir.mkdir(parents=True, exist_ok=True)
        stamp = deck_ga_db._now().replace(":", "").replace("-", "")
        slug = "".join(ch if ch.isalnum() else "_" for ch in deck_name)[:40]
        dck_path = eval_dir / f"eval-{stamp}-{slug}.dck"
        lines = ["[metadata]", f"Name={deck_name}", "", "[Main]"]
        lines += [f"{n} {c}" for c, n in sorted(cards.items())]
        dck_path.write_text("\n".join(lines) + "\n")
        cfg["seed_decks"] = [str(dck_path)]
        result = self.create_epoch(EpochConfig(**cfg))
        with self._lock:
            cur = self.conn.execute(
                """INSERT INTO deck_evals(deck_name, deck_id, ref_epoch_id,
                      eval_epoch_id, games_per_matchup, created_at)
                   VALUES(?,?,?,?,?,?)""",
                (deck_name, deck_id, ref_epoch_id, result["epoch_id"],
                 games_per_matchup, deck_ga_db._now()),
            )
            self.conn.commit()
            eval_id = cur.lastrowid
        return {"eval_id": eval_id, "eval_epoch_id": result["epoch_id"],
                "epoch_name": cfg["name"]}

    def evaluations(self) -> list[dict]:
        """All deck evaluations, newest first, with live status and the
        percentile against the reference epoch's ranked decks (the share of
        them the evaluated deck beats on fitness)."""
        with self._lock:
            rows = self.conn.execute(
                """SELECT e.eval_id, e.deck_name, e.deck_id, e.ref_epoch_id,
                          e.eval_epoch_id, e.games_per_matchup, e.created_at,
                          ep.status, ep.current_generation,
                          c.cand_id, c.fitness, c.wins, c.losses, c.draws, c.games,
                          (SELECT COUNT(*) FROM candidates rc
                            JOIN generations rg ON rg.gen_id = rc.gen_id
                           WHERE rg.run_id = (SELECT run_id FROM epochs
                                               WHERE epoch_id = e.ref_epoch_id)
                             AND rc.fitness IS NOT NULL) AS ref_total,
                          (SELECT COUNT(*) FROM candidates rc
                            JOIN generations rg ON rg.gen_id = rc.gen_id
                           WHERE rg.run_id = (SELECT run_id FROM epochs
                                               WHERE epoch_id = e.ref_epoch_id)
                             AND rc.fitness IS NOT NULL AND rc.fitness <= c.fitness)
                  FROM deck_evals e
                  JOIN epochs ep ON ep.epoch_id = e.eval_epoch_id
                  LEFT JOIN candidates c ON c.run_id = ep.run_id
                  ORDER BY e.eval_id DESC""").fetchall()
        out = []
        for r in rows:
            d = {"eval_id": r[0], "deck_name": r[1], "deck_id": r[2],
                 "ref_epoch_id": r[3], "eval_epoch_id": r[4],
                 "games_per_matchup": r[5], "created_at": r[6],
                 "status": r[7], "current_generation": r[8],
                 "cand_id": r[9], "fitness": r[10], "wins": r[11],
                 "losses": r[12], "draws": r[13], "games": r[14],
                 "ref_total": r[15], "beats_pct": None}
            if r[10] is not None and r[15]:
                d["beats_pct"] = round(100.0 * r[16] / r[15], 1)
            out.append(d)
        return out

    # -- holdout generalization eval (top decks vs non-pool decks) -----------

    def _holdout_decks(self, config: dict, decks: int, *,
                       excluded_cards: list[dict] | None = None) -> list[tuple[str, dict]]:
        """(name, cards) holdout decks, isolated from fitness tracking.

        Source 1: real .dck files the admin placed in data_dir/holdout_decks
        (pool decks and engine-unplayable decks are skipped). Source 2:
        synthetic tier-mixed decks from the card database, deterministic
        under the epoch's seed — a different distribution from the curated
        pool, which is what "generalization" needs to test.
        """
        pool_basenames = {Path(x).name for x in (config.get("pool") or [])}
        excluded = set()
        for path in (config.get("pool") or []) + (config.get("seed_decks") or []):
            _, cards = deck_ga.read_dck(Path(path), self.implemented)
            excluded.add(tuple(sorted(cards.items())))
        excluded.update(tuple(sorted(cards.items())) for cards in (excluded_cards or []))
        picked: list[tuple[str, dict]] = []
        d = Path(self.data_dir) / "holdout_decks"
        if d.is_dir():
            for path in sorted(d.glob("*.dck")):
                if path.name in pool_basenames:
                    continue
                try:
                    _, counts = deck_ga.read_dck(path, self.implemented)
                except Exception:
                    continue
                if not counts:
                    continue
                unknown = [c for c in counts
                           if deck_ga.resolve_to_engine(c, self.implemented)
                           not in self.implemented]
                if unknown:
                    continue
                identity = tuple(sorted(counts.items()))
                if identity in excluded:
                    continue
                excluded.add(identity)
                picked.append((path.stem, counts))
                if len(picked) >= decks:
                    return picked
        from seeding import generate_seeds
        rng = random.Random(int(config.get("seed") or 0) + 9999)
        try:
            pairs = generate_seeds(decks * 4, self.card_meta, self.graph, rng,
                                   seed_genomes=None, allowed=self.implemented)
        except ValueError as exc:
            raise C2Error(f"synthetic holdout generation failed: {exc}")
        for i, (genome, tier) in enumerate(pairs):
            counts = self.solver.build_60(genome, self.card_meta)
            identity = tuple(sorted(counts.items()))
            if identity in excluded:
                continue
            excluded.add(identity)
            picked.append((f"Holdout-{i + 1} (tier {tier})", counts))
            if len(picked) >= decks:
                return picked
        raise C2Error(f"could not produce {decks} distinct non-pool holdout decks")

    def create_holdout(self, epoch_id: int, top_n: int = 10, games: int = 4,
                       decks: int = 8, *, _candidate_id: int | None = None,
                       _generation: int | None = None) -> dict:
        """Queue top_n candidates against `decks` non-pool holdout decks.

        The series run through the match lane (kind='holdout'), which never
        feeds the fitness tracking tables — the eval measures generalization
        *without* contaminating the signal the GA optimizes. The result
        compares each candidate's holdout win rate with its pool win rate.
        """
        if isinstance(top_n, bool) or not isinstance(top_n, int) or not (1 <= top_n <= 100):
            raise C2Error("top_n must be an integer 1..100")
        if isinstance(games, bool) or not isinstance(games, int) \
                or not (1 <= games <= MAX_MATCH_GAMES):
            raise C2Error(f"games must be an integer 1..{MAX_MATCH_GAMES}")
        if isinstance(decks, bool) or not isinstance(decks, int) or not (1 <= decks <= 32):
            raise C2Error("decks must be an integer 1..32")
        with self._lock:
            erow = self.conn.execute(
                "SELECT run_id, config_json, current_generation FROM epochs WHERE epoch_id=?",
                (epoch_id,)).fetchone()
            if erow is None:
                raise C2Error(f"no such epoch {epoch_id}", 404)
            run_id, cfg_json, current_generation = erow
            config = json.loads(cfg_json)
            agent = config.get("agent") or MATCH_AGENT
            effort = scheduled_effort(
                config, current_generation if _generation is None else _generation)
            if _candidate_id is None:
                ranked = self.conn.execute(
                    """SELECT cand_id, name FROM candidates
                       WHERE run_id=? AND fitness IS NOT NULL
                       ORDER BY fitness DESC, cand_id ASC LIMIT ?""",
                    (run_id, top_n)).fetchall()
            else:
                ranked = self.conn.execute(
                    """SELECT cand_id, name FROM candidates
                       WHERE run_id=? AND cand_id=? AND fitness IS NOT NULL""",
                    (run_id, _candidate_id)).fetchall()
            if not ranked:
                raise C2Error(f"epoch {epoch_id} has no ranked candidates yet")
            excluded_ids = {cand_id for cand_id, _ in ranked}
            gauntlet = self.conn.execute(
                "SELECT state_json FROM gauntlet_state WHERE epoch_id=?", (epoch_id,)).fetchone()
            if gauntlet:
                members = json.loads(gauntlet[0]).get("members", {})
                for name in members:
                    row = self.conn.execute(
                        "SELECT cand_id FROM candidates WHERE run_id=? AND name=?",
                        (run_id, name)).fetchone()
                    if row:
                        excluded_ids.add(row[0])
            excluded_cards = [dict(self.conn.execute(
                "SELECT card_name, count FROM cards WHERE cand_id=?", (cand_id,)).fetchall())
                for cand_id in excluded_ids]
            holdouts = self._holdout_decks(config, decks, excluded_cards=excluded_cards)
            if not holdouts:
                raise C2Error("no holdout decks available")
            n_runs = 0
            self.conn.execute("SAVEPOINT queue_holdout")
            try:
                for cand_id, cand_name in ranked:
                    for hname, hcards in holdouts:
                        cards = dict(self.conn.execute(
                            "SELECT card_name, count FROM cards WHERE cand_id=?",
                            (cand_id,)).fetchall())
                        m = self.create_match(
                            None, {"name": cand_name, "cards": cards},
                            {"name": hname, "cards": hcards},
                            games, kind="holdout", agent=agent, effort=effort, _commit=False)
                        self.conn.execute(
                            """INSERT INTO holdout_runs(epoch_id, cand_id, holdout_name,
                                  match_id, games, auto_generation, created_at)
                               VALUES(?,?,?,?,?,?,?)""",
                            (epoch_id, cand_id, hname, m["match_id"], games,
                             _generation, deck_ga_db._now()))
                        n_runs += 1
                if _generation is not None:
                    self.conn.execute(
                        """UPDATE holdout_schedules SET status='queued', error=NULL
                           WHERE epoch_id=? AND generation=?""", (epoch_id, _generation))
                self.conn.execute("RELEASE SAVEPOINT queue_holdout")
                self.conn.commit()
            except Exception:
                self.conn.execute("ROLLBACK TO SAVEPOINT queue_holdout")
                self.conn.execute("RELEASE SAVEPOINT queue_holdout")
                raise
        return {"runs": n_runs, "candidates": len(ranked),
                "holdout_decks": [n for n, _ in holdouts]}

    def _process_holdout_schedules(self) -> None:
        with self._lock:
            pending = self.conn.execute(
                """SELECT epoch_id, generation, cand_id FROM holdout_schedules
                   WHERE status='pending' AND next_attempt<=?
                   ORDER BY epoch_id, generation""", (time.time(),)).fetchall()
            for epoch_id, generation, cand_id in pending:
                try:
                    self.create_holdout(epoch_id, top_n=1, games=4, decks=4,
                                        _candidate_id=cand_id, _generation=generation)
                except Exception as exc:
                    self.conn.execute(
                        """UPDATE holdout_schedules SET error=?, next_attempt=?
                           WHERE epoch_id=? AND generation=?""",
                        (str(exc), time.time() + 60, epoch_id, generation))
                    self.conn.commit()

    def holdout_status(self, epoch_id: int) -> dict:
        """Holdout eval state for an epoch: per candidate, the pool record
        and the (isolated) holdout record, plus the generalization gap."""
        with self._lock:
            cands = self.conn.execute(
                """SELECT DISTINCT h.cand_id FROM holdout_runs h
                   WHERE h.epoch_id=? ORDER BY h.cand_id""",
                (epoch_id,)).fetchall()
            runs = self.conn.execute(
                """SELECT h.run_row_id, h.cand_id, h.holdout_name, h.match_id,
                          COALESCE(SUM(g.state='done'), 0),
                          COALESCE(SUM(g.state='failed'), 0), COUNT(g.game_id),
                          h.auto_generation
                   FROM holdout_runs h
                   LEFT JOIN match_games g ON g.match_id = h.match_id
                   WHERE h.epoch_id=?
                   GROUP BY h.run_row_id ORDER BY h.run_row_id DESC""",
                (epoch_id,)).fetchall()
            match_ids = sorted({r[3] for r in runs})
            done_rows: dict[int, list[str]] = {mid: [] for mid in match_ids}
            if match_ids:
                q = ",".join("?" * len(match_ids))
                for mid, row_text in self.conn.execute(
                        f"""SELECT match_id, row_text FROM match_games
                            WHERE match_id IN ({q}) AND state='done'
                              AND row_text IS NOT NULL""", match_ids):
                    done_rows[mid].append(row_text)
            by_cand: dict[int, dict] = {}
            by_match: dict[int, dict] = {}
            for run_row_id, cand_id, hname, mid, done, failed, total, generation in runs:
                entry = by_cand.setdefault(cand_id, {"wins": 0, "losses": 0,
                                                     "draws": 0, "runs": []})
                series = {"holdout_name": hname, "match_id": mid,
                          "done": done, "failed": failed, "total": total,
                          "generation": generation, "wins": 0, "losses": 0, "draws": 0}
                entry["runs"].append(series)
                by_match[mid] = series
            if by_cand:
                q = ",".join("?" * len(by_cand))
                for cand_id, name, fitness, wins, losses, draws, games in self.conn.execute(
                        f"""SELECT cand_id, name, fitness, wins, losses, draws, games
                            FROM candidates WHERE cand_id IN ({q})""",
                        list(by_cand)):
                    e = by_cand[cand_id]
                    e.update(name=name, fitness=fitness, pool_wins=wins,
                             pool_losses=losses, pool_draws=draws, pool_games=games)
            # Series winners: winnerBot is the candidate name when the
            # candidate won the game (seat order mirrors, the name does not).
            for run_row_id, cand_id, hname, mid, done, failed, total, generation in runs:
                e = by_cand[cand_id]
                cname = e.get("name")
                for row_text in done_rows.get(mid, []):
                    parsed = deck_ga_db.parse_result_row(row_text)
                    if (parsed is None or cname is None
                            or parsed.get("completed", "").lower() != "true"
                            or parsed.get("exception")
                            or {parsed.get("seat0Bot"), parsed.get("seat1Bot")} != {cname, hname}
                            or parsed.get("winnerBot") not in ("", cname, hname)):
                        continue
                    wb = parsed.get("winnerBot")
                    if wb == cname:
                        outcome = "wins"
                    elif wb:
                        outcome = "losses"
                    else:
                        outcome = "draws"
                    e[outcome] += 1
                    by_match[mid][outcome] += 1
            out = []
            for cand_id in sorted(by_cand, key=lambda c: -(by_cand[c].get("fitness") or 0)):
                e = by_cand[cand_id]
                pw, pl = e.get("pool_wins", 0), e.get("pool_losses", 0)
                hw, hl = e.get("wins", 0), e.get("losses", 0)
                pool_wr = pw / (pw + pl) if (pw + pl) else None
                hold_wr = hw / (hw + hl) if (hw + hl) else None
                out.append({
                    "cand_id": cand_id, "name": e.get("name"),
                    "fitness": e.get("fitness"),
                    "pool": {"wins": pw, "losses": pl,
                             "draws": e.get("pool_draws", 0),
                             "games": e.get("pool_games", 0),
                             "win_rate": pool_wr},
                    "holdout": {"wins": hw, "losses": hl,
                                "draws": e.get("draws", 0),
                                "games": hw + hl + e.get("draws", 0),
                                "win_rate": hold_wr},
                    "gap": (hold_wr - pool_wr)
                           if (pool_wr is not None and hold_wr is not None) else None,
                    "runs": e["runs"],
                })
            deck_names = sorted({r[2] for r in runs})
            schedules = []
            for generation, cand_id, status, error, name in self.conn.execute(
                    """SELECT h.generation, h.cand_id, h.status, h.error, c.name
                       FROM holdout_schedules h JOIN candidates c ON c.cand_id=h.cand_id
                       WHERE h.epoch_id=? ORDER BY h.generation DESC""", (epoch_id,)):
                series = [r for r in by_cand.get(cand_id, {}).get("runs", [])
                          if r["generation"] == generation]
                total = sum(r["total"] for r in series)
                done = sum(r["done"] for r in series)
                failed = sum(r["failed"] for r in series)
                wins = sum(r["wins"] for r in series)
                losses = sum(r["losses"] for r in series)
                draws = sum(r["draws"] for r in series)
                valid = wins + losses + draws
                score = (wins + 0.5 * draws) / valid if total and valid == total else None
                train_rows = self.conn.execute(
                    """SELECT opp_name, SUM(CASE outcome WHEN 'win' THEN 1.0
                           WHEN 'draw' THEN 0.5 ELSE 0 END), COUNT(*)
                       FROM games WHERE cand_id=? AND outcome IN ('win','loss','draw')
                       GROUP BY opp_name""", (cand_id,)).fetchall()
                training = (sum(points / n for _, points, n in train_rows) / len(train_rows)
                            if train_rows else None)
                schedules.append({
                    "generation": generation, "cand_id": cand_id, "name": name,
                    "status": status, "error": error, "done": done, "failed": failed,
                    "invalid": done - valid, "total": total,
                    "wins": wins, "losses": losses, "draws": draws,
                    "training_score": training, "holdout_score": score,
                    "gap": score - training if score is not None and training is not None else None,
                })
        return {"epoch_id": epoch_id, "candidates": out,
                "holdout_decks": deck_names, "automatic": schedules}

    # -- tournaments (single-elimination brackets over an epoch's top decks) --

    def create_tournament(self, epoch_id: int, size: int = 16,
                          games_per_match: int = 6) -> dict:
        """Single-elimination bracket of the epoch's top `size` ranked decks.

        Seeds are fitness ranks fixed at creation; the bracket pairs them in
        standard order (see _bracket_seed_order). Every matchup is a normal
        match-lane series (same lease/result vocabulary as user matches);
        winners advance as series complete, and the last standing deck is the
        champion. Series ties go to the better seed."""
        if size not in (4, 8, 16, 32):
            raise C2Error("tournament size must be 4, 8, 16 or 32")
        if isinstance(games_per_match, bool) or not isinstance(games_per_match, int) \
                or not (1 <= games_per_match <= MAX_MATCH_GAMES):
            raise C2Error(f"games_per_match must be an integer 1..{MAX_MATCH_GAMES}")
        with self._lock:
            erow = self.conn.execute(
                "SELECT run_id, config_json FROM epochs WHERE epoch_id=?",
                (epoch_id,)).fetchone()
            if erow is None:
                raise C2Error(f"no such epoch {epoch_id}", 404)
            run_id, cfg_json = erow
            agent = json.loads(cfg_json).get("agent") or MATCH_AGENT
            ranked = self.conn.execute(
                """SELECT c.cand_id, c.name FROM candidates c
                   WHERE c.run_id=? AND c.fitness IS NOT NULL
                   ORDER BY c.fitness DESC, c.cand_id ASC LIMIT ?""",
                (run_id, size)).fetchall()
            if len(ranked) < size:
                raise C2Error(f"epoch {epoch_id} has only {len(ranked)} ranked "
                              f"decks (a size-{size} tournament needs {size})")
            cur = self.conn.execute(
                """INSERT INTO tournaments(epoch_id, size, games_per_match,
                      status, created_at) VALUES(?,?,?,?,?)""",
                (epoch_id, size, games_per_match, "running", deck_ga_db._now()))
            tid = cur.lastrowid
            order = _bracket_seed_order(size)
            for slot in range(size // 2):
                sa, sb = order[2 * slot], order[2 * slot + 1]
                m = self.create_match(
                    None,
                    {"epoch_id": epoch_id, "candidate": ranked[sa - 1][1]},
                    {"epoch_id": epoch_id, "candidate": ranked[sb - 1][1]},
                    games_per_match, kind="tournament", agent=agent)
                self.conn.execute(
                    """INSERT INTO tournament_matches(tournament_id, round, slot,
                          seed_a, seed_b, cand_a, cand_b, match_id)
                       VALUES(?,?,?,?,?,?,?,?)""",
                    (tid, 1, slot, sa, sb, ranked[sa - 1][0], ranked[sb - 1][0],
                     m["match_id"]))
            # Placeholder rows for later rounds — advancement seats winners
            # into them and materialises a series once both sides are known.
            for r in range(2, size.bit_length()):
                for slot in range(size >> r):
                    self.conn.execute(
                        """INSERT INTO tournament_matches(tournament_id, round,
                              slot, seed_a, seed_b, cand_a, cand_b)
                           VALUES(?,?,?,?,?,?,?)""",
                        (tid, r, slot, 0, 0, None, None))
            self.conn.commit()
        return self.tournaments(epoch_id=epoch_id)[0]

    def _advance_tournaments_for_match(self, match_id) -> None:
        """Seat a finished tournament series' winner in the next round — or
        crown the champion. Idempotent; called when a series game is submitted
        or permanently failed. Series ties advance the better seed."""
        if match_id is None:
            return
        with self._lock:
            tm = self.conn.execute(
                """SELECT tournament_id, round, slot, seed_a, seed_b,
                          cand_a, cand_b, winner_cand_id
                   FROM tournament_matches WHERE match_id=?""",
                (match_id,)).fetchone()
            if tm is None or tm[7] is not None:
                return  # not a tournament matchup, or already advanced
            tid, rnd, slot, seed_a, seed_b, cand_a, cand_b = tm[:7]
            open_games = self.conn.execute(
                """SELECT COUNT(*) FROM match_games
                   WHERE match_id=? AND state IN ('pending','assigned')""",
                (match_id,)).fetchone()[0]
            if open_games:
                return  # series still playing
            size = self.conn.execute(
                "SELECT size FROM tournaments WHERE tournament_id=?",
                (tid,)).fetchone()[0]

            def cand_name(cid):
                return self.conn.execute(
                    "SELECT name FROM candidates WHERE cand_id=?", (cid,)).fetchone()[0]

            name_a, name_b = cand_name(cand_a), cand_name(cand_b)
            wins_a = wins_b = 0
            for (row_text,) in self.conn.execute(
                    """SELECT row_text FROM match_games
                       WHERE match_id=? AND state='done'""", (match_id,)):
                parsed = deck_ga_db.parse_result_row(row_text) if row_text else None
                if parsed is None:
                    continue
                wb = parsed.get("winnerBot")
                if wb == name_a:
                    wins_a += 1
                elif wb == name_b:
                    wins_b += 1
            if wins_a > wins_b:
                winner, wseed = cand_a, seed_a
            elif wins_b > wins_a:
                winner, wseed = cand_b, seed_b
            else:
                winner, wseed = ((cand_a, seed_a) if seed_a <= seed_b
                                 else (cand_b, seed_b))
            self.conn.execute(
                """UPDATE tournament_matches SET winner_cand_id=?
                   WHERE tournament_id=? AND round=? AND slot=?""",
                (winner, tid, rnd, slot))
            total_rounds = size.bit_length() - 1  # size is a power of two
            if rnd < total_rounds:
                nslot = slot // 2
                ccol, scols = ("cand_a", "seed_a") if slot % 2 == 0 else ("cand_b", "seed_b")
                self.conn.execute(
                    f"""UPDATE tournament_matches SET {ccol}=?, {scols}=?
                       WHERE tournament_id=? AND round=? AND slot=?""",
                    (winner, wseed, tid, rnd + 1, nslot))
                nxt = self.conn.execute(
                    """SELECT cand_a, cand_b FROM tournament_matches
                       WHERE tournament_id=? AND round=? AND slot=?""",
                    (tid, rnd + 1, nslot)).fetchone()
                if nxt[0] is not None and nxt[1] is not None:
                    tinfo = self.conn.execute(
                        """SELECT t.epoch_id, t.games_per_match, e.config_json
                           FROM tournaments t JOIN epochs e ON e.epoch_id = t.epoch_id
                           WHERE t.tournament_id=?""", (tid,)).fetchone()
                    agent = json.loads(tinfo[2]).get("agent") or MATCH_AGENT
                    m = self.create_match(
                        None,
                        {"epoch_id": tinfo[0], "candidate": cand_name(nxt[0])},
                        {"epoch_id": tinfo[0], "candidate": cand_name(nxt[1])},
                        tinfo[1], kind="tournament", agent=agent)
                    self.conn.execute(
                        """UPDATE tournament_matches SET match_id=?
                           WHERE tournament_id=? AND round=? AND slot=?""",
                        (m["match_id"], tid, rnd + 1, nslot))
            else:
                self.conn.execute(
                    """UPDATE tournaments SET status='complete',
                      champion_cand_id=? WHERE tournament_id=?""",
                    (winner, tid))
            self.conn.commit()

    def tournaments(self, epoch_id: int | None = None) -> list[dict]:
        """Tournaments (newest first) with per-matchup seeds, winners and live
        series progress — the bracket view's payload."""
        with self._lock:
            tcols = [d[0] for d in self.conn.execute(
                "SELECT * FROM tournaments LIMIT 0").description]
            if epoch_id is not None:
                trows = self.conn.execute(
                    """SELECT * FROM tournaments WHERE epoch_id=?
                       ORDER BY tournament_id DESC""", (epoch_id,)).fetchall()
            else:
                trows = self.conn.execute(
                    "SELECT * FROM tournaments ORDER BY tournament_id DESC").fetchall()
            out = []
            for tr in trows:
                t = dict(zip(tcols, tr))
                matches = []
                for m in self.conn.execute(
                        """SELECT round, slot, seed_a, seed_b, cand_a, cand_b,
                                  winner_cand_id, match_id
                           FROM tournament_matches WHERE tournament_id=?
                           ORDER BY round, slot""", (t["tournament_id"],)):
                    rnd, slot, sa, sb, ca, cb, wcid, mid = m

                    def side(cid, seed):
                        if cid is None:
                            return {"cand_id": None, "seed": None,
                                    "name": None, "fitness": None}
                        row = self.conn.execute(
                            "SELECT name, fitness FROM candidates WHERE cand_id=?",
                            (cid,)).fetchone()
                        return {"cand_id": cid, "seed": seed,
                                "name": row[0] if row else None,
                                "fitness": row[1] if row else None}

                    done = failed = total = 0
                    if mid is not None:
                        done, failed, total = self.conn.execute(
                            """SELECT COALESCE(SUM(state='done'),0),
                                      COALESCE(SUM(state='failed'),0), COUNT(*)
                               FROM match_games WHERE match_id=?""",
                            (mid,)).fetchone()
                    matches.append({"round": rnd, "slot": slot, "match_id": mid,
                                    "winner_cand_id": wcid,
                                    "a": side(ca, sa), "b": side(cb, sb),
                                    "games_done": done, "games_failed": failed,
                                    "games_total": total})
                champ = None
                if t["champion_cand_id"] is not None:
                    crow = self.conn.execute(
                        "SELECT name, fitness FROM candidates WHERE cand_id=?",
                        (t["champion_cand_id"],)).fetchone()
                    champ = {"cand_id": t["champion_cand_id"],
                             "name": crow[0] if crow else None,
                             "fitness": crow[1] if crow else None}
                t["matches"] = matches
                t["champion"] = champ
                out.append(t)
        return out

    @_locked
    def _resolve_match_deck(self, ref, side: str) -> tuple[str, dict]:
        """One side of a match from any of the three reference forms:
        {"upload_id": n} | {"epoch_id": n, "candidate": name} |
        {"name": str, "cards": {name: count}}."""
        if not isinstance(ref, dict):
            raise C2Error(f"{side} must be an object "
                          "(upload_id | epoch_id+candidate | name+cards)")
        if "upload_id" in ref:
            row = self.conn.execute(
                "SELECT name, cards_json FROM user_decks WHERE deck_id=?",
                (ref.get("upload_id"),)).fetchone()
            if row is None:
                raise C2Error(f"no such uploaded deck {ref.get('upload_id')!r}", 404)
            return row[0], json.loads(row[1])
        if "epoch_id" in ref and "candidate" in ref:
            cand = self.conn.execute(
                """SELECT c.cand_id FROM candidates c
                   JOIN generations g ON g.gen_id = c.gen_id
                   WHERE g.run_id = (SELECT run_id FROM epochs WHERE epoch_id = ?)
                     AND c.name = ?""", (ref.get("epoch_id"), ref.get("candidate"))).fetchone()
            if cand is None:
                raise C2Error(f"epoch {ref.get('epoch_id')} has no candidate "
                              f"{ref.get('candidate')!r}", 404)
            cards = dict(self.conn.execute(
                "SELECT card_name, count FROM cards WHERE cand_id=?", (cand[0],)).fetchall())
            return str(ref["candidate"]), cards
        if "name" in ref and "cards" in ref:
            self._validate_deck_cards(ref.get("cards"))
            return str(ref["name"])[:120], dict(ref["cards"])
        raise C2Error(f"{side} must be one of: {{upload_id}} | "
                      "{{epoch_id, candidate}} | {{name, cards}}")

    def create_match(self, key_id: int | None, deck_a_ref, deck_b_ref, games,
                     kind: str = "user", agent: str | None = None, *,
                     effort: int | None = None, effort_version: str | None = None,
                     _commit: bool = True) -> dict:
        """Queue an on-demand deck-vs-deck series.

        Games land in match_games with the same lease/result vocabulary the
        workers already speak; assign_work leases match units ahead of epoch
        units so the series feels immediate. Seats mirror on odd game indices
        and seeds follow pool_seed_for, exactly like the epoch races."""
        limit = MAX_USER_MATCH_GAMES if kind == "user" else MAX_MATCH_GAMES
        if isinstance(games, bool) or not isinstance(games, int) \
                or not (1 <= games <= limit):
            raise C2Error(f"games must be an integer 1..{limit}")
        try:
            effort, effort_version = validate_effort(effort, effort_version)
        except ValueError as exc:
            raise C2Error(str(exc)) from exc

        name_a, cards_a = self._resolve_match_deck(deck_a_ref, "deck_a")
        name_b, cards_b = self._resolve_match_deck(deck_b_ref, "deck_b")
        agent = agent or MATCH_AGENT
        deck_a = {"name": name_a, "cards": cards_a}
        deck_b = {"name": name_b, "cards": cards_b}
        timeout_sec = MATCH_TIMEOUT_SEC if effort is None else max(MATCH_TIMEOUT_SEC,
                                                                   MAX_RETRY_TIMEOUT_SEC)
        with self._lock:
            if key_id is not None:
                active = self.conn.execute(
                    """SELECT COUNT(*) FROM user_matches m
                       WHERE m.key_id = ? AND m.cancelled_at IS NULL
                         AND EXISTS (SELECT 1 FROM match_games g
                                     WHERE g.match_id = m.match_id
                                       AND g.state IN ('pending','assigned'))""",
                    (key_id,)).fetchone()[0]
                if active >= MAX_ACTIVE_MATCHES_PER_KEY:
                    raise C2Error(f"this key already holds {active} open matches "
                                  f"(cap {MAX_ACTIVE_MATCHES_PER_KEY})")
            now = deck_ga_db._now()
            cur = self.conn.execute(
                """INSERT INTO user_matches(key_id, deck_a_name, deck_a_json,
                      deck_b_name, deck_b_json, games, agent, max_turns,
                      timeout_sec, kind, created_at, effort, effort_version)
                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (key_id, name_a, json.dumps(deck_a), name_b, json.dumps(deck_b),
                 games, agent, MATCH_MAX_TURNS, timeout_sec, kind, now, effort, effort_version),
            )
            match_id = cur.lastrowid
            for i in range(games):
                seat_a = deck_a if i % 2 == 0 else deck_b
                seat_b = deck_b if i % 2 == 0 else deck_a
                self.conn.execute(
                    """INSERT INTO match_games(game_id, match_id, game_index,
                          candidate, opp_name, seed, deck_a_json, deck_b_json,
                          agent, max_turns, timeout_sec, created_at, effort, effort_version)
                       VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (f"m{match_id}-g{i}", match_id, i, name_a, name_b,
                     pool_seed_for(match_id, 0, i),
                     json.dumps(seat_a), json.dumps(seat_b),
                     agent, MATCH_MAX_TURNS, timeout_sec, now, effort, effort_version),
                )
            if _commit:
                self.conn.commit()
        return self.match_detail(match_id)

    _MATCH_COLS = ("match_id, key_id, deck_a_name, deck_a_json, deck_b_name,"
                   " deck_b_json, games, agent, max_turns, timeout_sec,"
                   " cancelled_at, kind, created_at, effort, effort_version")

    def _match_status(self, m: dict) -> str:
        if m["cancelled_at"]:
            return "cancelled"
        total = m.get("total", 0)
        if total and m.get("done", 0) + m.get("failed", 0) >= total:
            return "complete"
        if m.get("assigned", 0):
            return "running"
        return "queued"

    @_locked
    def list_matches(self) -> list[dict]:
        rows = self.conn.execute(
            f"""SELECT m.{self._MATCH_COLS.replace(', ', ', m.')}, k.name,
                      COALESCE(SUM(g.state='done'), 0), COALESCE(SUM(g.state='failed'), 0),
                      COALESCE(SUM(g.state='assigned'), 0), COALESCE(SUM(g.state='pending'), 0),
                      COUNT(g.game_id)
               FROM user_matches m
               LEFT JOIN match_games g ON g.match_id = m.match_id
               LEFT JOIN api_keys k ON k.key_id = m.key_id
               WHERE m.kind = 'user'
               GROUP BY m.match_id ORDER BY m.match_id DESC LIMIT 200""").fetchall()
        # COALESCE keeps a fully-cancelled match (all games deleted) at zeros
        # instead of NULL sums.
        out = []
        for r in rows:
            m = dict(zip((*self._MATCH_COLS.split(", "), "key_name", "done",
                          "failed", "assigned", "pending", "total"), r))
            m["deck_a"] = json.loads(m.pop("deck_a_json"))
            m["deck_b"] = json.loads(m.pop("deck_b_json"))
            m["status"] = self._match_status(m)
            out.append(m)
        return out

    @_locked
    def match_detail(self, match_id: int) -> dict:
        row = self.conn.execute(
            f"SELECT m.{self._MATCH_COLS.replace(', ', ', m.')}, k.name"
            " FROM user_matches m"
            " LEFT JOIN api_keys k ON k.key_id = m.key_id"
            " WHERE m.match_id=?", (match_id,)).fetchone()
        if row is None:
            raise C2Error(f"no such match {match_id}", 404)
        m = dict(zip((*self._MATCH_COLS.split(", "), "key_name"), row))
        m["deck_a"] = json.loads(m.pop("deck_a_json"))
        m["deck_b"] = json.loads(m.pop("deck_b_json"))
        grows = self.conn.execute(
            """SELECT game_id, game_index, seed, state, client_id, completed_at,
                      error, row_text
               FROM match_games WHERE match_id=? ORDER BY game_index""",
            (match_id,)).fetchall()
        games = []
        for gid, idx, seed, state, client, completed, error, row_text in grows:
            g = {"game_id": gid, "game_index": idx, "seed": seed, "state": state,
                 "client_id": client, "completed_at": completed, "error": error,
                 "result": None}
            if row_text:
                parsed = deck_ga_db.parse_result_row(row_text)
                if parsed:
                    g["result"] = parsed
            games.append(g)
        counts = {"done": 0, "failed": 0, "assigned": 0, "pending": 0}
        for g in games:
            if g["state"] in counts:
                counts[g["state"]] += 1
        m.update(counts, total=len(games))
        m["status"] = self._match_status(m)
        m["max_extended_games"] = MAX_USER_MATCH_GAMES if m["kind"] == "user" else None
        m["games"] = games
        return m

    def extend_match(self, match_id: int, key_id: int | None, games: int,
                     is_admin: bool = False) -> dict:
        """Append games to a completed user match, preserving its original settings."""
        if isinstance(games, bool) or not isinstance(games, int) or games < 1:
            raise C2Error("games must be a positive integer")
        with self._lock:
            row = self.conn.execute(
                """SELECT key_id, kind, cancelled_at, deck_a_name, deck_b_name,
                          deck_a_json, deck_b_json, agent, max_turns, timeout_sec,
                          effort, effort_version
                   FROM user_matches WHERE match_id=?""", (match_id,)).fetchone()
            if row is None:
                raise C2Error(f"no such match {match_id}", 404)
            (owner, kind, cancelled, name_a, name_b, deck_a, deck_b, agent,
             max_turns, timeout_sec, effort, effort_version) = row
            if not is_admin and owner != key_id:
                raise C2Error("only the creating key (or the server token) "
                              "can extend this match", 403)
            if kind != "user" or cancelled:
                raise C2Error("only completed user matches can be extended")
            count, settled, last = self.conn.execute(
                """SELECT COUNT(*), COALESCE(SUM(state IN ('done','failed')), 0),
                          MAX(game_index) FROM match_games WHERE match_id=?""",
                (match_id,)).fetchone()
            if not count or count != settled:
                raise C2Error("only completed user matches can be extended")
            if count + games > MAX_USER_MATCH_GAMES:
                raise C2Error(f"an extended match may have at most {MAX_USER_MATCH_GAMES} games")
            if owner is not None:
                active = self.conn.execute(
                    """SELECT COUNT(*) FROM user_matches m
                       WHERE m.key_id=? AND m.cancelled_at IS NULL
                         AND EXISTS (SELECT 1 FROM match_games g
                                     WHERE g.match_id=m.match_id
                                       AND g.state IN ('pending','assigned'))""",
                    (owner,)).fetchone()[0]
                if active >= MAX_ACTIVE_MATCHES_PER_KEY:
                    raise C2Error(f"this key already holds {active} open matches "
                                  f"(cap {MAX_ACTIVE_MATCHES_PER_KEY})")
            now = deck_ga_db._now()
            with self.conn:
                for i in range(last + 1, last + 1 + games):
                    seat_a, seat_b = (deck_a, deck_b) if i % 2 == 0 else (deck_b, deck_a)
                    self.conn.execute(
                        """INSERT INTO match_games(game_id, match_id, game_index,
                              candidate, opp_name, seed, deck_a_json, deck_b_json,
                              agent, max_turns, timeout_sec, created_at, effort, effort_version)
                           VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (f"m{match_id}-g{i}", match_id, i, name_a, name_b,
                         pool_seed_for(match_id, 0, i), seat_a, seat_b, agent,
                         max_turns, timeout_sec, now, effort, effort_version))
                self.conn.execute("UPDATE user_matches SET games=? WHERE match_id=?",
                                  (count + games, match_id))
        return self.match_detail(match_id)

    def cancel_match(self, match_id: int, key_id: int | None,
                     is_admin: bool = False) -> dict:
        """Cancel a match: pending units are dropped, in-flight (assigned)
        games finish and still count. Creators or the server token only."""
        with self._lock:
            row = self.conn.execute(
                "SELECT key_id, cancelled_at FROM user_matches WHERE match_id=?",
                (match_id,)).fetchone()
            if row is None:
                raise C2Error(f"no such match {match_id}", 404)
            if not is_admin and row[0] != key_id:
                raise C2Error("only the creating key (or the server token) "
                              "can cancel this match", 403)
            if not row[1]:
                self.conn.execute(
                    "UPDATE user_matches SET cancelled_at=? WHERE match_id=?",
                    (deck_ga_db._now(), match_id),
                )
                self.conn.execute(
                    "DELETE FROM match_games WHERE match_id=? AND state='pending'",
                    (match_id,),
                )
                self.conn.commit()
        return self.match_detail(match_id)

    @_locked
    def queue_summary(self) -> dict:
        counts = dict(self.conn.execute(
            "SELECT state, COUNT(*) FROM work_units GROUP BY state").fetchall())
        mcounts = dict(self.conn.execute(
            "SELECT state, COUNT(*) FROM match_games GROUP BY state").fetchall())
        # last_heartbeat is an ISO-8601 Z string — compare against one (a
        # float cutoff compares TEXT > REAL and never ages anyone out).
        cutoff = (datetime.now(timezone.utc)
                  - timedelta(seconds=3 * self.LEASE_SEC)
                  ).strftime("%Y-%m-%dT%H:%M:%SZ")
        clients = self.conn.execute(
            "SELECT COUNT(*) FROM clients WHERE last_heartbeat > ?",
            (cutoff,),
        ).fetchone()[0]
        return {
            "pending": counts.get("pending", 0),
            "assigned": counts.get("assigned", 0),
            "done": counts.get("done", 0),
            "failed": counts.get("failed", 0),
            "matches_pending": mcounts.get("pending", 0),
            "matches_assigned": mcounts.get("assigned", 0),
            "live_clients": clients,
        }


class _ArgsForRun:
    """The shape GARunDB.open_run reads off the driver's argparse.Namespace."""
    def __init__(self, **kw):
        self.__dict__.update(kw)