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

import json
import random
import sqlite3
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

HERE = Path(__file__).resolve().parent          # <repo>/tools/distributed
TOOLS = HERE.parent                              # <repo>/tools
REPO = TOOLS.parent                              # <repo>
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import deck_ga                                    # noqa: E402
import deck_ga_db                                 # noqa: E402
from deck_ga_db import GARunDB                    # noqa: E402

SCHEMA_VERSION = "1"

#: Operational tables, applied on top of the deck_ga_db schema.
OPERATIONAL_SCHEMA = """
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
  finished_at        TEXT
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
"""

#: Game seeds follow the engine's vs-pool pairing (MatchSeriesConfig.poolSeedFor),
#: so a distributed run pairs candidates exactly like a local one.
def pool_seed_for(base: int, pool_index: int, game: int) -> int:
    return base * 131 + pool_index * 7919 + game * 17 + 3


class C2Error(Exception):
    """A client-facing error with an HTTP-ish status."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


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
    name: str | None = None

    def validate(self) -> None:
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
        for p in self.seed_decks + self.pool:
            if not Path(p).is_file():
                raise C2Error(f"deck file not found: {p}")


class C2State:
    """The server's state: queue, clients, epochs, and the GA results DB."""

    LEASE_SEC = 600.0
    MAX_ATTEMPTS = 3

    def __init__(self, db_path: Path, data_dir: Path, *, vectors_dir: Path | None = None,
                 engine_root: Path | None = None, oracle_gz: Path | None = None,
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
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False, timeout=30)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(deck_ga_db.SCHEMA)
        self.conn.executescript(OPERATIONAL_SCHEMA)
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
        self._implemented_override = implemented_names
        self._graph = None
        self._lands = None
        self._implemented = None
        self._fill_universe = None
        self._lock = __import__("threading").RLock()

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
    def fill_universe(self) -> list[str]:
        if self._fill_universe is None:
            self._fill_universe = [self.graph.name_for_stem(s) for s in self.graph.valid_stems]
        return self._fill_universe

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

    def release_expired_leases(self, now: float | None = None) -> int:
        """Assigned units whose lease ran out go back to the queue — or fail after
        MAX_ATTEMPTS. Returns the number of units touched."""
        now = now if now is not None else time.time()
        with self._lock:
            expired = self.conn.execute(
                """SELECT work_id, attempts FROM work_units
                   WHERE state='assigned' AND lease_until IS NOT NULL AND lease_until < ?""",
                (now,),
            ).fetchall()
            for work_id, attempts in expired:
                if attempts >= self.MAX_ATTEMPTS:
                    self.conn.execute(
                        "UPDATE work_units SET state='failed', error=?, "
                        "client_id=NULL, lease_until=NULL WHERE work_id=?",
                        (f"lease expired after {attempts} attempts", work_id),
                    )
                else:
                    self.conn.execute(
                        """UPDATE work_units SET state='pending', client_id=NULL, lease_until=NULL,
                           assigned_at=NULL WHERE work_id=?""",
                        (work_id,),
                    )
            if expired:
                self.conn.commit()
        return len(expired)

    def assign_work(self, client_id: str, capacity: int) -> list[dict]:
        """Lease up to `capacity` pending units (FIFO) to `client_id`."""
        with self._lock:
            self.release_expired_leases()
            rows = self.conn.execute(
                """SELECT work_id, game_id, epoch_id, generation, candidate, opp_name, seed,
                          deck_a_json, deck_b_json, agent, max_turns, timeout_sec
                   FROM work_units WHERE state='pending' ORDER BY work_id LIMIT ?""",
                (capacity,),
            ).fetchall()
            now = time.time()
            lease_until = now + self.LEASE_SEC
            now_iso = deck_ga_db._now()
            for r in rows:
                self.conn.execute(
                    """UPDATE work_units SET state='assigned', client_id=?, lease_until=?,
                       assigned_at=?, attempts=attempts+1 WHERE work_id=?""",
                    (client_id, lease_until, now_iso, r[0]),
                )
            self.conn.commit()
        return [
            {
                "game_id": r[1], "epoch_id": r[2], "generation": r[3],
                "candidate": r[4], "opponent": r[5], "seed": r[6],
                "deck_a": json.loads(r[7]), "deck_b": json.loads(r[8]),
                "agent": r[9], "max_turns": r[10], "timeout_sec": r[11],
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
                cur = self.conn.execute(
                    "UPDATE work_units SET lease_until=? WHERE game_id=? AND client_id=? "
                    "AND state='assigned'",
                    (lease_until, game_id, client_id),
                )
                renewed += cur.rowcount
            self.conn.commit()
        return renewed

    def submit_result(self, game_id: str, client_id: str, row: str,
                      metadata: dict | None = None) -> dict:
        """Record one finished game. Returns {"accepted": bool, "reason": ...}."""
        with self._lock:
            unit = self.conn.execute(
                "SELECT work_id, epoch_id, state, candidate, opp_name, seed FROM work_units "
                "WHERE game_id=?", (game_id,),
            ).fetchone()
            if unit is None:
                raise C2Error(f"unknown game_id {game_id!r}", 404)
            work_id, epoch_id, state, candidate, opp_name, seed = unit
            if state == "done":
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
            self.conn.execute(
                """UPDATE work_units SET state='done', completed_at=?, row_text=?,
                   metadata_json=?, client_id=?, error=NULL WHERE work_id=?""",
                (deck_ga_db._now(), row, json.dumps(metadata or {}), client_id, work_id),
            )
            self.conn.commit()
            self._ingest_game(epoch_id, row)
            self.check_generations(epoch_id)
        return {"accepted": True, "reason": "ok"}

    def _ingest_game(self, epoch_id: int, row: str) -> None:
        """Feed one finished game into the tracking tables (candidates/games)."""
        epoch = self.conn.execute(
            "SELECT run_id, current_generation FROM epochs WHERE epoch_id=?", (epoch_id,)
        ).fetchone()
        run_id, generation = epoch
        db = GARunDB(self.db_path)  # shares the file; schema is idempotent
        try:
            db.bind(run_id)
            gen_row = db.conn.execute(
                "SELECT gen_id FROM generations WHERE run_id=? AND idx=?", (run_id, generation)
            ).fetchone()
            if gen_row is None:
                return  # generation not planned through the tracking db yet (should not happen)
            gen_id = gen_row[0]
            cands = dict(db.conn.execute(
                "SELECT name, cand_id FROM candidates WHERE gen_id=?", (gen_id,)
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

    # -- epochs -------------------------------------------------------------------

    def create_epoch(self, config: EpochConfig) -> dict:
        config.validate()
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
            db = GARunDB(self.db_path)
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
        self.advance_generation(epoch_id)
        return {"epoch_id": epoch_id, "run_id": run_id, "run_dir": str(run_dir)}

    def epoch(self, epoch_id: int) -> dict | None:
        row = self.conn.execute(
            """SELECT epoch_id, run_id, name, status, current_generation, max_generations,
                      created_at, finished_at FROM epochs WHERE epoch_id=?""",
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
            "queue": counts,
        }

    def list_epochs(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT epoch_id FROM epochs ORDER BY epoch_id"
        ).fetchall()
        return [e for e in (self.epoch(r[0]) for r in rows) if e]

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

        population = self._population_for(epoch_id, run_id, config, current_gen, next_gen)
        run_dir = Path(self.conn.execute(
            "SELECT run_dir FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
        cand_dir = run_dir / f"gen-{next_gen}" / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)

        db = GARunDB(self.db_path)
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
                    ops=ind.ops,
                )
            db.finish_generation(gen_id)
        finally:
            db.close()

        self._enqueue_games(epoch_id, next_gen, names, config)
        self.conn.execute(
            "UPDATE epochs SET current_generation=? WHERE epoch_id=?", (next_gen, epoch_id))
        self.conn.commit()

    def _population_for(self, epoch_id: int, run_id: int, config: EpochConfig,
                        current_gen: int, next_gen: int) -> list["deck_ga.Individual"]:
        """Gen 0 from the seed decks; later generations bred from the ranked
        previous generation (elites + crossover children of the top half)."""
        rng = random.Random((config.breeding_seed or config.seed) + next_gen * 1009)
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
        db = GARunDB(self.db_path)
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
        db = GARunDB(self.db_path)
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

    def _enqueue_games(self, epoch_id: int, gen: int, names: list[str],
                       config: EpochConfig) -> None:
        """One work unit per candidate x pool deck x game, on the engine's paired
        seeds; seats mirror on odd games (candidate seat0 on even), exactly like
        the engine's vs-pool mode."""
        pool_paths = [Path(p) for p in config.pool]
        pool_decks = []
        for i, p in enumerate(pool_paths):
            _, counts = deck_ga.read_dck(p, self.implemented)
            pool_decks.append({"name": f"ref{i}", "cards": counts, "path": str(p)})
        now_iso = deck_ga_db._now()
        run_row = self.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
        db = GARunDB(self.db_path)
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
                        for g in range(config.games_per_matchup):
                            game_id = f"e{epoch_id}-g{gen}-{cand_name}-r{pi}-{g}"
                            seed = pool_seed_for(config.seed, pi, g)
                            candidate_seat0 = (g % 2 == 0)
                            deck_a = cand_side if candidate_seat0 else pool
                            deck_b = pool if candidate_seat0 else cand_side
                            self.conn.execute(
                                """INSERT INTO work_units(game_id, epoch_id, generation, candidate,
                                      opp_name, seed, deck_a_json, deck_b_json, agent, max_turns,
                                      timeout_sec, created_at)
                                   VALUES(?,?,?,?,?,?,?,?,?,?,?,?)""",
                                (game_id, epoch_id, gen, cand_name, pool["name"], seed,
                                 json.dumps(deck_a), json.dumps(deck_b), config.agent,
                                 config.max_turns, config.timeout_sec, now_iso),
                            )
                self.conn.commit()
        finally:
            db.close()

    def check_generations(self, epoch_id: int) -> None:
        """If the current generation has no unssettled units left, finish it
        (fitness, champion, breed) — which enqueues the next generation."""
        epoch = self.conn.execute(
            "SELECT status, current_generation FROM epochs WHERE epoch_id=?", (epoch_id,)
        ).fetchone()
        if epoch is None or epoch[0] != "running" or epoch[1] < 0:
            return
        gen = epoch[1]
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

    def _finish_generation(self, epoch_id: int, gen: int) -> None:
        epoch = self.conn.execute(
            "SELECT run_id, config_json FROM epochs WHERE epoch_id=?", (epoch_id,)
        ).fetchone()
        run_id, config_json = epoch
        config = EpochConfig(**json.loads(config_json))
        run_dir = Path(self.conn.execute(
            "SELECT run_dir FROM runs WHERE run_id=?", (run_id,)).fetchone()[0])
        rows = [r[0] for r in self.conn.execute(
            """SELECT row_text FROM work_units
               WHERE epoch_id=? AND generation=? AND state='done' AND row_text IS NOT NULL""",
            (epoch_id, gen),
        ).fetchall()]
        expected = config.games_per_matchup * len(config.pool)
        names = [r[0] for r in self.conn.execute(
            "SELECT name FROM candidates c JOIN generations g ON g.gen_id=c.gen_id "
            "WHERE g.run_id=? AND g.idx=? ORDER BY c.name", (run_id, gen),
        ).fetchall()]
        stats = deck_ga.fitness_from_rows(rows, names, expected_per_candidate=expected)

        db = GARunDB(self.db_path)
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
            ranked = sorted(names, key=lambda n: (-stats[n]["fitness"], n))
            db.set_gen_best(gen_id, name_to_cand[ranked[0]])

            # Champion: strict improvement over the run's best so far.
            best = ranked[0]
            champ_row = db.conn.execute(
                "SELECT MAX(fitness) FROM champion_events WHERE run_id=?", (run_id,)
            ).fetchone()
            champ_fitness = champ_row[0] if champ_row[0] is not None else -1.0
            if stats[best]["fitness"] > champ_fitness:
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

        if gen + 1 >= config.max_generations:
            self._finish_epoch(epoch_id, run_id, "complete")
        else:
            self.advance_generation(epoch_id)

    def _finish_epoch(self, epoch_id: int, run_id: int, status: str) -> None:
        self.conn.execute(
            "UPDATE epochs SET status=?, finished_at=? WHERE epoch_id=?",
            (status, deck_ga_db._now(), epoch_id),
        )
        self.conn.commit()
        db = GARunDB(self.db_path)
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
        return {"released": released, "advanced": advanced}

    def queue_summary(self) -> dict:
        counts = dict(self.conn.execute(
            "SELECT state, COUNT(*) FROM work_units GROUP BY state").fetchall())
        clients = self.conn.execute(
            "SELECT COUNT(*) FROM clients WHERE last_heartbeat > ?",
            (time.time() - 3 * self.LEASE_SEC,),
        ).fetchone()[0]
        return {
            "pending": counts.get("pending", 0),
            "assigned": counts.get("assigned", 0),
            "done": counts.get("done", 0),
            "failed": counts.get("failed", 0),
            "live_clients": clients,
        }


class _ArgsForRun:
    """The shape GARunDB.open_run reads off the driver's argparse.Namespace."""
    def __init__(self, **kw):
        self.__dict__.update(kw)