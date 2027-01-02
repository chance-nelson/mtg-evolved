#!/usr/bin/env python3
"""Read-only queries behind the C2 admin panel.

Every function takes a live `C2State` and returns plain JSON-serialisable
data. Reads run under the state lock so a snapshot is never torn by the tick
thread mid-query. The panel itself is `admin.html`, served by `c2_server`.
"""
from __future__ import annotations

import heapq
import json
import sqlite3
import sys
import time
from contextlib import closing, contextmanager
from dataclasses import asdict
from datetime import UTC, datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

# deck_ga lives one level up (tools/), and c2_server may import this module
# before c2_core has put tools/ on sys.path — replicate c2_core's guard.
TOOLS = Path(__file__).resolve().parent.parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import deck_ga
from mana_solver import ManaBaseSolver, SpellGenome, parse_mana_cost
from c2_core import C2Error, EpochConfig, activity_hours, activity_rate


def _rows(conn: sqlite3.Connection, sql: str, args=()) -> list[dict]:
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, args)]
    finally:
        conn.row_factory = None


@contextmanager
def _read_snapshot(state):
    if str(state.db_path) == ":memory:":
        with state._lock:
            yield state.conn
    else:
        uri = state.db_path.resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=5)) as conn:
            conn.execute("BEGIN")
            yield conn


# --- caches for the expensive read-only computations ------------------------
# Both caches live on the C2State object (so each test's fresh state gets a
# fresh cache, keeping tests hermetic) and are serialised by state._lock,
# which every admin reader already holds for the duration of its query. See
# _gen_pairsim and _client_work_stats.
_WORKSTATS_TTL = 30.0  # seconds; per-client work totals tolerate brief staleness


def _cache(state) -> dict:
    """Lazily attach this state's admin cache: {'pairsim': {}, 'workstats': {}}."""
    c = getattr(state, "_admin_cache", None)
    if c is None:
        c = {"pairsim": {}, "workstats": {}}
        state._admin_cache = c
    return c


def _units_by_epoch(state) -> dict[int, dict[str, int]]:
    out: dict[int, dict[str, int]] = {}
    for r in _rows(state.conn, "SELECT epoch_id, state, COUNT(*) AS n "
                              "FROM work_units GROUP BY epoch_id, state"):
        out.setdefault(r["epoch_id"], {})[r["state"]] = r["n"]
    return out


def _iso_age(iso: str) -> float:
    """Seconds since an ISO-8601 timestamp (the server writes UTC with a Z)."""
    from datetime import datetime
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:  # naive stamps are local
            dt = dt.astimezone()
        return max(0.0, time.time() - dt.timestamp())
    except (ValueError, TypeError):
        return 0.0


def deck_similarity(a: dict, b: dict) -> float:
    """Mirror of deck_ga.deck_similarity (inlined so this module stays
    dependency-free): shared card mass divided by the smaller deck total."""
    if not a or not b:
        return 0.0
    shared = sum(min(n, b.get(c, 0)) for c, n in a.items())
    return shared / min(sum(a.values()), sum(b.values()))


def _client_work_stats(state, where: str = "", args=()) -> dict[str, dict]:
    """Per-client work totals from done units: game count, mean per-game
    duration (results CSV column 9), and the engines/hostnames clients
    reported in their result metadata.

    Scanning every done work unit is the most expensive admin read — it grows
    with the whole run history — so the result is cached on the state for
    _WORKSTATS_TTL seconds, and rebuilds are INCREMENTAL: only units whose
    completed_at is at or after the previous build's watermark are scanned
    (completed_at is an ISO string, so the comparison is lexicographic;
    idx_wu_done_recent / idx_wu_epoch_done serve the range). Finalised
    seconds fold into per-client totals that carry across builds; the last
    5 seconds are re-scanned and rebuilt from scratch every time, so a game
    that lands in an already-seen second is counted exactly once. Only the
    first build is a full scan. The cached result dict is shared between callers,
    which must not mutate it — merges copy the accumulators. Runs under
    state._lock, which serialises access.

    Caveat: rows removed out-of-band (the purge_epochs CLI) leave their
    aggregates over-counted until the process restarts — the watermark only
    moves forward."""
    cache = _cache(state)["workstats"]
    key = (where, tuple(args))
    now = time.time()
    entry = cache.get(key)
    if entry is not None and entry["expires"] > now:
        return entry["data"]
    prev = entry or {}
    watermark = prev.get("watermark", "")
    # Finalised per-client totals (seconds below the watermark) carry across
    # builds; the scan window is rebuilt from scratch every time, which is
    # what makes same-second stragglers correct without a seen-set.
    totals: dict[str, dict] = {
        cid: {"games": v["games"], "ms_sum": v["ms_sum"],
              "engines": set(v["engines"]), "hosts": set(v["hosts"])}
        for cid, v in (prev.get("totals") or {}).items()}
    rows = _rows(state.conn,
                 "SELECT client_id, row_text, metadata_json, completed_at "
                 "FROM work_units "
                 "WHERE state='done' AND client_id IS NOT NULL "
                 "AND completed_at >= ?" + where, (watermark,) + tuple(args))
    buckets: dict[str, dict[str, dict]] = {}
    max_seen = ""
    for r in rows:
        sec = (r["completed_at"] or "")[:19]
        if sec > max_seen:
            max_seen = sec
        b = buckets.setdefault(r["client_id"], {}).setdefault(
            sec, {"games": 0, "ms_sum": 0, "engines": set(), "hosts": set()})
        b["games"] += 1
        try:
            b["ms_sum"] += int(r["row_text"].split(",")[9])
        except (IndexError, ValueError, TypeError):
            pass
        try:
            md = json.loads(r["metadata_json"] or "{}")
            if md.get("engine_commit"):
                b["engines"].add(str(md["engine_commit"]))
            if md.get("hostname"):
                b["hosts"].add(str(md["hostname"]))
        except (ValueError, TypeError):
            pass
    # Advance the watermark, keeping a 5s re-scan margin: completed_at is
    # stamped server-side at submit time and never backdated, so a row
    # submitted after this build always lands in a second >= max_seen - 1s
    # and is caught by the next scan.
    if rows and max_seen:
        try:
            cut = (datetime.fromisoformat(max_seen)
                   - timedelta(seconds=5)).isoformat()
        except ValueError:
            cut = max_seen
        if cut > watermark:
            watermark = cut
    for cid, secs in buckets.items():
        tb = totals.setdefault(cid, {"games": 0, "ms_sum": 0,
                                     "engines": set(), "hosts": set()})
        for sec, b in secs.items():
            if sec < watermark:  # finalised — fold into the totals
                tb["games"] += b["games"]
                tb["ms_sum"] += b["ms_sum"]
                tb["engines"] |= b["engines"]
                tb["hosts"] |= b["hosts"]
    result: dict[str, dict] = {}
    for cid in set(totals) | set(buckets):
        t = totals.get(cid, {"games": 0, "ms_sum": 0,
                             "engines": set(), "hosts": set()})
        games, ms = t["games"], t["ms_sum"]
        engines, hosts = set(t["engines"]), set(t["hosts"])
        for sec, b in (buckets.get(cid) or {}).items():
            if sec >= watermark:  # still in the re-scan window
                games += b["games"]
                ms += b["ms_sum"]
                engines |= b["engines"]
                hosts |= b["hosts"]
        result[cid] = {"games": games,
                       "avg_game_ms": round(ms / games) if games else None,
                       "engines": sorted(engines), "hosts": sorted(hosts)}
    cache[key] = {"expires": now + _WORKSTATS_TTL, "data": result,
                  "watermark": watermark, "totals": totals}
    return result


def overview(state) -> dict:
    """Epochs with progress, registered clients, and the global queue."""
    with state._lock:
        epochs = _rows(state.conn,
                       "SELECT epoch_id, run_id, name, status, current_generation, "
                       "max_generations, config_json, created_at, started_at, finished_at, paused "
                       "FROM epochs ORDER BY epoch_id")
        clients = _rows(state.conn,
                        "SELECT client_id, capacity, engine_commit, first_seen, "
                        "last_heartbeat FROM clients ORDER BY client_id")
        units = _units_by_epoch(state)
        gens_built = {r["run_id"]: r["n"] for r in _rows(
            state.conn, "SELECT run_id, COUNT(*) AS n FROM generations GROUP BY run_id")}
        work = _client_work_stats(state)
    now = time.time()
    out_epochs = []
    for e in epochs:
        cfg = json.loads(e.pop("config_json"))
        u = units.get(e["epoch_id"], {})
        total = sum(u.values())
        done = u.get("done", 0)
        out_epochs.append({
            **e,
            "paused": bool(e["paused"]),
            "breed_strategy": cfg.get("breed_strategy") or "elites-plus-crossover",
            "agent": cfg.get("agent", "?"),
            "games_per_matchup": cfg.get("games_per_matchup"),
            "units": {**{k: u.get(k, 0) for k in ("pending", "assigned", "done", "failed")},
                      "total": total},
            "progress": (done / total) if total else 0.0,
            "generations_built": gens_built.get(e["run_id"], 0),
        })
    return {
        "server_time": now,
        "queue": state.queue_summary(),
        "epochs": out_epochs,
        "clients": [{**c,
                     "age_sec": round(_iso_age(c["last_heartbeat"]), 1),
                     **work.get(c["client_id"], {"games": 0, "avg_game_ms": None,
                                                 "engines": [], "hosts": []})}
                    for c in clients],
    }


def _gen_pairsim(state, gen_ids: list[int]) -> dict[int, float | None]:
    """Mean pairwise deck similarity per generation, keyed by position in
    `gen_ids` (callers look it up by generation index; gen_ids arrives
    ORDER BY idx).

    Pairwise similarity is O(decks^2) per generation and a generation's
    decklists are immutable once built, so each generation's value is cached
    on the state. A cache entry records the candidate count it was computed
    from; a mismatch — a generation still being inserted — forces a recompute.
    Runs under state._lock, which serialises access."""
    if not gen_ids:
        return {}
    cache = _cache(state)["pairsim"]
    placeholders = ",".join("?" * len(gen_ids))
    counts = {r["gen_id"]: r["n"] for r in _rows(
        state.conn,
        f"SELECT gen_id, COUNT(*) AS n FROM candidates "
        f"WHERE gen_id IN ({placeholders}) GROUP BY gen_id", gen_ids)}
    out: dict[int, float | None] = {}
    missing: list[int] = []
    pos_of: dict[int, int] = {}
    for i, gid in enumerate(gen_ids):
        pos_of[gid] = i
        entry = cache.get(gid)
        if entry is not None and entry[1] == counts.get(gid, 0):
            out[i] = entry[0]
        else:
            missing.append(gid)
    if missing:
        placeholders = ",".join("?" * len(missing))
        rows = _rows(state.conn,
                     f"""SELECT c.gen_id AS gen_id, c.name AS name,
                                k.card_name AS card, k.count AS count
                         FROM cards k JOIN candidates c ON c.cand_id = k.cand_id
                         WHERE c.gen_id IN ({placeholders})""", missing)
        names: dict[int, dict[str, dict]] = {gid: {} for gid in missing}
        for r in rows:
            names[r["gen_id"]].setdefault(r["name"], {})[r["card"]] = r["count"]
        computed: dict[int, tuple] = {}
        for gid in missing:
            decks = names[gid]
            vals = [deck_similarity(a, b) for a, b in combinations(decks.values(), 2)]
            computed[gid] = (round(sum(vals) / len(vals), 4) if vals else None,
                             counts.get(gid, 0))
        cache.update(computed)
        for gid, (val, _n) in computed.items():
            out[pos_of[gid]] = val
    return out


def _window_client_work_stats(state, epoch_id: int, hours: int) -> dict:
    if not hours:
        return _client_work_stats(state, " AND epoch_id=?", (epoch_id,))
    cache = _cache(state).setdefault("window_workstats", {})
    key = (epoch_id, hours)
    now = time.time()
    hit = cache.get(key)
    if hit is not None and hit[0] > now:
        return hit[1]
    cutoff = datetime.fromtimestamp(
        now - hours * 3600, UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    work = {}
    for row in _rows(state.conn,
                     "SELECT client_id,row_text,metadata_json FROM work_units "
                     "WHERE epoch_id=? AND state='done' AND completed_at>=? "
                     "AND client_id IS NOT NULL", (epoch_id, cutoff)):
        worker = work.setdefault(row["client_id"],
                                 {"games": 0, "ms_sum": 0, "engines": set(), "hosts": set()})
        worker["games"] += 1
        try:
            worker["ms_sum"] += int(row["row_text"].split(",")[9])
        except (AttributeError, IndexError, TypeError, ValueError):
            pass
        try:
            metadata = json.loads(row["metadata_json"] or "{}")
            if metadata.get("engine_commit"):
                worker["engines"].add(str(metadata["engine_commit"]))
            if metadata.get("hostname"):
                worker["hosts"].add(str(metadata["hostname"]))
        except (AttributeError, TypeError, ValueError):
            pass
    result = {
        client: {"games": worker["games"],
                 "avg_game_ms": round(worker["ms_sum"] / worker["games"]),
                 "engines": sorted(worker["engines"]), "hosts": sorted(worker["hosts"])}
        for client, worker in work.items()}
    cache[key] = (now + _WORKSTATS_TTL, result)
    return result


def _generation_deck_progress(conn, epoch_id: int, run_id: int, gen: int,
                              has_maintenance: bool, max_games: int) -> dict:
    """Current candidate evaluation progress; later archive/HoF work is separate."""
    candidates = _rows(
        conn, """SELECT c.cand_id, c.name FROM candidates c
                 JOIN generations g ON g.gen_id=c.gen_id
                 WHERE g.run_id=? AND g.idx=? ORDER BY c.cand_id""", (run_id, gen))
    stage_filter = "AND stage IN (1,2)" if has_maintenance else ""
    units = _rows(
        conn, f"""SELECT candidate, opp_name, state, COUNT(*) AS n FROM work_units
                  WHERE epoch_id=? AND generation=? {stage_filter}
                  GROUP BY candidate, opp_name, state""", (epoch_id, gen))
    races = _rows(
        conn, """SELECT candidate, opp_name, queued, status, reason FROM matchup_races
                 WHERE epoch_id=? AND generation=?""", (epoch_id, gen))

    decks = {c["name"]: {"cand_id": c["cand_id"], "name": c["name"],
                         "done": 0, "assigned": 0, "pending": 0, "failed": 0,
                         "matchups": 0, "settled": 0, "attention": 0,
                         "estimated_games": None} for c in candidates}
    by_matchup = {}
    for unit in units:
        deck = decks.get(unit["candidate"])
        if deck is None or unit["state"] not in ("done", "assigned", "pending", "failed"):
            continue

        deck[unit["state"]] += unit["n"]
        key = (unit["candidate"], unit["opp_name"])
        by_matchup[key] = by_matchup.get(key, 0) + unit["n"]

    failure_reasons = {"game_failure", "invalid_result", "unfinished_game"}
    samples = [r["queued"] for r in races
               if r["status"] != "running" and r["reason"] not in failure_reasons]
    average = sum(samples) / len(samples) if samples else None
    expected = {name: 0.0 for name in decks}
    for race in races:
        deck = decks.get(race["candidate"])
        if deck is None:
            continue

        deck["matchups"] += 1
        queued = max(race["queued"], by_matchup.get((race["candidate"], race["opp_name"]), 0))
        if race["status"] == "running":
            expected[race["candidate"]] += max(queued, min(average or 0, max_games))
        else:
            deck["settled"] += 1
            deck["attention"] += int(race["reason"] in failure_reasons)
            expected[race["candidate"]] += queued

    for deck in decks.values():
        queued = sum(deck[k] for k in ("done", "assigned", "pending", "failed"))
        deck["queued"] = queued
        if deck["matchups"] and (average is not None or deck["settled"] == deck["matchups"]):
            deck["estimated_games"] = max(queued, round(expected[deck["name"]]))

    return {"generation": gen, "racing": bool(races), "sample_matchups": len(samples),
            "average_games": average, "decks": list(decks.values())}


def epoch_detail(state, epoch_id: int, hours: int = 0) -> dict:
    """One epoch: config, per-generation progress + fitness + diversity,
    champion track, per-client work stats, problem units, run metadata,
    and the seed/pool decklists."""
    hours = activity_hours(hours)
    with state._lock:
        row = _rows(state.conn,
                    "SELECT epoch_id, run_id, name, status, current_generation, "
                    "max_generations, config_json, seed_decks_json, pool_json, "
                    "created_at, started_at, finished_at, paused FROM epochs WHERE epoch_id=?",
                    (epoch_id,))
        if not row:
            raise C2Error(f"no such epoch {epoch_id}", 404)
        e = row[0]
        run = _rows(state.conn,
                    "SELECT run_dir, agent, seed, population, games_per_matchup, status, "
                    "engine_commit, started_at, finished_at FROM runs WHERE run_id=?",
                    (e["run_id"],))
        gens = _rows(state.conn,
                     "SELECT gen_id, idx FROM generations WHERE run_id=? ORDER BY idx",
                     (e["run_id"],))
        gen_ids = [g["gen_id"] for g in gens]
        # work_units.generation holds the generation INDEX (not gen_id).
        unit_counts: dict[tuple[int, str], int] = {}
        stage_counts: dict[tuple[int, int, str], int] = {}
        for r in _rows(state.conn,
                       "SELECT generation, state, stage, COUNT(*) AS n FROM work_units "
                       "WHERE epoch_id=? GROUP BY generation, state, stage", (epoch_id,)):
            key = (r["generation"], r["state"])
            unit_counts[key] = unit_counts.get(key, 0) + r["n"]
            stage_counts[(r["generation"], r["stage"], r["state"])] = r["n"]
        if gen_ids:
            placeholders = ",".join("?" * len(gen_ids))
            cand_stats = {r["gen_id"]: r for r in _rows(
                state.conn,
                f"""SELECT gen_id, COUNT(*) AS n, MAX(fitness) AS best,
                           AVG(fitness) AS mean, COUNT(DISTINCT deck_hash) AS "distinct"
                    FROM candidates WHERE gen_id IN ({placeholders}) GROUP BY gen_id""",
                gen_ids)}
            game_counts = {r["gen_id"]: r["n"] for r in _rows(
                state.conn,
                f"""SELECT gen_id, COUNT(*) AS n FROM games
                    WHERE gen_id IN ({placeholders}) GROUP BY gen_id""", gen_ids)}
        else:
            cand_stats, game_counts = {}, {}
        pairsim = _gen_pairsim(state, gen_ids)
        champs = _rows(state.conn,
                       "SELECT ce.gen_id, ce.cand_id, c.name, ce.fitness "
                       "FROM champion_events ce "
                       "JOIN candidates c ON c.cand_id=ce.cand_id "
                       "WHERE ce.run_id=? ORDER BY ce.gen_id", (e["run_id"],))
        # The current top decile of every deck the epoch has ranked so far,
        # by fitness — the same metric as the generations' best column and
        # the champion track. Recomputed on every refresh, so the card shows
        # the present state of the whole-epoch race.
        ranked = _rows(state.conn,
                       "SELECT cand_id, gen_id, name, fitness, wins, losses, "
                       "draws, games FROM candidates "
                       "WHERE run_id=? AND fitness IS NOT NULL "
                       "ORDER BY fitness DESC", (e["run_id"],))
        gen_of = {g["gen_id"]: g["idx"] for g in gens}  # gens = gen_id→idx map
        k_top = max(1, round(len(ranked) * 0.10))
        top_decks = [{"cand_id": r["cand_id"], "gen": gen_of.get(r["gen_id"], -1),
                      "name": r["name"], "fitness": r["fitness"],
                      "wins": r["wins"], "losses": r["losses"],
                      "draws": r["draws"], "games": r["games"]}
                     for r in ranked[:k_top]]
        work = _window_client_work_stats(state, epoch_id, hours)
        problem = _rows(state.conn,
                        """SELECT game_id, generation, candidate, opp_name, state,
                                  client_id, attempts, error, assigned_at
                           FROM work_units
                           WHERE epoch_id=? AND state IN ('failed', 'assigned')
                           ORDER BY state, generation, game_id""", (epoch_id,))
        # PLAN.md pipeline: funnel phase per generation + the MESB archive.
        funnel_phases = {r["generation"]: r["phase"] for r in _rows(
            state.conn,
            "SELECT generation, phase FROM generation_funnel WHERE epoch_id=?",
            (epoch_id,))}
        archive_rows = _rows(state.conn,
                             """SELECT a.cell_x, a.cell_y, a.cell_z, a.name, a.cand_id,
                                       a.behavior_x, a.behavior_y, a.behavior_z, a.fitness_F,
                                       c.wins, c.losses, c.draws, c.games
                                FROM archive_members a
                                LEFT JOIN candidates c ON c.cand_id = a.cand_id
                                WHERE a.epoch_id=?
                                ORDER BY a.fitness_F DESC""", (epoch_id,))
        bounds_rows = _rows(state.conn, "SELECT value FROM meta WHERE key=?",
                            (f"archive_bounds_{epoch_id}",))
        bounds = json.loads(bounds_rows[0]["value"]) if bounds_rows else None
        # Bounds may be the N-dim {"bounds": [[..], ..]} or the pre-entropy
        # {"x": [..], "y": [..]}; normalise to a list of per-axis edge lists.
        if bounds is None:
            bounds_list = None
        elif "bounds" in bounds:
            bounds_list = [list(b) for b in bounds["bounds"]]
        else:
            bounds_list = [bounds.get("x"), bounds.get("y")]
        gauntlet_row = _rows(state.conn, "SELECT state_json FROM gauntlet_state "
                                         "WHERE epoch_id=?", (epoch_id,))
        gauntlet = (json.loads(gauntlet_row[0]["state_json"]) if gauntlet_row
                    else None)
        pool_files = json.loads(e["pool_json"])
        seed_files = json.loads(e["seed_decks_json"])
        cfg = json.loads(e["config_json"])
        current_gen = e["current_generation"]
        has_maintenance = any(gen == current_gen and stage not in (1, 2)
                              for gen, stage, _state in stage_counts)
        deck_progress = _generation_deck_progress(
            state.conn, epoch_id, e["run_id"], current_gen, has_maintenance,
            (cfg.get("spec") or {}).get("matchup_max_games", 100))
    # Per-generation rows.
    generations = []
    for g in gens:
        idx = g["idx"]
        u = {k: unit_counts.get((idx, k), 0)
             for k in ("pending", "assigned", "done", "failed")}
        total = sum(u.values())
        cs = cand_stats.get(g["gen_id"], {})
        # Stages 3/4 are the spec-mode Hall-of-Fame maintenance games.
        stages = {str(s): {k: stage_counts.get((idx, s, k), 0)
                           for k in ("pending", "assigned", "done", "failed")}
                  for s in (1, 2, 3, 4)}
        generations.append({
            "idx": idx, "gen_id": g["gen_id"], "units": u, "total_units": total,
            "candidates": cs.get("n", 0), "best": cs.get("best"), "mean": cs.get("mean"),
            "distinct": cs.get("distinct"), "pairsim": pairsim.get(idx),
            "games_recorded": game_counts.get(g["gen_id"], 0),
            "stages": stages, "funnel_phase": funnel_phases.get(idx),
        })
    # Seed decklists: gen-0 candidates map to sorted(seed_decks)[:max(pop, elites)].
    seed_decklists = []
    with state._lock:
        gen0 = _rows(state.conn,
                     """SELECT c.name AS name, c.deck_file AS deck_file
                        FROM candidates c JOIN generations g ON g.gen_id=c.gen_id
                        WHERE g.run_id=? AND g.idx=0 ORDER BY c.cand_id""",
                     (e["run_id"],))
        if gen0:
            expected = sorted(seed_files)[:max(cfg.get("population", 0),
                                               cfg.get("elites", 0))]
            if len(gen0) == len(expected):
                for cand, path in zip(gen0, expected):
                    cards = _rows(state.conn,
                                  """SELECT card_name AS card, count, is_land FROM cards
                                     WHERE cand_id=(SELECT cand_id FROM candidates WHERE name=?
                                                    AND gen_id=(SELECT gen_id FROM generations
                                                                WHERE run_id=? AND idx=0))
                                     ORDER BY is_land DESC, count DESC, card_name""",
                                  (cand["name"], e["run_id"]))
                    seed_decklists.append({"name": cand["name"], "file": path,
                                           "cards": cards})
        # Pool decklists: one work unit per ref{i} carries the deck JSON.
    pool_decklists = []
    with state._lock:
        for i, path in enumerate(pool_files):
            ref = f"ref{i}"
            u = _rows(state.conn,
                      """SELECT deck_a_json, deck_b_json FROM work_units
                         WHERE epoch_id=? AND opp_name=? LIMIT 1""", (epoch_id, ref))
            entry = {"name": ref, "file": path, "cards": []}
            if u:
                for side in (u[0]["deck_a_json"], u[0]["deck_b_json"]):
                    deck = json.loads(side)
                    if deck.get("name") == ref:
                        entry["cards"] = [{"card": c, "count": n,
                                           "is_land": int(_is_basic_land(c))}
                                          for c, n in sorted(deck["cards"].items(),
                                                             key=lambda x: (-x[1], x[0]))]
                        break
            pool_decklists.append(entry)
    run_info = None
    if run:
        r0 = run[0]
        run_info = {"run_dir": r0["run_dir"], "engine_commit": r0["engine_commit"],
                    "started_at": r0["started_at"], "finished_at": r0["finished_at"],
                    "wall_sec": _span_sec(r0["started_at"], r0["finished_at"])}
    return {
        "epoch_id": e["epoch_id"], "run_id": e["run_id"], "name": e["name"],
        "status": e["status"], "current_generation": e["current_generation"],
        "max_generations": e["max_generations"], "created_at": e["created_at"],
        "started_at": e["started_at"], "finished_at": e["finished_at"],
        "paused": bool(e["paused"]),
        "config": cfg,
        "seed_decks": seed_files,
        "pool": pool_files,
        "run_info": run_info,
        "generations": generations,
        "deck_progress": deck_progress,
        "champions": [{"gen": next((g["idx"] for g in generations
                                    if g["gen_id"] == c["gen_id"]), -1),
                       "name": c["name"], "fitness": c["fitness"],
                       "cand_id": c["cand_id"]} for c in champs],
        "top_decks": top_decks,
        "top_decks_total": len(ranked),
        "top_decks_cutoff": top_decks[-1]["fitness"] if top_decks else None,
        "activity_hours": hours,
        "completion": {
            "games": sum(stats["games"] for stats in work.values()),
            "rate_per_h": activity_rate(sum(stats["games"] for stats in work.values()),
                                       hours, e["started_at"] or e["created_at"],
                                       e["finished_at"]),
        },
        "client_stats": [
            {"client_id": cid, **stats,
             "rate_per_h": activity_rate(stats["games"], hours,
                                        e["started_at"] or e["created_at"], e["finished_at"])}
            for cid, stats in sorted(work.items(), key=lambda item: (-item[1]["games"], item[0]))],
        "problem_units": problem,
        "seed_decklists": seed_decklists,
        "pool_decklists": pool_decklists,
        "gauntlet": gauntlet,
        "archive": {
            "grid_shape": cfg.get("archive_grid") or [10, 10],
            "x_bounds": bounds_list[0] if bounds_list else None,
            "y_bounds": bounds_list[1] if bounds_list and len(bounds_list) > 1 else None,
            "z_bounds": bounds_list[2] if bounds_list and len(bounds_list) > 2 else None,
            "cells": archive_rows,
            "size": len(archive_rows),
        },
    }


def _span_sec(started: str | None, finished: str | None) -> float | None:
    from datetime import datetime
    try:
        a = datetime.fromisoformat(started.replace("Z", "+00:00"))
        b = datetime.fromisoformat(finished.replace("Z", "+00:00"))
        return round((b - a).total_seconds(), 1)
    except (ValueError, TypeError, AttributeError):
        return None


_BASIC_LANDS = {"Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes"}


def _is_basic_land(card: str) -> bool:
    return card in _BASIC_LANDS


def favorites(state) -> dict:
    """Decks the panel user starred, with the summary fields the favorites
    view shows. Most recently touched first."""
    with state._lock:
        notes = _rows(state.conn,
            "SELECT cand_id, nickname, updated_at FROM candidate_notes"
            " WHERE favorite=1 ORDER BY updated_at DESC")
        if not notes:
            return {"favorites": []}
        ids = [n["cand_id"] for n in notes]
        marks = ",".join("?" * len(ids))
        cands = {r["cand_id"]: r for r in _rows(state.conn,
            "SELECT c.cand_id, c.name, c.fitness, c.wins, c.losses, c.draws,"
            " c.games, c.is_seed, c.run_id, g.idx AS gen, r.agent"
            " FROM candidates c JOIN generations g ON g.gen_id=c.gen_id"
            f" LEFT JOIN runs r ON r.run_id=c.run_id"
            f" WHERE c.cand_id IN ({marks})", ids)}
        out = []
        for n in notes:
            c = cands.get(n["cand_id"])
            if c is None:
                continue  # favorited candidate no longer present
            out.append({**c, "nickname": n["nickname"],
                        "updated_at": n["updated_at"]})
        return {"favorites": out}


def _candidate_row(r: dict) -> dict:
    return {
        "cand_id": r["cand_id"], "name": r["name"], "gen": r["gen"],
        "parent_a": r["parent_a"], "parent_b": r["parent_b"],
        "fitness": r["fitness"], "wins": r["wins"], "losses": r["losses"],
        "draws": r["draws"], "games": r["games"], "incomplete": r["incomplete"],
        "deck_hash": r["deck_hash"], "is_seed": r["is_seed"],
        "mutation_ops": json.loads(r["mutation_ops"] or "[]"),
        "is_gen_best": r["is_gen_best"], "is_champion": r.get("is_champion", 0),
    }


_CAND_SELECT = """SELECT c.cand_id, c.name, g.idx AS gen, c.parent_a, c.parent_b,
       c.fitness, c.wins, c.losses, c.draws, c.games, c.incomplete, c.deck_hash,
       c.is_seed, c.mutation_ops, c.is_gen_best,
       (SELECT COUNT(*) FROM champion_events ce WHERE ce.cand_id=c.cand_id) AS is_champion
FROM candidates c JOIN generations g ON g.gen_id=c.gen_id"""


def lineage(state, run_id: int) -> dict:
    """Every candidate of a run with parent links — the family-tree data —
    plus per-generation deck diversity."""
    with state._lock:
        epochs = _rows(state.conn, "SELECT epoch_id, name FROM epochs WHERE run_id=?",
                       (run_id,))
        if not epochs:
            raise C2Error(f"no run {run_id}", 404)
        rows = _rows(state.conn, f"{_CAND_SELECT} WHERE c.run_id=? ORDER BY g.idx, c.cand_id",
                     (run_id,))
        gens = _rows(state.conn,
                     "SELECT gen_id, idx FROM generations WHERE run_id=? ORDER BY idx",
                     (run_id,))
        pairsim = _gen_pairsim(state, [g["gen_id"] for g in gens])
    return {
        "run_id": run_id,
        "epoch_id": epochs[0]["epoch_id"],
        "name": epochs[0]["name"],
        "candidates": [_candidate_row(r) for r in rows],
        "generations": [{"idx": g["idx"], "pairsim": pairsim.get(g["idx"])}
                        for g in gens],
    }


def candidate(state, cand_id: int) -> dict:
    """One individual: decklist, full per-game record with a per-opponent
    breakdown and generation rank, ancestors and children."""
    with state._lock:
        rows = _rows(state.conn, f"{_CAND_SELECT} WHERE c.cand_id=?", (cand_id,))
        if not rows:
            raise C2Error(f"no such candidate {cand_id}", 404)
        me = rows[0]
        run_id = _rows(state.conn, "SELECT run_id FROM candidates WHERE cand_id=?",
                       (cand_id,))[0]["run_id"]
        er = _rows(state.conn, "SELECT epoch_id, config_json FROM epochs WHERE run_id=?", (run_id,))
        epoch_id = er[0]["epoch_id"] if er else None
        fitness_model = json.loads(er[0]["config_json"]).get("fitness_model") if er else None
        all_cands = {r["name"]: _candidate_row(r) for r in
                     _rows(state.conn, f"{_CAND_SELECT} WHERE c.run_id=?", (run_id,))}
        decklist = _rows(state.conn,
                         "SELECT card_name AS card, count, is_land FROM cards "
                         "WHERE cand_id=? ORDER BY is_land DESC, count DESC, card_name",
                         (cand_id,))
        games = _rows(state.conn,
                      """SELECT g.opp_name, g.seed, g.game_index, g.seat, g.outcome,
                                g.winner_bot, g.turns, g.actions, g.duration_ms,
                                g.completed, g.illegal_count, g.draw_reason,
                                g.exception, g.salvaged
                           FROM games g
                          WHERE g.cand_id=? ORDER BY g.game_index, g.opp_name""",
                      (cand_id,))
        # unit_game_id used to be a correlated subquery that full-scanned
        # work_units (~212k rows) once per game row. Fetch this candidate's
        # work units once and join in Python instead.
        wu_rows = _rows(state.conn,
                        """SELECT wu.opp_name, wu.seed, wu.game_id
                             FROM work_units wu
                             JOIN epochs e ON e.epoch_id = wu.epoch_id
                            WHERE e.run_id = ? AND wu.candidate = ?
                              AND wu.game_id IS NOT NULL""",
                        (run_id, me["name"]))
        wu_map = {(r["opp_name"], r["seed"]): r["game_id"] for r in wu_rows}
        matchup_rows = _rows(
            state.conn,
            """SELECT opp_name, status, reason, queued, mean, lower_bound, upper_bound
               FROM matchup_races WHERE epoch_id=? AND generation=? AND candidate=?""",
            (epoch_id, me["gen"], me["name"]))
        meta = _rows(state.conn,
                     "SELECT total_cards, lands, deck_file, est_cost_usd, cost_unpriced "
                     "FROM candidates WHERE cand_id=?",
                     (cand_id,))[0]
        cost, unpriced = meta["est_cost_usd"], meta["cost_unpriced"]
        if cost is None:
            # Decks made before cost tracking: price them from the same dump.
            est = state.deck_cost({r["card"]: r["count"] for r in decklist})
            if est is not None:
                cost, unpriced = est
        pool_json = _rows(state.conn,
                          "SELECT pool_json FROM epochs WHERE run_id=? LIMIT 1",
                          (run_id,))
    # Match-view links: which work unit (if any) played this game, and whether
    # its jsonl action stream was uploaded. Filesystem checks stay outside the
    # DB lock; a missing stream file simply means the row isn't watchable yet.
    for g in games:
        g["unit_game_id"] = wu_map.get((g["opp_name"], g["seed"]))
        g["has_stream"] = bool(g["unit_game_id"]) and \
            state.game_stream_file(g["unit_game_id"]) is not None
    # Ancestors: BFS up the parent links (visited guards against data errors).
    ancestors, queue_, seen = [], [me["name"]], {me["name"]}
    while queue_:
        nxt = []
        for name in queue_:
            c = all_cands.get(name)
            if not c:
                continue
            for p in (c["parent_b"], c["parent_a"]):  # older generation first
                if p and p in all_cands and p not in seen:
                    seen.add(p)
                    ancestors.append(all_cands[p])
                    nxt.append(p)
        queue_ = nxt
    ancestors.sort(key=lambda c: (c["gen"], c["cand_id"]))
    children = [c for c in all_cands.values()
                if c["parent_a"] == me["name"] or c["parent_b"] == me["name"]]
    children.sort(key=lambda c: (c["gen"], c["cand_id"]))
    # Per-opponent breakdown + rank within the generation.
    per_opp: dict[str, dict[str, int]] = {}
    for g in games:
        o = per_opp.setdefault(g["opp_name"],
                               {"opp": g["opp_name"], "wins": 0, "losses": 0,
                                "draws": 0, "games": 0})
        o["games"] += 1
        if g["outcome"] == "win":
            o["wins"] += 1
        elif g["outcome"] == "loss":
            o["losses"] += 1
        else:
            o["draws"] += 1
    for race in matchup_rows:
        o = per_opp.setdefault(race["opp_name"],
                               {"opp": race["opp_name"], "wins": 0, "losses": 0,
                                "draws": 0, "games": 0})
        o["race"] = {k: race[k] for k in
                     ("status", "reason", "queued", "mean", "lower_bound", "upper_bound")}
    mates = [c for c in all_cands.values() if c["gen"] == me["gen"]]
    prioritize_complete = fitness_model == "downside" or bool(matchup_rows)
    ranked = sorted((c for c in mates if c["fitness"] is not None),
                    key=lambda c: (bool(c["incomplete"]) if prioritize_complete else False,
                                   -c["fitness"], c["cand_id"]))
    gen_rank = next((i + 1 for i, c in enumerate(ranked)
                     if c["cand_id"] == cand_id), None)
    pool_names = {}
    if pool_json:
        try:
            paths = json.loads(pool_json[0]["pool_json"])
        except (ValueError, TypeError):
            paths = []
        pool_names = _ref_name_map(paths if isinstance(paths, list) else [])
    note_row = _rows(state.conn,
        "SELECT nickname, favorite FROM candidate_notes WHERE cand_id=?",
        (cand_id,))
    note = ({"nickname": note_row[0]["nickname"],
             "favorite": bool(note_row[0]["favorite"])}
            if note_row else {"nickname": None, "favorite": False})
    return {
        "candidate": {**_candidate_row(me), "run_id": run_id, "epoch_id": epoch_id,
                      "fitness_model": fitness_model,
                      "total_cards": meta["total_cards"], "lands": meta["lands"],
                      "deck_file": meta["deck_file"],
                      "est_cost_usd": cost, "cost_unpriced": unpriced},
        "note": note,
        "decklist": decklist,
        "games": games,
        "per_opp": sorted(per_opp.values(), key=lambda o: o["opp"]),
        "gen_rank": gen_rank,
        "gen_size": len(mates),
        "pool_names": pool_names,
        "ancestors": ancestors,
        "children": children,
    }

# --- live feed ----------------------------------------------------------------

def _parse_result_row(row_text: str) -> dict | None:
    """Parse a results.csv row (the 17-field format submit_result stores).

    The exception field may itself contain commas, so the row is split as
    15 fixed fields, a joined exception, and the trailing stream hash."""
    parts = (row_text or "").split(",")
    if len(parts) < 17:
        return None

    def _int(s):
        try:
            return int(s)
        except (ValueError, TypeError):
            return None

    return {
        "matchup": parts[0],
        "game_index": _int(parts[1]),
        "seat0": parts[2],
        "seat1": parts[3],
        "seed": _int(parts[4]),
        "winner_seat": _int(parts[5]) if parts[5] else None,
        "winner_bot": parts[6] or None,
        "turns": _int(parts[7]),
        "actions": _int(parts[8]),
        "duration_ms": _int(parts[9]),
        "seat0_life": _int(parts[10]),
        "seat1_life": _int(parts[11]),
        "completed": parts[12] == "true",
        "illegal_count": _int(parts[13]),
        "draw_reason": parts[14] or None,
        "exception": ",".join(parts[15:-1]) or None,
        "stream_hash": parts[-1] or None,
    }


def _ref_name_map(pool_paths: list[str]) -> dict[str, str]:
    """ref{i} -> the deck's real name: the Name= line of the i-th pool .dck
    (metadata block), falling back to the bare filename. The engine labels
    pool opponents ref{i} everywhere (work units, results rows, stream
    metadata), so every view resolves through this map."""
    out: dict[str, str] = {}
    for i, p in enumerate(pool_paths):
        name = None
        try:
            with open(p, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.startswith("Name="):
                        name = line[5:].strip()
                        break
                    if line.startswith("[Main]"):
                        break  # Name= only ever lives in the metadata block
        except OSError:
            pass
        if not name:
            base = Path(p).name
            name = base[: -len(".dck")] if base.endswith(".dck") else base
        out[f"ref{i}"] = name
    return out


def ref_names(state, epoch_id: int) -> dict:
    """ref{i} -> real deck name for one epoch's pool (replay/feed display)."""
    with state._lock:
        row = state.conn.execute(
            "SELECT pool_json FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
    try:
        paths = json.loads(row[0]) if row and row[0] else []
    except (ValueError, TypeError):
        paths = []
    return _ref_name_map(paths if isinstance(paths, list) else [])


def recent_feed(state, limit: int = 100) -> dict:
    """Live feed of recently completed games — epoch work units and user
    match games, newest first — plus active epoch, match and tournament progress.
    Panel overview visualizations read this."""
    limit = max(1, min(int(limit), 500))
    with state._lock:
        # INDEXED BY is load-bearing: sqlite 3.46's costing ignores the
        # partial index's ORDER BY elimination and prefers sorting ~200k
        # done rows (~2s), while 3.54 picks the index on its own (~1ms).
        # The hint is deterministic on both, and idx_wu_done_recent ships
        # in OPERATIONAL_SCHEMA, so it always exists when this runs.
        rows = _rows(state.conn,
            "SELECT 'epoch' AS source, game_id, epoch_id, NULL AS match_id, "
            "generation, candidate, opp_name, completed_at, assigned_at, "
            "row_text, metadata_json FROM work_units "
            "INDEXED BY idx_wu_done_recent "
            "WHERE state='done' AND row_text IS NOT NULL "
            "ORDER BY completed_at DESC LIMIT ?", (limit,))
        rows += _rows(state.conn,
            "SELECT 'match' AS source, game_id, NULL AS epoch_id, match_id, "
            "NULL AS generation, candidate, opp_name, completed_at, assigned_at, "
            "row_text, metadata_json FROM match_games "
            "WHERE state='done' AND row_text IS NOT NULL "
            "ORDER BY completed_at DESC LIMIT ?", (limit,))
        rows.sort(key=lambda r: r["completed_at"] or "", reverse=True)

        # Resolve ref{i} seat labels to the pool decks' real names once per
        # distinct epoch in the window (user-match games have no epoch).
        refmaps: dict[int, dict[str, str]] = {}
        for eid in {r["epoch_id"] for r in rows if r["epoch_id"] is not None}:
            prow = state.conn.execute(
                "SELECT pool_json FROM epochs WHERE epoch_id=?", (eid,)).fetchone()
            try:
                paths = json.loads(prow[0]) if prow and prow[0] else []
            except (ValueError, TypeError):
                paths = []
            refmaps[eid] = _ref_name_map(paths if isinstance(paths, list) else [])

        games = []
        for r in rows[:limit]:
            res = _parse_result_row(r["row_text"])
            if res is None:
                continue
            md = {}
            try:
                md = json.loads(r["metadata_json"] or "{}")
            except (ValueError, TypeError):
                pass
            # Candidate-centric outcome: which seat held the tracked deck?
            cand_seat = None
            if r["candidate"]:
                for seat, name in ((0, res["seat0"]), (1, res["seat1"])):
                    if name == r["candidate"]:
                        cand_seat = seat
                        break
            won = None
            if cand_seat is not None and res["winner_seat"] is not None:
                won = res["winner_seat"] == cand_seat
            rm = refmaps.get(r["epoch_id"]) or {}
            games.append({
                "source": r["source"], "game_id": r["game_id"],
                "epoch_id": r["epoch_id"], "match_id": r["match_id"],
                "generation": r["generation"],
                "candidate": r["candidate"], "opponent": r["opp_name"],
                "seat0_name": rm.get(res["seat0"], res["seat0"]),
                "seat1_name": rm.get(res["seat1"], res["seat1"]),
                "opponent_name": rm.get(r["opp_name"], r["opp_name"]) if r["opp_name"] else None,
                "completed_at": r["completed_at"], "assigned_at": r["assigned_at"],
                "client": md.get("client"), "engine_commit": md.get("engine_commit"),
                "wall_ms": md.get("wall_ms"),
                "candidate_won": won, **res,
            })

        progress = []
        for ep in _rows(state.conn, "SELECT epoch_id, name, current_generation, paused "
                                    "FROM epochs WHERE status='running'"):
            gen = ep["current_generation"]
            # fetchone() returns a tuple here: _rows() resets row_factory
            # to None, and this read must not depend on that side effect.
            row = state.conn.execute(
                "SELECT SUM(state='done'), SUM(state='assigned'),"
                " SUM(state='failed'), COUNT(*) FROM work_units"
                " WHERE epoch_id=? AND generation=?",
                (ep["epoch_id"], gen)).fetchone()
            progress.append({"epoch_id": ep["epoch_id"], "name": ep["name"],
                             "generation": gen, "paused": bool(ep["paused"]),
                             "done": row[0] or 0,
                             "assigned": row[1] or 0, "failed": row[2] or 0,
                             "total": row[3]})

        match_progress = _rows(state.conn, """
            SELECT m.match_id, m.kind, m.deck_a_name, m.deck_b_name, m.cancelled_at,
                   SUM(g.state='done') AS done, SUM(g.state='assigned') AS assigned,
                   SUM(g.state='failed') AS failed, COUNT(g.game_id) AS total
            FROM user_matches m JOIN match_games g ON g.match_id=m.match_id
            WHERE m.kind != 'tournament'
              AND EXISTS (SELECT 1 FROM match_games active
                          WHERE active.match_id=m.match_id
                            AND (active.state='assigned' OR
                                 (m.cancelled_at IS NULL AND active.state='pending')))
            GROUP BY m.match_id
            ORDER BY m.match_id DESC""")
        tournament_progress = _rows(state.conn, """
            SELECT t.tournament_id, t.epoch_id, t.size,
                   (t.size - 1) * t.games_per_match AS total,
                   COALESCE(SUM(g.state='done'), 0) AS done,
                   COALESCE(SUM(g.state='assigned'), 0) AS assigned,
                   COALESCE(SUM(g.state='failed'), 0) AS failed
            FROM tournaments t
            LEFT JOIN tournament_matches tm ON tm.tournament_id=t.tournament_id
            LEFT JOIN match_games g ON g.match_id=tm.match_id
            WHERE t.status='running'
            GROUP BY t.tournament_id ORDER BY t.tournament_id DESC""")
        return {"games": games, "progress": progress, "match_progress": match_progress,
                "tournament_progress": tournament_progress}


# --- overview chart series over longer windows than the 500-game feed ---
# Throughput and client stats are SQL-aggregated (index-only, exact for any
# window); the win-rate series needs per-game outcome parsing, so it covers
# the newest SERIES_WINRATE_CAP decided epoch games and says so when clipped.
SERIES_HOURS = (1, 6, 24, 168)
SERIES_BUCKET_SEC = {1: 60, 6: 300, 24: 1200, 168: 7200}
SERIES_WINRATE_CAP = 8000
SERIES_CACHE_TTL = 10.0       # short windows stay fresh…
SERIES_CACHE_TTL_LONG = 30.0  # …long windows are trend views, refresh slower


def feed_series(state, hours: int = 1) -> dict:
    """Aggregated fleet activity for the overview charts over a selectable
    window. Cached briefly per window so the panel's 5s refresh does not
    re-scan the done rows every time."""
    hours = int(hours)
    hours = min(SERIES_HOURS, key=lambda h: abs(h - hours))
    cache = getattr(state, "_series_cache", None)
    if cache is None:
        cache = state._series_cache = {}
    now = time.time()
    hit = cache.get(hours)
    if hit is not None and hit[0] > now:
        return hit[1]
    cutoff = (datetime.fromtimestamp(now - hours * 3600, timezone.utc)
              .strftime("%Y-%m-%dT%H:%M:%SZ"))
    bw = SERIES_BUCKET_SEC[hours]
    with state._lock:
        # --- throughput: SQL-side bucketing, zero-filled, epoch + match ---
        counts: dict[int, int] = {}
        for sql, args in (
            ("SELECT (CAST(strftime('%s', completed_at) AS INTEGER) / ?) * ? "
             "AS b, COUNT(*) FROM work_units INDEXED BY idx_wu_done_recent "
             "WHERE state='done' AND row_text IS NOT NULL AND completed_at >= ? "
             "GROUP BY b", (bw, bw, cutoff)),
            ("SELECT (CAST(strftime('%s', completed_at) AS INTEGER) / ?) * ? "
             "AS b, COUNT(*) FROM match_games WHERE state='done' "
             "AND row_text IS NOT NULL AND completed_at >= ? GROUP BY b",
             (bw, bw, cutoff)),
        ):
            for b, n in state.conn.execute(sql, args):
                counts[int(b)] = counts.get(int(b), 0) + int(n)
        start_b = (int(now - hours * 3600) // bw) * bw
        end_b = (int(now) // bw) * bw
        throughput = []
        b = start_b
        while b <= end_b:
            throughput.append({"t": b * 1000, "n": counts.get(b, 0)})
            b += bw
        n_total = sum(x["n"] for x in throughput)

        # --- clients + last completion ---
        # INDEXED BY is load-bearing (same reason as recent_feed): without
        # it the done+range scan full-scans ~200k rows (~230ms on the live
        # DB); idx_wu_done_client covers the query index-only.
        clients: dict[str, int] = {}
        for cid, n in state.conn.execute(
            "SELECT client_id, COUNT(*) FROM work_units "
            "INDEXED BY idx_wu_done_client "
            "WHERE state='done' AND row_text IS NOT NULL AND completed_at >= ? "
            "AND client_id IS NOT NULL GROUP BY client_id", (cutoff,)):
            clients[cid] = clients.get(cid, 0) + int(n)
        for cid, n in state.conn.execute(
            "SELECT client_id, COUNT(*) FROM match_games "
            "WHERE state='done' AND completed_at >= ? "
            "AND client_id IS NOT NULL GROUP BY client_id", (cutoff,)):
            clients[cid] = clients.get(cid, 0) + int(n)
        last = state.conn.execute(
            "SELECT MAX(completed_at) FROM work_units "
            "INDEXED BY idx_wu_done_client "
            "WHERE state='done' AND row_text IS NOT NULL AND completed_at >= ?",
            (cutoff,)).fetchone()[0]

        # --- win-rate / W-L-D: newest capped slice of decided epoch games ---
        rows = _rows(state.conn,
            "SELECT candidate, row_text FROM work_units "
            "INDEXED BY idx_wu_done_recent "
            "WHERE state='done' AND row_text IS NOT NULL AND completed_at >= ? "
            "ORDER BY completed_at DESC LIMIT ?",
            (cutoff, SERIES_WINRATE_CAP))
        # newest first: True win / False loss / None draw-or-undecided
        outcomes = []
        for r in rows:
            res = _parse_result_row(r["row_text"])
            if res is None:
                continue
            cand_seat = None
            if r["candidate"]:
                for seat, name in ((0, res["seat0"]), (1, res["seat1"])):
                    if name == r["candidate"]:
                        cand_seat = seat
                        break
            if cand_seat is None or res["winner_seat"] is None:
                outcomes.append(None)
            else:
                outcomes.append(res["winner_seat"] == cand_seat)
        decided = [o for o in reversed(outcomes) if o is not None]
        wins = sum(1 for o in decided if o)
        winrate = []
        if decided:
            step = max(1, len(decided) // 300)
            window: list[bool] = []
            for i, o in enumerate(decided):
                window.append(o)
                if len(window) > 10:
                    window.pop(0)
                if (i + 1) % step == 0 or i == len(decided) - 1:
                    winrate.append({"wr": round(100.0 * sum(window) / len(window), 1),
                                    "n": len(window)})
    payload = {
        "hours": hours, "bucket_sec": bw, "now_ms": int(now * 1000),
        "throughput": throughput,
        "stats": {"n": n_total,
                  "rate_per_h": round(n_total / hours, 1),
                  "clients": len(clients), "last": last},
        "clients_map": clients,
        "winrate": winrate,
        "wld": {"wins": wins, "losses": len(decided) - wins,
                "draws": len(outcomes) - len(decided)},
        "winrate_n": len(decided),
        "winrate_capped": len(rows) >= SERIES_WINRATE_CAP,
    }
    ttl = SERIES_CACHE_TTL if hours <= 6 else SERIES_CACHE_TTL_LONG
    cache[hours] = (now + ttl, payload)
    return payload


def pool_deck(state, epoch_id: int, ref: str) -> dict:
    """One pool deck's real name + mainboard — the game view's deck panel.

    `ref` is either the engine's ref{i} label (what stream metadata carries)
    or the deck's resolved name; both views resolve through _ref_name_map."""
    with state._lock:
        prow = state.conn.execute(
            "SELECT pool_json FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
    try:
        paths = json.loads(prow[0]) if prow and prow[0] else []
    except (ValueError, TypeError):
        paths = []
    if not isinstance(paths, list):
        paths = []
    names = _ref_name_map(paths)
    target, target_ref = None, None
    for i, p in enumerate(paths):
        r = f"ref{i}"
        if ref == r or ref == names.get(r):
            target, target_ref = p, r
            break
    if target is None:
        raise C2Error(f"unknown pool deck {ref!r} for epoch {epoch_id}", 404)
    name = names[target_ref]
    with state._lock:
        unit = state.conn.execute(
            "SELECT deck_a_json, deck_b_json FROM work_units "
            "WHERE epoch_id=? AND opp_name=? LIMIT 1", (epoch_id, target_ref)).fetchone()
    counts = None
    if unit:
        for side in unit:
            deck = json.loads(side)
            if deck.get("name") == target_ref:
                counts = deck.get("cards")
                break
    if counts is None:
        _, counts = deck_ga.read_dck(Path(target))
    meta = state.card_meta
    cards = [{"card": c, "count": n,
              "is_land": int(_is_basic_land(c) or "Land" in (meta.get(c) or {}).get("types", []))}
             for c, n in sorted(counts.items(), key=lambda x: (-x[1], x[0]))]
    return {"epoch_id": epoch_id, "ref": target_ref, "name": name,
            "file": str(target), "cards": cards}


def deck_analytics(state, epoch_id: int, cand_id: int) -> dict:
    """Composition analytics for one candidate's deck — mana curve, colour
    pips/identity, type mix, land analysis (recommended vs actual), spell
    budget — plus the deck's archive cell and colour-entropy axis value.

    Everything is derived from the cards table + the card metadata the mana
    solver already loads; nothing here mutates state."""
    with state._lock:
        crows = _rows(state.conn,
            "SELECT card_name, count, is_land FROM cards WHERE cand_id=?", (cand_id,))
        crow = state.conn.execute(
            "SELECT gen_id, fitness, run_id FROM candidates WHERE cand_id=?",
            (cand_id,)).fetchone()
        if crow is None:
            raise C2Error(f"unknown candidate {cand_id}", 404)
        am = state.conn.execute(
            "SELECT cell_x, cell_y, cell_z, behavior_z FROM archive_members "
            "WHERE epoch_id=? AND cand_id=?", (epoch_id, cand_id)).fetchone()
        mean_size = state.conn.execute(
            "SELECT AVG(t) FROM (SELECT SUM(count) AS t FROM cards "
            "WHERE cand_id IN (SELECT cand_id FROM candidates WHERE run_id=?) "
            "GROUP BY cand_id)", (crow[2],)).fetchone()[0]
    return _deck_composition(state, epoch_id, crows, cand_id, crow[1], am, mean_size)


def _deck_composition(state, epoch_id, crows, cand_id=None, fitness=None, am=None,
                      mean_size=None):
    with state._lock:
        erow = state.conn.execute(
            "SELECT config_json FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
    try:
        cfg = json.loads(erow[0]) if erow and erow[0] else {}
    except (ValueError, TypeError):
        cfg = {}
    k = float(cfg.get("size_penalty_k") or 0.0)
    target_size = int(cfg.get("size_penalty_target") or 70)

    card_meta = state.card_meta
    counts = {r["card_name"]: r["count"] for r in crows}
    total = sum(counts.values())
    lands = sum(r["count"] for r in crows if r["is_land"])
    spells_total = total - lands

    curve = {i: 0 for i in range(8)}  # 7 = 7+
    colors = {c: 0 for c in "WUBRG"}
    types: dict[str, int] = {}
    subtypes: dict[str, int] = {}
    spell_counts: dict[str, int] = {}
    for r in crows:
        name, count = r["card_name"], r["count"]
        meta = card_meta.get(name) or {}
        for t in meta.get("types") or []:
            types[t] = types.get(t, 0) + count
        for st in meta.get("subtypes") or []:
            subtypes[st] = subtypes.get(st, 0) + count
        if r["is_land"]:
            continue
        spell_counts[name] = spell_counts.get(name, 0) + count
        mv = meta.get("manaValue")
        curve[min(int(mv) if mv is not None else 0, 7)] += count
        pips = parse_mana_cost(meta.get("manaCost"))
        for c in "WUBRG":
            colors[c] += pips.get(c, 0) * count

    solver = ManaBaseSolver(lands=set())
    genome = SpellGenome(spell_counts)
    recommended = solver.land_count(genome, card_meta)
    # build_60's allocation formula, mirrored for display: the deck grows to
    # spells + target when that exceeds 60, lands scale with the projection.
    projected = spells_total + recommended
    scale = projected / 60.0 if projected > 60 else 1.0
    engine_lands = max(60 - spells_total, round(recommended * scale), 0)
    identity = sorted(solver.color_identity(genome, card_meta))

    return {
        "epoch_id": epoch_id, "cand_id": cand_id,
        "total": total, "spells": spells_total, "lands": lands,
        "curve": curve, "colors": colors, "identity": identity,
        "types": dict(sorted(types.items(), key=lambda x: -x[1])),
        "subtypes_top": [[st, n] for st, n in
                         sorted(subtypes.items(), key=lambda x: -x[1])[:8]],
        "recommended_lands": recommended, "engine_lands": engine_lands,
        "color_entropy": deck_ga.color_entropy(counts, card_meta),
        "archive_cell": ({"x": am[0], "y": am[1], "z": am[2], "entropy": am[3]}
                         if am else None),
        "size_penalty_k": k, "size_penalty_target": target_size,
        "size_penalty": round(k * max(0, total - target_size), 4) if k else 0.0,
        "epoch_mean_size": round(mean_size, 1) if mean_size else None,
        "fitness": fitness,
    }


def pool_deck_insights(state, epoch_id: int, ref: str) -> dict:
    """Pool-perspective results against all candidates in this epoch."""
    deck = pool_deck(state, epoch_id, ref)
    ref = deck["ref"]
    crows = [{"card_name": c["card"], "count": c["count"], "is_land": c["is_land"]}
             for c in deck["cards"]]
    composition = _deck_composition(state, epoch_id, crows)
    run_id = _epoch_run_id(state, epoch_id)
    with _read_snapshot(state) as conn:
        shared_run = conn.execute(
            "SELECT COUNT(*) FROM epochs WHERE run_id=?", (run_id,)).fetchone()[0] > 1
        scope = (""" AND EXISTS (SELECT 1 FROM work_units w
                     WHERE w.epoch_id=? AND w.generation=gen.idx AND w.candidate=c.name
                       AND w.opp_name=g.opp_name AND w.seed=g.seed)""" if shared_run else "")
        args = (run_id, ref, epoch_id) if shared_run else (run_id, ref)
        rows = _rows(conn, """
            SELECT c.cand_id, c.name, gen.idx AS generation, g.seat, g.outcome,
                   CASE WHEN COALESCE(g.turns, 0)<=10 THEN 0
                        WHEN g.turns<=20 THEN 1 WHEN g.turns<=30 THEN 2
                        WHEN g.turns<=40 THEN 3 ELSE 4 END AS turn_bucket,
                   COUNT(*) AS n, SUM(CASE WHEN g.illegal_count>0 THEN 1 ELSE 0 END) AS illegal,
                   SUM(CASE WHEN g.salvaged THEN 1 ELSE 0 END) AS salvaged
              FROM generations gen JOIN games g ON g.gen_id=gen.gen_id
              JOIN candidates c ON c.cand_id=g.cand_id
             WHERE gen.run_id=? AND g.opp_name=?
        """ + scope + """
             GROUP BY c.cand_id, gen.idx, g.seat, g.outcome, turn_bucket
        """, args)
        recent = _rows(conn, """
            SELECT c.name AS opp_name, c.cand_id, gen.idx AS generation,
                   g.seed, g.seat, g.outcome, g.turns, g.actions, g.duration_ms,
                   g.illegal_count, g.draw_reason, g.exception, g.salvaged
              FROM games g JOIN candidates c ON c.cand_id=g.cand_id
              JOIN generations gen ON gen.gen_id=g.gen_id
             WHERE g.run_id=? AND g.opp_name=?
        """ + scope + """
             ORDER BY g.game_id DESC LIMIT 100
        """, args)
        draw_reasons = _rows(conn, """
            SELECT COALESCE(NULLIF(g.draw_reason, ''), NULLIF(g.exception, ''), 'undecided') AS reason,
                   COUNT(*) AS n
              FROM generations gen JOIN games g ON g.gen_id=gen.gen_id
              JOIN candidates c ON c.cand_id=g.cand_id
             WHERE gen.run_id=? AND g.opp_name=? AND g.outcome='draw'
        """ + scope + """
             GROUP BY reason ORDER BY n DESC, reason LIMIT 10
        """, args)
        for game in recent:
            unit = conn.execute("""
                SELECT game_id FROM work_units
                 WHERE epoch_id=? AND generation=? AND candidate=? AND opp_name=?
                   AND state='done' AND seed=? LIMIT 1
            """, (epoch_id, game["generation"], game["opp_name"], ref, game["seed"])).fetchone()
            game["unit_game_id"] = unit[0] if unit else None

    summary = {"games": 0, "wins": 0, "losses": 0, "draws": 0, "unknown": 0,
               "seats": [{"wins": 0, "losses": 0}, {"wins": 0, "losses": 0}],
               "turns": [0] * 5, "illegal": 0, "salvaged": 0,
               "draw_reasons": draw_reasons, "shared_run": shared_run}
    by_candidate = {}
    inverse = {"win": "losses", "loss": "wins", "draw": "draws"}
    for row in rows:
        n = row["n"]
        outcome = inverse.get(row["outcome"], "unknown")
        summary["games"] += n
        summary[outcome] += n
        summary["illegal"] += row["illegal"]
        summary["salvaged"] += row["salvaged"]
        if outcome in ("wins", "losses"):
            summary["turns"][row["turn_bucket"]] += n
            if row["seat"] in (0, 1):
                summary["seats"][1 - row["seat"]][outcome] += n
        candidate = by_candidate.setdefault(row["cand_id"], {
            "cand_id": row["cand_id"], "name": row["name"], "generation": row["generation"],
            "games": 0, "wins": 0, "losses": 0, "draws": 0, "unknown": 0})
        candidate["games"] += n
        candidate[outcome] += n
    for game in recent:
        game["seat"] = 1 - game["seat"] if game["seat"] in (0, 1) else None
        game["outcome"] = {"win": "loss", "loss": "win"}.get(game["outcome"], game["outcome"])
        game["has_stream"] = bool(game["unit_game_id"]) and \
            state.game_stream_file(game["unit_game_id"]) is not None
    opponents = list(by_candidate.values())

    def opponent_key(o):
        decided = o["wins"] + o["losses"] + o["draws"]
        return (-(o["wins"] + 0.5 * o["draws"]) / decided if decided else 1,
                o["name"])

    opponents.sort(key=opponent_key)
    return {"deck": deck, "composition": composition, "summary": summary,
            "opponents": opponents[:10] + opponents[max(10, len(opponents) - 10):],
            "opponent_count": len(opponents), "games": recent}


def pool_deck_history(state, epoch_id: int, ref: str) -> dict:
    """Pool results from epoch games with the same file and deck snapshot."""
    deck = pool_deck(state, epoch_id, ref)
    target_path = str(Path(deck["file"]))
    target_cards = {c["card"]: c["count"] for c in deck["cards"] if c["count"] > 0}
    crows = [{"card_name": c["card"], "count": c["count"], "is_land": c["is_land"]}
             for c in deck["cards"]]
    composition = _deck_composition(state, epoch_id, crows)
    summary = {"games": 0, "wins": 0, "losses": 0, "draws": 0, "unknown": 0,
               "seats": [{"wins": 0, "losses": 0}, {"wins": 0, "losses": 0}],
               "turns": [0] * 5, "illegal": 0, "salvaged": None,
               "draw_reasons": [], "history_scope": True, "skipped_self": 0}
    by_opponent, by_epoch, reasons = {}, {}, {}
    recent = []
    snapshots = {}

    def snapshot(text):
        if text in snapshots:
            return snapshots[text]
        try:
            value = json.loads(text)
            if (not isinstance(value, dict) or not isinstance(value.get("cards"), dict)
                    or any(not isinstance(card, str) or type(count) is not int or count < 0
                           for card, count in value["cards"].items())):
                value = {}
        except (TypeError, ValueError):
            value = {}
        if len(snapshots) < 1024:
            snapshots[text] = value
        return value

    with _read_snapshot(state) as conn:
        epochs = _rows(conn, "SELECT epoch_id, run_id, name, pool_json FROM epochs ORDER BY epoch_id")
        for epoch in epochs:
            try:
                paths = json.loads(epoch["pool_json"])
            except (TypeError, ValueError):
                continue
            if not isinstance(paths, list):
                continue

            refs = {f"ref{i}" for i, path in enumerate(paths)
                    if isinstance(path, str) and str(Path(path)) == target_path}
            if not refs:
                continue

            candidate_ids = {row["name"]: row["cand_id"] for row in _rows(
                conn, "SELECT cand_id, name FROM candidates WHERE run_id=?", (epoch["run_id"],))}
            ref_names = _ref_name_map(paths)
            for pool_ref in sorted(refs):
                queries = (
                    """SELECT work_id, game_id, generation, opp_name,
                              deck_a_json, deck_b_json, row_text, completed_at, created_at
                       FROM work_units INDEXED BY idx_wu_matchup
                       WHERE epoch_id=? AND opp_name=? AND state='done' AND row_text IS NOT NULL""",
                    """SELECT work_id, game_id, generation, opp_name,
                              deck_a_json, deck_b_json, row_text, completed_at, created_at
                       FROM work_units INDEXED BY idx_wu_candidate_history
                       WHERE epoch_id=? AND candidate=? AND state='done' AND row_text IS NOT NULL""",
                )
                for query_index, sql in enumerate(queries):
                    for row in conn.execute(sql, (epoch["epoch_id"], pool_ref)):
                        (work_id, game_id, generation, opponent, da, db,
                         text, completed_at, created_at) = row
                        if query_index == 1 and opponent in refs:
                            continue

                        sides = [snapshot(da), snapshot(db)]
                        matched = [i for i, side in enumerate(sides)
                                   if side.get("name") in refs
                                   and {c: n for c, n in (side.get("cards") or {}).items() if n > 0}
                                   == target_cards]
                        if not matched:
                            continue

                        if len(matched) != 1:
                            summary["skipped_self"] += 1
                            continue

                        result = _parse_result_row(text)
                        if result is None:
                            continue
                        seat = matched[0]
                        pool_name = sides[seat].get("name")
                        opponent_name = sides[1 - seat].get("name")
                        if (result["seat0"], result["seat1"]) != (
                                sides[0].get("name"), sides[1].get("name")):
                            continue

                        winner = result["winner_bot"]
                        if not winner:
                            outcome = "draw"
                        elif pool_name == opponent_name:
                            winner_seat = result["winner_seat"]
                            outcome = ("win" if winner == pool_name and winner_seat == seat
                                       else "loss" if winner == pool_name
                                       and winner_seat == 1 - seat else "unknown")
                        else:
                            outcome = ("win" if winner == pool_name else "loss"
                                       if winner == opponent_name else "unknown")
                        plural = {"win": "wins", "loss": "losses",
                                  "draw": "draws", "unknown": "unknown"}[outcome]
                        summary["games"] += 1
                        summary[plural] += 1
                        summary["illegal"] += int(bool(result["illegal_count"]
                                                      and result["illegal_count"] > 0))
                        if outcome in ("win", "loss"):
                            summary["seats"][seat][plural] += 1
                            turns = result["turns"] or 0
                            summary["turns"][min(max((turns - 1) // 10, 0), 4)] += 1
                        if outcome == "draw":
                            reason = result["draw_reason"] or result["exception"] or "undecided"
                            reasons[reason] = reasons.get(reason, 0) + 1

                        ep = by_epoch.setdefault(epoch["epoch_id"], {
                            "epoch_id": epoch["epoch_id"], "name": epoch["name"],
                            "games": 0, "wins": 0, "losses": 0, "draws": 0, "unknown": 0})
                        ep["games"] += 1
                        ep[plural] += 1
                        cand_id = candidate_ids.get(opponent_name)
                        key = (epoch["epoch_id"], opponent_name, cand_id)
                        opp = by_opponent.setdefault(key, {
                            "cand_id": cand_id,
                            "name": (ref_names.get(opponent_name, opponent_name)
                                     if cand_id is None else opponent_name),
                            "pool_ref": opponent_name if cand_id is None
                            and opponent_name in ref_names else None,
                            "epoch_id": epoch["epoch_id"], "generation": generation,
                            "games": 0, "wins": 0, "losses": 0, "draws": 0, "unknown": 0})
                        opp["games"] += 1
                        opp[plural] += 1
                        game = {
                            "epoch_id": epoch["epoch_id"],
                            "opp_name": (ref_names.get(opponent_name, opponent_name)
                                         if cand_id is None else opponent_name),
                            "cand_id": cand_id, "generation": generation, "seed": result["seed"],
                            "seat": seat, "outcome": outcome, "turns": result["turns"],
                            "actions": result["actions"], "duration_ms": result["duration_ms"],
                            "illegal_count": result["illegal_count"],
                            "draw_reason": result["draw_reason"], "exception": result["exception"],
                            "salvaged": None, "unit_game_id": game_id}
                        item = (completed_at or created_at or "", work_id, game)
                        if len(recent) < 100:
                            heapq.heappush(recent, item)
                        elif item[:2] > recent[0][:2]:
                            heapq.heapreplace(recent, item)

    summary["draw_reasons"] = [{"reason": reason, "n": n} for reason, n in
                               sorted(reasons.items(), key=lambda item: (-item[1], item[0]))[:10]]
    summary["epoch_count"] = len(by_epoch)
    games = [item[2] for item in sorted(recent, reverse=True)]
    for game in games:
        game["has_stream"] = state.game_stream_file(game["unit_game_id"]) is not None

    def opponent_key(o):
        decided = o["wins"] + o["losses"] + o["draws"]
        return (-(o["wins"] + 0.5 * o["draws"]) / decided if decided else 1,
                o["name"] or "", o["epoch_id"])

    opponents = sorted(by_opponent.values(), key=opponent_key)
    return {"deck": deck, "composition": composition, "summary": summary,
            "epochs": sorted(by_epoch.values(), key=lambda e: e["epoch_id"], reverse=True),
            "opponents": opponents, "opponent_count": len(opponents), "games": games}


def nearest_decks(state, epoch_id: int, cand_id: int | None, k: int = 5,
                  ref: str | None = None) -> dict:
    """The k most similar decks in the epoch by mean card-embedding cosine
    (the .mtgvec corpus). Candidates are immutable, so results cache per
    (epoch, candidate) until restart; the cache is capped."""
    k = max(1, min(int(k), 20))
    cache = getattr(state, "_nearest_cache", None)
    if cache is None:
        cache = state._nearest_cache = {}
    pool = pool_deck(state, epoch_id, ref) if ref is not None else None
    key = (epoch_id, cand_id, pool["ref"] if pool else None, k)
    if key in cache:
        return cache[key]
    with state._lock:
        run_id = _epoch_run_id(state, epoch_id)
        target = ([c["card"] for c in pool["cards"]] if pool else
                  [r["card_name"] for r in _rows(state.conn,
                   "SELECT card_name FROM cards WHERE cand_id=?", (cand_id,))])
        others = _rows(state.conn,
            "SELECT c.cand_id, c.name, c.fitness, g.idx AS gen, cc.card_name "
            "FROM candidates c JOIN generations g ON g.gen_id=c.gen_id "
            "JOIN cards cc ON cc.cand_id=c.cand_id "
            "WHERE c.run_id=? AND c.cand_id<>? ORDER BY c.cand_id",
            (run_id, cand_id if cand_id is not None else -1))
    g = state.graph
    if not hasattr(g, "unit") or g.unit is None or not target:
        payload = {"decks": [], "total": 0,
                   "note": "no vector graph available for this server"}
        cache[key] = payload
        return payload

    def mean_vec(names):
        idxs = [g.stem_index.get(deck_ga.norm_name(n)) for n in names]
        idxs = [i for i in idxs if i is not None]
        if not idxs:
            return None
        v = g.unit[idxs].mean(axis=0)
        nrm = float(np.linalg.norm(v))
        return v / nrm if nrm else None

    va = mean_vec(target)
    if va is None:
        payload = {"decks": [], "total": 0,
                   "note": "this deck has no vectorised cards"}
        cache[key] = payload
        return payload
    by_cand: dict[int, dict] = {}
    for r in others:
        e = by_cand.setdefault(r["cand_id"], {
            "cand_id": r["cand_id"], "name": r["name"],
            "fitness": r["fitness"], "gen": r["gen"], "names": []})
        e["names"].append(r["card_name"])
    sims = []
    for e in by_cand.values():
        vb = mean_vec(e.pop("names"))
        if vb is None:
            continue
        sims.append({"cand_id": e["cand_id"], "name": e["name"],
                     "fitness": e["fitness"], "gen": e["gen"],
                     "sim": round(float(np.dot(va, vb)), 4)})
    sims.sort(key=lambda x: -x["sim"])
    payload = {"decks": sims[:k], "total": len(by_cand)}
    if len(cache) > 64:
        cache.clear()
    cache[key] = payload
    return payload


def card_types(state, names: list[str]) -> dict:
    """name -> {types, subtypes} for the names the replay panel asks about.

    Backed by the card database already loaded for the mana solver, so the
    battlefield zone split costs one local lookup per name. Unknown names
    (tokens, post-snapshot printings) are omitted — the panel files them
    under the catch-all zone. Duplicate-face names ("A // B") fall back to
    either face when the combined key is missing."""
    with state._lock:
        meta = state.card_meta
    out: dict[str, dict] = {}
    for n in names:
        m = meta.get(n)
        if m is None and "//" in n:
            for part in (p.strip() for p in n.split("//")):
                m = meta.get(part)
                if m is not None:
                    break
        if m is not None:
            out[n] = {"types": m.get("types") or [],
                      "subtypes": m.get("subtypes") or []}
    return out


# --- deck compare / card usage (epoch analytics) ----------------------------

def epoch_options(state) -> dict:
    """What the new-epoch form needs: selectable deck files and config defaults."""
    defaults = asdict(EpochConfig(seed_decks=[], pool=[]))
    del defaults["seed_decks"], defaults["pool"]
    deck_dir = state.deck_dir

    return {
        "deck_files": sorted(str(p) for p in deck_dir.rglob("*.dck")) if deck_dir else [],
        "defaults": defaults,
        "breed_strategies": sorted(deck_ga.BREED_STRATEGIES),
    }


def _epoch_run_id(state, epoch_id: int) -> int:
    with state._lock:
        row = state.conn.execute(
            "SELECT run_id FROM epochs WHERE epoch_id=?", (epoch_id,)).fetchone()
    if row is None:
        raise C2Error(f"no such epoch {epoch_id}", 404)
    return row[0]


def candidate_list(state, epoch_id: int) -> dict:
    """Every candidate of an epoch (ranked decks first by fitness, then
    unranked newest-first) — the compare view's pickers."""
    run_id = _epoch_run_id(state, epoch_id)
    with state._lock:
        rows = _rows(state.conn,
            "SELECT c.cand_id, c.name, c.fitness, g.idx AS gen FROM candidates c"
            " JOIN generations g ON g.gen_id=c.gen_id WHERE c.run_id=?"
            " ORDER BY (c.fitness IS NULL), c.fitness DESC, g.idx DESC", (run_id,))
    return {"candidates": rows}


def _deck_embedding_similarity(state, cards_a: dict, cards_b: dict):
    """Cosine between the two decks' mean card-embedding vectors (the .mtgvec
    corpus). None when the vector graph isn't available or a deck has no
    vectorised cards."""
    try:
        g = state.graph
        if not hasattr(g, "unit") or g.unit is None:
            return None

        def embed(cards):
            idxs = []
            for name in cards:
                i = g.stem_index.get(deck_ga.norm_name(name))
                if i is not None:
                    idxs.append(i)
            if not idxs:
                return None
            v = g.unit[idxs].mean(axis=0)
            nrm = float(np.linalg.norm(v))
            return v / nrm if nrm else None

        va, vb = embed(cards_a), embed(cards_b)
        if va is None or vb is None:
            return None
        return round(float(np.dot(va, vb)), 4)
    except Exception:
        return None


def compare(state, epoch_id: int, cand_a: int, cand_b: int) -> dict:
    """Side-by-side deck comparison of two candidates of one epoch: decklists,
    diff, list-overlap + embedding similarity, and the head-to-head record."""
    run_id = _epoch_run_id(state, epoch_id)
    with state._lock:
        def deck_of(cid: int):
            r = state.conn.execute(
                "SELECT c.cand_id, c.name, c.fitness, c.wins, c.losses, c.draws,"
                " c.games, g.idx AS gen FROM candidates c"
                " JOIN generations g ON g.gen_id=c.gen_id"
                " WHERE c.cand_id=? AND c.run_id=?", (cid, run_id)).fetchone()
            if r is None:
                return None
            cards = dict(state.conn.execute(
                "SELECT card_name, count FROM cards WHERE cand_id=?", (cid,)).fetchall())
            # Index access: _rows() leaves row_factory None on the shared
            # connection, so fetchone() may return a plain tuple.
            return {"cand_id": r[0], "name": r[1], "fitness": r[2],
                    "wins": r[3], "losses": r[4], "draws": r[5], "games": r[6],
                    "gen": r[7], "cards": cards}

        a, b = deck_of(cand_a), deck_of(cand_b)
        if a is None or b is None:
            raise C2Error("candidate not in this epoch", 404)
        # Head-to-head from the games table (outcome is candidate-relative).
        h2 = {"a": 0, "b": 0, "draw": 0, "games": 0}
        for cid, outcome, n in state.conn.execute(
                "SELECT cand_id, outcome, COUNT(*) FROM games"
                " WHERE run_id=? AND ((cand_id=? AND opp_name=?)"
                " OR (cand_id=? AND opp_name=?)) GROUP BY cand_id, outcome",
                (run_id, cand_a, a["name"], cand_b, b["name"])):
            h2["games"] += n
            if outcome == "draw":
                h2["draw"] += n
            elif (cid == cand_a) == (outcome == "win"):
                h2["a"] += n
            else:
                h2["b"] += n
        overlap = round(deck_similarity(a["cards"], b["cards"]), 4)
        emb = _deck_embedding_similarity(state, a["cards"], b["cards"])
    return {"a": a, "b": b,
            "only_a": {c: n for c, n in a["cards"].items() if c not in b["cards"]},
            "only_b": {c: n for c, n in b["cards"].items() if c not in a["cards"]},
            "count_diff": {c: [a["cards"][c], b["cards"][c]]
                           for c in a["cards"]
                           if c in b["cards"] and a["cards"][c] != b["cards"][c]},
            "overlap": overlap, "embedding_similarity": emb, "h2h": h2}


def card_usage(state, epoch_id: int) -> dict:
    """Card usage across the epoch's top decile, plus a per-generation trend
    for the five most-used cards (top quartile of each generation — a larger
    sample than the decile, so the trend isn't pure noise)."""
    run_id = _epoch_run_id(state, epoch_id)
    with state._lock:
        ranked = _rows(state.conn,
            "SELECT cand_id FROM candidates WHERE run_id=? AND fitness IS NOT NULL"
            " ORDER BY fitness DESC", (run_id,))
        k = max(1, round(len(ranked) * 0.10))
        top_ids = [r["cand_id"] for r in ranked[:k]]
        q = ",".join("?" * len(top_ids)) if top_ids else "NULL"
        usage = _rows(state.conn,
            f"SELECT card_name, COUNT(*) AS decks, SUM(count) AS copies FROM cards"
            f" WHERE cand_id IN ({q}) GROUP BY card_name"
            " ORDER BY decks DESC, copies DESC", top_ids)
        trend_cards = [u["card_name"] for u in usage[:5]]
        trend = {"cards": trend_cards, "gens": [], "usage": {c: [] for c in trend_cards}}
        for g in _rows(state.conn,
                       "SELECT gen_id, idx FROM generations WHERE run_id=? ORDER BY idx",
                       (run_id,)):
            gen_cands = _rows(state.conn,
                "SELECT cand_id FROM candidates WHERE gen_id=? AND fitness IS NOT NULL"
                " ORDER BY fitness DESC", (g["gen_id"],))
            gk = max(1, round(len(gen_cands) * 0.25))
            gids = [r["cand_id"] for r in gen_cands[:gk]]
            if not gids:
                continue
            gq = ",".join("?" * len(gids))
            got = {r["card_name"]: r["decks"] for r in _rows(state.conn,
                f"SELECT card_name, COUNT(*) AS decks FROM cards"
                f" WHERE cand_id IN ({gq}) GROUP BY card_name", gids)}
            trend["gens"].append(g["idx"])
            for c in trend_cards:
                trend["usage"][c].append(round(100.0 * got.get(c, 0) / len(gids), 1))
    return {"total_decks": k, "ranked": len(ranked),
            "usage": usage[:40], "trend": trend}
