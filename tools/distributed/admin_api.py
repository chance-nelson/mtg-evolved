#!/usr/bin/env python3
"""Read-only queries behind the C2 admin panel.

Every function takes a live `C2State` and returns plain JSON-serialisable
data. Reads run under the state lock so a snapshot is never torn by the tick
thread mid-query. The panel itself is `admin.html`, served by `c2_server`.
"""
from __future__ import annotations

import json
import sqlite3
import time

from c2_core import C2Error


def _rows(conn: sqlite3.Connection, sql: str, args=()) -> list[dict]:
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, args)]
    finally:
        conn.row_factory = None


def _units_by_epoch(state) -> dict[int, dict[str, int]]:
    out: dict[int, dict[str, int]] = {}
    for r in _rows(state.conn, "SELECT epoch_id, state, COUNT(*) AS n "
                              "FROM work_units GROUP BY epoch_id, state"):
        out.setdefault(r["epoch_id"], {})[r["state"]] = r["n"]
    return out


def overview(state) -> dict:
    """Epochs with progress, registered clients, and the global queue."""
    with state._lock:
        epochs = _rows(state.conn,
                       "SELECT epoch_id, run_id, name, status, current_generation, "
                       "max_generations, config_json, created_at, started_at, finished_at "
                       "FROM epochs ORDER BY epoch_id")
        clients = _rows(state.conn,
                        "SELECT client_id, capacity, engine_commit, first_seen, "
                        "last_heartbeat FROM clients ORDER BY client_id")
        units = _units_by_epoch(state)
        gens_built = {r["run_id"]: r["n"] for r in _rows(
            state.conn, "SELECT run_id, COUNT(*) AS n FROM generations GROUP BY run_id")}
    now = time.time()
    out_epochs = []
    for e in epochs:
        cfg = json.loads(e.pop("config_json"))
        u = units.get(e["epoch_id"], {})
        total = sum(u.values())
        done = u.get("done", 0)
        out_epochs.append({
            **e,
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
        "clients": [{**c, "age_sec": round(_iso_age(c["last_heartbeat"]), 1)}
                    for c in clients],
    }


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


def epoch_detail(state, epoch_id: int) -> dict:
    """One epoch: config, per-generation progress + fitness, champion track."""
    with state._lock:
        row = _rows(state.conn,
                    "SELECT epoch_id, run_id, name, status, current_generation, "
                    "max_generations, config_json, seed_decks_json, pool_json, "
                    "created_at, started_at, finished_at FROM epochs WHERE epoch_id=?",
                    (epoch_id,))
        if not row:
            raise C2Error(f"no such epoch {epoch_id}", 404)
        e = row[0]
        run = _rows(state.conn,
                    "SELECT run_dir, agent, seed, population, games_per_matchup, status "
                    "FROM runs WHERE run_id=?", (e["run_id"],))
        gens = _rows(state.conn,
                     "SELECT gen_id, idx FROM generations WHERE run_id=? ORDER BY idx",
                     (e["run_id"],))
        gen_ids = [g["gen_id"] for g in gens]
        unit_counts: dict[tuple[int, str], int] = {}
        # work_units.generation holds the generation INDEX (not gen_id).
        for r in _rows(state.conn,
                       "SELECT generation, state, COUNT(*) AS n FROM work_units "
                       "WHERE epoch_id=? GROUP BY generation, state", (epoch_id,)):
            unit_counts[(r["generation"], r["state"])] = r["n"]
        if gen_ids:
            cand_stats = {r["gen_id"]: r for r in _rows(
                state.conn,
                f"SELECT gen_id, COUNT(*) AS n, MAX(fitness) AS best, AVG(fitness) AS mean "
                f"FROM candidates WHERE gen_id IN ({','.join('?' * len(gen_ids))}) "
                f"GROUP BY gen_id", gen_ids)}
            game_counts = {r["gen_id"]: r["n"] for r in _rows(
                state.conn,
                f"SELECT gen_id, COUNT(*) AS n FROM games "
                f"WHERE gen_id IN ({','.join('?' * len(gen_ids))}) GROUP BY gen_id", gen_ids)}
        else:
            cand_stats, game_counts = {}, {}
        champs = _rows(state.conn,
                       "SELECT ce.gen_id, c.name, ce.fitness FROM champion_events ce "
                       "JOIN candidates c ON c.cand_id=ce.cand_id "
                       "WHERE ce.run_id=? ORDER BY ce.gen_id", (e["run_id"],))
    cfg = json.loads(e.pop("config_json"))
    seed_decks = json.loads(e.pop("seed_decks_json"))
    pool = json.loads(e.pop("pool_json"))
    generations = []
    for g in gens:
        idx = g["idx"]
        u = {k: unit_counts.get((idx, k), 0)
             for k in ("pending", "assigned", "done", "failed")}
        total = sum(u.values())
        cs = cand_stats.get(g["gen_id"], {})
        generations.append({
            "idx": idx, "gen_id": g["gen_id"], "units": u, "total_units": total,
            "candidates": cs.get("n", 0), "best": cs.get("best"), "mean": cs.get("mean"),
            "games_recorded": game_counts.get(g["gen_id"], 0),
        })
    return {
        **e,
        "run_dir": run[0]["run_dir"] if run else None,
        "config": cfg,
        "seed_decks": seed_decks,
        "pool": pool,
        "generations": generations,
        "champions": [{"gen": next((g["idx"] for g in generations
                                    if g["gen_id"] == c["gen_id"]), -1),
                       "name": c["name"], "fitness": c["fitness"]} for c in champs],
    }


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
    """Every candidate of a run with parent links — the family-tree data."""
    with state._lock:
        epochs = _rows(state.conn, "SELECT epoch_id, name FROM epochs WHERE run_id=?",
                       (run_id,))
        if not epochs:
            raise C2Error(f"no run {run_id}", 404)
        rows = _rows(state.conn, f"{_CAND_SELECT} WHERE c.run_id=? ORDER BY g.idx, c.cand_id",
                     (run_id,))
    return {
        "run_id": run_id,
        "epoch_id": epochs[0]["epoch_id"],
        "name": epochs[0]["name"],
        "candidates": [_candidate_row(r) for r in rows],
    }


def candidate(state, cand_id: int) -> dict:
    """One individual: decklist, per-game record, ancestors and children."""
    with state._lock:
        rows = _rows(state.conn, f"{_CAND_SELECT} WHERE c.cand_id=?", (cand_id,))
        if not rows:
            raise C2Error(f"no such candidate {cand_id}", 404)
        me = rows[0]
        run_id = _rows(state.conn, "SELECT run_id FROM candidates WHERE cand_id=?",
                       (cand_id,))[0]["run_id"]
        all_cands = {r["name"]: _candidate_row(r) for r in
                     _rows(state.conn, f"{_CAND_SELECT} WHERE c.run_id=?", (run_id,))}
        decklist = _rows(state.conn,
                         "SELECT card_name AS card, count, is_land FROM cards "
                         "WHERE cand_id=? ORDER BY is_land DESC, count DESC, card_name",
                         (cand_id,))
        games = _rows(state.conn,
                      "SELECT opp_name, seed, game_index, seat, outcome, turns, "
                      "duration_ms, completed, draw_reason FROM games "
                      "WHERE cand_id=? ORDER BY game_index, opp_name", (cand_id,))
        meta = _rows(state.conn,
                     "SELECT total_cards, lands, deck_file FROM candidates WHERE cand_id=?",
                     (cand_id,))[0]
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
    return {
        "candidate": {**_candidate_row(me), "run_id": run_id,
                      "total_cards": meta["total_cards"], "lands": meta["lands"],
                      "deck_file": meta["deck_file"]},
        "decklist": decklist,
        "games": games,
        "ancestors": ancestors,
        "children": children,
    }