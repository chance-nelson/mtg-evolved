#!/usr/bin/env python3
"""Cross-strategy comparison report for a C2 experiment database.

For every epoch: the per-generation fitness trajectory, population diversity
(distinct deck hashes + mean pairwise deck similarity), and the champion
track. Strategies in a comparison share seeds, pool and config, so generation
0 must produce identical results across runs — the script flags any drift.

Usage:
    python3 tools/analyze_comparison.py --db runs/c2-exp.db
"""
import argparse
import json
import sqlite3
from itertools import combinations


def deck_similarity(a: dict, b: dict) -> float:
    """Mirror of deck_ga.deck_similarity (inlined so this script stays
    dependency-free): shared card mass divided by the smaller deck total."""
    if not a or not b:
        return 0.0
    shared = sum(min(n, b.get(c, 0)) for c, n in a.items())
    return shared / min(sum(a.values()), sum(b.values()))


def load_gen(conn: sqlite3.Connection, gen_id: int) -> list[dict]:
    """All candidates of one generation with their decklists."""
    cands: dict[int, dict] = {}
    q = conn.execute(
        """SELECT cand_id, name, fitness, wins, losses, incomplete, deck_hash
           FROM candidates WHERE gen_id=?""", (gen_id,))
    for cand_id, name, fit, w, l, inc, dh in q:
        cands[cand_id] = {"name": name, "fit": fit, "w": w or 0, "l": l or 0,
                          "inc": inc, "hash": dh, "counts": {}}
    for cand_id, card, n in conn.execute(
            """SELECT cand_id, card_name, count FROM cards
               WHERE cand_id IN (SELECT cand_id FROM candidates WHERE gen_id=?)""",
            (gen_id,)):
        cands[cand_id]["counts"][card] = n
    return list(cands.values())


def mean_pairwise_similarity(cands: list[dict]) -> float:
    if len(cands) < 2:
        return 0.0
    vals = [deck_similarity(a["counts"], b["counts"])
            for a, b in combinations(cands, 2)]
    return sum(vals) / len(vals)


def report_epoch(conn: sqlite3.Connection, ep: sqlite3.Row) -> dict:
    cfg = json.loads(ep["config_json"])
    strategy = cfg.get("breed_strategy") or "elites-plus-crossover (default)"
    print(f"\n=== {ep['name']}  ({strategy})  epoch {ep['epoch_id']}, "
          f"status={ep['status']} ===")
    gens = conn.execute(
        """SELECT gen_id, idx FROM generations WHERE run_id=? ORDER BY idx""",
        (ep["run_id"],)).fetchall()
    seen_hashes: set[str] = set()
    rows = []
    for g in gens:
        cands = load_gen(conn, g["gen_id"])
        if not cands:
            continue
        fits = [c["fit"] for c in cands if c["fit"] is not None]
        best = max(fits) if fits else float("nan")
        mean = sum(fits) / len(fits) if fits else float("nan")
        w = sum(c["w"] for c in cands)
        l = sum(c["l"] for c in cands)
        inc = sum(c["inc"] for c in cands)
        hashes = {c["hash"] for c in cands}
        new = len(hashes - seen_hashes)
        seen_hashes |= hashes
        rows.append({"gen": g["idx"], "best": best, "mean": mean, "w": w, "l": l,
                     "inc": inc, "distinct": len(hashes), "n": len(cands),
                     "pairsim": mean_pairwise_similarity(cands), "new": new})
    print(f"{'gen':>3} | {'best':>5} | {'mean':>5} | {'W-L':>8} | "
          f"{'decks':>6} | {'pairsim':>7} | {'new':>3}")
    print("-" * 55)
    for r in rows:
        print(f"{r['gen']:>3} | {r['best']:>5.3f} | {r['mean']:>5.3f} | "
              f"{r['w']:>3}-{r['l']:<3}({r['inc']}) | {r['distinct']:>2}/{r['n']:<2} | "
              f"{r['pairsim']:>7.3f} | {r['new']:>3}")
    champs = conn.execute(
        """SELECT g.idx, c.name, ce.fitness FROM champion_events ce
           JOIN candidates c ON c.cand_id=ce.cand_id
           JOIN generations g ON g.gen_id=ce.gen_id
           WHERE ce.run_id=? ORDER BY g.idx""", (ep["run_id"],)).fetchall()
    if champs:
        track = ", ".join(f"gen{c[0]}:{c[1]}({c[2]:.3f})" for c in champs)
        print(f"champions: {track}")
    units = conn.execute(
        """SELECT state, COUNT(*) FROM work_units WHERE epoch_id=?
           GROUP BY state""", (ep["epoch_id"],)).fetchall()
    print("work units: " + ", ".join(f"{s} {n}" for s, n in units))
    gen0 = [(c["name"], round(c["fit"], 6) if c["fit"] is not None else None)
            for c in load_gen(conn, gens[0]["gen_id"])] if gens else []
    return {"name": ep["name"], "strategy": strategy, "rows": rows,
            "gen0": sorted(gen0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", required=True)
    args = ap.parse_args()
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    epochs = conn.execute(
        """SELECT e.epoch_id, e.name, e.status, e.run_id, e.config_json
           FROM epochs e ORDER BY e.epoch_id""").fetchall()
    results = [report_epoch(conn, ep) for ep in epochs]

    # Sanity: identical seeds/pool/config mean generation 0 must match exactly.
    gen0s = {r["name"]: r["gen0"] for r in results if r["gen0"]}
    if len(set(tuple(v) for v in gen0s.values())) > 1:
        print("\nWARNING: generation-0 results differ across epochs — "
              "the comparison is not apples-to-apples!")
    else:
        print("\nsanity: generation 0 identical across all epochs ✓")

    print(f"\n=== final-generation comparison ===")
    print(f"{'run':<14} | {'strategy':<22} | {'best':>5} | {'mean':>5} | "
          f"{'pairsim':>7} | {'decks':>5}")
    print("-" * 78)
    for r in sorted(results, key=lambda r: -(r["rows"][-1]["best"] if r["rows"] else -1)):
        if not r["rows"]:
            continue
        last = r["rows"][-1]
        print(f"{r['name']:<14} | {r['strategy']:<22} | {last['best']:>5.3f} | "
              f"{last['mean']:>5.3f} | {last['pairsim']:>7.3f} | "
              f"{last['distinct']:>2}/{last['n']:<2}")


if __name__ == "__main__":
    main()