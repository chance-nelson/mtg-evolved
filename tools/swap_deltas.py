#!/usr/bin/env python3
"""Which card changes help or hurt, per opponent? A read-only log of every
evaluated parent -> child pair in a tracking/C2 database.

For each child bred from a known parent, the card-count differences are the
"swap" and the per-opponent score differences are its effect. Each changed card
is credited with an equal share of the effect, then averaged with shrinkage
toward zero (`prior` pseudo-pairs), because a child's per-opponent scores rest
on few games and any single delta is mostly noise. The point is to see whether
the data predicts anything before any mutation operator is biased by it.

Run: python3 tools/swap_deltas.py <c2.db> [--run N] [--opponent NAME] [--top 15]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict

OVERALL = "*"


def _scores(raw: str | None) -> dict[str, float]:
    try:
        return {str(k): float(v) for k, v in json.loads(raw or "{}").items()}
    except (TypeError, ValueError):
        return {}


def swap_deltas(conn: sqlite3.Connection, run_id: int | None = None,
                prior: float = 20.0) -> dict[tuple[str, str, str], dict]:
    """{(card, "in"|"out", opponent-or-"*"): {"effect", "pairs"}}.

    "in" is a card the child added copies of, "out" one it dropped copies of;
    `effect` is the shrunk mean score change credited to that move."""
    where = "WHERE c.parent_a IS NOT NULL AND c.opp_scores_json IS NOT NULL"
    args: tuple = ()
    if run_id is not None:
        where += " AND c.run_id=?"
        args = (run_id,)
    pairs = conn.execute(
        f"""SELECT c.cand_id, p.cand_id, c.opp_scores_json, p.opp_scores_json
            FROM candidates c JOIN candidates p
              ON p.run_id=c.run_id AND p.name=c.parent_a
            {where} AND p.opp_scores_json IS NOT NULL""", args).fetchall()

    def deck(cand_id: int) -> dict[str, int]:
        return dict(conn.execute(
            "SELECT card_name, count FROM cards WHERE cand_id=? AND is_land=0",
            (cand_id,)).fetchall())

    total: dict[tuple, float] = defaultdict(float)
    count: dict[tuple, int] = defaultdict(int)
    for child_id, parent_id, c_raw, p_raw in pairs:
        child, parent = _scores(c_raw), _scores(p_raw)
        shared = sorted(set(child) & set(parent))
        if not shared:
            continue
        cd, pd = deck(child_id), deck(parent_id)
        moves = [(c, "in") for c in cd if cd[c] > pd.get(c, 0)]
        moves += [(c, "out") for c in pd if pd[c] > cd.get(c, 0)]
        if not moves:
            continue
        deltas = {m: child[m] - parent[m] for m in shared}
        deltas[OVERALL] = sum(deltas.values()) / len(shared)
        for card, side in moves:
            for m, d in deltas.items():
                total[(card, side, m)] += d / len(moves)
                count[(card, side, m)] += 1
    return {k: {"effect": total[k] / (count[k] + prior), "pairs": count[k]}
            for k in total}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("db")
    ap.add_argument("--run", type=int)
    ap.add_argument("--opponent", default=OVERALL, help="opponent name, default overall")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--prior", type=float, default=20.0)
    args = ap.parse_args()
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    rows = [(k, v) for k, v in swap_deltas(conn, args.run, args.prior).items()
            if k[2] == args.opponent]
    rows.sort(key=lambda kv: kv[1]["effect"])
    print(f"{len(rows)} (card, move) entries vs {args.opponent!r}")
    for (card, side, _), v in rows[-args.top:][::-1]:
        print(f"  best  {side:>3} {card:<34} {v['effect']:+.4f}  ({v['pairs']} pairs)")
    for (card, side, _), v in rows[:args.top]:
        print(f"  worst {side:>3} {card:<34} {v['effect']:+.4f}  ({v['pairs']} pairs)")


if __name__ == "__main__":
    main()
