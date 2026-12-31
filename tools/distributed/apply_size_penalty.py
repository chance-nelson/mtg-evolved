#!/usr/bin/env python3
"""One-off migration: apply the deck-size penalty to an epoch's stored fitness
and switch it on in the epoch config.

The size penalty (``EpochConfig.size_penalty_k``) damps oversized decks:
``F -= k * max(0, deck_size - target)``. New generations pick it up automatically
because it is applied inside ``fitness_from_rows_detailed`` — but candidates that
were already evaluated, and the archive incumbents holding cells, still carry
their *unpenalized* F. Without this migration those oversized incumbents keep
their cells (a freshly penalized candidate cannot beat an unpenalized F), so the
pressure never reaches the parent pool.

This script, in one transaction:

  1. recomputes each oversized candidate's raw F from the stored per-opponent
     scores (``opp_scores_json``) and subtracts the size penalty. Deriving F from
     ``opp_scores_json`` — which is written alongside ``fitness_F`` and is the
     more fundamental record — rather than from the stored ``fitness_F`` makes
     the migration **idempotent and retunable**: re-running with a different
     ``--k`` recomputes from the per-opponent scores instead of compounding;
  2. updates ``archive_members.fitness_F`` for those candidates (the
     selection-critical table); decks at or below the target are left untouched;
  3. writes ``size_penalty_k`` / ``size_penalty_target`` into the epoch config so
     future generations penalize too.

Run AFTER the size-penalty code is deployed and the C2 has restarted (the old
``EpochConfig`` would crash on the new config keys).

Usage (inside the C2 container, or anywhere with the DB):
    python3 apply_size_penalty.py --db /data/c2.db --epoch 15 \
        --k 0.015 --target 70 [--dry-run] [--yes]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np

_TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def _raw_F(opp_scores_json: str, lam: float) -> float:
    """Reproduce fitness_from_rows_detailed's F from a candidate's stored
    per-opponent scores: mean - lam * population-std (numpy's default ddof=0)."""
    vals = list(json.loads(opp_scores_json).values())
    if not vals:
        raise ValueError("empty opp_scores")
    arr = np.array(vals, dtype=float)
    return float(arr.mean() - lam * arr.std())


def apply_size_penalty(conn: sqlite3.Connection, epoch_id: int, *,
                       k: float, target: int,
                       dry_run: bool = False) -> dict:
    """Penalize ``epoch_id``'s stored fitness by deck size and enable the knob.

    ``k`` is the per-card penalty above ``target``; ``target`` is the deck size
    (cards, lands included) the penalty starts above. Returns a summary dict;
    with ``dry_run`` nothing is written. Raises SystemExit if the epoch is
    missing or has no penalizable candidates.
    """
    ep = conn.execute(
        "SELECT run_id, config_json FROM epochs WHERE epoch_id=?",
        (epoch_id,)).fetchone()
    if ep is None:
        raise SystemExit(f"epoch {epoch_id} not found")
    run_id, config_json = ep
    cfg = json.loads(config_json)
    if cfg.get("fitness_model") == "downside":
        raise SystemExit(
            "size-penalty migration does not support downside-scored epochs; "
            "it would also need to recompute champion rankings")
    lam = float(cfg.get("fitness_lambda", 0.35))

    # Deck size (total cards, lands included) per candidate, in one pass.
    sizes = dict(conn.execute(
        "SELECT cand_id, SUM(count) FROM cards GROUP BY cand_id").fetchall())

    # Candidates with everything needed to recompute and penalize their F.
    cands = conn.execute(
        "SELECT cand_id, name, fitness_F, opp_scores_json FROM candidates "
        "WHERE run_id=? AND fitness_F IS NOT NULL AND opp_scores_json IS NOT NULL",
        (run_id,)).fetchall()

    # Only decks strictly above the target change; at/below-target candidates
    # keep their existing fitness_F untouched (minimal footprint on a live DB).
    penalized: dict[int, float] = {}   # cand_id -> new penalized F
    n_skipped_noscore = 0
    for cand_id, name, stored_f, opp_json in cands:
        try:
            f_raw = _raw_F(opp_json, lam)
        except (ValueError, json.JSONDecodeError):
            n_skipped_noscore += 1
            continue
        size = int(sizes.get(cand_id, 0))
        if size > target:
            penalized[cand_id] = f_raw - k * (size - target)

    if not penalized:
        raise SystemExit(
            f"epoch {epoch_id}: no oversized candidates to penalize "
            f"(seen={len(cands)}, no-score={n_skipped_noscore})")

    # Archive rows to update (selection-critical), joined to the penalized set.
    arch = conn.execute(
        "SELECT cell_x, cell_y, cell_z, cand_id FROM archive_members "
        "WHERE epoch_id=? AND cand_id IS NOT NULL", (epoch_id,)).fetchall()
    arch_to_update = [(cx, cy, cz, cd) for cx, cy, cz, cd in arch
                      if cd in penalized]

    summary = {
        "epoch_id": epoch_id, "run_id": run_id,
        "k": k, "target": target, "fitness_lambda": lam,
        "candidates_seen": len(cands),
        "penalized": len(penalized),
        "candidates_updated": len(penalized),
        "archive_rows_updated": len(arch_to_update),
        "skipped_no_score": n_skipped_noscore,
        "dry_run": dry_run,
    }
    if dry_run:
        return summary

    # Persist in one transaction: the config write and the F rewrites land
    # together, so a concurrent reader never sees penalized incumbents paired
    # with an un-penalized config (or vice versa) for long.
    cfg["size_penalty_k"] = k
    cfg["size_penalty_target"] = target
    for cand_id, new_f in penalized.items():
        conn.execute("UPDATE candidates SET fitness_F=? WHERE cand_id=?",
                     (new_f, cand_id))
    for cx, cy, cz, cd in arch_to_update:
        conn.execute(
            "UPDATE archive_members SET fitness_F=? "
            "WHERE epoch_id=? AND cell_x=? AND cell_y=? AND cell_z=?",
            (penalized[cd], epoch_id, cx, cy, cz))
    conn.execute("UPDATE epochs SET config_json=? WHERE epoch_id=?",
                 (json.dumps(cfg), epoch_id))
    conn.commit()
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=True, help="path to c2.db")
    ap.add_argument("--epoch", required=True, type=int, help="epoch_id to penalize")
    ap.add_argument("--k", default=0.015, type=float,
                    help="penalty per card above the target (default 0.015)")
    ap.add_argument("--target", default=70, type=int,
                    help="deck size the penalty starts above (default 70)")
    ap.add_argument("--dry-run", action="store_true", help="report, do not write")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args(argv)

    conn = sqlite3.connect(args.db, timeout=30)
    try:
        ep = conn.execute("SELECT name, status, current_generation FROM epochs "
                          "WHERE epoch_id=?", (args.epoch,)).fetchone()
        if ep is None:
            print(f"epoch {args.epoch} not found", file=sys.stderr)
            return 2
        print(f"epoch {args.epoch} ({ep[0]!r}, status={ep[1]}, gen={ep[2]})")
        summary = apply_size_penalty(
            conn, args.epoch, k=args.k, target=args.target, dry_run=args.dry_run)
        print(json.dumps(summary, indent=2, default=str))
        if args.dry_run:
            print("\n[dry-run] nothing written")
            return 0
        if not args.yes:
            ans = input("apply this size penalty? [y/N] ").strip().lower()
            if ans != "y":
                conn.rollback()
                print("aborted (no changes committed)")
                return 1
        print("size penalty applied")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
