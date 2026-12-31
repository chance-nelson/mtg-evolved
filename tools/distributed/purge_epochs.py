#!/usr/bin/env python3
"""Purge stopped epochs and all of their data from the C2 database.

One-off maintenance tool (first use: 2026-12-28 — epochs 5-8 and 10-14).
Removes, in FK-safe order, every row owned by the named epochs:

    deck_evals                                          (by ref/eval epoch)
    holdout_runs, tournament_matches, tournaments       (by epoch id)
    match_games, user_matches                           (series of the above)
    work_units, matchup_races, generation_funnel, archive_members,
    gauntlet_state                                      (by epoch_id)
    cards, candidate_notes, champion_events, games,
    candidates                                          (by run/cand id)
    generations, epochs, runs                           (by run/epoch id)
    spec_* meta keys naming a purged epoch              (by key)

Guards raise ValueError (the CLI turns them into SystemExit):
  * refuses to touch an epoch whose status is 'running';
  * refuses when a target epoch shares a run_id with a kept epoch;
  * writes a sqlite backup of the DB first (unless --no-backup);
  * --dry-run reports the row counts it would delete and writes nothing.

Filesystem artifacts (run directories, /data/artifacts/streams/e<id>-*) are
NOT touched — remove those explicitly after the DB purge.

Usage:
    python3 purge_epochs.py --db /data/c2.db \
        --epochs 5 6 7 8 10 11 12 13 14 [--dry-run] [--yes] [--no-backup]
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
import time
from pathlib import Path


def _target_runs(conn: sqlite3.Connection, epoch_ids: list[int]) -> list[int]:
    """run_ids for the target epochs; refuses running/shared-run cases."""
    q = ",".join("?" * len(epoch_ids))
    rows = conn.execute(
        f"SELECT epoch_id, run_id, name, status FROM epochs "
        f"WHERE epoch_id IN ({q})", epoch_ids).fetchall()
    found = {r[0] for r in rows}
    missing = sorted(set(epoch_ids) - found)
    if missing:
        raise ValueError(f"no such epochs: {missing}")
    running = [(r[0], r[2]) for r in rows if r[3] == "running"]
    if running:
        raise ValueError(f"refusing to purge running epochs: {running}")
    run_ids = [r[1] for r in rows]
    rq = ",".join("?" * len(run_ids))
    shared = conn.execute(
        f"SELECT epoch_id, run_id FROM epochs WHERE run_id IN ({rq}) "
        f"AND epoch_id NOT IN ({q})", run_ids + epoch_ids).fetchall()
    if shared:
        raise ValueError(f"run shared with a kept epoch: {shared}")
    return run_ids


def _doomed_meta_keys(conn: sqlite3.Connection, epoch_ids: set[int]) -> list[str]:
    """spec_* keys of the form spec_<kind>_<epoch>_<n> (the epoch number is
    parts[2]); anything else is left alone."""
    doomed = []
    for (k,) in conn.execute("SELECT key FROM meta WHERE key LIKE 'spec_%'"):
        parts = k.split("_")
        if len(parts) > 2 and parts[2].lstrip("-").isdigit():
            if int(parts[2]) in epoch_ids:
                doomed.append(k)
    return doomed


def purge(conn: sqlite3.Connection, epoch_ids: list[int], *,
          backup: str | None = None, dry_run: bool = False,
          log=print) -> dict[str, int]:
    """Delete the named epochs and everything they own. Raises ValueError on
    a guard violation. Callers sharing a live connection (the C2 server) must
    serialise around this call — the transaction control here assumes
    exclusive access to `conn`."""
    epoch_ids = list(dict.fromkeys(epoch_ids))  # dedupe, keep order
    epoch_set = set(epoch_ids)
    run_ids = _target_runs(conn, epoch_ids)
    run_set = set(run_ids)

    eq = ",".join("?" * len(epoch_ids))
    rq = ",".join("?" * len(run_ids))
    # Match-lane series belonging to this epoch's tournaments / holdout runs.
    # holdout_runs and tournament_matches reference match_id, so collect the
    # doomed match ids BEFORE those rows are deleted.
    doomed_match_ids = [r[0] for r in conn.execute(
        f"""SELECT match_id FROM holdout_runs WHERE epoch_id IN ({eq})
            UNION
            SELECT tm.match_id FROM tournament_matches tm
              JOIN tournaments t ON t.tournament_id = tm.tournament_id
            WHERE t.epoch_id IN ({eq}) AND tm.match_id IS NOT NULL""",
        epoch_ids * 2)]
    mq = ",".join("?" * len(doomed_match_ids)) if doomed_match_ids else "NULL"
    steps = [
        # feature rows that reference epochs (or their match-lane series)
        ("deck_evals",
         f"eval_epoch_id IN ({eq}) OR ref_epoch_id IN ({eq})", epoch_ids * 2),
        ("holdout_runs", f"epoch_id IN ({eq})", epoch_ids),
        ("holdout_schedules", f"epoch_id IN ({eq})", epoch_ids),
        ("tournament_matches",
         f"tournament_id IN (SELECT tournament_id FROM tournaments"
         f" WHERE epoch_id IN ({eq}))", epoch_ids),
        ("tournaments", f"epoch_id IN ({eq})", epoch_ids),
        ("match_games", f"match_id IN ({mq})", doomed_match_ids),
        ("user_matches", f"match_id IN ({mq})", doomed_match_ids),
        # epoch-owned rows first (FK -> epochs)
        ("work_units", f"epoch_id IN ({eq})", epoch_ids),
        ("matchup_races", f"epoch_id IN ({eq})", epoch_ids),
        ("generation_funnel", f"epoch_id IN ({eq})", epoch_ids),
        ("archive_members", f"epoch_id IN ({eq})", epoch_ids),
        ("gauntlet_state", f"epoch_id IN ({eq})", epoch_ids),
        # then run-owned rows, children before parents (FK -> candidates /
        # generations / runs). cards has no run_id — reach it through
        # candidates before those go away.
        ("cards",
         f"cand_id IN (SELECT cand_id FROM candidates WHERE run_id IN ({rq}))",
         run_ids),
        ("candidate_notes",
         f"cand_id IN (SELECT cand_id FROM candidates WHERE run_id IN ({rq}))",
         run_ids),
        ("champion_events", f"run_id IN ({rq})", run_ids),
        ("games", f"run_id IN ({rq})", run_ids),
        ("candidates", f"run_id IN ({rq})", run_ids),
        ("generations", f"run_id IN ({rq})", run_ids),
        # finally the epoch + run headers themselves
        ("epochs", f"epoch_id IN ({eq})", epoch_ids),
        ("runs", f"run_id IN ({rq})", run_ids),
    ]
    doomed_keys = _doomed_meta_keys(conn, epoch_set)

    has_matchup_races = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='matchup_races'").fetchone()
    if not has_matchup_races:
        steps = [step for step in steps if step[0] != "matchup_races"]
    has_holdout_schedules = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='holdout_schedules'").fetchone()
    if not has_holdout_schedules:
        steps = [step for step in steps if step[0] != "holdout_schedules"]
    counts: dict[str, int] = {}
    for table, where, args in steps:
        counts[table] = conn.execute(
            f"SELECT COUNT(*) FROM {table} WHERE {where}", args).fetchone()[0]
    counts["meta"] = len(doomed_keys)

    if dry_run:
        log("dry run — would delete: "
            + ", ".join(f"{t}={n}" for t, n in counts.items()))
        if doomed_keys:
            log(f"  meta keys: {sorted(doomed_keys)}")
        return counts

    if backup is not None:
        dest = sqlite3.connect(backup)
        try:
            conn.backup(dest)
        finally:
            dest.close()
        log(f"backup written: {backup}")

    # Manual transaction control; restore the caller's isolation level so a
    # live shared connection (the C2 server) keeps its normal behaviour.
    prev_iso = conn.isolation_level
    conn.isolation_level = None
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("BEGIN")
        try:
            for table, where, args in steps:
                conn.execute(f"DELETE FROM {table} WHERE {where}", args)
            if doomed_keys:
                conn.executemany("DELETE FROM meta WHERE key=?",
                                 [(k,) for k in doomed_keys])
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
    finally:
        conn.isolation_level = prev_iso
    log("purged epochs " + str(epoch_ids) + ": "
        + ", ".join(f"{t}={n}" for t, n in counts.items()))
    return counts


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=True, help="path to c2.db")
    ap.add_argument("--epochs", nargs="+", type=int, required=True,
                    help="epoch ids to purge")
    ap.add_argument("--dry-run", action="store_true",
                    help="report row counts, write nothing")
    ap.add_argument("--yes", action="store_true",
                    help="skip the confirmation prompt")
    ap.add_argument("--no-backup", action="store_true",
                    help="skip the sqlite backup (not recommended)")
    args = ap.parse_args(argv)

    db = Path(args.db)
    if not db.exists():
        raise SystemExit(f"no such db: {db}")
    if not args.dry_run and not args.yes:
        ans = input(f"Purge epochs {args.epochs} from {db}? [y/N] ")
        if ans.strip().lower() != "y":
            raise SystemExit("aborted")
    backup = None
    if not args.no_backup and not args.dry_run:
        backup = str(db.with_name(
            db.name + ".pre-purge-" + time.strftime("%Y%m%dT%H%M%S")))
    conn = sqlite3.connect(str(db))
    try:
        try:
            purge(conn, args.epochs, backup=backup, dry_run=args.dry_run)
        except ValueError as exc:
            raise SystemExit(str(exc))
    finally:
        conn.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())