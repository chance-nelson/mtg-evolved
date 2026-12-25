#!/usr/bin/env python3
"""One-off migration: cut an epoch's MESB archive over to the 3D color-entropy
axis (pacing x composition x color spread).

Run AFTER the 3D-aware code is deployed and the C2 has restarted — the restart
runs the schema migration that adds ``cell_z``/``behavior_z`` and rebuilds
``archive_members``' primary key. This script then, in one transaction:

  1. backfills ``behavior_z`` (color entropy, in bits) for every archive
     incumbent from the decklist stored in the ``cards`` table;
  2. re-bins the incumbents into 3D cells with the archive's real
     ``recalibrate``/``_place`` logic — highest F wins a collision — so the
     persisted archive is consistent immediately (no stale-cell window);
  3. writes the new 3D percentile boundaries into the meta table;
  4. flips the epoch config to the 3D grid, enables ``one_child_per_cell``,
     and widens ``lexicase_epsilon``.

The config flip is the last write, so a concurrent reader never observes a 3D
config paired with 2D bounds (which would crash ``locate_cell``).

Usage (inside the C2 container, or anywhere with the DB + card database):
    python3 cutover_3d.py --db /data/c2.db --epoch 15 \
        --card-db /app/card_database/atomic_cards.json [--dry-run] [--yes]
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_TOOLS))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import deck_ga  # noqa: E402
import deck_ga_db  # noqa: E402
from mana_solver import load_card_meta  # noqa: E402


def _load_incumbents(conn: sqlite3.Connection, epoch_id: int) -> list[dict]:
    """The epoch's archive incumbents, each with its decklist counts."""
    rows = conn.execute(
        "SELECT cell_x, cell_y, cell_z, cand_id, name, behavior_x, behavior_y, fitness_F "
        "FROM archive_members WHERE epoch_id=?", (epoch_id,)).fetchall()
    out = []
    for cell_x, cell_y, cell_z, cand_id, name, bx, by, f in rows:
        counts = {c: n for c, n in conn.execute(
            "SELECT card_name, count FROM cards WHERE cand_id=? AND count > 0",
            (cand_id,))}
        out.append({"cell": (cell_x, cell_y, cell_z or 0), "cand_id": cand_id,
                    "name": name, "F": f, "bx": bx, "by": by, "counts": counts})
    return out


def cutover_epoch_to_3d(conn: sqlite3.Connection, epoch_id: int,
                        card_meta: dict[str, dict], *,
                        grid: tuple[int, int, int] = (10, 10, 10),
                        epsilon: float = 0.10, one_per_cell: bool = True,
                        dry_run: bool = False) -> dict:
    """Cut ``epoch_id``'s archive over to the 3D color-entropy axis.

    ``card_meta`` is the card database (name -> {manaCost, ...}) used to score
    each incumbent's color entropy. Returns a summary dict; with ``dry_run``
    nothing is written. Raises SystemExit if the epoch has no incumbents.
    """
    grid = tuple(grid)
    if len(grid) != 3:
        raise ValueError("cutover_epoch_to_3d requires a 3-element grid")

    incumbents = _load_incumbents(conn, epoch_id)
    if not incumbents:
        raise SystemExit(f"epoch {epoch_id}: no archive incumbents to cut over")

    # 1. the new z descriptor: color entropy per incumbent.
    for inc in incumbents:
        inc["bz"] = deck_ga.color_entropy(inc["counts"], card_meta)

    # 2. rebuild the archive with the real recalibrate/_place logic so the
    #    incumbents land in correct 3D cells (highest F wins a collision).
    archive = deck_ga.MESBArchive(grid_shape=grid)
    for inc in incumbents:
        archive.cells[tuple(inc["cell"])] = {
            "name": inc["name"], "F": inc["F"],
            "coords": (inc["bx"], inc["by"], inc["bz"]),
            "meta": {"cand_id": inc["cand_id"]}}
    archive.recalibrate([inc["coords"] for inc in archive.incumbents()])

    # 3. flip the config (kept in memory until the write phase).
    row = conn.execute("SELECT config_json FROM epochs WHERE epoch_id=?",
                       (epoch_id,)).fetchone()
    cfg = json.loads(row[0])
    cfg["spec"] = {**(cfg.get("spec") or {}), "grid": list(grid)}
    cfg["archive_grid"] = list(grid)
    breed_params = dict(cfg.get("breed_params") or {})
    if one_per_cell:
        breed_params["one_child_per_cell"] = True
    cfg["breed_params"] = breed_params
    cfg["lexicase_epsilon"] = epsilon

    zs = [inc["bz"] for inc in incumbents]
    summary = {
        "epoch_id": epoch_id,
        "incumbents_in": len(incumbents),
        "incumbents_out": len(archive),
        "dropped_on_collision": len(incumbents) - len(archive),
        "z_min": min(zs), "z_max": max(zs),
        "grid": grid, "epsilon": epsilon, "dry_run": dry_run,
    }
    if dry_run:
        return summary

    # 4. persist in one transaction. The config flip is last so a concurrent
    #    reader never sees a 3D config with 2D bounds.
    now = deck_ga_db._now()
    conn.execute("DELETE FROM archive_members WHERE epoch_id=?", (epoch_id,))
    for cell, inc in archive.cells.items():
        coords = inc["coords"]
        conn.execute(
            """INSERT INTO archive_members(epoch_id, cell_x, cell_y, cell_z, cand_id,
                  name, behavior_x, behavior_y, behavior_z, fitness_F, updated_at)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (epoch_id, cell[0], cell[1], cell[2],
             (inc.get("meta") or {}).get("cand_id"), inc["name"],
             coords[0], coords[1], coords[2], inc["F"], now))
    for inc in incumbents:
        conn.execute("UPDATE candidates SET behavior_z=? WHERE cand_id=?",
                     (inc["bz"], inc["cand_id"]))
    conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES(?,?)",
                 (f"archive_bounds_{epoch_id}", json.dumps({"bounds": archive.bounds})))
    conn.execute("UPDATE epochs SET config_json=? WHERE epoch_id=?",
                 (json.dumps(cfg), epoch_id))
    conn.commit()
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--db", required=True, help="path to c2.db")
    ap.add_argument("--epoch", required=True, type=int, help="epoch_id to cut over")
    ap.add_argument("--card-db", required=True, help="path to atomic_cards.json")
    ap.add_argument("--grid", default="10,10,10", help="3D grid shape (default 10,10,10)")
    ap.add_argument("--epsilon", default=0.10, type=float, help="new lexicase_epsilon")
    ap.add_argument("--no-one-per-cell", action="store_true",
                    help="do not enable one_child_per_cell")
    ap.add_argument("--dry-run", action="store_true", help="report, do not write")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = ap.parse_args(argv)

    grid = tuple(int(g) for g in args.grid.split(","))
    conn = sqlite3.connect(args.db, timeout=30)
    try:
        ep = conn.execute("SELECT name, status, current_generation FROM epochs "
                          "WHERE epoch_id=?", (args.epoch,)).fetchone()
        if ep is None:
            print(f"epoch {args.epoch} not found", file=sys.stderr)
            return 2
        print(f"epoch {args.epoch} ({ep[0]!r}, status={ep[1]}, gen={ep[2]})")
        card_meta = load_card_meta(Path(args.card_db))
        summary = cutover_epoch_to_3d(
            conn, args.epoch, card_meta, grid=grid, epsilon=args.epsilon,
            one_per_cell=not args.no_one_per_cell, dry_run=args.dry_run)
        print(json.dumps(summary, indent=2, default=str))
        if args.dry_run:
            print("\n[dry-run] nothing written")
            return 0
        if not args.yes:
            ans = input("apply this cutover? [y/N] ").strip().lower()
            if ans != "y":
                conn.rollback()
                print("aborted (no changes committed)")
                return 1
        print("cutover applied")
        return 0
    finally:
        conn.close()


if __name__ == "__main__":
    raise SystemExit(main())
