#!/usr/bin/env python3
"""Hermetic test for the 3D color-entropy cutover migration (cutover_3d).

Builds a real-schema C2State DB, seeds a 2D epoch whose three incumbents carry
mono-color / balanced-two-color / balanced-five-color decklists, runs the
migration, and checks that behavior_z, the 3D re-bin, the stored bounds, and
the config all land correctly. Also verifies a dry run writes nothing, a second
run is a safe no-op, and the migrated archive loads back as a 3D MESB archive
through the C2's own _load_archive.

Run: python3 -m unittest discover -s tools -p "test_*.py" -t tools
"""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

# Importable from any cwd (e.g. `unittest discover` from the repo root).
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cutover_3d
from c2_core import C2State, EpochConfig

# A synthetic card database: one pure-colored card per colour + a land. The
# migration scores entropy from manaCost, so this is all it needs.
CARD_META = {
    "Wcard": {"manaCost": "{W}", "manaValue": 1.0},
    "Ucard": {"manaCost": "{U}", "manaValue": 1.0},
    "Bcard": {"manaCost": "{B}", "manaValue": 1.0},
    "Rcard": {"manaCost": "{R}", "manaValue": 1.0},
    "Gcard": {"manaCost": "{G}", "manaValue": 1.0},
    "Mountain": {"manaCost": None, "manaValue": 0.0},
}
LANDS = {"Mountain"}


class Cutover3dTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cutover3d-"))
        self.state = C2State(self.tmp / "c2.db", self.tmp / "data")
        self.conn = self.state.conn
        # The fixture seeds candidates/epochs without a full runs/generations
        # parent chain; the migration only mutates existing rows, so foreign
        # keys are not what is under test here.
        self.conn.execute("PRAGMA foreign_keys=OFF")
        self._seed_epoch()

    def tearDown(self):
        self.conn.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _seed_epoch(self):
        cfg = {
            "name": "test-3d", "seed_decks": [], "pool": [],
            "archive_grid": [10, 10], "spec": {},
            "breed_params": {}, "lexicase_epsilon": 0.04,
            "breed_strategy": "mesb-lexicase",
        }
        self.conn.execute(
            "INSERT INTO epochs(run_id, name, config_json, seed_decks_json, pool_json, "
            "status, current_generation, max_generations, created_at) "
            "VALUES(1, 'test-3d', ?, '[]', '[]', 'running', 3, 200, '2026-01-01T00:00:00')",
            (json.dumps(cfg),))
        self.epoch_id = self.conn.execute(
            "SELECT last_insert_rowid()").fetchone()[0]

        # name -> (decklist, behavior_x, behavior_y, fitness_F). Entropy rises
        # mono (0.0) -> two-color (1.0) -> five-color (log2 5), so the z axis
        # separates them; pacing/composition also vary to avoid a degenerate bin.
        decks = {
            "mono": ({"Gcard": 20, "Mountain": 40}, 0.1, 0.2, 0.2),
            "two": ({"Wcard": 10, "Ucard": 10, "Mountain": 40}, 0.5, 0.5, 0.5),
            "five": ({"Wcard": 4, "Ucard": 4, "Bcard": 4, "Rcard": 4,
                      "Gcard": 4, "Mountain": 40}, 0.9, 0.8, 0.8),
        }
        for i, (name, (deck, bx, by, f)) in enumerate(decks.items()):
            self.conn.execute(
                "INSERT INTO candidates(run_id, gen_id, name, deck_file, deck_hash) "
                "VALUES(1, 1, ?, 'x.dck', 'h')", (name,))
            cand_id = self.conn.execute(
                "SELECT last_insert_rowid()").fetchone()[0]
            for card, n in deck.items():
                self.conn.execute(
                    "INSERT INTO cards(cand_id, card_name, count, is_land) "
                    "VALUES(?,?,?,?)", (cand_id, card, n, int(card in LANDS)))
            self.conn.execute(
                "INSERT INTO archive_members(epoch_id, cell_x, cell_y, cand_id, name, "
                "behavior_x, behavior_y, fitness_F, updated_at) "
                "VALUES(?,?,?,?,?,?,?,?, '2026-01-01T00:00:00')",
                (self.epoch_id, i, 0, cand_id, name, bx, by, f))
        # Legacy 2D bounds, so the pre-cutover state looks like a real 2D epoch.
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES(?,?)",
            (f"archive_bounds_{self.epoch_id}",
             json.dumps({"x": [float(i) for i in range(11)],
                         "y": [float(i) for i in range(11)]})))
        self.conn.commit()

    def _bz(self, name):
        return self.conn.execute(
            "SELECT behavior_z FROM archive_members WHERE epoch_id=? AND name=?",
            (self.epoch_id, name)).fetchone()[0]

    def test_cutover_backfills_entropy_rebins_and_flips_config(self):
        summary = cutover_3d.cutover_epoch_to_3d(
            self.conn, self.epoch_id, CARD_META, epsilon=0.10)
        self.assertEqual(summary["incumbents_in"], 3)
        self.assertEqual(summary["incumbents_out"], 3)
        self.assertEqual(summary["dropped_on_collision"], 0)

        # behavior_z backfilled from each decklist's mana-pip distribution.
        self.assertAlmostEqual(self._bz("mono"), 0.0, places=6)
        self.assertAlmostEqual(self._bz("two"), 1.0, places=6)
        self.assertAlmostEqual(self._bz("five"), math.log2(5), places=6)

        # candidates.behavior_z is backfilled too.
        for name in ("mono", "two", "five"):
            bz = self.conn.execute(
                "SELECT behavior_z FROM candidates WHERE name=?",
                (name,)).fetchone()[0]
            self.assertIsNotNone(bz)

        # archive_members re-keyed into 3D: distinct, in-range cells.
        rows = self.conn.execute(
            "SELECT cell_x, cell_y, cell_z FROM archive_members WHERE epoch_id=?",
            (self.epoch_id,)).fetchall()
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({(r[0], r[1], r[2]) for r in rows}), 3)
        for cx, cy, cz in rows:
            self.assertTrue(0 <= cx < 10 and 0 <= cy < 10 and 0 <= cz < 10)

        # bounds are now 3D (three 11-edge lists) in the new format.
        b = json.loads(self.conn.execute(
            "SELECT value FROM meta WHERE key=?",
            (f"archive_bounds_{self.epoch_id}",)).fetchone()[0])
        self.assertIn("bounds", b)
        self.assertEqual(len(b["bounds"]), 3)
        for edges in b["bounds"]:
            self.assertEqual(len(edges), 11)

        # config flipped to 3D + the new breed/epsilon settings.
        cfg = json.loads(self.conn.execute(
            "SELECT config_json FROM epochs WHERE epoch_id=?",
            (self.epoch_id,)).fetchone()[0])
        self.assertEqual(cfg["archive_grid"], [10, 10, 10])
        self.assertEqual(cfg["spec"]["grid"], [10, 10, 10])
        self.assertTrue(cfg["breed_params"]["one_child_per_cell"])
        self.assertEqual(cfg["lexicase_epsilon"], 0.10)

    def test_dry_run_writes_nothing(self):
        before = self.conn.execute(
            "SELECT config_json FROM epochs WHERE epoch_id=?",
            (self.epoch_id,)).fetchone()[0]
        summary = cutover_3d.cutover_epoch_to_3d(
            self.conn, self.epoch_id, CARD_META, dry_run=True)
        self.assertTrue(summary["dry_run"])
        after = self.conn.execute(
            "SELECT config_json FROM epochs WHERE epoch_id=?",
            (self.epoch_id,)).fetchone()[0]
        self.assertEqual(before, after)
        bz = self.conn.execute(
            "SELECT behavior_z FROM archive_members WHERE epoch_id=? LIMIT 1",
            (self.epoch_id,)).fetchone()[0]
        self.assertIsNone(bz)

    def test_cutover_is_idempotent(self):
        cutover_3d.cutover_epoch_to_3d(self.conn, self.epoch_id, CARD_META)
        first = sorted(self.conn.execute(
            "SELECT name, cell_x, cell_y, cell_z, behavior_z FROM archive_members "
            "WHERE epoch_id=?", (self.epoch_id,)).fetchall())
        # A second run re-reads the (now 3D) incumbents and must reproduce the
        # same archive rather than crash or drift.
        cutover_3d.cutover_epoch_to_3d(self.conn, self.epoch_id, CARD_META)
        second = sorted(self.conn.execute(
            "SELECT name, cell_x, cell_y, cell_z, behavior_z FROM archive_members "
            "WHERE epoch_id=?", (self.epoch_id,)).fetchall())
        self.assertEqual(first, second)

    def test_migrated_archive_loads_as_3d(self):
        cutover_3d.cutover_epoch_to_3d(self.conn, self.epoch_id, CARD_META)
        cfg = json.loads(self.conn.execute(
            "SELECT config_json FROM epochs WHERE epoch_id=?",
            (self.epoch_id,)).fetchone()[0])
        archive = self.state._load_archive(self.epoch_id, EpochConfig(**cfg))
        self.assertEqual(archive.n_dim, 3)
        self.assertEqual(len(archive), 3)
        for inc in archive.incumbents():
            self.assertEqual(len(inc["coords"]), 3)
            self.assertIsNotNone(inc["coords"][2])  # behavior_z survived


if __name__ == "__main__":
    unittest.main(verbosity=2)
