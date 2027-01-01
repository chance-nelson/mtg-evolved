"""Offline engine-to-C2 acceptance proof using a fresh, isolated local database."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

from tools.distributed.c2_core import C2Error, C2State
from tools.distributed.client import attach_streams, game_spec
from tools.distributed.replay_contract import VERSION


def check(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "verify"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fixture", type=Path, required=True)
    args = parser.parse_args()

    directory = args.directory.resolve()
    database = directory / "c2.db"
    marker = directory / "proof-input.json"
    fixture_bytes = args.fixture.read_bytes()
    identity = {
        "version": "REPLAY-C2-SMOKE-v1",
        "fixtureHash": hashlib.sha256(fixture_bytes).hexdigest(),
    }
    if args.stage == "prepare":
        check(not database.exists() and not marker.exists(), "Use a new proof directory.")
        directory.mkdir(parents=True, exist_ok=True)
    else:
        check(database.is_file(), "Prepare the proof before verifying it.")
        check(json.loads(marker.read_text()) == identity, "Proof version or fixture changed.")

    fixture = json.loads(fixture_bytes)["games"][0]
    cards = set(fixture["deckA"]["cards"]) | set(fixture["deckB"]["cards"])
    state = C2State(database, directory / "data", implemented_names=cards, lease_sec=3600)

    try:
        if args.stage == "prepare":
            state.create_match(
                None, fixture["deckA"], fixture["deckB"], 4,
                agent="live", effort=16, effort_version=VERSION,
            )
            check(state.assign_work("legacy-smoke", 4) == [], "Legacy worker leased replay work.")
            units = state.assign_work("replay-smoke", 4, replay_version=VERSION)
            check(len(units) == 4, "Expected four replay leases.")

            marker.write_text(json.dumps(identity, indent=2))
            (directory / "units.json").write_text(json.dumps(units, indent=2))
            (directory / "batch.json").write_text(json.dumps({
                "games": [game_spec(unit) for unit in units],
            }, indent=2))
            print("Prepared exact replay leases:", [unit["game_id"] for unit in units])
            return

        units = json.loads((directory / "units.json").read_text())
        output = directory / "engine"
        rows = (output / "results.csv").read_text().splitlines()[1:]
        check(len(rows) == len(units) == 4, "Expected four final engine rows.")
        evidence = []

        for unit in units:
            row = next(row for row in rows if int(next(csv.reader([row]))[4]) == unit["seed"])
            result = {"game_id": unit["game_id"], "row": row, "metadata": {}}
            check(attach_streams([result], output / "games") == 1, "Missing engine replay proof.")
            metadata = result["metadata"]
            accepted = state.submit_result(unit["game_id"], "replay-smoke", row, metadata)
            check(
                accepted.get("accepted") or accepted == {"accepted": False, "reason": "already submitted"},
                f"Result rejected: {accepted}",
            )

            changed = next(csv.reader([row]))
            changed[9] = "999999"
            duplicate_row = io.StringIO()
            csv.writer(duplicate_row, lineterminator="").writerow(changed)
            duplicate = state.submit_result(
                unit["game_id"], "replay-smoke", duplicate_row.getvalue(), metadata,
            )
            check(
                duplicate == {"accepted": False, "reason": "already submitted"},
                f"Duration-only duplicate counted: {duplicate}",
            )

            conflict = dict(metadata, finalStateHash="f" * 64)
            try:
                state.submit_result(unit["game_id"], "replay-smoke", row, conflict)
            except C2Error as error:
                check(error.status == 422 and "conflicting replay result" in str(error), str(error))
            else:
                raise ValueError("Conflicting replay overwrote a result.")

            saved = state.conn.execute(
                "SELECT row_text, metadata_json FROM match_games WHERE game_id=?",
                (unit["game_id"],),
            ).fetchone()
            check(saved[0] == row, "A duplicate changed the persisted result.")
            proof = json.loads(saved[1])
            evidence.append({
                "gameId": unit["game_id"],
                **{key: proof[key] for key in (
                    "replaySpecHash", "actionStreamHash", "finalStateHash", "canonicalResultHash",
                )},
            })

        check(
            state.conn.execute("SELECT COUNT(*) FROM match_games WHERE state='done'").fetchone()[0] == 4,
            "Duplicate fitness samples or missing completed games.",
        )
        match_id = state.conn.execute(
            "SELECT match_id FROM match_games WHERE game_id=?", (units[0]["game_id"],),
        ).fetchone()[0]
        check(state.match_detail(match_id)["status"] == "complete", "Match did not complete.")
        (directory / "roundtrip-proof.json").write_text(json.dumps(evidence, indent=2))
        print("Verified four engine results, duration-only duplicates and rejected conflicts.")
    finally:
        state.conn.close()


if __name__ == "__main__":
    main()
