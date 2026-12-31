"""The versioned engine/C2 replay contract; timing and attempt IDs are diagnostic."""

from __future__ import annotations

import csv
import hashlib
import json
import re

VERSION = "seed-effort-v1"
DEFAULT_EFFORT = 16
MAX_EFFORT = 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SPEC_KEYS = {
    "effortVersion", "effort", "seed", "agent", "profile", "budgetPolicy",
    "evalWeightsId", "evalWeightsHash", "engineFingerprint", "registryFingerprint",
    "setup", "maxTurns", "maxActions", "skipMulligans", "seat0", "seat1",
}


def validate_effort(effort, version) -> tuple[int | None, str | None]:
    if effort is None:
        if version is not None:
            raise ValueError("effort_version requires effort")
        return None, None

    if type(effort) is not int or not 1 <= effort <= MAX_EFFORT:
        raise ValueError(f"effort must be an integer 1..{MAX_EFFORT}")

    version = VERSION if version is None else version
    if version != VERSION:
        raise ValueError(f"unsupported effort_version {version!r}")
    return effort, version


def canonical_hash(value) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def result_proof(unit: dict, row: str, metadata: dict) -> tuple[str, dict]:
    """Validate immutable inputs and a final replay result, returning its hash/provenance."""
    effort, version = validate_effort(unit["effort"], unit["effort_version"])
    spec = metadata.get("replaySpec")
    if not isinstance(spec, dict) or set(spec) != _SPEC_KEYS:
        raise ValueError("missing or invalid replay specification")

    if validate_effort(spec["effort"], spec["effortVersion"]) != (effort, version):
        raise ValueError("replay effort does not match leased unit")

    for key, expected in (("seed", unit["seed"]), ("maxTurns", unit["max_turns"])):
        if type(spec[key]) is not int or spec[key] != expected:
            raise ValueError(f"replay {key} does not match leased unit")

    if (spec["agent"] != unit["agent"] or spec["setup"] != "1v1"
            or type(spec["maxActions"]) is not int or spec["maxActions"] != 20_000
            or spec["skipMulligans"] is not True):
        raise ValueError("replay agent or deterministic rules limits do not match")

    for slot, expected in (("seat0", unit["deck_a"]), ("seat1", unit["deck_b"])):
        deck = spec[slot]
        if (not isinstance(deck, dict) or set(deck) != {"name", "mainboard", "sideboard"}
                or deck["name"] != expected["name"] or deck["mainboard"] != expected["cards"]
                or deck["sideboard"] != {} or not isinstance(deck["mainboard"], dict)
                or any(type(n) is not int for n in deck["mainboard"].values())):
            raise ValueError(f"replay {slot} does not match leased deck")

    provenance = {}
    for key in ("engineFingerprint", "registryFingerprint", "evalWeightsHash"):
        value = spec[key]
        if not isinstance(value, str) or not _SHA256.fullmatch(value):
            raise ValueError(f"invalid replay {key}")
        provenance[key] = value

    for key in ("profile", "evalWeightsId", "budgetPolicy"):
        value = spec[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"invalid replay {key}")
        provenance[key] = value

    spec_hash = canonical_hash(spec)
    if metadata.get("replaySpecHash") != spec_hash:
        raise ValueError("replaySpecHash does not match replay specification")

    fields = next(csv.reader([row]))
    if len(fields) != 17 or fields[15] or fields[14].lower().startswith(
            ("timeout", "watchdog", "interrupted", "exception")):
        raise ValueError("interrupted or erroneous attempt is not a final replay result")

    if fields[2:4] != [unit["deck_a"]["name"], unit["deck_b"]["name"]]:
        raise ValueError("replay result seat order does not match leased unit")

    final_state = metadata.get("finalStateHash")
    if not isinstance(final_state, str) or not _SHA256.fullmatch(final_state):
        raise ValueError("missing or invalid finalStateHash")

    if not _SHA256.fullmatch(fields[16]):
        raise ValueError("missing or invalid full actionStreamHash")

    if metadata.get("actionStreamHash", fields[16]) != fields[16]:
        raise ValueError("replay actionStreamHash does not match result row")

    result_hash = canonical_hash({
        "replaySpecHash": spec_hash,
        "fields": [f for i, f in enumerate(fields) if i not in (0, 1, 9)],
        "finalStateHash": final_state,
    })
    return result_hash, provenance
