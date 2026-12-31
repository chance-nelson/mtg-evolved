#!/usr/bin/env python3
"""Emit an MTGJSON-shaped corpus subset for engine cards that have no ``.mtgvec``.

The vector corpus (``vectors/*.mtgvec``) is built from MTGJSON's
``atomic_cards.json`` by the archived ``card2.py`` (BGE-M3 text block + a 32-dim
metadata block). The engine implements cards MTGJSON never saw — custom sets,
named tokens, printings newer than the July-2026 corpus snapshot — and those have
no vectors. This tool resolves every such card from the engine's own data:

1. golden card snapshots (``mtg-sets/src/test/resources/snapshots/cards/*.json``,
   a JSONL-of-objects format with ``// name`` comment lines), indexed by every
   name a card can be declared under (top-level, ``A // B`` split parts,
   ``backFace``, ``cardFaces[i]``, ``flipSide``, meld parts);
2. the Kotlin card definitions themselves (``card("Name") { ... }`` blocks),
   for names with no snapshot at all (tokens, unsnapshotted sets).

The output is ``{card name: [face, ...]}`` with the field names ``card2.py``'s
``build_base_gameplay_features`` reads, so the archived pipeline vectorizes the
subset unmodified:

    python3 tools/gen_vector_corpus.py --engine engine --vectors vectors \
        --out /tmp/vector_corpus_subset.json --report /tmp/vector_corpus_report.json

Nothing is written unless ``--out`` is given; without it the tool is a dry run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from argentum_coverage import implemented_names  # noqa: E402

COLOR_LETTERS = {"W": "W", "U": "U", "B": "B", "R": "R", "G": "G"}
FULL_COLOR_NAMES = {
    "WHITE": "W", "BLUE": "U", "BLACK": "B", "RED": "R", "GREEN": "G",
}


# ---------------------------------------------------------------------------
# naming
# ---------------------------------------------------------------------------

def stem_of(name: str) -> str:
    """Same slug card2.py writes: card_name_to_snake_case."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ---------------------------------------------------------------------------
# snapshot loading (JSONL of pretty objects, each preceded by a // comment)
# ---------------------------------------------------------------------------

def load_snapshot_entries(path: str) -> list[dict]:
    decoder = json.JSONDecoder()
    with open(path, encoding="utf-8") as fp:
        text = fp.read()
    entries = []
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n":
            i += 1
        if i >= n:
            break
        if text.startswith("//", i):
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        obj, end = decoder.raw_decode(text, i)
        entries.append(obj)
        i = end
    return entries


def build_snapshot_index(snap_dir: str) -> dict[str, tuple[dict, tuple]]:
    """Map every declarable name to (entry, selector).

    Selector shapes: ``("top",)``, ``("cardFaces", i)``, ``("backFace",)``,
    ``("flipSide",)``, ``("meldResult",)``, ``("meldParts", i)``.
    """
    index: dict[str, tuple[dict, tuple]] = {}
    for fname in sorted(os.listdir(snap_dir)):
        if not fname.endswith(".json"):
            continue
        for entry in load_snapshot_entries(os.path.join(snap_dir, fname)):
            name = entry.get("name")
            if not name:
                continue
            _index_entry(index, name, entry)
    return index


def _index_entry(index: dict, name: str, entry: dict) -> None:
    index.setdefault(name, (entry, ("top",)))
    if " // " in name:
        # Split card: parts resolve to the matching cardFaces entry when present.
        parts = [p.strip() for p in name.split(" // ")]
        faces = entry.get("cardFaces")
        if isinstance(faces, list):
            for part in parts:
                for i, face in enumerate(faces):
                    if face.get("name") == part or face.get("faceName") == part:
                        index.setdefault(part, (entry, ("cardFaces", i)))
                        break
    for key, sel in (("backFace", ("backFace",)), ("flipSide", ("flipSide",)),
                     ("meldResult", ("meldResult",))):
        obj = entry.get(key)
        if isinstance(obj, dict) and obj.get("name"):
            index.setdefault(obj["name"], (entry, sel))
    parts = entry.get("meldParts")
    if isinstance(parts, list):
        for i, part in enumerate(parts):
            if isinstance(part, dict) and part.get("name"):
                index.setdefault(part["name"], (entry, ("meldParts", i)))
    faces = entry.get("cardFaces")
    if isinstance(faces, list):
        for i, face in enumerate(faces):
            if isinstance(face, dict) and face.get("name"):
                index.setdefault(face["name"], (entry, ("cardFaces", i)))


def select_face(entry: dict, selector: tuple) -> dict | None:
    kind = selector[0]
    if kind == "top":
        # A plain single-face card: the entry itself carries the fields.
        return entry
    if kind == "cardFaces":
        faces = entry.get("cardFaces") or []
        return faces[selector[1]] if selector[1] < len(faces) else None
    obj = entry.get(kind)
    return obj if isinstance(obj, dict) else None


# ---------------------------------------------------------------------------
# Kotlin card-definition fallback
# ---------------------------------------------------------------------------

_KT_STRING_ESCAPES = {"n": "\n", "t": "\t", "r": "\r", '"': '"', "\\": "\\",
                      "'": "'", "$": "$", "0": "\0"}


def _unescape_kotlin(raw: str) -> str:
    out: list[str] = []
    i = 0
    while i < len(raw):
        c = raw[i]
        if c == "\\" and i + 1 < len(raw):
            nxt = raw[i + 1]
            if nxt == "u" and i + 5 < len(raw):
                try:
                    out.append(chr(int(raw[i + 2:i + 6], 16)))
                    i += 6
                    continue
                except ValueError:
                    pass
            out.append(_KT_STRING_ESCAPES.get(nxt, nxt))
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _extract_block(text: str, start: int) -> str | None:
    """Return the ``{ ... }`` block starting at/after ``start``, string-aware."""
    open_pos = text.find("{", start)
    if open_pos < 0:
        return None
    depth = 0
    in_str = False
    i = open_pos
    n = len(text)
    while i < n:
        c = text[i]
        if in_str:
            if c == "\\":
                i += 2
                continue
            if c == '"':
                in_str = False
        else:
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[open_pos + 1:i]
        i += 1
    return None


def _kt_field(block: str, field: str) -> str | None:
    m = re.search(rf'\b{re.escape(field)}\s*=\s*', block)
    if not m:
        return None
    i = m.end()
    if i >= len(block) or block[i] != '"':
        # numeric field (power/toughness/loyalty)
        m2 = re.match(r"(-?\d+)", block[i:])
        return m2.group(1) if m2 else None
    # string literal, possibly concatenated with + across lines
    parts: list[str] = []
    while i < len(block):
        if block[i] != '"':
            i += 1
            continue
        j = i + 1
        buf: list[str] = []
        while j < len(block):
            c = block[j]
            if c == "\\":
                buf.append(block[j:j + 2])
                j += 2
                continue
            if c == '"':
                break
            buf.append(c)
            j += 1
        parts.append(_unescape_kotlin("".join(buf)))
        i = j + 1
        # continue only when the rest of the line is a + concatenation
        rest = block[i:i + 40]
        if not re.match(r"\s*\+", rest):
            break
        mcont = re.search(r"\+", rest)
        if mcont:
            i += mcont.end()
    return "".join(parts) if parts else None


def parse_kt_card(kt_text: str, name: str) -> dict | None:
    """Parse one ``card("name") { ... }`` definition into face fields."""
    needle = f'card("{name}")'
    pos = kt_text.find(needle)
    if pos < 0:
        return None
    block = _extract_block(kt_text, pos)
    if block is None:
        return None
    mana_cost = _kt_field(block, "manaCost") or ""
    type_line = _kt_field(block, "typeLine") or ""
    identity = _kt_field(block, "colorIdentity")
    indicator = _kt_field(block, "colorIndicator")
    oracle = _kt_field(block, "oracleText") or ""
    face = {
        "name": name,
        "faceName": name,
        "manaCost": mana_cost,
        "typeLine": type_line,
        "oracleText": oracle,
    }
    for field in ("power", "toughness"):
        val = _kt_field(block, field)
        if val is not None:
            face[field] = val
    loyalty = _kt_field(block, "startingLoyalty")
    if loyalty is not None:
        face["loyalty"] = loyalty
    if identity:
        face["colorIdentity"] = [c for c in identity if c in COLOR_LETTERS]
    if indicator:
        face["colorIndicator"] = [c for c in indicator if c in COLOR_LETTERS]
    return face


def find_kt_definition(engine_dir: str, name: str) -> dict | None:
    """Locate and parse the ``card("name")`` definition anywhere under mtg-sets."""
    sets_dir = os.path.join(engine_dir, "mtg-sets")
    try:
        out = subprocess.run(
            ["rg", "-l", "-F", f'card("{name}")', "-g", "*.kt",
             "-g", "!**/tests/**", sets_dir],
            capture_output=True, text=True, check=True,
        ).stdout
    except subprocess.CalledProcessError:
        return None
    for path in out.splitlines():
        with open(path, encoding="utf-8") as fp:
            text = fp.read()
        face = parse_kt_card(text, name)
        if face is not None:
            return face
    return None


# ---------------------------------------------------------------------------
# MTGJSON face shaping (fields card2.py reads)
# ---------------------------------------------------------------------------

_GROUP_RE = re.compile(r"\{([^}]*)\}")


def mana_value(mana_cost: str) -> float:
    total = 0.0
    for group in _GROUP_RE.findall(mana_cost or ""):
        g = group.strip()
        if not g:
            continue
        if g.upper() == "X":
            continue
        m = re.match(r"^(\d+)(?:/[A-Z/WUBRG])?$", g)
        if m:
            total += float(m.group(1))
            continue
        # any single symbol, hybrid, or phyrexian mana counts as 1
        total += 1.0
    return total


def colors_of(mana_cost: str, indicator: list[str] | None = None) -> list[str]:
    colors: list[str] = []
    for group in _GROUP_RE.findall(mana_cost or ""):
        for c in group:
            if c in COLOR_LETTERS and c not in colors:
                colors.append(c)
    for c in indicator or []:
        if c in COLOR_LETTERS and c not in colors:
            colors.append(c)
    return colors


def _norm_identity(values) -> list[str]:
    ids = [FULL_COLOR_NAMES.get(str(c).upper(), str(c)) for c in values or []]
    return [c for c in "WUBRG" if c in ids]


def identity_of(face: dict, override: list[str] | None) -> list[str]:
    if override:
        return _norm_identity(override)
    # A face with no mana cost and no indicator takes its color from the
    # declared identity (CR 204 color-indicator tokens, transformed back faces).
    derived = colors_of(face.get("manaCost", ""), face.get("colorIndicator"))
    if not derived and not (face.get("manaCost") or "").strip():
        derived = face.get("colorIdentity") or []
    return [c for c in "WUBRG" if c in derived]


def shape_face(face: dict, entry_override: list[str] | None = None,
               kt_identity: list[str] | None = None) -> dict:
    """Convert a snapshot/.kt face into the dict card2.py expects.

    Identity precedence: the face's own override, then the top-level entry's
    override, then the Kotlin definition's declared identity (the only source
    for transformed back faces, whose snapshot objects carry no identity), and
    finally derivation from the mana cost and color indicator.
    """
    override = face.get("colorIdentityOverride") or entry_override or kt_identity
    mana_cost = face.get("manaCost", "") or ""
    indicator = face.get("colorIndicator")
    if isinstance(indicator, str):
        indicator = [c for c in indicator if c in COLOR_LETTERS]
    stats = face.get("creatureStats") if isinstance(face.get("creatureStats"), dict) else {}
    identity = identity_of(face, override)
    colors = colors_of(mana_cost, indicator)
    if not colors and not mana_cost.strip() and identity:
        # Identity-only card (color-indicator token, transformed face): the
        # declared identity is also the card's color, as MTGJSON records it.
        colors = list(identity)
    shaped = {
        "name": face.get("name", ""),
        "faceName": face.get("faceName") or face.get("name", ""),
        "manaCost": mana_cost,
        "manaValue": mana_value(mana_cost),
        "colors": colors,
        "colorIdentity": identity,
        "type": face.get("typeLine", "") or face.get("type", ""),
        "text": face.get("oracleText", "") or face.get("text", "") or "",
        "edhrecRank": None,
    }
    for src in ("power", "toughness"):
        val = face.get(src, stats.get(src))
        shaped[src] = val if val is not None else ""
    loyalty = face.get("loyalty", face.get("startingLoyalty"))
    shaped["loyalty"] = loyalty if loyalty is not None else ""
    return shaped


_KT_CACHE: dict[str, dict | None] = {}


def kt_identity(engine_dir: str, name: str) -> list[str] | None:
    """Declared colorIdentity from the Kotlin definition, cached per name."""
    if name in _KT_CACHE:
        face = _KT_CACHE[name]
    else:
        face = find_kt_definition(engine_dir, name)
        _KT_CACHE[name] = face
    if face and face.get("colorIdentity"):
        return face["colorIdentity"]
    return None


# ---------------------------------------------------------------------------
# resolution
# ---------------------------------------------------------------------------

def faces_for_name(name: str, index: dict, engine_dir: str,
                   report: dict) -> list[dict] | None:
    hit = index.get(name)
    if hit is not None:
        entry, selector = hit
        entry_override = entry.get("colorIdentityOverride")
        if selector == ("top",):
            card_faces = entry.get("cardFaces")
            card_faces = [f for f in card_faces if isinstance(f, dict)] \
                if isinstance(card_faces, list) else []
            back = entry.get("backFace")
            back = back if isinstance(back, dict) else None
            if " // " in name:
                # Merged split ("Commit // Memory"): cardFaces holds every real
                # face; the top level is a synthetic merged pseudo-face.
                if card_faces:
                    faces = [shape_face(f, kt_identity=kt_identity(engine_dir, n))
                             for f in card_faces
                             for n in (f.get("name") or name,)]
                    report["by_source"]["snapshot_cardFaces"] += 1
                    return faces
                if back is not None:
                    faces = [shape_face(entry, entry_override,
                                        kt_identity(engine_dir, name)),
                             shape_face(back, kt_identity=kt_identity(
                                 engine_dir, back.get("name") or name))]
                    report["by_source"]["snapshot_backFace"] += 1
                    return faces
                faces = [shape_face(entry, entry_override,
                                    kt_identity(engine_dir, name))]
                report["by_source"]["snapshot_top"] += 1
                return faces
            # MDFC/adventure: the top level *is* the front face and cardFaces
            # lists only the additional faces. Aggregate them like the MTGJSON
            # corpus does for double-sided cards.
            faces = [shape_face(entry, entry_override, kt_identity(engine_dir, name))]
            faces.extend(shape_face(f, kt_identity=kt_identity(
                engine_dir, f.get("name") or name)) for f in card_faces)
            if back is not None and not card_faces:
                faces.append(shape_face(back, kt_identity=kt_identity(
                    engine_dir, back.get("name") or name)))
            report["by_source"]["snapshot_top"] += 1
            return faces
        face = select_face(entry, selector)
        if face is None:
            return None
        # Face-level objects (transformed back faces especially) carry no
        # identity of their own — the Kotlin definition's declared identity is
        # the authoritative source.
        shaped = shape_face(face, kt_identity=kt_identity(engine_dir, name))
        report["by_source"][f"snapshot_{selector[0]}"] += 1
        return [shaped]
    face = find_kt_definition(engine_dir, name)
    if face is None:
        report["by_source"]["unresolved"] += 1
        report["unresolved"].append(name)
        return None
    report["by_source"]["kt_definition"] += 1
    report["kt_names"].append(name)
    return [shape_face(face)]


_SUPERTYPES = {"basic", "legendary", "snow", "ongoing", "world", "encounter"}
_CARD_TYPES = {"creature", "instant", "sorcery", "enchantment", "artifact",
               "planeswalker", "land", "battle", "tribal", "plane", "vanguard",
               "phenomenon", "scheme", "dungeon", "stamp"}


def split_type_line(type_line: str) -> tuple[list[str], list[str], list[str]]:
    """'Legendary Creature — Human Rogue' -> ([Legendary], [Creature], [Human, Rogue])."""
    left, _, right = type_line.partition("—")
    if not right:
        left, right = type_line, ""
    words = [w.strip() for w in (left + " " + right).split() if w.strip()]
    supertypes = [w for w in words if w.lower() in _SUPERTYPES]
    types = [w for w in words if w.lower() in _CARD_TYPES]
    subtypes = [w for w in words
                if w.lower() not in _SUPERTYPES and w.lower() not in _CARD_TYPES]
    return supertypes, types, subtypes


def card_meta_entry(faces: list[dict]) -> dict:
    """MTGJSON-printing-shaped meta for load_card_meta (first face prices the card)."""
    front = faces[0]
    supertypes, types, subtypes = split_type_line(front.get("type", ""))
    return {
        "manaCost": front.get("manaCost", ""),
        "manaValue": front.get("manaValue", 0.0),
        "types": types,
        "subtypes": subtypes,
        "supertypes": supertypes,
        "colorIdentity": front.get("colorIdentity", []),
        "text": front.get("text", ""),
        "edhrecRank": None,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", default="engine", help="engine repo root")
    ap.add_argument("--vectors", default="vectors", help="vector dir to check stems against")
    ap.add_argument("--snapshots",
                    default="engine/mtg-sets/src/test/resources/snapshots/cards")
    ap.add_argument("--out", default=None, help="write {name: faces} subset JSON here")
    ap.add_argument("--report", default=None, help="write a resolution report JSON here")
    ap.add_argument("--limit", type=int, default=0, help="only process the first N missing names")
    ap.add_argument("--card-meta-out", default=None,
                    help="also write {name: MTGJSON-printing meta} for the same names, "
                         "to extend the C2 card database (load_card_meta shape)")
    args = ap.parse_args(argv)

    report: dict = {"by_source": {}, "unresolved": [], "kt_names": []}
    for key in ("snapshot_top", "snapshot_cardFaces", "snapshot_backFace",
                "snapshot_flipSide", "snapshot_meldResult", "snapshot_meldParts",
                "kt_definition", "unresolved"):
        report["by_source"][key] = 0
    index = build_snapshot_index(args.snapshots)
    impl = implemented_names(args.engine)
    stems = {os.path.basename(p)[: -len(".mtgvec")]
             for p in os.listdir(args.vectors) if p.endswith(".mtgvec")}
    missing = sorted(n for n in impl if stem_of(n) not in stems)
    report["implemented"] = len(impl)
    report["vector_stems"] = len(stems)
    report["missing"] = len(missing)

    subset: dict[str, list[dict]] = {}
    todo = missing[: args.limit] if args.limit else missing
    for name in todo:
        faces = faces_for_name(name, index, args.engine, report)
        if faces:
            subset[name] = faces
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fp:
            json.dump(subset, fp, ensure_ascii=False)
        report["written"] = len(subset)
    if args.card_meta_out:
        meta_ext = {name: card_meta_entry(faces) for name, faces in subset.items()}
        with open(args.card_meta_out, "w", encoding="utf-8") as fp:
            json.dump(meta_ext, fp, ensure_ascii=False)
        report["card_meta_written"] = len(meta_ext)
    if args.report:
        with open(args.report, "w", encoding="utf-8") as fp:
            json.dump(report, fp, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "kt_names"},
                     ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())