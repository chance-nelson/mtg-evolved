#!/usr/bin/env python3
"""Compare the oracle text the engine declares for our pool's cards against Scryfall's current text.

`add-card` Step 1 requires a definition written from Scryfall, and Step 9 requires re-reading it
before commit. That holds for whatever the engine wrote yesterday, not for a card that has been
errata'd since. This is the drift check for the cards we did NOT write: every card our decks use that
the engine already declares.

The comparison is a review list, not a verdict. Parenthetical reminder text is stripped from both
sides, whitespace and quote glyphs are normalised, and multi-face cards are reported as
`check-manually` rather than judged — the engine models faces separately.

Usage:
    python3 tools/argentum_oracle_drift.py                     # fetch what is missing, then report
    python3 tools/argentum_oracle_drift.py --no-fetch          # cached data only
    python3 tools/argentum_oracle_drift.py --json reports/oracle-drift.json

Scryfall responses are cached in reports/scryfall-cache/, the same cache
tools/argentum_needed_cards.py uses, so a card is fetched once across the project.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "reports", "scryfall-cache")
CARD_DECL = re.compile(r'(?:card|basicLand)\("([^"]+)"\)')
ORACLE = re.compile(r'oracleText\s*=\s*((?:"(?:[^"\\]|\\.)*"\s*\+?\s*)+)', re.M)


def slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def api(url):
    req = urllib.request.Request(url, headers={
        "User-Agent": "mtg-bot-testbed/1.0 (deck-building testbed)",
        "Accept": "application/json",
    })
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            sys.stderr.write(f"  http {e.code}, backing off\n")
            time.sleep(4 + 4 * attempt)
        except Exception as e:
            sys.stderr.write(f"  retry {attempt+1}: {type(e).__name__}: {e}\n")
            time.sleep(2 + 3 * attempt)
    return None


def scryfall_oracle(name, fetch=True):
    """(oracle_text | None, faces | None, source) for one printed card."""
    path = os.path.join(CACHE, slug(name) + ".json")
    data = None
    if os.path.exists(path):
        data = json.load(open(path))
        if not (data.get("oracle_text") or data.get("faces")):
            data = None                            # a partial record from an earlier tool run
    if data is None and fetch:
        def text_of(c):
            return c.get("oracle_text") or c.get("card_faces") or c.get("faces") if c else None

        card = api("https://api.scryfall.com/cards/named?exact=" + urllib.parse.quote(name))
        if not text_of(card):                      # the by-name endpoint answers some face-split
            q = urllib.parse.quote(f'!"{name}"') # cards with an empty shell
            found = api(f"https://api.scryfall.com/cards/search?q={q}&include_variations=true")
            if found and found.get("data"):
                card = next((c for c in found["data"] if c.get("name") == name), found["data"][0])
        if card:
            # Scryfall spells a face-split card's halves `card_faces`; the cache uses `faces`.
            faces = card.get("card_faces") or card.get("faces") or []
            os.makedirs(CACHE, exist_ok=True)
            json.dump({"name": card["name"], "oracle_text": card.get("oracle_text"),
                       "layout": card.get("layout"),
                       "faces": [{"name": f.get("name"), "oracle_text": f.get("oracle_text")}
                                 for f in faces]},
                      open(path, "w"), indent=2)
            time.sleep(0.2)                        # Scryfall's ~10 r/s courtesy limit
    if not data:
        return None, None, "missing"
    return data.get("oracle_text"), data.get("faces"), "cached"


def norm(text, names=()):
    """Lower-case, reminder-free, self-reference-free form of an oracle line.

    CR 107.7a writes a card's own name as "~", and Oracle text writes "this land", "this creature"…
    for the same thing, so the engine spelling a name out and Scryfall writing "this land" are one
    text. Both sides are folded to `~` before comparison, along with the card's own name(s).
    """
    if text is None:
        return None
    t = re.sub(r"\(.*?\)", " ", text, flags=re.S)           # reminder text
    t = (t.replace("“", '"').replace("”", '"').replace("’", "'")
          .replace("‘", "'").replace("—", "-").replace("–", "-"))
    t = re.sub(r"\bcard name\b", "~", t.lower())
    for n in sorted(set(names) | {"this land", "this creature", "this artifact", "this permanent",
                                  "this spell", "this card", "this token", "this enchantment",
                                  "this equipment", "this vehicle", "this door", "this room"},
                   key=len, reverse=True):
        if n.strip():
            t = re.sub(r"\b" + re.escape(n.lower()) + r"\b", "~", t)
    return re.sub(r"\s+", " ", t).strip()


def _block(src, i):
    """The body of the `{ ... }` block that starts at or after index i, braces matched."""
    while i < len(src) and src[i] != "{":
        i += 1
    depth, j, in_str, esc = 0, i, False, False
    while j < len(src):
        c = src[j]
        if in_str:
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
        elif c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return src[i:j]
        j += 1
    return src[i:]


def engine_text(name):
    """(file, oracle text) the engine declares for `name`, or None if it is not declared.

    A name can be declared twice — the real card under `definitions/`, and a token copy under
    `tokens/` (Mutavault is both, because Mutable Explorer makes a token named for it). The
    `definitions/` declaration is the one players cast, so it is looked at first.
    """
    out = subprocess.run(["rg", "-l", "-g", "*.kt", "-g", "!**/tests/**", "-F",
                          f'card("{name}")', os.path.join(ROOT, "..", "argentum-engine", "mtg-sets")],
                         capture_output=True, text=True).stdout.split()
    out.sort(key=lambda f: 0 if "/definitions/" in f.replace(os.sep, "/") else 1)
    for f in out:
        src = open(f, encoding="utf-8", errors="ignore").read()
        for m in re.finditer(r'(?:card|basicLand)\("' + re.escape(name) + r'"\)', src):
            got = ORACLE.search(_block(src, m.end()))
            if not got:
                continue
            parts = re.findall(r'"((?:[^"\\]|\\.)*)"', got.group(1))
            return f, "".join(parts).replace('\\"', '"').replace("\\n", " ")
    return None


def engine_blocks(name):
    """Every `{ ... }` card body the engine declares under `name` or one of its faces.

    A face-split card (`Wear // Tear`) is one printed card and two engine declarations, and a basic
    land is declared with `basicLand`. All of those are returned so the caller can match them against
    Scryfall's faces.
    """
    names = [name] + [f.strip() for f in name.split("//") if f.strip()]
    pattern = "|".join(f'(?:card|basicLand)\\("{re.escape(n)}"\\)' for n in names)
    out = subprocess.run(["rg", "-l", "-g", "*.kt", "-g", "!**/tests/**", "-e", pattern,
                          os.path.join(ROOT, "..", "argentum-engine", "mtg-sets")],
                         capture_output=True, text=True).stdout.split()
    out.sort(key=lambda f: 0 if "/definitions/" in f.replace(os.sep, "/") else 1)
    blocks = []
    for f in out:
        src = open(f, encoding="utf-8", errors="ignore").read()
        for m in re.finditer(r'(?:card|basicLand)\("(' + "|".join(re.escape(n) for n in names) + r')"\)', src):
            body = _block(src, m.end())
            got = ORACLE.search(body)
            if got:
                parts = re.findall(r'"((?:[^"\\]|\\.)*)"', got.group(1))
                blocks.append((f, m.group(1), "".join(parts).replace('\\"', '"').replace("\\n", " ")))
            else:
                # No `oracleText` at all: a basic land, or a beatstick with no rules text (Memnite).
                # A card with nothing on either side is still a card we should be able to account for.
                blocks.append((f, m.group(1), None))
    return blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--json", dest="json_out")
    a = ap.parse_args()

    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import argentum_coverage as cov
    pool = {c for cards in cov.read_decks(os.path.join(ROOT, "deck_database", "dck")).values() for c in cards}

    rows = []
    for name in sorted(pool):
        blocks = engine_blocks(name)
        if not blocks:
            continue                                # not declared: that is the coverage tool's business
        scry, faces, _ = scryfall_oracle(name, fetch=not a.no_fetch)
        path = blocks[0][0]
        if all(b[2] is None for b in blocks):
            rows.append((name, "match", "no oracle text on either side", path))
            continue                                # nothing to compare, and no reason to fetch
        if not (scry or "").strip() and faces:
            # A face-split card: compare each face the engine declares against Scryfall's face text.
            bad, seen = [], []
            for face in faces:
                fn = (face.get("name") or "").strip()
                mine = [b for b in blocks if b[1] == fn]
                if not mine:
                    bad.append(f"engine declares no face named {fn!r}")
                    continue
                if "$" in (mine[0][2] or ""):
                    bad.append(f"{fn}: engine builds this line from a Kotlin constant")
                    continue
                e, s = norm(mine[0][2], [name, fn]), norm(face.get("oracle_text"), [name, fn])
                seen.append(fn)
                if e != s:
                    bad.append(f"{fn}: engine={mine[0][2]!r} scryfall={face.get('oracle_text')!r}")
            # A face the engine does not declare on its own (an adventure, a modal back face modelled
            # inside the front card), or a line it assembles from a Kotlin constant, is outside what a
            # text diff can judge. Only a stated text difference is reportable.
            UNJUDGED = ("engine declares no face", "Kotlin constant")
            real = [b for b in bad if not any(u in b for u in UNJUDGED)]
            status = "match" if not bad else ("MISMATCH" if real else "check-manually")
            rows.append((name, status, "; ".join(bad) or "-", path))
            continue
        if not (scry or "").strip():
            rows.append((name, "no-scryfall-data", "no cached or fetched text", path))
            continue
        self_names = [name] + [f.get("name", "") for f in (faces or [])]
        raw = [b[2] for b in blocks if b[2] is not None]
        if any("$" in t for t in raw):
            # The engine interpolates a Kotlin constant into this oracle line; a text-only reader
            # sees `$FRONT_TRIGGER_TEXT` where the game says the sentence. Not a difference to report.
            rows.append((name, "check-manually", "engine builds this line from a Kotlin constant", path))
            continue
        e = [norm(t, self_names) for t in raw]
        s = norm(scry, self_names)
        if s in e:
            rows.append((name, "match", "-", path))
        else:
            rows.append((name, "MISMATCH", f"engine={blocks[0][2]!r} scryfall={scry!r}", path))

    counts = {}
    for _, status, _, _ in rows:
        counts[status] = counts.get(status, 0) + 1
    print(f"pool cards declared by the engine and checked: {len(rows)} / {len(pool)}")
    for k in sorted(counts, key=lambda k: -counts[k]):
        print(f"  {k:<16} {counts[k]}")
    for name, status, note, path in rows:
        if status in ("MISMATCH", "no-scryfall-data", "check-manually"):
            print(f"\n[{status}] {name}\n  {note}\n  {path}")

    if a.json_out:
        json.dump({"checked": len(rows), "pool": len(pool), "counts": counts,
                   "rows": [{"card": n, "status": s, "note": t, "file": p}
                            for n, s, t, p in rows]},
                  open(a.json_out, "w"), indent=2)
        print(f"\nwrote {a.json_out}")
    return 0 if not counts.get("MISMATCH") else 1


if __name__ == "__main__":
    sys.exit(main())
