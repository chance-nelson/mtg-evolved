#!/usr/bin/env python3
"""Turn reports/needed-cards.json into a per-card implementation plan.

For each card our deck pool still lacks, this resolves:

  1. the **canonical set** — the earliest real expansion printing (paper sets beat
     draft-innovation sets, which beat product-only printings);
  2. the **engine location** — the `mtg-sets/<era>/.../definitions/<set>/cards/` package
     that must hold it, and whether that set already exists in the checkout;
  3. the **presentation data** for that exact printing (collector number, artist,
     image, rarity), fetched from Scryfall and cached.

Output: reports/card-implementation-plan.json, grouped by engine module.

Usage:
    python3 tools/argentum_plan.py --argentum ../argentum-engine
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import argentum_target

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "reports", "printing-cache")

# Higher-precedence tiers win. Paper expansions first: the engine places a canonical
# in the card's earliest real expansion printing.
TIERS = [
    ["expansion", "core"],
    ["draft_innovation"],
    ["commander", "duel_deck", "starter", "box_topper", "from_the_vault",
     "spellbook", "vault", "archetypen", "masters", "box", "masterpiece"],
]
# Set codes that Scryfall treats as real printings but that must never hold a canonical.
NEVER = {"prerelease", "promotional", "prm", "mh0", "pmh2", "otc", "moc", "sta",
         "sld", "slp", "slx", "slu", "j21", "h2r", "plst", "spg", "mb2", "fdc",
         "mkc", "cmm", "2cm", "jmp", "j25", "ajmp", "dtg", "pam", "sqs"}


def api(url: str) -> dict:
    req = urllib.request.Request(url, headers={
        "User-Agent": "mtg-bot-testbed/1.0 (deck-building testbed)",
        "Accept": "application/json",
    })
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            # 429/5xx are Scryfall asking us to slow down; back off and retry.
            sys.stderr.write(f"  http {e.code} {url}, backing off\n")
            time.sleep(5 + 5 * attempt)
        except Exception as e:
            sys.stderr.write(f"  retry {attempt+1} {url}: {type(e).__name__}: {e}\n")
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"failed: {url}")


def _chronology(printings: list) -> list:
    """The printings in release order, oldest first, ties kept in source order.

    `tools/argentum_needed_cards.py` asks Scryfall for `order=released&dir=asc`, so the
    list it stores is already chronological. Scryfall renamed the `released` field to
    `released_at`, so a cached record can carry no dates at all; source order is then the
    only chronology we have. A set code is never one — sorting by it buried Stronghold's
    Ensnaring Bridge (1998) under its Eighth Edition reprint (2003), which the engine's
    `scripts/check-card-printing.py` then rejects. Prefer a date when present; otherwise
    keep the source order.
    """
    return sorted(enumerate(printings),
                  key=lambda e: (e[1].get("released_at") or e[1].get("released") or "9999",
                                 e[0]))


def canonical_set(printings: list, scaffolded=None):
    """Earliest printing in a real set, by tier then release order.

    When `scaffolded` is given, the earliest printing in a set the engine actually
    has wins — the engine cannot host a canonical in a set it has no module for.
    """
    real = [p for p in printings if p["set"].lower() not in NEVER]
    if scaffolded is not None:
        hosted = [p for p in real if p["set"].lower() in scaffolded]
        if hosted:
            tiers = {t: i for i, tier in enumerate(TIERS) for t in tier}
            ordered = [(tiers.get(p.get("set_type"), 99), i, p)
                       for i, (_, p) in enumerate(_chronology(hosted))]
            ordered.sort(key=lambda t: (t[0], t[1]))
            best = ordered[0][2]
            return best["set"].lower(), best.get("set_type"), True
    for tier in TIERS:
        best = [p for p in real if p.get("set_type") in tier]
        if best:
            first = _chronology(best)[0][1]
            return first["set"].lower(), first.get("set_type"), False
    return None, None, False


def scan_sets(repo: str) -> dict:
    """set code -> where the engine keeps that set's cards, read from the tree once."""
    root = os.path.join(repo, "mtg-sets")
    out = {}
    for era in sorted(os.listdir(root)):
        defs = os.path.join(root, era, "src", "main", "kotlin",
                            "com", "wingedsheep", "mtg", "sets", "definitions")
        if not os.path.isdir(defs):
            continue
        for code in os.listdir(defs):
            cards = os.path.join(defs, code, "cards")
            if not os.path.isdir(cards):
                continue
            pkg = None
            for f in sorted(os.listdir(cards)):
                if f.endswith(".kt"):
                    with open(os.path.join(cards, f), encoding="utf-8") as fp:
                        first = fp.readline().strip()
                    if first.startswith("package "):
                        pkg = first.split(None, 1)[1]
                        break
            # The directory name is not the set code (Conflux lives in `conflux`),
            # so read the code from the set object beside the cards.
            real = code
            parent = os.path.dirname(cards)
            for f in sorted(os.listdir(parent)):
                if f.endswith(".kt"):
                    with open(os.path.join(parent, f), encoding="utf-8") as fp:
                        body = fp.read()
                    found = re.search(r'override val code\s*=\s*"([A-Za-z0-9]+)"', body)
                    if found:
                        real = found.group(1).lower()
                        break
            out[real] = {"exists": True, "era": era, "dir": cards, "package": pkg,
                         "module": f":mtg-sets:{era}", "dir_name": code}
    return out


def engine_paths(sets: dict, set_code: str) -> dict:
    return sets.get(set_code.lower(),
                    {"exists": False, "era": None, "dir": None, "package": None,
                     "module": None})


def slug(name: str) -> str:
    import re
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def printing(name: str, set_code: str) -> dict:
    """Presentation data for one exact printing (cached)."""
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{slug(name)}__{set_code}.json")
    if os.path.exists(path):
        with open(path) as fp:
            return json.load(fp)
    q = urllib.parse.quote(f'"{name}"', safe="")
    data = api(f"https://api.scryfall.com/cards/named?exact={q}&set={set_code}")
    with open(path, "w") as fp:
        json.dump(data, fp, indent=2)
    return data


def card_fields(rec: dict, s: dict) -> dict:
    """The fields a card definition needs, from the exact printing's Scryfall object."""
    faces = s.get("card_faces") or []
    out = {
        "name": rec["name"],
        "layout": s.get("layout") or ("normal" if not faces else "split"),
        "mana_cost": s.get("mana_cost", ""),
        "type_line": s.get("type_line", ""),
        "oracle_text": s.get("oracle_text", ""),
        "power": s.get("power"), "toughness": s.get("toughness"),
        "loyalty": s.get("loyalty"),
        "colors": s.get("colors", []),
        "faces": [{"name": f.get("name"), "mana_cost": f.get("mana_cost"),
                   "type_line": f.get("type_line"), "oracle_text": f.get("oracle_text"),
                   "power": f.get("power"), "toughness": f.get("toughness")}
                  for f in faces],
        "set_code": s["set"].upper(),
        "set_name": s.get("set_name"),
        "set_type": s.get("set_type"),
        "released": s.get("released_at") or s.get("released"),
        "collector_number": s.get("collector_number"),
        "artist": s.get("artist"),
        "rarity": s.get("rarity"),
        "image_uri": (s.get("image_uris") or {}).get("normal")
                     or (faces[0].get("image_uris", {}) if faces else {}).get("normal"),
        "back_image_uri": (faces[1].get("image_uris", {}).get("normal")
                           if len(faces) > 1 else None),
        "scryfall_id": s.get("id"),
        "oracle_id": s.get("oracle_id"),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--argentum", default=None,
                    help="engine checkout to measure; default comes from tools/argentum_target.py")
    args = ap.parse_args()

    # Which checkout is scanned decides the `dir` each card is told to create, so it is resolved like
    # every other check: flag, $ARGENTUM_ENGINE, reports/engine-checkout, ../argentum-engine.
    engine = argentum_target.resolve(args.argentum, "argentum_plan.py")

    with open(os.path.join(ROOT, "reports", "needed-cards.json")) as fp:
        needed = json.load(fp)

    sets = scan_sets(engine)
    codes = {c["set"].lower() for r in needed for c in r.get("all_printings", [])}
    scaffolded = {c for c in codes if c in sets}

    plan, problems = [], []
    for i, rec in enumerate(needed, 1):
        set_code, set_type, hosted = canonical_set(rec.get("all_printings", []), scaffolded)
        sys.stderr.write(f"[{i}/{len(needed)}] {rec['name']} -> {set_code}\n")
        if not set_code:
            problems.append((rec["name"], "no real printing found"))
            continue
        loc = engine_paths(sets, set_code)
        if not loc["exists"]:
            problems.append((rec["name"], f"set {set_code.upper()} not scaffolded in engine"))
            continue
        try:
            s = printing(rec["name"], set_code)
        except Exception as e:
            problems.append((rec["name"], f"scryfall: {e}"))
            continue
        plan.append({**card_fields(rec, s),
                     "target_set_type": set_type, "canonical_hosted": hosted,
                     "era": loc["era"], "module": loc["module"],
                     "dir": loc["dir"], "package": loc["package"]})
        time.sleep(0.3)

    out = os.path.join(ROOT, "reports", "card-implementation-plan.json")
    with open(out, "w") as fp:
        json.dump({"cards": plan, "problems": problems}, fp, indent=2, sort_keys=True)

    import collections
    by_era = collections.Counter(c["era"] for c in plan)
    print(f"planned {len(plan)} cards; {len(problems)} problems")
    for era, n in sorted(by_era.items()):
        print(f"  {era:10s} {n}")
    for name, why in problems:
        print("  PROBLEM", name, "-", why)
    return 0


if __name__ == "__main__":
    sys.exit(main())
