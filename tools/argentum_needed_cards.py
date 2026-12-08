#!/usr/bin/env python3
"""Fetch authoritative Scryfall data for every card our deck pool still needs.

Writes one cached JSON document per card under reports/scryfall-cache/, plus a merged
reports/needed-cards.json with the fields a card implementation needs:

  oracle text, mana cost, type line, P/T, colours, layout, and the *earliest real
  expansion printing* (the engine's rule for where a canonical card definition lives).

Usage:
    python3 tools/argentum_needed_cards.py            # from reports/argentum-coverage.json
    python3 tools/argentum_needed_cards.py --list "A,B"
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "reports", "scryfall-cache")

# Set types that count as a real printing for canonical placement.
# Ranked so the strongest real printing wins: paper sets first, then product-only cards.
REAL_SETS = [
    {"expansion", "core"},
    {"draft_innovation"},                       # Modern Horizons and friends
    {"commander", "duel_deck", "starter", "box_topper", "from_the_vault",
     "spellbook", "vault", "archetypen"},
]
SKIP_SETS = {"promo", "token", "art_series", "memorabilia", "almanac",
             "minigame", "product", "vanguards", "phase_deck", "etch_promo"}


def api(url: str) -> dict:
    # Scryfall rejects requests without both User-Agent and Accept headers.
    req = urllib.request.Request(url, headers={
        "User-Agent": "mtg-bot-testbed/1.0 (deck-building testbed)",
        "Accept": "application/json",
    })
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode())
        except Exception as e:                      # transient network / rate limit
            sys.stderr.write(f"  retry {attempt+1} {url}: {type(e).__name__}: {e}\n")
            time.sleep(2 + 3 * attempt)
    raise RuntimeError(f"failed: {url}")


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def printings(name: str) -> list:
    """Every Scryfall printing of a card, oldest first."""
    out, page = [], 1
    while True:
        q = urllib.parse.quote(f'!"{name}"', safe="")
        data = api(f"https://api.scryfall.com/cards/search?q={q}&unique=prints"
                   f"&order=released&dir=asc&page={page}")
        out += data.get("data", [])
        if not data.get("has_more") or page >= 50:
            return out
        page += 1


def pick_canonical(print_list: list, want_set: str | None) -> dict:
    """Earliest real-expansion printing, or a specific set when asked for."""
    if want_set:
        for c in print_list:
            if c["set"].upper() == want_set.upper():
                return c
    for rank in REAL_SETS:
        real = [c for c in print_list if c.get("set_type") in rank]
        if real:
            return real[0]
    return print_list[0]


def record(name: str, want_set: str | None = None) -> dict:
    path = os.path.join(CACHE, slug(name) + ".json")
    if os.path.exists(path):
        with open(path) as fp:
            return json.load(fp)
    plist = printings(name)
    if not plist:
        rec = {"name": name, "error": "not found on Scryfall"}
    else:
        c = pick_canonical(plist, want_set)
        faces = c.get("card_faces") or []
        rec = {
            "name": c.get("name") or name,
            "scryfall_id": c.get("id"),
            "layout": c.get("layout"),
            "mana_cost": c.get("mana_cost", ""),
            "type_line": c.get("type_line", ""),
            "oracle_text": c.get("oracle_text", ""),
            "power": c.get("power"), "toughness": c.get("toughness"),
            "loyalty": c.get("loyalty"),
            "colors": c.get("colors", []),
            "faces": [{"name": f.get("name"), "mana_cost": f.get("mana_cost"),
                       "type_line": f.get("type_line"), "oracle_text": f.get("oracle_text"),
                       "power": f.get("power"), "toughness": f.get("toughness")}
                      for f in faces],
            "set_code": c["set"], "set_name": c.get("set_name"),
            # Scryfall renamed `released` to `released_at`; keep both so an old cache and a
            # fresh one sort the same way. `tools/argentum_plan.py` needs a chronology, and a
            # missing date used to fall through to the set code — see canonical_set().
            "set_type": c.get("set_type"),
            "released": c.get("released_at") or c.get("released"),
            "collector_number": c.get("collector_number"), "artist": c.get("artist"),
            "rarity": c.get("rarity"),
            "image_uri": (c.get("image_uris") or {}).get("normal")
                         or (faces[0].get("image_uris", {}) if faces else {}).get("normal"),
            "scryfall_uri": c.get("scryfall_uri"),
            "rulings_uri": c.get("rulings_uri"),
            "all_printings": [{"set": p["set"], "set_type": p.get("set_type"),
                               "released": p.get("released_at") or p.get("released")}
                              for p in plist],
        }
    os.makedirs(CACHE, exist_ok=True)
    with open(path, "w") as fp:
        json.dump(rec, fp, indent=2)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--list", help="comma-separated card names instead of the coverage report")
    args = ap.parse_args()

    if args.list:
        names = [n.strip() for n in args.list.split(",") if n.strip()]
    else:
        with open(os.path.join(ROOT, "reports", "argentum-coverage.json")) as fp:
            names = json.load(fp)["missing"]

    records = []
    for i, name in enumerate(names, 1):
        sys.stderr.write(f"[{i}/{len(names)}] {name}\n")
        rec = record(name)
        records.append(rec)
        time.sleep(0.35)

    out = os.path.join(ROOT, "reports", "needed-cards.json")
    with open(out, "w") as fp:
        json.dump(records, fp, indent=2, sort_keys=True)
    bad = [r["name"] for r in records if r.get("error")]
    print(f"wrote {out}: {len(records)} cards, {len(bad)} unresolved")
    for b in bad:
        print("  unresolved:", b)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
