#!/usr/bin/env python3
"""Report which cards our deck pool needs that an Argentum Engine checkout lacks.

The engine declares every card as `card("Exact Printed Name") { ... }` in a Kotlin
source file under `mtg-sets/**/cards/`. That is the same lookup the project's own
`add-card` skill prescribes (`grep -rn 'name = "<Card Name>"' mtg-sets/...`).

Usage:
    python3 tools/argentum_coverage.py                       # the checkout tools/argentum_target.py resolves
    python3 tools/argentum_coverage.py --argentum ../argentum-engine
    python3 tools/argentum_coverage.py --argentum ../argentum-engine --json out.json

Which checkout is measured is part of the measurement, so it is not hardcoded here: like every other
check in `tools/`, the default comes from `tools/argentum_target.py` (flag, then `$ARGENTUM_ENGINE`,
then `reports/engine-checkout`, then `../argentum-engine`), and a non-default tree is printed on stderr.
After the plan's step 0.1 moved the pool work onto a branch, `../argentum-engine` no longer holds that
work, so a run that pinned it by hand measured a tree with none of the pool cards in it and wrote a
report that said so.

Exit status: 0 when every card in the pool is implemented, 1 otherwise.
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys
from collections import defaultdict

import argentum_target


def implemented_names(repo: str) -> set:
    """Every card name declared in the engine tree that a deck can play."""
    # Card definitions are `card("Name")`; basic lands are `basicLand("Plains")`.
    names = r'(?:card|basicLand)\("([^"]+)"\)'
    sources = ["-g", "*.kt", "-g", "!**/tests/**", os.path.join(repo, "mtg-sets")]
    out = subprocess.run(
        ["rg", "-o", "--no-filename", names, "-r", "$1", *sources],
        capture_output=True, text=True, check=True,
    ).stdout

    # Attractions have their own deck; the engine throws on one in a library.
    attractions = subprocess.run(
        ["rg", "-l", r'typeLine = "[^"]*\bAttraction\b', *sources],
        capture_output=True, text=True,
    ).stdout.splitlines()
    excluded = set()

    for path in attractions:
        with open(path, encoding="utf-8") as fp:
            excluded.update(re.findall(names, fp.read()))

    return {line for line in out.splitlines() if line} - excluded


def read_decks(dck_dir: str) -> dict:
    """deck name -> ordered unique card names, from Forge .dck files."""
    decks = {}
    for path in sorted(glob.glob(os.path.join(dck_dir, "*.dck"))):
        name, section, cards = os.path.basename(path), None, []
        with open(path, encoding="utf-8") as fp:
            for line in fp:
                line = line.rstrip("\n")
                if line.startswith("Name="):
                    name = line[5:].strip()
                elif line.startswith("["):
                    section = line.strip("[]").lower()
                elif section in ("main", "sideboard") and line.strip():
                    m = re.match(r"^\d+\s+(.*)$", line.strip())
                    if m:
                        cards.append(m.group(1).strip())
        decks[name or path] = list(dict.fromkeys(cards))
    return decks


def match_candidates(card_name: str) -> list:
    """Names the engine may legally use for one printed card."""
    names = [card_name]
    if "//" in card_name:
        names += [face.strip() for face in card_name.split("//") if face.strip()]
    return names


def missing_cards(pool: dict, have: set) -> dict:
    """deck -> list of needed card names the engine lacks."""
    gaps = {}
    for deck, cards in pool.items():
        gaps[deck] = [c for c in cards if not any(n in have for n in match_candidates(c))]
    return gaps


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--argentum", default=None,
                    help="engine checkout to measure; default comes from tools/argentum_target.py")
    ap.add_argument("--decks", default=os.path.join(root, "deck_database", "dck"))
    ap.add_argument("--json", dest="json_out", help="Also write a machine-readable report")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    engine = argentum_target.resolve(args.argentum, "argentum_coverage.py")
    have = implemented_names(engine)
    pool = read_decks(args.decks)
    gaps = missing_cards(pool, have)

    needed = {c for cards in pool.values() for c in cards}
    lacking = {c for cs in gaps.values() for c in cs}
    covered = len(needed) - len(lacking)

    if not args.quiet:
        print(f"engine card names on disk : {len(have)}")
        print(f"distinct cards in our pool: {len(needed)}")
        print(f"implemented               : {covered} ({100*covered/len(needed):.1f}%)")
        print(f"missing                   : {len(lacking)}\n")
        for deck in sorted(gaps, key=lambda d: (len(gaps[d]) / len(pool[d]), d)):
            cs, miss = pool[deck], gaps[deck]
            print(f"{100*(1-len(miss)/len(cs)):5.1f}%  {len(cs)-len(miss):3d}/{len(cs):3d}  {deck}")
            if miss:
                print("        MISSING: " + "; ".join(miss))
        if lacking:
            print("\n=== distinct missing cards ===")
            freq = defaultdict(int)
            for cs in gaps.values():
                for c in cs:
                    freq[c] += 1
            for card in sorted(lacking, key=lambda c: (-freq[c], c)):
                print(f"  {freq[card]:2d} decks  {card}")

    if args.json_out:
        with open(args.json_out, "w") as fp:
            json.dump({
                "engine_card_names": len(have),
                "pool_distinct_cards": len(needed),
                "implemented": covered,
                "missing": sorted(lacking),
                "missing_by_deck": {d: cs for d, cs in gaps.items() if cs},
            }, fp, indent=2, sort_keys=True)

    return 0 if not lacking else 1


if __name__ == "__main__":
    sys.exit(main())
