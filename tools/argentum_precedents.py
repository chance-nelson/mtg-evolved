#!/usr/bin/env python3
"""Measure how much precedent exists in the engine for each mechanic the plan needs.

`docs/CARD-IMPLEMENTATION-PLAN.md` quotes counts like "283 `surveil`". Every one of those numbers is
a claim about the current engine tree, so every one must be reproducible from one command. This tool
is the only place the phrases live, and `--check-doc` fails if the plan and the engine disagree:

    python3 tools/argentum_precedents.py                       # measure everything
    python3 tools/argentum_precedents.py --check-doc docs/CARD-IMPLEMENTATION-PLAN.md
    python3 tools/argentum_precedents.py --json reports/engine-precedents.json

Two rules the whole design follows:

**Count card files, not mentions.** Every number here is a count of DISTINCT CARD FILES. "525
references to 0/0 tokens" would be a different and useless number: a card in the pool twice is still
one precedent, and one card that mentions a mechanic three times is still one precedent.

**Scope is card definitions, never the whole tree.** Card definitions only
(`**/definitions/**/cards/*.kt`), so tests, tokens, the 3D viewer and the SDK cannot inflate a
count. A few probes ask a question about the SDK instead — "does the primitive itself exist" — and
those use scope `sdk`; the plan must say so in the sentence that quotes them, because an SDK file
count is not a precedent count.

A count is not a difficulty score. `draw` is in a quarter of the corpus and tells you nothing;
`random-discard` in 1 file tells you a lot. The number only earns its place when it is small, and
the plan's Appendix A says which rows are decision-driving.

The key (the dict key) is the word the plan must write in backticks right after the number, so the
checker can tie a quoted number to a measurement. Keep the plan's phrasing "<N> `<key>`" — that is
what makes the claim checkable. Do not paraphrase a key.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

import argentum_target

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_ARGENTUM = (REPO / "../argentum-engine").resolve()

CARD_GLOB = "**/definitions/**/cards/*.kt"
SCOPES = {"cards": "mtg-sets", "sdk": "mtg-sdk/src/main/kotlin", "sdktest": "mtg-sdk/src/test",
          "rules": "rules-engine/src/main/kotlin"}

# key -> (scope, pattern, what the number means)
PROBES: dict[str, tuple[str, str, str]] = {
    # --- keywords and ability words, counted by the word itself ---
    "surveil": ("cards", r"\bsurveil", "Surveil keyword or its trigger"),
    "delirium": ("cards", r"\bdelirium\b", "Delirium ability word"),
    "evoke": ("cards", r"\bevoke", "Evoke alternative cost"),
    "converge": ("cards", r"\bconverge", "Converge ability word"),
    "affinity": ("cards", r"\baffinity", "Affinity for artifacts"),
    "landcycling": ("cards", r"\blandcycling", "Landcycling cycling variant"),
    "cycling": ("cards", r"\bcycling", "Any cycling variant"),
    "kicker": ("cards", r"\bkicker", "Kicker or multi-kicker"),
    "domain": ("cards", r"\bdomain\b", "Domain ability word"),
    "mill": ("cards", r"\bmill", "Mill"),
    "annihilator": ("cards", r"\bannihilator", "Annihilator triggered ability"),
    "living-weapon": ("cards", r"\bliving weapon", "Living weapon"),
    "metalcraft": ("cards", r"\bmetalcraft", "Metalcraft ability word"),
    "flashback": ("cards", r"\bflashback", "Flashback"),
    "overload": ("cards", r"\boverload", "Overload alternative cost"),
    "landfall": ("cards", r"\blandfall", "Landfall"),
    "delve": ("cards", r"\bdelve", "Delve"),
    "trapdown": ("cards", r"\btrapdown", "Trapdown as a named state"),
    "explore": ("cards", r"Effects\.Explore\(", "The explore effect"),

    # --- mechanics named by the SDK symbol, not by rules text ---
    "incarnate-keyword": ("cards", r"Keyword\.INCARNATE", "Any card using an incarnate keyword symbol"),
    "self-alternative-cost": ("cards", r"SelfAlternativeCost\(", "An alternative cost declared on a spell itself"),
    "cost-gating": ("cards", r"CostGating\.OnlyIf", "A cost or ability gated on a Condition"),
    "library-search-condition-sdk": ("sdk", r"SearchedLibrary|SearchesLibraryThisTurn|LibrarySearchedThisTurn",
                                     "A Condition reading whether a library was searched (absent = must be written)"),
    "library-search-state-rules": ("rules", r"SearchedLibraryThisTurn|LibrarySearchedThisTurn|SearchesLibraryThisTurn",
                                    "Turn-history state recording a library search (empty = must be written)"),
    "grant-flashback": ("cards", r"GrantFlashback", "Cards granting flashback"),
    "base-pt-setter": ("cards", r"SetBasePowerToughness", "Base power/toughness setters"),
    "power-read": ("cards", r"target[^.]{0,30}\.power|PowerOf", "Reading a creature's power"),
    "put-onto-battlefield": ("cards", r"PutOntoBattlefield", "Putting a card onto the battlefield"),
    "put-land-battlefield": ("cards", r"puts? a land card[^.]{0,40}onto the battlefield|PutOntoBattlefield.*Land",
                             "Putting a land card onto the battlefield"),
    "draw-cards": ("cards", r"DrawCards\(", "Drawing cards"),
    "counter-spell": ("cards", r"CounterSpell", "Countering a spell"),
    "counter-unless-spell": ("cards", r"counter(ing)? (that|the) spell", "Countering on a payment or condition"),
    "pay-life": ("cards", r"PayLife|pays? [0-9{][^.]{0,10}life", "Paying life"),
    "hybrid-mana": ("cards", r"\{[WUBRG]/P\}", "Hybrid Phyrexian mana symbols"),
    "shuffle-library": ("cards", r"shuffles? (it|the|their|his|her|a|an|your) library", "Shuffling a library"),
    "shuffle-trigger": ("cards", r"shufflesLibrary", "Using the library-shuffle trigger"),
    "next-end-step": ("cards", r"at the beginning of the next", "A delayed trigger at the next something"),
    "search-library": ("cards", r"searchesLibrary", "Using the library-search trigger"),
    "zero-zero-token": ("cards", r"creates?[^.]{0,40}0/0", "Creating a 0/0 token"),
    "end-step-sacrifice": ("cards", r"sacrifice[^.]{0,40}(at the beginning of the )?(next )?end step",
                           "Sacrificing at an end step"),
    "lose-all-abilities": ("cards", r"los(e|es) all (of (their|its) )?abilities", "Making a permanent lose abilities"),
    "must-attack": ("cards", r"must attack|attacks each combat if able", "Forcing a creature to attack"),
    "cant-be-countered": ("cards", r"can'?t be countered", "Cannot be countered"),
    "cant-be-targeted": ("cards", r"can'?t be targeted", "Cannot be targeted"),
    "choose-one": ("cards", r"choose one", "Choosing a mode"),
    "reveal-top-card": ("cards", r"reveals? the top card of (their|the|any|a) library",
                        "Revealing the top card of a library"),
    "reveal-until": ("cards", r"until you reveal", "Revealing until a card of a kind appears"),
    "reveal-hand": ("cards", r"reveals? (his|her|their|your) hand", "Revealing a hand"),
    "random-order": ("cards", r"in a random order", "Putting cards somewhere in a random order"),
    "random-discard": ("cards", r"randomly discards?", "Making a player discard at random"),
    "opponent-discard-trigger": ("cards", r"whenever an? opponent discards", "Triggering on an opponent's discard"),
    "reorder-library": ("cards", r"PutOnTopOrBottomOfLibrary|PutOnTopOfLibrary|PutOnBottomOfLibrary",
                        "Moving library tops and bottoms"),
    "graveyard-exile": ("cards", r"exile.*graveyard", "Exiling from a graveyard"),
    "graveyard-sweep": ("cards", r"exile(s|d)? (all|each|every)[^.]{0,30}graveyard", "Emptying a graveyard"),
    "graveyard-count-read": ("cards", r"cardsInYourGraveyard", "Reading how many cards are in a graveyard"),
    "graveyard-size-gate": ("cards", r"Conditions\.CardsInGraveyardAtLeast",
                            "A cost or effect gated on a graveyard's size"),
    "graveyard-replacement": ("cards", r"would be put into (a|an|the|their|your) graveyard",
                              "Replacement effects watching a graveyard"),
    "graveyard-from-anywhere": ("cards", r"put into a graveyard from anywhere", "Triggering on any graveyard arrival"),
    "leave-bf-to-graveyard": ("cards", r"put into a graveyard from the battlefield",
                              "Triggering on a permanent's own graveyard arrival"),
    "damage-replacement": ("cards", r"damage[^.]{0,60}instead|instead[^.]{0,60}damage", "Redirecting damage"),
    "colorless-spent": ("cards", r"colorless[^.]{0,40}spent|spent[^.]{0,40}colorless", "Reading colourless mana spent"),
    "colors-of-mana-spent": ("cards", r"colorsOfManaSpent", "Reading how many colours of mana were spent"),
    "timed-protection": ("cards", r"protection[^.]{0,50}(until|end of turn)", "Protection with a duration"),
    "protection-from-color": ("cards", r"protection from", "Any protection ability"),
    "protection-each-color": ("cards", r"protection from each colou?r", "Protection from every colour at once"),
    "protection-color-choice": ("cards", r"protection from the colou?r of your choice",
                                "Protection from a colour chosen on resolution"),

    # --- SDK existence checks: these are NOT precedent counts ---
    "cost-floor-sdk": ("sdk", r"manaFloor|CostFloor|MinimumCost", "A cost floor anywhere in the SDK"),
    "mana-spent-sdk": ("sdk", r"coloredManaSpent|colorsOfManaSpent", "The mana-spent read in the SDK"),
    "flashback-sdk": ("sdk", r"GrantFlashback|Flashback", "Flashback support in the SDK"),
    "surveil-sdk": ("sdk", r"Surveil", "Surveil support in the SDK"),
}

SCOPE_DIRS = SCOPES


def count(pattern: str, scope: str, engine: Path) -> int:
    cmd = ["rg", "-li", "--pcre2", pattern, SCOPE_DIRS[scope]]
    if scope == "cards":
        cmd += ["--glob", CARD_GLOB]
    out = subprocess.run(cmd, cwd=engine, capture_output=True, text=True)
    return len(set(out.stdout.split()))


def measure(engine: Path) -> dict[str, dict]:
    return {
        k: {"scope": scope, "pattern": pat, "note": note, "card_files": count(pat, scope, engine)}
        for k, (scope, pat, note) in PROBES.items()
    }


def check_doc(path: Path, engine: Path) -> list[tuple[str, int, int]]:
    """Find every claimed count tied to a probe key and compare it to the engine.

    Matching is deliberately strict: a number immediately followed by a key, e.g. "283 `surveil`".
    A looser two-sided match reads "Affinity in 71 cards (…); landcycling in 39" as a claim that
    affinity is 39, which is a checker artifact and not worth chasing.

    The number must start a token. Without that rule, "`MH2` delve + delirium" reads as a claim that
    delve is 2, because the 2 in a set code sits right before the word.
    """
    text = path.read_text()
    actual = measure(engine)
    drift = []
    for key, info in actual.items():
        alt = key.replace("-", r"[\-\u2019' ]?")
        claimed = {int(m.group(1)) for m in re.finditer(rf"(?<![A-Za-z0-9/])(\d{{1,4}})\s+`?{alt}\b", text, re.I)}
        for n in sorted(claimed):
            if n != info["card_files"]:
                drift.append((key, n, info["card_files"]))
    return drift


# Words that look like a probe key in backticks but are not one, so they do not trip the reference
# check. Ordinary prose, identifiers, and file names all end up here legitimately.
KEY_LIKE_ALLOWLIST = {
    "cards", "card", "set", "sets", "sdk", "key", "keys", "scope", "note", "pattern", "meaning",
    "count", "counts", "files", "file", "rows", "row", "plan", "tool", "tools", "write", "check",
    "json", "list", "probes", "probe", "args", "argparse", "system", "subprocess", "string",
}


def check_references(path: Path) -> list[str]:
    """Every backticked probe key the plan cites must be a key this tool actually measures.

    The plan's precedent column names keys instead of typing counts, so a renamed or deleted key
    would silently strand a reader. Catch that here rather than in review.
    """
    text = path.read_text()
    prose = text.split(END)[1] if END in text else text  # skip the generated table itself
    cited = set(re.findall(r"`([a-z][a-z0-9]*(?:-[a-z0-9]+)+)`", prose))
    unknown = sorted(
        k for k in cited
        if k not in PROBES and k not in KEY_LIKE_ALLOWLIST
        and not k.endswith((".kt", ".py", ".json", ".md"))
    )
    return [f"cited probe key with no measurement: {k}" for k in unknown]


BEGIN = "<!-- BEGIN GENERATED PRECEDENTS — tools/argentum_precedents.py --write -->"
END = "<!-- END GENERATED PRECEDENTS -->"


def render_block(engine: Path) -> str:
    """The one place the plan is allowed to carry a precedent number."""
    out = measure(engine)
    lines = [
        BEGIN,
        "Generated by `python3 tools/argentum_precedents.py --write`. Do not edit or quote these "
        "numbers by hand: re-run the tool instead. `--key <key>` prints a row's exact pattern.",
        "",
        "Counts are distinct card-definition files at the engine commit recorded in §2. They are "
        "corpus facts, not difficulty scores: a big count proves nothing on its own, a small one "
        "is the useful signal. `sdk` rows count SDK source files, which answers "
        "“does the primitive exist”, not “is there card precedent”.",
        "",
        "| Key | Files | Scope | What the number means |",
        "|---|---|---|---|",
    ]
    for k in sorted(out, key=lambda k: (out[k]["scope"], k)):
        info = out[k]
        lines.append(f"| `{k}` | {info['card_files']} | {info['scope']} | {info['note']} |")
    lines.append(END)
    return "\n".join(lines)


def write_block(path: Path, engine: Path) -> int:
    text = path.read_text()
    if BEGIN not in text or END not in text:
        sys.exit(f"{path} has no generated-precedents markers; add them where the table belongs")
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    updated = head + render_block(engine) + tail
    if updated == text:
        print("precedents table is current")
        return 0
    path.write_text(updated)
    print(f"updated the precedents table in {path.name}")
    return 0


def check_block(path: Path, engine: Path) -> list[str]:
    text = path.read_text()
    if BEGIN not in text or END not in text:
        return ["generated-precedents markers are missing"]
    head, rest = text.split(BEGIN, 1)
    _, tail = rest.split(END, 1)
    if head + render_block(engine) + tail == text:
        return []
    return ["the precedents table in the plan is stale — run tools/argentum_precedents.py --write"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--argentum", default=None,
                    help="engine checkout to measure; default comes from tools/argentum_target.py")
    ap.add_argument("--json", default="")
    ap.add_argument("--check-doc", default="", help="fail if the plan's counts do not match the engine")
    ap.add_argument("--write", default="", help="write the generated table into this document")
    ap.add_argument("--check", default="", help="fail if the table in this document is stale")
    ap.add_argument("--key", default="", help="print one measurement in full")
    args = ap.parse_args()
    engine = Path(argentum_target.resolve(args.argentum, "argentum_precedents.py"))
    if not engine.is_dir():
        sys.exit(f"No engine tree at {engine}")

    if args.write:
        return write_block(Path(args.write), engine)
    if args.check:
        bad = check_block(Path(args.check), engine)
        for b in bad:
            print(b)
        if not bad:
            print("precedents table is current")
        return 1 if bad else 0

    if args.check_doc:
        drift = check_doc(Path(args.check_doc), engine)
        stale = check_block(Path(args.check_doc), engine) + check_references(Path(args.check_doc))
        for s in stale:
            print(s)
        if not drift and not stale:
            print(f"plan counts match measurement ({len(PROBES)} probes registered)")
            return 0
        print(f"plan counts that do NOT match measurement: {len(drift)}")
        for key, claimed, now in drift:
            print(f"  {key:<26} plan says {claimed:>5}   measured {now:>5}   -> fix the plan or the probe")
        return 1

    if args.key:
        if args.key not in PROBES:
            sys.exit(f"unknown probe {args.key!r}; try --list")
        info = measure(engine)[args.key]
        print(f"{args.key}: {info['card_files']} files in scope {info['scope']}")
        print(f"  pattern: {info['pattern']}")
        print(f"  meaning: {info['note']}")
        return 0

    out = measure(engine)
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    for k in sorted(out):
        scope = out[k]["scope"]
        mark = "sdk" if scope != "cards" else "   "
        print(f"{out[k]['card_files']:>6}  [{mark}] {k:<26} {out[k]['note']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
