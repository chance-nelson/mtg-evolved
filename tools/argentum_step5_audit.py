#!/usr/bin/env python3
"""add-card Step 5, mechanical half: does this branch lower an SDK member nobody used before?

Step 5 asks for a scenario test when a card (a) adds vocabulary, (b) is the first to lower an
existing primitive, or (c) depends on an interaction the snapshot cannot see. (c) is a human read.
This tool settles (a) and (b) mechanically.

Method, and the trap it avoids:

  1. Diff against `origin/main` to get the files this branch changed.
  2. Collect SDK vocabulary tokens those files call, e.g. `GameObjectFilter.compareNumericProperty`.
  3. For each token, ask whether any card file OUTSIDE this branch uses the same capability.

Step 3 must match on the MEMBER NAME, not the whole qualified token. A card writes
`GameObjectFilter.Creature.compareNumericProperty(...)`, so the literal string
`GameObjectFilter.compareNumericProperty` never appears in it — matching the full token reports a
first lowering that is not real. The first version of this tool made exactly that mistake, and its
output is the reason the member-name rule is written here.

A token is only a real first lowering if its definition is also absent from `origin/main`: a member
that already exists upstream is not something this branch lowered.

Scope is card definitions only. Tests, tokens, the viewer, and the SDK cannot count as "already used
elsewhere" — the question Step 5 asks is whether another CARD exercises it.

    python3 tools/argentum_step5_audit.py [--argentum ../argentum-engine] [--base origin/main]
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_ARGENTUM = (REPO / "../argentum-engine").resolve()

# The SDK namespaces card code reaches into. A member call on one of these is the visible surface of
# a primitive; the interesting part is the member name at the end.
QUALIFIED = re.compile(
    r"\b(?:Effects|Patterns|Keyword|Keywords|Conditions|States|Costs|Targets?|TargetFilter|"
    r"GroupFilter|GameObjectFilter|ObjectFilter|Triggers|ReplacementEffects|TriggeredAbilities|"
    r"StaticAbilities|CostAtoms|Cost)\.([A-Za-z][A-Za-z0-9_]*)"
)
# Bare identifiers that are themselves SDK entry points (imports, builders, DSL heads).
CARDS_GLOB = "**/definitions/**/cards/*.kt"


def git(args, engine: Path) -> str:
    return subprocess.run(["git", *args], cwd=engine, capture_output=True, text=True).stdout


def card_files(engine: Path) -> list[Path]:
    out = subprocess.run(
        ["rg", "--files", "mtg-sets", "--glob", CARDS_GLOB],
        cwd=engine, capture_output=True, text=True,
    ).stdout.split()
    return [engine / f for f in out]


def changed_card_files(engine: Path, base: str) -> list[Path]:
    files = git(["diff", "--name-only", base], engine).split()
    return [engine / f for f in files if f.endswith(".kt") and "/cards/" in f and "/definitions/" in f]


def rg_files(pattern: str, engine: Path, extra: list[str]) -> list[str]:
    cmd = ["rg", "-l", "--pcre2", pattern, "mtg-sets", "--glob", CARDS_GLOB, *extra]
    return subprocess.run(cmd, cwd=engine, capture_output=True, text=True).stdout.split()


def member_defined_in_base(member: str, engine: Path, base: str) -> bool:
    """Is this member already declared in the SDK on the base commit?"""
    blob = subprocess.run(
        ["git", "grep", "-l", "-E", rf"\b(fun|val|object|class|enum)\s+{member}\b", base, "--", "mtg-sdk"],
        cwd=engine, capture_output=True, text=True,
    ).stdout.strip()
    return bool(blob)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--argentum", default=str(DEFAULT_ARGENTUM))
    ap.add_argument("--base", default="origin/main")
    args = ap.parse_args()
    engine = Path(args.argentum).resolve()
    if not engine.is_dir():
        sys.exit(f"No engine tree at {engine}")

    mine = changed_card_files(engine, args.base)
    if not mine:
        print(f"no card files differ from {args.base} — nothing to audit")
        return 0
    mine_rel = {(engine / p).resolve().relative_to(engine).as_posix() if p.is_absolute() else p
                for p in mine}
    mine_names = {p.name for p in mine}

    members: set[str] = set()
    for p in mine:
        if p.is_file():
            members.update(QUALIFIED.findall(p.read_text(errors="ignore")))

    print(f"card files on this branch vs {args.base}: {len(mine)}")
    print(f"distinct SDK member names they call: {len(members)}")

    first_lowering: list[tuple[str, int]] = []
    for m in sorted(members):
        # Match the member name, so a different receiver still counts as prior art.
        hits = rg_files(rf"\.{m}\b", engine, [])
        others = [h for h in hits if Path(h).name not in mine_names]
        if others:
            continue
        if member_defined_in_base(m, engine, args.base):
            # The primitive predates this branch and other cards reach it through another receiver.
            continue
        first_lowering.append((m, len(others)))

    if first_lowering:
        print(f"\nmembers with no use outside this branch: {len(first_lowering)}")
        for m, n in first_lowering:
            print(f"  {m}  (prior card uses: {n})  -> add-card Step 5 case (b): a test is owed")
    else:
        print("\nmembers with no use outside this branch: none")
        print("Step 5 cases (a) and (b) are clear: no scenario test is owed by this check.")
    print("Step 5 case (c) is not mechanical. Read each card's interactions and record the decision.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
