#!/usr/bin/env python3
"""Resolve which argentum-engine checkout the plan's checks measure.

The plan's checks compare generated blocks against a live engine tree, so the tree a tool
picks is part of the measurement. Each tool hardcoded `../argentum-engine`, which held
until the plan's own step 0.1 moved unmerged work onto a branch and left the shared
checkout clean at `origin/main` (docs/CARD-IMPLEMENTATION-PLAN.md §4). From then on the
default path measures a tree that no longer holds the cards §2 describes, so a plan that
is true prints `stale` — and a check that is wrong in the same direction every time is a
check nobody can trust.

Resolution order, first hit wins:

  1. the `--engine` / `--argentum` flag, when the caller passed one;
  2. `$ARGENTUM_ENGINE`, for a one-off check in one shell;
  3. `reports/engine-checkout`, a one-line pointer naming the checkout that holds the
     pool work. This is the auditable answer to "which tree did the plan measure?";
  4. `../argentum-engine`.

A pointer is a temporary state, not a setting. Delete `reports/engine-checkout` once the
branch it names merges and `git pull` brings the shared checkout up to date: then the
default is correct again, and the file's absence is the proof. Every tool prints the tree
it measured, and why, when that tree is not the default — so a measurement can never be
read without knowing what it measured.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT = os.path.abspath(os.path.join(ROOT, "..", "argentum-engine"))
POINTER = os.path.join(ROOT, "reports", "engine-checkout")
ENV_VAR = "ARGENTUM_ENGINE"


def resolve(flag_value=None, tool="this tool"):
    """The engine checkout to measure. Never fails silently about which tree it chose."""
    if flag_value:
        chosen, why = str(flag_value), f"the {tool}'s flag"
    elif os.environ.get(ENV_VAR):
        chosen, why = os.environ[ENV_VAR], f"${ENV_VAR}"
    elif os.path.exists(POINTER):
        with open(POINTER, encoding="utf-8") as fp:
            head, _, note = fp.readline().partition("#")
        chosen = head.strip()
        # A pointer is repo data, so it resolves against the repo, not the caller's cwd.
        # A flag or `$ARGENTUM_ENGINE` is something a person typed, so those stay cwd-relative.
        if chosen and not os.path.isabs(chosen):
            chosen = os.path.join(ROOT, chosen)
        why = f"the pointer {os.path.relpath(POINTER, ROOT)}"
        if note.strip():
            why += f" ({note.strip()})"
    else:
        chosen, why = DEFAULT, None
    if not chosen:
        raise SystemExit(f"{tool}: empty engine path from {why}")
    path = os.path.abspath(os.path.expanduser(chosen))
    if not os.path.isdir(os.path.join(path, "mtg-sets")):
        raise SystemExit(f"{tool}: {path} (from {why}) has no mtg-sets/; is it an "
                         f"argentum-engine checkout?")
    if path != DEFAULT:
        print(f"measuring engine {path} — {why}", file=sys.stderr)
    return path
