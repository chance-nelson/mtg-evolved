#!/usr/bin/env python3
"""Audit the structural truth of docs/CARD-IMPLEMENTATION-PLAN.md.

The plan is used by later agent work, so every path, link, table, citation, and per-card row it
contains has to hold up. This tool checks the claims that a prose review cannot:

  links      every relative link resolves; every #anchor exists in its target
  tables     every Markdown table is rectangular, splitting only on unescaped pipes (a cell that
             contains a literal `|` must escape it, or the row silently gains a column)
  citations  every cited file exists, and every cited line number is within that file. Two styles
             are read: `File.kt`:123 and `File.kt:123-145`. The second style is easy to forget —
             a checker that reads only the first reports "0 citations, 0 problems" while the plan
             is full of citations, which is a vacuous pass, not a clean one.
  coverage   every card the coverage report says is missing is named in the plan, has a row in the
             §5 batch tables, has a non-empty Test decision, and has an Appendix A evidence row

Precedent counts are deliberately NOT checked here: tools/argentum_precedents.py owns them, and two
tools measuring the same claim is two chances to disagree.

Usage:
    python3 tools/argentum_doc_audit.py [--doc docs/CARD-IMPLEMENTATION-PLAN.md]
                                        [--argentum ../argentum-engine]
Exit 0 means every check passed. Any finding is printed with enough context to fix it.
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
DEFAULT_DOC = REPO / "docs/CARD-IMPLEMENTATION-PLAN.md"
DEFAULT_ARGENTUM = (REPO / "../argentum-engine").resolve()

CITED_SUFFIXES = r"(?:kt|kts|py|md|json|tsv|sh|lock|toml|yaml|yml)"
# A cited file, with line numbers either inside the closing backtick or immediately after it.
CITE_RE = re.compile(
    rf"`([A-Za-z0-9_.\-\/]+\.{CITED_SUFFIXES})(?::(\d{{1,4}})(?:-(\d{{1,4}}))?)?`"
    r'(?::(\d{{1,4}})(?:-(\d{{1,4}}))?)?'
)
LINK_RE = re.compile(r'\[([^\]]+)\]\(([^)#\s]+)(#[^)]*)?\)')
SEPARATOR_CELL = re.compile(r'\|[\s:\-\|]+\|')
HEADING_RE = re.compile(r'^(#{1,6})\s+(.*)$', re.M)

# Paths the plan cites *as absent on purpose*: one is the wrong name an earlier version of our own
# tool looked for, the other is the run ledger the plan tells the operator to create at Phase 0.
# The citation check must not treat a documented absence as a missing file.
INTENTIONALLY_ABSENT = {
    'CON.json',  # the plan explains the engine names this golden CON_.json instead
    '.claude/loop-runs/ougi-pool-cards.md',  # created by Phase 0 step 0.1, does not exist yet
}


def slug(title: str) -> str:
    """GitHub-style anchor for a heading, matching how the plan's own links are written."""
    return re.sub(r'[^a-z0-9 -]', '', title.lower()).replace(' ', '-')


def cells(line: str) -> list[str]:
    r"""Split a table row on unescaped pipes only; `\|` inside a cell is content, not a delimiter."""
    return re.split(r'(?<!\\)\|', line)


def section(doc: str, *prefixes: str) -> tuple[int, int]:
    """Line range of the first section whose heading starts with one of `prefixes`.

    Ends at the next heading of the same level or shallower. Ending at *any* heading truncates a
    section at its first `###` subsection, which silently hides the tables this tool is meant to read.
    """
    lines = doc.split('\n')
    for i, l in enumerate(lines):
        if not any(l.startswith(p) for p in prefixes):
            continue
        level = len(HEADING_RE.match(l).group(1))
        for j in range(i + 1, len(lines)):
            m = HEADING_RE.match(lines[j])
            if m and len(m.group(1)) <= level:
                return i, j
        return i, len(lines)
    raise SystemExit(f"doc_audit: no section matching {prefixes}")


def check_links(doc: str, doc_path: Path) -> list[str]:
    bad = []
    for text, target, anchor in LINK_RE.findall(doc):
        if target.startswith(('http://', 'https://', 'mailto:')):
            continue
        f = (doc_path.parent / target).resolve()
        if not f.exists():
            bad.append(f"dead link: [{text}]({target}) -> {f}")
            continue
        if anchor:
            heads = [slug(m.group(2)) for m in HEADING_RE.finditer(f.read_text(errors='ignore'))]
            if anchor[1:].lower() not in heads:
                bad.append(f"dead anchor: ({target}{anchor}) — no such heading in {target}")
    return bad


def check_tables(doc: str) -> list[str]:
    bad, lines = [], doc.split('\n')
    i = 0
    while i < len(lines):
        if not lines[i].lstrip().startswith('|'):
            i += 1
            continue
        block, start = [], i
        while i < len(lines) and lines[i].lstrip().startswith('|'):
            block.append(lines[i])
            i += 1
        width = len(cells(block[0]))
        for offset, row in enumerate(block):
            found = len(cells(row))
            if found != width:
                bad.append(f"line {start + offset + 1}: row has {found} cells, header has {width}")
        if len(block) > 1 and not SEPARATOR_CELL.fullmatch(block[1].strip()):
            bad.append(f"line {start + 1}: table header has no separator row")
    return bad


def check_citations(doc: str, engine: Path, root: Path) -> tuple[list[str], int]:
    """Return (findings, number_of_citations_actually_parsed). A zero count is a tool bug, not a pass."""
    index: dict[str, Path] = {}

    def resolve(name: str) -> Path | None:
        direct = engine / name
        if direct.is_file():
            return direct
        local = root / name
        if local.is_file():
            return local
        if name not in index:
            base = Path(name).name
            hits = sorted(list(engine.rglob(base)) + list(root.rglob(base)))
            index[name] = hits[0] if hits else None
        return index[name]

    def lines_of(f: Path) -> int:
        return len(f.read_text(errors='ignore').split('\n'))

    bad, parsed = [], 0
    for path, a_in, b_in, a_after, b_after in CITE_RE.findall(doc):
        # The cited line is inside the backticks or immediately after them; read both styles.
        numbers = [int(n) for n in (a_in, b_in, a_after, b_after) if n]
        target = resolve(path)
        if target is None:
            if path not in INTENTIONALLY_ABSENT:
                bad.append(f"cited file not found anywhere: {path}")
            continue
        if not numbers:
            continue
        parsed += 1
        hi, total = max(numbers), lines_of(target)
        if hi > total:
            bad.append(f"cited line out of range: {path}:{hi} — file has {total} lines")
    return bad, parsed


def card_rows(doc: str, start: int, end: int) -> dict[str, list[str]]:
    """Parse the §5 batch tables into card -> cells, keeping the first row per card name."""
    rows: dict[str, list[str]] = {}
    for line in doc.split('\n')[start:end]:
        s = line.strip()
        if not s.startswith('|') or SEPARATOR_CELL.fullmatch(s):
            continue
        cs = [c.strip() for c in cells(s)[1:-1]]
        if len(cs) < 4 or cs[0] in ('Card', 'Batch'):
            continue
        rows.setdefault(cs[0], cs)
    return rows


def check_coverage(doc: str, root: Path) -> list[str]:
    report = root / "reports/argentum-coverage.json"
    if not report.is_file():
        return [f"missing coverage report: {report} — run tools/argentum_coverage.py"]
    data = json.loads(report.read_text())
    entries = data.get('missing') or data.get('missing_cards') or []
    missing = [e['name'] if isinstance(e, dict) else e for e in entries]
    if not missing:
        return ["coverage report lists no missing cards; if the pool is complete, delete the plan's "
                "remaining-work sections rather than leaving them to rot"]

    bad: list[str] = []
    lines = doc.split('\n')
    s5, e5 = section(doc, '## 5.')
    sa, ea = section(doc, '## Appendix A —')
    rows = card_rows(doc, s5, e5)
    appendix = '\n'.join(lines[sa:ea])
    for name in missing:
        if name not in doc:
            bad.append(f"missing card not named in the plan: {name}")
            continue
        row = rows.get(name)
        if row is None:
            bad.append(f"missing card has no §5 batch row: {name}")
        elif not row[-1] or row[-1] in ('—', 'TBD', 'todo'):
            bad.append(f"§5 row has no Test decision: {name}")
        if name not in appendix:
            bad.append(f"missing card has no Appendix A evidence row: {name}")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[1] if __doc__ else None)
    ap.add_argument('--doc', default=str(DEFAULT_DOC))
    ap.add_argument('--argentum', default=None,
                    help='engine checkout to measure; default comes from tools/argentum_target.py')
    ap.add_argument('--coverage', default=None, help="coverage JSON (default reports/argentum-coverage.json)")
    args = ap.parse_args()

    doc_path = Path(args.doc).resolve()
    engine = Path(argentum_target.resolve(args.argentum, "argentum_doc_audit.py"))
    root = REPO
    if args.coverage:
        (root / "reports").mkdir(parents=True, exist_ok=True)
        subprocess.run(['cp', args.coverage, str(root / "reports/argentum-coverage.json")], check=True)
    if not doc_path.is_file():
        print(f"doc_audit: no such file: {doc_path}", file=sys.stderr)
        return 2
    if not engine.is_dir():
        print(f"doc_audit: no such engine checkout: {engine}", file=sys.stderr)
        return 2

    doc = doc_path.read_text()
    findings: list[str] = []
    findings += check_links(doc, doc_path)
    findings += check_tables(doc)
    cite_findings, parsed = check_citations(doc, engine, root)
    findings += cite_findings
    findings += check_coverage(doc, root)

    counts = {
        'links': len(LINK_RE.findall(doc)),
        'citations parsed': parsed,
        'findings': len(findings),
    }
    print("  ".join(f"{k}: {v}" for k, v in counts.items()))
    if parsed == 0:
        print("PROBLEM: parsed zero citations; the checker cannot match what the plan writes")
        return 1
    for f in findings:
        print("PROBLEM:", f)
    if findings:
        return 1
    print("plan structure is sound")
    return 0


if __name__ == '__main__':
    sys.exit(main())
