#!/usr/bin/env python3
"""Deterministic mana-base solver + spell/land genome separation.

Implements the core architectural principle of PLAN.md: the genome is the
**spell slots only** (non-land cards as card->count), and a deterministic
**Mana-Base Solver** assembles the mana base as a post-mutation hook, so land
production is never randomly mutated. Pure functions over card metadata — no
engine, no vector DB, no I/O beyond an optional card-database read — so the
whole module is hermetically testable.

Pieces:
  - ``load_card_meta``      card name -> the Scryfall fields the solver reads.
  - ``parse_mana_cost``     "{2}{W}{B}" -> {"generic": 2, "W": 1, "B": 1}.
  - ``build_land_table``    parse every land's mana production from its oracle
                            text ("{T}: Add {W} or {B}", "enters tapped").
  - ``SpellGenome``         the spell-only genome (card -> count).
  - ``ManaBaseSolver``      land count from the curve (PLAN.md §4.3), colour-pip
                            demand weighted toward early turns, a greedy
                            dual/fetch/basic allocator that targets each colour's
                            demand share of the land budget, and a deterministic
                            castability score.

The solver never mutates the genome: the spell list is authoritative and the
land count is ``60 - len(spells)`` (the only assembly that keeps a 60-card deck
legal without inventing cards). The §4.3 land-count formula is implemented in
``land_count`` and drives ``castability`` — a genome whose curve implies a land
count far from the formula, or a mana base that under-sources a demanded
colour, is scored down. That score is the signal the static evaluation gate
(PLAN.md §3, Stage 0) consumes; no ML model is involved.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

#: The five colours and the basic land that produces each.
COLORS = ["W", "U", "B", "R", "G"]
COLOR_TO_BASIC = {"W": "Plains", "U": "Island", "B": "Swamp",
                  "R": "Mountain", "G": "Forest"}
BASIC_LANDS = list(COLOR_TO_BASIC.values()) + ["Wastes"]
BASIC_COLOR = {"Plains": "W", "Island": "U", "Swamp": "B",
               "Mountain": "R", "Forest": "G", "Wastes": "C"}


def _pip_weight(mana_value: float) -> float:
    """PLAN.md §4.3: early-turn pips matter most (hypergeometric turn 1-3
    colour requirements). A pip's weight depends on its spell's mana value."""
    if mana_value <= 1:
        return 2.5
    if mana_value <= 2:
        return 1.8
    if mana_value <= 3:
        return 1.3
    return 1.0


# ── card metadata ───────────────────────────────────────────────────────────

def load_card_meta(card_db_path: Path, names: set[str] | None = None) -> dict[str, dict]:
    """card name -> {manaCost, manaValue, types, subtypes, supertypes,
    colorIdentity, text, edhrecRank}. Reads the Scryfall-shaped
    atomic_cards.json (the ``data`` map of name -> [printings]); the first
    printing carries the fields we need. ``names`` restricts the result
    (None = every card). edhrecRank is required by seeding.py's playability
    filter — dropping it starves the seed pool (all-land gen-0 decks)."""
    doc = json.loads(Path(card_db_path).read_text())
    data = doc.get("data", doc)
    want = {"manaCost", "manaValue", "types", "subtypes", "supertypes",
            "colorIdentity", "text", "edhrecRank"}
    meta: dict[str, dict] = {}
    for name, printings in data.items():
        if names is not None and name not in names:
            continue
        if not printings:
            continue
        card = printings[0]
        meta[name] = {k: card.get(k) for k in want}
    return meta


def parse_mana_cost(mana_cost: str | None) -> dict[str, int]:
    """"{2}{W}{B}" -> {"generic": 2, "W": 1, "B": 1}. Hybrid/phhyrexian tokens
    ("2/W", "W/P") contribute their coloured symbol; X contributes nothing."""
    out: dict[str, int] = {"generic": 0}
    if not mana_cost:
        return out
    for token in re.findall(r"\{([^}]+)\}", mana_cost):
        token = token.strip()
        if token.isdigit():
            out["generic"] += int(token)
        elif token in COLORS:
            out[token] = out.get(token, 0) + 1
        elif "/" in token:
            for part in token.split("/"):
                part = part.strip()
                if part in COLORS:
                    out[part] = out.get(part, 0) + 1
        # "X" and friends contribute no colour demand.
    return out


# ── land table ──────────────────────────────────────────────────────────────

# The mana ability clause: "Add" then a run of {symbol}s possibly joined by
# "or" ("Add {B} or {G}"), stopping at the sentence/end-of-line boundary.
_ADD_CLAUSE = re.compile(r"Add\s+\{[0-9WUBRG]\}[^.\n]*", re.IGNORECASE)
_MANA_SYMBOL = re.compile(r"\{([0-9WUBRG])\}")
_ANY_COLOR = re.compile(r"add one mana of any color", re.IGNORECASE)


def build_land_table(card_meta: dict[str, dict]) -> dict[str, dict]:
    """Every land card -> {produces: set[str], enters_tapped: bool,
    is_basic: bool, subtypes: list}. ``produces`` holds colour letters (a
    colourless source yields "C"); "ANY" marks a land that makes any colour.
    Mana production is read from the oracle text, which is regular across the
    common land families; basics are also recoverable from their subtype."""
    table: dict[str, dict] = {}
    for name, card in card_meta.items():
        types = card.get("types") or []
        if "Land" not in types:
            continue
        text = card.get("text") or ""
        supertypes = card.get("supertypes") or []
        subtypes = card.get("subtypes") or []
        is_basic = "Basic" in supertypes

        produces: set[str] = set()
        clause = _ADD_CLAUSE.search(text)
        if clause:
            for sym in _MANA_SYMBOL.findall(clause.group(0)):
                sym = sym.upper()
                produces.add("C" if sym == "1" else sym)
        if not produces and _ANY_COLOR.search(text):
            produces.add("ANY")
        if not produces and is_basic:
            for st in subtypes:
                if st in BASIC_COLOR:
                    produces.add(BASIC_COLOR[st])

        table[name] = {
            "produces": produces,
            "enters_tapped": "enters tapped" in text.lower(),
            "is_basic": is_basic,
            "subtypes": list(subtypes),
        }
    return table


def load_land_table(path) -> dict[str, dict] | None:
    """Load a cached land table from disk; None on miss or corruption so the
    caller regenerates (PLAN.md §3.1: cache to reports/land_table.json,
    regenerate on miss)."""
    try:
        raw = json.loads(Path(path).read_text())
        return {name: {"produces": set(info.get("produces") or []),
                       "enters_tapped": bool(info.get("enters_tapped")),
                       "is_basic": bool(info.get("is_basic")),
                       "subtypes": list(info.get("subtypes") or [])}
                for name, info in raw.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def save_land_table(table: dict[str, dict], path) -> None:
    """Persist a land table; the ``produces`` sets become sorted lists."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: {"produces": sorted(info["produces"]),
                      "enters_tapped": info["enters_tapped"],
                      "is_basic": info["is_basic"],
                      "subtypes": info["subtypes"]}
               for name, info in table.items()}
    path.write_text(json.dumps(payload, sort_keys=True))


def get_or_build_land_table(card_meta: dict[str, dict], cache_path=None) -> dict[str, dict]:
    """``build_land_table`` with an optional on-disk cache. A cache write
    failure never breaks the caller — the in-memory table is the product; the
    file is a start-up optimisation."""
    if cache_path is not None:
        cached = load_land_table(cache_path)
        if cached is not None:
            return cached
    table = build_land_table(card_meta)
    if cache_path is not None:
        try:
            save_land_table(table, cache_path)
        except OSError:
            pass
    return table


def land_produces(land: str, land_table: dict[str, dict] | None) -> set[str]:
    """Colours a land produces (from a prebuilt land table); empty when the
    table is absent or the land is unknown (callers then fall back to basics)."""
    if not land_table:
        return set()
    return set(land_table.get(land, {}).get("produces", set())) & set(COLORS)


# ── the genome ──────────────────────────────────────────────────────────────

class SpellGenome:
    """The spell-only genome: non-land cards as card -> count, insertion
    ordered. Lands are never part of a genome — the solver supplies them."""

    __slots__ = ("counts",)

    def __init__(self, counts: dict[str, int]):
        self.counts = {c: n for c, n in counts.items() if n > 0}

    def total(self) -> int:
        return sum(self.counts.values())

    def clone(self) -> "SpellGenome":
        return SpellGenome(dict(self.counts))

    def cards(self) -> list[str]:
        return list(self.counts)

    @staticmethod
    def from_deck(counts: dict[str, int], lands: set[str]) -> "SpellGenome":
        """Extract the spell genome from a full 60-card deck (lands removed)."""
        return SpellGenome({c: n for c, n in counts.items() if c not in lands})


def spell_mana_value(card: str, card_meta: dict[str, dict]) -> float:
    """Mana value of a card (0.0 when the card is unknown to card_meta)."""
    mv = (card_meta.get(card) or {}).get("manaValue")
    return float(mv) if mv is not None else 0.0


def genome_identity(genome: "SpellGenome", card_meta: dict[str, dict]) -> set[str]:
    """Colour identity of a spell genome: the union of its cards' identities."""
    idt: set[str] = set()
    for card in genome.counts:
        for c in ((card_meta.get(card) or {}).get("colorIdentity") or []):
            if c in COLORS:
                idt.add(c)
    return idt


# ── the solver ──────────────────────────────────────────────────────────────

class ManaBaseSolver:
    """Assembles a legal 60-card deck from a spell genome.

    ``lands`` is the set of card names the engine treats as lands. ``max_copies``
    is the non-basic copy cap (4); basic lands are exempt. ``land_table`` (from
    ``build_land_table``) lets ``castability`` credit dual lands for the colours
    they produce; without it the colour check falls back to basics only.
    """

    def __init__(self, lands: set[str], max_copies: int = 4,
                 cheap_threshold_mv: float = 2.0,
                 land_table: dict[str, dict] | None = None):
        self.lands = set(lands)
        self.max_copies = max_copies
        self.cheap_threshold_mv = cheap_threshold_mv
        self.land_table = land_table

    # -- curve analysis ------------------------------------------------------

    def _spell_mv(self, card: str, card_meta: dict[str, dict]) -> float:
        meta = card_meta.get(card) or {}
        mv = meta.get("manaValue")
        return float(mv) if mv is not None else 0.0

    def avg_spell_mv(self, genome: SpellGenome, card_meta: dict[str, dict],
                     mv_cap: float = 6.0) -> float:
        """Copy-count-weighted mean spell mana value. Each card's contribution
        is capped at ``mv_cap`` (6) so a few high-MV bombs — or cost-reduced
        cards whose printed MV overstates their real cost (delve, affinity,
        convoke) — cannot single-handedly inflate the land target. In practice
        almost no-op: only 2 of 96 epoch-15 incumbents carry an MV>6 card."""
        total = genome.total()
        if not total:
            return 0.0
        weighted = sum(min(self._spell_mv(c, card_meta), mv_cap) * n
                       for c, n in genome.counts.items())
        return weighted / total

    def cheap_count(self, genome: SpellGenome, card_meta: dict[str, dict]) -> int:
        """Copies of low-cost spells — the smoothness signal that lets a deck
        run fewer lands. v1 proxy: every copy at or below the MV threshold
        (telemetry-based cantrip/ramp detection would refine this later)."""
        return sum(n for c, n in genome.counts.items()
                   if self._spell_mv(c, card_meta) <= self.cheap_threshold_mv)

    def land_count(self, genome: SpellGenome, card_meta: dict[str, dict]) -> int:
        """PLAN.md §4.3 target land count, clamped to the legal 18-27 band."""
        avg = self.avg_spell_mv(genome, card_meta)
        cheap = self.cheap_count(genome, card_meta)
        target = 16.0 + 3.14 * avg - 0.5 * cheap
        return max(18, min(27, round(target)))

    def color_demand(self, genome: SpellGenome, card_meta: dict[str, dict]) -> dict[str, float]:
        """Weighted coloured-pip demand per colour (PLAN.md §4.3 step 2)."""
        demand = {c: 0.0 for c in COLORS}
        for card, n in genome.counts.items():
            meta = card_meta.get(card) or {}
            pips = parse_mana_cost(meta.get("manaCost"))
            weight = _pip_weight(self._spell_mv(card, card_meta))
            for colour in COLORS:
                demand[colour] += pips.get(colour, 0) * weight * n
        return demand

    def color_identity(self, genome: SpellGenome, card_meta: dict[str, dict]) -> set[str]:
        identity: set[str] = set()
        for card in genome.counts:
            meta = card_meta.get(card) or {}
            for c in (meta.get("colorIdentity") or []):
                if c in COLORS:
                    identity.add(c)
        return identity

    # -- assembly ------------------------------------------------------------

    def build_60(self, genome: SpellGenome, card_meta: dict[str, dict],
                 land_pool: list[dict] | None = None) -> dict[str, int]:
        """Spell genome -> full deck counts (spells + allocated lands).

        A well-formed genome (33-42 spells, PLAN.md's range) yields a 60-card
        deck: land count ``60 - len(spells)``. The seed lists in deck_database
        run 61-75 cards, so a strict 60 would starve an oversized genome of
        mana; instead the deck grows to ``spells + target``, with the §4.3 land
        target scaled by the projected size so a 70-card deck gets
        proportionally more land. Lands are allocated by a greedy that targets
        each demanded colour's share of the land budget (``n_lands * demand
        share``): at each step it adds the legal land that covers the most
        remaining deficit, preferring untapped sources and dual/fetch lands from
        ``land_pool`` (each {name, produces:set, enters_tapped:bool}) over
        basics. Non-basic copy caps are respected; basics are exempt and always
        available, so the allocation always terminates at exactly ``n_lands``.
        """
        counts = dict(genome.counts)
        n_spells = genome.total()
        target_lands = self.land_count(genome, card_meta)
        projected = n_spells + target_lands
        scale = projected / 60.0 if projected > 60 else 1.0
        n_lands = max(60 - n_spells, round(target_lands * scale), 0)
        demand = self.color_demand(genome, card_meta)
        identity = self.color_identity(genome, card_meta)
        target_colours = [c for c in COLORS
                          if demand[c] > 0 and (not identity or c in identity)]
        if not target_colours:
            target_colours = list(COLORS)
        total_demand = sum(demand[c] for c in target_colours) or 1.0
        # Each colour's target source count: the land budget split by demand share.
        target = {c: n_lands * demand[c] / total_demand for c in target_colours}

        # Candidate lands: duals/fetches from the pool (restricted to colours the
        # deck demands and within its identity), then one basic per target colour.
        candidates: list[tuple[str, set[str], bool]] = []
        if land_pool:
            for l in land_pool:
                produces = set(l.get("produces", set())) & set(target_colours)
                if not produces:
                    continue
                if identity and not produces <= identity:
                    continue
                candidates.append((l["name"], produces, bool(l.get("enters_tapped"))))
        for c in target_colours:
            candidates.append((COLOR_TO_BASIC[c], {c}, False))

        # Remaining copy capacity per candidate: non-basic lands respect the
        # 4-copy cap, basics are exempt (so the allocation always terminates).
        capacity: dict[str, int] = {}
        for name, _produces, _tapped in candidates:
            if name in BASIC_LANDS:
                capacity[name] = n_lands + 1
            else:
                capacity[name] = max(0, self.max_copies - counts.get(name, 0))

        credit = {c: 0.0 for c in COLORS}
        remaining = n_lands
        while remaining > 0:
            best_name, best_produces, best_gain = None, None, 0.0
            for name, produces, tapped in candidates:
                if capacity.get(name, 0) <= 0:
                    continue
                deficit = sum(max(0.0, target[c] - credit[c]) for c in produces)
                gain = deficit if deficit > 0 else 0.001  # keep basics attractive to fill
                if tapped:
                    gain *= 0.7  # mild penalty: tapped lands hurt cheap decks most
                if gain > best_gain:
                    best_name, best_produces, best_gain = name, produces, gain
            if best_name is None:
                break  # every candidate capped (should not happen: basics are exempt)
            counts[best_name] = counts.get(best_name, 0) + 1
            capacity[best_name] -= 1
            for c in best_produces:
                credit[c] += 1.0
            remaining -= 1
        return counts

    # -- evaluation ----------------------------------------------------------

    def castability(self, counts: dict[str, int], card_meta: dict[str, dict],
                    genome: SpellGenome | None = None) -> float:
        """Deterministic 0..1 score: how castable this deck's spell base is
        given its mana base (PLAN.md §3 Stage 0, no ML). Two signals:
          - land-count fit: actual land count vs the §4.3 curve target;
          - colour sufficiency: whether each demanded colour has sources
            proportional to its demand share (basics plus, when a land table is
            available, duals that produce it).
        1.0 = on-curve and fully sourced; it falls as the base drifts off either.
        """
        spells = {c: n for c, n in counts.items() if c not in self.lands}
        n_lands = sum(n for c, n in counts.items() if c in self.lands)
        if genome is None:
            genome = SpellGenome(spells)
        target = self.land_count(genome, card_meta)
        # The formula is a *minimum* land estimate: enough lands to cast the
        # curve. Under-landed decks are penalised proportionally; over-landed
        # decks still cast, so they are not (a gate filters uncastable decks).
        land_fit = min(1.0, n_lands / target) if target > 0 else 1.0

        demand = self.color_demand(genome, card_meta)
        target_colours = [c for c in COLORS if demand[c] > 0]
        total_demand = sum(demand[c] for c in target_colours)
        if total_demand <= 0 or n_lands <= 0:
            colour_fit = 1.0
        else:
            sources = {c: 0.0 for c in COLORS}
            for land, n in counts.items():
                if land not in self.lands:
                    continue
                if land in BASIC_COLOR:
                    sources[BASIC_COLOR[land]] += n
                else:
                    for c in land_produces(land, self.land_table):
                        sources[c] += n
            # Demand-weighted, NOT multiplicative: each colour contributes its
            # share of the total demand, scaled by how well its sources cover
            # its expected share. A colour with no sources drags the score down
            # in proportion to its demand share instead of zeroing the deck —
            # validated against the 23 real decks (PLAN.md §9), where a ~90%
            # mono-green list with four off-colour cards scored 0.000 under the
            # multiplicative model.
            colour_fit = 0.0
            for c in target_colours:
                expected = n_lands * demand[c] / total_demand
                if expected <= 0 or sources[c] >= expected:
                    fit = 1.0
                else:
                    fit = max(0.0, sources[c] / expected)
                colour_fit += demand[c] * fit
            colour_fit /= total_demand
        # The two signals remain multiplicative: an off-colour base is
        # uncastable regardless of land count, and vice versa.
        return round(max(0.0, min(1.0, land_fit * colour_fit)), 4)


def castability_score(deck: dict[str, int], lands: set[str],
                      card_meta: dict[str, dict],
                      land_table: dict[str, dict] | None = None) -> float:
    """PLAN.md §3.1's named export: the Stage-0 static-gate score of a full
    deck (spells + lands). A thin wrapper over ``ManaBaseSolver.castability``
    so callers (the C2's static gate, tests) don't need a solver instance."""
    return ManaBaseSolver(lands, land_table=land_table).castability(deck, card_meta)