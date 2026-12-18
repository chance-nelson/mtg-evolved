#!/usr/bin/env python3
"""Three-tier generation-0 seeding (PLAN.md §2).

Pure random 60-card decks score near zero against tuned lists, giving the
evolution no gradient. Seeding instead draws gen 0 from three tiers, all
returning spell-only ``SpellGenome``s (the mana solver supplies the base later):

  1. **Perturbed archetype shells** (~30%) — an existing playable list with
     12-16 spell slots high-temperature vector-mutated, diversifying card
     choice while keeping the shell recognisable.
  2. **Vector-cluster anchors** (~50%) — lock a colour identity around an
     anchor card, fill with its vector neighbours plus colour staples
     (edhrecRank), under a bell curve peaking at mana value 2.
  3. **Curve-constrained random walks** (~20%) — sample 1-2 colour cards
     weighted by baseline playability under hard curve quotas.

Everything is a pure function of ``card_meta`` (Scryfall fields including
``edhrecRank``), an optional ``CardGraph``, and an ``rng`` — so seeding is
hermetically testable and reproducible from a seed. No engine, no I/O.
"""

from __future__ import annotations

import random

from deck_ga import norm_name
from mana_solver import COLORS, SpellGenome

#: PLAN.md §2 tier-3 curve quotas: mana-value bucket -> (min, max) spell slots.
CURVE_QUOTAS = {1: (8, 12), 2: (12, 16), 3: (8, 10), 4: (4, 6)}
#: Tier-2 bell curve peaking at MV2.
BELL_QUOTAS = {1: (8, 12), 2: (14, 18), 3: (6, 10), 4: (2, 6)}


# ── card predicates + pool ──────────────────────────────────────────────────

def _is_playable(card: str, card_meta: dict[str, dict]) -> bool:
    """A non-land card with a playability rank (sampleable as a staple)."""
    meta = card_meta.get(card) or {}
    if "Land" in (meta.get("types") or []):
        return False
    return meta.get("edhrecRank") is not None


def _card_colors(card: str, card_meta: dict[str, dict]) -> frozenset:
    meta = card_meta.get(card) or {}
    return frozenset(c for c in (meta.get("colorIdentity") or []) if c in COLORS)


def _build_pool(card_meta: dict[str, dict]) -> dict[int, list[tuple[str, frozenset, int]]]:
    """Mana-value bucket (1, 2, 3, 4+) -> [(card, colours, edhrecRank)], best
    rank first. Only playable (ranked, non-land) cards enter the pool."""
    pool: dict[int, list[tuple[str, frozenset, int]]] = {1: [], 2: [], 3: [], 4: []}
    for card, meta in card_meta.items():
        if not _is_playable(card, card_meta):
            continue
        colors = _card_colors(card, card_meta)
        mv = meta.get("manaValue")
        mv = int(mv) if mv is not None else 0
        bucket = 4 if mv >= 4 else max(1, mv)
        pool[bucket].append((card, colors, int(meta["edhrecRank"])))
    for bucket in pool:
        pool[bucket].sort(key=lambda x: x[2])
    return pool


def _sample_bucket(pool, mv, colors, rng, max_copies, counts, target):
    """Add up to `target` copies within `colors` from MV bucket `mv`, weighted
    toward low edhrecRank (playable), respecting the per-card copy cap."""
    cands = [(card, 1.0 / (rank + 1)) for (card, cd, rank) in pool[mv] if cd <= colors]
    if not cands:
        return
    cards = [c for c, _ in cands]
    weights = [w for _, w in cands]
    added = attempts = 0
    while added < target and attempts < target * 30:
        attempts += 1
        card = rng.choices(cards, weights=weights, k=1)[0]
        if counts.get(card, 0) < max_copies:
            counts[card] = counts.get(card, 0) + 1
            added += 1


# ── tier 3: curve-constrained random walk ───────────────────────────────────

def _tier3_walk(pool, rng, max_copies=4, quotas=None):
    """Curve-constrained random walk in 1-2 colours (PLAN.md §2 tier 3)."""
    k = rng.choice([1, 1, 2])  # bias toward mono- / paired-colour decks
    colors = frozenset(rng.sample(COLORS, k))
    counts: dict[str, int] = {}
    for mv, (lo, hi) in (quotas or CURVE_QUOTAS).items():
        _sample_bucket(pool, mv, colors, rng, max_copies, counts, rng.randint(lo, hi))
    return SpellGenome(counts), colors


# ── tier 2: vector-cluster anchor ───────────────────────────────────────────

def _tier2_anchor(pool, graph, card_meta, rng, max_copies=4):
    """Vector-cluster anchor seed (PLAN.md §2 tier 2): lock a colour identity
    around an anchor card, seed the curve with the anchor's vector neighbours
    (synergy) plus colour staples, under a bell curve peaking at MV2."""
    anchors = [c for c in card_meta
               if _is_playable(c, card_meta) and _card_colors(c, card_meta)]
    if not anchors:
        return _tier3_walk(pool, rng, max_copies, BELL_QUOTAS)
    anchor = rng.choice(anchors)
    identity = _card_colors(anchor, card_meta)
    # A mono-colour anchor may splash a second colour for synergy reach.
    colors = set(identity)
    if len(colors) == 1 and rng.random() < 0.4:
        colors.add(rng.choice([c for c in COLORS if c not in colors]))
    colors = frozenset(colors)

    counts: dict[str, int] = {anchor: 1}
    # Synergy: the anchor's vector neighbours that fit the identity. The sweep
    # is bounded: a budget-1.0 neighbourhood on a full card graph is thousands
    # of cards, and adding every one produced 6k-28k-card runaway decks (run
    # 22 gen 0). Cap both the number of neighbours scanned and the synergy mass.
    synergy_cap, max_scan = 16, 400
    synergy = scanned = 0
    if graph is not None:
        for nstem in graph.neighbors(norm_name(anchor), 1.0):
            if synergy >= synergy_cap or scanned >= max_scan:
                break
            scanned += 1
            name = graph.name_for_stem(nstem)
            if (name != anchor and _is_playable(name, card_meta)
                    and _card_colors(name, card_meta) <= colors
                    and counts.get(name, 0) < max_copies):
                counts[name] = counts.get(name, 0) + 1
                synergy += 1
    # Curve fill with staples (edhrecRank-weighted) under the bell curve, capped
    # so the genome stays well-formed: build_60 targets 33-42 spells and never
    # trims, so the total must stay near the walk's 32-44 or the deck overshoots
    # 60 cards (and starves for lands).
    spell_budget = 44
    for mv, (lo, hi) in BELL_QUOTAS.items():
        remaining = spell_budget - sum(counts.values())
        if remaining <= 0:
            break
        _sample_bucket(pool, mv, colors, rng, max_copies, counts,
                       min(rng.randint(lo, hi), remaining))
    return SpellGenome(counts), colors


# ── tier 1: perturbed archetype shell ───────────────────────────────────────

def _tier1_shell(seed_genome, graph, card_meta, rng, max_copies=4, budget=1.3):
    """Perturbed archetype shell (PLAN.md §2 tier 1): high-temperature-mutate
    12-16 spell slots of an existing genome with distant vector neighbours."""
    counts = dict(seed_genome.counts)
    if not counts or graph is None:
        return SpellGenome(counts)
    for _ in range(rng.randint(12, 16)):
        card = rng.choice(list(counts))
        options = [graph.name_for_stem(s) for s in graph.neighbors(norm_name(card), budget)]
        options = [n for n in options
                   if n != card and _is_playable(n, card_meta)
                   and counts.get(n, 0) < max_copies]
        if not options:
            continue
        new = rng.choice(options)
        counts[card] -= 1
        if counts[card] == 0:
            del counts[card]
        counts[new] = counts.get(new, 0) + 1
    return SpellGenome(counts)


# ── orchestration ───────────────────────────────────────────────────────────

def tier_counts(n: int, tier_mix=(0.30, 0.50, 0.20)) -> tuple[int, int, int]:
    """How many shells / anchors / walks an `n`-genome batch holds."""
    n1 = int(round(n * tier_mix[0]))
    n2 = int(round(n * tier_mix[1]))
    return n1, n2, n - n1 - n2


def generate_seeds(n: int, card_meta: dict[str, dict], graph,
                   rng: random.Random, seed_genomes: list[SpellGenome] | None = None,
                   tier_mix=(0.30, 0.50, 0.20), max_copies: int = 4,
                   allowed: set[str] | None = None
                   ) -> list[tuple[SpellGenome, str]]:
    """Generate `n` gen-0 ``(SpellGenome, tier)`` pairs across the three tiers.

    `seed_genomes` are the existing playable lists tier 1 perturbs (when empty,
    shell slots fall back to curve-constrained walks). The result is shuffled,
    so tier order carries no meaning; the labels let a caller audit the mix.
    Reproducible under `rng`.

    `allowed`, when given, restricts seeding to those card names. The C2 passes
    the engine's implemented set: atomic_cards.json holds ~12k cards the engine
    cannot play (including malformed ``X // X`` duplicate-face DFC names), and a
    deck containing any of them fails to load in the engine, so every game it
    appears in fails (run 23 gen 0: 174 of 250 candidates, 6,016 units).
    """
    if allowed is not None:
        card_meta = {c: m for c, m in card_meta.items() if c in allowed}
    pool = _build_pool(card_meta)
    if not any(pool[b] for b in pool):
        # An empty pool means every tier-2/3 seed degenerates to an empty
        # spell genome -> build_60 fills it with basic lands. Fail loudly at
        # epoch creation instead of silently seeding junk decks.
        raise ValueError(
            "seeding found no playable cards: card_meta carries no edhrecRank "
            "(check load_card_meta's field extraction and the card database)")
    seed_genomes = seed_genomes or []
    n1, n2, n3 = tier_counts(n, tier_mix)
    out: list[tuple[SpellGenome, str]] = []
    for i in range(n1):
        if seed_genomes:
            out.append((_tier1_shell(seed_genomes[i % len(seed_genomes)],
                                     graph, card_meta, rng, max_copies), "shell"))
        else:
            g, _ = _tier3_walk(pool, rng, max_copies)
            out.append((g, "shell"))
    for _ in range(n2):
        g, _ = _tier2_anchor(pool, graph, card_meta, rng, max_copies)
        out.append((g, "anchor"))
    for _ in range(n3):
        g, _ = _tier3_walk(pool, rng, max_copies)
        out.append((g, "walk"))
    rng.shuffle(out)
    return out