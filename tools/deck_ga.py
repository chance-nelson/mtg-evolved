#!/usr/bin/env python3
"""
Deck genetic-algorithm testbed: evolves 60-card decks against a fixed opponent
pool using the engine's match-series runner.

    python3 tools/deck_ga.py --generations 5 --population 8 --games 4

Each generation:
  1. writes the candidate decks as .dck files,
  2. evaluates every candidate against the fixed pool in ONE
     `just match-series-vs-pool` invocation — the engine's vs-pool mode seeds
     each game from the *pool deck alone*, so every candidate faces the same
     shuffled games and fitness differences are paired, not seed noise,
  3. ranks by fitness = (wins + 0.5 * draws) / games,
  4. keeps the elites and breeds the rest with the selected offspring
     criterion (--breed-strategy; see BREED_STRATEGIES — default
     elites-plus-crossover: crossover children of the top half, mutated).
     Mutation is a pure random walk over the card similarity graph
     (vectors/*.mtgvec, cosine distance): a card is replaced by a graph
     neighbour inside the distance budget. Deck size is fitness-driven: a deck
     may grow past --deck-size (its land count scaling with it at --land-ratio)
     when that wins more, and never shrinks below it. Colour identity drifts freely.

Artifacts land in runs/<timestamp>/: config.json, history.csv (one row per
candidate per generation), and per generation the candidate .dck files, the
raw series run directory, fitness.csv, and champion.dck. Every run also writes
into ONE tracking database — runs/ga.db by default (--db overrides): run
config, generations, candidates with deck contents + parentage + mutation
trail + fitness, per-game results, and champion changes. Query it with
tools/deck_ga_db.py.

Inputs it relies on (all existing repo pieces):
  - vectors/*.mtgvec              the card embedding graph (1056-d float32)
  - reports/scryfall-cache/oracle-cards.jsonl.gz   type lines (land detection)
  - the engine checkout (reports/engine-checkout) for `just match-series-vs-pool`
    and for the implemented-card list (tools/argentum_coverage.py)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import argentum_coverage  # noqa: E402
import argentum_target  # noqa: E402
import deck_ga_db  # noqa: E402
from mana_solver import (COLORS, SpellGenome, genome_identity,  # noqa: E402
                         parse_mana_cost, spell_mana_value)

BASIC_LANDS = ["Plains", "Island", "Swamp", "Mountain", "Forest", "Wastes"]


# ── name mapping ────────────────────────────────────────────────────────────

def norm_name(s: str) -> str:
    """Engine card name -> vector-file stem convention: ice cream kitty -> ice_cream_kitty."""
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


# ── the card graph ──────────────────────────────────────────────────────────

class CardGraph:
    """The .mtgvec embedding space, restricted to cards the engine implements.

    Neighbour search is a normalised dot product against the whole matrix
    (34k x 1056 floats = 146 MB, loaded once, cached as .npy). A "neighbour"
    is any implemented card within `budget` cosine distance.
    """

    def __init__(self, vectors_dir: Path, implemented: set[str], cache_path: Path | None = None,
                 dfc_map_path: Path | None = None):
        self.implemented = implemented
        self.stem_to_name: dict[str, str] = {}
        for name in sorted(implemented):
            self.stem_to_name.setdefault(norm_name(name), name)

        cache = cache_path if cache_path is not None else REPO / "reports" / "deck_ga_matrix.npy"
        names_file = cache.with_suffix(".names")
        if cache.is_file() and names_file.is_file():
            self.matrix = np.load(cache)
            self.stems = names_file.read_text().split("\n")
        else:
            self._load(vectors_dir, cache, names_file)

        # L2-normalise once; cosine distance = 1 - dot.
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1e-9
        self.unit = self.matrix / norms
        self.stem_index = {s: i for i, s in enumerate(self.stems)}
        # Stems that are both vectorised and engine-implemented — the only
        # legal mutation targets.
        self.valid_stems = sorted(set(self.stem_index) & set(self.stem_to_name))
        # Implemented DFC faces have no direct vector (the corpus stores them
        # under the full Scryfall name); this map lets neighbors() find them.
        self._dfc_face_to_full = self._load_dfc_face_map(dfc_map_path)
        self._neighbor_cache: dict[str, list[str]] = {}

    def _load(self, vectors_dir: Path, cache: Path, names_file: Path) -> None:
        stems, vecs = [], []
        dim = None
        for path in sorted(vectors_dir.glob("*.mtgvec")):
            vec = np.frombuffer(path.read_bytes(), dtype=np.float32)
            if vec.size == 0:
                continue
            if dim is None:
                dim = vec.size
            elif vec.size != dim:
                raise SystemExit(f"{path.name}: vector dim {vec.size} != {dim}")
            stems.append(path.stem)
            vecs.append(vec)
        self.matrix = np.vstack(vecs)
        self.stems = stems
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, self.matrix)
        names_file.write_text("\n".join(stems))

    def _load_dfc_face_map(self, cache_path: Path | None = None) -> dict[str, str]:
        """face stem -> full stem for every double-faced card.

        The vector corpus stores DFCs under their full Scryfall name
        ("Beta // Gamma" -> beta_gamma.mtgvec), but the engine implements a
        single face, so an implemented DFC face has no direct vector and would
        otherwise be inert. This map lets neighbors() resolve a face name to
        its card's vector. Built once from the Scryfall dump, then cached;
        empty when the dump is absent (DFCs then stay inert, as before).
        """
        cache = cache_path if cache_path is not None else REPO / "reports" / "dfc_face_map.json"
        if cache.is_file():
            return json.loads(cache.read_text())
        mapping: dict[str, str] = {}
        atomic = REPO / "card_database" / "atomic_cards.json"
        if atomic.is_file():
            data = json.loads(atomic.read_text())
            for key in data.get("data", {}):
                if " // " in key:
                    full = norm_name(key)
                    for face in key.split(" // "):
                        mapping.setdefault(norm_name(face), full)
            cache.write_text(json.dumps(mapping))
        return mapping

    def neighbors(self, stem: str, budget: float) -> list[str]:
        """Implemented stems within `budget` cosine distance of `stem`, nearest first.

        Callers sample uniformly from the list, so the order carries no bias —
        it is only here so a reader can see how far the walk reached.
        """
        if stem in self._neighbor_cache:
            return self._neighbor_cache[stem]
        idx = self.stem_index.get(stem)
        if idx is None and stem in self._dfc_face_to_full:
            idx = self.stem_index.get(self._dfc_face_to_full[stem])
        if idx is None:
            result: list[str] = []
        else:
            sims = self.unit @ self.unit[idx]
            close = np.nonzero(1.0 - sims <= budget)[0]
            valid = set(self.valid_stems)
            close = [int(i) for i in close if self.stems[i] in valid]
            close.sort(key=lambda i: float(1.0 - sims[i]))
            result = [self.stems[i] for i in close]
        self._neighbor_cache[stem] = result
        return result

    def name_for_stem(self, stem: str) -> str:
        return self.stem_to_name[stem]


# ── land classification ─────────────────────────────────────────────────────

def land_names(oracle_gz: Path) -> set[str]:
    """Every card whose Scryfall type line says Land (authoritative, incl. non-basics)."""
    lands = set()
    with gzip.open(oracle_gz, "rt") as fp:
        for line in fp:
            obj = json.loads(line)
            if "Land" in obj.get("type_line", ""):
                lands.add(obj["name"])
    return lands


# ── decks ───────────────────────────────────────────────────────────────────

def resolve_to_engine(card: str, implemented: set[str]) -> str:
    """A printed card name -> the name the engine declares it under.

    Deck exports name double-faced cards "Questing Druid // Seek the Beast";
    the engine declares the definition under one of its faces (the same rule
    tools/argentum_coverage.py matches by). An unresolvable name is returned
    unchanged so the engine's own deck validation is the one that rejects it.
    """
    if card in implemented:
        return card
    if "//" in card:
        for face in (face.strip() for face in card.split("//")):
            if face in implemented:
                return face
    return card


def read_dck(path: Path, implemented: set[str] | None = None) -> tuple[str, dict[str, int]]:
    """Forge .dck -> (name, mainboard counts). Sideboard is ignored: games don't use it."""
    name, section, counts = path.stem, None, {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("//"):
            continue
        if line.startswith("["):
            section = line.strip("[]").lower()
            continue
        if section in (None, "main", "mainboard", "deck"):
            m = re.match(r"^(?:(\d+)\s+)?(.+)$", line)
            if m:
                count = int(m.group(1)) if m.group(1) else 1
                card = m.group(2).strip()
                if implemented is not None:
                    card = resolve_to_engine(card, implemented)
                counts[card] = counts.get(card, 0) + count
        if line.startswith("Name="):
            name = line[5:].strip()
    return name, counts


def write_dck(path: Path, name: str, counts: dict[str, int]) -> None:
    lines = [f"[metadata]", f"Name={name}", "[Main]"]
    for card in sorted(counts):
        if counts[card] > 0:
            lines.append(f"{counts[card]} {card}")
    path.write_text("\n".join(lines) + "\n")


class DeckState:
    """A deck individual: mainboard counts plus the invariants repair() enforces.

    `min_size` is a floor, not a fixed target — the GA lets deck size be
    fitness-driven, so a deck may grow past it and never shrinks below it.
    `land_ratio` sets the mana base as a fraction of the *current* total, so a
    deck that grows also grows its land count (see the land_target property).
    """

    def __init__(self, counts: dict[str, int], min_size: int, land_ratio: float, max_copies: int = 4):
        self.counts = {c: n for c, n in counts.items() if n > 0}
        self.min_size = min_size
        self.land_ratio = land_ratio
        self.max_copies = max_copies

    @property
    def land_target(self) -> int:
        """Lands for the deck's current size: round(total * land_ratio)."""
        return round(self.total() * self.land_ratio)

    def clone(self) -> "DeckState":
        return DeckState(dict(self.counts), self.min_size, self.land_ratio, self.max_copies)

    def total(self) -> int:
        return sum(self.counts.values())

    def lands(self, lands: set[str]) -> int:
        return sum(n for c, n in self.counts.items() if c in lands)

    def repair(self, lands: set[str], rng: random.Random, fill_universe: list[str]) -> None:
        """Enforce the copy cap, the size floor, and the proportional land base.

        Order matters: cap first (basic lands exempt — the 4-copy rule does not
        apply to them, and a deck grown past 60 needs more lands than 6 x 4 can
        supply), then grow up to the size floor, then move the land count to
        round(total * land_ratio) with size-neutral swaps. Nothing trims a deck
        back down: size is fitness-driven and may exceed the floor.
        """
        for card in list(self.counts):
            if card not in BASIC_LANDS:
                self.counts[card] = min(self.counts[card], self.max_copies)
        self.counts = {c: n for c, n in self.counts.items() if n > 0}

        def nonlands() -> list[str]:
            return [c for c in self.counts if c not in lands]

        def add_universe_nonland() -> bool:
            for card in fill_universe:
                if card not in lands and self.counts.get(card, 0) < self.max_copies:
                    self.counts[card] = self.counts.get(card, 0) + 1
                    return True
            return False

        def add_land() -> None:
            # Lowest count first: keeps the mana base balanced and spreads a
            # grown deck's extra lands across the basics.
            land = min(BASIC_LANDS, key=lambda b: (self.counts.get(b, 0), b))
            self.counts[land] = self.counts.get(land, 0) + 1

        # Size floor: grow to min_size with non-land cards; never trim above it.
        while self.total() < self.min_size:
            if not add_universe_nonland():
                break  # universe exhausted — leave the deck as-is

        # Mana base: size-neutral swaps to round(total * land_ratio), so the
        # land count tracks the deck's current size.
        current = self.lands(lands)
        target = self.land_target
        while current > target:
            land_cards = [c for c in self.counts if c in lands]
            if not land_cards or not add_universe_nonland():
                break  # no land to drop, or nowhere to put the freed slot
            land = rng.choice(land_cards)
            self.counts[land] -= 1
            if self.counts[land] == 0:
                del self.counts[land]
            current -= 1
        while current < target:
            add_land()
            current += 1
            nl = nonlands()
            if nl:
                card = rng.choice(nl)
                self.counts[card] -= 1
                if self.counts[card] == 0:
                    del self.counts[card]

        self.counts = {c: n for c, n in self.counts.items() if n > 0}


# ── mutation (the random walk) ──────────────────────────────────────────────

class Mutator:
    """The mutation operators. `lands` comes from the Scryfall type lines;
    everything about a swap's target comes from the graph walk. `grow`/`shrink`
    move the deck's card count; the rest tune composition at a fixed size."""

    def __init__(self, graph: CardGraph, lands: set[str], budget: float, rng: random.Random,
                 fill_universe: list[str]):
        self.graph = graph
        self.lands = lands
        self.budget = budget
        self.rng = rng
        self.fill_universe = fill_universe

    def mutate(self, deck: DeckState) -> str:
        """One operator; returns its name for the artifact trail.

        Size is a trait: `grow` and `shrink` move the card count in opposite
        directions (repair then re-applies the floor and the proportional land
        base), while swap/count/land tune the composition.
        """
        roll = self.rng.random()
        if roll < 0.55:
            return self._swap(deck)
        if roll < 0.70:
            return self._count(deck)
        if roll < 0.80:
            return self.grow(deck)
        if roll < 0.90:
            return self.shrink(deck)
        return self._land_identity(deck)

    def grow(self, deck: DeckState) -> str:
        """Add one non-land card drawn from the fill universe — pushes the deck
        past its current size. Repair keeps the land base proportional."""
        candidates = [c for c in self.fill_universe
                      if c not in self.lands and deck.counts.get(c, 0) < deck.max_copies]
        if not candidates:
            return "grow(no-op)"
        card = self.rng.choice(candidates)
        deck.counts[card] = deck.counts.get(card, 0) + 1
        return f"grow(+{card})"

    def shrink(self, deck: DeckState) -> str:
        """Remove one non-land card — pulls the deck back toward its floor.
        Below the floor, repair simply regrows it (to a possibly different card)."""
        entries = [c for c in deck.counts if c not in self.lands]
        if not entries:
            return "shrink(no-op)"
        card = self.rng.choice(entries)
        deck.counts[card] -= 1
        if deck.counts[card] == 0:
            del deck.counts[card]
        return f"shrink(-{card})"

    def swap_card(self, deck: DeckState, card: str) -> str:
        """Substitute one copy of `card` with a copy of a random graph
        neighbour — never the card itself (a self-swap is a wasted child).
        Returns the op label for the artifact trail."""
        stem = norm_name(card)
        neighbors = [s for s in self.graph.neighbors(stem, self.budget) if s != stem]
        if not neighbors:
            return "swap(no-neighbors)"
        for _ in range(10):
            name = self.graph.name_for_stem(self.rng.choice(neighbors))
            if name in self.lands:
                continue  # a land neighbour is not a spell swap; the land knob handles lands
            if deck.counts.get(name, 0) < deck.max_copies:
                deck.counts[card] -= 1
                if deck.counts[card] == 0:
                    del deck.counts[card]
                deck.counts[name] = deck.counts.get(name, 0) + 1
                return f"swap({card}->{name})"
        return "swap(no-target)"

    def _swap(self, deck: DeckState) -> str:
        entries = [c for c in deck.counts if c not in self.lands]
        if not entries:
            return "swap(no-op)"
        return self.swap_card(deck, self.rng.choice(entries))

    def _count(self, deck: DeckState) -> str:
        card = self.rng.choice(list(deck.counts))
        if deck.counts[card] < deck.max_copies:
            deck.counts[card] += 1
            return f"count+({card})"
        if deck.counts[card] > 1:
            deck.counts[card] -= 1
            return f"count-({card})"
        return "count(no-op)"

    def _land_identity(self, deck: DeckState) -> str:
        land_cards = [c for c in deck.counts if c in self.lands]
        if not land_cards:
            return "land(no-op)"
        card = self.rng.choice(land_cards)
        target = self.rng.choice(BASIC_LANDS)
        deck.counts[card] -= 1
        if deck.counts[card] == 0:
            del deck.counts[card]
        deck.counts[target] = deck.counts.get(target, 0) + 1
        return f"land({card}->{target})"


def crossover(a: DeckState, b: DeckState, rng: random.Random) -> DeckState:
    """Per card entry, take the copy from a random parent; repair fixes the rest."""
    counts: dict[str, int] = {}
    for card in sorted(set(a.counts) | set(b.counts)):
        source = a if rng.random() < 0.5 else b
        if card in source.counts:
            counts[card] = counts.get(card, 0) + source.counts[card]
    return DeckState(counts, a.min_size, a.land_ratio, a.max_copies)


class Individual:
    """A deck individual plus its lineage: who bred it and what was done to it.

    `name` is assigned when the generation starts; `parent_a`/`parent_b` are
    the previous generation's candidate names (seeds carry `seed:<file>`), and
    `ops` is the mutation trail from the Mutator — both land in the tracking
    database so any deck can be walked back to its seed decks.
    """

    __slots__ = ("deck", "name", "parent_a", "parent_b", "ops", "is_seed")

    def __init__(self, deck: DeckState, name: str | None = None, parent_a: str | None = None,
                 parent_b: str | None = None, ops: list[str] | None = None, is_seed: bool = False):
        self.deck = deck
        self.name = name
        self.parent_a = parent_a
        self.parent_b = parent_b
        self.ops = ops or []
        self.is_seed = is_seed


# ── breeding strategies ─────────────────────────────────────────────────
#
# The offspring criterion is pluggable: a strategy is a plain function
#   (BreedContext) -> list[Individual]
# registered in BREED_STRATEGIES below. Both entry points — this driver's main
# loop (--breed-strategy) and the distributed C2 server (EpochConfig.breed_strategy)
# — breed through the same registry, so adding a strategy here makes it
# available everywhere. A strategy owns the lineage fields (parent_a/parent_b/ops):
# they are what lets any deck be walked back to its seed decks.

class BreedContext:
    """Everything a breeding strategy needs to produce the next population.

    `ranked` is the previous generation as (name, Individual) pairs, best
    fitness first. Strategies may return fewer individuals than
    `population_size` (pure-selection criteria shrink the population; gen 0
    from few seed decks does the same).
    """

    __slots__ = ("ranked", "population_size", "elites", "mutations_per_child",
                 "budget", "graph", "lands", "fill_universe", "rng", "strategy_params",
                 "opp_scores", "archive", "genomes", "solver", "card_meta",
                 "deck_size", "land_ratio")

    def __init__(self, ranked: list[tuple[str, "Individual"]], population_size: int,
                 elites: int, mutations_per_child: int, budget: float, graph: "CardGraph",
                 lands: set[str], fill_universe: list[str], rng: random.Random,
                 strategy_params: dict | None = None,
                 opp_scores: dict[str, dict[str, float]] | None = None,
                 archive: "MESBArchive | None" = None,
                 genomes: dict[str, SpellGenome] | None = None,
                 solver=None, card_meta: dict[str, dict] | None = None,
                 deck_size: int = 60, land_ratio: float = 0.4):
        self.ranked = ranked
        self.population_size = population_size
        self.elites = elites
        self.mutations_per_child = mutations_per_child
        self.budget = budget
        self.graph = graph
        self.lands = lands
        self.fill_universe = fill_universe
        self.rng = rng
        #: Strategy-specific knobs (see each strategy's docstring). Empty for
        #: strategies that live entirely off the shared fields.
        self.strategy_params = strategy_params or {}
        # -- new-pipeline fields (PLAN.md MESB/lexicase); legacy strategies
        #    ignore them and callers leave them at their defaults. --
        #: candidate name -> {opponent: mean continuous score} (PLAN.md §1.2).
        self.opp_scores = opp_scores
        #: The MAP-Elites archive supplying the selection pool (PLAN.md §1.1).
        self.archive = archive
        #: candidate name -> SpellGenome (the incumbents' spell genomes).
        self.genomes = genomes
        #: ManaBaseSolver rebuilding each child's mana base (PLAN.md §4.3).
        self.solver = solver
        #: card name -> Scryfall fields, for mutation and the solver.
        self.card_meta = card_meta
        #: Deck-size floor / land ratio for the DeckState wrapper around a
        #: solver-built child (no repair is applied — the solver is legal).
        self.deck_size = deck_size
        self.land_ratio = land_ratio


def breed_elites_plus_crossover(ctx: BreedContext) -> list[Individual]:
    """Default criterion: the top `elites` survive unchanged; the rest of the
    population are crossover children of the top half, each carrying
    `mutations_per_child` graph-walk mutations. With fewer than two breedable
    candidates (a one-seed-deck start), children fall back to single-parent
    mutation instead of failing."""
    if not ctx.ranked:
        return []
    by_name = dict(ctx.ranked)
    children = [Individual(by_name[n].deck.clone(), parent_a=n, ops=["elite"])
                for n, _ in ctx.ranked[: ctx.elites]]
    parents = ctx.ranked[: max(2, len(ctx.ranked) // 2)]
    mutator = Mutator(ctx.graph, ctx.lands, ctx.budget, ctx.rng, ctx.fill_universe)
    while len(children) < ctx.population_size:
        if len(parents) >= 2:
            (name_a, ind_a), (name_b, ind_b) = ctx.rng.sample(parents, 2)
            child_deck = crossover(ind_a.deck, ind_b.deck, ctx.rng)
            parent_b = name_b
        else:
            name_a, ind_a = ctx.rng.choice(parents)
            child_deck = ind_a.deck.clone()
            parent_b = None
        ops = [mutator.mutate(child_deck) for _ in range(ctx.mutations_per_child)]
        child_deck.repair(ctx.lands, ctx.rng, ctx.fill_universe)
        children.append(Individual(child_deck, parent_a=name_a, parent_b=parent_b, ops=ops))
    return children[: ctx.population_size]


def breed_mutation_only(ctx: BreedContext) -> list[Individual]:
    """Elites survive; every child is a single-parent mutant — recombination off.
    Use to measure how much crossover actually contributes."""
    if not ctx.ranked:
        return []
    by_name = dict(ctx.ranked)
    children = [Individual(by_name[n].deck.clone(), parent_a=n, ops=["elite"])
                for n, _ in ctx.ranked[: ctx.elites]]
    mutator = Mutator(ctx.graph, ctx.lands, ctx.budget, ctx.rng, ctx.fill_universe)
    while len(children) < ctx.population_size:
        name_a, ind_a = ctx.rng.choice(ctx.ranked)
        child_deck = ind_a.deck.clone()
        ops = [mutator.mutate(child_deck) for _ in range(ctx.mutations_per_child)]
        child_deck.repair(ctx.lands, ctx.rng, ctx.fill_universe)
        children.append(Individual(child_deck, parent_a=name_a, parent_b=None, ops=ops))
    return children[: ctx.population_size]


def breed_elites_only(ctx: BreedContext) -> list[Individual]:
    """Pure selection: only the top `elites` survive, no variation. The next
    population is min(elites, len(ranked)) individuals."""
    return [Individual(ind.deck.clone(), parent_a=n, ops=["elite"])
            for n, ind in ctx.ranked[: ctx.elites]]


def breed_champion_ladder(ctx: BreedContext) -> list[Individual]:
    """Champion-focused local search with a mutation-depth ladder.

    The top `elites` survive unchanged. The remaining slots are filled with
    children of the best deck (ranked[0]):

    - depth-1 children each substitute ONE DISTINCT non-land card with a
      random graph neighbour — a systematic sweep of the one-substitution
      neighbourhood, one child per card as long as slots allow (a partial
      sweep samples a random subset of the champion's cards);
    - depth-d children (d = 2, 3, ...) chain d random substitutions, so the
      search escapes one-step local optima without leaving the champion's
      neighbourhood;
    - `structural_fraction` of the slots instead gets a random substitution
      with an UNRELATED implemented card. Under the 60-card constraint that
      is what "remove a card" / "add a new card" amounts to: a removed copy
      must be replaced, and the graph only offers near neighbours.

    Params (ctx.strategy_params):
      max_depth            int, default 3 — deepest ladder rung.
      structural_fraction  float, default 0.25 — share of slots given to the
                           unrelated-card operator (0..1).
      depth_weights        list[float], default geometric (1, 1/2, 1/4, ...) —
                           how ladder slots split across depths 1..max_depth;
                           the remainder lands on depth 1.
    """
    if not ctx.ranked:
        return []
    params = ctx.strategy_params
    by_name = dict(ctx.ranked)
    champion_name, champion = ctx.ranked[0]
    children = [Individual(by_name[n].deck.clone(), parent_a=n, ops=["elite"])
                for n, _ in ctx.ranked[: ctx.elites]]
    slots = ctx.population_size - len(children)
    if slots <= 0:
        return children[: ctx.population_size]

    max_depth = max(1, int(params.get("max_depth", 3)))
    structural_fraction = min(1.0, max(0.0, float(params.get("structural_fraction", 0.25))))
    structural_slots = int(round(slots * structural_fraction))
    ladder_slots = slots - structural_slots

    weights = params.get("depth_weights")
    if not weights:
        weights = [0.5 ** (d - 1) for d in range(1, max_depth + 1)]
    weights = [max(0.0, float(w)) for w in weights][:max_depth]
    if not weights or sum(weights) <= 0:
        weights = [1.0]
    total_w = sum(weights)
    per_depth = [int(ladder_slots * w / total_w) for w in weights]
    per_depth += [0] * (max_depth - len(per_depth))
    per_depth[0] += ladder_slots - sum(per_depth)  # remainder to the shallowest rung

    mutator = Mutator(ctx.graph, ctx.lands, ctx.budget, ctx.rng, ctx.fill_universe)
    champion_deck = champion.deck
    types = sorted(c for c in champion_deck.counts if c not in ctx.lands)
    ctx.rng.shuffle(types)  # a partial sweep then samples a random subset

    def ladder_child(depth: int, sweep_card: str | None) -> Individual:
        child = Individual(champion_deck.clone())
        ops: list[str] = []
        if sweep_card is not None:
            ops.append(mutator.swap_card(child.deck, sweep_card))
        else:
            for _ in range(depth):
                entries = [c for c in child.deck.counts if c not in ctx.lands]
                if not entries:
                    break
                ops.append(mutator.swap_card(child.deck, ctx.rng.choice(entries)))
        child.deck.repair(ctx.lands, ctx.rng, ctx.fill_universe)
        return Individual(child.deck, parent_a=champion_name, ops=ops)

    for depth in range(1, max_depth + 1):
        for i in range(per_depth[depth - 1]):
            sweep_card = types[i % len(types)] if types else None
            children.append(ladder_child(depth, sweep_card))
    for _ in range(structural_slots):
        children.append(_structural_child(ctx, champion_deck, champion_name))
    return children[: ctx.population_size]


def _structural_child(ctx: BreedContext, champion_deck: DeckState,
                      champion_name: str) -> Individual:
    """One random substitution with an unrelated implemented card — the
    60-card-constraint form of removing/adding a card."""
    child = Individual(champion_deck.clone())
    deck = child.deck
    entries = [c for c in deck.counts if c not in ctx.lands]
    ops: list[str] = []
    if not entries:
        ops.append("rsub(no-op)")
    else:
        card = ctx.rng.choice(entries)
        universe = [c for c in ctx.fill_universe if c not in ctx.lands and c != card]
        if not universe:
            ops.append("rsub(no-target)")
        else:
            new = ctx.rng.choice(universe)
            deck.counts[card] -= 1
            if deck.counts[card] == 0:
                del deck.counts[card]
            deck.counts[new] = deck.counts.get(new, 0) + 1
            ops.append(f"rsub({card}->{new})")
    deck.repair(ctx.lands, ctx.rng, ctx.fill_universe)
    return Individual(deck, parent_a=champion_name, ops=ops)


def deck_similarity(a: dict[str, int], b: dict[str, int]) -> float:
    """Shared card mass of two decklists, 0..1: the fraction of the smaller
    deck that could be matched card-for-card. Genotype-level, so noise-free
    unlike fitness. Every deck carries ~land_ratio lands, but their identity is
    no longer forced onto one balanced base (basic lands are exempt from the
    copy cap), so the floor between two decks is the land they actually share;
    a crowding similarity cap must sit above that."""
    if not a or not b:
        return 0.0
    shared = sum(min(n, b.get(c, 0)) for c, n in a.items())
    return shared / min(sum(a.values()), sum(b.values()))


def breed_crowded_crossover(ctx: BreedContext) -> list[Individual]:
    """Diversity-preserving crossover (crowding).

    Selection walks the fitness ranking and admits a deck to the elite /
    breeding-pool set only if it is dissimilar to everything already admitted
    (`deck_similarity` <= `similarity_cap`) — a "top K" that is top K
    *mutually distinct*, so near-clones stop consuming pairing slots and the
    population cannot collapse into copies of the champion. Children are
    crossovers of random pool pairs, mutated as usual; a child too similar to
    an already-placed deck is retried against a fresh pair (a few attempts,
    then accepted anyway — a slot is worth more than a perfect cap). Finally,
    `immigrants` slots take fully random decks from the implemented-card
    universe: cheap insurance against total stagnation.

    Quality is not at stake: the best deck is always admitted first (it passes
    the cap against an empty set), elites survive unchanged, and the C2 driver
    records champions in a separate table regardless of population composition.

    Params (ctx.strategy_params):
      similarity_cap   float, default 0.6 — two decks may not share more card
                       mass than this (floor 0.4 at default land ratio).
      parent_pool      int, default 10 — target size of the diverse pool.
      immigrants       int, default 1 — random decks injected per generation.
    """
    if not ctx.ranked:
        return []
    params = ctx.strategy_params
    cap = float(params.get("similarity_cap", 0.6))
    parent_pool = max(2, int(params.get("parent_pool", 10)))
    n_immigrants = max(0, int(params.get("immigrants", 1)))

    by_name = dict(ctx.ranked)
    selected: list[tuple[str, Individual]] = []
    for name, ind in ctx.ranked:
        if len(selected) >= max(ctx.elites, parent_pool):
            break
        if "immigrant" in ind.ops:
            continue  # a random immigrant fills a diversity slot; it never breeds
        if all(deck_similarity(ind.deck.counts, s.deck.counts) <= cap
               for _, s in selected):
            selected.append((name, ind))
    elites = [Individual(by_name[n].deck.clone(), parent_a=n, ops=["elite"])
              for n, _ in selected[: ctx.elites]]

    slots = max(0, ctx.population_size - len(elites) - n_immigrants)
    mutator = Mutator(ctx.graph, ctx.lands, ctx.budget, ctx.rng, ctx.fill_universe)
    placed = [ind.deck for _, ind in selected[: ctx.elites]]
    children: list[Individual] = []
    while len(children) < slots:
        for _ in range(10):  # crowding retries; the last child is accepted anyway
            if len(selected) >= 2:
                (name_a, ind_a), (name_b, ind_b) = ctx.rng.sample(selected, 2)
                child_deck = crossover(ind_a.deck, ind_b.deck, ctx.rng)
                parent_b = name_b
            else:
                name_a, ind_a = selected[0]
                child_deck = ind_a.deck.clone()
                parent_b = None
            ops = [mutator.mutate(child_deck) for _ in range(ctx.mutations_per_child)]
            child_deck.repair(ctx.lands, ctx.rng, ctx.fill_universe)
            if all(deck_similarity(child_deck.counts, p.counts) <= cap for p in placed):
                break
        children.append(Individual(child_deck, parent_a=name_a, parent_b=parent_b, ops=ops))
        placed.append(child_deck)

    for _ in range(n_immigrants):
        if len(elites) + len(children) >= ctx.population_size:
            break
        # A random deck: the champion's size/land target, a shuffled fill
        # universe so immigrants differ from each other, repair does the rest.
        universe = ctx.fill_universe[:]
        ctx.rng.shuffle(universe)
        champion_deck = ctx.ranked[0][1].deck
        deck = DeckState({}, champion_deck.min_size, champion_deck.land_ratio)
        deck.repair(ctx.lands, ctx.rng, universe)
        children.append(Individual(deck, parent_a=None, ops=["immigrant"]))
    return (elites + children)[: ctx.population_size]


def epsilon_lexicase_select(candidates: list[str],
                            opp_scores: dict[str, dict[str, float]],
                            opponents: list[str], epsilon: "float | dict[str, float]",
                            rng: random.Random) -> str | None:
    """ε-lexicase parent selection (PLAN.md §1.2).

    Each gauntlet opponent is a test case. Shuffle the opponents, then in turn
    keep only the candidates whose score against the current opponent is within
    `epsilon` of the best such score — a candidate that is merely average
    overall survives as long as it is near-best against *some* opponent, which
    is how non-transitive (rock-paper-scissors) metagames avoid collapsing onto
    one linearly-best deck. Stop as soon as one candidate remains; if several
    survive all opponents, pick uniformly at random. None for an empty pool.

    `epsilon` is one band for every opponent, or {opponent: band} (see
    `adaptive_epsilons`).

    Candidates with no recorded score against an opponent are dropped at that
    step (archive incumbents are assumed fully gauntleted).
    """
    pool = list(candidates)
    if not pool:
        return None
    order = list(opponents)
    rng.shuffle(order)
    for m in order:
        scored = {n: (opp_scores.get(n) or {}).get(m) for n in pool}
        known = [n for n in pool if scored[n] is not None]
        if not known:
            continue
        s_max = max(scored[n] for n in known)
        eps = epsilon.get(m, 0.0) if isinstance(epsilon, dict) else epsilon
        pool = [n for n in known if scored[n] >= s_max - eps]
        if len(pool) == 1:
            return pool[0]
    return rng.choice(pool)


def adaptive_epsilons(pool: list[str], opp_scores: dict[str, dict[str, float]],
                      opponents: list[str], floor: float = 0.02,
                      games: dict[str, int] | None = None,
                      noise_sd: float = 0.35) -> dict[str, float]:
    """Per-opponent ε band: the median absolute deviation of the pool's scores
    against that opponent (the standard ε-lexicase choice, so the band tracks how
    spread out the matchup is), but never below the sampling noise of one
    incumbent's mean there — `noise_sd / sqrt(games per opponent)` at the pool's
    median game count — nor below `floor`. Without game counts only the MAD and
    `floor` apply."""
    per_opp = None
    if games and opponents:
        known = sorted(games[n] for n in pool if games.get(n))
        if known:
            per_opp = max(1.0, known[len(known) // 2] / len(opponents))
    out: dict[str, float] = {}
    for m in opponents:
        vals = [opp_scores[n][m] for n in pool if (opp_scores.get(n) or {}).get(m) is not None]
        mad = 0.0
        if vals:
            med = float(np.median(vals))
            mad = float(np.median([abs(v - med) for v in vals]))
        noise = noise_sd / math.sqrt(per_opp) if per_opp else 0.0
        out[m] = max(floor, mad, noise)
    return out


def shrink_opp_scores(pool: list[str], opp_scores: dict[str, dict[str, float]],
                      opponents: list[str], games: dict[str, int],
                      prior_games: float = 8.0) -> dict[str, dict[str, float]]:
    """Empirical-Bayes correction for the winner's curse: each incumbent's score
    against an opponent is pulled toward the pool mean for that opponent by
    n / (n + prior_games), n being its games against that opponent. A thinly
    measured elite (high, but on few games) is discounted; a well measured one
    is left almost alone. Incumbents with unknown game counts are unchanged."""
    out = {n: dict(opp_scores.get(n) or {}) for n in opp_scores}
    if not opponents:
        return out
    for m in opponents:
        vals = [opp_scores[n][m] for n in pool if (opp_scores.get(n) or {}).get(m) is not None]
        if not vals:
            continue
        mean = sum(vals) / len(vals)
        for n in pool:
            sc = (opp_scores.get(n) or {}).get(m)
            g = games.get(n)
            if sc is None or not g:
                continue
            n_m = g / len(opponents)
            w = n_m / (n_m + prior_games)
            out[n][m] = mean + (sc - mean) * w
    return out


def breed_mesb_lexicase(ctx: BreedContext) -> list[Individual]:
    """ε-lexicase selection over the MAP-Elites archive + vector mutation.

    Each offspring: ε-lexicase-select a parent from the archive incumbents
    (a non-compromising parent, not just the aggregate leader), mutate its
    spell genome with the vector operators, and let the mana solver rebuild the
    base. The archive — not a surviving-elite slot — is what persists quality,
    so this returns a pure offspring batch.

    Params (ctx.strategy_params):
      epsilon     float, default 0.04 — the lexicase tolerance band (§1.2) — or
              "adaptive": a per-opponent band from the pool's MAD, floored by
              `epsilon_floor` (default 0.02) and by the incumbents' sampling
              noise (see `adaptive_epsilons`).
      shrink      bool, default False — discount thinly measured incumbents'
              per-opponent scores toward the pool mean (`shrink_opp_scores`,
              `shrink_games` pseudo-games, default 8) before selecting.
      explore     float in [0, 1], default unset (all incumbents are one pool).
              When set, each child's parent comes from the frontier (incumbents
              next to an empty cell) with this probability and otherwise from the
              top `exploit_top` share of incumbents by F (default 0.2, at least
              3), each by ε-lexicase. 1 = widen the archive, 0 = go deep.
      land_pool   list[dict], optional — dual/fetch lands offered to the solver.
      telemetry   dict, optional — card -> removal weight for slot choice.
      one_child_per_cell
              bool, default False — when true, seed the batch with at least one
              child per occupied cell (incumbents() is one deck per cell, dealt
              in shuffled order), then spend the remainder on ε-lexicase. This
              widens the breeding base beyond the few parents ε-lexicase alone
              would select; off by default, so existing epochs are unaffected.

    Requires the new-pipeline context fields (archive, genomes, opp_scores,
    solver, card_meta); raises SystemExit if any is missing.
    """
    if (ctx.archive is None or ctx.genomes is None or ctx.opp_scores is None
            or ctx.solver is None or ctx.card_meta is None):
        raise SystemExit(
            "mesb-lexicase needs archive/genomes/opp_scores/solver/card_meta "
            "in the breed context (the new-pipeline fields)")
    params = ctx.strategy_params
    incumbents = [inc for inc in ctx.archive.incumbents() if inc["name"] in ctx.genomes]
    pool_names = [inc["name"] for inc in incumbents]
    if not pool_names:
        return []
    opponents = sorted({opp for n in pool_names
                        for opp in (ctx.opp_scores.get(n) or {})})
    games = {inc["name"]: int((inc.get("meta") or {}).get("games") or 0) for inc in incumbents}
    opp_scores = ctx.opp_scores
    if params.get("shrink"):
        opp_scores = shrink_opp_scores(pool_names, opp_scores, opponents, games,
                                       float(params.get("shrink_games", 8.0)))
    if params.get("epsilon") == "adaptive":
        epsilon = adaptive_epsilons(pool_names, opp_scores, opponents,
                                    float(params.get("epsilon_floor", 0.02)), games)
    else:
        epsilon = float(params.get("epsilon", 0.04))
    explore = params.get("explore")
    exploit_pool = frontier_pool = None
    if explore is not None:
        explore = min(1.0, max(0.0, float(explore)))
        by_f = sorted(incumbents, key=lambda i: (-i["F"], i["name"]))
        top_n = max(3, int(math.ceil(float(params.get("exploit_top", 0.2)) * len(by_f))))
        exploit_pool = [i["name"] for i in by_f[:top_n]]
        edge = {i["name"] for i in ctx.archive.frontier()}
        frontier_pool = [n for n in pool_names if n in edge] or pool_names
    mutator = VectorMutator(ctx.graph, ctx.card_meta, ctx.rng, budget=ctx.budget,
                            telemetry=params.get("telemetry"))

    def _child(parent: str) -> Individual:
        genome, ops = mutator.mutate(ctx.genomes[parent].clone())
        counts = ctx.solver.build_60(genome, ctx.card_meta,
                                     land_pool=params.get("land_pool"))
        deck = DeckState(counts, ctx.deck_size, ctx.land_ratio)
        return Individual(deck, parent_a=parent, ops=ops)

    children: list[Individual] = []
    if bool(params.get("one_child_per_cell", False)):
        # Deal one child to every occupied cell first (shuffled so no cell is
        # favoured), widening the breeding base beyond the handful of parents
        # ε-lexicase alone would pick; the remainder below goes to ε-lexicase.
        order = list(pool_names)
        ctx.rng.shuffle(order)
        for parent in order:
            if len(children) >= ctx.population_size:
                break
            children.append(_child(parent))
    while len(children) < ctx.population_size:
        candidates = pool_names
        if explore is not None:
            candidates = frontier_pool if ctx.rng.random() < explore else exploit_pool
        parent = epsilon_lexicase_select(candidates, opp_scores, opponents,
                                         epsilon, ctx.rng)
        if parent is None:
            break
        children.append(_child(parent))
    return children


BREED_STRATEGIES: dict[str, object] = {
    "elites-plus-crossover": breed_elites_plus_crossover,
    "mutation-only": breed_mutation_only,
    "elites-only": breed_elites_only,
    "champion-ladder": breed_champion_ladder,
    "crowded-crossover": breed_crowded_crossover,
    "mesb-lexicase": breed_mesb_lexicase,
}


def breed_population(strategy: str, ctx: BreedContext) -> list[Individual]:
    """Run the named breeding strategy; SystemExit on an unknown name."""
    fn = BREED_STRATEGIES.get(strategy)
    if fn is None:
        raise SystemExit(
            f"unknown breed strategy {strategy!r}; "
            f"available: {', '.join(sorted(BREED_STRATEGIES))}")
    return fn(ctx)  # type: ignore[operator]


# ── evaluation through the engine ───────────────────────────────────────────

def evaluate(engine_root: Path, gen_dir: Path, candidates: list[tuple[str, Path]],
             pool: list[Path], games: int, seed: int, agent: str, threads: int,
             max_turns: int) -> list[str]:
    """One `just match-series-vs-pool` run for the whole generation. Returns the results rows."""
    # Absolute paths everywhere: the test JVM's working directory is the :ai module dir,
    # so anything relative would resolve against the engine tree, not this repo.
    bot_specs = ",".join(f"{name}={Path(path).resolve()}" for name, path in candidates)
    pool_specs = ",".join(f"ref{i}={Path(p).resolve()}" for i, p in enumerate(pool))
    out_dir = (gen_dir / "series").resolve()
    cmd = [
        "just", "match-series-vs-pool", bot_specs, pool_specs,
        str(games), str(seed), agent, str(out_dir), str(max_turns), str(threads), "900",
    ]
    log_path = gen_dir / "series.log"
    print(f"  running: {' '.join(cmd[:4])} ... (log: {log_path})")
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, cwd=engine_root, stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text().splitlines()[-15:]
        raise SystemExit(f"match-series failed (exit {proc.returncode}):\n" + "\n".join(tail))
    results = out_dir / "results.csv"
    if not results.is_file():
        raise SystemExit(f"no results.csv under {out_dir}")
    return results.read_text().splitlines()[1:]  # drop header


def fitness_from_rows(rows: list[str], candidates: list[str],
                      expected_per_candidate: int) -> dict[str, dict]:
    """Parse results.csv rows into per-candidate W/L/D and fitness = (W + 0.5 D) / games."""
    stats = {name: {"wins": 0, "losses": 0, "draws": 0, "games": 0} for name in candidates}
    for row in rows:
        if not row.strip():
            continue
        f = row.split(",")
        if len(f) != 17:
            continue
        seat0, seat1, winner = f[2], f[3], f[6]
        # In vs-pool mode one seat is always a candidate; count every row for the
        # candidate seat(s) no matter who won — a pool win is a loss, an empty
        # winner is a draw (worth 0.5 in fitness), not a missing record.
        seats = [n for n in (seat0, seat1) if n in stats]
        for name in seats:
            stats[name]["games"] += 1
        if not winner:
            for name in seats:
                stats[name]["draws"] += 1
        elif winner in stats:
            stats[winner]["wins"] += 1
            for name in seats:
                if name != winner:
                    stats[name]["losses"] += 1
        else:
            for name in seats:
                stats[name]["losses"] += 1
    for name, s in stats.items():
        s["fitness"] = (s["wins"] + 0.5 * s["draws"]) / s["games"] if s["games"] else 0.0
        if s["games"] < expected_per_candidate:
            s["incomplete"] = True
        else:
            s["incomplete"] = False
    return stats


# ── detailed fitness (PLAN.md §3.1 / §3.2) ─────────────────────────────────

def _sigmoid(x: float) -> float:
    """Numerically stable logistic 1/(1+e^-x)."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _int_or_none(s: str) -> int | None:
    try:
        return int(s)
    except (ValueError, TypeError):
        return None


def composition_ratio(deck_counts: dict[str, int], card_meta: dict[str, dict]) -> float:
    """Non-creature spell ratio — the PLAN.md §1.1 composition axis: the
    fraction of a deck's non-land card mass that is not a creature. Cards
    missing from card_meta count as non-creature spells (graceful default)."""
    spell_mass = 0
    noncreature_mass = 0
    for card, n in deck_counts.items():
        meta = card_meta.get(card) or {}
        types = meta.get("types") or []
        if "Land" in types:
            continue
        spell_mass += n
        if "Creature" not in types:
            noncreature_mass += n
    return noncreature_mass / spell_mass if spell_mass else 0.0


def color_entropy(deck_counts: dict[str, int], card_meta: dict[str, dict]) -> float:
    """Shannon entropy (in bits) of a deck's colored mana-pip distribution —
    the MESB color axis (§1.1 extension).

    Each card contributes its mana-cost pips (hybrid/phyrexian tokens give
    their colored symbol, via ``parse_mana_cost``), weighted by copy count.
    ``p_c`` is color c's share of the deck's total colored pips; generic and
    colorless pips are excluded. The score runs from 0.0 (mono-color, or a
    fully colorless deck) to log2(5) ≈ 2.32 (a perfectly balanced 5-color
    deck). Unlike a discrete color-count axis it is smooth under single-card
    mutation: a one-pip splash nudges the value instead of jumping a whole
    step, which is what keeps a splash deck out of the true 2-color niche.
    """
    pips = {c: 0 for c in COLORS}
    for card, n in deck_counts.items():
        meta = card_meta.get(card) or {}
        cost = parse_mana_cost(meta.get("manaCost"))
        for c in COLORS:
            pips[c] += cost.get(c, 0) * n
    total = sum(pips.values())
    if total <= 0:
        return 0.0
    h = 0.0
    for count in pips.values():
        if count > 0:
            p = count / total
            h -= p * math.log2(p)
    return h


def fitness_from_rows_detailed(rows: list[str], candidates: list[str],
                               expected_per_candidate: int,
                               decks: dict[str, dict[str, int]] | None = None,
                               card_meta: dict[str, dict] | None = None,
                               lambda_consistency: float = 0.35,
                               size_penalty_k: float = 0.0,
                               size_penalty_target: int = 70,
                               fitness_model: str | None = None) -> dict[str, dict]:
    """Per-candidate detailed fitness — a superset of ``fitness_from_rows``.

    Keeps the legacy fields (wins/losses/draws/games/fitness = aggregate win
    rate, incomplete) and adds the PLAN.md model. With
    ``fitness_model="downside"``, per-opponent scores are win rates counting
    draws as half, and both F and fitness use the equal-weight mean less
    0.25 times the mean shortfall below 0.5 and any deck-size penalty.

      - per-game continuous score ``s_i = 0.7*I(win) + 0.3*sigmoid((life_self
        - life_opp)/10)`` with I(win) = 1 win / 0.5 draw / 0 loss (§3.1); the
        sigmoid caps overkill life totals. Missing life totals (timeout draws)
        contribute a neutral 0 differential.
      - ``s_per_opp``: mean ``s_i`` against each gauntlet opponent — the raw
        material ε-lexicase selects on (§1.2).
      - ``F = mean(s_per_opp) - lambda_consistency * std(s_per_opp)`` — the
        consistency-penalized aggregate (§3.2); std is the population std, so a
        single-opponent gauntlet yields F = mean (no penalty).
      - Optional deck-size pressure: when ``size_penalty_k > 0`` and ``decks``
        is supplied, ``F -= size_penalty_k * max(0, deck_size -
        size_penalty_target)`` where ``deck_size`` is the candidate's total card
        count (lands included). Decks at or below the target are untouched; only
        oversized decks are damped, so quality still decides inside the band.
        Default ``size_penalty_k=0`` leaves F unchanged (legacy behaviour).
      - ``behavior_x``: mean game length in turns (the pacing axis, §1.1).
      - ``behavior_y``: non-creature spell ratio (the composition axis, §1.1);
        computed only when ``decks`` and ``card_meta`` are supplied.
      - ``behavior_z``: color entropy — the Shannon entropy (bits) of the deck's
        colored mana-pip distribution, the color-spread axis; computed only when
        ``decks`` and ``card_meta`` are supplied.
    """
    cand_set = set(candidates)
    recs: dict[str, list[tuple[str, str, float, int | None]]] = {c: [] for c in candidates}
    for row in rows:
        if not row.strip():
            continue
        f = row.split(",")
        if len(f) != 17:
            continue
        seat0, seat1, winner = f[2], f[3], f[6]
        turns = _int_or_none(f[7])
        life0 = _int_or_none(f[10])
        life1 = _int_or_none(f[11])
        for cand, opp, life_self, life_opp in (
                (seat0, seat1, life0, life1),
                (seat1, seat0, life1, life0)):
            if cand not in cand_set:
                continue
            if not winner:
                outcome, i_win = "draw", 0.5
            elif winner == cand:
                outcome, i_win = "win", 1.0
            else:
                outcome, i_win = "loss", 0.0
            diff = ((life_self - life_opp) / 10.0
                    if life_self is not None and life_opp is not None else 0.0)
            recs[cand].append((opp, outcome, 0.7 * i_win + 0.3 * _sigmoid(diff), turns))

    stats: dict[str, dict] = {}
    for c in candidates:
        rs = recs[c]
        n = len(rs)
        wins = sum(1 for r in rs if r[1] == "win")
        losses = sum(1 for r in rs if r[1] == "loss")
        draws = sum(1 for r in rs if r[1] == "draw")
        by_opp: dict[str, list[float]] = {}
        wins_by_opp: dict[str, list[float]] = {}
        for opp, outcome, s_i, _turns in rs:
            by_opp.setdefault(opp, []).append(s_i)
            wins_by_opp.setdefault(opp, []).append(
                1.0 if outcome == "win" else 0.5 if outcome == "draw" else 0.0)
        s_per_opp = {opp: sum(v) / len(v) for opp, v in by_opp.items()}
        win_rate_per_opp = {opp: sum(v) / len(v) for opp, v in wins_by_opp.items()}
        if fitness_model == "downside":
            s_per_opp = win_rate_per_opp
        if s_per_opp:
            arr = np.array(list(s_per_opp.values()), dtype=float)
            if fitness_model == "downside":
                F = float(arr.mean() - 0.25 * np.maximum(0.5 - arr, 0).mean())
            else:
                F = float(arr.mean() - lambda_consistency * arr.std())
        else:
            F = 0.0
        size_pen = 0.0
        if size_penalty_k > 0.0 and decks is not None:
            deck = decks.get(c)
            if deck:
                size = sum(deck.values())
                if size > size_penalty_target:
                    size_pen = size_penalty_k * (size - size_penalty_target)
                    F -= size_pen
        turn_vals = [t for (_o, _u, _s, t) in rs if t is not None]
        behavior_x = (sum(turn_vals) / len(turn_vals)) if turn_vals else None
        behavior_y = (composition_ratio(decks.get(c, {}), card_meta)
                      if decks is not None and card_meta is not None else None)
        behavior_z = (color_entropy(decks.get(c, {}), card_meta)
                      if decks is not None and card_meta is not None else None)
        stats[c] = {
            "wins": wins, "losses": losses, "draws": draws, "games": n,
            "incomplete": n < expected_per_candidate,
            "fitness": (F if fitness_model == "downside"
                        else (wins + 0.5 * draws) / n if n else 0.0),
            "F": F, "s_per_opp": s_per_opp, "size_penalty": size_pen,
            "win_rate_per_opp": win_rate_per_opp,
            "s_n_per_opp": {opp: len(v) for opp, v in by_opp.items()},
            "s_games": ([score for scores in wins_by_opp.values() for score in scores]
                        if fitness_model == "downside" else [r[2] for r in rs]),
            "fitness_model": fitness_model,
            "behavior_x": behavior_x, "behavior_y": behavior_y,
            "behavior_z": behavior_z,
        }
    return stats


# ── statistical racing (PLAN.md §3) ────────────────────────────────────────

# Per-game scores are continuous in [0, 1]; a handful of prior pseudo-games at
# this spread keep the variance estimate sane when only a few games exist.
_PRIOR_SD = 0.35
_PRIOR_GAMES = 10


def f_estimate(stat: dict, lambda_consistency: float) -> tuple[float, float]:
    """(F_hat, se) for one ``fitness_from_rows_detailed`` entry.

    For the legacy model, F is the mean of per-opponent scores minus ``lambda_consistency`` times
    their spread, minus the size penalty. The spread of per-opponent means
    overstates true inconsistency when each mean rests on a few games (pure
    sampling noise adds variance), so it is debiased by the expected sampling
    variance before the penalty is applied. ``se`` is the standard error of
    the mean of per-opponent means, from the (regularised) per-game variance.
    The downside model instead uses its observed F with a conservative
    1.25 multiplier on the same approximate standard error.
    An unmeasured candidate returns (1.0, 1.0): optimistic and never culled.
    """
    games = stat.get("s_games") or []
    per_opp = stat.get("s_per_opp") or {}
    counts = stat.get("s_n_per_opp") or {}
    n = len(games)
    if n == 0 or not per_opp:
        return 1.0, 1.0
    mean_g = sum(games) / n
    ss = sum((g - mean_g) ** 2 for g in games)
    var_game = (ss + _PRIOR_GAMES * _PRIOR_SD ** 2) / (n - 1 + _PRIOR_GAMES)
    means = np.array(list(per_opp.values()), dtype=float)
    ks = np.array([max(1, counts.get(opp, 1)) for opp in per_opp], dtype=float)
    if stat.get("fitness_model") == "downside":
        se = 1.25 * math.sqrt(float(np.sum(var_game / ks))) / len(means)
        return float(stat["F"]), se
    noise = float(np.mean(var_game / ks))
    sd_true = math.sqrt(max(0.0, float(means.var()) - noise))
    f_hat = float(means.mean()) - lambda_consistency * sd_true - stat.get("size_penalty", 0.0)
    se = math.sqrt(float(np.sum(var_game / ks))) / len(means)
    return f_hat, se


def race_checkpoint(stat: dict, incumbent: dict | None,
                    lambda_consistency: float, confidence: float = 0.90) -> bool:
    """Keep racing (True) or cull (False)?

    `incumbent` is the target archive cell's incumbent ({"F": ..., "meta":
    {"games": ...}}) or None. With no incumbent to beat the candidate always
    continues; otherwise it is culled once its one-sided upper confidence bound
    on the F *difference* is negative. The incumbent's own uncertainty is
    included when its game count is known (older archive rows may lack it, in
    which case its F is treated as exact): its standard error is taken as the
    candidate's, rescaled by sqrt(candidate games / incumbent games)."""
    if incumbent is None:
        return True
    f_hat, se = f_estimate(stat, lambda_consistency)
    inc_games = (incumbent.get("meta") or {}).get("games")
    n = len(stat.get("s_games") or [])
    if inc_games and n:
        se = math.sqrt(se ** 2 + (se ** 2) * n / inc_games)
    return f_hat + NormalDist().inv_cdf(confidence) * se >= incumbent["F"]


def race_precise(stat: dict, lambda_consistency: float, margin: float,
                 confidence: float = 0.90) -> bool:
    """True once the two-sided confidence interval on F is within +/- `margin`,
    so further games would not change the estimate materially."""
    if not (stat.get("s_games") or []):
        return False
    _, se = f_estimate(stat, lambda_consistency)
    return NormalDist().inv_cdf(0.5 + confidence / 2.0) * se <= margin


# ── MAP-Elites archive (PLAN.md §1.1) ───────────────────────────────────────

class MESBArchive:
    """MAP-Elites with sliding boundaries (MESB): a grid of behavioural cells
    (one dimension per axis), each holding the single highest-fitness deck
    that lands in it.

    Axis order follows ``grid_shape``. For the color-entropy epoch the axes are
    pacing (mean game length), composition (non-creature spell ratio), and
    color spread (Shannon entropy of the colored mana-pip distribution) — all
    supplied by ``fitness_from_rows_detailed``. Cell boundaries are percentiles
    of the evaluated decks' descriptors, recomputed on ``recalibrate`` so cells
    stay evenly populated as the population drifts; recalibration re-bins the
    existing incumbents, so no elite is lost.

    Coordinates are a flat tuple whose length equals ``grid_shape``; the 2-D
    form (pacing, composition) keeps working, so pre-entropy epochs are
    unaffected. The archive is the selection pool ε-lexicase breeds from
    (PLAN.md §1.2): ``incumbents()`` returns one deck per occupied cell.
    Persistence (the C2 DB columns + archive_state) lives in the server; this
    class is the pure binning/replacement logic and is hermetically testable
    on its own.
    """

    def __init__(self, grid_shape: tuple[int, ...] = (10, 10)):
        self.grid_shape = tuple(grid_shape)
        self.n_dim = len(self.grid_shape)
        self.bounds: list[list[float]] | None = None
        self.cells: dict[tuple[int, ...], dict] = {}

    def recalibrate(self, points: list[tuple[float, ...]]) -> None:
        """Recompute per-axis cell boundaries from the percentile spread of
        `points` (tuples of per-axis descriptors), then re-bin the incumbents
        so none are lost under the new edges."""
        if not points:
            return
        self.bounds = self._calibrated_bounds(points)
        incumbents = list(self.cells.values())
        self.cells = {}
        for inc in incumbents:
            self._place(inc)

    def _calibrated_bounds(self, points: list[tuple[float, ...]]) -> list[list[float]]:
        return [
            np.percentile(np.array([p[d] for p in points], dtype=float),
                          np.linspace(0, 100, self.grid_shape[d] + 1)).tolist()
            for d in range(self.n_dim)
        ]

    def preview_recalibration(self, points: list[tuple[float, ...]]) -> MESBArchive:
        """Project occupied cells under new boundaries without changing this archive."""
        preview = MESBArchive(self.grid_shape)
        preview.bounds = self._calibrated_bounds(points)
        for inc in self.incumbents():
            preview._place(inc)
        return preview

    def locate_cell(self, *coords: float) -> tuple[int, ...] | None:
        """Grid coordinates of a descriptor under the current bounds; None
        before the first calibration or on a dimensionality mismatch."""
        if self.bounds is None or len(coords) != self.n_dim:
            return None
        cell = []
        for d in range(self.n_dim):
            c = int(np.searchsorted(self.bounds[d], coords[d], side="right")) - 1
            cell.append(max(0, min(self.grid_shape[d] - 1, c)))
        return tuple(cell)

    def coords_from(self, stats: dict) -> tuple[float, ...] | None:
        """This archive's descriptor tuple from a ``fitness_from_rows_detailed``
        entry; None if any required axis is missing (e.g. unmeasured)."""
        vals = (stats.get("behavior_x"), stats.get("behavior_y"),
                stats.get("behavior_z"))[: self.n_dim]
        if len(vals) < self.n_dim or any(v is None for v in vals):
            return None
        return tuple(vals)

    def try_insert(self, name: str, F: float, *coords: float,
                   meta: dict | None = None) -> bool:
        """Place a candidate in its cell, replacing the incumbent only on a
        strictly higher F. Returns True if the cell changed; False before
        calibration, on a dimensionality mismatch, or when an equal/lower-F
        incumbent holds the cell."""
        if len(coords) != self.n_dim:
            return False
        return self._place({"name": name, "F": F, "coords": tuple(coords),
                            "meta": meta or {}})

    def _place(self, inc: dict) -> bool:
        cell = self.locate_cell(*inc["coords"])
        if cell is None:
            return False
        cur = self.cells.get(cell)
        if cur is not None and inc["F"] <= cur["F"]:
            return False
        self.cells[cell] = inc
        return True

    def incumbents(self) -> list[dict]:
        """One dict per occupied cell: {name, F, coords, meta}."""
        return list(self.cells.values())

    def frontier(self) -> list[dict]:
        """Incumbents with at least one empty in-grid neighbour cell (one step
        along a single axis): the edge of the explored region, where a child is
        most likely to land somewhere new."""
        out = []
        for cell, inc in self.cells.items():
            for d in range(self.n_dim):
                for step in (-1, 1):
                    c = cell[d] + step
                    if 0 <= c < self.grid_shape[d]:
                        nb = cell[:d] + (c,) + cell[d + 1:]
                        if nb not in self.cells:
                            out.append(inc)
                            break
                else:
                    continue
                break
        return out

    def __len__(self) -> int:
        return len(self.cells)


# ── vector mutation operators (PLAN.md §4.2) ───────────────────────────────

class VectorMutator:
    """The four PLAN.md §4.2 mutation operators on a SpellGenome.

    Slot tuning (low-temperature neighbour swap), copy-count rebalancing,
    synergy-package injection, and colour splash/pivot mutate the spell genome
    only — lands are never touched (the mana solver supplies the base). Slot
    choice is uniform in v1; an optional ``telemetry`` mapping (card -> removal
    weight, Phase 2) biases it without changing any signature. Except for the
    deliberate colour splash/pivot, replacements stay within the deck's colour
    identity, and no operator pushes a card past the copy cap.
    """

    def __init__(self, graph, card_meta: dict[str, dict], rng: random.Random,
                 budget: float = 0.9, max_copies: int = 4, telemetry: dict | None = None):
        self.graph = graph
        self.card_meta = card_meta
        self.rng = rng
        self.budget = budget
        self.max_copies = max_copies
        self.telemetry = telemetry or {}

    def mutate(self, genome: SpellGenome) -> tuple[SpellGenome, list[str]]:
        """Apply one operator (PLAN.md probabilities); returns (genome, ops)."""
        roll = self.rng.random()
        if roll < 0.45:
            return self._slot_tuning(genome)
        if roll < 0.65:
            return self._copy_rebalance(genome)
        if roll < 0.90:
            return self._synergy_package(genome)
        return self._color_splash(genome)

    # -- helpers ---------------------------------------------------------

    def _identity(self, genome: SpellGenome) -> set[str]:
        return genome_identity(genome, self.card_meta)

    def _mv(self, card: str) -> float:
        return spell_mana_value(card, self.card_meta)

    def _is_land(self, card: str) -> bool:
        return "Land" in ((self.card_meta.get(card) or {}).get("types") or [])

    def _card_id(self, card: str) -> set[str]:
        return {c for c in ((self.card_meta.get(card) or {}).get("colorIdentity") or [])
                if c in COLORS}

    def _pick(self, genome: SpellGenome) -> str | None:
        """Pick a genome card weighted by removal weight (uniform in v1)."""
        cards = list(genome.counts)
        if not cards:
            return None
        weights = [1.0 + max(0.0, self.telemetry.get(c, 0.0)) for c in cards]
        return self.rng.choices(cards, weights=weights, k=1)[0]

    def _neighbours(self, card: str, identity: set[str], mv_band: int = 1) -> list[str]:
        """Graph neighbours of `card` within +/-mv_band MV, inside the colour
        identity, that are not lands and not the card itself."""
        card_mv = self._mv(card)
        out = []
        for nstem in self.graph.neighbors(norm_name(card), self.budget):
            name = self.graph.name_for_stem(nstem)
            if name == card or self._is_land(name):
                continue
            if abs(self._mv(name) - card_mv) > mv_band:
                continue
            if identity and not self._card_id(name) <= identity:
                continue
            out.append(name)
        return out

    # -- operators -------------------------------------------------------

    def _slot_tuning(self, genome: SpellGenome) -> tuple[SpellGenome, list[str]]:
        counts = dict(genome.counts)
        ops: list[str] = []
        identity = self._identity(genome)
        for _ in range(self.rng.choice([1, 2])):
            card = self._pick(SpellGenome(counts))
            if card is None:
                break
            # Only neighbours with copy room: swapping into a full slot would
            # otherwise delete the source card without replacing it.
            options = [o for o in self._neighbours(card, identity)
                       if counts.get(o, 0) < self.max_copies]
            if not options:
                continue
            new = self.rng.choice(options)
            n = counts.pop(card, 0)
            take = min(n, self.max_copies - counts.get(new, 0))
            counts[new] = counts.get(new, 0) + take
            ops.append(f"slot({card}->{new})")
        return SpellGenome(counts), ops

    def _copy_rebalance(self, genome: SpellGenome) -> tuple[SpellGenome, list[str]]:
        counts = dict(genome.counts)
        dec = [c for c, n in counts.items() if n > 0]
        inc = [c for c, n in counts.items() if n < self.max_copies]
        if not dec or not inc:
            return genome, ["rebalance(no-op)"]
        a = b = None
        # At least half the time, bias toward consolidation: move a copy out of
        # a 1-of/2-of and into an existing 2-of/3-of. Uniform rebalancing lets
        # the deck drift into an inconsistent singleton pile (epoch-15 decks
        # average 74% singletons); this nudges copies back toward the middle.
        if self.rng.random() < 0.5:
            low = [c for c in dec if counts[c] <= 2]
            mid = [c for c in inc if counts[c] >= 2]
            if low and mid:
                a = self.rng.choice(low)
                b = self.rng.choice(mid)
        if a is None:
            a = self.rng.choice(dec)
            b = self.rng.choice(inc)
        counts[a] -= 1
        if counts[a] == 0:
            del counts[a]
        counts[b] = counts.get(b, 0) + 1
        return SpellGenome(counts), [f"rebalance({a}->{b})"]

    def _synergy_package(self, genome: SpellGenome) -> tuple[SpellGenome, list[str]]:
        counts = dict(genome.counts)
        ops: list[str] = []
        identity = self._identity(genome)
        if not counts:
            return genome, ["synergy(no-op)"]
        removed = 0
        for _ in range(self.rng.choice([1, 2])):
            card = self._pick(SpellGenome(counts))
            if card is None:
                break
            removed += counts.pop(card, 0)
            ops.append(f"syn-remove(-{card})")
        remaining = list(counts)
        if remaining and removed > 0:
            anchor = self.rng.choice(remaining)
            options = self._neighbours(anchor, identity)
            self.rng.shuffle(options)
            added = 0
            for name in options:
                if added >= removed:  # roughly replace what was removed
                    break
                if counts.get(name, 0) < self.max_copies:
                    counts[name] = counts.get(name, 0) + 1
                    added += 1
                    ops.append(f"syn-add(+{name})")
        return SpellGenome(counts), ops

    def _color_splash(self, genome: SpellGenome) -> tuple[SpellGenome, list[str]]:
        counts = dict(genome.counts)
        identity = self._identity(genome)
        if not counts:
            return genome, ["splash(no-op)"]
        if len(identity) <= 2:
            # Splash: introduce an off-identity colour at TWO copies so it is
            # actually evaluated — a lone splash card is almost never drawn
            # across a racing budget, so the old +1 was indistinguishable from
            # noise. Pay for it by shedding two copies of a replaceable card
            # (one that can spare them), keeping deck size roughly constant.
            card = self.rng.choice(list(counts))
            splash = None
            for nstem in self.graph.neighbors(norm_name(card), self.budget):
                name = self.graph.name_for_stem(nstem)
                if self._is_land(name):
                    continue
                if (self._card_id(name) - identity
                        and counts.get(name, 0) + 2 <= self.max_copies):
                    splash = name
                    break
            if splash is None:
                return genome, ["splash(no-op)"]
            # A donor must be able to spare two copies; the source card is the
            # natural one (the splash grew from it), else any card that can.
            donors = [c for c in counts if counts[c] >= 2 and c != splash]
            if not donors:
                return genome, ["splash(no-op)"]
            donor = card if card in donors else self.rng.choice(donors)
            counts[donor] -= 2
            if counts[donor] == 0:
                del counts[donor]
            counts[splash] = counts.get(splash, 0) + 2
            return SpellGenome(counts), [f"splash(-2 {donor} +2 {splash})"]
        # Pivot (>2 colours): shed the rarest colour ENTIRELY. Removing one
        # copy left the deck's colour profile — and its mana base — effectively
        # unchanged, and for a fixed deck it was the same edit every generation
        # (a deterministic no-diversity edit for the ~40% of incumbents running
        # 3+ colours). Stripping every copy of the rarest colour is a decisive
        # convergence step that actually narrows the deck.
        mass = {c: 0 for c in COLORS}
        for card, n in counts.items():
            for c in self._card_id(card):
                mass[c] += n
        present = [c for c, m in mass.items() if m > 0]
        rarest = min(present, key=lambda c: (mass[c], c))
        shed = [card for card in counts if rarest in self._card_id(card)]
        if not shed or len(shed) == len(counts):
            # Nothing carries the rarest colour, or it is the whole deck —
            # never empty the deck.
            return genome, ["pivot(no-op)"]
        for card in shed:
            del counts[card]
        return SpellGenome(counts), [f"pivot(-{rarest}: {len(shed)})"]


# ── the loop ────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--generations", type=int, default=3)
    ap.add_argument("--population", type=int, default=8)
    ap.add_argument("--games", type=int, default=4, help="games per candidate x pool deck")
    ap.add_argument("--seed", type=int, default=20260101,
                    help="series seed; kept constant across generations so fitness is comparable")
    ap.add_argument("--agent", default="live")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-turns", type=int, default=50)
    ap.add_argument("--elites", type=int, default=2)
    ap.add_argument("--breed-strategy", default="elites-plus-crossover",
                    help="offspring criterion; one of: " + ", ".join(sorted(BREED_STRATEGIES)))
    ap.add_argument("--breed-params", default="{}",
                    help="strategy-specific knobs as a JSON object, e.g. "
                         "'{\"max_depth\": 4, \"structural_fraction\": 0.3}'")
    ap.add_argument("--mutations", type=int, default=3, help="mutations per child")
    ap.add_argument("--budget", type=float, default=0.9,
                    help="cosine-distance budget for the random walk (typical: 0.75-1.2)")
    ap.add_argument("--land-ratio", type=float, default=0.4,
                    help="land fraction of the deck; the land count scales with "
                         "the deck's current size (0.4 = 24 lands at 60 cards)")
    ap.add_argument("--deck-size", type=int, default=60,
                    help="minimum deck size; decks may grow past it when that "
                         "improves fitness and never shrink below it")
    ap.add_argument("--seed-decks", default=str(REPO / "deck_database" / "dck" / "*.dck"),
                    help="glob of .dck files the first generation is drawn from")
    ap.add_argument("--pool", nargs="*", default=None,
                    help="fixed reference pool (.dck paths); default: first --pool-size of deck_database")
    ap.add_argument("--pool-size", type=int, default=4)
    ap.add_argument("--out", default=str(REPO / "runs"), help="run artifacts root")
    ap.add_argument("--db", default=None,
                    help="tracking database (default: the canonical <repo>/runs/ga.db, "
                         "shared by every run regardless of --out)")
    ap.add_argument("--engine", default=None, help="engine checkout (default: resolved as other tools)")
    args = ap.parse_args()
    if args.breed_strategy not in BREED_STRATEGIES:
        ap.error(f"--breed-strategy must be one of: {', '.join(sorted(BREED_STRATEGIES))}")
    try:
        args.breed_params = json.loads(args.breed_params)
    except json.JSONDecodeError as exc:
        ap.error(f"--breed-params must be a JSON object: {exc}")
    if not isinstance(args.breed_params, dict):
        ap.error("--breed-params must be a JSON object")

    rng = random.Random(args.seed)
    engine_root = Path(argentum_target.resolve(args.engine, "deck_ga"))
    print(f"engine: {engine_root}")

    # Implemented cards, lands, and the graph.
    implemented = argentum_coverage.implemented_names(str(engine_root))
    print(f"implemented cards: {len(implemented)}")
    oracle = REPO / "reports" / "scryfall-cache" / "oracle-cards.jsonl.gz"
    if not oracle.is_file():
        raise SystemExit(f"missing {oracle} — Scryfall bulk oracle data (type lines) is required")
    lands = land_names(oracle) & implemented
    graph = CardGraph(REPO / "vectors", implemented)
    print(f"vectorised + implemented cards: {len(graph.valid_stems)}")
    fill_universe = [graph.name_for_stem(s) for s in graph.valid_stems]

    # Pool: fixed across generations.
    import glob
    pool_files = [Path(p) for p in (args.pool or sorted(glob.glob(
        str(REPO / "deck_database" / "dck" / "*.dck")))[: args.pool_size])]
    for p in pool_files:
        if not p.is_file():
            raise SystemExit(f"pool deck not found: {p}")
    print(f"pool ({len(pool_files)}): {', '.join(p.name for p in pool_files)}")

    # Generation 0 from real decks.
    seed_deck_paths = sorted(glob.glob(args.seed_decks))
    if not seed_deck_paths:
        raise SystemExit(f"no seed decks matched {args.seed_decks}")
    seed_deck_paths = seed_deck_paths[: max(args.population, args.elites)]
    rng.shuffle(seed_deck_paths)

    run_dir = Path(args.out) / time.strftime("%Y%m%d-%H%M%S")
    (run_dir).mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    # Baseline land target for the tracking DB; repair() scales the land count
    # with each deck's actual size (round(total * land_ratio)). Basic lands are
    # exempt from the copy cap, so any ratio is satisfiable at any deck size.
    land_target = round(args.deck_size * args.land_ratio)

    population: list[Individual] = []
    for path in seed_deck_paths[: args.population]:
        _, counts = read_dck(Path(path), implemented)
        population.append(Individual(
            DeckState(counts, args.deck_size, args.land_ratio),
            parent_a=f"seed:{Path(path).name}", is_seed=True,
        ))

    db_path = Path(args.db) if args.db else REPO / "runs" / "ga.db"
    db = deck_ga_db.GARunDB(db_path)
    db.open_run(run_dir, args=args, engine_root=engine_root, pool=pool_files,
                seed_decks=seed_deck_paths[: max(args.population, args.elites)],
                land_target=land_target)
    print(f"tracking db: {db_path}")

    history_file = open(run_dir / "history.csv", "w", newline="")
    history = csv.writer(history_file)
    history.writerow(["generation", "candidate", "fitness", "wins", "losses", "draws",
                      "games", "incomplete", "champion"])

    champion: DeckState | None = None
    champion_fitness = -1.0

    for gen in range(args.generations):
        gen_dir = run_dir / f"gen-{gen}"
        cand_dir = gen_dir / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)

        names = [f"g{gen}_c{i:02d}" for i in range(len(population))]
        for name, ind in zip(names, population):
            ind.name = name
            write_dck(cand_dir / f"{name}.dck", name, ind.deck.counts)
        gen_id = db.start_generation(gen, len(population) * len(pool_files) * args.games)
        name_to_cand = {
            name: db.add_candidate(
                gen_id, name, ind.deck.counts, cand_dir / f"{name}.dck", lands=lands,
                is_seed=ind.is_seed, parent_a=ind.parent_a, parent_b=ind.parent_b, ops=ind.ops,
            )
            for name, ind in zip(names, population)
        }

        print(f"\n=== generation {gen}: {len(population)} candidates x {len(pool_files)} pool "
              f"x {args.games} games = {len(population) * len(pool_files) * args.games} games ===")
        started = time.time()
        try:
            rows = evaluate(engine_root, gen_dir, list(zip(names, [cand_dir / f"{n}.dck" for n in names])),
                            pool_files, args.games, args.seed, args.agent, args.threads, args.max_turns)
        except SystemExit:
            # The series run died (e.g. the engine's runaway watchdog). Salvage the
            # games that did complete — their rows are already in results.csv — then
            # mark the generation incomplete and end the run as failed.
            results = gen_dir / "series" / "results.csv"
            if results.is_file():
                salvaged_rows = results.read_text().splitlines()[1:]
                salvaged = db.add_games(gen_id, salvaged_rows, name_to_cand, pool_files, salvaged=True)
                salvaged_stats = fitness_from_rows(salvaged_rows, names, args.games * len(pool_files))
                for name in names:
                    db.record_evaluation(name_to_cand[name], salvaged_stats[name])
                db.mark_incomplete_below(gen_id, args.games * len(pool_files))
                print(f"  salvaged {salvaged} completed games from the failed run")
            db.finish("failed")
            db.close()
            raise
        elapsed = time.time() - started
        db.add_games(gen_id, rows, name_to_cand, pool_files)
        stats = fitness_from_rows(rows, names, args.games * len(pool_files))
        for name in names:
            db.record_evaluation(name_to_cand[name], stats[name])

        ranked = sorted(names, key=lambda n: (-stats[n]["fitness"], n))
        db.set_gen_best(gen_id, name_to_cand[ranked[0]])
        fitness_file = gen_dir / "fitness.csv"
        with open(fitness_file, "w", newline="") as fp:
            w = csv.writer(fp)
            w.writerow(["candidate", "fitness", "wins", "losses", "draws", "games", "incomplete"])
            for n in ranked:
                s = stats[n]
                w.writerow([n, f"{s['fitness']:.3f}", s["wins"], s["losses"], s["draws"],
                            s["games"], s["incomplete"]])
                is_champ = n == ranked[0]
                history.writerow([gen, n, f"{s['fitness']:.3f}", s["wins"], s["losses"],
                                  s["draws"], s["games"], s["incomplete"], is_champ])
        history_file.flush()

        best = ranked[0]
        print(f"  ({elapsed / 60:.1f} min)  best: {best} fitness {stats[best]['fitness']:.3f} "
              f"({stats[best]['wins']}W-{stats[best]['losses']}L-{stats[best]['draws']}D)")
        for n in ranked:
            s = stats[n]
            flag = "  [incomplete]" if s["incomplete"] else ""
            print(f"    {n}: {s['fitness']:.3f}  {s['wins']}W-{s['losses']}L-{s['draws']}D"
                  f"  ({s['games']} games){flag}")

        if stats[best]["fitness"] > champion_fitness:
            champion_fitness = stats[best]["fitness"]
            champion = population[names.index(best)].deck.clone()
            write_dck(run_dir / "champion.dck", f"champion-gen{gen}", champion.counts)
            db.add_champion_event(gen_id, name_to_cand[best], champion_fitness)
        write_dck(gen_dir / "champion.dck", f"gen{gen}-best", population[names.index(best)].deck.counts)
        db.finish_generation(gen_id)

        if gen == args.generations - 1:
            break

        # Breed the next generation with the selected strategy (BREED_STRATEGIES).
        by_name = dict(zip(names, population))
        population = breed_population(args.breed_strategy, BreedContext(
            ranked=[(n, by_name[n]) for n in ranked],
            population_size=args.population,
            elites=args.elites,
            mutations_per_child=args.mutations,
            budget=args.budget,
            graph=graph,
            lands=lands,
            fill_universe=fill_universe,
            rng=rng,
            strategy_params=args.breed_params,
        ))

    history_file.close()
    db.finish("complete")
    db.close()
    print(f"\ndone. artifacts: {run_dir}  db: {db_path}")
    if champion is not None:
        print(f"champion fitness {champion_fitness:.3f} — {run_dir / 'champion.dck'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
