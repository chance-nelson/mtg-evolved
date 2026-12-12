#!/usr/bin/env python3
"""Tests for the pure functions of the deck GA driver (tools/deck_ga.py).

Run: python3 tools/test_deck_ga.py
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import deck_ga
import seeding
from deck_ga import fitness_from_rows, norm_name, resolve_to_engine
from mana_solver import ManaBaseSolver, SpellGenome

# 17-field results.csv rows.
ROW_CAND_WIN = "c0-vs-ref0,0,c0,ref0,111,0,c0,15,320,42000,20,-3,true,0,,,h1"
ROW_POOL_WIN = "c0-vs-ref0,1,c0,ref0,222,1,ref0,16,360,6700,22,16,true,0,,,h2"
ROW_DRAW = "c0-vs-ref1,0,c0,ref1,333,,,18,400,30000,,,true,0,timeout(900s),,h3"
ROW_SHORT = "broken,row"


class FitnessFromRowsTest(unittest.TestCase):
    def test_pool_win_counts_as_loss(self):
        stats = fitness_from_rows([ROW_POOL_WIN], ["c0"], expected_per_candidate=1)
        self.assertEqual(
            (stats["c0"]["wins"], stats["c0"]["losses"], stats["c0"]["draws"], stats["c0"]["games"]),
            (0, 1, 0, 1),
        )
        self.assertEqual(stats["c0"]["fitness"], 0.0)

    def test_draw_counts_half(self):
        stats = fitness_from_rows([ROW_DRAW], ["c0"], expected_per_candidate=1)
        self.assertEqual(
            (stats["c0"]["wins"], stats["c0"]["losses"], stats["c0"]["draws"], stats["c0"]["games"]),
            (0, 0, 1, 1),
        )
        self.assertEqual(stats["c0"]["fitness"], 0.5)

    def test_mixed_record_and_incomplete_flag(self):
        rows = [ROW_CAND_WIN, ROW_POOL_WIN, ROW_DRAW]
        stats = fitness_from_rows(rows, ["c0", "c1"], expected_per_candidate=3)
        # c0 played all three; c1 appears in none of them.
        self.assertEqual(
            (stats["c0"]["wins"], stats["c0"]["losses"], stats["c0"]["draws"], stats["c0"]["games"]),
            (1, 1, 1, 3),
        )
        self.assertEqual(stats["c0"]["fitness"], (1 + 0.5) / 3)
        self.assertFalse(stats["c0"]["incomplete"])
        self.assertTrue(stats["c1"]["incomplete"])  # 0 of 3 games recorded

    def test_short_rows_are_ignored(self):
        stats = fitness_from_rows([ROW_SHORT, ""], ["c0"], expected_per_candidate=1)
        self.assertEqual(stats["c0"]["games"], 0)
        self.assertTrue(stats["c0"]["incomplete"])


class NameMappingTest(unittest.TestCase):
    def test_norm_name(self):
        self.assertEqual(norm_name("Questing Druid // Seek the Beast"), "questing_druid_seek_the_beast")
        self.assertEqual(norm_name("Glistener Elf"), "glistener_elf")

    def test_resolve_to_engine_dfc(self):
        implemented = {"Questing Druid", "Forest"}
        self.assertEqual(resolve_to_engine("Questing Druid // Seek the Beast", implemented),
                         "Questing Druid")
        self.assertEqual(resolve_to_engine("Forest", implemented), "Forest")
        # Unresolvable names pass through for the engine's own validation to reject.
        self.assertEqual(resolve_to_engine("Not A Card", implemented), "Not A Card")


class BreedStrategyTest(unittest.TestCase):
    """The offspring criterion is pluggable (deck_ga.BREED_STRATEGIES). These
    tests pin the contract every strategy must honour: lineage recorded, the
    population filled (or shrunk deliberately), and repaired decks valid."""

    # 20 nonbasics x 4 copies = 80 — enough for disjoint deck families in the
    # crowding tests (9 types x 4 = 36 non-land cards per deck) and for repair
    # to fill a deck (grow/shrink draw from this universe) from it alone.
    NONBASIC = ["Alpha", "Beta", "Gamma", "Delta", "Epsilon",
                "Zeta", "Eta", "Theta", "Iota", "Kappa",
                "Lambda", "Mu", "Nu", "Xi", "Omicron", "Pi", "Rho",
                "Sigma", "Tau", "Upsilon"]
    # repair() adds from BASIC_LANDS and counts against the `lands` set passed
    # in — the fixture must use the same universe or the land target drifts.
    LANDS = set(deck_ga.BASIC_LANDS)
    SIZE = 60          # minimum deck size — a floor; decks may grow past it
    LAND_RATIO = 0.4   # lands = round(total * LAND_RATIO), scaling with size

    class _StubGraph:
        def __init__(self):
            self.valid_stems = list(BreedStrategyTest.NONBASIC)

        def name_for_stem(self, stem):
            return stem

        def neighbors(self, stem, budget):
            return [n for n in self.valid_stems if n != stem]

    def _parent(self, name, seed):
        rng = random.Random(seed)
        deck = deck_ga.DeckState({"Alpha": 4, "Beta": 4, "Mountain": 26, "Forest": 26},
                                 self.SIZE, self.LAND_RATIO)
        deck.repair(self.LANDS, rng, self.NONBASIC)
        return deck_ga.Individual(deck, name=name)

    def _ctx(self, n_parents, population, elites, seed=7):
        ranked = [(f"p{i}", self._parent(f"p{i}", seed=i)) for i in range(n_parents)]
        return deck_ga.BreedContext(
            ranked=ranked, population_size=population, elites=elites,
            mutations_per_child=2, budget=0.9, graph=self._StubGraph(),
            lands=self.LANDS, fill_universe=self.NONBASIC, rng=random.Random(seed))

    def _assert_valid_population(self, out):
        for ind in out:
            # Size is a floor: decks may grow past it, never shrink below it.
            self.assertGreaterEqual(ind.deck.total(), self.SIZE)
            # Lands scale with the deck's current size.
            self.assertEqual(ind.deck.lands(self.LANDS),
                             round(ind.deck.total() * self.LAND_RATIO))
            # Nonbasics respect the 4-copy cap; basic lands are exempt.
            self.assertTrue(all(n <= 4 for c, n in ind.deck.counts.items()
                                if c not in self.LANDS))

    def test_default_strategy_lineage_and_invariants(self):
        out = deck_ga.breed_population("elites-plus-crossover", self._ctx(4, 6, 2))
        self.assertEqual(len(out), 6)
        # Elites first: unchanged clones, elite op, no second parent.
        for ind in out[:2]:
            self.assertEqual(ind.ops, ["elite"])
            self.assertIsNone(ind.parent_b)
            self.assertIn(ind.parent_a, ("p0", "p1"))
        # The rest: crossover children of the top half, with a mutation trail.
        for ind in out[2:]:
            self.assertIsNotNone(ind.parent_a)
            self.assertIsNotNone(ind.parent_b)
            self.assertNotEqual(ind.parent_a, ind.parent_b)
            self.assertTrue(ind.ops)
        self._assert_valid_population(out)

    def test_mutation_only_children_have_a_single_parent(self):
        out = deck_ga.breed_population("mutation-only", self._ctx(4, 5, 1))
        self.assertEqual(len(out), 5)
        self.assertEqual(out[0].ops, ["elite"])
        for ind in out[1:]:
            self.assertIsNotNone(ind.parent_a)
            self.assertIsNone(ind.parent_b)
        self._assert_valid_population(out)

    def test_elites_only_is_pure_selection(self):
        out = deck_ga.breed_population("elites-only", self._ctx(4, 6, 2))
        self.assertEqual(len(out), 2)
        self.assertEqual([i.parent_a for i in out], ["p0", "p1"])
        self._assert_valid_population(out)

    def test_single_parent_fallback_when_only_one_candidate(self):
        # A one-seed-deck start cannot crossover; children mutate the single
        # parent instead of raising (the pre-registry code crashed here).
        out = deck_ga.breed_population("elites-plus-crossover", self._ctx(1, 3, 1))
        self.assertEqual(len(out), 3)
        self.assertIsNone(out[1].parent_b)
        self.assertEqual(out[1].parent_a, "p0")
        self._assert_valid_population(out)

    def test_empty_population_returns_empty(self):
        ctx = self._ctx(2, 4, 1)
        ctx.ranked = []
        self.assertEqual(deck_ga.breed_population("elites-plus-crossover", ctx), [])
        self.assertEqual(deck_ga.breed_population("mutation-only", ctx), [])
        self.assertEqual(deck_ga.breed_population("elites-only", ctx), [])

    def test_same_rng_produces_same_children(self):
        out1 = deck_ga.breed_population("elites-plus-crossover", self._ctx(3, 5, 2, seed=11))
        out2 = deck_ga.breed_population("elites-plus-crossover", self._ctx(3, 5, 2, seed=11))
        self.assertEqual([repr(sorted(i.deck.counts.items())) for i in out1],
                         [repr(sorted(i.deck.counts.items())) for i in out2])

    def test_unknown_strategy_exits_with_the_list(self):
        with self.assertRaises(SystemExit) as cm:
            deck_ga.breed_population("nope", self._ctx(2, 2, 1))
        self.assertIn("elites-plus-crossover", str(cm.exception))

    # -- champion-ladder -------------------------------------------------------

    def _ladder_ctx(self, population=6, elites=1, params=None):
        ctx = self._ctx(4, population, elites)
        ctx.strategy_params = params or {}
        return ctx

    def test_champion_ladder_focuses_on_the_best(self):
        out = deck_ga.breed_population(
            "champion-ladder",
            self._ladder_ctx(params={"max_depth": 3, "structural_fraction": 0.0}))
        self.assertEqual(len(out), 6)
        # The champion survives unchanged as the first elite...
        self.assertEqual(out[0].ops, ["elite"])
        self.assertEqual(out[0].parent_a, "p0")
        # ...and every child is bred from ranked[0] alone.
        for ind in out[1:]:
            self.assertEqual(ind.parent_a, "p0")
            self.assertIsNone(ind.parent_b)
            self.assertTrue(ind.ops)
        self._assert_valid_population(out)

    def test_champion_ladder_depth_one_children_are_one_swap_away(self):
        ctx = self._ladder_ctx(population=4, elites=1,
                               params={"max_depth": 1, "structural_fraction": 0.0})
        out = deck_ga.breed_population("champion-ladder", ctx)
        champion = dict(out[0].deck.counts)
        differing = 0
        for ind in out[1:]:
            delta = {c: ind.deck.counts.get(c, 0) - champion.get(c, 0)
                     for c in set(ind.deck.counts) | set(champion)}
            delta = {c: n for c, n in delta.items() if n}
            # One substitution = exactly one -1 and one +1 (repair is a no-op
            # after a non-land->non-land swap); no-op swaps stay identical.
            if sum(abs(n) for n in delta.values()) == 2:
                differing += 1
        self.assertGreaterEqual(differing, 2)  # the sweep does something
        self._assert_valid_population(out)

    def test_champion_ladder_deeper_children_stay_near_the_champion(self):
        ctx = self._ladder_ctx(population=5, elites=1,
                               params={"max_depth": 3, "structural_fraction": 0.0,
                                       "depth_weights": [0, 0, 1]})  # all depth-3
        out = deck_ga.breed_population("champion-ladder", ctx)
        champion = dict(out[0].deck.counts)
        for ind in out[1:]:
            delta = {c: abs(ind.deck.counts.get(c, 0) - champion.get(c, 0))
                     for c in set(ind.deck.counts) | set(champion)}
            # Three chained swaps move at most 3 copies out and 3 in.
            self.assertLessEqual(sum(delta.values()), 6)
        self._assert_valid_population(out)

    def test_champion_ladder_structural_children_use_random_substitution(self):
        ctx = self._ladder_ctx(population=4, elites=1,
                               params={"max_depth": 1, "structural_fraction": 1.0})
        out = deck_ga.breed_population("champion-ladder", ctx)
        for ind in out[1:]:
            self.assertTrue(all(op.startswith("rsub(") for op in ind.ops), ind.ops)
        self._assert_valid_population(out)

    def test_champion_ladder_allocation_covers_all_slots(self):
        # Indivisible weights + a structural share: every slot still filled.
        ctx = self._ladder_ctx(population=7, elites=2,
                               params={"max_depth": 3, "structural_fraction": 0.3,
                                       "depth_weights": [1, 1, 1]})
        out = deck_ga.breed_population("champion-ladder", ctx)
        self.assertEqual(len(out), 7)
        self._assert_valid_population(out)

    def test_champion_ladder_deterministic(self):
        out1 = deck_ga.breed_population("champion-ladder",
                                        self._ladder_ctx(params={"max_depth": 2}))
        out2 = deck_ga.breed_population("champion-ladder",
                                        self._ladder_ctx(params={"max_depth": 2}))
        self.assertEqual([repr(sorted(i.deck.counts.items())) for i in out1],
                         [repr(sorted(i.deck.counts.items())) for i in out2])

    def _hand_deck(self, name, types):
        """A valid 60/24 deck built by hand: 24 balanced lands + nonbasics
        cycled to 36, all at most 4 copies. Deterministic — two calls with the
        same types give identical decks (clones)."""
        counts = {land: 4 for land in sorted(self.LANDS)}
        i = 0
        while sum(counts.values()) < self.SIZE and i < 1000:
            t = types[i % len(types)]
            if counts.get(t, 0) < 4:
                counts[t] = counts.get(t, 0) + 1
            i += 1
        return deck_ga.Individual(
            deck_ga.DeckState(counts, self.SIZE, self.LAND_RATIO), name=name)

    def test_deck_similarity(self):
        a = {"Alpha": 4, "Beta": 2, "Mountain": 54}
        self.assertAlmostEqual(deck_ga.deck_similarity(a, dict(a)), 1.0)
        self.assertEqual(deck_ga.deck_similarity(a, {"Gamma": 60}), 0.0)
        b = {"Alpha": 4, "Beta": 2, "Gamma": 54}  # 6 of 60 shared
        self.assertAlmostEqual(deck_ga.deck_similarity(a, b), 6 / 60)
        self.assertEqual(deck_ga.deck_similarity({}, a), 0.0)

    def test_crowded_crossover_keeps_distinct_elites(self):
        # Two clone families: p1 duplicates p0, p3 duplicates p2. With a 0.5
        # cap the greedy walk admits p0 and p2 (similarity 0.4 — the shared
        # land base) and rejects the clones (1.0).
        ranked = [
            ("p0", self._hand_deck("p0", self.NONBASIC[:9])),
            ("p1", self._hand_deck("p1", self.NONBASIC[:9])),
            ("p2", self._hand_deck("p2", self.NONBASIC[9:18])),
            ("p3", self._hand_deck("p3", self.NONBASIC[9:18])),
        ]
        self.assertAlmostEqual(deck_ga.deck_similarity(
            ranked[0][1].deck.counts, ranked[1][1].deck.counts), 1.0)
        self.assertAlmostEqual(deck_ga.deck_similarity(
            ranked[0][1].deck.counts, ranked[2][1].deck.counts), 0.4)
        ctx = deck_ga.BreedContext(
            ranked=ranked, population_size=4, elites=2, mutations_per_child=1,
            budget=0.9, graph=self._StubGraph(), lands=self.LANDS,
            fill_universe=self.NONBASIC, rng=random.Random(3),
            strategy_params={"similarity_cap": 0.5, "parent_pool": 4,
                             "immigrants": 0})
        out = deck_ga.breed_population("crowded-crossover", ctx)
        self.assertEqual(len(out), 4)
        self.assertEqual(sorted(i.parent_a for i in out[:2]), ["p0", "p2"])
        self._assert_valid_population(out)

    def test_crowded_crossover_injects_immigrants(self):
        ranked = [("p0", self._hand_deck("p0", self.NONBASIC[:9]))]
        ctx = deck_ga.BreedContext(
            ranked=ranked, population_size=4, elites=1, mutations_per_child=1,
            budget=0.9, graph=self._StubGraph(), lands=self.LANDS,
            fill_universe=self.NONBASIC, rng=random.Random(9),
            strategy_params={"immigrants": 2})
        out = deck_ga.breed_population("crowded-crossover", ctx)
        self.assertEqual(len(out), 4)
        immigrants = [i for i in out if i.ops == ["immigrant"]]
        self.assertEqual(len(immigrants), 2)
        self.assertIsNone(immigrants[0].parent_a)
        # Immigrants differ from each other (shuffled fill universe).
        self.assertNotEqual(
            repr(sorted(immigrants[0].deck.counts.items())),
            repr(sorted(immigrants[1].deck.counts.items())))
        self._assert_valid_population(out)

    def test_crowded_crossover_does_not_breed_immigrants(self):
        # A narrow population: one good deck plus one random immigrant. The
        # immigrant is the only deck distinct enough to clear the similarity
        # cap, so before the fix it joined the breeding pool — it became an
        # elite and the sole crossover parent, so every child mixed the good
        # deck with random cards. Immigrants fill a diversity slot; they never
        # breed.
        imm = self._hand_deck("imm0", self.NONBASIC[9:18])
        imm.ops = ["immigrant"]  # tagged the way the C2 restores mutation_ops
        ranked = [("p0", self._hand_deck("p0", self.NONBASIC[:9])), ("imm0", imm)]
        ctx = deck_ga.BreedContext(
            ranked=ranked, population_size=4, elites=2, mutations_per_child=1,
            budget=0.9, graph=self._StubGraph(), lands=self.LANDS,
            fill_universe=self.NONBASIC, rng=random.Random(5),
            strategy_params={"immigrants": 1})
        out = deck_ga.breed_population("crowded-crossover", ctx)
        self.assertEqual(len(out), 4)
        for ind in out:
            self.assertNotEqual(ind.parent_a, "imm0")
            self.assertNotEqual(ind.parent_b, "imm0")
        self._assert_valid_population(out)

    def test_crowded_crossover_deterministic(self):
        def build():
            ranked = [("p0", self._hand_deck("p0", self.NONBASIC[:9])),
                      ("p1", self._hand_deck("p1", self.NONBASIC[9:18]))]
            ctx = deck_ga.BreedContext(
                ranked=ranked, population_size=4, elites=1, mutations_per_child=1,
                budget=0.9, graph=self._StubGraph(), lands=self.LANDS,
                fill_universe=self.NONBASIC, rng=random.Random(4),
                strategy_params={"immigrants": 1})
            return deck_ga.breed_population("crowded-crossover", ctx)
        out1, out2 = build(), build()
        self.assertEqual([repr(sorted(i.deck.counts.items())) for i in out1],
                         [repr(sorted(i.deck.counts.items())) for i in out2])


class DfcFaceResolutionTest(unittest.TestCase):
    """Double-faced cards are stored in the vector corpus under their full
    Scryfall name ("Beta // Gamma" -> beta_gamma.mtgvec), but the engine
    implements only a single face. CardGraph.neighbors must resolve that face
    through the face->full map, or the DFC stays inert (unmutable)."""

    @staticmethod
    def _build(tmp: Path) -> deck_ga.CardGraph:
        vec = tmp / "vectors"
        vec.mkdir()
        (vec / "alpha.mtgvec").write_bytes(
            np.array([1.0, 0.0, 0.0], dtype=np.float32).tobytes())
        (vec / "beta_gamma.mtgvec").write_bytes(
            np.array([0.99, 0.14, 0.0], dtype=np.float32).tobytes())
        (tmp / "dfc.json").write_text(json.dumps({"beta": "beta_gamma"}))
        return deck_ga.CardGraph(vec, {"Alpha", "Beta"},
                                 cache_path=tmp / "mat.npy", dfc_map_path=tmp / "dfc.json")

    def test_face_resolves_through_map(self):
        with tempfile.TemporaryDirectory() as td:
            g = self._build(Path(td))
            # "beta" is implemented but has no vector of its own...
            self.assertNotIn("beta", g.stem_index)
            # ...yet it resolves to the beta_gamma row and finds a real neighbour.
            nbrs = g.neighbors("beta", 0.5)
            self.assertIn("alpha", nbrs)
            self.assertNotIn("beta_gamma", nbrs)  # the full stem is not a legal target

    def test_map_is_loaded_from_cache(self):
        with tempfile.TemporaryDirectory() as td:
            g = self._build(Path(td))
            self.assertEqual(g._dfc_face_to_full.get("beta"), "beta_gamma")

    def test_dfc_faces_stay_out_of_valid_stems(self):
        # A DFC face is a mutation SOURCE, but neither the face stem nor the
        # full stem becomes a legal swap target — fill_universe is unchanged.
        with tempfile.TemporaryDirectory() as td:
            g = self._build(Path(td))
            self.assertEqual(g.valid_stems, ["alpha"])


class VariableDeckSizeTest(unittest.TestCase):
    """Deck size is a fitness-driven floor: repair never trims a deck above
    min_size, grows one below it, scales lands with the current total, exempts
    basic lands from the copy cap, and grow/shrink move the card count."""

    LANDS = set(deck_ga.BASIC_LANDS)
    NONBASIC = [f"N{i:02d}" for i in range(20)]
    MIN = 60
    RATIO = 0.4

    def _deck(self, counts):
        return deck_ga.DeckState(counts, self.MIN, self.RATIO)

    def _fill_nonbasics(self, counts, target):
        """Add `target` nonbasic copies (<=4 each) from NONBASIC."""
        rem = target
        for card in self.NONBASIC:
            add = min(4, rem)
            if add:
                counts[card] = counts.get(card, 0) + add
                rem -= add
            if rem == 0:
                break

    def test_above_floor_not_trimmed_and_lands_scale(self):
        counts = {"Forest": 13, "Swamp": 13}       # 26 lands
        self._fill_nonbasics(counts, 38)            # + 38 nonbasics = 64
        d = self._deck(counts)
        self.assertEqual(d.total(), 64)
        d.repair(self.LANDS, random.Random(1), self.NONBASIC)
        self.assertEqual(d.total(), 64)             # never trimmed back to 60
        self.assertEqual(d.lands(self.LANDS), 26)   # round(64 * 0.4)

    def test_below_floor_grows(self):
        counts = {"Forest": 12, "Swamp": 12}       # 24 lands
        self._fill_nonbasics(counts, 26)            # + 26 nonbasics = 50
        d = self._deck(counts)
        self.assertEqual(d.total(), 50)
        d.repair(self.LANDS, random.Random(1), self.NONBASIC)
        self.assertEqual(d.total(), 60)             # grown up to the floor
        self.assertEqual(d.lands(self.LANDS), 24)   # round(60 * 0.4)

    def test_basics_exempt_from_cap(self):
        counts = {"Mountain": 20}
        self._fill_nonbasics(counts, 40)            # 20 + 40 = 60
        d = self._deck(counts)
        d.repair(self.LANDS, random.Random(1), self.NONBASIC)
        self.assertEqual(d.counts.get("Mountain"), 20)   # basic land not capped
        self.assertTrue(all(n <= 4 for c, n in d.counts.items() if c not in self.LANDS))

    def test_land_identity_preserved_when_at_target(self):
        counts = {"Forest": 10, "Swamp": 14}       # 24 skewed lands
        self._fill_nonbasics(counts, 36)            # = 60
        d = self._deck(counts)
        d.repair(self.LANDS, random.Random(1), self.NONBASIC)
        self.assertEqual(d.counts.get("Forest"), 10)   # identity kept, not flattened
        self.assertEqual(d.counts.get("Swamp"), 14)
        self.assertEqual(d.lands(self.LANDS), 24)

    def test_grow_and_shrink_operators(self):
        class G:
            valid_stems = VariableDeckSizeTest.NONBASIC
            def name_for_stem(self, s):
                return s
            def neighbors(self, s, b):
                return [x for x in self.valid_stems if x != s]
        m = deck_ga.Mutator(G(), self.LANDS, 0.9, random.Random(1), self.NONBASIC)
        d = self._deck({"Mountain": 24, **{c: 4 for c in self.NONBASIC[:9]}})  # 60
        self.assertEqual(d.total(), 60)
        m.grow(d)
        self.assertEqual(d.total(), 61)
        m.shrink(d)
        self.assertEqual(d.total(), 60)


class FitnessFromRowsDetailedTest(unittest.TestCase):
    """PLAN.md §3.1/§3.2: continuous shaping, per-opponent scores, the
    consistency-penalized aggregate F, and the two behavioural descriptors."""

    # Controlled rows: life totals, turns, and winners set for shaping maths.
    R_C0_WIN_REF0 = "c0-vs-ref0,0,c0,ref0,111,0,c0,15,320,42000,20,-3,true,0,,,h1"
    R_C1_DRAW_REF0 = "c1-vs-ref0,0,c1,ref0,222,,,12,300,20000,15,15,true,0,,,h2"
    R_C1_DRAW_REF1 = "c1-vs-ref1,1,c1,ref1,333,,,14,300,20000,15,15,true,0,,,h3"
    R_C2_WIN_REF0 = "c2-vs-ref0,0,c2,ref0,444,0,c2,10,300,20000,15,15,true,0,,,h4"
    R_C2_LOSS_REF1 = "c2-vs-ref1,1,c2,ref1,555,1,ref1,10,300,20000,15,15,true,0,,,h5"

    CARD_META = {
        "Creature A": {"types": ["Creature"], "manaValue": 2.0, "colorIdentity": ["G"]},
        "Instant B": {"types": ["Instant"], "manaValue": 1.0, "colorIdentity": ["U"]},
        "Mountain": {"types": ["Land"], "manaValue": 0.0, "colorIdentity": []},
    }

    def test_legacy_fields_match_aggregate(self):
        rows = [self.R_C0_WIN_REF0]
        legacy = fitness_from_rows(rows, ["c0"], expected_per_candidate=1)
        detailed = deck_ga.fitness_from_rows_detailed(rows, ["c0"], expected_per_candidate=1)
        for k in ("wins", "losses", "draws", "games", "fitness", "incomplete"):
            self.assertEqual(legacy["c0"][k], detailed["c0"][k], k)

    def test_continuous_shaping_win(self):
        # c0 wins with life 20 vs -3: diff 2.3 -> 0.7 + 0.3*sigmoid(2.3).
        st = deck_ga.fitness_from_rows_detailed([self.R_C0_WIN_REF0], ["c0"], 1)
        self.assertAlmostEqual(
            st["c0"]["s_per_opp"]["ref0"], 0.7 + 0.3 * deck_ga._sigmoid(2.3), places=6)

    def test_draw_with_tied_life_scores_half(self):
        # Draw, life tied: i_win 0.5, diff 0 -> 0.35 + 0.3*0.5 = 0.5.
        st = deck_ga.fitness_from_rows_detailed([self.R_C1_DRAW_REF0], ["c1"], 1)
        self.assertAlmostEqual(st["c1"]["s_per_opp"]["ref0"], 0.5, places=6)

    def test_per_opponent_grouping(self):
        rows = [self.R_C1_DRAW_REF0, self.R_C1_DRAW_REF1]
        st = deck_ga.fitness_from_rows_detailed(rows, ["c1"], 2)
        self.assertEqual(set(st["c1"]["s_per_opp"]), {"ref0", "ref1"})

    def test_F_is_mean_minus_lambda_std(self):
        rows = [self.R_C2_WIN_REF0, self.R_C2_LOSS_REF1]
        st = deck_ga.fitness_from_rows_detailed(rows, ["c2"], 2, lambda_consistency=0.35)
        arr = np.array(list(st["c2"]["s_per_opp"].values()))
        self.assertAlmostEqual(st["c2"]["F"], float(arr.mean() - 0.35 * arr.std()), places=6)

    def test_consistency_penalty_favors_stable_matchups(self):
        # Same mean (0.5): c1 draws both opponents (std 0) vs c2 wins+loses
        # (std 0.35). The stable candidate must carry the higher F.
        cons = deck_ga.fitness_from_rows_detailed(
            [self.R_C1_DRAW_REF0, self.R_C1_DRAW_REF1], ["c1"], 2)
        pol = deck_ga.fitness_from_rows_detailed(
            [self.R_C2_WIN_REF0, self.R_C2_LOSS_REF1], ["c2"], 2)
        self.assertAlmostEqual(
            float(np.mean(list(cons["c1"]["s_per_opp"].values()))),
            float(np.mean(list(pol["c2"]["s_per_opp"].values()))), places=6)
        self.assertGreater(cons["c1"]["F"], pol["c2"]["F"])

    def test_behavior_x_is_mean_turns(self):
        st = deck_ga.fitness_from_rows_detailed([self.R_C0_WIN_REF0], ["c0"], 1)
        self.assertEqual(st["c0"]["behavior_x"], 15)

    def test_behavior_y_composition(self):
        decks = {"mix": {"Creature A": 2, "Instant B": 2, "Mountain": 20},
                 "allcre": {"Creature A": 4, "Mountain": 20},
                 "allinst": {"Instant B": 4, "Mountain": 20}}
        st = deck_ga.fitness_from_rows_detailed(
            [], ["mix", "allcre", "allinst"], 0,
            decks=decks, card_meta=self.CARD_META)
        self.assertAlmostEqual(st["mix"]["behavior_y"], 0.5)
        self.assertAlmostEqual(st["allcre"]["behavior_y"], 0.0)
        self.assertAlmostEqual(st["allinst"]["behavior_y"], 1.0)

    def test_behavior_y_none_without_card_meta(self):
        st = deck_ga.fitness_from_rows_detailed([self.R_C0_WIN_REF0], ["c0"], 1)
        self.assertIsNone(st["c0"]["behavior_y"])

    def test_empty_candidate_is_incomplete(self):
        st = deck_ga.fitness_from_rows_detailed([self.R_C0_WIN_REF0], ["ghost"], 4)
        self.assertTrue(st["ghost"]["incomplete"])
        self.assertEqual(st["ghost"]["games"], 0)
        self.assertEqual(st["ghost"]["F"], 0.0)


class HoeffdingUcbTest(unittest.TestCase):
    """PLAN.md §3: the Stage-1 racing gate's upper confidence bound."""

    def test_empty_scores_are_optimistic(self):
        self.assertEqual(deck_ga.hoeffding_ucb([]), 1.0)

    def test_ucb_is_at_least_the_mean(self):
        scores = [0.1, 0.2, 0.15]
        mean = sum(scores) / len(scores)
        self.assertGreaterEqual(deck_ga.hoeffding_ucb(scores), mean)

    def test_more_samples_narrow_the_bound(self):
        self.assertLess(deck_ga.hoeffding_ucb([0.2] * 100),
                        deck_ga.hoeffding_ucb([0.2] * 4))

    def test_higher_confidence_widens_the_bound(self):
        scores = [0.2] * 10
        self.assertGreater(deck_ga.hoeffding_ucb(scores, confidence=0.99),
                           deck_ga.hoeffding_ucb(scores, confidence=0.90))

    def test_bound_is_capped_at_one(self):
        self.assertLessEqual(deck_ga.hoeffding_ucb([1.0], confidence=0.999), 1.0)


class MESBArchiveTest(unittest.TestCase):
    """PLAN.md §1.1: the 2D behavioural archive, sliding boundaries, and
    best-per-cell incumbent replacement."""

    def _archive(self, grid=(2, 2), points=None):
        a = deck_ga.MESBArchive(grid_shape=grid)
        a.recalibrate(points if points is not None else
                      [(0, 0), (10, 10), (5, 5), (2, 8), (8, 2)])
        return a

    def test_insert_before_calibration_fails(self):
        a = deck_ga.MESBArchive(grid_shape=(2, 2))
        self.assertFalse(a.try_insert("x", 0.5, 5.0, 5.0))
        self.assertEqual(len(a), 0)

    def test_locate_cell_corners(self):
        a = self._archive()
        self.assertEqual(a.locate_cell(0.0, 0.0), (0, 0))
        self.assertEqual(a.locate_cell(10.0, 10.0), (1, 1))

    def test_replace_only_on_strictly_higher_F(self):
        a = self._archive()
        a.try_insert("low", 0.3, 0.0, 0.0)
        a.try_insert("higher", 0.6, 0.0, 0.0)
        a.try_insert("lower", 0.1, 0.0, 0.0)
        self.assertEqual(a.incumbents()[0]["name"], "higher")

    def test_distinct_cells_coexist(self):
        a = self._archive()
        a.try_insert("aggro", 0.7, 0.0, 0.0)
        a.try_insert("control", 0.5, 10.0, 10.0)
        self.assertEqual({i["name"] for i in a.incumbents()}, {"aggro", "control"})

    def test_recalibrate_rebins_without_losing_separated_elites(self):
        a = self._archive(points=[(0, 0), (10, 10), (5, 5)])
        a.try_insert("a", 0.7, 0.0, 0.0)
        a.try_insert("b", 0.6, 10.0, 10.0)
        # A similar distribution keeps the two extremes in distinct cells.
        a.recalibrate([(0, 0), (10, 10), (5, 5), (1, 1), (9, 9)])
        self.assertEqual({i["name"] for i in a.incumbents()}, {"a", "b"})

    def test_recalibrate_leaves_a_consistent_archive(self):
        a = self._archive(points=[(0, 0), (10, 10), (5, 5)])
        a.try_insert("a", 0.7, 0.0, 0.0)
        a.try_insert("b", 0.6, 10.0, 10.0)
        a.recalibrate([(4, 4), (6, 6), (5, 5)])  # tight new range
        for inc in a.incumbents():
            cell = a.locate_cell(inc["behavior_x"], inc["behavior_y"])
            self.assertEqual(a.cells[cell]["name"], inc["name"])
        self.assertLessEqual(len(a), 4)

    def test_sliding_boundaries_track_distribution(self):
        a = deck_ga.MESBArchive(grid_shape=(2, 2))
        a.recalibrate([(0, 0), (1, 1), (0.5, 0.5)])
        low = sum(a.x_bounds) / len(a.x_bounds)
        a.recalibrate([(100, 100), (101, 101), (100.5, 100.5)])
        high = sum(a.x_bounds) / len(a.x_bounds)
        self.assertGreater(high, low)

    def test_simulated_generation_sequence_bounded(self):
        a = self._archive()
        rng = random.Random(1)
        for gen in range(5):
            for i in range(6):
                a.try_insert(f"g{gen}_c{i}", rng.random(),
                             rng.uniform(0, 10), rng.uniform(0, 10))
        self.assertLessEqual(len(a), 4)  # at most grid_shape[0] * grid_shape[1]
        for inc in a.incumbents():
            self.assertGreaterEqual(inc["F"], 0.0)


class _FakeGraph:
    """A CardGraph stand-in with a hand-controlled neighbour map."""

    def __init__(self, neighbour_map, stem_to_name):
        self._neighbours = neighbour_map
        self._names = stem_to_name

    def neighbors(self, stem, budget):
        return list(self._neighbours.get(stem, []))

    def name_for_stem(self, stem):
        return self._names.get(stem, stem)


class VectorMutatorTest(unittest.TestCase):
    """PLAN.md §4.2: the four mutation operators on a SpellGenome."""

    CARD_META = {
        "Alpha": {"manaValue": 1.0, "colorIdentity": ["G"], "types": ["Creature"]},
        "Alpha2": {"manaValue": 2.0, "colorIdentity": ["G"], "types": ["Creature"]},
        "Beta": {"manaValue": 1.0, "colorIdentity": ["U"], "types": ["Instant"]},
        "Gamma": {"manaValue": 3.0, "colorIdentity": ["R"], "types": ["Creature"]},
    }
    GRAPH = _FakeGraph(
        {"alpha": ["alpha2", "beta"], "alpha2": ["alpha", "beta"],
         "beta": ["alpha", "alpha2"], "gamma": []},
        {"alpha": "Alpha", "alpha2": "Alpha2", "beta": "Beta", "gamma": "Gamma"})

    def _mutator(self, seed=1, **kw):
        return deck_ga.VectorMutator(self.GRAPH, self.CARD_META, random.Random(seed), **kw)

    def test_slot_tuning_stays_within_identity(self):
        m = self._mutator()
        new, ops = m._slot_tuning(SpellGenome({"Alpha": 4, "Alpha2": 2}))
        # Beta (U) is a neighbour but off the green identity, so it never enters.
        self.assertNotIn("Beta", new.counts)
        self.assertTrue(all(0 < n <= 4 for n in new.counts.values()))
        self.assertTrue(all(c in self.CARD_META for c in new.counts))

    def test_copy_rebalance_is_size_neutral_and_capped(self):
        m = self._mutator()
        new, ops = m._copy_rebalance(SpellGenome({"Alpha": 4, "Alpha2": 2}))
        self.assertEqual(sum(new.counts.values()), 6)
        self.assertTrue(all(n <= 4 for n in new.counts.values()))

    def test_synergy_package_stays_legal(self):
        m = self._mutator()
        new, ops = m._synergy_package(SpellGenome({"Alpha": 4, "Alpha2": 4, "Beta": 2}))
        self.assertTrue(all(0 < n <= 4 for n in new.counts.values()))
        self.assertTrue(any(o.startswith("syn-") for o in ops))

    def test_splash_adds_off_identity_card(self):
        m = self._mutator()
        # Mono-green; Beta (U) is a neighbour outside the identity.
        new, ops = m._color_splash(SpellGenome({"Alpha": 4, "Alpha2": 2}))
        self.assertIn("Beta", new.counts)
        self.assertTrue(any(o.startswith("splash") for o in ops))

    def test_pivot_sheds_rarest_colour(self):
        m = self._mutator()
        # G/U/R with red clearly rarest (one card): the pivot prunes it.
        new, ops = m._color_splash(SpellGenome({"Alpha": 4, "Beta": 4, "Gamma": 1}))
        self.assertNotIn("Gamma", new.counts)
        self.assertTrue(any(o.startswith("pivot") for o in ops))

    def test_telemetry_biases_slot_choice(self):
        # A huge removal weight on Alpha2 makes it the near-certain swap source.
        m = self._mutator(seed=3, telemetry={"Alpha2": 1000.0})
        genome = SpellGenome({"Alpha": 2, "Alpha2": 2})  # room to swap into
        swapped_from_alpha2 = 0
        for _ in range(20):
            new, ops = m._slot_tuning(genome.clone())
            if any("Alpha2->" in o for o in ops):
                swapped_from_alpha2 += 1
        self.assertGreater(swapped_from_alpha2, 15)

    def test_mutate_always_produces_a_legal_genome(self):
        m = self._mutator(seed=7)
        genome = SpellGenome({"Alpha": 4, "Alpha2": 3, "Beta": 2})
        for _ in range(50):
            new, ops = m.mutate(genome.clone())
            self.assertTrue(all(0 < n <= 4 for n in new.counts.values()))
            self.assertTrue(all(c in self.CARD_META for c in new.counts))


class EpsilonLexicaseTest(unittest.TestCase):
    """PLAN.md §1.2: ε-lexicase selects non-compromising parents, not just the
    aggregate leader."""

    # Rock-paper-scissors: A/B/C each dominate a different opponent, so their
    # aggregate scores tie and only the per-opponent filter tells them apart.
    RPS = {
        "A": {"opp1": 1.0, "opp2": 0.0, "opp3": 0.0},
        "B": {"opp1": 0.0, "opp2": 1.0, "opp3": 0.0},
        "C": {"opp1": 0.0, "opp2": 0.0, "opp3": 1.0},
    }
    OPPONENTS = ["opp1", "opp2", "opp3"]

    def test_selects_all_non_compromising_candidates(self):
        selected = {deck_ga.epsilon_lexicase_select(
            ["A", "B", "C"], self.RPS, self.OPPONENTS, 0.04, random.Random(s))
            for s in range(60)}
        # Aggregate ranking would tie and always pick the same one; lexicase
        # reaches every specialist depending on the shuffled opponent order.
        self.assertEqual(selected, {"A", "B", "C"})

    def test_epsilon_band_admits_near_best(self):
        scores = {"A": {"opp1": 1.0}, "B": {"opp1": 0.97}}
        wide = {deck_ga.epsilon_lexicase_select(
            ["A", "B"], scores, ["opp1"], 0.04, random.Random(s)) for s in range(20)}
        self.assertEqual(wide, {"A", "B"})  # B is within 0.03 of A -> survives
        narrow = {deck_ga.epsilon_lexicase_select(
            ["A", "B"], scores, ["opp1"], 0.01, random.Random(s)) for s in range(20)}
        self.assertEqual(narrow, {"A"})     # B is 0.03 behind, outside 0.01

    def test_empty_pool_returns_none(self):
        self.assertIsNone(deck_ga.epsilon_lexicase_select([], {}, ["opp1"], 0.04,
                                                          random.Random(0)))

    def test_single_candidate_always_wins(self):
        self.assertEqual(
            deck_ga.epsilon_lexicase_select(["only"], {"only": {"opp1": 0.1}},
                                            ["opp1", "opp2"], 0.04, random.Random(0)),
            "only")


class MesbLexicaseTest(unittest.TestCase):
    """End-to-end: mesb-lexicase breeds solver-built offspring from the archive."""

    CARD_META = {
        "Alpha": {"manaCost": "{G}", "manaValue": 1.0, "colorIdentity": ["G"], "types": ["Creature"]},
        "Beta": {"manaCost": "{1}{G}", "manaValue": 2.0, "colorIdentity": ["G"], "types": ["Creature"]},
        "Gamma": {"manaCost": "{2}{G}", "manaValue": 3.0, "colorIdentity": ["G"], "types": ["Creature"]},
        "Delta": {"manaCost": "{G}", "manaValue": 1.0, "colorIdentity": ["G"], "types": ["Creature"]},
    }
    LANDS = {"Forest", "Swamp", "Mountain", "Island", "Plains", "Wastes"}
    GENOME = SpellGenome({"Alpha": 4, "Beta": 4, "Gamma": 4, "Delta": 4})

    def _context(self, seed=0, **overrides):
        solver = ManaBaseSolver(self.LANDS)
        archive = deck_ga.MESBArchive(grid_shape=(10, 10))
        archive.recalibrate([(0, 0), (5, 5), (10, 10)])
        archive.try_insert("A", 0.5, 0.0, 0.0)
        archive.try_insert("B", 0.4, 5.0, 5.0)
        archive.try_insert("C", 0.3, 10.0, 10.0)
        fields = dict(
            ranked=[], population_size=8, elites=0, mutations_per_child=1,
            budget=0.9, graph=_FakeGraph({"alpha": []}, {"alpha": "Alpha"}),
            lands=self.LANDS, fill_universe=["Alpha"], rng=random.Random(seed),
            strategy_params={"epsilon": 0.04},
            opp_scores=EpsilonLexicaseTest.RPS,
            archive=archive,
            genomes={"A": self.GENOME.clone(), "B": self.GENOME.clone(),
                     "C": self.GENOME.clone()},
            solver=solver, card_meta=self.CARD_META, deck_size=60, land_ratio=0.4)
        fields.update(overrides)
        return deck_ga.BreedContext(**fields)

    def test_registered_in_strategies(self):
        self.assertIn("mesb-lexicase", deck_ga.BREED_STRATEGIES)

    def test_breed_produces_solver_built_offspring(self):
        children = deck_ga.breed_mesb_lexicase(self._context(seed=1))
        self.assertEqual(len(children), 8)
        for ch in children:
            self.assertIn(ch.parent_a, {"A", "B", "C"})
            self.assertGreaterEqual(ch.deck.total(), 60)
            self.assertGreater(
                sum(n for c, n in ch.deck.counts.items() if c in deck_ga.BASIC_LANDS), 0)

    def test_breed_requires_new_pipeline_fields(self):
        with self.assertRaises(SystemExit):
            deck_ga.breed_mesb_lexicase(self._context(seed=1, archive=None))


class SeedingTest(unittest.TestCase):
    """PLAN.md §2: three-tier gen-0 seeding — legal, diverse, reproducible."""

    def _card_meta(self):
        meta = {}
        for i in range(5):
            meta[f"G1_{i}"] = {"manaCost": "{G}", "manaValue": 1.0, "colorIdentity": ["G"],
                               "types": ["Creature"], "edhrecRank": 100 + i}
        for i in range(5):
            meta[f"G2_{i}"] = {"manaCost": "{1}{G}", "manaValue": 2.0, "colorIdentity": ["G"],
                               "types": ["Creature"], "edhrecRank": 200 + i}
        for i in range(4):
            meta[f"G3_{i}"] = {"manaCost": "{2}{G}", "manaValue": 3.0, "colorIdentity": ["G"],
                               "types": ["Creature"], "edhrecRank": 300 + i}
        for i in range(3):
            meta[f"G4_{i}"] = {"manaCost": "{3}{G}", "manaValue": 4.0, "colorIdentity": ["G"],
                               "types": ["Creature"], "edhrecRank": 400 + i}
        for i in range(3):
            meta[f"R1_{i}"] = {"manaCost": "{R}", "manaValue": 1.0, "colorIdentity": ["R"],
                               "types": ["Creature"], "edhrecRank": 500 + i}
        for i in range(3):
            meta[f"B1_{i}"] = {"manaCost": "{B}", "manaValue": 1.0, "colorIdentity": ["B"],
                               "types": ["Creature"], "edhrecRank": 600 + i}
        meta["Forest"] = {"manaCost": None, "manaValue": 0.0, "colorIdentity": ["G"],
                          "types": ["Land"], "edhrecRank": None}
        return meta

    def _graph(self, meta):
        green = [c for c in meta if c.startswith("G")]
        stem_to_name = {norm_name(c): c for c in meta}
        neighbour_map = {norm_name(c): [norm_name(x) for x in green if x != c] for c in green}
        return _FakeGraph(neighbour_map, stem_to_name)

    def test_tier_counts(self):
        self.assertEqual(seeding.tier_counts(20), (6, 10, 4))  # 30 / 50 / 20

    def test_tier_mix(self):
        meta = self._card_meta()
        seeds = [SpellGenome({"G1_0": 4, "G2_0": 4, "G3_0": 4})]
        out = seeding.generate_seeds(20, meta, self._graph(meta), random.Random(1),
                                     seed_genomes=seeds)
        self.assertEqual(len(out), 20)
        tiers = [t for _, t in out]
        self.assertEqual(tiers.count("shell"), 6)
        self.assertEqual(tiers.count("anchor"), 10)
        self.assertEqual(tiers.count("walk"), 4)

    def test_genomes_are_legal(self):
        meta = self._card_meta()
        out = seeding.generate_seeds(15, meta, self._graph(meta), random.Random(2))
        for g, _ in out:
            self.assertTrue(all(0 < n <= 4 for n in g.counts.values()))
            self.assertTrue(all(c in meta for c in g.counts))
            self.assertNotIn("Forest", g.counts)  # lands never enter a genome

    def test_genomes_are_diverse(self):
        meta = self._card_meta()
        out = seeding.generate_seeds(12, meta, self._graph(meta), random.Random(3))
        distinct = {tuple(sorted(g.counts.items())) for g, _ in out}
        self.assertGreater(len(distinct), 3)

    def test_reproducible_from_seed(self):
        meta = self._card_meta()

        def run():
            return [(dict(g.counts), t) for g, t in
                    seeding.generate_seeds(10, meta, self._graph(meta), random.Random(42))]

        self.assertEqual(run(), run())

    def test_shell_stays_near_its_seed(self):
        # A perturbed shell keeps most of the seed genome's card mass.
        meta = self._card_meta()
        seed = SpellGenome({"G1_0": 4, "G1_1": 4, "G2_0": 4, "G2_1": 4,
                            "G3_0": 4, "G3_1": 4, "G4_0": 4, "G4_1": 4})  # 32 spells
        out = seeding.generate_seeds(6, meta, self._graph(meta), random.Random(5),
                                     seed_genomes=[seed], tier_mix=(1.0, 0.0, 0.0))
        self.assertTrue(all(t == "shell" for _, t in out))
        seed_mass = set(seed.counts)
        for g, _ in out:
            shared = sum(min(n, seed.counts.get(c, 0)) for c, n in g.counts.items())
            # At most 16 of 32 slots mutated, so most mass is retained.
            self.assertGreaterEqual(shared, 16)


if __name__ == "__main__":
    unittest.main(verbosity=2)