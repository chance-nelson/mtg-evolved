# Evolution Pipeline Implementation Plan

Implements `PLAN.md` (Evolutionary Deckbuilding Architecture) on the `mtg-evolved`
platform. This plan folds in the agreed simplification: **the Stage 0 ML surrogate
is dropped.** The evaluation funnel becomes a deterministic static gate plus a
two-stage race (Stage 1 fast race → Stage 2 full verification). No ML, no new
runtime dependency, and per-card engine telemetry becomes optional rather than a
prerequisite.

The two hardest infrastructure pieces already exist and are not rebuilt here:
the distributed compute backbone (`tools/distributed/`) and the card-similarity
vector DB (`CardGraph` over `reports/deck_ga_matrix.npy`). This plan is the
algorithmic layer on top.

Conventions carried through: Python stdlib + numpy only; hermetic tests;
archive-don't-delete; additive features behind config flags so existing epochs
keep running; Docker for builds; local commits only.

---

## 0. Scope and simplifications

**In scope (Phase 1, Python-only):**
- Spell/land genome separation with a deterministic mana-base solver.
- Continuous fitness shaping + consistency-penalized aggregate + per-opponent breakdown.
- MAP-Elites archive with sliding boundaries (MESB).
- ε-lexicase parent selection.
- Three-tier generation-0 seeding.
- Vector mutation operators (random-slot form; telemetry-weighted form deferred).
- Two-stage racing funnel (static gate → Stage 1 race → Stage 2 verify).

**Deferred (optional, later phases):**
- Per-card engine telemetry (Phase 2) — only needed for telemetry-weighted
  mutation. Random-slot mutation works without it.
- Telemetry-weighted mutation operators (Phase 2).
- PSRO / Nash-weighted dynamic gauntlet (Phase 3).
- ~~Stage 0 ML surrogate~~ — dropped permanently. Replaced by the static gate
  (legality + solver castability) and Stage 1 racing as the filter.

---

## 1. Architecture: how it fits the existing platform

Division of labor already exists and is extended, not replaced:

- **`tools/deck_ga.py` owns evolution logic.** It already exposes
  `BREED_STRATEGIES`, `BreedContext`, `Individual`, `DeckState`, `Mutator`,
  `CardGraph`, and `fitness_from_rows`. The C2 breeds through the same registry
  (`c2_core.py` imports `deck_ga`). New selection, mutation, seeding, and
  fitness logic lands here as pure, hermetically-testable functions.
- **`tools/distributed/c2_core.py` owns scheduling and persistence.** It already
  plans generations (`_plan_generation`), enqueues work
  (`_enqueue_games`), aggregates results (`check_generations` →
  `fitness_from_rows`), and breeds (`advance_generation`). New needs: archive
  persistence, staged (funnel) enqueueing, and per-opponent score aggregation.
- **`tools/deck_ga_db.py`** wraps the single SQLite DB. Schema additions go here
  with a versioned migration.
- **The engine is untouched in Phase 1.** Games already emit the 17-column
  results row (winner, turns, life totals, draws) and support paired seeds and
  seat mirroring (`poolSeedFor`), which is exactly what the racing stages need.

Data sources (live in the `mtg-bot` data workspace, symlinked into the repo):
- `card_database/atomic_cards.json` — Scryfall-shaped card metadata
  (`manaCost`, `manaValue`, `types`, `subtypes`, `colorIdentity`, `text`,
  `edhrecRank`). 34,633 entries.
- `reports/deck_ga_matrix.npy` + `.names`, `vectors/*.mtgvec` — the 34,625 ×
  1056 similarity matrix behind `CardGraph.neighbors`.
- `reports/dfc_face_map.json` — DFC face resolution (mutation sources).

---

## 2. Locked design decisions

| # | Decision | Choice |
|---|----------|--------|
| D1 | Genome | Spells only. Lands are solver output, never mutated. |
| D2 | Land count | `clamp(round(16 + 3.14·avg_spell_mv − 0.5·cheap_ramp_count), 18, 27)`, spells padded/trimmed to hit 60. |
| D3 | Land allocation | Weighted color-pip demand (early-turn pips weighted higher), greedy dual/fetch → basic fill. |
| D4 | Land mana data | Parse oracle `text` for `Add {X}` / `enters tapped`; basics from subtype. Cache a land table at startup. |
| D5 | Fitness | `F = mean_m(s̄_m) − λ·std_m(s̄_m)`, `s_i = 0.7·I(win) + 0.3·sigmoid((life_self − life_opp)/10)`, λ ∈ [0.25, 0.5]. |
| D6 | Archive | 10×10 MESB. X = mean game length (pacing). Y = non-creature spell ratio (composition). Sliding percentile boundaries. One incumbent per cell. |
| D7 | Selection | ε-lexicase over per-opponent scores, sampling from occupied cells. ε ∈ [0.03, 0.05]. |
| D8 | Evaluation | Static gate (legality + castability) → Stage 1 (2 paired games/opponent, UCB90 vs cell incumbent) → Stage 2 (full gauntlet, incremental checkpoints). |
| D9 | Seeding | 30% perturbed shells / 50% vector-cluster anchors / 20% curve-constrained random walks. Staples by `edhrecRank`. |
| D10 | Compatibility | All new behavior behind `EpochConfig` flags. Existing strategies and epochs unchanged. |

---

## 3. Phase 1 — Python-only core

Each item lists **What**, **Where**, **Depends**, **Test**, **Done when**.

### 3.1 Mana-base solver + spell/land genome separation

**What.** A `SpellGenome` type (ordered `(card, count)` non-land slots, 33–42
entries) and a `ManaBaseSolver` that turns a spell genome into a legal 60-card
`DeckState`. Solver steps: land count (D2), spell pad/trim to 60, weighted
color-pip demand, greedy land allocation (D3), color-identity restriction.

**Where.** New `tools/mana_solver.py` (keep `deck_ga.py` from growing further).
Exports: `SpellGenome`, `ManaBaseSolver`, `build_land_table(card_db)`,
`castability_score(deck) -> float`. Reuses `deck_ga.CardGraph` for vectors and
the existing `land_names()` / `BASIC_LANDS` / `resolve_to_engine`.

**Land table.** At startup, parse `atomic_cards.json` for every card whose
`types` contains `Land`: record produced colors (from `text` `Add {…}` patterns
and basic-land subtypes) and `enters_tapped` (from the "enters tapped" clause).
Cache to `reports/land_table.json` (archive-don't-delete; regenerate on miss).
Exotic lands the parser misreads fall back to the curated basics — acceptable
for v1, patchable later.

**Interaction with existing code.** `DeckState` stays the evaluation artifact
(the engine consumes a full 60-card `.dck`). The solver is the only thing that
writes lands. `DeckState.repair()`'s proportional `land_ratio` logic becomes the
fallback path for legacy decks; the solver supersedes it for evolved genomes.

**Depends.** Nothing (foundational).

**Test.** Hermetic fixtures: synthetic spell genomes → assert land count in
range, total == 60, color allocation covers pip demand, no illegal colors,
copy cap respected (basics exempt). Castability returns 1.0 for a coherent
mono-color curve and < 0.85 for a 5-color pile.

**Done when.** `build_60(spell_genome)` returns a legal, engine-loadable deck
for every seed deck's extracted spell genome, and `castability_score` separates
coherent from incoherent lists.

---

### 3.2 Detailed fitness: shaping, consistency, per-opponent, descriptors

**What.** Extend aggregation from a single win-rate to the full fitness model:
per-game continuous score (D5), per-opponent mean `s̄_m`, consistency-penalized
aggregate `F`, and behavioral descriptors (pacing = mean turns; composition =
non-creature spell ratio / mean MV).

**Where.** `tools/deck_ga.py`. Add `fitness_from_rows_detailed(rows,
candidates, decks, expected_per_candidate) -> dict` returning, per candidate:
`{F, s_per_opp, wins, losses, draws, games, behavior_x, behavior_y}`. Keep the
existing `fitness_from_rows` (aggregate win rate) untouched for legacy
strategies. Sigmoid + mean/std via numpy.

**Data source.** The `rows` are already results.csv rows (17 columns) carrying
`matchup`/opponent identity, `turns`, `seat0Life`/`seat1Life`, winner, draws.
Per-opponent grouping keys on the opponent field. Composition descriptor needs
the candidate's deck (card types/MV from `atomic_cards.json`).

**Depends.** 3.1 (deck metadata), nothing else.

**Test.** Synthetic game rows: assert sigmoid shaping caps overkill, `F` drops
as per-opponent variance rises, descriptors land in expected ranges for an
aggro vs control fixture.

**Done when.** One call returns `F`, per-opponent scores, and both descriptors
for a batch of candidates, and legacy `fitness_from_rows` still passes its
existing tests.

---

### 3.3 MAP-Elites archive (MESB)

**What.** A 10×10 grid archive over (pacing, composition). Candidates are
binned into cells; each cell keeps the single highest-`F` incumbent. Sliding
boundaries recompute cell edges from percentiles of evaluated decks on a
schedule. Selection pool = incumbents of occupied cells.

**Where.** Logic in `tools/deck_ga.py` (`class MESBArchive`: `try_insert`,
`incumbents`, `locate_cell`, `recalibrate`). Persistence in the C2 DB: new
columns on `candidates` (`behavior_x`, `behavior_y`, `cell_x`, `cell_y`,
`fitness_F`) plus an `archive_state` row in `meta` for boundary calibration.
`c2_core.check_generations` calls `archive.try_insert` after aggregation.

**Descriptor flow.** `fitness_from_rows_detailed` supplies `behavior_x/y`; the
C2 stores them and assigns cells; `recalibrate` runs every K generations.

**Depends.** 3.2 (descriptors + `F`).

**Test.** Synthetic candidates with known descriptors: assert cell assignment,
incumbent replacement only on higher `F`, sliding-boundary recalculation shifts
edges with the distribution.

**Done when.** An archive persists across a simulated generation sequence,
replaces incumbents correctly, and recalibrates boundaries without losing cells.

---

### 3.4 ε-lexicase parent selection

**What.** A breeding strategy that selects parents by per-opponent non-
compromise rather than aggregate win rate (D7). Sample a pool from occupied
archive cells, shuffle the M opponents, filter to candidates within ε of the
best per opponent, return the survivor(s) to breed.

**Where.** `tools/deck_ga.py`. New `breed_mesb_lexicase(ctx)` registered in
`BREED_STRATEGIES` as `"mesb-lexicase"`. Extend `BreedContext.__slots__` with
`opp_scores` (candidate → `{opponent: s̄}`) and `archive` (incumbents). Children
are produced by the mutation operators (3.6).

**Depends.** 3.2 (per-opponent scores), 3.3 (archive incumbents), 3.6 (mutation).

**Test.** Synthetic archive: assert the selected parent is non-compromising
(wins some opponent others lose), ε-filtering admits near-best candidates, ties
break uniformly. Reuse the `_hand_deck` helper pattern from
`test_deck_ga.py`.

**Done when.** `"mesb-lexicase"` is selectable via `--breed-strategy` and via
`EpochConfig.breed_strategy`, and selects different parents than aggregate
ranking on a rock-paper-scissors fixture.

---

### 3.5 Three-tier generation-0 seeding

**What.** Generate gen 0 from three tiers (D9) instead of only supplied `.dck`
files: perturbed archetype shells (30%), vector-cluster anchors (50%),
curve-constrained random walks (20%). All emit `SpellGenome`s the solver builds.

**Where.** New `tools/seeding.py`. Exports
`generate_seeds(n, card_db, graph, land_solver, rng, tier_mix) -> list[SpellGenome]`.
- Tier 1: extract spell genomes from existing `deck_database/dck/*.dck`, apply
  high-temperature vector mutation to 12–16 slots.
- Tier 2: sample anchor cards, query `CardGraph.neighbors` within color
  identity, fill staples by `edhrecRank`, enforce a bell curve peaking at MV 2.
- Tier 3: sample 1–2 color cards weighted by `edhrecRank` playability under hard
  curve quotas.

**C2 integration.** New `EpochConfig.seed_strategy` (`"files"` default = current
behavior, or `"tiers"`). `_plan_generation` gen-0 path calls `generate_seeds`
when `"tiers"`. `seed_decks` still honored as the tier-1 shell pool.

**Depends.** 3.1 (solver), vector DB, `atomic_cards.json` (`edhrecRank`).

**Test.** Assert tier proportions, curve quotas, color-identity containment,
and that every seed solves to a legal 60-card deck. Deterministic under a fixed
seed.

**Done when.** `seed_strategy="tiers"` produces a legal, diverse gen 0 with the
target tier mix, reproducible from a seed.

---

### 3.6 Vector mutation operators (random-slot form)

**What.** Four operators on `SpellGenome` (PLAN.md §4.2), v1 without telemetry
weights (slot choice uniform or by simple heuristic):
1. Slot tuning — swap 1–2 cards for `CardGraph.neighbors` within ±1 MV and the
   deck's color identity.
2. Copy-count rebalance — move copies between cards, no new cards.
3. Synergy package injection — remove 1–2 playsets, inject a co-cluster anchor's
   neighbors as a package.
4. Color splash/pivot — relax color filtering for one splash color or prune a
   minor color; reject if solver castability < 0.85.

**Where.** `tools/deck_ga.py` — a `VectorMutator` (or extend `Mutator`) with
`mutate_genome(genome) -> SpellGenome`. Each mutation is followed by
`solver.build_60` so the evaluated deck is always solver-legal.

**Telemetry hook (for Phase 2).** Slot-choice weights come from an injected
`telemetry` argument defaulting to uniform. Phase 2 supplies real weights
without changing the operator signatures.

**Depends.** 3.1 (solver), vector DB.

**Test.** Each operator yields a legal, color-constrained, solver-buildable
genome; splash/pivot rejects incoherent splashes; deterministic under a seed.

**Done when.** The four operators are exercised by `breed_mesb_lexicase` and
produce legal offspring on a fixture deck.

---

### 3.7 Two-stage racing funnel (static gate → race → verify)

**What.** Replace "enqueue every game for the generation" with a staged funnel
(D8), no ML:
- **Static gate (Stage 0, deterministic):** legality (60 cards, 4-copy, color
  identity) + `castability_score ≥ 0.85`. Reject failures before any game.
- **Stage 1 (race):** 2 paired games per opponent (1 on play, 1 on draw; CRN via
  paired seeds + seat mirroring). Compute UCB90 of aggregate `F`. If
  `UCB90 < F` of the target archive cell incumbent, discard.
- **Stage 2 (verify):** full gauntlet (120–200 games) in small increments,
  racing the cell incumbent at each checkpoint. Replace the incumbent if final
  `F` beats it. Append to the replay/log store.

**Where.**
- UCB / racing math: `tools/deck_ga.py` (`f_estimate`, `race_checkpoint`, `race_precise`) —
  numpy, hermetic.
- C2 orchestration: `c2_core._enqueue_games` gains a `stage` parameter; new
  `stage` column on `work_units` (default 1). `check_generations` splits into
  per-stage completion: when Stage 1 units for a candidate finish, evaluate the
  UCB gate, enqueue that candidate's Stage 2 units (or mark discarded). When
  Stage 2 finishes, insert into the archive and advance.
- Config: `EpochConfig.funnel` (`{"stage1_games_per_opp": 2, "stage2_max_games":
  160, "ucb": 0.90, "castability_min": 0.85}`), default off (legacy
  all-at-once behavior preserved).

**Schema migration.** Version the DB (`meta.schema_version`). Migration adds
`work_units.stage`, the `candidates` archive columns, and any Phase 1 tables,
via `ALTER TABLE … ADD COLUMN` guarded by a version check. Existing DBs upgrade
in place; no data loss.

**Depends.** 3.2 (F + per-opponent), 3.3 (cell incumbents for the UCB gate).

**Test.** Synthetic results: UCB gate discards a clearly-losing candidate and
admits a borderline one; staged enqueue creates the right unit counts per stage;
a discarded candidate never gets Stage 2 units; migration is idempotent.

**Done when.** A full epoch runs gen 0 → breed → Stage 1 → Stage 2 → archive
insert with the funnel on, and the same epoch runs unchanged with the funnel
off.

---

### 3.8 Integration, config, and migration

**What.** Wire 3.1–3.7 behind `EpochConfig` flags; add the admin-panel surfaces
(archive occupancy, funnel stage progress, per-opponent heatmaps); update docs.

**Where.**
- `c2_core.EpochConfig`: `seed_strategy`, `funnel`, `archive_grid`,
  `fitness_lambda`, `lexicase_epsilon`, `boundary_recalibrate_every`.
- `c2_server._handle_create_epoch`: validate the new fields.
- `tools/distributed/admin.html`: archive grid view + funnel stage columns.
- `docs/deck-ga.md`, `docs/distributed-ga.md`: document the new model.

**Depends.** 3.1–3.7.

**Test.** End-to-end hermetic epoch (synthetic engine) with all flags on; admin
API returns archive + funnel state; a config with an unknown flag fails
loudly.

**Done when.** `POST /api/epochs` accepts the new options, an epoch runs the
full pipeline, and the admin panel shows archive + funnel progress.

---

## 4. Phase 2 — Engine telemetry (optional)

Only needed for telemetry-weighted mutation. Deferred until Phase 1 is
proving out.

- **2a. Per-card telemetry collector (engine, Kotlin).** Extend the existing
  `featureCollector` / action-stream hooks in
  `ai/src/test/kotlin/com/wingedsheep/ai/arena/`. Capture per card per game:
  `drawn_count`, `cast_count` (from action-stream entries, which already carry
  `CastSpell.cardId`), `dead_in_hand` (final `GameState` hand inspection). Emit
  a telemetry sidecar row per game. Scoped additive change — the hooks exist;
  this is capture-and-emit, not game-loop surgery. Gate behind a flag (the raw
  stream costs a string per action).
- **2b. Telemetry ingestion (Python).** Parse the sidecar into the C2 DB (new
  `card_telemetry` table); aggregate `dead_in_hand_losses`, `cast_win_delta`.
- **2c. Telemetry-weighted mutation.** Feed `removal_weight(c)` into the 3.6
  operators via the injected `telemetry` argument (signature already reserved).

**Depends.** Phase 1 complete. **Risk.** Engine change requires an engine
rebuild + redeploy to the fleet hosts; keep it behind a flag and validate on a
small epoch first.

---

## 5. Phase 3 — Metagame: PSRO / Nash gauntlet (optional)

- **3a. Payoff matrix + Nash weights.** Aggregate the historical per-opponent
  payoff matrix from the DB. Compute equilibrium weights by **replicator
  dynamics** (numpy ODE) — not LP, which would need scipy and violate the
  stdlib-only rule.
- **3b. Dynamic gauntlet injection.** Every K generations, snapshot top elites
  from distinct archive regions into an expanding/rotating opponent pool; weight
  matchup importance by the Nash distribution so decks aren't over-rewarded for
  farming redundant archetypes.

**Where.** `tools/deck_ga.py` (weights), `c2_core` (pool rotation + schema for
the expanding pool). **Depends.** Phase 1 (archive + per-opponent scores).

---

## 6. Build order and first steps

Sequence for earliest demonstrable value; each step is independently testable.

1. **3.1 mana solver + spell/land genome** — foundational; everything consumes
   solver-built decks. *Start here.*
2. **3.2 detailed fitness** — unlocks the real fitness signal (per-opponent +
   shaping + consistency).
3. **3.3 MAP-Elites archive** — diversity-preserving storage.
4. **3.4 ε-lexicase** — first new selection strategy on the archive.
5. **3.6 vector mutation operators** — coherent offspring (random-slot form).
6. **3.5 three-tier seeding** — better gen 0.
7. **3.7 two-stage funnel** — compute-efficient evaluation (+ DB migration).
8. **3.8 integration + admin + docs** — tie it together, ship behind flags.

Steps 1–2 alone already improve deck quality (solver-built mana bases +
shaped, consistency-penalized fitness) without touching selection. Steps 3–5
deliver the diversity-preserving selection core. Step 7 is the largest C2
change and lands after the algorithmic pieces are stable.

---

## 7. Testing strategy

- **Hermetic, no engine, no real card DB.** Synthetic fixtures (small
  `atomic_cards.json` slices, hand-built decks, synthetic game rows), matching
  `test_deck_ga.py` conventions. A fresh clone is the authoritative check.
- **One test module per new unit:** `test_mana_solver.py`,
  `test_fitness_detailed.py`, `test_mesb_archive.py`, `test_lexicase.py`,
  `test_seeding.py`, `test_vector_mutators.py`, `test_funnel.py`, plus
  migration tests for the schema.
- **Determinism.** Every generator/mutation/selector takes an explicit `rng`
  seed; tests assert reproducibility.
- **Compatibility guards.** Existing `test_deck_ga.py` and the C2 tests must
  pass unchanged — the new model is additive.
- **Engine (Phase 2 only).** Kotlin-side telemetry tests run in the engine's
  own suite; Python-side ingestion tested against captured sidecar fixtures.

Run: `python3 -m unittest discover -s tools -p "test_*.py" -t tools`.

---

## 8. Rollout and backward compatibility

- **Flag-gated.** `seed_strategy`, `funnel`, and the new breed strategies default
  to current behavior. An epoch that omits them runs exactly as today.
- **DB migration is additive and versioned.** `ALTER TABLE … ADD COLUMN` +
  `meta.schema_version`; idempotent; no rewrite of existing rows.
- **Ship incrementally.** Land 3.1–3.2 first, run one epoch with solver-built
  seeds + detailed fitness, compare `F` against the legacy win-rate baseline.
  Then enable archive + lexicase. Funnel last.
- **Compute budget.** The funnel's early termination is the compute control:
  Stage 1 kills weak decks after ~16–24 games before they reach the 120–200
  game Stage 2. Expect higher per-generation cost than the current ~1,900
  games; offset by discarding losers early and by adding workers if needed.

---

## 9. Risks and open questions

- **Mana-solver fidelity.** Oracle-text parsing covers common land patterns but
  will misread exotic lands (mana doublers, utility lands). Mitigation: curated
  fallback table; validate against the 23 existing decks' real mana bases.
- **Funnel vs batch model.** Staged enqueueing is the key C2 change. The design
  keeps the queue primitive (work units + leases) and adds a `stage` dimension;
  `check_generations` becomes stage-aware. Needs care around partial-stage
  completion and lease expiry.
- **Descriptor validity.** Pacing (mean turns) and composition (non-creature
  ratio) must actually separate archetypes. Validate on the 23 decks before
  trusting the grid; swap the Y axis (mean MV vs creature ratio) if clustering
  is poor.
- **Schema migration on a live DB.** Migrate only with the C2 stopped and
  workers drained; back up `c2-exp.db` first (archive, don't delete).
- **Compute scale.** 120–200 games/deck is heavy. The funnel controls it, but
  budget for it; the fleet (8 clients, ~40 cores) absorbs moderate load.
- **Stdlib constraint.** UCB, percentiles, and replicator dynamics stay numpy;
  no scipy. If a true LP is ever required for Nash, hand-roll support
  enumeration for small matrices rather than add a dependency.
- **Open:** does gen 0 under `seed_strategy="tiers"` replace or supplement
  supplied `seed_decks`? Recommend: supplement (supplied decks anchor tier 1).
- **Open:** archive grid size (10×10) and recalibration cadence (every K gens)
  are starting points; tune after the first archive fills.