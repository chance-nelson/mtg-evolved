# Deck GA — genetic search over the card graph

`tools/deck_ga.py` evolves decks by walking the card similarity graph
(`vectors/*.mtgvec`), evaluating each generation against a fixed pool of real
decks through the engine's own match-series harness, and keeping the winners.

It is a **testbed**: the point is to watch deck quality move (or not) under a
measured fitness signal, and to have every generation's decks, games, and logs
on disk so any run can be re-read or re-played.

To run the same GA across many machines, see
[`distributed-ga.md`](distributed-ga.md): a BOINC-style C2 server queues the
games, workers pull batches and play them, and the server breeds generations —
recorded in the same tracking-database format.

## How a generation runs

1. **Seed.** Generation 0 is the `deck_database/dck` decks (20 real decks),
   kept as written (a 64-card seed stays 64), DFC export names ("Front // Back")
   resolved to the engine's registered face.
2. **Select.** Rank by fitness from the previous generation; the top half
   breeds. The best `--elites` decks carry over untouched.
3. **Breed + mutate** (default criterion `elites-plus-crossover`; swap it
   with `--breed-strategy` — the registry lives in `deck_ga.py` and the
   distributed C2 server breeds through the same one, see
   [`distributed-ga.md`](distributed-ga.md#breeding-strategies)). Children
   are a per-card coin flip between two parents (crossover), then
   `--mutations` mutation operators:
   - **55% graph swap** — pick a non-land card, walk to a uniform random
     neighbor within `--budget` cosine distance (the vector-space graph is the
     mutation operator; direction is deliberately unbiased), swap one copy in.
   - **15% count ±1** — add or drop one copy of a random card (cap 4).
   - **10% grow** — add a non-land card drawn from the implemented-card
     universe, pushing the deck past its current size.
   - **10% shrink** — drop a non-land card, pulling the deck back toward its
     floor.
   - **10% land identity** — reassign a land to a different basic (mana-base
     drift; identity is free, the *count* tracks the deck's size).
   `repair()` then re-enforces the invariants: the size floor (decks may grow
   past `--deck-size`, never shrink below it), the proportional land base
   (`round(total × --land-ratio)`), the copy cap (basic lands exempt), and
   implemented-only names.
4. **Evaluate.** One `just match-series-vs-pool` invocation per generation
   plays every candidate against every pool deck (`--games` games each, seats
   swapped on odd games, seeds paired across candidates so two candidates see
   the identical game list). Fitness is `(wins + 0.5·draws) / games` per
   candidate, averaged over the pool.
5. **Record.** Everything lands under `runs/<timestamp>/`: `config.json`,
   `history.csv` (one row per candidate per generation), the run-root
   `champion.dck` (best deck ever seen, rewritten on strict improvement), and
   per generation: `candidates/*.dck`, `series/` (the raw match-series output:
   `results.csv`, per-game JSONL action logs), `series.log`, and `fitness.csv`.
   Every run also writes into ONE tracking database — `runs/ga.db` (see below).

## Usage

```sh
# from the repo root; needs the engine checkout (reports/engine-checkout)
python3 tools/deck_ga.py --generations 10 --population 12 --pool-size 6 --games 4

# smoke: small and fast with the cheap agent
python3 tools/deck_ga.py --generations 2 --population 3 --pool-size 2 --games 1 --agent v0
```

| flag | default | meaning |
|---|---|---|
| `--generations` | 10 | breeding cycles after generation 0 |
| `--population` | 12 | candidates evaluated per generation |
| `--games` | 4 | games per candidate-vs-pool-deck matchup |
| `--seed` | 20260101 | base RNG seed; game seeds derive from it |
| `--agent` | `live` | arena agent (see engine `docs/ai/match-series.md`) |
| `--threads` | 8 | concurrent games inside one match-series run |
| `--elites` | 2 | top decks carried over without mutation |
| `--breed-strategy` | `elites-plus-crossover` | offspring criterion: `elites-plus-crossover`, `mutation-only`, `elites-only`, `champion-ladder`, `crowded-crossover` (registry: `deck_ga.BREED_STRATEGIES`) |
| `--breed-params` | `{}` | strategy knobs as JSON, e.g. `'{"max_depth": 4}'` for `champion-ladder` (see `distributed-ga.md` § Breeding strategies) |
| `--mutations` | 3 | mutation operators per child |
| `--budget` | 0.9 | cosine-distance budget for graph swaps |
| `--land-ratio` | 0.4 | land fraction; the land count scales with the deck's current size |
| `--deck-size` | 60 | minimum deck size — decks may grow past it when that improves fitness |
| `--seed-decks` | 20 | how many database decks seed generation 0 |
| `--pool` | first 2 database decks | opponent pool files (comma-separated) |
| `--pool-size` | 6 | how many pool decks to use |
| `--out` | `runs` | artifact root |
| `--engine` | pointer | engine checkout override |

## Tracking database

All metadata lives in one SQLite file, `runs/ga.db` (`--db` overrides), shared
by every run: `run_id` keys the rest, so cross-run analysis is a WHERE clause,
never a file merge. The raw artifacts stay the source of truth for replay; the
database is the analysis layer and points at them by path.

Tables: `runs` (config, seed, agent, status, engine commit), `generations`,
`candidates` (deck file + hash + contents via `cards`, parentage, mutation
trail, fitness, W/L/D, incomplete/gen-best flags), `games` (every result row:
seed, seat, outcome, turns, actions, duration, draw reason, action-stream
hash, log path), and `champion_events` (when the champion changed). Views:
`gen_summary`, `champion_timeline`.

```sh
python3 tools/deck_ga_db.py                      # list runs
python3 tools/deck_ga_db.py trajectory           # per-generation best/mean fitness
python3 tools/deck_ga_db.py champions --run 2    # champion timeline for one run
python3 tools/deck_ga_db.py lineage g3_c02       # walk parentage back to the seed decks
python3 tools/deck_ga_db.py cards g3_c02         # a candidate's deck list
python3 tools/deck_ga_db.py card-history "Lightning Bolt"   # where a card shows up
python3 tools/deck_ga_db.py games g3_c02 loss    # a candidate's lost games
python3 tools/deck_ga_db.py --sql "SELECT ..."   # raw SQL
```

**Crash safety.** WAL journal, one commit per generation. A run killed by the
engine's runaway watchdog leaves every completed game recorded (`salvaged=1`);
the driver then marks candidates below the expected game count `incomplete`
(fitness withheld, never guessed) and ends the run `failed`. A completed
`complete` run has no incomplete candidates by definition.

Tests: `python3 tools/test_deck_ga_db.py` (schema, outcomes, salvage, lineage,
queries) and `python3 tools/test_deck_ga.py` (fitness parsing incl. pool wins
and draws, name mapping).

## Reproducibility

The same `--seed` replays the same run: deck mutation draws from one seeded
RNG stream, and game seeds come from the match-series pairing formula
(`seedForGame`, `poolSeedFor` — no candidate index, so candidates see identical
seeds). The per-game JSONL logs carry no wall-clock data. The one exception is
`--agent` behavior that consults the clock; `live` rollout seeds derive from the
root state, not time.

## Cost and noise

A `live`-agent game costs ~40 s of 24-core-parallel throughput on the training
box (see engine `docs/ai/arena.md` for the rollout-cost breakdown). A
generation costs `population × pool-size × games` games; at the defaults above
that is 288 games ≈ 3–4 h wall-clock at `--threads 24`.

Win-rate noise is the real budget constraint: 4 games per matchup gives roughly
±11% one-sigma per candidate-pool pair. More games shrink it as 1/√n; more pool
decks shrink the *pool-averaged* noise faster per game because the same game
seeds are reused across candidates. Treat small fitness gaps as ties.

## Evolution pipeline components (PLAN.md)

`docs/evolution-pipeline-plan.md` specifies a richer evolution model; its
Phase 1 pieces live next to the driver as importable, hermetically tested
modules. The full pipeline runs through the distributed C2 (`mesb-lexicase`
epochs — see [`distributed-ga.md`](distributed-ga.md#evolution-pipeline-planmd-opt-in));
the local driver keeps the classic flow.

| Module / function | What it adds |
|---|---|
| `tools/mana_solver.py` | Spell/land separation: a `SpellGenome` is the spell list only; `ManaBaseSolver` rebuilds a legal mana base after mutation (curve-formula land count clamped 18–27, greedy colour-pip allocation, dual/fetch preferred over basics, basics exempt from the copy cap). `build_land_table` parses land oracle text once per card database (cached to `reports/land_table.json`); `castability_score` is the Stage-0 gate's playability estimate. |
| `tools/seeding.py` | Three-tier generation-0 seeding: perturbed shells of curated decks, vector-cluster anchors around `edhrecRank` staples, curve-constrained random walks. |
| `deck_ga.fitness_from_rows_detailed` | Superset of the classic fitness: per-game continuous scores, per-opponent means (`s_per_opp`), consistency-penalised aggregate `F = mean − λ·std`, behavioural descriptors (mean turns, non-creature ratio). |
| `deck_ga.MESBArchive` | MAP-Elites with sliding percentile boundaries: one highest-`F` incumbent per behavioural cell; recalibration re-bins incumbents without losing elites. |
| `deck_ga.VectorMutator` | The four PLAN.md mutation operators on spell genomes: slot tuning, copy rebalance, synergy injection, colour splash/pivot — lands never touched. |
| `deck_ga.epsilon_lexicase_select` / `deck_ga.breed_mesb_lexicase` | Per-opponent test-case selection (near-best against *some* opponent survives) and the breeding strategy built on it. |
| `deck_ga.f_estimate` / `deck_ga.race_checkpoint` / `deck_ga.race_precise` | Racing statistics: `f_estimate` gives a candidate's `F` (consistency spread debiased for sampling noise) and its standard error; `race_checkpoint` culls when the one-sided upper bound on `F` is below the cell incumbent's (the incumbent's own uncertainty is included when its `games` count is stored in cell metadata; older archives without it treat the incumbent's `F` as exact); `race_precise` stops racing once the two-sided interval on `F` is within `race_margin` (default ±0.05). Unmeasured candidates are never culled. |

## Known limitations

- **Land ratio is fixed** at `--land-ratio`; the land *count* is then rigid —
  `round(total × ratio)` for the deck's size — and only land *identity* drifts
  (basics are exempt from the copy cap, so a skewed mana base survives). A deck
  that wants an arbitrary land count never finds it.
- **Color identity is unconstrained.** The graph walk can drift a deck's mana
  base arbitrarily; nothing enforces playability beyond the land fraction.
- **The engine is the referee, not Scryfall.** A card is legal iff the engine
  implements it (24,326 names) *and* it has a vector (22,416 stems). Deck
  exports' DFC names are resolved to the registered face at load.
- **Fitness is opponent-relative.** A champion is "better than the pool", not
  "good Magic". The pool is 6 (default) real decks from `deck_database`.

The first two limitations are addressed inside pipeline epochs (the mana
solver owns the land base; colour identity is respected by the vector
operators); the local driver's classic mutations are unchanged.