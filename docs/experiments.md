# Experiment log

Runs of the distributed GA on real hardware, with what they showed.

## 2026-12-07 — four-way breeding-strategy comparison (ougi, 24 cores)

**Design.** Four breeding strategies, every other condition identical:
6 seed decks, fixed pool (2 decks), population 6, 8 games per matchup,
4 generations, agent `v0`, seed 20260101. 1536 games total, zero failures,
~90 minutes wall on 24 cores (6 clients × 8 slots; each client gets its own
engine copy because gradle serialises builds per project directory).

| strategy | mean fitness gens 1→3 | population pairsim gens 1→3 | champion |
|---|---|---|---|
| `elites-plus-crossover` | 0.854 → 0.760 → 0.771 | 0.35 → 0.41 → 0.40 | 0.938 held |
| `mutation-only` | 0.771 → 0.781 → 0.771 | 0.28 → 0.42 → 0.36 | 0.938 held |
| `champion-ladder` | 0.781 → 0.792 → 0.760 | **0.49 → 0.50 → 0.49** | 0.938 held |
| `crowded-crossover` | **0.912 → 0.838 → 0.775**\* | **0.15 → 0.17 → 0.22** | 0.938 held |

\* excluding the immigrant slot (1 of 6, drags the raw mean ~0.05; raw was
0.854 / 0.812 / 0.740).

Generation 0 was identical across all four runs (sanity check passed):
champion = the `fNVW…` seed deck at 0.938 (15/16 games). No strategy beat it
in three breeding rounds — 0.938 is one game short of the only value that
improves, and a 2-deck pool is an easy ceiling for strong seed decks.

**What it showed.**

1. `crowded-crossover` won on both axes: it kept the population at 0.15–0.22
   mean pairwise similarity while every other strategy converged to 0.36–0.49,
   *and* it produced the strongest bred populations (best mean in gen 1 and
   gen 2, tied-best gen 3). Diversity preservation cost nothing.
2. `champion-ladder` behaved exactly as designed — highest pairsim because
   its population is a clone cluster around the champion; it polishes the
   champion's neighbourhood but never escapes it.
3. `mutation-only` was too slow to move means in three rounds;
   `elites-plus-crossover` spiked at gen 1, then converged and stalled.
4. Lineage was verified live in the database: ladder produced depth-1 sweep
   children (one distinct card substituted per child) plus a structural
   `rsub` child; crowded produced diverse-pair crossovers plus an immigrant
   with a NULL parent.

**Caveats.** One epoch per strategy; mean differences below ~0.1 are noise
(σ ≈ 0.05 at 96 games/generation). The direction is consistent across two
generations, but a decisive verdict needs replicates.

**What would make the next round decisive.** 2–3 replicate epochs per
strategy (different breeding seeds); `games_per_matchup` 24–32 with a 3–4 deck
pool to resolve 15/16 vs 16/16; seed the pool with evolved champions to
create headroom above the current ceiling.

## 2026-12-06 — Docker end-to-end validation (epoch e1)

First full run of the distributed stack in Docker: 4 seed decks + 2 pool,
population 4, 2 generations, 64 games — 61 done, 3 failed (lease expiry
through restart chaos, failed loudly at the 3-attempt cap, by design).
Champion held at 1.0; lineage and per-client metadata (`engine_commit`,
batch wall times) verified. Worker containers reproduce host
`actionStreamHash` values byte-identically.

## 2026-12-05 — remote throughput measurement (ougi)

v0 agent: median 26.7 s/game standalone; live agent: median 107 s. Under
24-way parallelism v0 games stretch to ~60–90 s wall (memory-bandwidth
contention), with a pathological tail: p50 ≈ 10 s, p99 ≈ 463 s, max 909 s
(a known engine issue — a single `simulateDecision` call can burn 900+ s of
CPU through nested simulation; bounded simulation budget is open engine work).
Batch-of-8 end-synchronisation makes that tail expensive: ~32% of batches
contain a >120 s game. Running more slots than cores (48 on 24) absorbs the
sync waste and pins the machine at full load.