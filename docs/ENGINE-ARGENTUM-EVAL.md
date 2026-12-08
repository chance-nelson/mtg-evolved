# Evaluation: Argentum Engine as testbed runtime

Question: replace Forge with [wingedsheep/argentum-engine](https://github.com/wingedsheep/argentum-engine)
as the runtime that scores candidate decks?

Evidence gathered 2026-11-28 from a blobless clone of `main`, our own 15,900-game log corpus,
and the project's own published figures. Commands to reproduce everything are in
[§9](#9-reproduce-these-numbers).

## 1. Verdict

**Not now. Run a bounded parity spike, keep Forge as the scoring oracle, and let the spike decide.**

Three facts set that.

1. **Our benchmark does not port.** 66 of the 367 distinct card names in our 20-deck pool
   have no card definition on `main` (82.0% present). Two decks fall under 61% coverage.
   Every linchpin of a strong deck is among the missing: Murktide Regent, Primeval Titan,
   Goblin Guide, Dragon's Rage Channeler, Lantern of Insight, Glistener Elf. We could not
   re-run our own measured standings, and cross-engine win rates would not be comparable.

   *Same-day follow-up:* that gap has since narrowed to 31 of 367 (91.6% present). Live numbers and
   the plan that closes them: [CARD-IMPLEMENTATION-PLAN.md](CARD-IMPLEMENTATION-PLAN.md).
2. **The throughput gap is partly self-inflicted.** Our measured ceiling is 0.95 games/s
   aggregated across the whole machine, and that run spent part of every one of its 159 matches
   inside a fresh JVM loading 33,319 card archives (`Read cards: 33319 archived files`). We never
   separated startup from play, so the machine's true per-game cost is unknown and bounded below
   only. Before paying a migration cost, measure one `sim -t RoundRobin` run that loads the card
   database once for all 190 pairs.
3. **Argentum's architecture is genuinely a better fit for a GA.** In-process
   `GameEnvironment.playGame(config, agents)`, seeded RNG for paired-variance trials,
   immutable state with O(1) fork, batch env creation and batch stepping, and JSON decks as a
   first-class input. We would not need a text-log regex to read results.

Keep Forge as the oracle until a parity spike shows the two engines rank our decks the same way.
The upstream project also keeps Forge as its reference: `backlog/forge-parity-harness.md` is a
plan, not code.

## 2. What the engine is

Facts read from `main` at commit `HEAD` on 2026-11-28.

| Property | Value | Source |
| --- | --- | --- |
| Language / runtime | Kotlin 2.2, JDK toolchain 25 | `buildSrc/src/main/kotlin/kotlin-jvm.gradle.kts:19` (`jvmToolchain(25)`) |
| License | MIT (+ explicit WotC disclaimer) | `LICENSE` |
| Rules model | Pure ECS, immutable `GameState`, pure `(GameState, GameAction) → ExecutionResult`; CR 613 layer system, stack, priority, replacement effects, state-based actions | `README.md`, `AGENTS.md` |
| Card definitions | One Kotlin `cardDef` object per card, per-era modules `mtg-sets/1993-1999 … /2026` | tree |
| Corpus on `main` | 29,501 unique card-definition class names, 214 set directories | tree (see §9) |
| Upstream published coverage | 70.7% of distinct booster cards (22,264 / 31,484), 93 / 202 sets complete | magic.wingedsheep.com/set-completion |
| Runtime surfaces | `rules-engine` library, `gym` (env API), `gym-server` (HTTP, port 8081), `gym-trainer` (MCTS + self-play SPI), `game-server` (Spring Boot + WebSocket), `web-client` | `README.md` |
| Deck input | `DeckSpec.Explicit(cards: Map<name, count>)` | `gym/src/main/kotlin/…/service/DeckSpec.kt` |
| Determinism | `EnvConfig.seed: Long?` — deterministic game RNG; docs state explicit decks + same seed reproduce a game | `gym/src/main/kotlin/…/service/EnvConfig.kt` |
| Game runner | `GameEnvironment.playGame(config, agents: Map<EntityId, ActionSelector>, maxSteps = 2000)` — one policy per seat, built-in `DecisionResponder` fallback | `gym/src/main/kotlin/com/wingedsheep/gym/GameEnvironment.kt:360` |
| Card registry | Default bean registers `MtgSetCatalog.all` — every implemented card — plus predefined tokens and basic-land variants | `gym-server/src/main/kotlin/…/config/GymBeansConfig.kt` |
| Built-in AI | `ai/` module, ~5,575 LOC engine AI (was greedy 1-ply; rollout evaluator added), plus LLM and "Jev" adapters | `ai/`, `backlog/engine-ai-improvement.md` |
| Card authoring | `just contribute`, `just card-loop <list>`, `add-card` agent skills, `oracle-assay` Oracle-text parser with round-trip gates | `README.md`, `oracle-assay/README.md` |

Two documentation defects found while reading (both worth knowing if you trust the README):

- `gym-server/README.md` says the default `CardRegistry` is "Portal + Bloomburrow". The code
  registers the whole catalog. The README is stale.
- `README.md` prerequisites say "JDK 25+", `AGENTS.md` says JDK 21 for the stack line, and the
  Gradle convention pins toolchain 25. Toolchain 25 is the enforced value.

## 3. What our testbed needs from a runtime

Derived from `docs/REPO_OVERVIEW.md` §8 and `docs/DATA_FORMATS.md`.

| Requirement | Why |
| --- | --- |
| Programmatic deck input | A GA produces thousands of novel decks per day; each must be submitted without a human or a file dance |
| Whole-game simulation as the unit of work | Fitness = win rate over games. Step-level control is only useful if a decent policy comes with it |
| A policy for both seats | Nobody plays; the engine must supply plausible play, or fitness measures noise |
| Seeded or paired trials | Deck A vs deck B needs paired variance or the fitness signal drowns |
| Card coverage over the search space | The GA must be able to build with the cards it is allowed to evolve |
| Throughput | A GA needs 10³–10⁵ games per candidate generation |
| One engine, fixed across a run | Mid-run engine changes silently invalidate the population's fitness history |
| Format legality under our rules | 60-card main, 15 side, 4-copy — the GA must be able to reject or repair illegal genomes itself |
| Bounded runtime per game | One looping game must not stall a whole generation |

## 4. Requirements against each engine

| Requirement | Forge 2.0.13 (current) | Argentum `main` |
| --- | --- | --- |
| Deck input | `.dck` text file on disk, deck name from `[metadata] Name=` | `DeckSpec.Explicit` name→count JSON, no file per deck |
| Run a match | `xvfb-run forge.sh sim -d A B -n N` subprocess; `-t RoundRobin -D dir` also available | `playGame()` in-process; `MultiEnvService.createBatch` + `stepBatch`; HTTP on 8081 |
| Result reading | Regex over a text log (~27 KB written per game) | `StepResult` / terminal observation, `winnerId` |
| Policy for both seats | Built-in Forge AI, no configuration | `AIPlayer` + `DecisionResponder` exist and are used by their own arena; `gym` alone gives `RandomActionSelector` |
| Determinism | Not exposed; no seed flag in the `sim` CLI | `EnvConfig.seed`, explicit-deck replay documented |
| Card coverage of our pool | Complete for our decks (we played them) | 82.0% of distinct names; 2 decks < 61% (see §5) |
| Rules maturity | Decades of community playtesting; the de-facto open reference | Clean-room, actively tested; upstream keeps a Forge parity harness as an unimplemented plan |
| Legality enforcement | Format validation in the GUI; `sim` accepts what you give it | `DeckResolver.validate`: min 40 cards, unknown-name errors; no 4-copy rule, no sideboard |
| Per-game time cap | `-c <seconds>` → declared draw (default 120) | `maxSteps` (default 2,000) — a non-terminal stop you must treat as a draw |
| Sideboard | `.dck [Sideboard]`, sideboarding in matches | No sideboard in `DeckSpec`; Bo3 sideboarding exists only in the limited/game-server path |
| Extending with new cards | Java card scripts, huge corpus, slow loop | Kotlin `cardDef` + scenario test, AI-assisted loops, but a 29.5k-file corpus and a 6 GB Kotlin compile daemon |
| License | GPL-3.0 (`forge-runtime/LICENSE.txt`) | MIT |
| Local install | Present, works under Java 21 | Needs JDK 25 toolchain; host has 21; `just`/Gradle/Spring stack |

## 5. Card coverage of our 20 decks (the deciding measurement)

Method: normalize every card name in `deck_database/dck/*.dck` and every
`mtg-sets/**/definitions/<set>/cards/<Class>.kt` file name on `main` to
lowercase-alphanumeric (reprint-suffix classes folded away), then test membership. Controls
that must be present — `lightningbolt`, `tarmogoyf`, `solring`, `snapcastermage` — all
matched; the negatives below were re-checked with a raw substring grep over the full tree.
This is a presence proxy for "has a card definition", not the project's official status ledger.

**Pool total: 301 / 367 distinct card names present = 82.0%. 66 missing.**

| Coverage | Present | Deck | Missing |
| --- | --- | --- | --- |
| 96.4% | 27/28 | [MSH] Modern Domain Zoo by Zulander | Territorial Kavu |
| 96.0% | 24/25 | Boros Phlage Boom | Flagstones of Trokair |
| 93.3% | 28/30 | [Modern] Dimir Murktide | **Murktide Regent**, Nihil Spellbomb |
| 92.3% | 24/26 | simic landfall | Collector Ouphe, Wall of Roots |
| 92.3% | 12/13 | [MOD] Turn 4 Budget Burn | **Goblin Guide** |
| 91.7% | 22/24 | UB Frog nightmare | Dress Down, Grief |
| 91.2% | 31/34 | Competitive Vampires (Modern 2022) | Surgical Extraction, Tourach Dread Cantor, Void Mirror |
| 88.6% | 31/35 | Amulet Titan | **Primeval Titan**, Summoner's Pact, Tolaria West, Trinisphere |
| 88.0% | 22/25 | [Modern] Boros Burn | **Goblin Guide**, Sanctifier en-Vec, Searing Blaze |
| 87.5% | 21/24 | mono red ruby raptor | **Dragon's Rage Channeler**, Manamorphose, Past in Flames |
| 87.1% | 27/31 | Lantern Control | **Lantern of Insight**, Ensnaring Bridge, Inquisition of Kozilek, Surgical Extraction |
| 86.1% | 31/36 | Bant Knightfall | Celestial Purge, Ghost Quarter, Prismatic Ending, Sejiri Steppe, Solitude |
| 85.0% | 17/20 | Bloody Nocturnals – Mono Black Vampires | Guul Draz Vampire, Vampire Hexmage, Vampire Lacerator |
| 84.0% | 21/25 | gr aggro storm | Abundant Harvest, **Dragon's Rage Channeler**, Manamorphose, Unholy Heat |
| 83.3% | 20/24 | Budget Mono Blue Afinity | Cranial Plating, Etched Champion, Nettlecyst, Sojourner's Companion |
| 80.0% | 16/20 | SUPER Budget Modern White D&T | Flickerwisp, Kor Firewalker, Mana Tithe, Oust |
| 75.7% | 28/37 | 🚸[UB MILL]🚸[SIDEBOARD GUIDE]🚸 | Archive Trap, Echoing Truth, Ensnaring Bridge, Extirpate, Ghost Quarter, Mikokoro, Oboro, Surgical Extraction, Visions of Beyond |
| 60.0% | 12/20 | Budget Mono Green Infect | **Glistener Elf, Ichorclaw Myr, Vines of Vastwood, Mutagenic Growth**, Scale Up, Blight Mamba, Might of Old Krosa, Autumn's Veil |
| 60.0% | 9/15 | (RG) Budget Modern – "Need a… hand?" | Brood Birthing, Broodwarden, Growth Spasm, Hand of Emrakul, Nest Invader, Spawning Breath |
| 52.6% | 10/19 | Everyday I'm Shuffling | Archive Trap, Cosi's Trickster, Extirpate, Ghost Quarter, Nihil Spellbomb, Perish the Thought, Psychic Surgery, River of Tears, Void Mirror |

Read the gaps by role, not by count. [MSH] Domain Zoo at 96.4% is playable today. Dimir
Murktide at 93.3% is not: the missing card is the win condition and the deck's namesake.
Budget Mono Green Infect at 60% has lost its entire infect package. A GA run on a partial
corpus also inherits a coverage-shaped fitness landscape — it will evolve toward
already-implemented cards and read a missing card as a bad card.

The same weakness is upstream's own blocker: `backlog/magezero-coverage.md` reports 11 of 44
cards implemented for MageZero's Modern training decks.

## 6. Throughput: what we know, and what we do not

| Measurement | Value | Status |
| --- | --- | --- |
| Our Forge run, aggregate | 15,900 games over a 16,754 s span = **0.95 games/s ceiling** for the whole machine; ≥ 1.05 s per game; ≥ 25 s per game per worker *if* all 24 pool workers were busy throughout (they ran 159 of 190 pairs, then the run stopped, so utilization is unknown); ~27 KB of log written per game | Measured here: mtimes of `match_logs/*` |
| Our Forge per-process cost | One JVM + full card-DB load per match (`Read cards: 33319 archived files`) | Measured here: log banner. Startup vs play split **not** measured |
| Argentum, engine simulation | ~3,400 `process()`/sec/thread | Upstream, `backlog/engine-ai-improvement.md` Phase 0 |
| Argentum, whole games | ~10 games/s wall clock on 8 threads (~2,000 actions/s/thread), Portal sealed, **random** actions | Upstream, `backlog/archived/engine-performance.md` |
| Argentum, AI-driven games | Not published. The AI search multiplies per-action cost | Unknown |

Both "10 games/s" and our "0.95 games/s" measure different things: theirs is random-play with no
logging and no process churn, ours is AI-play with full logs and a fresh JVM per match. The only
honest conclusion is that the gap is real but unquantified, and that a large part of our side of
it is startup and logging — costs we can cut inside Forge today.

## 7. What integration would cost us

| Item | Work |
| --- | --- |
| Genome → engine names | Required either way, and already on our critical path. The engine wants printed names (`Name`, or `Name#COLLECTOR` for art variants); our graph nodes are lossy slugs with no reverse map (`docs/DATA_FORMATS.md` §9). Basics: name them plainly; the registry carries basic-land variants under printing keys, not as `Snow-Covered X` |
| Fitness harness | Not a CLI. Closest existing code is their arena (`ai/src/test/…/arena/ArenaGameRunner.kt`, `ArenaStats` with confidence intervals) — test sources, driven by gradle. We would write a small Kotlin batch runner over `:gym` that takes deck pairs and returns outcomes, then call it from Python once per batch |
| Python client | None shipped (repo `*.py` files are build tooling). HTTP per step would be wrong anyway: a game is hundreds of steps, so batch over the process boundary |
| Deck legality | Their validator checks ≥40 cards and known names only. Keep our own legality/repair logic |
| Truncated games | Handle `maxSteps` exhaustion and any non-terminal stop as a draw in the fitness function |
| Sideboards | `DeckSpec` has no sideboard. Fix `deck/deck.py` regardless; evaluate mainboards and drop sideboarding |
| Mulligans | `skipMulligans` defaults to `true`; set it `false` for deck evaluation, since a bad deck's weakness partly shows in its hand |
| Play/draw fairness | Alternate `startingPlayerIndex` across paired games |
| Build environment | JDK 25 toolchain, `just`, Gradle with a 6 GB Kotlin compile daemon, Node for the client (not needed for `gym-server`) |
| Missing cards | 66 names for our pool, in Kotlin `cardDef` + scenario tests. Upstream `just card-loop <list-file>` exists precisely for this |
| Re-benchmarking | The 15,900-game standings do not transfer. Any switch restarts the baseline at zero |

## 8. Risks of switching

1. **Rules fidelity.** Forge is the community's de-facto reference and upstream's stated oracle.
   A deck that wins on an unimplemented interaction is a decoy target for the GA.
2. **Fitness continuity.** Existing results and any pre-trained prior are Forge-specific.
3. **Project maturity.** Repo created 2026-01; 87 stars; one dominant contributor with 13,756
   commits. Bus factor one.
4. **Doc drift.** Two contradictions found in one afternoon of reading (§2).
5. **API churn.** `gym-server` is explicitly a scaffold: no auth, no env TTL (a crashed trainer
   leaks environments), in-process snapshots only, action IDs valid for one step only.
   The contract hash exists to detect drift, not to prevent it.
6. **AI strength transfer.** Their AI is measured against itself (56% win vs their own `v0`,
   60/66 puzzle suite). Nothing compares it to Forge's AI, which is the opponent our 15,900
   games were played against.
7. **Contribution loop weight.** Adding cards means Kotlin + scenario tests + a large Gradle
   compile, in a repository that must stay in sync with upstream.

## 9. Reproduce these numbers

```bash
# Tree-only clone of the engine (~2 MB; blobs stay remote)
git clone --depth 1 --filter=blob:none --no-checkout \
    https://github.com/wingedsheep/argentum-engine.git argentum && cd argentum

# All card-definition classes on main (29,501 unique names across 214 set dirs)
git ls-tree -r --name-only HEAD mtg-sets/ \
  | grep '/src/main/kotlin/.*/cards/.*\.kt$' | grep -v '/Catalog.kt$' \
  | sed 's#.*/cards/##' | sort -u

# Spot checks
git ls-tree -r --name-only HEAD mtg-sets/ | grep -i murktide      # 0
git ls-tree -r --name-only HEAD mtg-sets/ | grep -i goblenguide    # 0
git ls-tree -r --name-only HEAD mtg-sets/ | grep -i tarmogoyf      # present

# Our Forge throughput baseline, from log mtimes in this repo
python3 -c "import glob,os; s=sorted(os.path.getmtime(p) for p in glob.glob('match_logs/*.txt')); \
print('games/s aggregate:', len(s)*100/(s[-1]-s[0]))"
```

Deck coverage is computed by the name-normalization script described in §5; it reads
`deck_database/dck/*.dck` and the class-name list above.

## 10. Recommended plan

**Step 0 — measure our own floor first (no new code, no new engine).**
Re-run the round robin as one process:
`forge.sh sim -D ~/.forge/decks/constructed -t RoundRobin -n 100 -q -c 120`.
This loads the card database once for all 190 pairs and stops writing 27 KB of log per game.
Record games/s. This is the number to compare against, not 0.95.

**Step 1 — put a runtime interface under the GA.**
One function: `evaluate(decks: [(name, {card: count})], games, seed) → win matrix`. Forge
adapter now. Nothing else in the project may touch `.dck` files, subprocesses, or log regexes.

**Step 2 — build a thin Argentum adapter.**
Kotlin batch runner over `:gym`: read a JSON job file, `playGame` with `AIPlayer` on both
seats, `skipMulligans = false`, paired seeds, alternating play draw, `maxSteps` results
recorded as draws, write a JSON outcome file. 2–3 days, throwaway if it fails.

**Step 3 — parity spike, three decks, 200 games each pair.**
Pick decks above 85% coverage: [MSH] Domain Zoo, Boros Phlage Boom, Dimir Murktide (minus its
win condition — note that caveat). Compare: games/s, per-deck win rates against the Forge
figures in `docs/REPO_OVERVIEW.md` §6, and rank agreement.

**Step 4 — decide.**
Switch, or keep Forge as oracle and use Argentum as a fast coarse-screening fitness where the
card subset allows. Switch when all of: rank correlation is high enough that the two engines
order decks the same way; throughput is ≥ 10× the Step 0 number; and the 66 missing cards are
contributed upstream so the whole pool runs.

**Step 5 — feed the card list upstream either way.**
`just card-loop` with the missing-name list (§5 / appendix) makes our pool fully playable on
Argentum and is the cheapest way to keep both options open. The five decks at ≥ 88% are the
natural starting set.

This step is now a scheduled plan: [CARD-IMPLEMENTATION-PLAN.md](CARD-IMPLEMENTATION-PLAN.md). Two
corrections to the two sentences above, found while writing it: the engine's `justfile` has no
`card-loop` recipe — the unit of work is `/add-card` for a batch plus one `just loop-gate --rebless`
gate per batch — and 36 of those 66 cards are already committed on a local branch, unverified, which
is its own phase of work.

## Appendix: the 66 missing card names

Ghost Quarter; Surgical Extraction; Archive Trap; Dragon's Rage Channeler; Ensnaring Bridge;
Extirpate; Goblin Guide; Manamorphose; Nihil Spellbomb; Void Mirror; Abundant Harvest; Autumn's
Veil; Blight Mamba; Brood Birthing; Broodwarden; Celestial Purge; Collector Ouphe; Cosi's
Trickster; Cranial Plating; Dress Down; Echoing Truth; Etched Champion; Flagstones of Trokair;
Flickerwisp; Glistener Elf; Grief; Growth Spasm; Guul Draz Vampire; Hand of Emrakul; Ichorclaw
Myr; Inquisition of Kozilek; Kor Firewalker; Lantern of Insight; Mana Tithe; Might of Old Krosa;
Mikokoro, Center of the Sea; Murktide Regent; Mutagenic Growth; Nest Invader; Nettlecyst; Oboro,
Palace in the Clouds; Oust; Past in Flames; Perish the Thought; Primeval Titan; Prismatic Ending;
Psychic Surgery; River of Tears; Sanctifier en-Vec; Scale Up; Searing Blaze; Sejiri Steppe;
Sojourner's Companion; Solitude; Spawning Breath; Summoner's Pact; Territorial Kavu; Tolaria
West; Tourach, Dread Cantor; Trinisphere; Unholy Heat; Vampire Hexmage; Vampire Lacerator; Vines
of Vastwood; Visions of Beyond; Wall of Roots
