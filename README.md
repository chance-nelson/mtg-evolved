# mtg-evolved

A testbed for evolving Magic: The Gathering decklists with a genetic algorithm,
scored by head-to-head play in the [Argentum Engine](https://github.com/WingedSheep/argentum)
rules engine, guided by a vectorised card-similarity graph. Games are played in
bulk on a BOINC-style queue: a command-and-control (C2) server leases work to
any number of clients, collects results, breeds the next generation, and tracks
everything — lineages, fitness, champions — in one SQLite database with a web
admin panel.

The project grew in three layers, all of which live here:

1. **Card representation** — every card becomes a 1056-d float32 vector
   (32 gameplay features + a 1024-d rules-text embedding). Thresholded distance
   graphs over those vectors are materialised as CSV edge lists
   (`build_edgelist.py`); the GA walks them to mutate decklists.
2. **Deck evaluation** — decklists are played as bot-vs-bot and
   candidate-vs-pool match series in the Argentum engine's AI arena
   (`ai/src/test/.../arena/`, driven from `tools/deck_ga.py`), and — for the
   legacy half — in Forge 2.0.13 headless mode (`match/`).
3. **Distributed search** — the C2 server, scaling workers, breeding strategies
   and the admin panel (`tools/distributed/`, `distributed/docker/`).

## Status

- 367/367 cards needed by the 20-deck pool are implemented in the engine
  (see `docs/CARD-IMPLEMENTATION-PLAN.md`); the engine-side harness work ships
  as patches in `engine-patches/`.
- Full test suites pass: GA driver + tracking DB, and the distributed core /
  server / client / admin panel (`make test`).
- A 1536-game, four-way breeding-strategy comparison ran on a 24-core machine;
  results and analysis in `docs/experiments.md`.

## Architecture

```
            seed decks + pool decks (deck_database/)
                            │
                            ▼
                  ┌───────────────────┐         work units (decks travel
                  │    C2 server      │         as card→count maps, no
                  │  tools/distributed│◄────────file distribution needed)
                  │  /c2_server.py    │
                  └────────┬──────────┘
        results + metadata │        ▲ leases / renewals
                           ▼        │
                  ┌───────────────────┐
                  │  N clients        │   each runs batch games in the
                  │  tools/distributed│   Argentum engine (one JVM,
                  │  /client.py       │   threads = capacity)
                  └───────────────────┘
                           │
              generation complete → fitness → breed
              (pluggable strategies, tools/deck_ga.py)
                           │
                           ▼
              SQLite (deck_ga_db.py) + admin panel (/admin)
```

## Repository layout

| Path | What it is |
|---|---|
| `tools/deck_ga.py` | the GA driver: card graph, deck repair, breeding strategies, local match-series runs |
| `tools/deck_ga_db.py` | the tracking database (runs, generations, candidates, games, champions) + query CLI |
| `tools/analyze_comparison.py` | cross-strategy comparison report from a C2 database |
| `tools/argentum_coverage.py`, `tools/argentum_target.py` | engine-checkout resolution and implemented-card coverage (used by the GA) |
| `tools/argentum_{plan,precedents,workplan,doc_audit,needed_cards,oracle_drift,step5_audit}.py`, `tools/migrate_plan_counts.py` | one-off card-implementation audit tooling (the 367-card effort) |
| `tools/distributed/` | C2 core (`c2_core.py`), HTTP server (`c2_server.py`), worker client (`client.py`), admin panel (`admin_api.py` + `admin.html`), tests |
| `distributed/docker/` | C2 image, compose stack, `.env.example`, `create-epoch.sh` |
| `engine-patches/` | the five engine-side commits the bot depends on (match series, vs-pool mode, DFC export names, runaway watchdog, batch mode) |
| `deck_database/` | the 20-deck pool (`.dck` + JSON) — committed, small |
| `card.py`, `card2.py` | card embedding pipelines (BGE-M3 rules text + 32-d gameplay features) |
| `build_edgelist.py`, `average_distance.py`, `check_connectedness.py` | similarity-graph materialisation and analysis |
| `deck/deck.py` | Moxfield decklist → Forge `.dck` ingestion |
| `match/` | legacy Forge half: headless simulation driver + win-rate analysis |
| `docs/` | project documentation (map below) |
| `scripts/link-data.sh` | symlinks the large data assets in from a data workspace |

## Quick start

Prerequisites: Python ≥ 3.10 with `numpy` (`pip install -r requirements.txt`),
and an Argentum Engine checkout with the patches below applied for any real
game play. Tests and the C2 stack itself need nothing but Python.

```bash
git clone <this repo> && cd mtg-evolved
pip install -r requirements.txt

# 1. Link the large data assets in (vectors, oracle cache, previous runs).
#    On a fresh machine, point it at wherever you keep them, or see
#    § Data assets below to regenerate them.
make link-data                      # default source: ../mtg-bot

# 2. Engine setup (only needed to play games, not for the panel/queue):
#    clone argentum-engine, then apply the harness patches:
#      git -C argentum-engine am -3 ../mtg-evolved/engine-patches/*.patch
#    The patches touch only the AI arena harness, build config, justfile,
#    docs and docker — no card definitions — so they apply cleanly to
#    current main.

# 3. Tests:
make test

# 4. A mini experiment with a fake engine (no JVM needed):
make serve TOKEN=devtoken &         # C2 server on :8090
make client-dry TOKEN=devtoken &    # fake worker
#    ...create an epoch, watch it drain:
curl -s -H "X-C2-Token: devtoken" -X POST localhost:8090/api/epochs \
     -H 'Content-Type: application/json' \
     -d '{"seed_decks": ["deck_database/dck/A0Gx-D89V0aHDJw3VlsXJA.dck"],
          "pool": ["deck_database/dck/3Tjs1zBFrE20eO9aKKoMWA.dck"],
          "population": 2, "games_per_matchup": 2, "max_generations": 2}'

# 5. The admin panel: open http://localhost:8090/admin (token: devtoken).
```

For real games, point a client at a real engine checkout:

```bash
python3 tools/distributed/client.py --c2-url http://c2:8080 --token "$TOKEN" \
    --client-id w1 --capacity 8 --engine-dir /path/to/argentum-engine
```

or use the Docker stack (`distributed/docker/`): copy `.env.example` to `.env`,
fill in the host paths (`VECTORS_DIR`, `DECK_DB_DIR`, `ENGINE_DIR`,
`ORACLE_FILE`, `REPO_DIR`, `C2_TOKEN`), then `make docker-up`.

## Data assets

Everything large is gitignored. `scripts/link-data.sh [SRC]` symlinks the known
assets in from a data workspace (default `../mtg-bot`); on a fresh machine,
obtain or regenerate each one:

| Asset | Size | How to get it |
|---|---|---|
| `vectors/*.mtgvec` | ~546 MB | `card2.py` (needs FlagEmbedding + torch) over `card_database/atomic_cards.json` |
| `card_database/atomic_cards.json` | ~156 MB | MTGJSON 5.3.0 `atomic_cards.json` |
| `card/`, `vectors/card_metadata/`, `vectors/card_text_embeddings/` | split vectors | produced by `card.py` / `card2.py` |
| ~~edgelists~~ | ~10 GB | **archived, unused** — the July-2026 materialised graphs live in `mtg-bot/_archive/edgelists/`; no current tool reads them (the GA reads `vectors/` directly). Regenerate one threshold into `edgelists/` with `make graph THRESH=0.9` if ever needed |
| `forge-runtime/` + `forge-installer-2.0.13.jar` | ~785 MB | Forge 2.0.13 installer (legacy simulation half) |
| `match_logs/` | ~415 MB | results of past Forge runs (regenerable by playing games) |
| `reports/` | ~167 MB | derived caches: the precomputed similarity matrix (`deck_ga_matrix.npy`, rebuilt automatically by `deck_ga.py` when missing), the Scryfall oracle dump, coverage JSONs |
| `runs/` | varies | experiment artifacts (C2 databases, champion decks, client work dirs) |

## Documentation

| File | Contents |
|---| --- |
| `docs/REPO_OVERVIEW.md` | historical inventory of the data workspace (measured 2026-11-28) |
| `docs/DATA_FORMATS.md` | on-disk schemas: `.mtgvec`, `.vec`, edgelist CSV, `.dck`, deck JSON, Forge logs |
| `docs/ENGINE-ARGENTUM-EVAL.md` | evaluation of Argentum as the testbed runtime, with card-coverage measurements |
| `docs/CARD-IMPLEMENTATION-PLAN.md` | the 367-card closure plan and coverage status |
| `docs/deck-ga.md` | the GA driver: graph, deck repair, breeding, local runs, DB queries |
| `docs/distributed-ga.md` | the C2 system: API, reliability model, epoch lifecycle, breeding strategies, admin panel |
| `docs/experiments.md` | the four-way strategy comparison (1536 games) and what it showed |

## Notes

- **Reproducibility**: game seeds follow the engine's `poolSeedFor` formula;
  decks travel as card→count maps; every run records the engine commit. Three
  legs — seed, deck content, engine commit — pin a run.
- **One database per experiment**: the C2 server records runs exactly like the
  local driver, so `tools/deck_ga_db.py` queries both.
- The legacy Forge half (`match/`, `deck/`, `card*.py`) has known path
  breakages documented in `docs/REPO_OVERVIEW.md`; the Argentum half is the
  actively developed one.