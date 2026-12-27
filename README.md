# mtg-evolved

A testbed for evolving Magic: The Gathering decklists with a genetic algorithm,
scored by head-to-head play in the [Argentum Engine](https://github.com/WingedSheep/argentum)
rules engine, guided by a vectorised card-similarity graph. Games are played in
bulk on a BOINC-style queue: a command-and-control (C2) server leases work to
any number of clients, collects results, breeds the next generation, and tracks
everything — lineages, fitness, champions — in one SQLite database with a web
admin panel.

## Quick start

Contribute compute: any machine with Docker can join the fleet as a game
worker. The image is prebuilt (engine baked in) — pull it and point it at a
C2 server. You need an API key (`c2k_…`): ask the operator, or create one in
the panel under *API keys*.

```bash
docker pull ghcr.io/chance-nelson/mtg-evolved-worker:latest
docker run -d --name mtg-worker \
    -e C2_URL=https://mtg-evolved.chancen.xyz \
    -e C2_TOKEN=YOUR_API_KEY \
    -e CLIENT_CONCURRENCY=4 \
    --cpus=4 \
    -v mtg-worker-work:/work \
    ghcr.io/chance-nelson/mtg-evolved-worker:latest
```

`CLIENT_CONCURRENCY` is the number of parallel game slots (~1 core each);
`--cpus` caps the container's CPU. Keep them equal so every slot gets a
core, or drop `--cpus` for no cap. Omitting `CLIENT_CONCURRENCY` defaults
to 4.

Building and running the whole stack from source instead:
[Full stack](#full-stack-build-from-source).

The project grew in three layers:

1. **Card representation** — every card becomes a 1056-d float32 vector
   (32 gameplay features + a 1024-d rules-text embedding), stored in the
   gitignored `vectors/` corpus. The GA computes card neighbours directly
   from that corpus (`deck_ga.py`, `CardGraph`); the July-2026 experiment
   with materialised CSV edge lists is archived (no consumer ever used it).
2. **Deck evaluation** — decklists are played as bot-vs-bot and
   candidate-vs-pool match series in the Argentum engine's AI arena
   (`ai/src/test/.../arena/`, driven from `tools/deck_ga.py`). The earlier
   Forge-based evaluation half is archived (superseded by Argentum).
3. **Distributed search** — the C2 server, scaling workers, breeding strategies
   and the admin panel (`tools/distributed/`, `distributed/docker/`).

## Status

- 367/367 cards needed by the 20-deck pool are implemented in the engine
  (see `docs/CARD-IMPLEMENTATION-PLAN.md`); the engine-side harness work ships
  as patches in `engine-patches/`.
- Full test suites pass: GA driver + tracking DB, and the distributed core /
  server / client / admin panel — 53 tests, runnable bare-metal or inside the
  C2 image (see Full stack).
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
| `tools/distributed/` | C2 core (`c2_core.py`), HTTP server (`c2_server.py`), worker client (`client.py`), admin panel (`admin_api.py` + `admin.html`), tests |
| `distributed/docker/` | C2 image, compose stack, `.env.example`, `create-epoch.sh` |
| `engine-patches/` | the five engine-side commits the bot depends on (match series, vs-pool mode, DFC export names, runaway watchdog, batch mode) |
| `deck_database/` | the 20-deck pool (`.dck` + Moxfield JSON provenance) — committed, small |
| `docs/` | project documentation (map below) |
| `scripts/link-data.sh` | symlinks the large data assets in from a data workspace |

Scripts that produced already-produced artifacts — the card-embedding and
edge-list pipeline, the Forge simulation half, deck ingestion, and the
367-card audit tooling — are archived in `mtg-bot/_archive/` (see
§ Data assets).

## Full stack (build from source)

Docker is the supported way to build and run the stack: one compose file
builds the C2 server image and the game-worker image, then starts them.

### Docker stack

```bash
git clone <this repo> && cd mtg-evolved/distributed/docker
cp .env.example .env    # fill in host paths + C2_TOKEN (see the file's comments)

docker compose up --build -d           # builds both images, starts C2 + 1 worker
docker compose up --scale client=3 -d  # add workers any time

./create-epoch.sh --seeds ... --pool ...   # queue an experiment (script header)

# Admin panel: http://localhost:8080/admin  (token = C2_TOKEN)
```

The worker image builds from your engine checkout
(`${ENGINE_DIR}/docker/Dockerfile.worker`, shipped by `engine-patches/`), so
the engine is baked into the worker — workers need no mounts beyond the
bind-mounted client script. The C2 container needs read-only mounts of the
vector corpus, oracle dump, deck database and engine checkout (all set in
`.env`).

Tests, inside the image (mount the working tree to test uncommitted changes):

```bash
docker build -f distributed/docker/Dockerfile.c2 -t mtg-c2 .   # from the repo root
docker run --rm --entrypoint python3 -v "$PWD/tools:/app/tools:ro" mtg-c2 \
    -m unittest discover -s /app/tools -p "test_*.py" -t /app/tools
# → Ran 53 tests ... OK
```

### Bare metal (development, no docker)

The Python side is stdlib + numpy, so everything also runs as plain commands.
Prerequisites: Python ≥ 3.10 (`pip install -r requirements.txt`); for real
game play, an Argentum Engine checkout with the harness patches applied
(`git -C argentum-engine am -3 engine-patches/*.patch` — they touch only the
AI arena harness, build config, justfile, docs and docker, so they apply
cleanly to current main).

```bash
# Link the large data assets in (vectors, oracle cache, previous runs);
# on a fresh machine point it at wherever you keep them (§ Data assets).
scripts/link-data.sh                  # default source: ../mtg-bot

# Tests (no engine, no vectors, no network):
cd tools && python3 -m unittest test_deck_ga test_deck_ga_db
cd tools/distributed && python3 -m unittest test_distributed

# A mini experiment with a fake engine (no JVM needed):
python3 tools/distributed/c2_server.py --db runs/c2.db --data-dir runs \
    --host 127.0.0.1 --port 8090 --token devtoken &
python3 tools/distributed/client.py --c2-url http://127.0.0.1:8090 \
    --token devtoken --client-id dry-1 --capacity 4 --dry-run \
    --work-dir runs/client-dry &
#    create an epoch, watch it drain:
curl -s -H "X-C2-Token: devtoken" -X POST localhost:8090/api/epochs \
     -H 'Content-Type: application/json' \
     -d '{"seed_decks": ["deck_database/dck/UB_Frog_nightmare.dck"],
          "pool": ["deck_database/dck/Budget_Mono_Green_Infect.dck"],
          "population": 2, "games_per_matchup": 2, "max_generations": 2}'
#    admin panel: http://localhost:8090/admin  (token: devtoken)

# Real games on bare metal — point a client at a real engine checkout:
python3 tools/distributed/client.py --c2-url http://127.0.0.1:8090 \
    --token devtoken --client-id w1 --capacity 8 \
    --engine-dir /path/to/argentum-engine
```

## Data assets

Everything large is gitignored. `scripts/link-data.sh [SRC]` symlinks the known
assets in from a data workspace (default `../mtg-bot`); on a fresh machine,
obtain or regenerate each one:

| Asset | Size | How to get it |
|---|---|---|
| `vectors/*.mtgvec` | ~546 MB | produced by the archived `card2.py` (needs FlagEmbedding + torch) over `card_database/atomic_cards.json` |
| `card_database/atomic_cards.json` | ~156 MB | MTGJSON 5.3.0 `atomic_cards.json` |
| `card/`, `vectors/card_metadata/`, `vectors/card_text_embeddings/` | split vectors | produced by the archived `card.py` / `card2.py` |
| ~~edgelists~~ | ~10 GB | **archived, unused** — the July-2026 materialised graphs live in `mtg-bot/_archive/edgelists/`; no current tool reads them (the GA reads `vectors/` directly). Regenerate one threshold into `edgelists/` with `build_edgelist.py` if ever needed |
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
- The legacy pipeline (Forge simulation, deck ingestion, card embeddings,
  edge-list materialisation, the 367-card audit tooling) lives in
  `mtg-bot/_archive/` — it produced artifacts that are committed
  (`deck_database/`) or linked as data (`vectors/`, `match_logs/`). Its known
  breakages are documented in `docs/REPO_OVERVIEW.md`. The Argentum half is
  the actively developed one.