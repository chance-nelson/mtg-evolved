# Docker deployment — C2 server & worker clients

> **Production C2 on a dedicated host?** Use `docker-compose.c2.yml` +
> `.env.c2.example` (C2 only, no worker), and `RESTORE.md` for migrating an
> existing C2's state or rolling out updates. The rest of this doc covers the
> dev stack (C2 + local worker).

Two standard images run the distributed deck-GA stack:

| Image | Built from | Context | Contents |
|---|---|---|---|
| `mtg-c2:latest` | `distributed/docker/Dockerfile.c2` | this repo's root | python 3.12 + numpy + ripgrep + git, all server code from `tools/`. State lives in the `/data` volume; inputs are mounted. ~430 MB. |
| `mtg-worker:latest` | `distributed/docker/Dockerfile.worker` | this repo's root; the **engine checkout** arrives as an additional build context | temurin JDK 25 + python 3, the engine copied to `/engine` with the AI test classes **pre-built** (`:ai:testClasses`) — containers start games immediately, no dependency downloads and no compile at run time. ~4 GB (engine + Gradle cache). The client code is baked in at `/client` (donor-ready); compose overrides it with a read-only host mount, so fleet client changes never rebuild this image. |

The engine lives in this repo as a **git submodule** (`engine/`), pinned to
the exact engine state the fleet runs (batch mode included). `ENGINE_DIR`
defaults to it; override only to build against a custom engine. (The
`engine-patches/` exports in the repo root are superseded by the pin — they
remain as a reference for what changed vs. upstream.) It is pulled into the
worker build as an additional build context (`COPY --from=engine`) and
mounted read-only into the C2 (funnel engine evaluation).

## Prerequisites

- Git + Docker with the compose plugin.
- Clone with submodules: `git clone --recursive <repo>` — or, if you already
  cloned, `git submodule update --init engine` (this fetches the pinned
  engine into `engine/`).
- Host data (all read-only mounts):
  - `vectors/` — the `.mtgvec` corpus for the mutation graph,
  - `reports/scryfall-cache/oracle-cards.jsonl.gz` — oracle dump,
  - `card_database/atomic_cards.json` — atomic-card db (mana solver / static gate),
  - `deck_database/` — `.dck` pool + seed decks,
  - the `engine/` submodule (fetched by the step above).
- In this repo, `scripts/link-data.sh [DATA_SRC]` symlinks the large assets
  (`vectors`, `card_database`, …) from a data workspace (default
  `$MTG_BOT_DATA` or `../mtg-bot`) so the paths above exist locally.

## Configure

```bash
cd distributed/docker
cp .env.example .env        # then edit: token + the five host paths
```

| Variable | Meaning |
|---|---|
| `C2_TOKEN` | shared secret / admin credential; every API endpoint requires `X-C2-Token` (server token or API key) — the panel page is the only public route |
| `C2_PORT` | host port for the C2 (default 8080) |
| `C2_LEASE_SEC` | work lease length — **must exceed the worst-case batch wall time** (Gradle startup + longest game). Rule of thumb: `timeout_sec + 300`. The client syncs its keepalive to whatever the server grants. |
| `C2_MAX_ATTEMPTS` | lease-expiry retries before a unit fails (default 3) |
| `C2_REQUIRED_ENGINE_COMMIT` | optional 12–64 digit hexadecimal engine revision; reject work requests and results without a matching worker stamp |
| `CLIENT_CONCURRENCY` | game slots per worker (default 8) |
| `CLIENT_POLL_SEC` | minimum time between polls; also the step of the empty-queue backoff (default 5) |
| `CLIENT_MODE` | `pool` tops up free slots while other games run, `batch` waits for whole batches, `auto` (default) picks `pool` when the engine has feed mode |
| `CLIENT_TARGET_POLL_SEC` | pool mode: lease enough work to go this long between polls (default 120). Higher means fewer, larger polls and more games held by this worker |
| `CLIENT_MAX_BACKLOG` | pool mode: most games to hold waiting (default: twice `CLIENT_CONCURRENCY`) |
| `CLIENT_FAIR_SHARE` | pool mode: `0` stops the worker from holding back for others when work is short (default 1) |
| `CLIENT_ENGINE_HEAP` | pool mode: engine JVM heap, e.g. `12g` (default: 2 GB + 1 GB per 4 slots, at least 3 GB) |
| `CLIENT_ENGINE_JVM_ARGS` | extra engine JVM flags, space-separated |
| `CLIENT_ENGINE_IDLE_SEC` | pool mode: stop the engine JVM after this long without work (default 600) |
| `CLIENT_ENGINE_MAX_AGE_SEC` | pool mode: drain and replace the engine JVM at this age (default 21600) |
| `REPO_DIR` | this repository (the client script is mounted from here) |
| `ENGINE_DIR` | engine checkout — defaults to the `engine/` submodule (worker image's additional build context + C2 engine mount) |
| `VECTORS_DIR`, `DECK_DB_DIR`, `ORACLE_FILE`, `CARD_DB_FILE` | the read-only inputs above |
| `ENGINE_COMMIT` | stamped into worker result metadata (the image has no `.git`, so the client cannot ask) |

## Build & run

```bash
docker compose build                 # both images (worker build is long once; layers cache)
docker compose up -d                 # C2 + one worker
docker compose up -d --scale client=3   # more workers, any time
docker compose logs -f client        # watch a worker lease + play
curl -s -H "X-C2-Token: $(grep '^C2_TOKEN=' .env | cut -d= -f2)" \
  localhost:8080/api/health           # queue summary
```

Create epochs from the host (deck paths under `DECK_DB_DIR` are translated to
their container location automatically):

```bash
./create-epoch.sh --seeds deck_database/dck/Amulet_Titan.dck \
                  --pool  deck_database/dck/Boros_Phlage_Boom.dck \
                  --agent v0 --games 4 --generations 3 --name my-epoch
```

Or POST `/api/epochs` directly with the `X-C2-Token` header (fields are
`EpochConfig`; deck paths must be container paths, e.g.
`/deck_database/dck/Amulet_Titan.dck`).

Watch progress in the admin panel: `http://localhost:8080/admin` — epochs,
clients, queue, **API keys**, and the **contribution leaderboard**. Log in
with the server token (full access) or any valid API key (read-only — the
API-keys view and epoch mutations are server-token only). The panel page is
the only public route; every data API requires `X-C2-Token`.

## External / donor workers

Any machine with Docker can join without this repo's checkout — the worker
image is self-contained (engine included). It needs a **reachable C2 URL**
(the C2 publishes on `C2_PORT`; for a remote C2 behind a firewall use an SSH
tunnel or a tailnet bind rather than exposing the port publicly) and a token.

Prefer a per-donor **API key** (create one in the panel under *API keys*)
over the shared server token: keys authenticate worker endpoints only, show
up per-key on the leaderboard, and can be revoked individually.

### Prebuilt image (no local build)

Every push to `master` that touches the image's inputs (engine submodule,
`tools/distributed/`, the Dockerfile) builds it automatically via GitHub
Actions (`.github/workflows/build-worker.yml`) and publishes it to the
GitHub Container Registry:

```bash
docker pull ghcr.io/chance-nelson/mtg-evolved-worker:latest
```

Tags: `latest` (master), `sha-<short>` (the exact commit),
`engine-<sha>` (the engine submodule state baked into the image — pin this
to reproduce a fleet run exactly), and `v<version>` on release tags.

> **One-time setup (repo owner):** the first published package is private
> by default — make it public once via the package's page on GitHub
> (*Package settings → Change visibility → Public*) so donors can pull
> without authentication.

```bash
docker run -d --name donor-worker \
  -e C2_URL=http://c2.example.com:8080 \
  -e C2_TOKEN=c2k_xxxxxxxxxxxxxxxxxxxxxxxx \
  -e CLIENT_CONCURRENCY=8 \
  -e CLIENT_ID=alice-laptop \
  -v donor-work:/work \
  ghcr.io/chance-nelson/mtg-evolved-worker:latest python3 /client/client.py
```

(Building locally instead — `docker compose build client` — produces the
same image under the local tag `mtg-worker:latest`; the CI build differs
only in registry name and layer cache.)

The image's `CMD` runs `python3 /client/client.py` (client code is baked in,
config via environment). Fleet workers instead get client *code* from the
`REPO_DIR` bind mount in compose (no rebuild for Python edits); a standalone
donor runs whatever client code their image carries, so keep the C2
version-skewed tolerance in mind (the protocol is additive).

Donor trust model: a token holder can claim work and submit results for the
games they are assigned — the same risk the shared token always carried. The
leaderboard records which key/client did what; revoke a key to cut a donor
off immediately.

## Operations notes

- **State** lives in the `c2-data` volume (SQLite DB, artifacts, the land-table
  cache at `/data/land_table.json` — built once from the card db, reused
  across restarts). `docker compose down -v` destroys it.
- **Restarting the C2** is safe mid-epoch: leases live in the DB. Workers in
  pool mode keep their results and retry. In batch mode, a batch submitting at
  the exact restart moment loses its results; its units requeue after lease
  expiry and are recomputed (self-healing, a handful of games).
- **Engine updates**: apply the new engine state to `ENGINE_DIR` and
  `docker compose build client` — the Gradle layer only re-runs when engine
  sources change.
- **Stopping a worker** (`docker stop`, `docker compose stop`) releases its
  unfinished games back to the queue without counting a failed attempt. A
  killed or crashed worker's games requeue when their leases expire.
- **Client updates**: edit `tools/distributed/client.py` in `REPO_DIR` and
  `docker compose restart client` — no image rebuild.
- **Worker scratch** (`worker-work` volume) accumulates batch dirs; prune
  occasionally.

## Verified

Both images build and run the full loop locally: the compose stack played a
real epoch (8 games, v0 agent) end-to-end — lease → pre-built engine plays
games in-container → results submitted → epoch complete — with the Gradle
prebuild confirmed complete via an `--offline` run (no network needed at
worker runtime).