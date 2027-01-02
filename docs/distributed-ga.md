# Distributed deck GA — BOINC-style command and control

Speeds up GA epochs by spreading game play across many machines. One **C2
server** owns the work queue, the epoch lifecycle (generation planning,
breeding, champions) and the tracking database. **Clients** pull as many
games as they can run in parallel, play them in one engine JVM each, and
submit result rows with metadata. Everything runs in Docker; the same code
also runs bare-metal for development.

```
            ┌──────────────────────────── C2 server ────────────────────────────┐
            │  HTTP API ──► work queue (SQLite) ──► epoch driver                │
            │     ▲                │   leases,        gen planning, breeding,   │
            │     │                │   retries        champions, artifacts      │
            │  results         pending units            │                       │
            │     │                ▼                     ▼                       │
            │  server.db   ┌──────────────┐      c2.db schema (deck_ga_db)      │
            └──┼───────────┤ clients pool │      runs/generations/candidates/   │
               │           └──────────────┘      games/champion_events          │
        ┌──────┴───────┐
        │ worker × N   │  per cycle: POST /api/work (capacity) ──► batch spec ──►
        │ (docker)     │  engine: MatchSeriesBenchmark -DmatchSeriesBatchSpec ──►
        │              │  parse results.csv ──► POST /api/results (+ metadata)   │
        └──────────────┘
```

## Components

| Piece | Where | What it is |
|---|---|---|
| Engine batch mode | engine `ai/src/test/.../MatchSeriesBenchmark.kt` | plays a JSON spec of unrelated games in one JVM, per-game logs, `results.csv`. See engine `docs/ai/match-series.md` § Batch mode |
| C2 core | `tools/distributed/c2_core.py` | HTTP-free state: queue, leases, epochs, breeding, champions |
| C2 server | `tools/distributed/c2_server.py` | thin HTTP shell over the core + a tick thread |
| Client | `tools/distributed/client.py` | pool mode: top up a long-lived engine JVM as slots free up; batch mode: poll → batch spec → engine → map rows → submit; heartbeat/lease-renew thread; `--dry-run` fake engine |
| Docker | `distributed/docker/` | `Dockerfile.c2`, compose stack, `.env.example`, `create-epoch.sh` |
| Worker image | `distributed/docker/Dockerfile.worker` (engine = `engine/` submodule, via additional build context) | pre-built engine (Gradle cache baked in) + python |

The server reuses the local driver's GA machinery by import — `deck_ga.py`
(card graph, mutator, crossover, repair, fitness) and `deck_ga_db.py` (the
tracking schema). A distributed run is recorded exactly like a local one:
`tools/deck_ga_db.py --db runs/c2.db trajectory --run N` works on both.

## Quick start (Docker)

```bash
cd distributed/docker
cp .env.example .env        # fill in host paths + C2_TOKEN
docker compose up --build -d
docker compose up --scale client=3 -d   # add workers any time

# Create an epoch (decks under DECK_DB_DIR are translated to container paths):
./create-epoch.sh \
    --seeds  /abs/path/deck_database/dck/deckA.dck /abs/path/deck_database/dck/deckB.dck \
    --pool   /abs/path/deck_database/dck/deckC.dck /abs/path/deck_database/dck/deckD.dck \
    --population 6 --games 4 --generations 3 --agent v0 --name my-first-epoch

# Watch:
curl -s localhost:8080/api/health          # queue depth + live clients
open http://localhost:8080/admin           # admin panel (see § Admin panel)
docker compose logs -f client              # per-worker poll/submit lines
docker compose exec c2 python3 /app/tools/distributed/../../tools/deck_ga_db.py \
    --db /data/c2.db trajectory --run 1    # or query server.db from the host
```

The C2 server needs read-only mounts of: the vector corpus (`VECTORS_DIR`,
mutation graph), the Scryfall oracle dump (`ORACLE_FILE`, land
classification), the deck database (`DECK_DB_DIR`, seed/pool decks) and an
engine checkout (`ENGINE_DIR` — defaults to the `engine/` git submodule,
implemented-card validation). Worker images bake the engine in, so workers
need no mounts beyond the client script (`REPO_DIR/tools/distributed`,
bind-mounted read-only).

## Bare metal (development)

```bash
# server (paths default to the local repo layout)
python3 tools/distributed/c2_server.py --db runs/c2.db --data-dir runs \
    --port 8080 --token devtoken

# worker, fake engine first (no engine needed):
python3 tools/distributed/client.py --c2-url http://localhost:8080 \
    --token devtoken --client-id w1 --capacity 8 --dry-run

# worker with the real engine:
python3 tools/distributed/client.py --c2-url http://localhost:8080 \
    --token devtoken --client-id w1 --capacity 8 --engine-dir ../argentum-engine
```

## API

All endpoints are JSON. When the server runs with `--token`/`$C2_TOKEN`,
every API request must present `X-C2-Token` — the server token or a valid,
unrevoked API key; a missing or bad credential is an immediate 401, before
any other evaluation. The panel page (`GET /admin`) is the only public
route. API keys serve the worker endpoints and read-only panel data; the
api-key management endpoints and epoch mutations reject keys with 403.

| Endpoint | Body | Returns |
|---|---|---|
| `POST /api/register` / `/api/heartbeat` | `{client_id, capacity, engine_commit?, info?}` | `{ok, lease_sec, max_attempts}` |
| `POST /api/work` | `{client_id, capacity, replay_version?}` | `{games: [unit...], lease_sec}` — leases compatible units up to `capacity`, FIFO |
| `POST /api/renew` | `{client_id, game_ids}` | `{renewed}` — extends leases on in-flight units |
| `POST /api/release` | `{client_id, game_ids}` | `{released}` — requeues the caller's unfinished units without counting the attempt |
| `POST /api/fail` | `{client_id, failures: [{game_id, error}]}` | `{recorded}` — the engine raised on these units; requeued at once, failed after `max_attempts` |
| `POST /api/results` | `{client_id, results: [{game_id, row, metadata?}]}` | `{accepted: [...], rejected: [{game_id, reason}]}` |
| `POST /api/epochs` | epoch config fields (see `EpochConfig`) | `{epoch_id, run_id, run_dir}` (server token only); an epoch whose first generation fails to build is left `stopped` |
| `GET /admin/api/epoch_options` | — | `{deck_files, defaults, breed_strategies}` for the panel's new-epoch form (server token only); deck files come from `C2_DECK_DIR`, default `/deck_database` |
| `GET /api/epochs`, `GET /api/epochs/<id>` | — | status + queue counts per generation |
| `POST /api/epochs/<id>/stop` | — | `{ok, status}` — pending units dropped, in-flight still accepted |
| `POST /admin/api/epochs/<id>/rename` | `{name}` (1-120 characters) | `{ok, name}` (server token only) |
| `POST /admin/api/epochs/<id>/pause`, `.../resume` | — | `{ok, paused}` — a paused epoch's games are not leased; leased games still finish (server token only) |
| `POST /admin/api/epochs/<id>/recover` | — | `{ok, requeued, reopened_matchups}` — applies the game retry rules to results already recorded in the current generation (server token only) |
| `GET /api/health` | — | queue summary + live client count (credential required) |

A work unit carries everything a game needs — no deck files on the worker:

```json
{
  "game_id": "e1-g0-g0_c03-r0-2",
  "epoch_id": 1, "generation": 0,
  "candidate": "g0_c03", "opponent": "ref0",
  "seed": 2654081153,
  "deck_a": {"name": "g0_c03", "cards": {"Lightning Bolt": 4, "...": 0}},
  "deck_b": {"name": "ref0",   "cards": {"Counterspell": 4, "...": 0}},
  "agent": "v0", "max_turns": 50, "timeout_sec": 900, "lease_sec": 900
}
```

`deck_a`/`deck_b` are seat-ordered: even game index → candidate on seat 0,
odd → candidate on seat 1 (mirrors the engine's vs-pool seat swap). Seeds
follow `MatchSeriesConfig.poolSeedFor`, so candidates are paired exactly as
in a local run.

## Deterministic seed-and-effort games

For a **new** epoch or on-demand match, include `effort` (integer 1..1024)
and `effort_version: "seed-effort-v1"` in its JSON configuration. An
explicit effort without a version resolves to that version. Null/absent
effort remains legacy; invalid settings fail rather than falling back to
timed AI.

### Moving a running epoch to effort play

`POST /admin/api/epochs/{id}/effort` with `{"effort": N}` (admin; also **Set
effort** on the epoch page) sets the search effort from the **next**
generation on, for both clock-limited and effort epochs. `N` is at least 16,
the profile's own search counts, and at most 1024. Queued and running
generations keep what they started with, so games of one generation are
played the same way; `from_generation` in the reply says when the change
starts. Calling again before then replaces the pending value. The setting is
stored as `effort_schedule` in the epoch configuration, and a running epoch
cannot be returned to clock-limited play.

Before using it:

- Upgrade every worker to one image first. Older workers receive no effort
  games, and the first accepted result of each generation pins the build for
  that generation. Do not change images while a generation is being played.
- Before the first effort generation, set `C2_REQUIRED_ENGINE_COMMIT` to that
  image's engine revision, so a worker on another build cannot be first and pin
  the generation. The pin is C2-wide; read the guard's notes below.
- The C2 still rejects results whose engine revision differs from the one
  recorded for the run, when it recorded one (`engine_commit` on the epoch
  page). Such an epoch cannot take effort games from a different revision.
- Fitness history from earlier clock-limited generations stays pooled with
  the effort games. Effort 16 searches at least as much per decision, but that
  is not a measured strength equivalence.
- Do not start an older C2 against a database that has an `effort_schedule`;
  remove the key from the epoch configuration first.

Effort games, and holdout games of an effort generation, start with a one-hour
wall-clock limit: a game cut off by the clock only replays the same moves, so
the worker reports it without a local retry, and the C2 fails it after a second
cut.

The enqueue schema persists these fields on each game. They survive
lease expiry, retries and server restarts. A capable real worker sends
`replay_version: "seed-effort-v1"` on `/api/work`; older workers and
`--dry-run` workers lease only legacy games. The client maps the persisted
fields to engine `effort`/`effortVersion`, without choosing a new effort
from CPU speed or resampling a retry's seed.

This requires **both** the replay-capable engine revision and this
C2/client integration. Upgrade compatible C2 and workers before creating
replay work; old work remains legacy. Effort 16 preserves the profile's declared quotas,
not a proven equivalence to historical timed strength. See engine
`docs/ai/match-series.md` for per-decision/search accounting, complete
replay inputs and canonical hash definitions.

All workers in a replay cohort must use the same compiled runtime bundle.
Independent builds of the same source can have different fingerprints;
incompatible results are rejected, not combined into fitness data. Engine
REPLAY-RUNTIME-v1 supports distributing the exact tested classpath.

For an isolated rollout, use a separate C2 and database containing only work
for the new build. Set `C2_REQUIRED_ENGINE_COMMIT` (or
`--required-engine-commit`) to its 12–64 digit hexadecimal revision. Work
requests and results with a missing or different `engine_commit` are rejected;
unset leaves existing behavior unchanged. This check uses the worker's
reported revision, not an image attestation: run only the same pinned image
digest or tested runtime bundle, and keep the old fleet on its own C2.
Enabling the guard does not change or reclassify work already in the database
or cancel existing leases.

For a legacy epoch already in progress, pinning a new revision does not make
its earlier results use that revision. If mixing historical results is
acceptable, pause affected epochs, prevent new user-match submissions, quiesce
the old workers, and drain or release their leases before enabling the guard.
Also settle any in-flight results and user-match leases: pausing an epoch does
not pause user matches. Notify donor operators before switching: incompatible
workers will keep polling without receiving work. Slow or watchdog-retried
games can make a natural drain lengthy. Gracefully stopping a worker releases
unfinished leases without counting an attempt; if release fails, wait for
expiry and check for exhausted attempts or retryable failures. Confirm no
epoch or user-match work remains assigned before restarting C2 with the new
pin, then start only the tested image and resume.
The pin applies to the entire C2, and enabling it earlier rejects old workers'
results as well as their leases. Pool workers record the engine revision per
run before starting the engine; recovered results retain that revision. Runs
created by older clients have unknown provenance, so a pinned C2 rejects their
recovered results and their games must be retried after their leases expire.
Drain old workers before the switch even when using the updated client.
Existing fixed-effort replay cohorts, including
pending user matches, require the same build provenance and cannot be migrated
this way; finish or segregate them and use a separate cohort for a new build.

Before creating a new epoch, update and verify the C2's own engine checkout
as well as the worker image. The C2 records that checkout's Git revision when
it creates the run; if a known revision differs from a fixed-effort epoch
result's reported engine revision, the result is rejected. Updating the
checkout does not change the recorded revision of an existing epoch. A
snapshot without Git history may have no recorded revision, so do not treat
this check as build attestation.

Explicit effort in the pinned engine uses strict numeric evaluation and
seeded flip physics. Replay requires the same compiled engine, runtime
build, card registry and complete specification, not only the seed.

Replay results carry the complete canonical spec, its hash, full action
hash and final-state hash. The client extracts proof from the engine's
`meta`/`end` records even when the full stream exceeds the 5 MB upload cap.
C2 checks persisted seed, decks/seats, agent, effort/version and limits;
pins build/card/profile/evaluation provenance for the cohort (for epochs,
per generation and ignoring the effort number); and checks
known epoch source revisions. Invalid proofs, infrastructure failures
and exception rows do not become fitness evidence.

Wall-time timeouts and watchdogs are **interrupted attempts**, not draws.
Pool mode retries an engine error on the exact immutable spec once locally; a
wall-clock cut is reported at once. After another
failure, lease recovery handles it. A dying watchdog JVM is closed before
more work is fed to it. Interrupted attempts do not increment completed
games or submit a partial outcome. Deterministic turn/action/stuck-limit
outcomes remain valid.

Submitting the same logical game with identical canonical output is
idempotent, even if duration changes. Conflicting canonical output is
rejected, never overwritten or counted twice. These are integrity checks
over worker-reported proof, not independent re-execution or attestation.

Replay epoch acceptance, cohort pinning, contribution counters and tracking
ingestion share a database transaction. An ingestion failure before commit
rolls back acceptance, so a retry after restart can persist the game rather
than being ignored as already submitted.

The offline smoke verifier prepares four real C2 leases in a fresh local
database, then checks engine results, duration-only duplicates and conflicts.
From the service checkout, set `ENGINE` to the pinned engine checkout and
`PROOF` to a new absolute output directory:

```bash
FIXTURE="$ENGINE/ai/src/test/resources/arena/calibration-v1-creature-mirror.json"
OPENBLAS_NUM_THREADS=1 python -m tools.distributed.replay_smoke prepare "$PROOF" --fixture "$FIXTURE"
(cd "$ENGINE" && just match-series-batch "$PROOF/batch.json" "$PROOF/engine" 2)
OPENBLAS_NUM_THREADS=1 python -m tools.distributed.replay_smoke verify "$PROOF" --fixture "$FIXTURE"
```

Keep the generated spec, logs and `roundtrip-proof.json`. This is protocol
verification, not a representative throughput or AI-strength benchmark.

## Admin panel

`GET /admin` serves a single-file web panel (no external dependencies — it
ships as `tools/distributed/admin.html` and is baked into the `mtg-c2` image).
Log in with the server token (full access) or any valid API key (read-only:
the API-keys view and its controls are hidden). The credential is kept in the
browser's `localStorage` until you press **Logout**, so avoid logging in on
shared machines; the page itself is open, but every data API requires
`X-C2-Token`.
On a remote box, reach it through an SSH tunnel:

```bash
ssh -L 8080:localhost:8080 -p <ssh-port> <user>@<c2-host>
# then open http://localhost:8080/admin
```

What it shows:

- **New epoch** (server token only) — "＋ New epoch" in the sidebar starts
  from the server defaults; "Clone" on an epoch pre-fills its settings and
  decks. Common settings are form fields, the rest are editable as JSON, and
  seed and compare-pool decks are picked from the deck database.
- **Epoch progress** — every epoch with strategy, status, a done/total work
  unit bar, and generation counter; auto-refreshes every 5 s (toggleable).
  Clicking an epoch opens its config (including run dir, engine commit and
  wall time), a fitness-trajectory chart (best/mean per generation), the
  per-generation table (units, best/mean fitness, distinct decks, mean
  pairwise deck similarity, games recorded), the champion track, per-worker
  stats (games, mean game duration, engine commit, host), any failed or
  in-flight units with their errors, and collapsible decklists for every
  seed and pool deck. The MESB archive draws as a heatmap; on 3D epochs a
  slider picks the colour-entropy band, and a **3D view** button toggles a
  rotatable scatter of all incumbents in (turns, ratio, entropy) space
  (drag to orbit, scroll to zoom, click a sphere to open the candidate).
  Auto-refresh preserves the selected band, the 3D camera, scroll position,
  open decklist blocks, and any open candidate drawer or full-screen view.
  The current generation's compact deck-progress grid shows each deck's
  percentage and completed, in-flight, queued and failed evaluation games.
  Hover or focus a tile for its counts; selecting it opens the deck.
  For matchup racing the chart projects remaining
  games using the average of successfully settled matchups, bounded by the
  current cap and already queued games; this estimate can change. Until there
  are samples, or when racing is disabled, it shows queued work only. Archive
  contests and Hall-of-Fame maintenance are not included in this chart.
- **Contribution leaderboard and epoch worker rates** — select the last hour,
  24 hours, 7 days, 30 days, or all time. Selections survive reloads.
  Game totals, games/hour, and worker/contributor ranking use the selected
  period; epoch worker statistics include only that epoch. All-time rates
  average over the recorded lifetime, rather than extrapolating the latest
  games. Contributor failures and request counts remain explicitly labeled
  lifetime totals, while in-progress counts are live. Period counts use
  retained game records, including on-demand matches on the leaderboard.
  Only workers with games or assigned work under a key appear in its list;
  request-only records do not establish a worker association. Stale workers
  are hidden by default based on activity under that key, not their global
  heartbeat. Expand a worker's **Metadata** block
  to see its complete registration and latest game metadata; open blocks
  survive refreshes. The registration `capacity` is the latest refill request,
  not configured concurrency; configured capacity appears in `info`.
- **Lineage** — an SVG family tree per run, laid out so each child sits under
  the branch it came from: one row per generation growing top-to-bottom
  (generation labels on the left carry that generation's deck diversity),
  colliding siblings spread symmetrically around their parents with the
  fittest node of a cluster centred — which keeps a dominant lineage from
  walking sideways across generations — nodes coloured by fitness, a **solid
  edge for the parent-A lineage and a dashed edge for the parent-B crossover
  partner**, markers for seeds (S),
  elites (E), immigrants (I), champions (★) and generation bests (◆). The
  tree is **zoomable and pannable** (scroll / drag, plus fit and 1:1
  buttons) with level-of-detail rendering — at overview zoom a huge run shows
  coloured dots per generation band, edges appear at mid zoom, full node
  labels at close zoom — so very large generations stay usable. **Hovering a
  node previews its whole family** (all ancestors and descendants, via
  either parent; computed lazily per hover) and dims the rest; **clicking
  holds the highlight** — it survives the mouse leaving (hovering other nodes
  still previews; the mouse falls back to the held family), click the node
  again or the tree background to release — and opens the detail drawer.
  The tree **shows only lineages that reach the newest generation** by
  default: a checkbox above it keeps every candidate in the newest row plus the
  ancestors reachable from them through either parent link, so a gen-0 seed
  whose line died out — and the dead branches hanging off it — stay out of the
  picture, and the kept nodes re-pack into the space they leave. Un-tick it to
  draw every candidate as before. The newest row is always kept whole, so a run
  still on generation 0 renders unchanged. The setting persists in localStorage,
  and the text beside the checkbox says how many candidates are hidden and
  which generation is the target. The filter is browser-side (`liveNames` in
  `admin.html`); the endpoint always returns the whole run.
- **Individuals** — clicking a node opens a drawer with the decklist
  (nonbasics + lands, each entry with a Scryfall thumbnail), the mutation
  trail, a per-opponent win/loss breakdown
  (with the pool deck each `refN` slot maps to), the generation rank, the
  full per-game record (opponent, seed, seat, outcome, turns, actions,
  duration, illegal actions, draw reasons/exceptions), and clickable
  ancestor/children chips to walk the family in either direction.
- **Pool decks** — open a pool deck from the epoch or a game to see its
  record against candidates in that epoch. Its full-screen view aggregates
  completed epoch work units across epochs using the same pool file and
  identical saved card-list snapshot, including gauntlet payoff games. It
  shows every opponent, per-epoch records, composition, game shape, and up to
  100 recent games; games without a matching saved work-unit snapshot are
  excluded. Results and seats are shown from the pool deck's perspective.
- **Match view** — per-game record rows carrying an uploaded action stream
  are clickable (▶): the game replays as a **semi-animated play-by-play** of
  the engine's jsonl event log — turn/phase banner, the acting bot and its
  action, both players' life (flashing on change), hand and battlefield as
  **card-image chips** — real card art with the name as caption, tapped/
  counter state, cards animating into zones — GY / library / exile counts,
  a notable-event feed (damage, draws, decisions with the bot's prompt and
  choice), a clickable turn timeline, and play/pause/step/speed/seek
  controls with keyboard shortcuts. Card images are fetched **browser-side**
  from Scryfall's collection endpoint (≤75 names per batched call,
  CORS-enabled, no server proxy), cached in-memory + localStorage and
  rate-limit-queued; unresolvable names fall back to plain name chips.
  Workers
  upload each finished game's stream with its result (≤5 MB; bigger or older
  games simply have no ▶); the server stores streams as files under
  `data_dir/streams/` compressed with gzip and serves uncompressed NDJSON via
  the token-guarded stream endpoint; existing plain streams remain readable.
  Streams of games killed mid-write may end truncated — the parser skips
  malformed lines and says so instead of failing.

The panel is read-only. Its data comes from five token-guarded endpoints
(queries in `tools/distributed/admin_api.py`):

| Endpoint | Returns |
|---|---|
| `GET /admin/api/overview` | epochs + progress + clients + queue summary |
| `GET /admin/api/epoch/<id>` | config, per-generation progress + fitness, champions |
| `GET /admin/api/run/<run_id>/lineage` | every candidate with parent links (the panel hides dead-end lineages by default) |
| `GET /admin/api/candidate/<cand_id>` | decklist, per-game record, ancestors, children |
| `GET /admin/api/game/<game_id>/stream` | the game's raw jsonl action stream (ndjson) |

## When a worker polls

A worker with a feed-mode engine (`docs/ai/match-series.md` § Feed mode in the
engine) keeps one JVM running and starts the next game from a local backlog the
moment a slot is free. Every poll and every submitted result takes the C2's
global lock, so polls are few and large:

- The worker measures slot time per finished game, counting games still running,
  and leases enough to keep all slots busy for `CLIENT_TARGET_POLL_SEC` (120s),
  up to twice its capacity. It polls again just before the backlog runs out.
- Results go out in groups of up to 8, within 30s of finishing. Undelivered
  results beyond one group reduce the next lease one for one.
- If the server gets slow, the period stretches (up to 300s) so that this worker
  occupies it for about 5% of the time at most.
- While the queue is empty, polls back off to one per 60s.
- When a request fails (restart, 5xx such as `database is locked`), the worker
  stops polling and submitting, waits 5s doubling up to 120s (randomised), and
  then probes: a heartbeat, one result, then 2, 4 and 8 per request again.
- Finished games stay in the work volume until confirmed (`out/delivered.txt`).
  A restarted worker submits what an earlier one left behind in the last 24h.

Games in the backlog are not available to other workers, so before each lease the
worker asks the server what is left (`/api/health`) and holds back:

- It never holds more than its share of all unfinished games, by its slots
  against those of all live workers (looked up every 10 minutes).
- It builds no backlog in the first minute after the queue refills, so workers
  sleeping between polls get their turn.
- Its backlog is at most 5% of the games still pending.

`CLIENT_FAIR_SHARE=0` turns this off.

With an older engine the worker falls back to batch mode: one JVM per batch, and
no poll until the batch's slowest game is done.

## Reliability model

- **Leases.** `POST /api/work` marks units `assigned` with a
  `lease_until = now + lease_sec`. The client renews (`/api/renew`,
  `/api/heartbeat`) from a background thread every `lease/3`, so batches
  longer than the lease are not requeued mid-flight.
- **Stopped clients.** On SIGTERM (`docker stop`) or Ctrl-C a client hands its
  unfinished games back with `POST /api/release`. They requeue at once and the
  lease does not count towards `max_attempts`; games of a stopped epoch or a
  cancelled match are dropped. The client releases before delivering finished
  results, to fit Docker's 10s stop timeout. The endpoint is additive: older
  clients never call it, and a newer client facing an older server leaves its
  leases to expire. Update the C2 to get the benefit.
- **Crashed clients.** A dead client stops renewing; its lease expires and
  the tick thread returns its units to the queue (`release_expired_leases`).
  Any live client picks them up. Units retry up to `max_attempts` (default
  3). An epoch game is then retried (below); a user-match game fails loudly with
  `error='lease expired after N attempts'` —
  failures are visible in the DB, never silently dropped.
- **Errored games.** A worker reports a game the engine raised on with
  `POST /api/fail`. It is tried again up to `max_attempts` times and then fails
  with `error='engine error: …'`, without the retries below. Older workers stay
  silent, so those games still look like an expired lease until they update.
  Attractions are left out of the card pool: the engine rejects them in a
  library.
- **Game retries.** An epoch game that did not finish for a reason other than
  an engine error is requeued up to 3 times before it counts against its
  candidate. A wall-clock `timeout(...)` or exhausted lease keeps the seed and
  doubles `timeout_sec` (at most 3600). A `stuck(...)` or `maxActions(...)`
  action loop is deterministic, so it gets a new seed. `maxTurns(...)` is a real
  draw. Engine errors and exceptions are recorded as they are. Once the retries
  are spent, the row is stored (or the unit fails) as before.
- **Partial engine death.** If the engine JVM is killed mid-batch (runaway
  watchdog halt, OOM), the client submits the games already finished. In pool
  mode it replays the others itself, once, while it still holds their leases;
  otherwise they requeue via lease expiry. The generation completes
  when every unit is `done` or `failed`; candidates with missing games get
  `incomplete=1` and their fitness reflects only completed games.
- **Duplicate results.** Submitting a `done` unit is rejected
  (`already submitted`) — a requeued-then-redone game cannot double-count.
- **Row validation.** A submitted row must have 17 fields and match its
  unit's two bot names (either seat order) and seed, or it is rejected 422.

## Epoch lifecycle

1. `POST /api/epochs` validates config and decks (every card must be engine-
   implemented; DFC names resolve like everywhere else), creates the `runs`
   row and the artifact directory, then plans generation 0 from the seed
   decks and enqueues `population × pool × games` work units. With the
   evolution pipeline's funnel on, only the stage-1 games are enqueued at
   first — see *Evolution pipeline* below.
2. As results land, the tick thread checks generation completion. When the
   last unit of a generation settles: fitness is computed
   (`fitness_from_rows`), candidates updated, gen best set, champion event
   recorded on **strict improvement** (ties never dethrone), champion deck
   written to the run directory, `fitness.csv` written for artifact parity.
3. The next generation is bred server-side with the selected offspring
   criterion (`breed_strategy`, default `elites-plus-crossover`) — the same
   registry the local driver uses. Breeding RNG is seeded from
   `breeding_seed + generation × 1009` — deterministic per epoch config.
4. After `max_generations`, the epoch (and its run) is marked `complete`.

## Breeding strategies

The offspring criterion is pluggable. Strategies live in one registry —
`deck_ga.BREED_STRATEGIES` — and both entry points breed through it: the C2
server via the epoch's `breed_strategy` field, the local driver via
`--breed-strategy`. An unknown name is rejected at epoch creation (or at
argument parsing), before any game is queued.

| Strategy | What it does |
|---|---|
| `elites-plus-crossover` (default) | Top `elites` survive unchanged; the rest are crossover children of the top half, each with `mutations_per_child` graph-walk mutations. One-candidate populations fall back to single-parent mutation. |
| `mutation-only` | Elites survive; every child is a single-parent mutant — recombination off. Use to measure how much crossover contributes. |
| `elites-only` | Pure selection: only the top `elites` survive, no variation. The population shrinks to `elites` — legitimate, and useful as a stagnation baseline. |
| `champion-ladder` | Champion-focused local search: the best deck survives, and the remaining slots are its mutation neighbourhood — depth-1 children each substitute one *distinct* non-land card with a graph neighbour (a systematic sweep), deeper rungs chain 2, 3, … substitutions, and a share of slots gets a random substitution with an unrelated card (the 60-card-constraint form of removing/adding a card). |
| `crowded-crossover` | Diversity-preserving crossover: the elite/breeding-pool set is chosen by walking the fitness ranking and admitting only decks dissimilar to everything already admitted (`deck_similarity` ≤ cap — a "top K" that is top K *mutually distinct*); children are crossovers of pool pairs, retried against fresh pairings when too similar to a placed deck; `immigrants` slots take fully random decks. Quality is safe: the best deck is always admitted first, and champions are recorded separately regardless of population composition. |
| `mesb-lexicase` | The PLAN.md pipeline criterion: ε-lexicase-select a parent from the persisted MESB archive (one incumbent per behavioural cell), mutate its **spell genome** with the vector operators, and let the mana solver rebuild the base. The archive — not elite slots — persists quality. Requires the new-pipeline fields; see *Evolution pipeline* below. Runs through the C2 (the local driver's breed context carries no archive). |

Strategy-specific knobs go through `breed_params` (epoch config field /
`--breed-params` JSON / `create-epoch.sh --breed-params`). `champion-ladder`
reads: `max_depth` (default 3), `structural_fraction` (default 0.25),
`depth_weights` (default geometric 1, ½, ¼, …). `crowded-crossover` reads:
`similarity_cap` (default 0.6; repaired decks share the same balanced land
base, so the metric's floor is 0.4 and caps must sit above it), `parent_pool`
(default 10), `immigrants` (default 1).

Adding one: write `def my_strategy(ctx: deck_ga.BreedContext) ->
list[deck_ga.Individual]` in `tools/deck_ga.py` (the context carries the
ranked previous generation, population/elites/mutation parameters, the card
graph, land set, fill universe, RNG and `strategy_params`), register it in
`BREED_STRATEGIES`, and it is available to both drivers immediately. A
strategy owns the lineage fields (`parent_a`/`parent_b`/`ops`) — they are what
lets any deck be walked back to its seed decks.

## Evolution pipeline (PLAN.md, opt-in)

Setting `breed_strategy: "mesb-lexicase"` switches an epoch to the
PLAN.md evolution pipeline — spell/land-separated genomes, a MAP-Elites
(MESB) archive, ε-lexicase selection, and optionally a two-stage racing
funnel. Every piece is additive and config-gated; epochs that don't set it
behave exactly as before. The schema-v2 migration runs automatically on
connect (additive columns and tables; existing rows keep their defaults).

**Genome + mana solver (`tools/mana_solver.py`).** A genome is the spell
list only; lands are never mutated. After each evaluation the solver
rebuilds a legal mana base from the genome: land count from the PLAN.md
curve formula (clamped 18–27), greedy colour-pip allocation preferring
dual/fetch lands over basics, basic lands exempt from the 4-copy cap.

**Detailed fitness.** New epochs default to `fitness_model: "downside"`.
For each opponent, calculate `p = (wins + 0.5·draws) / games`. The fitness
used for archive placement, generation best, and champion is
`F = mean(p) − 0.25·mean(max(0, 0.5 − p)) − size_penalty`. Opponents have
equal weight regardless of game counts. A poor matchup is a modest penalty,
not a disqualification, and improving any matchup improves F. Lexicase uses
the individual opponent win scores.

Existing epochs without a fitness model retain legacy scoring. It uses
`s = 0.7·I(win) + 0.3·sigmoid((life_self − life_opp)/10)` per game and
`F = mean(s_per_opp) − fitness_lambda·std(s_per_opp) − size_penalty`
for the archive. Legacy champion ranking uses pooled win rate (equal-weight
per-opponent win rate for matchup-racing generations). Explicitly setting
`fitness_model: "legacy"` also preserves that behavior for a new epoch.
Scores from the two models should not be compared directly.

Behavioural descriptors: `behavior_x` = mean game length (pacing),
`behavior_y` = non-creature spell ratio (composition), and `behavior_z` =
color entropy. These and per-opponent scores are stored in the `candidates`
table (`fitness_F`, `behavior_x/y/z`, `cell_x/y/z`, `opp_scores_json`).

**MESB archive.** An `archive_grid` (default 10×10) cell grid with sliding
percentile boundaries, recalibrated each generation from the evaluated
decks; one incumbent per cell, replaced only on strictly higher `F`.
Persisted in `archive_members` (boundaries in `meta`), so it survives
server restarts and feeds the next generation's selection pool. The admin
panel draws it as a heatmap on the epoch page, with a band slider for the
colour-entropy axis and an optional 3D scatter of the incumbents.

Before replacing an occupied cell, spec-mode epochs run a **contest**. The
incumbent and the cell's best challenger from this generation (or, for an empty
cell — including gen 0 — the top two candidates) keep playing balanced games
against every active opponent until their approximate 95% fitness intervals stop
overlapping, or each interval is within ± `archive_ci_halfwidth` (default 0.03,
i.e. ±3 points). The higher `F` then takes the cell; a tie keeps the incumbent.
The generation waits in the `archive` phase, one round at a time for all
contested cells. Each round grows a deck's sample by at most about half. A deck
whose games fail to add evidence is dropped from the contest (a failing
incumbent keeps its cell), so a broken matchup cannot block the generation.
`archive_ci_halfwidth` can be changed on a running epoch (admin panel or
`breed_params`) and applies from the next round. Tightening it is expensive:
halving the half-width needs about four times as many games (±3% is roughly
1,700 games per deck, ±2% roughly 3,750).

Legacy (non-spec) MESB epochs instead re-evaluate a competitively challenged
incumbent once per generation: one batch of `games_per_matchup` per active
opponent, then fitness is compared again.

Contest, re-evaluation and Hall-of-Fame games **append evidence**, rather than
replacing a deck's earlier sample. Fitness and opponent scores are
recomputed from its completed, independent training games against the current
active corpus, with the epoch's agent and game limits. Repeated seeds in the
same matchup and seat count only once. Results against inactive opponents
remain stored and become usable again if those opponents return. A deck's
behavioural coordinates stay fixed while its fitness and sample
count are refreshed; its fitness can decrease.

Hall-of-Fame recalibration now uses fresh seeds and balanced play/draw pairs
against every other active opponent; a deck never plays itself for archive
fitness, and historical self-play is excluded. Its total game budget is rounded
up to a full balanced round, with at least two games per opponent. Holdout games
are not mixed into training history. Confidence intervals decide how long a contest
runs; replacement still uses observed fitness, not a requirement
for statistically significant superiority over the incumbent.

**ε-lexicase selection.** Each gauntlet opponent is a test case: shuffle
opponents, keep only candidates within `lexicase_epsilon` (default 0.04)
of the best against the current one. A deck that is merely average overall
survives as long as it is near-best against *some* opponent — the
anti-collapse mechanism for non-transitive metagames.

**Three-tier seeding (`tools/seeding.py`).** `seed_strategy: "tiers"`
generates generation 0 instead of reading `.dck` files: 30% perturbed
shells of the supplied decks, 50% vector-cluster anchors built around
staples (ranked by `edhrecRank`), 20% curve-constrained random walks.
`"files"` (default) keeps the curated-list behaviour.

**Two-stage racing funnel.** `funnel: {...}` splits each matchup into a
cheap screening stage and a full evaluation, so games go only to candidates
worth measuring:
- **Stage 0 (static gate)** — a deterministic filter on tier seeds and every
  offspring before any game is queued: the size floor, the non-basic copy
  cap, and a `castability` score ≥ the `castability_min` knob (default 0.85).
  File seeds bypass the gate — they are curated, engine-validated inputs.
- **Stage 1** — each candidate plays `stage1_games_per_opp` games against
  the incumbent of its archive cell; candidates whose normal-approximation upper
  confidence bound on `F` (`ucb` knob, default 0.90) falls below the
  incumbent's fitness are culled via `race_checkpoint`. In spec mode, racing
  also stops once the confidence interval on `F` is within `race_margin`
  (default ±0.05; `race_precise`), with `max_games` as the hard cap.
- **Continuous racing (spec mode, `continuous`, default true)** — there are
  no stage or step barriers. When a candidate's in-flight games fall to 25% of
  its last increment (`FLOW_TRIGGER`) it is judged on the games already
  finished, then stopped or given its next increment while stragglers still
  run. The generation settles when every candidate has stopped and no unit is
  unsettled; the game-floor top-up fires as soon as every candidate has been
  through the stage-1 gate. State lives in the `spec_flow_<epoch>_<gen>` meta
  row and phase `flow`. `"continuous": false` restores the barrier phases
  (`stage1`, `race:N`); generations already in those phases finish under them.
- **Pipelined breeding (`prebreed_low_water`, default 40; 0 disables)** — once
  a continuous generation's unassigned queue falls to that many units and every
  candidate has passed the stage-1 gate, the next generation is bred and its
  stage-1 games queued before the current one settles (marker meta
  `spec_prebred_<epoch>_<gen>`). Children are bred from the archive without the
  tail's last settlements; the advance adopts the pre-bred batch and judges
  its finished games against the then-current archive. Not done before a
  Hall-of-Fame generation, whose event changes the gauntlet.
- **Stage 2** — survivors race the remaining games (per-candidate budget
  capped by `stage2_max_games`); the full per-opponent scores drive
  ε-lexicase and the archive.

**Per-matchup win-rate racing (spec mode, opt-in).** Set
`spec.matchup_racing: true` when creating an epoch, or enable **matchup
racing** in the running epoch's Breeding & evaluation controls. Existing
and already pre-bred generations finish under their original rules; newly
bred generations use the new mode. Every candidate, including generation-0
seeds, is evaluated separately against every active gauntlet opponent.
The old stage-1 gate, per-candidate race caps, generation game-floor top-up
and pre-breeding do not apply to these generations.

Each matchup starts with 16 balanced play/draw games (`matchup_min_games`),
then continues in balanced batches (`matchup_batch_games`, 10 by default).
At the end of each batch, a time-uniform 95% confidence sequence on the
average play/draw win score (draws count as half a win) stops that matchup
if its interval is entirely above or below 50%. Other matchups for the
candidate continue independently. Otherwise games continue until
`matchup_max_games` (default 100) and the result is reported as
**inconclusive**. Game failures, unfinished games and invalid results (after
any [game retries](#reliability-model)) are
also inconclusive rather than evidence of a draw. The candidate panel
displays each matchup's status and confidence interval.

The minimum, cap, and batch size are even numbers of games and can be changed
while an epoch runs. They apply at the next completed batch; already queued
games are not canceled. A batch can be shortened to respect the cap, or
enlarged to reach an increased minimum. Increasing the cap resumes
cap-limited matchups in the current
generation; increasing the minimum resumes decisions made with fewer games.
Completed generations are not reopened. `matchup_confidence` (default 0.95)
and `matchup_advantage` (default 0) can be set in the spec when creating an
epoch. The cap must be at least the minimum. A 100-game cap
generally cannot distinguish a slight 2-point edge;
the rule identifies clearer mismatches and labels the rest inconclusive,
rather than guaranteeing a decision.

The confidence sequence assumes independent randomized play/draw pairs with
a stable mean for the specified decks, engine and agent. Coverage is per
matchup, not a simultaneous guarantee across all decks tested. Each game
gets a fresh random seed, stored with its work unit for retries and
reproducibility. Aggregate fitness and parent selection use the observed
games; an inconclusive matchup is not evidence that the decks are equivalent.
For new downside-scored epochs, the displayed fitness and champion ranking
use F above. For legacy epochs, matchup-racing generations rank by the
equal-weight average win rate rather than pooling games.

New downside-scored epochs automatically queue the current champion against
four separate holdout decks every 10 generations (generation indices 10, 20,
and so on), four games per opponent. These 16 match-lane games do not feed
training fitness. The holdout view reports each scheduled generation's
training and holdout win scores (draws count half), progress, and scheduling errors;
failed scheduling is retried. Holdouts are selected from `holdout_decks/`,
excluding exact copies of seed, pool, evaluated, and current or former
gauntlet decks at queue time, with synthetic decks filling any shortfall.
Future evolved decks may still duplicate a holdout. Synthetic decks use the
same generator as training seeds and are not a substitute for an independently
curated test corpus. Results
against a repeatedly inspected holdout can themselves be overfit.

The phase per generation lives in `generation_funnel`; the admin panel
shows it as a badge column. The funnel requires `mesb-lexicase`.

New `EpochConfig` fields (all optional, all validated by `validate()`):

| Field | Default | Meaning |
|---|---|---|
| `seed_strategy` | `"files"` | `"files"` reads `.dck` seeds; `"tiers"` generates them. |
| `funnel` | `null` | Staged-evaluation knobs (`stage1_games_per_opp`); requires `mesb-lexicase`. |
| `fitness_model` | `"downside"` for new epochs | Downside-penalized win score; `"legacy"` retains the original model. |
| `fitness_lambda` | `0.35` | Legacy consistency penalty in `F` (unused by downside scoring). |
| `size_penalty_k` | `0.0` | Deck-size pressure: `F -= k·max(0, size − target)`. `0` disables it. |
| `size_penalty_target` | `70` | Deck size (cards, lands included) the penalty starts above. |
| `lexicase_epsilon` | `0.04` | ε-lexicase tolerance band. |
| `archive_grid` | `[10, 10]` | MESB grid shape. |

The size penalty damps oversized decks — which otherwise win on consistency
alone (measured coupling ≈ +0.014 F per extra card in epoch 15) — without
touching decks at or below the target, so quality still decides inside the
band. It is applied in `fitness_from_rows_detailed`, so it gates the archive,
the Hall-of-Fame, and every F comparison alike. To apply it to an epoch that
already has evaluated candidates, run `tools/distributed/apply_size_penalty.py`
(recomputes stored F from `opp_scores_json`, idempotent and retunable).
That migration supports legacy epochs only; it refuses downside-scored epochs
because their champion rankings would also need to be recomputed.

`breed_params` additionally accepts `epsilon` (overrides
`lexicase_epsilon`; `"adaptive"` gives a per-opponent band from the pool's MAD,
floored by `epsilon_floor` (default 0.02) and by the incumbents' sampling noise
using the `games` count in cell metadata), `shrink` / `shrink_games` (discount
thinly measured incumbents' per-opponent scores toward the pool mean),
`explore` (0–1; the share of children whose parent comes from the frontier —
incumbents beside an empty cell — with the rest drawn from the top
`exploit_top` fraction by `F`, default 0.2; unset keeps one undivided pool),
`one_child_per_cell`, `land_pool` (dual/fetch lands offered to the solver) and
`telemetry` (card → removal weight for mutation slot choice).

The selection knobs can be changed on a running epoch (admin token) and apply
from the next breeding:

```
POST /admin/api/epochs/<id>/breed_params
{"params": {"epsilon": "adaptive", "shrink": true, "explore": 0.3}}
```

A `null` value removes a key. `explore` is the exploration/exploitation dial:
raise it to widen the archive, lower it to go deep on the strongest cells.
`tools/swap_deltas.py <c2.db>` logs which card swaps moved per-opponent scores
across all evaluated parent → child pairs (read-only; no behaviour change).

The same endpoint accepts `stage1_batch` (candidates per generation) for
spec-mode epochs; it is stored in the epoch's `spec` profile and applies from
the next generation bred. The full over-generation batch is
`max(stage0_batch, 4 * stage1_batch)`.

## Querying results

The C2 database is a `deck_ga_db` database plus operational tables
(`clients`, `epochs`, `work_units`):

```bash
python3 tools/deck_ga_db.py --db runs/c2.db trajectory --run 1
python3 tools/deck_ga_db.py --db runs/c2.db champions --run 1
python3 tools/deck_ga_db.py --db runs/c2.db lineage --run 1 --candidate g2_c03
python3 tools/deck_ga_db.py --db runs/c2.db --sql \
    "SELECT game_id, client_id, state, attempts FROM work_units LIMIT 20"
```

Worker metadata (wall time, engine commit, hostname) lives in
`work_units.metadata_json`.

## Testing

```bash
cd tools/distributed
python3 -m unittest test_distributed -v     # core + HTTP + client, no engine/vectors
```

The suite stubs the vector graph, uses synthetic implemented-card sets and
runs the real HTTP server on an ephemeral port. The client's `--dry-run`
mode drives the same pipeline end-to-end without the engine.

## Known limitations

- **One queue, FIFO.** Priority scheduling and work-unit prefetch limits are
  not implemented; a client holds at most
  three times its `capacity` (playing plus backlog).
- **Breeding needs the vector corpus.** The C2 server loads the ~0.5 GB
  matrix at first breeding. Workers never touch it.
- **No result cross-checking.** BOINC validates results against redundant
  copies; here the engine is deterministic (paired seeds), so one copy is
  authoritative. A malicious/buggy client could still submit fabricated rows
  that pass format validation — run only with tokens you control.
- **Epoch stall without workers.** If no client polls, the epoch simply
  waits; there is no deadline.