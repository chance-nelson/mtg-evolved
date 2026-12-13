# Restoring an existing C2 state onto a new containerized C2

This runbook moves a running bare-metal (or old-container) C2's complete
state — database, epoch artifacts, and input data — onto a fresh host
running `docker-compose.c2.yml`. The server's schema migrations are
additive and idempotent, so the restored database simply opens; no
schema hand-migration is needed.

## 0. What a backup kit contains

A kit is a directory (the backup procedure at the bottom produces one) with:

| File | Restore destination |
|---|---|
| `c2.db` (or `c2-exp.db`) | the `c2-data` volume, at `/data/c2.db` |
| `exp-artifacts.tar.gz` | the `c2-data` volume, at `/data/artifacts/` |
| `land_table.json` | the `c2-data` volume, at `/data/land_table.json` (optional — rebuilt from the card db on first start if absent) |
| `vectors.tar.gz` | host: `$VECTORS_DIR` |
| `deck_database.tar.gz` | host: `$DECK_DB_DIR` (also shipped with the repo) |
| `card_database.tar.gz` | host: directory of `$CARD_DB_FILE` |
| `oracle-cards.jsonl.gz` | host: `$ORACLE_FILE` |
| `engine-src.tar.gz` | host: `$ENGINE_DIR` (optional — see step 3) |
| `MANIFEST.txt`, `SHA256SUMS` | verification reference |

Each kit's `MANIFEST.txt` is authoritative for its exact contents and the
verification counts to check afterwards.

## 1. Prerequisites (new host)

- Docker with the compose plugin; ~4 GB disk for the kit + image + data.
- Clone this repo (anywhere; it supplies the compose file and Dockerfile):

  ```bash
  git clone https://github.com/chance-nelson/mtg-evolved.git
  cd mtg-evolved/distributed/docker
  ```

- Copy the kit to the host, e.g. `/opt/mtg-c2/restore/`.

## 2. Lay out the host data

Follow the layout in `.env.c2.example` (example uses `/opt/mtg-c2`):

```bash
sudo mkdir -p /opt/mtg-c2/data
cd /opt/mtg-c2/data
tar xzf /opt/mtg-c2/restore/vectors.tar.gz         -C . --one-top-level=vectors   # or: mkdir vectors && tar xzf ... -C vectors
tar xzf /opt/mtg-c2/restore/deck_database.tar.gz   -C . --one-top-level=deck_database
tar xzf /opt/mtg-c2/restore/card_database.tar.gz   -C . --one-top-level=card_database
cp /opt/mtg-c2/restore/oracle-cards.jsonl.gz       .
# verify against the kit's SHA256SUMS:
sha256sum -c /opt/mtg-c2/restore/SHA256SUMS --ignore-missing 2>/dev/null || sha256sum -c /opt/mtg-c2/restore/SHA256SUMS
```

(The kit tars store paths relative to their source directory; if a tar's
member layout differs, extract into a scratch dir and move — the `MANIFEST`
records the source path of each file.)

## 3. The engine

The C2 uses the engine checkout only to scan implemented card names
(ripgrep over sources) — **no Gradle build needed**. Two options:

- **Recommended — the pinned submodule** (exact engine state, code-level
  source of truth):

  ```bash
  cd /opt/mtg-c2/mtg-evolved && git submodule update --init engine
  # .env.c2: ENGINE_DIR=/opt/mtg-c2/mtg-evolved/engine
  ```

- **Byte-identical fallback — the kit's engine tar** (if the kit includes
  `engine-src.tar.gz`):

  ```bash
  tar xzf /opt/mtg-c2/restore/engine-src.tar.gz -C /opt/mtg-c2
  # .env.c2: ENGINE_DIR=/opt/mtg-c2/engine
  ```

## 4. Configure

```bash
cd /opt/mtg-c2/mtg-evolved/distributed/docker
cp .env.c2.example .env.c2
```

Edit `.env.c2`:
- `C2_TOKEN` — set a **new** secret (don't reuse the old one if the C2 will
  be internet-facing; see step 7).
- `VECTORS_DIR`, `DECK_DB_DIR`, `ORACLE_FILE`, `CARD_DB_FILE`, `ENGINE_DIR`
  — the paths from steps 2–3.
- `C2_BIND` / `C2_PUBLISH_PORT` — default `127.0.0.1:8090` (loopback only).
  Put a reverse proxy in front for public access; for a proxy on another
  host, bind `0.0.0.0` and firewall the port to the proxy.

## 5. Restore the database + artifacts into the volume

Create the volume and copy the kit's state files in (uses the C2 image
itself as the copy helper — no extra pulls):

```bash
docker volume create mtg-c2_c2-data
docker run --rm \
  -v mtg-c2_c2-data:/data \
  -v /opt/mtg-c2/restore:/restore:ro \
  --entrypoint sh mtg-c2:latest -c '
    cp /restore/c2.db /data/c2.db &&
    mkdir -p /data/artifacts &&
    tar xzf /restore/exp-artifacts.tar.gz -C /data/artifacts --strip-components=2 &&
    cp /restore/land_table.json /data/land_table.json'
```

(If the kit's DB file is named differently, adjust `c2.db`. If the artifacts
tar was made with `tar czf ... runs/exp`, `--strip-components=2` is correct;
check with `tar tzf` first — members should strip down to the run
directories themselves.)

## 6. Build and start

```bash
docker compose -f docker-compose.c2.yml --env-file .env.c2 up -d --build
docker compose -f docker-compose.c2.yml --env-file .env.c2 ps    # healthcheck
curl -s -H "X-C2-Token: $(grep '^C2_TOKEN=' .env.c2 | cut -d= -f2)" \
  http://127.0.0.1:8090/api/health
```

(Every API endpoint requires `X-C2-Token` — the server token or an API key;
the panel page is the only public route.)

## 7. Verify the restore

1. `GET /api/health` responds (with `X-C2-Token`); `done`/`pending`/`assigned` counts are
   non-zero and match the kit's `MANIFEST` (± in-flight games).
2. The admin panel (`http://.../admin`) lists the expected epochs with the
   expected status/generation counters.
3. Spot-check the database against the MANIFEST counts, e.g.:

   ```bash
   docker compose -f docker-compose.c2.yml --env-file .env.c2 exec -T c2 \
     python3 -c "import sqlite3; c=sqlite3.connect('/data/c2.db'); \
       print(c.execute(\"SELECT COUNT(*) FROM work_units WHERE state='done'\").fetchone())"
   ```

4. **Rotate credentials before internet exposure**: the old server token and
   worker API keys were valid on the old host — create a fresh server token
   (new `C2_TOKEN` + restart) and fresh per-fleet API keys in the panel,
   then revoke the old keys. Point workers at the new `C2_URL` with the new
   key (worker config is env-only: `C2_URL`, `C2_TOKEN`, `CLIENT_ID`,
   `CLIENT_CONCURRENCY`).

## 8. Updating the deployment (easy-update path)

The state lives entirely in the `c2-data` volume and the host data mounts;
the image is disposable. To update:

```bash
cd /opt/mtg-c2/mtg-evolved
git pull
# back up first (consistent snapshot, server keeps running):
docker compose -f docker-compose.c2.yml --env-file .env.c2 exec -T c2 \
  python3 -c "import sqlite3,time; s=sqlite3.connect('/data/c2.db'); \
    d=sqlite3.connect('/data/backups/c2-%s.db'%time.strftime('%Y%m%dT%H%M%SZ')); s.backup(d)"
# build + roll:
docker compose -f docker-compose.c2.yml --env-file .env.c2 build c2
docker tag mtg-c2:latest mtg-c2:$(git rev-parse --short HEAD)   # rollback point
docker compose -f docker-compose.c2.yml --env-file .env.c2 up -d c2
curl -s -H "X-C2-Token: $(grep '^C2_TOKEN=' .env.c2 | cut -d= -f2)" \
  http://127.0.0.1:8090/api/health
```

Rollback on a failed update:

```bash
docker tag mtg-c2:<previous-sha> mtg-c2:latest
docker compose -f docker-compose.c2.yml --env-file .env.c2 up -d c2
```

Schema migrations are additive and run at startup, so older images open
newer databases only if the schema didn't change incompatibly — prefer
rolling forward; use rollback only to restore service, then fix forward.
Schedule the backup one-liner from step 8 (e.g. nightly cron) — the
`c2-data` volume is the single point of failure for C2 state.

## Producing a backup kit (source host)

On the old host, with the C2 **stopped** (or using the backup API against a
live server — it is consistent):

```bash
# consistent DB snapshot (works on a running server too):
python3 -c "import sqlite3; s=sqlite3.connect('runs/c2-exp.db'); \
  d=sqlite3.connect('runs/backups/kit/c2.db'); s.backup(d)"
tar czf runs/backups/kit/exp-artifacts.tar.gz runs/exp        # --strip-components=2 at restore
tar czf runs/backups/kit/vectors.tar.gz       -C vectors .
tar czf runs/backups/kit/deck_database.tar.gz -C deck_database .
tar czf runs/backups/kit/card_database.tar.gz -C card_database .
cp reports/scryfall-cache/oracle-cards.jsonl.gz runs/backups/kit/
cp reports/land_table.json runs/backups/kit/
# optional engine fallback:
tar czf runs/backups/kit/engine-src.tar.gz --exclude=build --exclude=.gradle \
    --exclude=node_modules --exclude=.git -C /path/to/parent engine
cd runs/backups/kit && sha256sum * > SHA256SUMS
```

Write a `MANIFEST.txt` recording: source host, C2 version/commit, the
verification counts (done/pending per epoch), and any path deviations.