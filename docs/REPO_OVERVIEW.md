# Repository Overview

> **Historical snapshot (2026-11-28).** The project now lives in the
> `mtg-evolved` git repository; the data workspace it links against is still
> `mtg-bot`. The genetic algorithm described below as *absent* now exists —
> see `docs/deck-ga.md` and `docs/distributed-ga.md` — and the repo has tests.
> Everything else in this file is the measured inventory it claims to be.

Inventory of `mtg-bot`, taken 2026-11-28. The card data on disk is dated 2026-07-06.
Every number in this file was measured from the files, not copied from a comment. Paths
are relative to the repo root (`/home/k4rrot/Workspace/mtg-bot-ougi/mtg-bot`).

Not a git repository. No `requirements.txt`, no packaging metadata, no tests, no CI.

## 1. What exists, and what does not

| Stage | State |
| --- | --- |
| Card corpus ingestion (MTGJSON) | Present — 34,633 card entries on disk |
| Card feature extraction | Present — `card2.py`, 32-d gameplay vector |
| Rules-text embedding | Present — BGE-M3 1024-d, scaled 0.1 |
| Card similarity graph | Present — 11 materialized thresholded edge lists |
| Deck ingestion (Moxfield → Forge `.dck`) | Present — 20 decks |
| Headless game simulation (Forge) | Present — 15,900 games already played |
| Match-result parsing and heat map | Present — 159 logs parsed |
| **Genome, population, fitness, operators** | **Absent** — no GA code anywhere |
| **Deck evaluation service (GA ↔ Forge)** | **Absent** — no deck → fitness call path |
| **Graph → deck-building consumer** | **Absent** — nothing loads the edge lists |

The repo is a working data pipeline with a large cache of results at both ends, and an
empty middle where the genetic algorithm belongs.

## 2. Layout

```
mtg-bot/
├── average_distance.py         probe: sample pairwise Euclidean distance stats   [ad-hoc]
├── build_edgelist.py           card vectors -> thresholded graph edge list (CSV)
├── card.py                     v1 vector builder, one card at a time             [superseded]
├── card2.py                    v2 vector builder, batched GPU -> .mtgvec
├── card_database/
│   ├── atomic_cards.json       MTGJSON AtomicCards 5.3.0 (2026-07-06), 156 MB, 34,633 cards
│   └── *.txt                   12,678 Forge card scripts (reference copy, unread)
├── vectors/                    34,625 x 1056-d .mtgvec + split 32-d / 1024-d partitions
├── card/card_metadata/         34,625 x 32-d .vec (duplicate of vectors/card_metadata)
├── edgelist_{0.75..1.2}.csv    graph at 10 thresholds, 0.05 apart
├── mtg_metadata_edgelist.csv   graph at threshold 0.5 on the 32-d space
├── deck/deck.py                Moxfield API -> JSON -> Forge .dck
├── deck_database/{json,dck}/   20 Modern decklists in both formats
├── match/match.py              parallel round-robin Forge simulation driver
├── match/match_analysis.py     parse match_logs -> win-rate matrix -> seaborn heatmap
├── match_logs/                 159 raw Forge simulation logs, 15,900 games
├── match_database/             empty
├── match_analysis/             empty
├── forge/                      empty
├── forge-runtime/              Forge 2.0.13 install (forge.sh, cards, AI profiles, docs)
├── forge-installer-2.0.13.jar  installer for the above
└── env/                        Python venv, currently broken (see §7)
```

## 3. Module reference

### `card2.py` — card vectorizer (use this one)

| Symbol | Behaviour |
| --- | --- |
| `build_base_gameplay_features(card_name, faces)` | Returns `(float32[32], cleaned_rules_text)`. Multi-face aggregation: front-face value + max across faces for numerics, union across faces for colours and types. |
| `batch_vectorize_all(cards_dict, batch_size=256, output_dir='./vectors')` | Three phases: CPU feature parse for the whole corpus → one `BGEM3FlagModel.encode` call over all text (`max_length=128`, fp16) → binary write. |
| `clean_rules_text(text, card_name, face_name)` | Drops `(...)` reminder text, replaces every face name with `THIS`, collapses whitespace. |
| `parse_stat(s)` | `"13"` → `13.0`; `"1+*"` → `1.0`; `"*"`/`"X"` → `0.0`. |
| `card_name_to_snake_case(name)` | Slug used as filename and as graph node id. |

```bash
python3 card2.py          # reads ./card_database/atomic_cards.json, writes ./vectors/
```

Outputs per card: `vectors/<slug>.mtgvec` (1056-d), `vectors/card_metadata/<slug>.vec`
(32-d), `vectors/card_text_embeddings/<slug>.vec` (1024-d, already scaled).

Constants: `TEXT_EMBEDDING_MODEL = "BAAI/bge-m3"`, `TEXT_EMBEDDING_SCALE = 0.1`.

### `card.py` — superseded v1

Same 32-feature scheme, same cleaner, same slug function. Encodes one card per
`model.encode` call, so a full run is ~34,600 model calls instead of one batched call.
Only writes `vectors/*.vec` when `do_text_embeddings=False`.

Two defects make the text branch unusable: `np.array(..., dtypes=np.float32)` raises
`TypeError` (`dtypes` is not a keyword), and `f_stats.get("faceName")` always returns
`None` because `faceName` is never stored in `f_stats`. Kept for reference.

### `build_edgelist.py` — graph builder

| Flag | Default | Effect |
| --- | --- | --- |
| `--dir` | `./vectors/card_metadata` | Directory of `.vec` files; falls back to `*.mtgvec` in the same directory when fewer than two `.vec` files are found |
| `--metric` | `cosine` | `cosine` = `1 - cos similarity`; `euclidean` = L2 |
| `--threshold` | `0.4` | Keep an edge only when distance ≤ threshold |
| `--output` | `mtg_metadata_edgelist.csv` | `.csv` or `.json` |

Implementation notes: the full N×N distance matrix is materialized in memory before
filtering, so runtime and peak memory grow with the square of the card count. At
34,625 cards that is ~4.8 GB for the float32 distance matrix plus ~9.6 GB for the two
int64 index arrays `np.triu_indices` allocates, before the edge list itself. Edges come
from the upper triangle only. Node ids are slugs.

### `average_distance.py` — threshold calibration probe

Samples 10,000 random pairs from `vectors/card_metadata/`, prints each distance, then
the mean. Hard-coded relative path, prints 10,000 lines to stdout. Useful only for
picking a threshold by eye.

### `deck/deck.py` — deck ingestion

| Symbol | Behaviour |
| --- | --- |
| `get_popular_moxfield_decks(format_name='modern', limit=3, page_number=1)` | Queries `api.moxfield.com/v2/decks/search` sorted by likes, then fetches each decklist with a 1.5 s delay. Undocumented API. |
| `json_to_forge_string(deck_json)` | Emits `[metadata] Name=` + `[Main]` + optional `[Sideboard]`. |

`__main__` writes `../deck_database/json/<id>.json` and `../deck_database/dck/<id>.dck`,
so it must run from inside `deck/`. Sideboards are dropped into `[Main]` (see
`docs/DATA_FORMATS.md` §5–6).

### `match/match.py` — simulation driver

Runs `xvfb-run <forge.sh> sim -d <deck1> <deck2> -n 100` under `multiprocessing.Pool`
with `cpu_count()` workers over every pair in `~/.forge/decks/constructed/`, and writes
`../match_logs/<d1>_vs_<d2>.txt`. Defaults to 100 games per pair. Captures stderr into
stdout; a crash is recorded inside the log file as `Simulation crashed (Exit Code: …)`.

### `match/match_analysis.py` — win-rate matrix

Reads every log in `match_logs/`, takes the last `Match Result:` line, builds a
deck × opponent win-rate pivot, and draws a seaborn heatmap (`meta_heatmap.png`). The
diagonal-50% fill is commented out. Script-level code with no functions; hard-coded
absolute paths (`/home/chance/mtg-bot/match_logs/`).

## 4. Game engine: Forge 2.0.13

`forge-runtime/forge.sh` runs `forge-gui-desktop-2.0.13-jar-with-dependencies.jar`
with `-Xmx4096m`. Java 21 is installed. The install carries the full card database
(33,288 card scripts in `res/cardsfolder/cardsfolder.zip`), four AI play profiles
(`res/ai/{Cautious,Default,Experimental,Reckless}.ai`), and the upstream Forge wiki.
Deck search path is `~/.forge/decks/constructed/`, which currently holds the 20 pools.

Simulation subcommand, read out of the shipped `SimulateMatch` class (an alternative
runtime for this role is evaluated in [ENGINE-ARGENTUM-EVAL.md](ENGINE-ARGENTUM-EVAL.md); the card
coverage that decision still waits on is scheduled in
[CARD-IMPLEMENTATION-PLAN.md](CARD-IMPLEMENTATION-PLAN.md)):

```
forge sim -d <deck1[.dck]> ... <deckX[.dck]> -D dir -n N -m M -t T -p P -f F -c C -q
  -d   deck names or filenames (quote multi-word names)
  -D   absolute directory to load decks from
  -n   number of games (default 1)
  -m   play full best-of-M matches instead of N separate games
  -t   tournament mode: Bracket | RoundRobin | Swiss
  -p   players per match, tournament mode only (default 2)
  -f   game format (default constructed)
  -c   seconds before a match is declared a draw (default 120)
  -q   print only results, not the game log
```

`-t RoundRobin` covers the whole pool in one process, which would replace the
per-pair subprocess fan-out in `match/match.py`. `-q` shrinks log output by orders of
magnitude. A 39 MB `-jar-with-dependencies` build and an adventure-editor jar are also
present. `forge-runtime/docs/` holds the full upstream wiki, including `AI.md` and
`Creating-a-custom-Card.md`.

## 5. Card vector corpus

Measured over all 34,625 unified vectors:

| Property | Value |
| --- | --- |
| Dimensions | 1,056 (32 metadata ‖ 1,024 text) |
| Metadata partition L2 norm | mean 2.030, range 1.000–3.712 |
| Text partition L2 norm | exactly 0.1000 for every card |
| Text share of vector norm | 4.8 % |
| Text share of expected squared distance | ~0.24 % |
| Cards with no rules text | still get a non-zero embedding (encoding of `""`) |

The 0.1 scale factor was chosen so text does not swamp the 32 gameplay features. With
BGE-M3's already unit-normalized output, the result is the opposite: the text block is
numerically negligible, and two cards with identical cost, colour, type, and stats sit
almost on top of each other regardless of what they do.

Pairwise Euclidean distance in the 1056-d space, from the materialized graphs:

| Threshold | Edges | Nodes reached | Mean degree |
| --- | --- | --- | --- |
| 0.50 | 10,964,681 | — | — |
| 0.75 | 15,855,596 | 34,213 of 34,625 | 927 |
| 0.80 | 16,546,177 | — | — |
| 0.85 | 17,138,202 | — | — |
| 0.90 | 17,638,958 | — | — |
| 0.95 | 18,044,296 | — | — |
| 1.00 | 18,362,734 | — | — |
| 1.05 | 20,492,596 | — | — |
| 1.10 | 22,462,607 | — | — |
| 1.15 | 23,917,798 | — | — |
| 1.20 | 25,049,419 | — | — |

Total unordered pairs of the unified vector set is 599,428,000, so even the loosest
stored graph connects 4.2 % of all possible pairs. The 0.75 graph leaves 412 cards
unreachable at that threshold.

Each graph is reproducible from the vectors on disk. Recomputing 300 sampled edges from
`edgelist_1.0.csv` against `vectors/*.mtgvec`, and 200 sampled edges from
`mtg_metadata_edgelist.csv` against `card/card_metadata/*.vec`, reproduced every
distance to within 3.1e-5 — float32 accumulation error, not a different data build. The
1056-d graphs use the `.mtgvec` set; the 32-d graph uses the metadata set.

## 6. Deck pool and simulation results

20 Modern decklists, pulled from Moxfield by popularity. `cards` totals include
sideboard because of the merge bug. The `.dck` files are named after each deck
(e.g. `Budget_Mono_Green_Infect.dck`); the Moxfield id below is preserved as the
key for the JSON copies in `deck_database/json/`.

| Moxfield id | Deck name | Cards written |
| --- | --- | --- |
| `3Tjs1zBFrE20eO9aKKoMWA` | Budget Mono Green Infect | 75 |
| `8aYzP0MI-Uqt8nr7I5E4AA` | gr aggro storm | 75 |
| `A0Gx-D89V0aHDJw3VlsXJA` | UB Frog nightmare | 75 |
| `b6yKionS-EmOUQchzblDMg` | Bant Knightfall | 75 |
| `BPBYXN-wlkSj811Oar8KhA` | [MSH] Modern Domain Zoo by Zulander | 75 |
| `C7v3x5D0_UeQJMk2MRV06A` | simic landfall | 75 |
| `cHmA7E4r0kSDuOp033RZmg` | Everyday I'm Shuffling | 75 |
| `D_12zvQhSUyi3MDloiCGEg` | Boros Phlage Boom | 75 |
| `esNSLGxBUEGkfJY3mRx3mA` | (RG) Budget Modern - "Need a... hand?" | 60 |
| `fNVWuTplbU6rxeJA-jkMWQ` | [Modern] Boros Burn | 75 |
| `GdHxmwi46kazPOnLusWqmQ` | 🚸[UB MILL]🚸[SIDEBOARD GUIDE]🚸 | 75 |
| `gs21D5OT_UyDuQ8cy_dXYg` | Bloody Nocturnals - Mono Black Vampires | 74 |
| `HXq6auC04UeaBf94LJFUjA` | Amulet Titan | 76 |
| `INCYDPOIIES0m-jYnWPNJQ` | mono red ruby raptor | 75 |
| `PcoxYFCv_E-AA5ZP7HyU_g` | Competitive Vampires (Modern 2022 Edition) | 75 |
| `sEiS5JfuikeyfkcIbmSSHA` | Lantern Control | 75 |
| `TdIRSnhSRUydkLaTnGlUzA` | [MOD] Turn 4 Budget Burn | 60 |
| `tfiAooRp-0q1J-DeZM9gGg` | [Modern] Dimir Murktide | 75 |
| `wcowlVZsC0C5gZq0KII3IA` | Budget Mono Blue Afinity | 75 |
| `ZOm6m8JPIEyuvLKnTM7MAQ` | SUPER Budget Modern White D&T | 75 |

159 of the 190 required pairs have been played, 100 games each, no duplicates, no
crashed logs. The run stopped partway: per-deck opponents faced ranges from 11 to 19.
So win rates below are computed on unequal match coverage — a deck that faced only 11
opponents is not comparable with one that faced 19.

Final standings reconstructed from the last `Match Result:` line of each log:

| Rank | Deck | Wins | Games | Win % |
| --- | --- | --- | --- | --- |
| 1 | Bloody Nocturnals - Mono Black Vampires | 1022 | 1200 | 85.2 |
| 2 | [MOD] Turn 4 Budget Burn | 1366 | 1800 | 75.9 |
| 3 | SUPER Budget Modern White D&T | 1422 | 1900 | 74.8 |
| 4 | Competitive Vampires (Modern 2022 Edition) | 1318 | 1900 | 69.4 |
| 5 | [MSH] Modern Domain Zoo by Zulander | 1196 | 1900 | 62.9 |
| 6 | [Modern] Dimir Murktide | 1107 | 1800 | 61.5 |
| 7 | [Modern] Boros Burn | 1071 | 1900 | 56.4 |
| 8 | Budget Mono Blue Afinity | 1029 | 1900 | 54.2 |
| 9 | (RG) Budget Modern - "Need a... hand?" | 617 | 1200 | 51.4 |
| 10 | Boros Phlage Boom | 967 | 1900 | 50.9 |
| 11 | Budget Mono Green Infect | 920 | 1900 | 48.4 |
| 12 | UB Frog nightmare | 504 | 1100 | 45.8 |
| 13 | simic landfall | 523 | 1200 | 43.6 |
| 14 | Amulet Titan | 653 | 1600 | 40.8 |
| 15 | Bant Knightfall | 716 | 1900 | 37.7 |
| 16 | gr aggro storm | 707 | 1900 | 37.2 |
| 17 | 🚸[UB MILL]🚸[SIDEBOARD GUIDE]🚸 | 335 | 1100 | 30.5 |
| 18 | mono red ruby raptor | 217 | 1200 | 18.1 |
| 19 | Everyday I'm Shuffling | 141 | 1200 | 11.8 |
| 20 | Lantern Control | 69 | 1300 | 5.3 |

This is the current fitness signal: ~15,900 games of ground truth over 20 decks. It is
the only empirical quality measurement in the repo, and the only thing a GA could
currently be scored against.

## 7. Environment

<a id="environment"></a>

| Dependency | Required by | Status on this host |
| --- | --- | --- |
| numpy 2.5.5 | all data scripts | present (system Python 3.14) |
| matplotlib 3.x | `match_analysis.py` | present (system) |
| requests | `deck/deck.py` | present (system) |
| Java 21 | `forge-runtime/` | present |
| `FlagEmbedding`, `torch` | `card.py`, `card2.py` | **missing** |
| `pandas`, `seaborn` | `match/match_analysis.py` | **missing** |
| `xvfb-run` | `match/match.py` | **missing** — Forge GUI needs a virtual display |

`env/` is unusable: it was created with `python3.13` (`pyvenv.cfg`,
`env/lib/python3.13/site-packages` contains numpy 2.5.1, pandas 3.0.3, seaborn 0.13.2,
matplotlib 3.11.0), but `/usr/bin/python3` is now 3.14, so `env/bin/python` resolves
its stdlib to `/usr/lib/python3.14` and finds no site-packages at all. Recreate the
venv and add `FlagEmbedding` plus `xvfb` to run the vectorizer and the simulator.

Hard-coded paths that do not resolve here:

| File | Line | Path | Fix |
| --- | --- | --- | --- |
| `match/match.py:8` | `forge_path="~/mtg-bot/forge-runtime/forge.sh"` | `~/mtg-bot` does not exist | pass the real path or derive from `__file__` |
| `match/match.py:50` | `../match_logs` | depends on cwd | derive from `__file__` |
| `match/match_analysis.py:12` | `~/mtg-bot/match_logs/` | does not exist | unused: line 16 opens the next path |
| `match/match_analysis.py:16` | `/home/chance/mtg-bot/match_logs/` | different machine | derive from `__file__` |
| `deck/deck.py:105` | `../deck_database/...` | depends on cwd | derive from `__file__` |
| `build_edgelist.py:101` | `./vectors/card_metadata` default | works, wrong metric for the stored files | — |

## 8. Open problems before a GA can run

1. **No genome.** Nothing maps a deck to a bit string, and nothing maps a bit string
   back to card names. Slugs are lossy and the slug → name map is not stored, so a
   decoded individual cannot be turned into a legal decklist yet.
2. **The graph measures similarity, not synergy.** Edges encode shared mana cost,
   colours, types, and stats. Nothing encodes "this enchantment enables these
   creatures". A deck maximizing edge density will be a homogeneous pile of duplicates,
   not a coherent strategy. Building a real card-interaction graph needs the Forge
   scripts in `card_database/` or the Oracle text, neither of which is used today.
3. **Text embeddings are inert.** `TEXT_EMBEDDING_SCALE = 0.1` against an
   already-normalized model output makes the 1024-d block worth ~0.24 % of any
   distance. Tune the scale, or distance each partition separately and combine.
4. **Decks are illegal 75-card maindecks.** The sideboard merge bug means Forge plays
   lists no player could register, which biases every recorded win rate.
5. **`match_analysis.py` averages opponents without weighting them.** Unequal
   coverage (11–19 opponents per deck) makes the win-rate table directly comparable
   only within equal-coverage groups.
6. **`edhrecRank` is a popularity leak.** Feature 31 is a normalized meta-popularity
   rank, so "good in Commander" is baked into the card representation. A GA that
   consumes graph distances inherits a prior toward already-popular cards.
7. **No requirements or versioning.** ~10 GB of derived artifacts, no git, no
   generation manifest, so it is impossible to tell which vector build produced which
   graph without recomputing distances as done in §5.

## 9. Shortest path to a working loop

1. Store the slug → printed-name map at vectorization time; fix the collisions in
   `docs/DATA_FORMATS.md` §9 by suffixing duplicates.
2. Fix the sideboard split in `deck/deck.py` and re-ingest the 20 pools so simulated
   decks are legal.
3. Make every path in the scripts derive from `__file__`, and commit a
   `requirements.txt`.
4. Re-run the missing 31 pairs, or switch `match/match.py` to a single
   `forge sim -D <dir> -t RoundRobin -n 100 -q` invocation, to get complete coverage.
5. Write the deck-level consumer of the graph: legal-colour filtering, mana-base
   constraint, then a diversity term so the graph is used to *spread* the deck rather
   than collapse it.
6. Only then define the genome and wrap `match/match.py` as the fitness function.
