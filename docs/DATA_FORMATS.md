# Data Formats and Schemas

> The scripts that *produce* these formats (card.py, card2.py,
> build_edgelist.py, deck.py, the match scripts) are archived in
> `mtg-bot/_archive/pipeline/`. This repo keeps the consumers and the schemas.

All binary vectors are raw, headerless little-endian float32 arrays. File size is the
only length record. Read them with `np.frombuffer(open(path,'rb').read(), dtype=np.float32)`.

Every card is keyed by a **snake_case slug** derived from its printed name:

```python
re.sub(r'[^a-z0-9]+', '_', name.lower()).strip('_')
```

`"Fire // Ice"` → `fire_ice`, `"Batterskull"` → `batterskull`.

---

## 1. Unified card vector — `vectors/<slug>.mtgvec`

- **Shape:** 1,056 float32 = 32 metadata dims ‖ 1,024 text dims.
- **Size:** 4,224 bytes. **Count:** 34,625.
- **Producer:** `card2.py:batch_vectorize_all()`.

Layout = the 32-d metadata block (`§2`) concatenated with the scaled text block (`§3`).

Measured partition norms over the corpus:

| Partition | Mean L2 norm | Range | Share of total vector norm |
| --- | --- | --- | --- |
| Metadata (dims 0–31) | 2.030 | 1.000 – 3.712 | 95.2 % |
| Text (dims 32–1055) | 0.1000 | exactly 0.1000 | 4.8 % |

The text block carries a constant 0.1 L2 norm because BGE-M3 emits L2-normalized
vectors and `TEXT_EMBEDDING_SCALE = 0.1` is applied afterwards. Consequence: distance
between two cards is ~99.75 % determined by the 32 metadata features. The text block
currently adds almost no separation.

## 2. Metadata vector — `vectors/card_metadata/<slug>.vec`, `card/card_metadata/<slug>.vec`

- **Shape:** 32 float32, 128 bytes. **Count:** 34,625 files in each directory.
  A 400-file sample compared byte-for-byte across the two directories matched exactly,
  so treat them as duplicates. `card/card_metadata/` also holds one stray hidden `.vec`
  file, which is why globbing that directory yields 34,626 rows instead of 34,625.
- **Producer:** `card2.py:build_base_gameplay_features()`.

Multi-face cards (split, MDFC, adventure, modal double backs) are aggregated per face:
numeric groups take `min` of the front face plus `max` across all faces, categorical
groups take the union (logical OR) across all faces.

| Index | Feature | Scaling | Observed non-zero share |
| --- | --- | --- | --- |
| 0 | Mana value, primary face | `min(v/16, 1)` | 94.4 % |
| 1 | Mana value, max across faces | `min(v/16, 1)` | 94.4 % |
| 2 | Power, primary face | `min(p/15, 1)` | 52.5 % |
| 3 | Power, max across faces | `min(p/15, 1)` | 52.7 % |
| 4 | Toughness, primary face | `min(t/15, 1)` | 54.2 % |
| 5 | Toughness, max across faces | `min(t/15, 1)` | 54.5 % |
| 6 | Loyalty, max across faces | `min(l/10, 1)` | 1.0 % |
| 7–11 | Color identity `W U B R G` | binary | ~22 % each |
| 12–16 | Colors `W U B R G` | binary | ~20.7 % each |
| 17 | Multicolored flag | binary | 14.1 % |
| 18 | Colorless flag | binary | 13.8 % |
| 19 | Type: Creature | binary | 55.1 % |
| 20 | Type: Instant | binary | 11.3 % |
| 21 | Type: Sorcery | binary | 10.9 % |
| 22 | Type: Enchantment | binary | 11.2 % |
| 23 | Type: Artifact | binary | 11.3 % |
| 24 | Type: Planeswalker | binary | 1.0 % |
| 25 | Type: Land | binary | 3.7 % |
| 26 | Type: Battle | binary | 0.1 % |
| 27 | Type: Tribal | binary | 0.0 % |
| 28 | Type: Legendary | binary | 13.3 % |
| 29 | Type: Snow | binary | 0.3 % |
| 30 | Type: Basic | binary | 0.1 % |
| 31 | edhrec rank (best across faces) | `max(0, (30000 − rank)/30000)` | 86.8 % |

Notes:

- Dynamic stats (`*`, `X`, `1+*`) parse to the literal constant part: `1+*` → `1.0`,
  `*` → `0.0` (`parse_stat`).
- All 32 features are non-negative and bounded in `[0, 1]`.
- Docstrings in `card.py` and `card2.py` say "30 base gameplay features". The actual
  width is 32.

## 3. Rules-text embedding — `vectors/card_text_embeddings/<slug>.vec`

- **Shape:** 1,024 float32, 4,096 bytes. **Count:** 34,625.
- **Producer:** `BAAI/bge-m3` via `FlagEmbedding.BGEM3FlagModel(use_fp16=True)`,
  `max_length=128`, batched.
- Values already multiplied by 0.1.

Input text is built by `clean_rules_text()`:

1. Strip every `(...)` reminder-text span.
2. Replace the card's name and each face name with the literal token `THIS`.
3. Join multiple faces with `". "`, collapse whitespace.

Flavor text needs no step because MTGJSON `AtomicCards` omits it. Cards with no rules
text are encoded from the empty string, which still yields a unit-norm vector — so
every card has a non-zero text block and cards lacking text share one identical
embedding direction.

## 4. Graph edge list — `edgelist_<threshold>.csv`, `mtg_metadata_edgelist.csv`

> **Status: archived, unused.** The July-2026 materialised edge lists (~10 GB)
> live in `mtg-bot/_archive/edgelists/` and no current tool reads them — the GA
> computes neighbours directly from `vectors/*.mtgvec` (see `deck_ga.py`
> `CardGraph`). The format below remains valid for regenerating a graph with
> `build_edgelist.py` (write into `edgelists/`, e.g. `--output edgelists/edgelist_0.9.csv`).

Plain CSV, no quoting, one edge per line:

```
source,target,distance
ice_cream_kitty,dread_tiller,0.3923569917678833
```

`source` and `target` are snake_case slugs, **not** printed card names. `distance` is
the full float64 rendering of a float32 computation. Rows are emitted in the upper
triangle of the distance matrix only (no self-loops, no duplicate reversed pairs),
ordered by matrix index, not by distance.

**Provenance, verified by recomputing sampled edges:**

| File family | Vector space | Metric | Threshold |
| --- | --- | --- | --- |
| `mtg_metadata_edgelist.csv` | 32-d `*.vec` (`card/card_metadata/` and `vectors/card_metadata/` are identical) | Euclidean | ≤ 0.50 |
| `edgelist_0.75.csv` … `edgelist_1.2.csv` | `vectors/*.mtgvec` (1056-d) | Euclidean | ≤ filename value, 0.05 steps |

Reproduce with:

```bash
python3 build_edgelist.py --dir ./vectors/card_metadata --metric euclidean --threshold 0.5 --output mtg_metadata_edgelist.csv
python3 build_edgelist.py --dir ./vectors --metric euclidean --threshold 1.0 --output edgelist_1.0.csv
```

The script's own defaults (`--metric cosine --threshold 0.4`) match none of the stored
files. `--metric cosine` is only meaningful on the 1056-d set; on the 32-d metadata
vectors cosine distance caps at 1.0 because all features are non-negative.

**Semantics:** an edge means *two cards occupy the same point in cost/colour/type/stat
space*. It is an attribute-similarity graph, not a synergy or interaction graph. It
contains no signal about whether two cards combo, enable, or amplify each other.

## 5. JSON deck — `deck_database/json/<moxfieldPublicId>.json`

```json
{
  "name": "Budget Mono Green Infect ",
  "moxfield_id": "3Tjs1zBFrE20eO9aKKoMWA",
  "cards":     [ { "name": "Rancor", "quantity": 4 }, ... ],
  "sideboard": []
}
```

`sideboard` is always the empty list: `deck.py` assigns `deck_formatted["sideboard"] = []`
and then appends the sideboard rows into `cards` instead. So `cards` holds 60 maindeck
plus 15 sideboard entries, and no mainboard/sideboard boundary survives. **Count:** 20.

## 6. Forge deck file — `deck_database/dck/<moxfieldPublicId>.dck`

```
[metadata]
Name=Budget Mono Green Infect
[Main]
4 Rancor
16 Forest
```

Generated by `deck.py:json_to_forge_string()`. Because of the bug above, `[Main]`
carries 75 cards and no `[Sideboard]` block is ever written, except for two decks with
no sideboard on Moxfield (60 cards). Forge therefore plays each list as an oversized
single-zone deck.

A stray `deck_database/dck/match_log.txt` also exists. Twenty `.dck` files are
installed in `~/.forge/decks/constructed/`, which is the directory `match/match.py`
reads.

## 7. Forge match log — `match_logs/<deck1>_vs_<deck2>.dck.txt`

Raw stdout of one `forge sim` run: startup banner, per-game phase/turn trace, and
score lines. One line per game:

```
Match Result: Ai(1)-Budget Mono Green Infect: 35 Ai(2)-[MSH] Modern Domain Zoo by Zulander: 65
```

The score is cumulative, so the **last** line of a file is the final result of the
100-game set. Parse with:

```python
re.compile(r"Match Result: Ai\(1\)-(.*?): (\d+) Ai\(2\)-(.*?): (\d+)")
```

The filename is built from `<deck1>_vs_<deck2>` where both are `.dck` filenames that
already end in `.dck`, so names read as `...dck.dck_vs_...dck.txt`. Deck names inside
the log are the `[metadata] Name=` values from the deck files, which is the only link
between a log and a Moxfield id.

## 8. Forge card script — `card_database/<slug>.txt`

12,678 Forge scripting files (`Name:`, `ManaCost:`, `Types:`, `PT:`, `SVar:`, `S:` …).
12,677 of them match card files inside `forge-runtime/res/cardsfolder/cardsfolder.zip`;
two are odd (`bespoke`, `_bo.txt`).

These are a reference copy of the engine's own card definitions. **No script reads
them.** They use a different slug scheme that preserves dashes
(`a-alrund_god_of_the_cosmos_hakka_whispering_raven.txt`), so they do not join to the
vector corpus by filename.

## 9. Name-slug collisions

`card_name_to_snake_case` is lossy. 34,633 MTGJSON entries collapse to 34,626 distinct
slugs:

| Slug | Colliding printed names |
| --- | --- |
| `clear_the_mind` | "Clear the Mind", "Clear, the Mind" |
| `gather_the_townsfolk` | "Gather the Townsfolk", "Gather, the Townsfolk" |
| `glimpse_the_unthinkable` | "Glimpse the Unthinkable", "Glimpse, the Unthinkable" |
| `lava_axe` | "Lava Axe", "Lava, Axe" |
| `rampant_growth` | "Rampant Growth", "Rampant, Growth" |
| `ransack_the_lab` | "Ransack the Lab", "Ransack, the Lab" |
| `` (empty) | `""`, `"_____"` |

The last card written wins, so seven cards are silently overwritten and one lands in an
empty filename. Nothing on disk maps slug → printed name, so a decoded genome cannot be
turned back into a legal card name.
