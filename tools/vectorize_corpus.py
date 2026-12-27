#!/usr/bin/env python3
"""Vectorize a ``gen_vector_corpus.py`` subset with the archived card2.py pipeline.

The archived ``card2.py`` (data workspace ``_archive/pipeline/``) loads BGE-M3
with ``use_fp16=True`` for CUDA. This driver loads the same source with fp16
disabled so it runs on CPU (or GPU when one is visible), emitting the identical
layout: 32 metadata dims ‖ 0.1 × 1024 BGE-M3 dense dims, 4,224 bytes per card.

Two modes:

    # fidelity: regenerate already-vectorized cards, compare bytes
    python3 tools/vectorize_corpus.py --fidelity --count 20 \
        --card2 ../mtg-bot/_archive/pipeline/card2.py \
        --engine engine --snapshots engine/mtg-sets/src/test/resources/snapshots/cards \
        --vectors vectors

    # run: vectorize a subset JSON into a staging directory
    python3 tools/vectorize_corpus.py --subset /tmp/vector_corpus_subset.json \
        --out-dir /tmp/vecout --batch-size 16 \
        --card2 ../mtg-bot/_archive/pipeline/card2.py

The run mode never touches the live corpus; install the staged files by hand
after checking them.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import types

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_vector_corpus as gvc  # noqa: E402

META_BYTES = 32 * 4  # float32 metadata block


def load_card2(path: str) -> types.ModuleType:
    """Import card2.py with fp16 disabled (CPU-safe), keeping everything else."""
    with open(path, encoding="utf-8") as fp:
        src = fp.read()
    src = src.replace("use_fp16=True", "use_fp16=False")
    mod = types.ModuleType("card2_patched")
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 1.0 if denom == 0 else float(np.dot(a, b) / denom)


def fidelity_mode(args) -> int:
    index = gvc.build_snapshot_index(args.snapshots)
    existing_stems = {p[: -len(".mtgvec")] for p in os.listdir(args.vectors)
                      if p.endswith(".mtgvec")}
    # Candidate names: snapshot-resolvable cards that already have a vector.
    candidates = sorted(
        name for name in index
        if gvc.stem_of(name) in existing_stems and " // " not in name
    )
    random.seed(args.seed)
    sample = random.sample(candidates, min(args.count, len(candidates)))

    report: dict = {"by_source": {}, "unresolved": [], "kt_names": []}
    for key in ("snapshot_top", "snapshot_cardFaces", "snapshot_backFace",
                "snapshot_flipSide", "snapshot_meldResult", "snapshot_meldParts",
                "kt_definition", "unresolved"):
        report["by_source"][key] = 0
    corpus = {}
    for name in sample:
        faces = gvc.faces_for_name(name, index, args.engine, report)
        if faces:
            corpus[name] = faces

    card2 = load_card2(args.card2)
    out_dir = args.out_dir or "/tmp/vectorize_fidelity"
    card2.batch_vectorize_all(corpus, batch_size=args.batch_size, output_dir=out_dir)

    # Dim 31 is the EDHREC-rank feature: the engine carries no rank data, so
    # regenerated cards legitimately report 0.0 where a ranked corpus card has
    # a real rank. Compare dims 0-30 byte-exact; rank differences are noted.
    meta_bad, text_worst, checked, rank_diff = [], 1.0, 0, 0
    for name in corpus:
        stem = gvc.stem_of(name)
        old_path = os.path.join(args.vectors, stem + ".mtgvec")
        new_path = os.path.join(out_dir, stem + ".mtgvec")
        if not (os.path.exists(old_path) and os.path.exists(new_path)):
            continue
        old = np.frombuffer(open(old_path, "rb").read(), dtype=np.float32)
        new = np.frombuffer(open(new_path, "rb").read(), dtype=np.float32)
        checked += 1
        if old[31] != new[31]:
            rank_diff += 1
        if old[:31].tobytes() != new[:31].tobytes():
            diff = np.nonzero(old[:31] != new[:31])[0].tolist()
            meta_bad.append((name, diff,
                             old[:31][diff].tolist(), new[:31][diff].tolist()))
        cos = cosine(old[32:], new[32:])
        text_worst = min(text_worst, cos)

    print(f"checked: {checked}  metadata mismatches (dims 0-30): {len(meta_bad)}  "
          f"rank-only diffs: {rank_diff}  worst text cosine: {text_worst:.6f}")
    for name, diff, oldv, newv in meta_bad[:10]:
        print(f"  META MISMATCH {name}: dims {diff} old={oldv} new={newv}")
    # The original corpus ran BGE-M3 in fp16 on GPU; a CPU fp32 regeneration of
    # the same text lands ~0.97 cosine against it. Anything below that points
    # at a text-pipeline difference, not precision.
    ok = not meta_bad and text_worst >= args.threshold
    print("FIDELITY", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def run_mode(args) -> int:
    with open(args.subset, encoding="utf-8") as fp:
        subset = json.load(fp)
    print(f"vectorizing {len(subset)} cards (batch {args.batch_size}) "
          f"-> {args.out_dir}")
    card2 = load_card2(args.card2)
    card2.batch_vectorize_all(subset, batch_size=args.batch_size,
                              output_dir=args.out_dir)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--card2", required=True, help="path to the archived card2.py")
    ap.add_argument("--engine", default="engine")
    ap.add_argument("--snapshots",
                    default="engine/mtg-sets/src/test/resources/snapshots/cards")
    ap.add_argument("--vectors", default="vectors", help="live vector dir (fidelity compare)")
    ap.add_argument("--fidelity", action="store_true", help="compare against existing vectors")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=0.95)
    ap.add_argument("--subset", help="subset JSON to vectorize (run mode)")
    ap.add_argument("--out-dir", default="/tmp/vectorize_fidelity")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args(argv)
    if args.fidelity:
        return fidelity_mode(args)
    if not args.subset:
        ap.error("run mode needs --subset")
    return run_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())