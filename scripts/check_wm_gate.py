"""Watermark sanity gate: are watermarked texts detected by their own detector?

Why: MarkLLM draws KGW/EWD/SWEET greenlists and Unbiased permutations from a CUDA generator, and CUDA random
numbers for vocabulary-sized tensors differ between GPU models (A100 vs L4). Text watermarked on one GPU type and
scored on another looks unwatermarked, and nothing errors: the watermark AUROCs just collapse to ~0.5.
This gate catches that (and any other generation/detection mismatch) before evaluate.py turns it into results.

Check, per generator x dataset x algorithm (x defense for KGW/EWD/SWEET): AUROC of clean (unattacked) texts
watermarked with A vs clean plain machine texts, both scored by wm_A. GPU mismatches scored 0.43-0.51, and a
mismatch hits every algorithm of a dataset at once (Unbiased permutations come from the same CUDA generator).
Default threshold: 0.65.

Unbiased on the short datasets is reported but not gated (WEAK, no failure): it is distribution-preserving, so its
evidence grows slowly with length and entropy. Healthy values fall with generator size, e.g. vi_short 0.94 (0.5B),
0.91 (1.5B), 0.63 (7B; 0.68 with stock MarkLLM detection, so not a fast_watermark.py bug) and en_short 0.74 (7B).
A GPU mismatch still shows in KGW/EWD/SWEET on that dataset, and an Unbiased key problem in vi_long/en_long
(healthy 0.98-1.00), which stay gated.

Usage:
  python scripts/check_wm_gate.py --gen_model Qwen/Qwen2.5-3B-Instruct
  python scripts/check_wm_gate.py --all                 # every generator with a score folder
Exit code 1 if any check fails or a score file is missing.
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = Path(os.environ.get("LM25_OUTPUTS", ROOT / "outputs"))  # same rule as src/utils.py

DATASETS = ["vi_short", "vi_long", "en_short", "en_long"]
ALGOS = ["KGW", "EWD", "SWEET", "Unbiased"]
DEFENSES = {"none": ALGOS, "normguard": ["KGW", "EWD", "SWEET"]}  # Unbiased is not scored under defenses
UNGATED_ALGOS = {"Unbiased"}  # on *_short datasets only: weak by design there, see the docstring


def auroc(pos, neg):
    """Mann-Whitney AUROC with average ranks for ties."""
    vals = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(vals):
        j = i
        while j + 1 < len(vals) and vals[j + 1][0] == vals[i][0]:
            j += 1
        avg = (i + j) / 2 + 1
        rank_sum += avg * sum(lbl for _, lbl in vals[i : j + 1])
        i = j + 1
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def load(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # half-written last line of an interrupted run
                    continue
                out[r["uid"]] = r["score"]
    return out


def check(gen_tag, min_auroc, min_n):
    folder = OUTPUTS / "scores" / gen_tag
    failures = 0
    print(f"\n== {gen_tag}")
    print(f"  {'dataset':9s} {'algo':9s} {'defense':10s} {'n_wm':>5s} {'n_plain':>7s} {'AUROC':>6s} "
          f"{'med wm':>7s} {'med plain':>9s}")
    for ds in DATASETS:
        for defense, algos in DEFENSES.items():
            for algo in algos:
                path = folder / f"{ds}__wm_{algo}__{defense}.jsonl"
                if not path.exists():
                    print(f"  {ds:9s} {algo:9s} {defense:10s} MISSING {path.name}")
                    failures += 1
                    continue
                pos, neg = [], []
                for uid, s in load(path).items():
                    _id, gen, wm, attack = uid.rsplit("|", 3)
                    if attack != "none" or gen == "human":
                        continue
                    if wm == algo:
                        pos.append(s)
                    elif wm == "none":
                        neg.append(s)
                if len(pos) < min_n or len(neg) < min_n:
                    print(f"  {ds:9s} {algo:9s} {defense:10s} {len(pos):5d} {len(neg):7d}   too few rows")
                    failures += 1
                    continue
                a = auroc(pos, neg)
                ok = a >= min_auroc
                gated = not (algo in UNGATED_ALGOS and ds.endswith("_short"))
                failures += gated and not ok
                verdict = "ok" if ok else ("<-- FAIL" if gated else "WEAK (not gated)")
                print(f"  {ds:9s} {algo:9s} {defense:10s} {len(pos):5d} {len(neg):7d} {a:6.2f} "
                      f"{statistics.median(pos):7.2f} {statistics.median(neg):9.2f}  {verdict}")
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", help="e.g. Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--all", action="store_true", help="check every generator with a score folder")
    ap.add_argument("--min_auroc", type=float, default=0.65)
    ap.add_argument("--min_n", type=int, default=20)
    args = ap.parse_args()
    if args.all:
        tags = sorted(p.name for p in (OUTPUTS / "scores").iterdir()
                      if p.is_dir() and not p.name.startswith("ood_"))
    elif args.gen_model:
        tags = [args.gen_model.split("/")[-1]]
    else:
        ap.error("give --gen_model or --all")

    failures = sum(check(t, args.min_auroc, args.min_n) for t in tags)
    if failures:
        print(f"\nWATERMARK GATE FAILED: {failures} check(s). An AUROC near 0.5 means the texts were generated and "
              "scored with different greenlists, usually on different GPU types (A100 vs L4). "
              "See scripts/fix_gpu_mismatch.py.")
        sys.exit(1)
    print("\nWATERMARK GATE OK")


if __name__ == "__main__":
    main()
