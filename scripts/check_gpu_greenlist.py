"""Are KGW greenlists the same on this GPU as on the GPU that produced the cached scores?

CUDA's RNG output for large tensors can depend on the GPU model (SM count), and KGW's greenlist is a
torch.randperm over the whole vocabulary on CUDA. If the greenlists differ, text watermarked on one GPU
type looks unwatermarked when detected on another, without any error.

This rescores a sample of cached KGW scores (made on the A100) on the current GPU and compares them.
KGW z-scores are computed from token counts, so on the same greenlists they should match exactly.

Usage (Colab, after the environment cell):
  python scripts/check_gpu_greenlist.py --gen_model Qwen/Qwen2.5-7B-Instruct
  LM25_FAST_WM=0 python scripts/check_gpu_greenlist.py ...   # same check with stock MarkLLM detection
"""

import argparse
import hashlib
import random
import statistics

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.detectors.common import load_scores
from src.utils import DATA, get_device, load_watermark, read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--datasets", nargs="+", default=["en_long", "vi_long"])
    ap.add_argument("--n", type=int, default=15, help="rows per (dataset, watermark kind)")
    ap.add_argument("--tol", type=float, default=1e-4)
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]

    print("GPU:", torch.cuda.get_device_name(0), "| torch", torch.__version__, "| CUDA", torch.version.cuda)

    tok = AutoTokenizer.from_pretrained(args.gen_model)
    model = (
        AutoModelForCausalLM.from_pretrained(args.gen_model, dtype=torch.bfloat16)
        .to(get_device())
        .eval()
    )
    wm = load_watermark("KGW", model, tok)

    # Fingerprint of one greenlist permutation: compare this line between GPU types if you ever have both.
    rng = torch.Generator(device=get_device()).manual_seed(12345)
    perm = torch.randperm(model.config.vocab_size, device=get_device(), generator=rng)
    print("randperm fingerprint (seed 12345):", hashlib.sha1(perm.cpu().numpy().tobytes()).hexdigest()[:16])

    rnd = random.Random(0)
    results = {"KGW": [], "none": []}
    for ds in args.datasets:
        cached = load_scores(gen_tag, ds, "wm_KGW", "none")
        if not cached:
            print(f"{ds}: no cached wm_KGW scores, skipped")
            continue
        rows = [
            r
            for r in read_jsonl(DATA / "attacked" / gen_tag / f"{ds}.jsonl")
            if r["uid"] in cached and r.get("attack", "none") == "none" and r["generator"] != "human"
        ]
        for kind in ("KGW", "none"):
            pool = [r for r in rows if r["watermark"] == kind]
            for r in rnd.sample(pool, min(args.n, len(pool))):
                try:
                    new = float(wm.detect_watermark(r["text"])["score"])
                except Exception:
                    new = 0.0
                results[kind].append((ds, r["uid"], cached[r["uid"]], new))

    print()
    ok = True
    for kind, res in results.items():
        if not res:
            continue
        diffs = [abs(c - n) for _, _, c, n in res]
        n_match = sum(d <= args.tol for d in diffs)
        print(
            f"{'watermarked (KGW)' if kind == 'KGW' else 'plain (no watermark)':22s} "
            f"n={len(res):3d}  match={n_match:3d}  "
            f"cached z median={statistics.median(c for _, _, c, _ in res):7.2f}  "
            f"this GPU z median={statistics.median(n for _, _, _, n in res):7.2f}  "
            f"max |diff|={max(diffs):.2e}"
        )
        ok &= n_match == len(res)
        for ds, uid, c, n in res[:3]:
            print(f"    {ds:8s} {uid[:40]:40s} cached={c:8.3f}  now={n:8.3f}")

    print()
    if ok:
        print("SAME: this GPU reproduces the cached KGW scores. Switching GPU type is safe for KGW/EWD/SWEET.")
    else:
        print(
            "DIFFERENT: this GPU does not reproduce the cached scores. If the watermarked medians are far apart "
            "(cached high, now near 0), the greenlists depend on the GPU type: generate and detect each "
            "generator on the same GPU type, or rescore its wm_* files on the GPU it was generated on."
        )


if __name__ == "__main__":
    main()
