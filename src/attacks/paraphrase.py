"""Sentence-level attack: paraphrase texts with an instruction-tuned LLM (batched).

Paraphrases human AND machine texts of the chosen splits, so a classifier trained on
attacked data cannot learn "paraphrased => machine".

Output: data/attacked/<gen_tag>/paraphrase_<dataset>.jsonl  {uid, text, paraphraser}
Usage:  python -m src.attacks.paraphrase --gen_model Qwen/Qwen2.5-0.5B-Instruct \
            --paraphraser Qwen/Qwen2.5-1.5B-Instruct --splits test dev
"""

import argparse
import json
import random

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.attacks.pool import base_rows
from src.generation.generate import build_inputs, clean_generation
from src.utils import CONFIG, DATA, get_device, read_jsonl, repair_jsonl_tail, set_seed

PROMPTS = {
    "vi": (
        "Hãy viết lại đoạn văn sau bằng cách diễn đạt khác nhưng giữ nguyên ý nghĩa và độ dài. "
        "Chỉ trả về đoạn văn đã viết lại.\n\nĐoạn văn: {text}"
    ),
    "en": (
        "Paraphrase the following text using different wording while keeping its meaning and length. "
        "Return only the paraphrased text.\n\nText: {text}"
    ),
}


def _train_selected(uid: str, train_frac: float) -> bool:
    """Deterministic per-uid train sampling: independent of dataset order, row order, and CJK filtering."""
    if train_frac <= 0.0:
        return False
    if train_frac >= 1.0:
        return True
    return random.Random(f"paraphrase_train_v2|{uid}").random() < train_frac


def select_rows(base, splits, train_frac, done):
    """Select dev/test rows plus ~train_frac of train rows without re-sampling legacy completed groups.

    Older runs sampled train rows with one sequential RNG across all datasets. If a (generator, watermark)
    group already finished under that legacy RNG (all dev/test done and ~train_frac of train done with UIDs
    outside the per-uid selection), keep its existing train rows so reruns don't paraphrase another 30%.
    """
    by_group = {}
    for r in base:
        by_group.setdefault((r["generator"], r["watermark"]), []).append(r)

    selected = []
    for grp_rows in by_group.values():
        devtest = [r for r in grp_rows if r["split"] in splits]
        train_all = [r for r in grp_rows if r["split"] == "train"]
        devtest_done = all(r["uid"] in done for r in devtest)
        train_done = [r for r in train_all if r["uid"] in done]
        legacy_done = (
            train_frac > 0.0
            and devtest_done
            and bool(train_done)
            and len(train_done) >= 0.6 * train_frac * len(train_all)
            and any(not _train_selected(r["uid"], train_frac) for r in train_done)
        )
        selected.extend(devtest)
        if legacy_done:
            selected.extend(train_done)
        else:
            selected.extend(
                r for r in train_all if _train_selected(r["uid"], train_frac)
            )
    return selected


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--paraphraser", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument(
        "--datasets", nargs="+", default=["vi_short", "vi_long", "en_short", "en_long"]
    )
    ap.add_argument("--splits", nargs="+", default=["test", "dev"])
    ap.add_argument(
        "--train_frac",
        type=float,
        default=0.3,
        help="fraction of train rows to also paraphrase",
    )
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument(
        "--no_reuse",
        action="store_true",
        help="paraphrase human texts again for this generator",
    )
    args = ap.parse_args()

    gen_tag = args.gen_model.split("/")[-1]
    sampling = dict(do_sample=True, temperature=0.7, top_p=0.9, repetition_penalty=1.05)

    # Resolve work and human reuse before loading the paraphraser model (skips GPU load if all done).
    work = []
    for ds in args.datasets:
        path = DATA / "attacked" / gen_tag / f"paraphrase_{ds}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        repair_jsonl_tail(path)
        done = {r["uid"] for r in read_jsonl(path)} if path.exists() else set()
        rows = select_rows(base_rows(gen_tag, ds), args.splits, args.train_frac, done)
        # human texts are the same for every generator: reuse another generator's paraphrase of them
        # (same paraphraser) instead of paraphrasing them again (--no_reuse to disable)
        if not args.no_reuse:
            need = {
                r["uid"]: r
                for r in rows
                if r["generator"] == "human" and r["uid"] not in done
            }
            reused = []
            for other in sorted((DATA / "attacked").glob(f"*/paraphrase_{ds}.jsonl")):
                if other == path or not need:
                    continue
                for p in read_jsonl(other):
                    if p["uid"] in need and p.get("paraphraser") == args.paraphraser:
                        reused.append(p)
                        del need[p["uid"]]
            if reused:
                with open(path, "a", encoding="utf-8") as f:
                    f.writelines(
                        json.dumps(p, ensure_ascii=False) + "\n" for p in reused
                    )
                done |= {p["uid"] for p in reused}
                print(
                    f"{ds}: reused {len(reused)} human paraphrases from other generators",
                    flush=True,
                )
        todo = sorted(
            [r for r in rows if r["uid"] not in done], key=lambda r: len(r["text"])
        )
        work.append((ds, path, todo))

    if not any(todo for _, _, todo in work):
        for ds, path, _ in work:
            print(f"{ds}: paraphrased 0 texts -> {path}")
        return

    tok = AutoTokenizer.from_pretrained(args.paraphraser, padding_side="left")
    model = (
        AutoModelForCausalLM.from_pretrained(args.paraphraser, dtype=torch.bfloat16)
        .to(get_device())
        .eval()
    )

    for ds, path, rows in work:
        if not rows:
            print(f"{ds}: paraphrased 0 texts -> {path}")
            continue
        with open(path, "a", encoding="utf-8") as f:
            for b, start in enumerate(
                tqdm(range(0, len(rows), args.batch_size), desc=f"paraphrase {ds}")
            ):
                batch = rows[start : start + args.batch_size]
                set_seed(1000 + b)
                enc = build_inputs(
                    tok, [PROMPTS[r["lang"]].format(text=r["text"]) for r in batch]
                ).to(model.device)
                max_new = min(
                    int(CONFIG["max_new_tokens"]["long"] * 1.25),
                    int(enc["input_ids"].shape[1] * 1.2) + 32,
                )
                out = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    pad_token_id=tok.pad_token_id,
                    **sampling,
                )
                for r, toks in zip(batch, out[:, enc["input_ids"].shape[1] :]):
                    text = clean_generation(
                        tok.decode(toks, skip_special_tokens=True), CONFIG["max_words"]
                    )
                    f.write(
                        json.dumps(
                            dict(uid=r["uid"], text=text, paraphraser=args.paraphraser),
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                f.flush()
        print(f"{ds}: paraphrased {len(rows)} texts -> {path}")


if __name__ == "__main__":
    main()
