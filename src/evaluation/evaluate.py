"""Evaluate every cached score file and write one long results table.

Tasks
  watermark (wm_<ALGO>): positives = texts watermarked with ALGO, negatives = human + plain machine texts.
                         Fixed MarkLLM thresholds (z > 4; Unbiased p < 5e-4), as in Uchendu (2026).
  automatic (others)   : positives = machine texts, negatives = human texts.
                         Threshold = Youden-optimal on the clean dev split of the same dataset.
Scenarios
  adv : only positives are attacked (adversary hides machine text), negatives stay clean   [paper setting]
  all : positives and negatives are attacked alike (e.g. humans who type without diacritics)

Output: outputs/tables/results_<gen_tag>.csv  (+ results_ood.csv)
Usage:  python -m src.evaluation.evaluate --gen_model Qwen/Qwen2.5-0.5B-Instruct
"""

import argparse
import math

import numpy as np
import pandas as pd

from src.detectors.common import load_scores
from src.evaluation.metrics import binary_report, fpr_threshold, youden_threshold
from src.utils import DATA, OUTPUTS, ood_tag, read_jsonl

WM_THRESHOLDS = {"KGW": 4.0, "EWD": 4.0, "SWEET": 4.0, "Unbiased": -math.log(5e-4)}
DATASETS = ["vi_short", "vi_long", "en_short", "en_long"]


def score_files(gen_tag):
    folder = OUTPUTS / "scores" / gen_tag
    for p in sorted(folder.glob("*.jsonl")) if folder.exists() else []:
        ds, det, defense = p.stem.split("__")
        yield ds, det, defense


def evaluate_watermark(meta, scores, algo):
    df = meta[(meta.split == "test") & meta.uid.isin(scores)].copy()
    df["s"] = df.uid.map(scores)
    thr = WM_THRESHOLDS[algo]
    neg_clean = df[(df.watermark == "none") & (df.attack == "none")]
    out = []
    for attack in sorted(df.attack.unique()):
        pos = df[(df.watermark == algo) & (df.attack == attack)]
        neg_att = df[(df.watermark == "none") & (df.attack == attack)]
        for scen, neg in (("adv", neg_clean), ("all", neg_att)):
            if len(pos) == 0 or len(neg) == 0 or (scen == "all" and attack == "none"):
                continue
            y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
            out.append(
                dict(
                    task="watermark",
                    subset=algo,
                    attack=attack,
                    scenario=scen,
                    **binary_report(y, np.r_[pos.s, neg.s], thr),
                )
            )
    return out


def evaluate_automatic(meta, scores, thr_mode="fpr5"):
    df = meta[meta.uid.isin(scores)].copy()
    df["s"] = df.uid.map(scores)
    dev, test = df[df.split == "dev"], df[df.split == "test"]
    out = []
    for subset, keep in (
        ("all_machine", lambda d: d),
        ("plain", lambda d: d[d.watermark == "none"]),
    ):
        dclean = dev[dev.attack == "none"]
        dclean = pd.concat(
            [dclean[dclean.label == "human"], keep(dclean[dclean.label == "machine"])]
        )
        if dclean.label.nunique() < 2:
            continue
        y_dev = (dclean.label == "machine").astype(int)
        thr = (
            fpr_threshold(y_dev, dclean.s, 0.05)
            if thr_mode == "fpr5"
            else youden_threshold(y_dev, dclean.s)
        )
        neg_clean = test[(test.label == "human") & (test.attack == "none")]
        for attack in sorted(test.attack.unique()):
            pos = keep(test[(test.label == "machine") & (test.attack == attack)])
            neg_att = test[(test.label == "human") & (test.attack == attack)]
            for scen, neg in (("adv", neg_clean), ("all", neg_att)):
                if (
                    len(pos) == 0
                    or len(neg) == 0
                    or (scen == "all" and attack == "none")
                ):
                    continue
                y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
                out.append(
                    dict(
                        task="automatic",
                        subset=subset,
                        attack=attack,
                        scenario=scen,
                        **binary_report(y, np.r_[pos.s, neg.s], thr),
                    )
                )
    return out, (thr if len(out) else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument(
        "--thr_mode",
        choices=("fpr5", "youden"),
        default="fpr5",
        help="operating threshold rule on clean dev: fpr5 (5%% human FPR, RAID/Binoculars standard) or youden",
    )
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]

    metas = {
        ds: pd.DataFrame(read_jsonl(DATA / "attacked" / gen_tag / f"{ds}.jsonl")).drop(
            columns=["text"]
        )
        for ds in DATASETS
        if (DATA / "attacked" / gen_tag / f"{ds}.jsonl").exists()
    }
    rows, thresholds = [], {}
    for ds, det, defense in score_files(gen_tag):
        if ds not in metas:
            continue
        scores = load_scores(gen_tag, ds, det, defense)
        if det.startswith("wm_"):
            res = evaluate_watermark(metas[ds], scores, det[3:])
        else:
            res, thr = evaluate_automatic(metas[ds], scores, args.thr_mode)
            thresholds[(ds, det, defense)] = thr
        rows += [
            dict(gen=gen_tag, dataset=ds, detector=det, defense=defense, **r)
            for r in res
        ]
    out = pd.DataFrame(rows)
    # leave-one-attack-out detectors ("<name>@<attack>", see src/detectors/fusion.py): keep each model's rows for
    # its own held-out attack and report them under "<name>"; the clean rows are only that model's baseline
    if len(out) and out.detector.str.contains("@").any():
        held = out.detector.str.contains("@")
        loao = out[held].copy()
        base, attack = (
            loao.detector.str.split("@", n=1).str[0],
            loao.detector.str.split("@", n=1).str[1],
        )
        loao = loao[loao.attack == attack].assign(detector=base[loao.attack == attack])
        out = pd.concat([out[~held], loao], ignore_index=True)
    path = OUTPUTS / "tables" / f"results_{gen_tag}.csv"
    out.to_csv(path, index=False)
    print(f"{len(out)} result rows -> {path}")

    # OOD: thresholds transferred from the in-domain long Vietnamese dev split. Since v2 the long texts are
    # ~500 words while the external sets are ~200, so OOD accuracy depends on this transfer: prefer AUROC.
    ood_rows = []
    for ds, det, defense in score_files(ood_tag(gen_tag)):
        thr = thresholds.get(("vi_long", det, defense))
        if thr is None:
            continue
        meta = pd.DataFrame(read_jsonl(DATA / "processed" / f"{ds}.jsonl"))
        scores = load_scores(ood_tag(gen_tag), ds, det, defense)
        meta = meta[meta.id.isin(scores)]
        y = (meta.label == "machine").astype(int).values
        ood_rows.append(
            dict(
                train_gen=gen_tag,
                dataset=ds,
                detector=det,
                defense=defense,
                **binary_report(y, meta.id.map(scores).values, thr),
            )
        )
    if ood_rows:
        p = OUTPUTS / "tables" / f"results_ood_{gen_tag}.csv"
        pd.DataFrame(ood_rows).to_csv(p, index=False)
        print(f"{len(ood_rows)} OOD rows -> {p}")


if __name__ == "__main__":
    main()
