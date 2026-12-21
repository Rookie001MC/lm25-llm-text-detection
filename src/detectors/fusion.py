"""Proposed hybrid detector: Capped Noisy-OR fusion of watermark, zero-shot, and supervised evidence.

Design:
  Each base detector d is mapped to a one-sided non-negative evidence score e_d(x) = -log(1 - p_d(x)) >= 0:
    - Watermark (wm_KGW): analytical gate p_wm = sigmoid(2 * (z_KGW - 4)), uncapped above z > 4 and ~0 when
      z <= 2, so unwatermarked / paraphrased / OOD texts incur zero penalty.
    - Zero-shot (Binoculars, Fast-DetectGPT): 1D monotonic Platt calibration on clean dev only. When a
      character or diacritic attack inverts a zero-shot score below human, p_d -> 0 so e_d -> 0 (the broken
      detector abstains instead of vetoing working detectors).
    - Supervised (PhoBERT on vi when available, XLM-R on en): 1D monotonic Platt calibration on logit(p_sup)
      fitted on clean dev, followed by label smoothing p_d <- (1 - eps) * p_d + eps / 2 (default eps = 0.10)
      so overconfident OOD false positives cannot dominate TPR@1%FPR.
  Evidence terms are combined with non-negative weights (w >= 0) fitted by L2-regularized balanced logistic
  regression on dev (clean + attacked texts, humans and machines alike). Text length (log_words) is omitted
  because it is a dataset artifact that breaks OOD transfer.

--holdout_attack (leave-one-attack-out, "fusion_loao"): for every attack A, a fusion model is trained on dev
texts that are clean or carry any *other* attack, and scores the clean texts and the texts with attack A
(file "<name>@<A>"). Use clean supervised features (--sup sup_xlm-roberta-base_clean --sup_vi
sup_phobert-base-v2_clean) so attack A never leaks in through the supervised classifier.

Usage: python -m src.detectors.fusion --gen_model Qwen/Qwen2.5-7B-Instruct
       python -m src.detectors.fusion --gen_model Qwen/Qwen2.5-7B-Instruct --holdout_attack \
              --sup sup_xlm-roberta-base_clean --sup_vi sup_phobert-base-v2_clean --name fusion_loao
"""

import argparse

import numpy as np
import pandas as pd

from src.detectors.common import ScoreWriter, load_ood_rows, load_rows, load_scores, score_path
from src.detectors.supervised import OOD
from src.utils import OUTPUTS, ZS_PRIMARY, ood_tag


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def _logit(p, eps=1e-4):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


def _fit_nn_logreg(X, y, l2=1.0, lr=0.1, steps=600, nonneg=True):
    """Balanced L2-regularized logistic regression with optional w >= 0 via projected Adam."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, d = X.shape
    pos_w = n / (2.0 * max(y.sum(), 1.0))
    neg_w = n / (2.0 * max((1.0 - y).sum(), 1.0))
    sw = np.where(y > 0.5, pos_w, neg_w) / n

    w = np.full(d, 0.5, dtype=np.float64)
    b = 0.0
    mw, vw = np.zeros(d), np.zeros(d)
    mb, vb = 0.0, 0.0
    for t in range(1, steps + 1):
        p = _sigmoid(X @ w + b)
        err = (p - y) * sw
        gw = X.T @ err + (l2 / n) * w
        gb = float(err.sum())
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * (gw * gw)
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * (gb * gb)
        w -= lr * (mw / (1.0 - 0.9**t)) / (np.sqrt(vw / (1.0 - 0.999**t)) + 1e-8)
        b -= lr * (mb / (1.0 - 0.9**t)) / (np.sqrt(vb / (1.0 - 0.999**t)) + 1e-8)
        if nonneg:
            w = np.maximum(w, 0.0)
    return w, b


def _fit_1d_calibrator(x, y):
    """Monotonic 1D Platt scaling sigmoid(a*x + b) with a >= 0."""
    w, b = _fit_nn_logreg(x[:, None], y, l2=0.5, lr=0.1, steps=400, nonneg=True)
    return float(w[0]), float(b)


def fit_clean_calibrators(dev_clean, feats):
    """Fit 1D monotonic calibrators on clean dev only (no attack overfitting)."""
    y = (dev_clean.label == "machine").astype(np.float64).to_numpy()
    stats = {}
    for f in feats:
        if f == "wm_KGW":
            continue
        v = dev_clean[f].to_numpy(dtype=np.float64)
        if f.startswith("sup_"):
            v = _logit(v)
        stats[f] = _fit_1d_calibrator(v, y)
    return stats


def build_evidence(df, feats, stats, eps_sup=0.10, eps_zs=0.01):
    """Transform raw detector scores into non-negative Noisy-OR evidence -log(1 - p_d)."""
    cols = []
    for f in feats:
        v = df[f].to_numpy(dtype=np.float64)
        if f == "wm_KGW":
            p = _sigmoid(2.0 * (v - 4.0))
            cols.append(-np.log(np.clip(1.0 - p, 1e-6, 1.0)))
        elif f.startswith("sup_"):
            a, b = stats[f]
            p = _sigmoid(a * _logit(v) + b)
            p = (1.0 - eps_sup) * p + 0.5 * eps_sup
            cols.append(-np.log(np.clip(1.0 - p, 1e-6, 1.0)))
        else:
            a, b = stats[f]
            p = _sigmoid(a * v + b)
            p = (1.0 - eps_zs) * p + 0.5 * eps_zs
            cols.append(-np.log(np.clip(1.0 - p, 1e-6, 1.0)))
    return np.column_stack(cols)


def resolve_sup_feature(gen_tag, ds, defense, sup, sup_vi):
    """Use PhoBERT on Vietnamese datasets when available (or explicit --sup_vi), else --sup."""
    if not ds.startswith("vi_"):
        return sup
    if sup_vi is not None:
        return sup_vi
    if sup.startswith("sup_xlm-roberta-base_"):
        cand = sup.replace("sup_xlm-roberta-base_", "sup_phobert-base-v2_")
        if score_path(gen_tag, ds, cand, defense).exists():
            return cand
    return sup


def write_scores_fresh(gen_tag, ds, det, defense, uids, scores):
    """Overwrite stale fusion score files so re-running fusion always reflects updated weights."""
    p = score_path(gen_tag, ds, det, defense)
    if p.exists():
        p.unlink()
    w = ScoreWriter(gen_tag, ds, det, defense)
    for uid, s in zip(uids, scores):
        w.write(uid, float(s))
    w.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument(
        "--datasets", nargs="+", default=["vi_short", "vi_long", "en_short", "en_long"]
    )
    ap.add_argument("--zs_suffix", default=ZS_PRIMARY)
    ap.add_argument("--sup", default="sup_xlm-roberta-base_aug")
    ap.add_argument(
        "--sup_vi",
        default=None,
        help="supervised detector for vi_* (default: PhoBERT counterpart of --sup if cached, else --sup)",
    )
    ap.add_argument("--defense", default="none")
    ap.add_argument(
        "--name",
        default=None,
        help="default: fusion (fusion_loao with --holdout_attack)",
    )
    ap.add_argument(
        "--no_wm", action="store_true", help="ablation: drop watermark features"
    )
    ap.add_argument(
        "--no_sup", action="store_true", help="ablation: drop supervised feature"
    )
    ap.add_argument(
        "--holdout_attack",
        action="store_true",
        help="leave-one-attack-out training (see docstring)",
    )
    ap.add_argument("--eps_sup", type=float, default=0.10)
    ap.add_argument("--eps_zs", type=float, default=0.01)
    ap.add_argument("--l2", type=float, default=1.0)
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]
    name = args.name or ("fusion_loao" if args.holdout_attack else "fusion")

    coefs = []
    for ds in args.datasets:
        feats = [
            "zs_binoculars_" + args.zs_suffix,
            "zs_fastdetectgpt_" + args.zs_suffix,
        ]
        if not args.no_wm:
            feats = ["wm_KGW"] + feats
        if not args.no_sup:
            feats.append(
                resolve_sup_feature(gen_tag, ds, args.defense, args.sup, args.sup_vi)
            )

        rows = load_rows(gen_tag, ds, ("dev", "test"), args.defense)
        df = pd.DataFrame(rows)[["uid", "split", "label", "attack"]]
        for f in feats:
            s = load_scores(gen_tag, ds, f, args.defense)
            if not s:
                raise RuntimeError(
                    f"missing score file for {f} on {ds} [{args.defense}]"
                )
            df[f] = df.uid.map(s)
        df[feats] = df[feats].fillna(0.0)
        dev, test = df[df.split == "dev"], df[df.split == "test"]
        dev_clean = dev[dev.attack == "none"]
        stats = fit_clean_calibrators(dev_clean, feats)
        y = lambda d: (d.label == "machine").astype(np.float64).to_numpy()

        if args.holdout_attack:
            attacks = sorted(a for a in df.attack.unique() if a != "none")
            for attack in attacks:
                train = dev[dev.attack != attack]
                X_tr = build_evidence(train, feats, stats, args.eps_sup, args.eps_zs)
                w, b = _fit_nn_logreg(X_tr, y(train), l2=args.l2, nonneg=True)
                keep = pd.concat(
                    [
                        dev[dev.attack.isin(("none", attack))],
                        test[test.attack.isin(("none", attack))],
                    ]
                )
                X_k = build_evidence(keep, feats, stats, args.eps_sup, args.eps_zs)
                write_scores_fresh(
                    gen_tag, ds, f"{name}@{attack}", args.defense, keep.uid, _sigmoid(X_k @ w + b)
                )
                w_named = {
                    ("sup" if f.startswith("sup_") else f): round(float(val), 3)
                    for f, val in zip(feats, w)
                }
                coefs.append(
                    dict(
                        dataset=ds,
                        defense=args.defense,
                        held_out=attack,
                        sup_model=next((f for f in feats if f.startswith("sup_")), ""),
                        **w_named,
                        bias=round(b, 3),
                    )
                )
            print(f"{ds}: leave-one-attack-out fusion, {len(attacks)} held-out attacks")
            continue

        X_dev = build_evidence(dev, feats, stats, args.eps_sup, args.eps_zs)
        w, b = _fit_nn_logreg(X_dev, y(dev), l2=args.l2, nonneg=True)
        both = pd.concat([dev, test])
        X_both = build_evidence(both, feats, stats, args.eps_sup, args.eps_zs)
        write_scores_fresh(
            gen_tag, ds, name, args.defense, both.uid, _sigmoid(X_both @ w + b)
        )

        if ds == "vi_long":
            # Unseen generators (Vietnamese news): apply the vi_long Noisy-OR model as is.
            # External texts carry no watermark, so wm_KGW = 0 -> e_wm ~ 0 (zero penalty).
            otag = ood_tag(gen_tag)
            for oname in OOD:
                odf = pd.DataFrame(load_ood_rows(oname, args.defense))[["uid"]]
                for f in feats:
                    odf[f] = (
                        odf.uid.map(load_scores(otag, oname, f, args.defense))
                        if f != "wm_KGW"
                        else 0.0
                    )
                odf[feats] = odf[feats].fillna(0.0)
                X_o = build_evidence(odf, feats, stats, args.eps_sup, args.eps_zs)
                write_scores_fresh(
                    otag, oname, name, args.defense, odf.uid, _sigmoid(X_o @ w + b)
                )

        w_named = {
            ("sup" if f.startswith("sup_") else f): round(float(val), 3)
            for f, val in zip(feats, w)
        }
        coefs.append(
            dict(
                dataset=ds,
                defense=args.defense,
                sup_model=next((f for f in feats if f.startswith("sup_")), ""),
                **w_named,
                bias=round(b, 3),
            )
        )
        print(
            f"{ds}: Noisy-OR fused {len(feats)} features ({', '.join(feats)}), "
            f"dev n={len(dev)}, test n={len(test)}"
        )

    out = OUTPUTS / "tables" / f"fusion_coefs_{name}_{gen_tag}_{args.defense}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(coefs).to_csv(out, index=False)
    print(pd.DataFrame(coefs).to_string(index=False))


if __name__ == "__main__":
    main()
