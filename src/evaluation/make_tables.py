"""LaTeX tables for the report, generated from outputs/tables/*.csv (so no number is copied by hand).

  report/sections/tables/clean.tex      clean test set: watermark TPR / automatic AUROC per dataset (RQ2-3)
  report/sections/tables/robust.tex     mean AUROC over attacks (adv scenario), none vs NormGuard (RQ4-5)
  report/sections/tables/attacks_vi.tex per-attack AUROC on Vietnamese (appendix)
  report/sections/tables/ood.tex        external Vietnamese test sets (RQ6)
  report/sections/tables/quality.tex    watermark quality cost (RQ1)
  report/sections/data_table.tex        data statistics

Usage: python -m src.evaluation.make_tables --gen_model Qwen/Qwen2.5-0.5B-Instruct
"""

import argparse
from pathlib import Path

import pandas as pd

from src.evaluation.figures import ATTACK_LABEL, DETECTOR_LABEL, main_detectors, zs_name
from src.utils import OUTPUTS

REPORT = Path(__file__).resolve().parents[2] / "report" / "sections"
DATASETS = ["vi_short", "vi_long", "en_short", "en_long"]
DS_LABEL = {
    "vi_short": "vi-S",
    "vi_long": "vi-L",
    "en_short": "en-S",
    "en_long": "en-L",
}
WM = ["wm_KGW", "wm_Unbiased", "wm_EWD", "wm_SWEET"]


def f2(x):
    return (
        "--"
        if pd.isna(x)
        else f"{x:.2f}".replace("0.", ".", 1)
        if 0 <= x < 1
        else f"{x:.2f}"
    )


def bold_max(vals):
    m = max((v for v in vals if not pd.isna(v)), default=None)
    return [
        ("\\textbf{%s}" % f2(v))
        if (m is not None and not pd.isna(v) and abs(v - m) < 5e-3)
        else f2(v)
        for v in vals
    ]


def select(res, defense="none"):
    r = res[res.defense == defense]
    return r[(r.task == "watermark") | (r.subset == "all_machine")]


def table_clean(res):
    r = select(res)
    r = r[r.attack == "none"]
    dets = main_detectors(
        set(r.detector), exclude=("fusion_loao",)
    )  # log-lik. only in the appendix
    lines = [
        "\\begin{tabular}{l" + "cc" * len(DATASETS) + "}",
        "\\toprule",
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DS_LABEL[d]}}}" for d in DATASETS)
        + " \\\\",
        " & " + " & ".join(["AUC", "TPR"] * len(DATASETS)) + " \\\\",
        "\\midrule",
    ]
    for k, d in enumerate(dets):
        if (
            k
            and d.startswith("zs_")
            and dets[k - 1].startswith("wm_")
            or k
            and not d.startswith(("wm_", "zs_"))
            and dets[k - 1].startswith("zs_")
        ):
            lines.append("\\midrule")
        cells = []
        for ds in DATASETS:
            x = r[(r.detector == d) & (r.dataset == ds)]
            cells += (
                [f2(x.auroc.iloc[0]), f2(x.acc_pos.iloc[0])] if len(x) else ["--", "--"]
            )
        lines.append(f"{DETECTOR_LABEL[d]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_robust(res):
    """Mean AUROC over the attacks of each language (adv scenario), without and with NormGuard."""
    rows = []
    for dfn in ("none", "normguard"):
        r = select(res, dfn)
        r = r[(r.attack != "none") & (r.scenario == "adv")]
        for (det, ds), g in r.groupby(["detector", "dataset"]):
            rows.append(
                dict(
                    detector=det,
                    dataset=ds,
                    defense=dfn,
                    auroc=g.auroc.mean(),
                    tpr=g["tpr@1%fpr"].mean(),
                )
            )
    t = pd.DataFrame(rows)
    dets = main_detectors(set(t.detector))
    head = (
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{DS_LABEL[d]}}}" for d in DATASETS)
        + " \\\\"
    )
    lines = [
        "\\begin{tabular}{l" + "cc" * len(DATASETS) + "}",
        "\\toprule",
        head,
        " & " + " & ".join(["--", "NG"] * len(DATASETS)) + " \\\\",
        "\\midrule",
    ]
    cols = {
        (ds, dfn): [
            t[(t.detector == d) & (t.dataset == ds) & (t.defense == dfn)].auroc.mean()
            for d in dets
        ]
        for ds in DATASETS
        for dfn in ("none", "normguard")
    }
    cells = {k: bold_max(v) for k, v in cols.items()}
    for i, d in enumerate(dets):
        lines.append(
            f"{DETECTOR_LABEL[d]} & "
            + " & ".join(
                cells[(ds, dfn)][i] for ds in DATASETS for dfn in ("none", "normguard")
            )
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_attacks(res, datasets=("vi_short", "vi_long")):
    out = []
    for ds in datasets:
        r = select(res)
        r = r[(r.dataset == ds) & ((r.attack == "none") | (r.scenario == "adv"))]
        r_ng = select(res, "normguard")
        r_ng = r_ng[
            (r_ng.dataset == ds) & ((r_ng.attack == "none") | (r_ng.scenario == "adv"))
        ]
        attacks = [a for a in ATTACK_LABEL if a in set(r.attack)]
        dets = main_detectors(set(r.detector), loglik=True)
        lines = [
            f"\\multicolumn{{{len(attacks) + 1}}}{{l}}{{\\textbf{{{DS_LABEL[ds]}}}: AUROC without / with \\normguard{{}}}} \\\\",
            "\\midrule",
            " & " + " & ".join(ATTACK_LABEL[a] for a in attacks) + " \\\\",
            "\\midrule",
        ]
        for d in dets:
            cells = []
            for a in attacks:
                x = r[(r.detector == d) & (r.attack == a)].auroc
                y = r_ng[(r_ng.detector == d) & (r_ng.attack == a)].auroc
                cells.append(
                    f"{f2(x.iloc[0]) if len(x) else '--'}/{f2(y.iloc[0]) if len(y) else '--'}"
                )
            lines.append(f"{DETECTOR_LABEL[d]} & " + " & ".join(cells) + " \\\\")
        out.append("\n".join(lines))
    n = 1 + len(ATTACK_LABEL)
    return (
        "\\begin{tabular}{l"
        + "c" * (n - 1)
        + "}\n\\toprule\n"
        + "\n\\midrule\n".join(out)
        + "\n\\bottomrule\n\\end{tabular}"
    )


def table_ood(gen_tag):
    p = OUTPUTS / "tables" / f"results_ood_{gen_tag}.csv"
    if not p.exists():
        return None
    r = pd.read_csv(p)
    sets = [s for s in ("ood_sailor", "ood_gemma", "ood_iccies") if s in set(r.dataset)]
    dets = main_detectors(set(r.detector), exclude=("fusion_nowm", "fusion_loao"))
    lines = [
        "\\begin{tabular}{l" + "cc" * len(sets) + "}",
        "\\toprule",
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{{s[4:].capitalize()}}}" for s in sets)
        + " \\\\",
        " & " + " & ".join(["AUC", "Acc"] * len(sets)) + " \\\\",
        "\\midrule",
    ]
    for d in dets:
        for dfn in ("none", "normguard"):
            x = r[(r.detector == d) & (r.defense == dfn)]
            if x.empty or (dfn == "normguard"):
                continue  # OOD texts are clean; NormGuard leaves them (almost) unchanged
            cells = []
            for s in sets:
                y = x[x.dataset == s]
                cells += (
                    [f2(y.auroc.iloc[0]), f2(y.bal_acc.iloc[0])]
                    if len(y)
                    else ["--", "--"]
                )
            lines.append(f"{DETECTOR_LABEL[d]} & " + " & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_quality(gen_tag):
    p = OUTPUTS / "tables" / f"quality_{gen_tag}.csv"
    if not p.exists():
        return None
    q = pd.read_csv(p)
    wm_order = ["HUMAN", "none", "KGW", "Unbiased", "EWD", "SWEET"]
    wm_label = {"HUMAN": "human", "none": "plain"}
    cols = [
        ("ppl_median", "PPL", "%.1f"),
        ("distinct2", "D-2", "%.2f"),
        ("words", "words", "%.0f"),
        ("bertscore_vs_human", "BS-h", "%.3f"),
        ("bertscore_vs_plain", "BS-p", "%.3f"),
        ("lev_vs_plain", "Lev", "%.0f"),
        ("failed_rate", "fail", "%.3f"),
    ]
    lines = [
        "\\begin{tabular}{ll" + "r" * len(cols) + "}",
        "\\toprule",
        " & & " + " & ".join(c[1] for c in cols) + " \\\\",
        "\\midrule",
    ]
    for i, ds in enumerate(DATASETS):
        if i:
            lines.append("\\midrule")
        for wm in wm_order:
            x = q[(q.dataset == ds) & (q.watermark == wm)]
            if x.empty:
                continue
            x = x.iloc[0]
            cells = ["--" if pd.isna(x[c]) else (f % x[c]) for c, _, f in cols]
            lines.append(
                f"{DS_LABEL[ds] if wm == 'HUMAN' else ''} & {wm_label.get(wm, wm)} & "
                + " & ".join(cells)
                + " \\\\"
            )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_fusion(gen_tag):
    p = OUTPUTS / "tables" / f"fusion_coefs_fusion_{gen_tag}_none.csv"
    if not p.exists():
        return None
    c = pd.read_csv(p)
    sup_col = "sup" if "sup" in c.columns else "sup_xlm-roberta-base_aug"
    sup_lbl = "Sup." if sup_col == "sup" else "XLM-R"
    feats = [
        ("wm_KGW", "$w_\\text{KGW}$"),
        (zs_name("binoculars"), "Bino"),
        (zs_name("fastdetectgpt"), "FDGPT"),
        (sup_col, sup_lbl),
    ]
    if "log_words" in c.columns:
        feats.append(("log_words", "$\\log|x|$"))
    lines = [
        "\\begin{tabular}{l" + "r" * len(feats) + "}",
        "\\toprule",
        " & " + " & ".join(f[1] for f in feats) + " \\\\",
        "\\midrule",
    ]
    for _, row in c.iterrows():
        lines.append(
            f"{DS_LABEL[row.dataset]} & "
            + " & ".join("--" if pd.isna(row[f]) else f"{row[f]:.2f}" for f, _ in feats)
            + " \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines)


def table_data():
    d = pd.read_csv(OUTPUTS / "tables" / "data_stats.csv")
    d = d[d.label == "human"].pivot_table(
        index="dataset", columns="split", values="n", aggfunc="sum"
    )
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument(
        "--out",
        default=None,
        help="folder for the .tex tables (default: report/sections/tables)",
    )
    args = ap.parse_args()
    gen_tag = args.gen_model.split("/")[-1]
    res = pd.read_csv(OUTPUTS / "tables" / f"results_{gen_tag}.csv")
    out = Path(args.out) if args.out else REPORT / "tables"
    out.mkdir(parents=True, exist_ok=True)
    tables = {
        "clean": table_clean(res),
        "robust": table_robust(res),
        "attacks_vi": table_attacks(res),
        "ood": table_ood(gen_tag),
        "quality": table_quality(gen_tag),
        "fusion_coefs": table_fusion(gen_tag),
    }
    for name, tex in tables.items():
        if tex is not None:
            (out / f"{name}.tex").write_text(tex, encoding="utf-8")
            print(f"--- {name}\n{tex}\n")


if __name__ == "__main__":
    main()
