"""Remove results that mix greenlists from different GPU types, so the pipeline redoes exactly those on this GPU.

Background: MarkLLM's greenlists (KGW/EWD/SWEET) and Unbiased permutations come from a CUDA generator whose output
depends on the GPU model, so watermarked text must be generated and scored on the same GPU type
(see scripts/check_wm_gate.py). Every pipeline step resumes from its cache, keyed by uid only, so stale rows would
survive a rerun. This script removes them; run_v2.sh then recomputes them.

Two fixes:
  --regenerate GEN:ds1,ds2   watermarked texts were made on another GPU type: drop the watermarked generations and
                             everything derived from them (paraphrases, detector scores of those uids, supervised and
                             fusion models of that language, quality parts). Plain and human rows are kept.
  --rescore GEN:ds1          texts are fine but were scored on another GPU type: drop that dataset's wm_* score files
                             and the fusion models that use the KGW feature.

Default (no flags) is this project's Dec 2026 case:
  --regenerate Qwen2.5-3B-Instruct:vi_short,vi_long   (generated on A100, scored on L4)
  --rescore    Qwen2.5-7B-Instruct:vi_short           (generated Dec 16, scored on A100)

Dry run by default; add --apply to change files. Every file it changes or removes is copied first to
outputs/gpu_fix_backup/<timestamp>/.

After --regenerate, the regenerated rows are appended at the end of data/generated/<GEN>/<ds>.jsonl. Paraphrasing
picks its 30% of train rows with a sequential RNG over that file, so `reorder` restores the original row order
(saved as .order_<ds>.json) before paraphrasing. run_v2.sh calls it right after generation; it is a no-op otherwise.
  python scripts/fix_gpu_mismatch.py reorder --gen_model Qwen/Qwen2.5-3B-Instruct
"""

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("LM25_DATA", ROOT / "data"))  # same rules as src/utils.py
OUTPUTS = Path(os.environ.get("LM25_OUTPUTS", ROOT / "outputs"))

LANG_DATASETS = {"vi": ["vi_short", "vi_long"], "en": ["en_short", "en_long"]}
DEFAULT_REGENERATE = ["Qwen2.5-3B-Instruct:vi_short,vi_long"]
DEFAULT_RESCORE = ["Qwen2.5-7B-Instruct:vi_short"]


def lang_of(ds):
    return ds.split("_")[0]


def uid_watermark(uid):
    return uid.rsplit("|", 3)[2]  # uid = id|generator|watermark|attack


def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return [line for line in f if line.strip()]


class Plan:
    def __init__(self, apply):
        self.apply = apply
        self.stamp = time.strftime("%Y%m%d-%H%M%S")
        self.backup_root = OUTPUTS / "gpu_fix_backup" / self.stamp
        self.n_actions = 0

    def _backup(self, path):
        base = DATA if DATA in path.parents else OUTPUTS
        dest = self.backup_root / base.name / path.relative_to(base)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)

    def remove(self, path, why):
        if not path.exists():
            return
        self.n_actions += 1
        print(f"  delete      {path.relative_to(path.parents[2])}   ({why})")
        if self.apply:
            self._backup(path)
            path.unlink()

    def filter_lines(self, path, drop, why):
        """Keep the jsonl lines for which drop(row) is False."""
        if not path.exists():
            return
        lines = read_lines(path)
        keep = []
        for line in lines:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:  # half-written tail: drop it, the step redoes it
                continue
            if not drop(row):
                keep.append(line if line.endswith("\n") else line + "\n")
        if len(keep) == len(lines):
            return
        self.n_actions += 1
        print(f"  drop lines  {path.relative_to(path.parents[2])}   "
              f"{len(lines) - len(keep)} of {len(lines)} removed ({why})")
        if self.apply:
            self._backup(path)
            tmp = path.with_suffix(path.suffix + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.writelines(keep)
            os.replace(tmp, path)

    def write_json(self, path, obj, why):
        self.n_actions += 1
        print(f"  write       {path.relative_to(path.parents[2])}   ({why})")
        if self.apply:
            path.write_text(json.dumps(obj), encoding="utf-8")


def regenerate(plan, gen, datasets, force):
    print(f"\n[regenerate] {gen}: {', '.join(datasets)}")
    gdir, adir = DATA / "generated" / gen, DATA / "attacked" / gen
    sdir, odir = OUTPUTS / "scores" / gen, OUTPUTS / "scores" / f"ood_{gen}"
    langs = sorted({lang_of(ds) for ds in datasets})

    for ds in datasets:  # check all first, so nothing is half-cleaned
        done_marker = gdir / f".gpu_fix_done_{ds}"
        if done_marker.exists() and not force:
            sys.exit(f"{done_marker} exists: {gen}/{ds} was already cleaned, and running again would delete the "
                     "regenerated rows. Use --force only if you really mean to regenerate them again.")
    for ds in datasets:
        done_marker = gdir / f".gpu_fix_done_{ds}"
        gen_path = gdir / f"{ds}.jsonl"
        if not gen_path.exists():
            print(f"  (no {gen_path}, nothing to do for {ds})")
            continue
        order_path = gdir / f".order_{ds}.json"
        if not order_path.exists():
            order = []
            for line in read_lines(gen_path):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # half-written tail
                    continue
                order.append([r["id"], r["watermark"]])
            plan.write_json(order_path, order, f"original row order, {len(order)} rows, for `reorder`")
        plan.filter_lines(gen_path, lambda r: r["watermark"] != "none", "watermarked generations")
        plan.filter_lines(adir / f"paraphrase_{ds}.jsonl",
                          lambda r: uid_watermark(r["uid"]) != "none", "paraphrases of watermarked texts")
        # detectors that score each text independently: drop only the rows of watermarked texts
        for p in sorted(sdir.glob(f"{ds}__*.jsonl")):
            det = p.name.split("__")[1]
            if det.startswith(("wm_", "zs_")) or det == "sup_mage":
                plan.filter_lines(p, lambda r: uid_watermark(r["uid"]) != "none", "scores of watermarked texts")
        plan.remove(OUTPUTS / "tables" / "quality_parts" / gen / f"{ds}.csv", "perplexity of regenerated texts")
        if plan.apply:
            done_marker.write_text(plan.stamp, encoding="utf-8")

    # trained models see the whole language (supervised) or the dataset's dev split (fusion): retrain them
    for lang in langs:
        for ds in LANG_DATASETS[lang]:
            for p in sorted(sdir.glob(f"{ds}__*.jsonl")):
                det = p.name.split("__")[1]
                if (det.startswith("sup_") and det != "sup_mage") or det.startswith("fusion"):
                    plan.remove(p, f"{det} is retrained on the new {lang} texts")
        if lang == "vi":  # vi supervised models and the vi_long fusion model also score the OOD sets
            for p in sorted(odir.glob("ood_*__*.jsonl")):
                det = p.name.split("__")[1]
                if (det.startswith("sup_") and det != "sup_mage") or det.startswith("fusion"):
                    plan.remove(p, f"OOD scores of the retrained {det}")
    plan.remove(adir / ".normguard_rows", "forces NormGuard copies to be rebuilt (row count may not change)")
    plan.remove(OUTPUTS / "tables" / f"quality_{gen}.csv", "rebuilt from the quality parts")


def rescore(plan, gen, datasets):
    print(f"\n[rescore] {gen}: {', '.join(datasets)}")
    sdir, odir = OUTPUTS / "scores" / gen, OUTPUTS / "scores" / f"ood_{gen}"
    for ds in datasets:
        for p in sorted(sdir.glob(f"{ds}__*.jsonl")):
            det = p.name.split("__")[1]
            if det.startswith("wm_"):
                plan.remove(p, "watermark scores from another GPU type")
            elif det == "fusion" or det.startswith("fusion_loao"):  # these use the wm_KGW feature
                plan.remove(p, f"{det} uses wm_KGW")
        if ds == "vi_long":  # the vi_long fusion model also scores the OOD sets
            for p in sorted(odir.glob("ood_*__fusion__*.jsonl")):
                plan.remove(p, "OOD scores of the vi_long fusion model")


def reorder(gen_model):
    gen = gen_model.split("/")[-1]
    gdir = DATA / "generated" / gen
    for order_path in sorted(gdir.glob(".order_*.json")):
        ds = order_path.stem[len(".order_"):]
        path = gdir / f"{ds}.jsonl"
        if not path.exists():
            continue
        pos = {tuple(k): i for i, k in enumerate(json.loads(order_path.read_text(encoding="utf-8")))}
        lines = read_lines(path)
        keyed = []
        for i, line in enumerate(lines):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            keyed.append((pos.get((r["id"], r["watermark"]), len(pos) + i), line))
        new = [line for _, line in sorted(keyed, key=lambda t: t[0])]
        if new == lines:
            continue
        tmp = path.with_suffix(".jsonl.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            f.writelines(line if line.endswith("\n") else line + "\n" for line in new)
        os.replace(tmp, path)
        print(f"reorder: {gen}/{ds}.jsonl restored to its original row order ({len(new)} rows)")


def parse(items):
    out = []
    for item in items:
        gen, _, dss = item.partition(":")
        if not dss:
            sys.exit(f"bad target {item!r}: use GEN:ds1,ds2")
        out.append((gen.split("/")[-1], dss.split(",")))
    return out


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "reorder":
        ap = argparse.ArgumentParser(prog="fix_gpu_mismatch.py reorder")
        ap.add_argument("--gen_model", required=True)
        reorder(ap.parse_args(sys.argv[2:]).gen_model)
        return

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regenerate", nargs="*", help="GEN:ds1,ds2 (default: this project's 3B case)")
    ap.add_argument("--rescore", nargs="*", help="GEN:ds1 (default: this project's 7B case)")
    ap.add_argument("--apply", action="store_true", help="change files (default: dry run)")
    ap.add_argument("--force", action="store_true", help="clean a dataset again even if it was cleaned before")
    args = ap.parse_args()
    use_defaults = args.regenerate is None and args.rescore is None
    regen = parse(DEFAULT_REGENERATE if use_defaults else args.regenerate or [])
    resc = parse(DEFAULT_RESCORE if use_defaults else args.rescore or [])

    print(f"DATA={DATA}\nOUTPUTS={OUTPUTS}\n{'APPLYING' if args.apply else 'DRY RUN (add --apply to change files)'}")
    plan = Plan(args.apply)
    for gen, dss in regen:
        regenerate(plan, gen, dss, args.force)
    for gen, dss in resc:
        rescore(plan, gen, dss)
    print(f"\n{plan.n_actions} action(s).", end=" ")
    if args.apply:
        print(f"Backups in {plan.backup_root}" if plan.n_actions else "")
        print("Next: re-run scripts/run_v2.sh for each generator above, on the GPU type you will keep using.")
    else:
        print("Nothing was changed.")


if __name__ == "__main__":
    main()
