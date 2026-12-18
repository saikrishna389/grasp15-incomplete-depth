"""Evaluate trained detectors on the held-out fold under progressive depth masking.

Example:
  python evaluate.py --runs runs/obj/rgb_f0 runs/obj/rgbd_f0 runs/obj/rgbdm_aug_f0 \
      --strategies random block edge object --levels 0 0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1.0 \
      --csv results/obj_fold0.csv
Writes one row per (run, strategy, level) with rectangle-metric accuracy.
With --per-image, also writes <csv>_per_image.csv (one row per test image) for McNemar's test.
"""
import argparse, csv, os

import torch

from grasp15.data import CornellGrasp
from grasp15.evaluation import evaluate, load_detector  # noqa: F401  (evaluate re-exported for old imports)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--strategies", nargs="+", default=["random", "block", "edge", "object"])
    ap.add_argument("--levels", nargs="+", type=float, default=[i / 10 for i in range(11)])
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--per-image", action="store_true", help="also store per-image hit/miss outcomes")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    os.makedirs(os.path.dirname(a.csv) or ".", exist_ok=True)
    per_rows = []
    with open(a.csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "arch", "modality", "mask_aug", "split", "fold", "strategy", "level", "acc", "n", "valid_frac"])
        for run in a.runs:
            net, ck, cfg = load_detector(run, dev)
            for s in a.strategies:
                for p in (a.levels if ck["modality"] != "rgb" else [0.0]):
                    ds = CornellGrasp(cfg["test"], ck["modality"], ck["size"], mask_strategy=s, mask_p=p,
                                      fill=ck["fill"], seed=a.seed)
                    r = evaluate(net, ds, dev, return_hits=True)
                    row = [run, ck.get("arch", "grconv"), ck["modality"], cfg["mask_aug"], cfg["split"], cfg["fold"],
                           s, p, f"{r['acc']:.4f}", r["n"], f"{r['valid_frac']:.4f}"]
                    w.writerow(row); f.flush(); print(*row)
                    per_rows += [[run, s, p, b, int(h)] for b, h in zip(cfg["test"], r["hits"])]
    if a.per_image:
        out = os.path.splitext(a.csv)[0] + "_per_image.csv"
        with open(out, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["run", "strategy", "level", "image", "hit"]); w.writerows(per_rows)
        print("saved", out)


if __name__ == "__main__":
    main()
