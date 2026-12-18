"""Plot accuracy vs. fraction of depth removed, one panel per masking strategy.
Usage: python plot_results.py results/obj_fold?.csv --out results/masking_curves.png
Averages over folds; error bars = std across folds."""
import argparse, csv, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("csvs", nargs="+"); ap.add_argument("--out", required=True)
a = ap.parse_args()
rows = [r for f in a.csvs if "per_image" not in f for r in csv.DictReader(open(f)) if r.get("acc")]  # skip per-image files
label = lambda r: {"rgb": "RGB", "d": "Depth", "rgbd": "RGB-D", "rgbdm": "RGB-D + validity mask"}[r["modality"]] + \
    (" (mask-aug)" if r["mask_aug"] == "True" else "") + (" [ResNet-18]" if r.get("arch") == "resnet18" else "")
data = collections.defaultdict(list)
for r in rows:
    data[(label(r), r["strategy"], float(r["level"]))].append(float(r["acc"]))
strategies = sorted({k[1] for k in data}); models = sorted({k[0] for k in data})
fig, axes = plt.subplots(1, len(strategies), figsize=(3.4 * len(strategies), 3.2), sharey=True)
axes = np.atleast_1d(axes)
for ax, s in zip(axes, strategies):
    for m in models:
        pts = sorted((lv, np.mean(v), np.std(v)) for (mm, ss, lv), v in data.items() if mm == m and ss == s)
        if not pts:
            continue
        lv, mu, sd = map(np.array, zip(*pts))
        if len(lv) == 1:  # RGB-only: unaffected by depth masking -> horizontal reference
            ax.axhline(mu[0] * 100, ls="--", color="k", lw=1, label=m)
        else:
            ax.errorbar(lv * 100, mu * 100, yerr=sd * 100, marker="o", ms=3, capsize=2, label=m)
    ax.set_title(f"{s} masking"); ax.set_xlabel("depth removed (%)"); ax.grid(alpha=.3)
axes[0].set_ylabel("rectangle-metric accuracy (%)")
axes[-1].legend(fontsize=7, loc="lower left")
fig.tight_layout(); fig.savefig(a.out, dpi=200); print("saved", a.out)

# Summary table: clean accuracy, accuracy with all depth removed, and normalised area under the curve (AUC)
print(f"{'model':38s} {'strategy':8s} {'clean':>6s} {'p=1.0':>6s} {'AUC':>6s}")
for m in models:
    for s in strategies:
        pts = sorted((lv, np.mean(v)) for (mm, ss, lv), v in data.items() if mm == m and ss == s)
        if len(pts) < 2:
            continue
        lv, mu = map(np.array, zip(*pts))
        trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy >= 2.0 renamed trapz
        auc = trapz(mu, lv) / (lv[-1] - lv[0])
        print(f"{m:38s} {s:8s} {mu[0]*100:6.1f} {mu[-1]*100:6.1f} {auc*100:6.1f}")
