#!/usr/bin/env python3
"""Partial AUC up to fixed FPR thresholds (parallel to analyze_run).

Full AUC integrates over all FPR, including operating regions nobody uses
(FPR 0.5+ on a genome means millions of false positives). This reports the
area under the ROC restricted to FPR in [0, t] for t in --thresholds
(default 0.05, 0.10, 0.15), raw and McClish-standardized to [0.5, 1]:

    raw  = integral of TPR over FPR in [0, t]
    std  = 0.5 * (1 + (raw - t^2/2) / (t - t^2/2))

Reads predictions via analyze_run.load_all (same loader as the ROC),
writes 3_tables/partial_auc.tsv (one row per tool, one column pair per
threshold) plus a zoomed ROC figure limited to the max threshold
(1_inference/roc_auc_ppartial_{name}.{png,pdf,svg}).

Usage:
    pixi run python src/analysis/partial_auc.py <run_dir> [--name NAME]
        [--thresholds 0.05 0.10 0.15]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analyze_run import load_all  # noqa: E402

DEFAULT_THRESHOLDS = (0.05, 0.10, 0.15)


def partial_auc(y_true, y_score, t):
    """Raw + standardized partial AUC over FPR in [0, t].

    Same recipe as sklearn.metrics._binary_roc_auc_score(max_fpr=t):
    anchor at t by linear interpolation between the two bracketing ROC
    points, trapezoid over all points, McClish correction to [0.5, 1].
    """
    from sklearn.metrics import auc, roc_curve
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    fpr, tpr, _ = roc_curve(y_true, y_score)
    stop = np.searchsorted(fpr, t, "right")
    x_interp = [fpr[stop - 1], fpr[stop]]
    y_interp = [tpr[stop - 1], tpr[stop]]
    tpr = np.append(tpr[:stop], np.interp(t, x_interp, y_interp))
    fpr = np.append(fpr[:stop], t)
    raw = float(auc(fpr, tpr))
    lo, hi = t * t / 2.0, t
    std = 0.5 * (1.0 + (raw - lo) / (hi - lo)) if hi > lo else 0.5
    return raw, std


def main(run_dir: Path, name: str = None, thresholds=DEFAULT_THRESHOLDS):
    run_dir = Path(run_dir)
    pred_root = run_dir / "1_inference" / "predictions"
    if not pred_root.is_dir():
        pred_root = run_dir / "predictions"
    if name is None:
        name = run_dir.parent.name
    thresholds = sorted(set(float(t) for t in thresholds))
    scored = load_all(pred_root, name)
    if not scored:
        print("ERROR: no predictions found", file=sys.stderr)
        sys.exit(2)
    rows, curves = [], {}
    for key, (label, y_true, y_score) in scored.items():
        y_true = np.asarray(y_true)
        row = {"tool": label, "n_pos": int(y_true.sum()),
               "n_neg": int(len(y_true) - int(y_true.sum()))}
        fpr, tpr, _ = roc_curve(y_true, np.asarray(y_score))
        curves[label] = (fpr, tpr)
        for t in thresholds:
            raw, std = partial_auc(y_true, np.asarray(y_score), t)
            row[f"pauc_raw_{t:g}"] = round(raw, 4)
            row[f"pauc_std_{t:g}"] = round(std, 4)
        rows.append(row)
    cols = ["tool", "n_pos", "n_neg"]
    for t in thresholds:
        cols += [f"pauc_raw_{t:g}", f"pauc_std_{t:g}"]
    met = pd.DataFrame(rows)[cols].sort_values(
        f"pauc_std_{thresholds[0]:g}", ascending=False)
    tables = run_dir / "3_tables"
    tables.mkdir(parents=True, exist_ok=True)
    met.to_csv(tables / "partial_auc.tsv", sep="\t", index=False)
    print(f"  [pauc] {len(met)} tool rows -> 3_tables/partial_auc.tsv")
    print(met.to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bench_labels import PALETTE, TOOL_ORDER
    tmax = max(thresholds)
    fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=300)
    order_idx = {t: i for i, t in enumerate(TOOL_ORDER)}
    for label in sorted(curves, key=lambda x: order_idx.get(x, 999)):
        fpr, tpr = curves[label]
        style = PALETTE.get(label, {"color": "#333333", "ls": "-", "lw": 1.8})
        ax.plot(fpr, tpr, color=style["color"], linestyle=style["ls"],
                linewidth=style["lw"], label=label)
    ax.set_xlim([-0.005, tmax * 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12,
                  fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12,
                  fontweight="bold")
    ax.legend(loc="lower right", fontsize=9.2, frameon=True, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    out = run_dir / "1_inference" / f"roc_auc_ppartial_{name}"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  [pauc] zoomed ROC (FPR <= {tmax:g}): "
          f"1_inference/roc_auc_ppartial_{name}.png/.pdf/.svg")

    # Marked full ROC: same curves over [0, 1] with one dot per tool at
    # each requested FPR, and the TPR at the first threshold in the legend.
    t0 = thresholds[0]
    fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=300)
    for label in sorted(curves, key=lambda x: order_idx.get(x, 999)):
        fpr, tpr = curves[label]
        style = PALETTE.get(label, {"color": "#333333", "ls": "-", "lw": 1.8})
        ax.plot(fpr, tpr, color=style["color"], linestyle=style["ls"],
                linewidth=style["lw"],
                label=f"{label} (TPR@{t0:g} = {np.interp(t0, fpr, tpr):.2f})")
        for t in thresholds:
            ax.plot(t, np.interp(t, fpr, tpr), "o", color=style["color"],
                    markeredgecolor="white", markeredgewidth=0.8, ms=7,
                    zorder=5)
    ax.plot([0, 1], [0, 1], color="grey", lw=1.2, ls="--",
            label="Random Guess (AUC = 0.50)")
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=12,
                  fontweight="bold")
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=12,
                  fontweight="bold")
    ax.legend(loc="lower right", fontsize=9.2, frameon=True, framealpha=0.95)
    ax.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    out = run_dir / "1_inference" / f"roc_auc_marked_{name}"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  [pauc] marked ROC (dots at {', '.join(f'{t:g}' for t in thresholds)}): "
          f"1_inference/roc_auc_marked_{name}.png/.pdf/.svg")
    return met


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Partial AUC up to fixed FPR thresholds.")
    p.add_argument("run_dir", help="Run dir (output/<date>_runs/<name>/<config>/)")
    p.add_argument("--name", default=None, help="Dataset name override")
    p.add_argument("--thresholds", nargs="*", type=float, default=list(DEFAULT_THRESHOLDS),
                   help="FPR cutoffs (default: 0.05 0.10 0.15)")
    a = p.parse_args()
    main(Path(a.run_dir), a.name, a.thresholds)
