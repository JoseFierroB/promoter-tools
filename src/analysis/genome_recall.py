#!/usr/bin/env python3
"""Genome-wide recall of known promoters from a full-genome scan.

Takes the per-tool scores over ALL scan windows (stride-1 tiling) and asks:
among the top-K scoring windows, how many of the N known TSS are recovered?
No fake binary labels: known positives are matched by exact window index
(w = TSS_1based - 61 for + strand TSS), everything else is background.

Reports recall@K and precision lower bound (known recovered / K; true
precision is higher because unknown real promoters also score high).
Only + strand TSS are evaluable from a + strand scan; the ceiling is
reported (n_plus_known / n_known).

Reads predictions with the same file layout as analyze_run (single_tsv by
SCAN_%07d ID; posneg_dir/ipromp by file order: pos rows then neg rows).
Writes 3_tables/genome_recall.tsv + figure 1_inference/genome_recall.{png,pdf,svg}.

Usage:
    pixi run python src/analysis/genome_recall.py --run-dir <run> --name <ds> \
      --genome data/reference/NC_003028.fasta \
      --pos-meta data/tigr4/positives_high_sigma_assigned_metadata.tsv \
      --pos-fasta data/tigr4/positives_high_81bp.fasta
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from analyze_run import TOOLS  # noqa: E402

KS = (100, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000)


def _load_scores(pred_root: Path, name: str):
    """Return {key: (label, scores array indexed by window)}."""
    from analyze_run import load_all
    scored = load_all(pred_root, name)
    out = {}
    for key, (label, y_true, y_score) in scored.items():
        out[key] = (label, np.asarray(y_score, dtype=float))
    return out


def _window_index_of_id(seq_id: str):
    # SCAN_%07d -> window start
    try:
        return int(str(seq_id).split("_")[-1])
    except (ValueError, IndexError):
        return None


def _scores_by_window(pred_root: Path, name: str, key: str, n_windows: int):
    """Score array indexed by scan window for one tool."""
    import re
    fam_map = {"prokbert": "prokbert", "prompt": "prompt", "mldspp": "mldspp",
               "ipromp_sp12": "ipromp",
               "lcnn": "lcnn", "promotech_hot": "promotech",
               "fimo_prok": "fimo"}
    fam = fam_map.get(key, key)
    arr = np.full(n_windows, np.nan)
    # single_tsv with IDs
    for cand in (pred_root / f"{name}_{fam}.tsv",):
        if cand.is_file():
            df = pd.read_csv(cand, sep="\t")
            if "ID" in df.columns and "PRED" in df.columns:
                for _, r in df.iterrows():
                    w = _window_index_of_id(r["ID"])
                    if w is not None and 0 <= w < n_windows:
                        arr[w] = float(r["PRED"])
                return arr
    # posneg_dir / ipromp: file order (pos rows, then neg rows)
    from analyze_run import load_tool
    loaded = load_tool(pred_root, name, key)
    if loaded is None:
        return None
    y_true, y_score = loaded
    n_pos = int(np.asarray(y_true).sum())
    pos = np.asarray(y_score)[:n_pos]
    neg = np.asarray(y_score)[n_pos:]
    # NOTE: pos rows map to windows [0, n_pos); neg rows continue after.
    # This holds when the scan halves were fed as pos/neg halves in order.
    arr[:len(pos)] = pos
    arr[len(pos):len(pos) + len(neg)] = neg
    return arr


def main(args):
    run_dir = Path(args.run_dir)
    pred_root = run_dir / "1_inference" / "predictions"
    if not pred_root.is_dir():
        pred_root = run_dir / "predictions"
    from Bio import SeqIO
    genome = str(next(SeqIO.parse(str(args.genome), "fasta")).seq).upper()
    n_windows = len(genome) - 81 + 1
    print(f"genome windows: {n_windows}")

    meta = pd.read_csv(args.pos_meta, sep="\t", dtype=str)
    plus = meta[meta["Strand"] == "+"].copy()
    plus["w"] = plus["TSS_Position"].astype(int) - 61
    plus = plus[(plus["w"] >= 0) & (plus["w"] + 81 <= len(genome))]
    known_w = sorted(set(plus["w"].astype(int).tolist()))
    print(f"known +TSS: {len(meta)} total, {len(plus)} + strand, "
          f"{len(known_w)} unique windows in range (ceiling Derr={len(known_w)}/{len(meta)})")

    # sanity: window sequences match the curated fasta
    if args.pos_fasta:
        from Bio import SeqIO as _S
        cur = {str(r.seq).upper() for r in _S.parse(str(args.pos_fasta), "fasta")}
        ok = sum(1 for w in known_w if genome[w:w + 81] in cur)
        print(f"window seqs matching curated fasta: {ok}/{len(known_w)}")

    from analyze_run import TOOLS as _T
    rows = []
    curve = {}
    for key in _T:
        arr = _scores_by_window(pred_root, args.name, key, n_windows)
        if arr is None or np.all(np.isnan(arr)):
            continue
        label = _T[key][0]
        order = np.argsort(-np.nan_to_num(arr, nan=-np.inf))
        rank_of = np.empty(n_windows, dtype=int)
        rank_of[order] = np.arange(n_windows)
        known_ranks = sorted(int(rank_of[w]) for w in known_w if 0 <= w < n_windows)
        curve[label] = known_ranks
        for k in KS:
            k = min(k, n_windows)
            rec = sum(1 for r in known_ranks if r < k)
            rows.append({"tool": label, "K": k,
                         "recall": round(rec / len(known_ranks), 4),
                         "precision_lb": round(rec / k, 6),
                         "n_known": len(known_ranks)})
        med = float(np.median(known_ranks)) if known_ranks else float("nan")
        print(f"{label:24s} median rank of known: {med:,.0f} | "
              f"recall@10k: {sum(1 for r in known_ranks if r < 10000) / len(known_ranks):.3f}")
    met = pd.DataFrame(rows)
    tables = run_dir / "3_tables"
    tables.mkdir(parents=True, exist_ok=True)
    met.to_csv(tables / "genome_recall.tsv", sep="\t", index=False)
    print(f"  [recall] {len(met)} rows -> 3_tables/genome_recall.tsv")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from bench_labels import PALETTE
    fig, ax = plt.subplots(figsize=(8.5, 7.5), dpi=300)
    for label, ranks in curve.items():
        xs, ys = [], []
        for k in KS:
            k = min(k, n_windows)
            xs.append(k)
            ys.append(sum(1 for r in ranks if r < k) / len(ranks))
        style = PALETTE.get(label, {"color": "#333333", "ls": "-", "lw": 1.8})
        ax.plot(xs, ys, color=style["color"], linestyle=style["ls"],
                linewidth=style["lw"], label=label)
    ax.set_xscale("log")
    ax.set_xlabel("Top-K windows by score", fontsize=12, fontweight="bold")
    ax.set_ylabel(f"Recall of known +TSS (n={len(known_w)})", fontsize=12,
                  fontweight="bold")
    ax.set_xlim([min(KS), n_windows])
    ax.set_ylim([-0.02, 1.02])
    ax.legend(loc="upper left", fontsize=9.2, frameon=True, framealpha=0.95)
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    plt.tight_layout()
    out = run_dir / "1_inference" / "genome_recall"
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"  [recall] figure: 1_inference/genome_recall.png/.pdf/.svg")
    return met


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Genome-wide recall of known promoters.")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--genome", required=True)
    p.add_argument("--pos-meta", required=True)
    p.add_argument("--pos-fasta", default=None)
    a = p.parse_args()
    main(a)
