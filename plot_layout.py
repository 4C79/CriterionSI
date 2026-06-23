#!/usr/bin/env python3
"""
Render the final 2D layout of a CriterionSI run as a figure.

Each run (from eval_action40.py or eval_awa2.py) writes coords/ and
layout_meta.json; this reads the last step's coordinates and plots the points
coloured by their ground-truth class.

Usage:
    python plot_layout.py results/<run_dir>                  # final tracker_llm layout
    python plot_layout.py results/<run_dir> --cond tracker   # a specific condition
    python plot_layout.py results/<run_dir> --all            # all conditions side by side
"""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import silhouette_score

COLORS = plt.cm.tab10.colors


def final_coords(run: Path, cond: str) -> np.ndarray:
    files = sorted((run / "coords").glob(f"step_*_{cond}.npy"))
    if not files:
        raise SystemExit(f"no coords for condition '{cond}' under {run / 'coords'}")
    return np.load(files[-1])


def panel(ax, pos, true_enc, label_names, title):
    for ci, name in enumerate(label_names):
        mask = [i for i, l in enumerate(true_enc) if l == ci]
        if mask:
            ax.scatter(pos[mask, 0], pos[mask, 1], s=36, alpha=0.8,
                       c=[COLORS[ci % 10]], label=name)
    try:
        title = f"{title}  (silhouette={silhouette_score(pos, true_enc):.3f})"
    except Exception:
        pass
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", help="a results/<run> directory")
    ap.add_argument("--cond", default="tracker_llm",
                    help="condition to plot (default: tracker_llm)")
    ap.add_argument("--all", action="store_true",
                    help="plot every condition side by side")
    args = ap.parse_args()

    run = Path(args.run_dir)
    meta = json.loads((run / "layout_meta.json").read_text())
    true_enc, label_names = meta["true_enc"], meta["label_names"]
    conds = meta.get("conditions", [args.cond]) if args.all else [args.cond]

    fig, axes = plt.subplots(1, len(conds), figsize=(5 * len(conds), 5), squeeze=False)
    for ax, cond in zip(axes[0], conds):
        panel(ax, final_coords(run, cond), true_enc, label_names, cond)
    handles = [mpatches.Patch(color=COLORS[i % 10], label=l)
               for i, l in enumerate(label_names)]
    axes[0, 0].legend(handles=handles, fontsize=8, loc="best")
    fig.suptitle(f"CriterionSI final layout — {run.name}", fontsize=11)
    plt.tight_layout()

    out = run / "final_layout.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"wrote {out} and {out.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
