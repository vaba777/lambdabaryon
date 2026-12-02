#!/usr/bin/env python3
"""Show the 4-bin confusion-matrix histograms as annotated 2x2 grids.

Run after the export script, from the same folder:
    python plot_confusion.py
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

path = sys.argv[1] if len(sys.argv) > 1 else "root_export/histograms.npz"
data = np.load(path)

names = sorted(k[:-len("/values")] for k in data.files
               if "ConfusionMatrix" in k and k.endswith("/values"))
if not names:
    sys.exit(f"No confusion-matrix histograms found in {path}")

fig, axes = plt.subplots(1, len(names), figsize=(4 * len(names), 4.2),
                         squeeze=False, layout="constrained")

for ax, name in zip(axes[0], names):
    values = data[f"{name}/values"]
    flow = data[f"{name}/values_with_flow"]
    edges = data[f"{name}/xedges"]
    short = name.split("/")[-1]
    if f"{name}/xlabels" in data.files:
        labels = [str(x) for x in data[f"{name}/xlabels"]]
    else:
        labels = [f"bin {i + 1}" for i in range(len(values))]

    print(f"\n{short}")
    for label, lo, hi, v in zip(labels, edges[:-1], edges[1:], values):
        print(f"  {label:>8}  [{lo:g}, {hi:g})  {v:,.10g}")
    print(f"  underflow {flow[0]:g}, overflow {flow[-1]:g}")

    ax.set_title(short.replace("fHist", ""), fontsize=9)
    if values.size != 4:
        ax.text(0.5, 0.5, f"{values.size} bins, expected 4", ha="center")
        ax.axis("off")
        continue

    grid = values.reshape(2, 2)  # bins 1,2 on the top row; bins 3,4 below
    positive = values[values > 0]
    # log colour scale, so that small counts stay distinguishable
    vmin = positive.min() if positive.size else 1
    vmax = max(positive.max() if positive.size else 10, vmin * 10)
    norm = LogNorm(vmin=vmin, vmax=vmax)
    ax.imshow(np.clip(grid, vmin, None), cmap="Blues", norm=norm)
    total = values.sum()
    for i, v in enumerate(values):
        row, col = divmod(i, 2)
        share = f"\n{v / total:.3%}" if total else ""
        dark = v > 0 and norm(v) > 0.6
        ax.text(col, row, f"{labels[i]}\n{v:,.10g}{share}", ha="center",
                va="center", color="white" if dark else "black", fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

out = path.replace("histograms.npz", "confusion_matrices.png")
if out == path:
    out = "confusion_matrices.png"
fig.savefig(out, dpi=150)
print(f"\nSaved {out}")