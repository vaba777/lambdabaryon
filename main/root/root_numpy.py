


import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import uproot
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm

COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]  # one per ntuple
CHUNK = 2_000_000  # rows histogrammed at a time
RAW_DIR = Path("main/data/raw")  # relative to the project root

plt.rcParams.update({
    "text.parse_math": False,  # show ROOT titles literally
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e6e6e3", "axes.axisbelow": True,
})


def safe(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def save_fig(fig, name, plot_dir, pdf):
    fig.tight_layout()
    fig.savefig(plot_dir / f"{safe(name)}.png", dpi=130)
    pdf.savefig(fig)
    plt.close(fig)


# ---------------------------------------------------------------- histograms
def walk(obj, path, found, skipped):
    """Collect histograms, descending into TList / TObjArray containers."""
    cls = obj.classname
    if cls in ("TList", "THashList", "TObjArray"):
        for i, item in enumerate(obj):
            if item is None:
                continue
            try:
                name = item.member("fName")
            except Exception:
                name = f"item{i}"
            walk(item, f"{path}/{name}", found, skipped)
    elif re.match(r"(TH[123][CSILFD]|TProfile$)", cls):
        base, n = path, 2
        while path in found:  # lists may contain repeated names
            path, n = f"{base}_{n}", n + 1
        found[path] = obj
    else:
        skipped.append(f"{path} ({cls})")


def export_histogram(path, h, store):
    ndim = len(h.axes)
    store[f"{path}/values"] = h.values()
    store[f"{path}/errors"] = h.errors()
    store[f"{path}/values_with_flow"] = h.values(flow=True)
    store[f"{path}/entries"] = np.asarray(h.member("fEntries"))
    if h.classname == "TProfile":  # values = mean of y in each x bin
        store[f"{path}/counts"] = h.counts()
    for i, letter in zip(range(ndim), "xyz"):
        axis = h.axis(i)
        store[f"{path}/{letter}edges"] = axis.edges()
        if axis.labels() is not None:
            store[f"{path}/{letter}labels"] = np.array(axis.labels(), dtype=str)


def draw_2d(ax, values, xe, ye, logz):
    z = np.ma.masked_where(values == 0, values).T
    positive = values[values > 0]
    norm = LogNorm() if logz and positive.size and values.min() >= 0 else None
    mesh = ax.pcolormesh(xe, ye, z, cmap="Blues", norm=norm)
    ax.grid(False)
    ax.figure.colorbar(mesh, ax=ax)


def plot_histogram(path, h, plot_dir, pdf, log):
    ndim = len(h.axes)
    values = h.values()
    edges = [h.axis(i).edges() for i in range(ndim)]
    titles = [h.axis(i).member("fTitle") for i in range(ndim)]
    title = h.member("fTitle") or h.member("fName")
    # a 1D histogram still stores a y axis, which carries the y label
    ylabel = h.member("fYaxis").member("fTitle")
    entries = h.member("fEntries")

    if ndim == 3:  # show the three 2D projections
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
        for ax, drop in zip(axes, (2, 1, 0)):
            a, b = [i for i in range(3) if i != drop]
            draw_2d(ax, values.sum(axis=drop), edges[a], edges[b], log)
            ax.set_xlabel(titles[a] or "xyz"[a])
            ax.set_ylabel(titles[b] or "xyz"[b])
        fig.suptitle(f"{title}  (entries: {entries:g})")
    else:
        fig, ax = plt.subplots(figsize=(7, 4.8))
        if ndim == 2:
            draw_2d(ax, values, edges[0], edges[1], log)
            ax.set_ylabel(ylabel or "y")
        else:
            centres = 0.5 * (edges[0][1:] + edges[0][:-1])
            errors = h.errors()
            if h.classname == "TProfile":
                filled = h.counts() > 0
                ax.errorbar(centres[filled], values[filled], yerr=errors[filled],
                            xerr=(np.diff(edges[0]) / 2)[filled],
                            fmt="o", ms=4, color=COLORS[0])
                ax.set_ylabel(ylabel or "mean")
            else:
                ax.stairs(values, edges[0], color=COLORS[0], linewidth=1.5)
                filled = values != 0
                ax.errorbar(centres[filled], values[filled], yerr=errors[filled],
                            fmt="none", ecolor=COLORS[0], elinewidth=1)
                ax.set_ylabel(ylabel or "bin content")
            if log and np.any(values > 0):
                ax.set_yscale("log")
        ax.set_xlabel(titles[0] or "x")
        ax.set_title(f"{title}  (entries: {entries:g})", fontsize=11)
    save_fig(fig, path, plot_dir, pdf)


# ---------------------------------------------------------------- ntuples
def export_tree(path, tree, out_dir, step):
    """Write a tree to a (rows, columns) .npy file without loading it all."""
    dtypes = {}
    for name, branch in tree.items():
        dtype = getattr(branch.interpretation, "to_dtype", None)
        if dtype is not None and dtype.shape == () and dtype.kind in "biuf":
            dtypes[name] = dtype
        else:
            print(f"  skipping non-flat branch {path}/{name}")
    columns = list(dtypes)
    rows = tree.num_entries
    if not columns or not rows:
        print(f"  {path}: nothing to export")
        return None
    dtype = np.result_type(*dtypes.values()).newbyteorder("=")
    npy = out_dir / f"{safe(path)}.npy"
    print(f"{path}: {rows:,} rows x {len(columns)} columns -> {npy} "
          f"({rows * len(columns) * dtype.itemsize / 1e9:.2f} GB)")
    # Fortran order keeps each column contiguous, so column reads are fast
    out = np.lib.format.open_memmap(npy, mode="w+", dtype=dtype,
                                    shape=(rows, len(columns)), fortran_order=True)
    start = 0
    for chunk in tree.iterate(columns, step_size=step, library="np"):
        stop = start + len(chunk[columns[0]])
        for j, name in enumerate(columns):
            out[start:stop, j] = chunk[name]
        start = stop
        print(f"  {stop:,} / {rows:,}", end="\r")
    print()
    assert start == rows, f"read {start} rows, expected {rows}"
    out.flush()
    (out_dir / f"{safe(path)}_columns.json").write_text(json.dumps(columns, indent=1))
    return out, columns


def common_edges(samples, bins, full_range):
    """One binning shared by all trees, so that shapes are comparable."""
    samples = [s[np.isfinite(s)] for s in samples]
    samples = [s for s in samples if s.size]
    if not samples:
        return np.linspace(0, 1, bins + 1)
    q = (0, 1) if full_range else (0.001, 0.999)
    lo = min(float(np.quantile(s, q[0])) for s in samples)
    hi = max(float(np.quantile(s, q[1])) for s in samples)
    integers = all(np.all(s == np.round(s)) for s in samples)
    if integers and hi - lo <= bins:
        return np.arange(np.floor(lo) - 0.5, np.ceil(hi) + 1.0)
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5
    return np.linspace(lo, hi, bins + 1)


def plot_trees(trees, plot_dir, pdf, store, bins, log, full_range):
    variables = list(dict.fromkeys(c for _, cols in trees.values() for c in cols))
    for var in variables:
        cols = {p: data[:, c.index(var)] for p, (data, c) in trees.items() if var in c}
        # range from at most ~1M evenly spaced rows (all rows with --full-range)
        samples = [np.asarray(x if full_range else x[::max(1, len(x) // 1_000_000)],
                              dtype=float) for x in cols.values()]
        edges = common_edges(samples, bins, full_range)
        store[f"{var}/edges"] = edges
        centres = 0.5 * (edges[1:] + edges[:-1])
        fig, ax = plt.subplots(figsize=(7, 4.8))
        for path, x in cols.items():
            counts = np.zeros(len(edges) - 1, dtype=np.int64)
            under = over = nonfinite = 0
            for i in range(0, len(x), CHUNK):
                part = np.asarray(x[i:i + CHUNK], dtype=float)
                finite = part[np.isfinite(part)]
                nonfinite += part.size - finite.size
                under += int(np.sum(finite < edges[0]))
                over += int(np.sum(finite > edges[-1]))
                counts += np.histogram(finite, edges)[0]
            for key, val in (("counts", counts), ("underflow", under),
                             ("overflow", over), ("nonfinite", nonfinite)):
                store[f"{var}/{path}/{key}"] = np.asarray(val)
            color = COLORS[list(trees).index(path) % len(COLORS)]
            frac = counts / len(x)
            label = f"{path.split('/')[-1]} (N={len(x):,}; outside range: {under + over:,})"
            ax.stairs(frac, edges, color=color, linewidth=1.5, label=label)
            ax.errorbar(centres[counts > 0], frac[counts > 0],
                        yerr=np.sqrt(counts[counts > 0]) / len(x),
                        fmt="none", ecolor=color, elinewidth=1)
        if log:
            ax.set_yscale("log")
        ax.set_xlabel(var)
        ax.set_ylabel("fraction of entries per bin")
        ax.set_title(var, fontsize=11, pad=44)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8)
        save_fig(fig, f"ntuple_{var}", plot_dir, pdf)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rootfile", help=f"file name inside {RAW_DIR}")
    ap.add_argument("-o", "--outdir", default="main/data/preprocessed")
    ap.add_argument("--figdir", default="figures/root/valentin")
    ap.add_argument("--bins", type=int, default=60, help="bins for ntuple variables")
    ap.add_argument("--logy", action="store_true", help="log y (and colour) scale")
    ap.add_argument("--full-range", action="store_true",
                    help="ntuple axes span min to max, not the 0.1-99.9%% quantiles")
    ap.add_argument("--step", default="100 MB", help="chunk size for reading trees")
    ap.add_argument("--no-ntuples", action="store_true",
                    help="only process the stored histograms")
    args = ap.parse_args()
    rootfile = RAW_DIR / args.rootfile
    if not rootfile.is_file():
        ap.error(f"file not found: {rootfile}")

    out_dir = Path(args.outdir)
    fig_dir = Path(args.figdir)
    plot_dir = fig_dir / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    found, skipped, trees, hist_store, tree_store = {}, [], {}, {}, {}
    with uproot.open(rootfile) as f, PdfPages(fig_dir / "all_plots.pdf") as pdf:
        for key, cls in f.classnames(cycle=False).items():
            if cls.startswith("TDirectory"):
                continue
            if cls in ("TTree", "TNtuple", "TNtupleD"):
                if not args.no_ntuples:
                    result = export_tree(key, f[key], out_dir, args.step)
                    if result:
                        trees[key] = result
                continue
            try:
                walk(f[key], key, found, skipped)
            except Exception as err:
                skipped.append(f"{key} ({cls}): {err}")

        for path, h in found.items():
            export_histogram(path, h, hist_store)
            plot_histogram(path, h, plot_dir, pdf, args.logy)
            print(f"histogram {path}  {h.classname}  shape={h.values().shape}")
        np.savez_compressed(out_dir / "histograms.npz", **hist_store)

        if trees:
            print("plotting ntuple variables ...")
            plot_trees(trees, plot_dir, pdf, tree_store, args.bins, args.logy,
                       args.full_range)
            np.savez_compressed(out_dir / "ntuple_histograms.npz", **tree_store)

    print(f"\n{len(found)} stored histograms, {len(trees)} ntuples/trees -> "
      f"data: {out_dir}/, figures: {fig_dir}/")
    if skipped:
        print("Not processed (unsupported type):", *skipped, sep="\n  ")


if __name__ == "__main__":
    main()