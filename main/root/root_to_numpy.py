"""
This script is the ROOT-data export and visualisation stage of your project. 
It takes a ROOT file containing histograms and ntuples, extracts the data, 
saves it in formats that are easier to use with Python, and generates plots 
for inspection.
"""
# ==================================================
# EXTERNAL LIBRARIES
# ==================================================

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Generate plots without opening graphical windows.

import matplotlib.pyplot as plt
import numpy as np
import uproot

from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm

from main import RESULTS_DIR


# ==================================================
# CONFIGURATION
# ==================================================

# Colours used to distinguish different ntuples in comparison plots.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"]

# Maximum number of rows processed at a time when histogramming
# ntuple variables. This helps control memory consumption.
CHUNK = 2_000_000


# Global Matplotlib settings.
plt.rcParams.update({
    "text.parse_math": False,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e3",
    "axes.axisbelow": True,
})


# ==================================================
# 1. GENERAL HELPER FUNCTIONS
# ==================================================

def safe(name):
    """
    Convert an object path into a filename-safe string.

    Characters other than letters, numbers, underscores,
    dots and hyphens are replaced with underscores.
    """
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")


def save_fig(fig, name, plot_dir, pdf):
    """
    Save a figure both as an individual PNG and as a page
    in the combined PDF.

    The figure is closed afterwards to release memory.
    """
    fig.tight_layout()

    fig.savefig(
        plot_dir / f"{safe(name)}.png",
        dpi=130
    )

    pdf.savefig(fig)
    plt.close(fig)


# ==================================================
# 2. ROOT HISTOGRAM EXTRACTION
# ==================================================

def walk(obj, path, found, skipped):
    """
    Recursively search ROOT objects for histograms.

    Descends into TList, THashList and TObjArray containers.

    Supported histogram types:
        - TH1: one-dimensional histograms
        - TH2: two-dimensional histograms
        - TH3: three-dimensional histograms
        - TProfile: profile histograms

    Histograms are stored in the 'found' dictionary.
    Unsupported objects are recorded in 'skipped'.
    """

    cls = obj.classname

    # If the object is a container, inspect its contents.
    if cls in ("TList", "THashList", "TObjArray"):

        for i, item in enumerate(obj):

            if item is None:
                continue

            # Obtain the object's name.
            try:
                name = item.member("fName")
            except Exception:
                name = f"item{i}"

            # Recursively inspect the contained object.
            walk(
                item,
                f"{path}/{name}",
                found,
                skipped
            )

    # Check whether the object is a supported histogram.
    elif re.match(r"(TH[123][CSILFD]|TProfile$)", cls):

        # Avoid overwriting histograms with repeated names.
        base, n = path, 2

        while path in found:
            path = f"{base}_{n}"
            n += 1

        found[path] = obj

    # Record unsupported ROOT object types.
    else:
        skipped.append(f"{path} ({cls})")


def export_histogram(path, h, store):
    """
    Extract numerical information from a ROOT histogram
    and store it in a dictionary.

    The dictionary will later be saved as a compressed NPZ file.
    """

    ndim = len(h.axes)

    # Bin contents, excluding underflow and overflow.
    store[f"{path}/values"] = h.values()

    # Statistical uncertainties associated with the bins.
    store[f"{path}/errors"] = h.errors()

    # Bin contents including underflow and overflow.
    store[f"{path}/values_with_flow"] = h.values(flow=True)

    # Total number of entries recorded in the ROOT histogram.
    store[f"{path}/entries"] = np.asarray(h.member("fEntries"))

    # Profile histograms also store the number of entries
    # contributing to each bin's mean value.
    if h.classname == "TProfile":
        store[f"{path}/counts"] = h.counts()

    # Save the bin edges and, when available, the axis labels.
    for i, letter in zip(range(ndim), "xyz"):

        axis = h.axis(i)

        store[f"{path}/{letter}edges"] = axis.edges()

        if axis.labels() is not None:
            store[f"{path}/{letter}labels"] = np.array(
                axis.labels(),
                dtype=str
            )


def draw_2d(ax, values, xe, ye, logz):
    """
    Draw a two-dimensional histogram as a colour map.

    Zero-content bins are masked.
    Optionally, use logarithmic colour scaling.
    """

    z = np.ma.masked_where(values == 0, values).T

    positive = values[values > 0]

    norm = (
        LogNorm()
        if logz and positive.size and values.min() >= 0
        else None
    )

    mesh = ax.pcolormesh(
        xe,
        ye,
        z,
        cmap="Blues",
        norm=norm
    )

    ax.grid(False)
    ax.figure.colorbar(mesh, ax=ax)


def plot_histogram(path, h, plot_dir, pdf, log):
    """
    Generate a plot for a ROOT histogram.

    1D histograms: step plots with statistical uncertainties.
    2D histograms: colour maps.
    3D histograms: three two-dimensional projections.
    """

    ndim = len(h.axes)

    values = h.values()

    # Extract bin edges and axis titles.
    edges = [
        h.axis(i).edges()
        for i in range(ndim)
    ]

    titles = [
        h.axis(i).member("fTitle")
        for i in range(ndim)
    ]

    title = h.member("fTitle") or h.member("fName")

    # ROOT 1D histograms also store a y-axis title.
    ylabel = h.member("fYaxis").member("fTitle")

    entries = h.member("fEntries")

    # --------------------------------------------------
    # THREE-DIMENSIONAL HISTOGRAMS
    # --------------------------------------------------

    if ndim == 3:

        # Show the three possible 2D projections.
        fig, axes = plt.subplots(
            1, 3,
            figsize=(15, 4.2)
        )

        for ax, drop in zip(axes, (2, 1, 0)):

            # Select the two dimensions to retain.
            a, b = [
                i for i in range(3)
                if i != drop
            ]

            # Sum over the remaining dimension.
            draw_2d(
                ax,
                values.sum(axis=drop),
                edges[a],
                edges[b],
                log
            )

            ax.set_xlabel(titles[a] or "xyz"[a])
            ax.set_ylabel(titles[b] or "xyz"[b])

        fig.suptitle(
            f"{title}  (entries: {entries:g})"
        )

    # --------------------------------------------------
    # ONE- AND TWO-DIMENSIONAL HISTOGRAMS
    # --------------------------------------------------

    else:

        fig, ax = plt.subplots(figsize=(7, 4.8))

        if ndim == 2:

            draw_2d(
                ax,
                values,
                edges[0],
                edges[1],
                log
            )

            ax.set_ylabel(ylabel or "y")

        else:

            # Calculate the centre of each bin.
            centres = 0.5 * (
                edges[0][1:] + edges[0][:-1]
            )

            errors = h.errors()

            if h.classname == "TProfile":

                # Only plot bins containing entries.
                filled = h.counts() > 0

                ax.errorbar(
                    centres[filled],
                    values[filled],
                    yerr=errors[filled],
                    xerr=(np.diff(edges[0]) / 2)[filled],
                    fmt="o",
                    ms=4,
                    color=COLORS[0]
                )

                ax.set_ylabel(ylabel or "mean")

            else:

                # Draw the histogram as a step plot.
                ax.stairs(
                    values,
                    edges[0],
                    color=COLORS[0],
                    linewidth=1.5
                )

                # Add statistical uncertainty bars.
                filled = values != 0

                ax.errorbar(
                    centres[filled],
                    values[filled],
                    yerr=errors[filled],
                    fmt="none",
                    ecolor=COLORS[0],
                    elinewidth=1
                )

                ax.set_ylabel(ylabel or "bin content")

            # Optionally use a logarithmic y-axis.
            if log and np.any(values > 0):
                ax.set_yscale("log")

        ax.set_xlabel(titles[0] or "x")

        ax.set_title(
            f"{title}  (entries: {entries:g})",
            fontsize=11
        )

    save_fig(fig, path, plot_dir, pdf)


# ==================================================
# 3. ROOT NTUPLE / TREE EXPORT
# ==================================================

def export_tree(path, tree, out_dir, step):
    """
    Export a ROOT tree into a NumPy array without loading
    the complete tree into RAM.

    Only flat numerical branches are retained.

    The output consists of:
        - A memory-mapped .npy array.
        - A JSON file containing the column names.
    """

    # --------------------------------------------------
    # IDENTIFY SUPPORTED BRANCHES
    # --------------------------------------------------

    dtypes = {}

    for name, branch in tree.items():

        # Determine the NumPy data type corresponding to
        # the ROOT branch interpretation.
        dtype = getattr(
            branch.interpretation,
            "to_dtype",
            None
        )

        # Keep only scalar Boolean, integer and floating-point
        # branches.
        if (
            dtype is not None
            and dtype.shape == ()
            and dtype.kind in "biuf"
        ):

            dtypes[name] = dtype

        else:

            print(
                f"  skipping non-flat branch {path}/{name}"
            )

    columns = list(dtypes)

    rows = tree.num_entries

    # Stop if there is nothing to export.
    if not columns or not rows:

        print(f"  {path}: nothing to export")
        return None

    # Determine a common data type for all columns.
    dtype = np.result_type(
        *dtypes.values()
    ).newbyteorder("=")

    # Output filename.
    npy = out_dir / f"{safe(path)}.npy"

    print(
        f"{path}: {rows:,} rows x {len(columns)} columns "
        f"-> {npy} "
        f"({rows * len(columns) * dtype.itemsize / 1e9:.2f} GB)"
    )

    # --------------------------------------------------
    # ALLOCATE MEMORY-MAPPED OUTPUT ARRAY
    # --------------------------------------------------

    # Create the output array directly on disk.
    #
    # Fortran order stores each column contiguously,
    # making subsequent column-wise reads efficient.
    out = np.lib.format.open_memmap(
        npy,
        mode="w+",
        dtype=dtype,
        shape=(rows, len(columns)),
        fortran_order=True
    )

    # --------------------------------------------------
    # READ TREE IN CHUNKS
    # --------------------------------------------------

    start = 0

    for chunk in tree.iterate(
        columns,
        step_size=step,
        library="np"
    ):

        # Determine the row range corresponding to this chunk.
        stop = start + len(chunk[columns[0]])

        # Copy each branch into its corresponding output column.
        for j, name in enumerate(columns):

            out[start:stop, j] = chunk[name]

        start = stop

        print(
            f"  {stop:,} / {rows:,}",
            end="\r"
        )

    print()

    # Verify that all entries have been exported.
    assert start == rows, (
        f"read {start} rows, expected {rows}"
    )

    # Ensure all data are written to disk.
    out.flush()

    # Save the column names in their corresponding order.
    (
        out_dir / f"{safe(path)}_columns.json"
    ).write_text(
        json.dumps(columns, indent=1)
    )

    return out, columns


# ==================================================
# 4. DETERMINE COMMON HISTOGRAM BIN EDGES
# ==================================================

def common_edges(samples, bins, full_range):
    """
    Determine common bin edges for the same variable
    across multiple ROOT trees.

    This ensures that their distributions can be compared
    using identical histogram binning.
    """

    # Remove NaN and infinite values.
    samples = [
        s[np.isfinite(s)]
        for s in samples
    ]

    # Discard empty samples.
    samples = [
        s for s in samples
        if s.size
    ]

    if not samples:
        return np.linspace(0, 1, bins + 1)

    # Use the full range or the 0.1-99.9% quantile range.
    q = (0, 1) if full_range else (0.001, 0.999)

    lo = min(
        float(np.quantile(s, q[0]))
        for s in samples
    )

    hi = max(
        float(np.quantile(s, q[1]))
        for s in samples
    )

    # Check whether all values are integers.
    integers = all(
        np.all(s == np.round(s))
        for s in samples
    )

    # For integer variables with a sufficiently small range,
    # centre the bins on integer values.
    if integers and hi - lo <= bins:

        return np.arange(
            np.floor(lo) - 0.5,
            np.ceil(hi) + 1.0
        )

    # Handle variables with identical values.
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5

    # Otherwise, use equally spaced bin edges.
    return np.linspace(
        lo,
        hi,
        bins + 1
    )


# ==================================================
# 5. PLOT AND COMPARE NTUPLE VARIABLES
# ==================================================

def plot_trees(trees, plot_dir, pdf, store, bins, log, full_range):
    """
    Generate one comparison histogram for each variable
    appearing in the exported ROOT trees.

    The same variable is plotted across all trees
    using common bin edges.
    """

    # Collect unique variable names from all trees.
    variables = list(dict.fromkeys(
        c
        for _, cols in trees.values()
        for c in cols
    ))

    # Process each variable independently.
    for var in variables:

        # Extract the corresponding column from every tree
        # containing this variable.
        cols = {
            p: data[:, c.index(var)]
            for p, (data, c) in trees.items()
            if var in c
        }

        # --------------------------------------------------
        # DETERMINE COMMON BIN EDGES
        # --------------------------------------------------

        # Use a subsample to estimate the range, unless
        # the full range was explicitly requested.
        samples = [
            np.asarray(
                x if full_range else
                x[::max(1, len(x) // 1_000_000)],
                dtype=float
            )
            for x in cols.values()
        ]

        edges = common_edges(
            samples,
            bins,
            full_range
        )

        # Store the bin edges.
        store[f"{var}/edges"] = edges

        # Calculate bin centres.
        centres = 0.5 * (
            edges[1:] + edges[:-1]
        )

        fig, ax = plt.subplots(figsize=(7, 4.8))

        # --------------------------------------------------
        # CALCULATE HISTOGRAMS FOR EACH TREE
        # --------------------------------------------------

        for path, x in cols.items():

            # Accumulate bin counts over all chunks.
            counts = np.zeros(
                len(edges) - 1,
                dtype=np.int64
            )

            under = 0
            over = 0
            nonfinite = 0

            for i in range(0, len(x), CHUNK):

                part = np.asarray(
                    x[i:i + CHUNK],
                    dtype=float
                )

                # Keep only finite values.
                finite = part[np.isfinite(part)]

                nonfinite += part.size - finite.size

                # Count entries outside the histogram range.
                under += int(
                    np.sum(finite < edges[0])
                )

                over += int(
                    np.sum(finite > edges[-1])
                )

                # Add this chunk's histogram to the total.
                counts += np.histogram(
                    finite,
                    edges
                )[0]

            # Save histogram information for later analysis.
            for key, val in (
                ("counts", counts),
                ("underflow", under),
                ("overflow", over),
                ("nonfinite", nonfinite)
            ):

                store[f"{var}/{path}/{key}"] = np.asarray(val)

            # Select a colour for this tree.
            color = COLORS[
                list(trees).index(path) % len(COLORS)
            ]

            # Normalise by the total number of entries.
            frac = counts / len(x)

            label = (
                f"{path.split('/')[-1]} "
                f"(N={len(x):,}; outside range: {under + over:,})"
            )

            # Draw the histogram.
            ax.stairs(
                frac,
                edges,
                color=color,
                linewidth=1.5,
                label=label
            )

            # Approximate Poisson uncertainties.
            ax.errorbar(
                centres[counts > 0],
                frac[counts > 0],
                yerr=(
                    np.sqrt(counts[counts > 0]) / len(x)
                ),
                fmt="none",
                ecolor=color,
                elinewidth=1
            )

        # Optionally use a logarithmic y-axis.
        if log:
            ax.set_yscale("log")

        ax.set_xlabel(var)
        ax.set_ylabel("fraction of entries per bin")

        ax.set_title(
            var,
            fontsize=11,
            pad=44
        )

        ax.legend(
            loc="lower left",
            bbox_to_anchor=(0, 1.0),
            frameon=False,
            fontsize=8
        )

        save_fig(
            fig,
            f"ntuple_{var}",
            plot_dir,
            pdf
        )


# ==================================================
# 6. MAIN FUNCTION
# ==================================================

def main():

    # --------------------------------------------------
    # COMMAND-LINE ARGUMENTS
    # --------------------------------------------------

    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    # ROOT file to process.
    ap.add_argument("rootfile")

    # Output directory.
    ap.add_argument(
        "-o",
        "--outdir",
        default=str(RESULTS_DIR / "root_export")
    )

    # Number of bins for ntuple-variable histograms.
    ap.add_argument(
        "--bins",
        type=int,
        default=60,
        help="bins for ntuple variables"
    )

    # Use logarithmic y-axis and colour scale.
    ap.add_argument(
        "--logy",
        action="store_true",
        help="log y (and colour) scale"
    )

    # Use the full data range instead of the 0.1-99.9% quantiles.
    ap.add_argument(
        "--full-range",
        action="store_true",
        help="ntuple axes span min to max, not the 0.1-99.9%% quantiles"
    )

    # Chunk size when reading ROOT trees.
    ap.add_argument(
        "--step",
        default="100 MB",
        help="chunk size for reading trees"
    )

    # Skip ntuples and only process stored histograms.
    ap.add_argument(
        "--no-ntuples",
        action="store_true",
        help="only process the stored histograms"
    )

    args = ap.parse_args()

    # --------------------------------------------------
    # CREATE OUTPUT DIRECTORIES
    # --------------------------------------------------

    out_dir = Path(args.outdir)
    plot_dir = out_dir / "plots"

    plot_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Dictionaries used to store the extracted information.
    found = {}
    skipped = []
    trees = {}
    hist_store = {}
    tree_store = {}

    # --------------------------------------------------
    # OPEN ROOT FILE AND PROCESS ITS OBJECTS
    # --------------------------------------------------

    with (
        uproot.open(args.rootfile) as f,
        PdfPages(out_dir / "all_plots.pdf") as pdf
    ):

        # Iterate over the top-level ROOT objects.
        for key, cls in f.classnames(cycle=False).items():

            # Skip directories at this level.
            if cls.startswith("TDirectory"):
                continue

            # Process ROOT trees and ntuples.
            if cls in ("TTree", "TNtuple", "TNtupleD"):

                if not args.no_ntuples:

                    result = export_tree(
                        key,
                        f[key],
                        out_dir,
                        args.step
                    )

                    if result:
                        trees[key] = result

                continue

            # Search other objects for stored histograms.
            try:

                walk(
                    f[key],
                    key,
                    found,
                    skipped
                )

            except Exception as err:

                skipped.append(
                    f"{key} ({cls}): {err}"
                )

        # --------------------------------------------------
        # EXPORT AND PLOT ROOT HISTOGRAMS
        # --------------------------------------------------

        for path, h in found.items():

            export_histogram(
                path,
                h,
                hist_store
            )

            plot_histogram(
                path,
                h,
                plot_dir,
                pdf,
                args.logy
            )

            print(
                f"histogram {path}  "
                f"{h.classname}  "
                f"shape={h.values().shape}"
            )

        # Save all extracted ROOT histogram information.
        np.savez_compressed(
            out_dir / "histograms.npz",
            **hist_store
        )

        # --------------------------------------------------
        # EXPORT AND PLOT NTUPLE HISTOGRAMS
        # --------------------------------------------------

        if trees:

            print("plotting ntuple variables ...")

            plot_trees(
                trees,
                plot_dir,
                pdf,
                tree_store,
                args.bins,
                args.logy,
                args.full_range
            )

            # Save the ntuple comparison histogram information.
            np.savez_compressed(
                out_dir / "ntuple_histograms.npz",
                **tree_store
            )

    # --------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------

    print(
        f"\n{len(found)} stored histograms, "
        f"{len(trees)} ntuples/trees -> {out_dir}/"
    )

    if skipped:

        print(
            "Not processed (unsupported type):",
            *skipped,
            sep="\n  "
        )


# Execute main() only when this file is run directly.
if __name__ == "__main__":
    main()
