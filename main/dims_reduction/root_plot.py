
import uproot
import numpy as np
import matplotlib.pyplot as plt

from main.dims_reduction import DATA_PATH, FIGS_DIR


# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

with uproot.open(DATA_PATH) as root_file:

    signal = root_file["Lbtask/fNtupleLambdabUPG"]
    background = root_file["Lbtask/fNtupleLambdabUPGBackground"]

    variables = signal.keys()

    X_sig = np.column_stack([
        signal[var].array(library="np")
        for var in variables
    ])

    X_bac = np.column_stack([
        background[var].array(library="np")
        for var in variables
    ])


n_vars = len(variables)
n_sig = len(X_sig)
n_bac = len(X_bac)

print(f"Variables:               {n_vars:>9}")
print(f"Signal observations:     {n_sig:>9}")
print(f"Background observations: {n_bac:>9}")


# --------------------------------------------------
# 2. Background subsampling
# --------------------------------------------------

rng = np.random.default_rng(seed=42)

X_bac = X_bac[rng.choice(n_bac, size=n_bac // 4, replace=False)]

# --------------------------------------------------
# 3. Plot original feature distributions
# --------------------------------------------------

for i, var in enumerate(variables):

    # Common bin edges for both classes
    bins = np.histogram_bin_edges(
        np.concatenate((X_sig[:, i], X_bac[:, i])),
        bins=100
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.hist(
        X_sig[:, i],
        bins=bins,
        density=True,
        alpha=0.6,
        label="Signal"
    )

    ax.hist(
        X_bac[:, i],
        bins=bins,
        density=True,
        alpha=0.6,
        label="Background"
    )

    ax.set_xlabel(var)
    ax.set_ylabel("Probability density")
    ax.set_title(f"Distribution of {var}")
    ax.legend()

    fig.tight_layout()

    # Save figure
    outname = FIGS_DIR / f"data/{var}_distribution_original.png"
    fig.savefig(outname, dpi=300, bbox_inches="tight")

    plt.show()
    plt.close(fig)