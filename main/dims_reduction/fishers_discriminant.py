
import numpy as np

# --------------------------------------------------
# FUNCTIONS
# --------------------------------------------------

def fishers_discriminant(X_sig,X_bac):
    """
    Performs Fisher's Linear Discriminant Analysis (LDA).

    Parameters
    ----------
    X_sig : numpy.ndarray, shape (N_sig, D)
        Signal data, where N_sig is the number of signal observations
        (rows) and D is the number of variables (columns).

    X_bac : numpy.ndarray, shape (N_bac, D)
        Background data, where N_bac is the number of background
        observations (rows) and D is the number of variables (columns).

    Notes
    -----
    Both datasets must contain the same variables, in the same order.
    """
    n_vars = X_sig.shape[1]

    # Class means
    mu_sig = X_sig.mean(axis=0)
    mu_bac = X_bac.mean(axis=0)

    # Centered & normalized observations
    Y_sig = X_sig - mu_sig
    Y_bac = X_bac - mu_bac

    # Within-class scatter matrix
    S_W = Y_sig.T @ Y_sig + Y_bac.T @ Y_bac

    # Regularization
    lambda_reg = 1e-6 * np.trace(S_W) / n_vars
    S_W += lambda_reg * np.eye(n_vars)

    # Fisher discriminant direction
    W = np.linalg.solve(S_W, mu_sig - mu_bac)

    # Normalize
    W /= np.linalg.norm(W)

    return W


def overlap_coefficient(z_sig, z_bac, bins=100):

    # Common histogram bins
    bin_edges = np.histogram_bin_edges(
        np.concatenate([z_sig, z_bac]),
        bins=bins
    )

    # Independently normalized distributions
    hist_sig, _ = np.histogram(
        z_sig, bins=bin_edges, density=True
    )

    hist_bac, _ = np.histogram(
        z_bac, bins=bin_edges, density=True
    )

    # Bin widths
    bin_widths = np.diff(bin_edges)

    # Integrate the minimum of both distributions
    overlap = np.sum(
        np.minimum(hist_sig, hist_bac) * bin_widths
    )

    return overlap


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    # --------------------------------------------------
    # 1. Load data
    # --------------------------------------------------

    from main.dims_reduction import DATA_PATH, FIGS_DIR
    from main.dims_reduction.root_inspector import get_rootdata

    X_sig, X_bac, variables = get_rootdata(DATA_PATH)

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
    # 3. Fisher Linear Discriminant
    # --------------------------------------------------

    W = fishers_discriminant(X_sig,X_bac)

    print("\nDiscriminant direction:")
    print(W)

    # --------------------------------------------------
    # 4. Project observations onto Fisher axis
    # --------------------------------------------------

    z_sig = X_sig @ W
    z_bac = X_bac @ W

    # --------------------------------------------------
    # 5. Check overlap
    # --------------------------------------------------

    N_bins = 750

    ovl = overlap_coefficient(z_sig, z_bac, N_bins)

    print()
    print(f"Overlap: {ovl*100:.2f}%")

    # --------------------------------------------------
    # 6. Plot Fisher discriminant projection
    # --------------------------------------------------

    import matplotlib.pyplot as plt

    bins = np.histogram_bin_edges(
        np.concatenate((z_sig, z_bac)),
        bins=N_bins
    )

    fig = plt.figure(figsize=(10, 6))

    plt.hist(
        z_sig,
        bins=bins,
        density=True,
        alpha=0.6,
        label="Signal"
    )

    plt.hist(
        z_bac,
        bins=bins,
        density=True,
        alpha=0.6,
        label="Background"
    )

    plt.xlabel(r"$W^T X$")
    plt.ylabel("Probability density")
    plt.title("Fisher Linear Discriminant")
    
    # Add OVL annotation
    plt.text(
        0.97, 0.95,
        f"Signal-Background overlap = {ovl*100:.1f}%",
        transform=plt.gca().transAxes,
        ha="right",
        va="top",
        fontsize=12,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray")
    )

    plt.legend()
    plt.tight_layout()
    
    plt.show()

    out_name = FIGS_DIR / f"results/fischers_distribution.png"

    #fig.savefig(out_name,dpi=300)
