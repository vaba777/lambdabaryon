import numpy as np

from main import RESULTS_DIR
from main.dims_reduction.principal_components import pca, project_to
from main.dims_reduction.fishers_discriminant import fishers_discriminant, overlap_coefficient

np.set_printoptions(precision=2, suppress=True)

# --------------------------------------------------
# 1. Load data
# --------------------------------------------------

from main import DATA_PATH, FIGS_DIR
from main.root.root_inspector import get_rootdata

X_sig, X_bac, variables = get_rootdata(DATA_PATH)

n_vars = len(variables)
n_sig = len(X_sig)
n_bac = len(X_bac)

print()
print(f"Load data")
print("-"*34)
print(f"Variables:               {n_vars:>9}")
print(f"Signal observations:     {n_sig:>9}")
print(f"Background observations: {n_bac:>9}")

# --------------------------------------------------
# 2. Background subsampling
# --------------------------------------------------

#rng = np.random.default_rng(seed=42)

#X_bac = X_bac[rng.choice(n_bac, size=n_bac, replace=False)]

# --------------------------------------------------
# 3. Normalize data
# --------------------------------------------------

X_data = np.concatenate([X_sig,X_bac])

mean = X_data.mean(axis=0)
std = X_data.std(axis=0)

Y_data = (X_data-mean)/std

Y_sig = Y_data[:len(X_sig)]
Y_bac = Y_data[len(X_sig):]

# --------------------------------------------------
# 4. Principal Component Analysis
# --------------------------------------------------

n_components = Y_data.shape[1]

mean, components_variances, principal_components = pca(Y_sig)

explained_var = components_variances / components_variances.sum()

print("\nComponents explained variance:")
for i,var in enumerate(explained_var):
    print(f"  - PC {i+1:>2}: {var*100:>4.1f}%")

my_components = principal_components[:,:n_components]

# --------------------------------------------------
# 5. Project observations onto the PC
# --------------------------------------------------

pca_data = project_to(Y_data,my_components)
pca_sig  = project_to(Y_sig ,my_components)
pca_bac  = project_to(Y_bac ,my_components)

print("\npca_data.shape:",pca_data.shape)

# --------------------------------------------------
# 6. Fisher Linear Discriminant
# --------------------------------------------------

fishers_direction = fishers_discriminant(pca_sig,pca_bac)

fishers_power = fishers_direction**2
top_idx = np.argsort(fishers_power)[::-1]

print("\nMost discriminating components:")
for i in top_idx:
    print(f"  - PC {i+1:>2}: {fishers_power[i]*100:>4.1f}%")

fisher_mask = fishers_power >= 0.01

my_new_basis = principal_components[:,fisher_mask]

print("\nmy_new_basis.shape:",my_new_basis.shape)

out_dir = RESULTS_DIR / "dims_reduction"

out_dir.mkdir(parents=True, exist_ok=True)

np.save(out_dir / "pca_fisher_basis.npy", my_new_basis)

# --------------------------------------------------
# 7. Project observations onto Fisher axis
# --------------------------------------------------

z_sig = project_to(pca_sig, fishers_direction)
z_bac = project_to(pca_bac, fishers_direction)

print("\nz_sig.shape:",z_sig.shape)

# --------------------------------------------------
# 8. Check overlap
# --------------------------------------------------

N_bins = 500

ovl = overlap_coefficient(z_sig, z_bac, N_bins)

print()
print(f"Overlap: {ovl*100:.2f}%")

# --------------------------------------------------
# PLOTTING
# --------------------------------------------------

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# --------------------------------------------------
# 9. Plot Fisher discriminant projection
# --------------------------------------------------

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
    f"Overlap = {ovl*100:.1f}%\nPCA components = {n_components}",
    transform=plt.gca().transAxes,
    ha="right",
    va="top",
    fontsize=12,
    bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray")
)

plt.xlim((-5,20))

plt.legend()
plt.tight_layout()

out_name = FIGS_DIR / "dims_reduction" / "fischer_plus_pca_distribution.png"
fig.savefig(out_name,dpi=300)

plt.show()

# --------------------------------------------------
# 10. Plot the three most discriminating PCA components
# --------------------------------------------------

top3_idx = np.argsort(fishers_power)[-3:][::-1]

# Subsample background for visualization
rng = np.random.default_rng(seed=42)

bac_idx = rng.choice(n_bac, size=n_sig, replace=False)

# Create 3D figure
fig = plt.figure(figsize=(11, 8))
ax = fig.add_subplot(111, projection="3d")

# Background
ax.scatter(
    pca_bac[bac_idx, top3_idx[0]],
    pca_bac[bac_idx, top3_idx[1]],
    pca_bac[bac_idx, top3_idx[2]],
    s=8,
    alpha=0.8,
    label="Background"
)

# Signal
ax.scatter(
    pca_sig[:, top3_idx[0]],
    pca_sig[:, top3_idx[1]],
    pca_sig[:, top3_idx[2]],
    s=8,
    alpha=0.8,
    label="Signal"
)

# Labels
ax.set_xlabel(f"PC {top3_idx[0]+1}")
ax.set_ylabel(f"PC {top3_idx[1]+1}")
ax.set_zlabel(f"PC {top3_idx[2]+1}")

ax.set_title("Three most discriminating PCA components")

ax.legend()
plt.tight_layout()

out_name = FIGS_DIR / "dims_reduction" / "fischer_top3_components_3d.png"
fig.savefig(out_name, dpi=300)

plt.show()

# --------------------------------------------------
# 11. Pair plot of the most discriminating directions
# --------------------------------------------------

n_plot = 6

# Select the most discriminating directions
top_idx = np.argsort(fishers_power)[::-1][:n_plot]

# Subsample both classes for visualization
rng = np.random.default_rng(seed=42)

n_plot_sig = n_sig#min(20_000, n_sig)
n_plot_bac = n_sig#min(20_000, n_bac)

sig_idx = rng.choice(n_sig, size=n_plot_sig, replace=False)
bac_idx = rng.choice(n_bac, size=n_plot_bac, replace=False)

# Extract selected directions
X_plot = np.vstack([
    pca_sig[sig_idx][:, top_idx],
    pca_bac[bac_idx][:, top_idx]
])

labels = np.concatenate([
    np.full(n_plot_sig, "Signal"),
    np.full(n_plot_bac, "Background")
])

columns = [f"Direction {i+1}" for i in top_idx]

df = pd.DataFrame(X_plot, columns=columns)
df["Class"] = labels

# Generate pair plot
g = sns.PairGrid(
    df,
    vars=columns,
    hue="Class",
    corner=True,
    diag_sharey=False
)

# Diagonal: normalized distributions
g.map_diag(
    sns.histplot,
    stat="density",
    common_norm=False,
    alpha=0.5
)

# Lower triangle: scatter plots
g.map_lower(
    sns.scatterplot,
    alpha=0.2,
    s=8,
    edgecolor=None
)

g.add_legend()

g.figure.suptitle(
    f"Signal and background in the {n_plot} most discriminating directions",
    y=1.02
)

out_name = FIGS_DIR / "dims_reduction" / "fischer_top6_pairplot.png"
g.savefig(out_name, dpi=300, bbox_inches="tight")

plt.show()
