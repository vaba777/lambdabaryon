import numpy as np

from main import DATA_PATH, RESULTS_DIR
from main.root.root_inspector import get_rootdata
from main.dims_reduction.principal_components import pca, project_to
from main.dims_reduction.fishers_discriminant import fishers_discriminant, overlap_coefficient

# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    np.set_printoptions(precision=2, suppress=True)

    # --------------------------------------------------
    # 1. Load data
    # --------------------------------------------------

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

    # --------------------------------------------------
    # 5. Project observations onto the PC
    # --------------------------------------------------

    pca_data = project_to(Y_data,principal_components)
    pca_sig  = project_to(Y_sig ,principal_components)
    pca_bac  = project_to(Y_bac ,principal_components)

    # --------------------------------------------------
    # 6. Fisher Linear Discriminant
    # --------------------------------------------------

    fishers_basis = fishers_discriminant(pca_sig,pca_bac)

    fishers_power = fishers_basis**2
    top_idx = np.argsort(fishers_power)[::-1]
    
    print("\nMost discriminating components:")
    for i in top_idx:
        print(f"  - PC {i+1:>2}: {fishers_power[i]*100:>4.1f}%")

    fisher_mask_1d = fishers_power >= 0.01
    fisher_mask = np.outer(fisher_mask_1d,fisher_mask_1d)

    my_new_basis = principal_components[fisher_mask]

    print("my_new_basis.shape:",my_new_basis.shape)

    out_name = RESULTS_DIR / "dims_reduction" / "reduced_basis.npz"

    pca_fisher_basis = np.save(out_name,my_new_basis)

    # --------------------------------------------------
    # 7. Project observations onto Fisher axis
    # --------------------------------------------------

    z_sig = project_to(pca_sig, fishers_basis)
    z_bac = project_to(pca_bac, fishers_basis)

    # --------------------------------------------------
    # 8. Check overlap
    # --------------------------------------------------

    N_bins = 50

    ovl = overlap_coefficient(z_sig, z_bac, N_bins)

    print()
    print(f"Overlap: {ovl*100:.2f}%")