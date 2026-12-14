import numpy as np

from main import DATA_PATH, RESULTS_DIR
from main.root.root_inspector import get_rootdata
from main.dims_reduction.principal_components import project_to

# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    np.set_printoptions(precision=2, suppress=True)

    # --------------------------------------------------
    # 1. Load data
    # --------------------------------------------------

    X_sig, X_bac, variables = get_rootdata(DATA_PATH)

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
    # 4. Load PCA + Fisher reduced basis
    # --------------------------------------------------

    pca_fisher_basis = np.load(
        RESULTS_DIR / "dims_reduction" / "pca_fisher_basis.npy"
    )

    # --------------------------------------------------
    # 5. Project observations onto the PC
    # --------------------------------------------------

    data_pca = project_to(Y_data,pca_fisher_basis)
    sig_pca  = project_to(Y_sig ,pca_fisher_basis)
    bac_pca  = project_to(Y_bac ,pca_fisher_basis)