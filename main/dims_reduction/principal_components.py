import numpy as np

# --------------------------------------------------
# FUNCTIONS
# --------------------------------------------------

def pca(X_data):
    """
    Performs Principal Component Analysis (PCA).

    Parameters
    ----------
    X_data : numpy.ndarray, shape (N, D)
        Input data, where N is the number of observations (rows)
        and D is the number of variables (columns).

    Returns
    -------
    mean : numpy.ndarray, shape (D,)
        Mean of each variable.

    eigen_vals : numpy.ndarray, shape (D,)
        Eigenvalues of the covariance matrix, sorted in descending order.

    eigen_vecs : numpy.ndarray, shape (D, D)
        Corresponding eigenvectors, stored as columns and sorted
        according to their eigenvalues.
    """

    # 1. Center the data
    mean = np.mean(X_data, axis=0)
    X_centered = X_data - mean

    # 2. Calculate covariance matrix
    Covar_mat = X_centered.T @ X_centered / (X_data.shape[0] - 1)

    # 3. Diagonalize covariance matrix
    eigen_vals, eigen_vecs = np.linalg.eigh(Covar_mat)

    # 4. Sort eigenvalues and eigenvectors (descending)
    idx = np.argsort(eigen_vals)[::-1]

    eigen_vals = eigen_vals[idx]
    eigen_vecs = eigen_vecs[:, idx]

    return mean, eigen_vals, eigen_vecs

def project_to(X_data,new_basis):
    """
    Projects the data onto a new basis in the parameter space.

    Parameters
    ----------
    X_data : numpy.ndarray, shape (N, D1)
        Input data, where N is the number of observations (rows)
        and D1 is the number of variables (columns).
    
    new_basis : numpy.ndarray, shape (D1, D2)
        New basis in the variables space, where
        D is the number of variables. It should be the same
        size as in the X_data array.

    Returns
    -------
    Y_data : numpy.ndarray, shape (N, D2)
        Output data, X_data but in a different basis.
    """

    proj_data = X_data @ new_basis

    return proj_data


# --------------------------------------------------
# TEST FUNCTIONS
# --------------------------------------------------

if __name__ == "__main__":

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

    rng = np.random.default_rng(seed=42)

    X_bac = X_bac[rng.choice(n_bac, size=n_sig, replace=False)]

    # --------------------------------------------------
    # 3. Principal Component Analysis
    # --------------------------------------------------

    X_data = np.concatenate([X_sig,X_bac])

    mean = X_data.mean(axis=0)
    std = X_data.std(axis=0)

    # Identify constant variables
    constant_mask = std == 0

    if np.any(constant_mask):
        print("\nConstant variables detected:")
        for var in np.array(variables)[constant_mask]:
            print(f"  - {var}")
        
        # Remove constant variables
        X_data = X_data[:, ~constant_mask]

        # Update variable list
        variables = np.array(variables)[~constant_mask]

        # Recalculate statistics
        mean = X_data.mean(axis=0)
        std = X_data.std(axis=0)    

    Y_data = (X_data-mean)/std

    mean, components_variances, principal_components = pca(Y_data)

    explained_var = components_variances / components_variances.sum()

    print("\nComponents explained variance:")
    for i,var in enumerate(explained_var):
        print(f"  - PC {i+1:>2}: {var*100:>4.1f}%")

    # --------------------------------------------------
    # 4. Project observations onto the PC
    # --------------------------------------------------

    Z_data = project_to(Y_data,principal_components) 

    Z_sig = Z_data[:len(X_sig)]
    Z_bac = Z_data[len(X_sig):]

    # --------------------------------------------------
    # 6. Plot data in PC space
    # --------------------------------------------------

    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        Z_sig[:, 0], Z_sig[:, 1], Z_sig[:, 2],
        s=2, alpha=0.3, label="Signal"
    )

    ax.scatter(
        Z_bac[:, 0], Z_bac[:, 1], Z_bac[:, 2],
        s=2, alpha=0.3, label="Background"
    )

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("Signal and background in PCA space")
    ax.legend()

    fig.tight_layout()

    out_name = FIGS_DIR / f"results/pca_result.png"
    fig.savefig(out_name,dpi=300)
    
    plt.show()
