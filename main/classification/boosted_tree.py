
# ==================================================
# EXTERNAL LIBRARIES
# ==================================================

import numpy as np
import pandas as pd

# clone allows us to create a fresh, independent copy
# of a model for each cross-validation fold.
from sklearn.base import clone

# Gradient boosting classifier based on decision trees.
from sklearn.ensemble import HistGradientBoostingClassifier

# Used to estimate the importance of individual features.
from sklearn.inspection import permutation_importance

# Classification performance metrics.
from sklearn.metrics import (
    average_precision_score,
    roc_auc_score
)

# Dataset splitting and cross-validation utilities.
from sklearn.model_selection import (
    StratifiedKFold,
    train_test_split
)

from main import RESULTS_DIR


# ==================================================
# FUNCTIONS
# ==================================================

def random_search(
    X, Y,
    n_bkg=3_750_000,
    test_size=0.25,
    n_sim=100,
    seed=42,
    **model_params
):
    """
    Random hyperparameter search.

    Trains 'n_sim' classifiers using randomly sampled hyperparameters.
    All configurations use the same training/validation split and
    the same background training subsample.

    Returns:
        results: DataFrame containing the hyperparameters and AP scores,
                 sorted from best to worst.
        models: List of trained models, in the original trial order.
    """

    rng = np.random.default_rng(seed)

    # --------------------------------------------------
    # 1. Split the dataset into training and validation.
    # --------------------------------------------------

    # Stratification preserves the signal/background proportions
    # in both subsets.
    train_idx, val_idx = train_test_split(
        np.arange(len(Y)),
        test_size=test_size,
        stratify=Y,
        random_state=seed
    )

    # --------------------------------------------------
    # 2. Subsample the background in the training dataset.
    # --------------------------------------------------

    y_train = Y.iloc[train_idx].to_numpy()

    # Retain ALL available signal candidates.
    signal_idx = train_idx[y_train == 1]

    # Randomly select at most n_bkg background candidates.
    background_idx = rng.choice(
        train_idx[y_train == 0],
        min(n_bkg, (y_train == 0).sum()),
        replace=False
    )

    # Combine signal and selected background indices.
    selected_idx = np.concatenate([
        signal_idx,
        background_idx
    ])

    X_fit = X.iloc[selected_idx]
    y_fit = Y.iloc[selected_idx]

    # IMPORTANT: validation uses the complete, unsubsampled dataset.
    X_val = X.iloc[val_idx]
    y_val = Y.iloc[val_idx]

    # --------------------------------------------------
    # 3. Perform the random hyperparameter search.
    # --------------------------------------------------

    results = []
    models = []

    for k in range(n_sim):

        # Randomly sample a new set of hyperparameters.
        params = {
            "learning_rate": float(rng.uniform(0.01, 0.3)),
            "max_depth":       int(rng.integers(11, 30)),
            "max_leaf_nodes":  int(rng.integers(8, 128))
        }

        # Instantiate and train a new classifier.
        model = HistGradientBoostingClassifier(
            class_weight="balanced",
            early_stopping="auto",
            random_state=seed,
            l2_regularization=1.0,
            **params,
            **model_params
        )

        model.fit(X_fit, y_fit)
        models.append(model)

        # Predict the probability of belonging to the signal class.
        p = model.predict_proba(X_val)[:, 1]

        # Evaluate the model using Average Precision.
        ap = average_precision_score(y_val, p)

        results.append({
            **params,
            "ap": ap
        })

        print(
            f"{k + 1}/{n_sim}: {params} -> AP {ap:.4f}"
        )

    # Sort configurations by their AP score.
    results = (
        pd.DataFrame(results)
        .sort_values("ap", ascending=False)
        .reset_index(drop=True)
    )

    return results, models


def cross_validate(
    X, Y,
    n_bkg=200_000,
    n_splits=5,
    seed=42,
    **model_params
):
    """
    Evaluate the classifier using stratified K-fold cross-validation.

    Each fold uses all signal candidates and a random subsample
    of the background for training.

    Validation is always performed on the complete fold.
    """

    # Default hyperparameters.
    # These can be overwritten by passing additional model_params.
    params = {
        "max_iter": 490,
        "learning_rate": 0.10701903484939551,
        "max_depth": 8,
        "l2_regularization": 1.0
    }

    params.update(model_params)

    # Define the classifier.
    model = HistGradientBoostingClassifier(
        class_weight="balanced",
        early_stopping=False,
        random_state=seed,
        **params
    )

    rng = np.random.default_rng(seed)

    # Stratified K-fold ensures that each fold retains
    # approximately the same signal/background ratio.
    skf = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=seed
    )

    rows = []

    # --------------------------------------------------
    # Iterate over the cross-validation folds.
    # --------------------------------------------------

    for fold, (train_idx, val_idx) in enumerate(
        skf.split(X, Y), start=1
    ):

        y_train = Y.iloc[train_idx].to_numpy()

        # Keep all signal candidates in the training fold.
        signal_idx = train_idx[y_train == 1]

        # Randomly select a subset of the background.
        background_idx = rng.choice(
            train_idx[y_train == 0],
            min(n_bkg, (y_train == 0).sum()),
            replace=False
        )

        selected_idx = np.concatenate([
            signal_idx,
            background_idx
        ])

        # Train a fresh model for this fold.
        # clone() prevents information from previous folds
        # from carrying over into the new model.
        m = clone(model).fit(
            X.iloc[selected_idx],
            Y.iloc[selected_idx]
        )

        # Evaluate on the complete, untouched validation fold.
        p = m.predict_proba(X.iloc[val_idx])[:, 1]

        # Calculate both classification metrics.
        auc = roc_auc_score(Y.iloc[val_idx], p)
        ap = average_precision_score(Y.iloc[val_idx], p)

        rows.append({
            "fold": fold,
            "auc": auc,
            "avg_precision": ap
        })

        print(
            f"fold {fold}: AUC {auc:.4f} | AP {ap:.4f}"
        )

    # --------------------------------------------------
    # Summarize performance across all folds.
    # --------------------------------------------------

    res = pd.DataFrame(rows)

    print(
        f"-> AUC {res.auc.mean():.4f} ± {res.auc.std():.4f} | "
        f"AP {res.avg_precision.mean():.4f} ± "
        f"{res.avg_precision.std():.4f} | {params}\n"
    )

    return res


def train_and_evaluate(
    X, Y,
    model=None,
    test_size=0.25,
    n_bkg=None,
    seed=42
):
    """
    Train a final classifier and evaluate it on a held-out dataset.

    If n_bkg is specified, all signal candidates are retained
    while the background is randomly subsampled.

    Returns:
        model: Trained classifier.
        X_val: Validation features.
        y_val: Validation labels.
        p: Predicted signal probabilities.
    """

    # Use predefined hyperparameters if no model is provided.
    if model is None:
        model = HistGradientBoostingClassifier(
            max_iter=471,
            learning_rate=0.0720,
            max_depth=23,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=seed
        )

    # Split into training and validation subsets.
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        Y,
        test_size=test_size,
        stratify=Y,
        random_state=seed
    )

    # --------------------------------------------------
    # Optional background subsampling.
    # --------------------------------------------------

    if n_bkg is not None:

        rng = np.random.default_rng(seed)

        # Identify signal and background positions within X_train.
        signal_idx = np.flatnonzero(y_train.to_numpy() == 1)
        background_idx = np.flatnonzero(y_train.to_numpy() == 0)

        # Retain all signal and randomly select n_bkg background.
        selected_idx = np.concatenate([
            signal_idx,
            rng.choice(
                background_idx,
                min(n_bkg, len(background_idx)),
                replace=False
            )
        ])

        X_train = X_train.iloc[selected_idx]
        y_train = y_train.iloc[selected_idx]

    # --------------------------------------------------
    # Train and evaluate the classifier.
    # --------------------------------------------------

    model.fit(X_train, y_train)

    # Probability of belonging to the signal class.
    p = model.predict_proba(X_val)[:, 1]

    print(
        f"AUC {roc_auc_score(y_val, p):.4f} | "
        f"AP {average_precision_score(y_val, p):.4f}"
    )

    return model, X_val, y_val, p


# ==================================================
# MAIN: TEST AND ANALYSIS
# ==================================================

if __name__ == "__main__":

    import matplotlib.pyplot as plt

    # --------------------------------------------------
    # 1. Load and prepare the dataset.
    # --------------------------------------------------

    all_data = pd.read_parquet(
        RESULTS_DIR / "training_test_val_data/training_5000000.parquet"
    )

    # Separate input features from target labels.
    # promptLc is excluded as it is not used as an input feature.
    X = all_data.drop(columns=["label", "promptLc"])
    Y = all_data["label"]

    # --------------------------------------------------
    # 2. Investigate the effect of training sample size.
    # --------------------------------------------------

    # Use the same train/validation split for all experiments.
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        Y,
        test_size=0.25,
        stratify=Y,
        random_state=42
    )

    # Identify signal and background candidates in the training set.
    signal_idx = np.flatnonzero(y_train.values == 1)
    background_idx = np.flatnonzero(y_train.values == 0)

    rng = np.random.default_rng(42)

    # Test how the number of background candidates affects
    # the classifier performance.
    for n_bkg in [
        10_000,
        50_000,
        200_000,
        1_000_000,
        2_500_000,
        3_750_000
    ]:

        # Select all signal and n_bkg randomly sampled background.
        selected_idx = np.concatenate([
            signal_idx,
            rng.choice(background_idx, n_bkg, replace=False)
        ])

        # Define the classifier.
        model = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.1,
            class_weight="balanced",
            early_stopping=False,
            random_state=42,
            max_depth=30,
            max_bins=255
        )

        model.fit(
            X_train.iloc[selected_idx],
            y_train.iloc[selected_idx]
        )

        # Evaluate on the full validation dataset.
        p = model.predict_proba(X_val)[:, 1]

        print(
            f"{n_bkg:>9,} bkg | "
            f"average precision {average_precision_score(y_val, p):.4f}"
        )

    # Sort the predicted probabilities from highest to lowest.
    p_ordered = np.sort(p)[::-1]
    print(p_ordered)

    # --------------------------------------------------
    # 3. Hyperparameter optimization.
    # --------------------------------------------------

    n_sim = 100

    # Perform random search over 100 configurations.
    res_all, models = random_search(
        X,
        Y,
        n_sim=n_sim
    )

    # Save the results for later analysis.
    res_all.to_csv(
        RESULTS_DIR / f"./BTree_hyperparameters/{n_sim}__MonteCarlo_Results3.csv",
        index=False
    )

    # --------------------------------------------------
    # 4. Cross-validation.
    # --------------------------------------------------

    res_all = cross_validate(X, Y)
    print(res_all)

    # --------------------------------------------------
    # 5. Feature importance.
    # --------------------------------------------------

    # Permutation importance measures how much the model's
    # performance deteriorates when a feature is randomly shuffled.
    #
    # A large decrease in AP indicates that the feature
    # contains useful information for classification.
    r = permutation_importance(
        model,
        X_val,
        y_val,
        scoring="average_precision",
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )

    importance = pd.Series(
        r.importances_mean,
        index=X_val.columns
    ).sort_values(ascending=False)

    print(importance)

    # --------------------------------------------------
    # 6. Final model training and evaluation.
    # --------------------------------------------------

    model, X_val, y_val, probs = train_and_evaluate(
        X,
        Y,
        n_bkg=200_000
    )

    # --------------------------------------------------
    # 7. Plot signal/background classifier-score distributions.
    # --------------------------------------------------

    y = y_val.to_numpy()

    # Raw classifier scores (before conversion to probabilities).
    raw = model.decision_function(X_val)

    # Use identical bins for signal and background.
    bins = np.linspace(raw.min(), raw.max(), 100)

    fig, ax = plt.subplots(figsize=(7, 4))

    # Plot background distribution.
    ax.hist(
        raw[y == 0],
        bins=bins,
        histtype="step",
        lw=1.5,
        color="#1f77b4",
        label="background"
    )

    # Plot signal distribution.
    ax.hist(
        raw[y == 1],
        bins=bins,
        histtype="step",
        lw=1.5,
        color="#d95f02",
        label="signal"
    )

    # Logarithmic y-axis helps visualize the tails.
    ax.set_yscale("log")
    ax.set_ylabel("candidates per bin")

    # The raw scores are on a log-odds scale.
    # Convert selected probability values into log-odds
    # to position the corresponding ticks correctly.
    pt = np.array([
        0.001, 0.01, 0.1, 0.5, 0.9, 0.99, 0.999
    ])

    ax.set_xticks(np.log(pt / (1 - pt)))
    ax.set_xticklabels(pt)

    ax.set_xlabel(
        "model score (probability, spaced by log-odds)"
    )

    # Optional: draw a classification threshold.
    # ax.axvline(np.log(0.9 / 0.1), ls="--", color="gray")

    ax.legend(frameon=False)
    plt.show()
