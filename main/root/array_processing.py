"""
This script is a data preparation stage that sits between 
the original ROOT files and the classification script.

This script doesnt read the ROOT file directly, the ROOT data 
has already been exported into NumPy arrays (.npy) and JSON files 
containing the column names. This script takes those intermediate files,
selects a manageable subset of the background, combines signal and 
background into a single dataset, and saves everything in Parquet format.

The resulting Parquet file is what the classification script.
"""
# ==================================================
# EXTERNAL LIBRARIES
# ==================================================

import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path("root_export")
out_dir = Path("training_test_val_data")
out_dir.mkdir(parents=True, exist_ok=True)

# Maximum number of background candidates to retain.
# All available signal candidates will be kept.
numb_obs = 5_000_000

# ---------- column names ----------
cols_background = json.load(open(root / "Lbtask_fNtupleLambdabUPGBackground_columns.json"))
cols_signal = json.load(open(root / "Lbtask_fNtupleLambdabUPG_columns.json"))
assert cols_background == cols_signal, "signal and background columns differ"

# ---------- random subsample of the background ----------
background = np.load(root / "Lbtask_fNtupleLambdabUPGBackground.npy", mmap_mode="r")   # not loaded into RAM

n = min(numb_obs, background.shape[0])

print(
    "Number of background rows selected:",
    n
)

# Use a fixed random seed to make the subsampling reproducible.
rng = np.random.default_rng(42)

# Randomly select n different background candidates.
# replace=False guarantees that no candidate is selected twice.
#
# Sorting the indices improves disk-access efficiency when
# reading the selected rows from the memory-mapped array.
idx = np.sort(
    rng.choice(
        background.shape[0],
        n,
        replace=False
    )
)

# Allocate a new array containing only the selected candidates.
#
# shape[0] = number of selected candidates
# shape[1] = number of input features
#
# Fortran order (F) stores each column contiguously in memory,
# which is convenient for the column-wise copying below.
small = np.empty(
    (n, background.shape[1]),
    dtype=background.dtype,
    order="F"
)

# Copy the selected background candidates into the smaller array.
#
# We process one feature at a time rather than selecting all
# rows simultaneously from the memory-mapped array.
for j in range(background.shape[1]):
    small[:, j] = background[:, j][idx]

background = pd.DataFrame(small, columns=cols_background)
background = background.astype("float32")

# ---------- build the DataFrames ----------
signal = pd.DataFrame(np.load(root / "Lbtask_fNtupleLambdabUPG.npy"), columns=cols_signal)
background = pd.DataFrame(small, columns=cols_background)

# Add the target variable (class label):
#   1 = signal
#   0 = background
#
# This is the quantity that the classifier will learn to predict.
signal["label"] = 1
background["label"] = 0


# ==================================================
# 4. COMBINE SIGNAL AND BACKGROUND
# ==================================================

# Concatenate the two datasets vertically.
#
# ignore_index=True creates a new continuous index,
# instead of preserving the original indices of each DataFrame.
training_set = pd.concat(
    [signal, background],
    ignore_index=True
)


# ==================================================
# 5. OPTIMIZE DATA TYPES / MEMORY USAGE
# ==================================================

# Separate feature columns from the target label.
feature_cols = [
    col for col in training_set.columns
    if col != "label"
]

# Convert all input features to float32.
# This requires half the memory of float64.
training_set[feature_cols] = (
    training_set[feature_cols].astype("float32")
)

# Store the binary label as int8 instead of a larger integer type.
training_set["label"] = (
    training_set["label"].astype("int8")
)


# ==================================================
# 6. SAVE THE FINAL DATASET
# ==================================================

# The filename indicates the number of background candidates,
# not the total number of rows in the dataset.
out_file = out_dir / f"training_{n}.parquet"

# Save the DataFrame in Parquet format using Zstandard compression.
#
# index=False prevents Pandas from saving its internal row index
# as an additional feature.
training_set.to_parquet(
    out_file,
    compression="zstd",
    index=False
)

print(
    f"Saved {len(training_set):,} rows x "
    f"{training_set.shape[1]} columns to {out_file}"
)

print("Script finished!")
