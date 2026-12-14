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

from main import RESULTS_DIR


# ==================================================
# CONFIGURATION
# ==================================================

# Directory containing the NumPy arrays exported from ROOT.
root_dir = RESULTS_DIR / "root_export"

# Directory where the final machine-learning dataset will be stored.
out_dir = RESULTS_DIR / "training_test_val_data"

# Create the output directory if it does not already exist.
out_dir.mkdir(parents=True, exist_ok=True)

# Maximum number of background candidates to retain.
# All available signal candidates will be kept.
numb_obs = 5_000_000


# ==================================================
# 1. LOAD COLUMN NAMES
# ==================================================

# The NumPy arrays contain numerical values but do not
# directly provide the corresponding DataFrame column names.
# These JSON files contain the names in the correct column order.

with open(root_dir / "Lbtask_fNtupleLambdabUPGBackground_columns.json") as f:
    cols_background = json.load(f)

with open(root_dir / "Lbtask_fNtupleLambdabUPG_columns.json") as f:
    cols_signal = json.load(f)

# Ensure signal and background have identical feature names
# in exactly the same order.
assert cols_background == cols_signal, (
    "Signal and background columns differ"
)


# ==================================================
# 2. LOAD AND SUBSAMPLE BACKGROUND
# ==================================================

# Load the background array using memory mapping.
#
# mmap_mode="r" avoids loading the entire array into RAM.
# Instead, the operating system reads the required portions
# from disk as they are accessed.
background = np.load(
    root_dir / "Lbtask_fNtupleLambdabUPGBackground.npy",
    mmap_mode="r"
)

# Select at most numb_obs background candidates.
# If fewer candidates are available, use all of them.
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


# ==================================================
# 3. LOAD SIGNAL AND BUILD DATAFRAMES
# ==================================================

# Load the complete signal dataset into memory.
# Unlike the background, no signal subsampling is performed.
signal = pd.DataFrame(
    np.load(root_dir / "Lbtask_fNtupleLambdabUPG.npy"),
    columns=cols_signal
)

# Convert the selected background array into a DataFrame.
background = pd.DataFrame(
    small,
    columns=cols_background
)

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
