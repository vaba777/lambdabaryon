import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path("./main/data/raw")
out_dir = Path("./main/data/training_test_val_data")
out_dir.mkdir(parents=True, exist_ok=True)

numb_obs = 5_000_000

# ---------- column names ----------
cols_background = json.load(open("main/data/preprocessed/Lbtask_fNtupleLambdabUPGBackground_columns.json"))
cols_signal = json.load(open("main/data/preprocessed/Lbtask_fNtupleLambdabUPG_columns.json"))
assert cols_background == cols_signal, "signal and background columns differ"

# ---------- random subsample of the background ----------
background = np.load(root / "Lbtask_fNtupleLambdabUPGBackground.npy", mmap_mode="r")   # not loaded into RAM

n = min(numb_obs, background.shape[0])
print("Number of rows used from the background data:", n)

rng = np.random.default_rng(42)                                      # fixed seed, so it's reproducible
idx = np.sort(rng.choice(background.shape[0], n, replace=False))     # sorted = faster disk access

small = np.empty((n, background.shape[1]), dtype=background.dtype, order="F")
for j in range(background.shape[1]):
    small[:, j] = background[:, j][idx]

background = pd.DataFrame(small, columns=cols_background)
background = background.astype("float32")

# ---------- build the DataFrames ----------
signal = pd.DataFrame(np.load("main/data/preprocessed/Lbtask_fNtupleLambdabUPG.npy"), columns=cols_signal)
background = pd.DataFrame(small, columns=cols_background)

signal["label"] = 1
background["label"] = 0

training_set = pd.concat([signal, background], ignore_index=True)

# float32 halves the size; keep the label as a small integer
feature_cols = [c for c in training_set.columns if c != "label"]
training_set[feature_cols] = training_set[feature_cols].astype("float32")
training_set["label"] = training_set["label"].astype("int8")

# ---------- save as Parquet ----------
out_file = out_dir / f"training_{n}.parquet"
training_set.to_parquet(out_file, compression="zstd", index=False)
print(f"Saved {len(training_set):,} rows x {training_set.shape[1]} columns to {out_file}")

print("Script finished!")