
import numpy as np

all = np.load("./root_export/ntuple_histograms.npz")

massCand_counts = all['massCand/Lbtask/fNtupleLambdabUPGBackground/underflow']

print("Script finished!")