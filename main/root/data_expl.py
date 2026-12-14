import math

import matplotlib.pyplot as plt
import numpy as np
import uproot

with uproot.open("./main/data/raw/AnalysisResults.root") as f:
    hists = {h.member("fName"): h for h in f["Lbtask/HistogramsUPG"]
             if h.classname.startswith("TH1")}

    for h in f["Lbtask/HistogramsUPG"]:
        if not h.classname.startswith("TH1"):
            continue

        values = h.values()
        flow = h.values(flow=True)       # includes underflow and overflow
        edges = h.axis().edges()

        print("=" * 60)
        print("name:      ", h.member("fName"))
        print("title:     ", h.member("fTitle"))
        print("x title:   ", h.axis().member("fTitle"))
        print("y title:   ", h.member("fYaxis").member("fTitle"))
        print("bins:      ", len(values), f"from {edges[0]} to {edges[-1]}")
        print("entries:   ", h.member("fEntries"))
        print("sum bins:  ", values.sum())
        print("underflow: ", flow[0], " overflow:", flow[-1])
        print("labels:    ", h.axis().labels())
        print("stored Sumw2:", len(h.member("fSumw2")) > 0)
        print("functions: ", [obj.classname for obj in h.member("fFunctions")])

        sumw = h.member("fTsumw")
        if sumw != 0:
            mean = h.member("fTsumwx") / sumw
            var = h.member("fTsumwx2") / sumw - mean**2
            print("mean:      ", mean, " std:", np.sqrt(max(var, 0)))

        for i in np.nonzero(values)[0][:10]:   # first 10 filled bins
            print(f"   [{edges[i]:.4g}, {edges[i+1]:.4g}): {values[i]:g} ± {h.errors()[i]:.3g}")

    # every stored field of one histogram
    h = f["Lbtask/HistogramsUPG"][0]
    print(list(h.all_members))
    sig = f["Lbtask/fNtupleLambdabUPG"]["massCand"].array(library="np")
    bkg = f["Lbtask/fNtupleLambdabUPGBackground"]["massCand"].array(library="np")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, data, title in zip(axes, [sig, bkg], ["signal", "background"]):
    ax.hist(data, bins=100, histtype="step")
    ax.set_title(f"{title} ({len(data)} entries)")
    ax.set_xlabel("invariant mass (GeV/c²)")
    ax.set_ylabel("candidates")
plt.tight_layout()
plt.show()

groups = {
    #"overview": [n for n in hists if n in ("fHistNEvents", "fHistPredictions")],
    #"confusion_matrices": [n for n in hists if "ConfusionMatrix" in n],
    "mass_candidates": [n for n in hists
                        if "MassDistribution" in n and "Background" not in n],
    "mass_background": [n for n in hists
                        if "MassDistribution" in n and "Background" in n],
}

for group, names in groups.items():
    if not names:
        continue
    ncols = min(3, len(names))
    nrows = math.ceil(len(names) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.5 * ncols, 4 * nrows),
                             squeeze=False, layout="constrained")
    fig.suptitle(group.replace("_", " "))

    for ax, name in zip(axes.flat, names):
        h = hists[name]
        values, edges = h.to_numpy()
        ax.stairs(values, edges)
        ax.set_title(name.removeprefix("fHist"), fontsize=9)
        ax.set_xlabel(h.axis().member("fTitle") or "bin value")
        ax.set_ylabel("entries")

    for ax in axes.flat[len(names):]:
        ax.axis("off")

    fig.savefig(f"{group}.png", dpi=150)

plt.show()   # opens all figures
print("Script finished!")