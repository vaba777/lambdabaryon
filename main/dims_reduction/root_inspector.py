
import uproot
import numpy as np

from main.dims_reduction import DATA_PATH

# --------------------------------------------------
# FUNCTIONS
# --------------------------------------------------

def display_root(obj, indent=0):

    prefix = " " * indent

    # Handle directories
    if isinstance(obj, uproot.ReadOnlyDirectory):

        for key, classname in obj.classnames().items():

            name = key.split(";")[0]
            child = obj[name]

            print(f"{prefix}{name} ({classname})")
            display_root(child, indent + 4)

    # Handle other ROOT objects
    else:

        classname = obj.classname
        print(f"{prefix}{classname}")

        # Handle lists
        if classname == "TList":

            for child in obj:

                name = getattr(child, "name", "<unnamed>")
                print(f"{prefix}{name}")
                display_root(child, indent + 4)

        # Handle trees and ntuples
        elif classname in ("TTree", "TNtuple"):

            print(f"{prefix}Entries: {obj.num_entries}")
            print(f"{prefix}Branches:")

            for branch in obj.keys():
                print(f"{prefix}    {branch}")

def get_rootdata(data_path):
    
    with uproot.open(data_path) as root_file:
    
        signal = root_file["Lbtask/fNtupleLambdabUPG"]
        background = root_file["Lbtask/fNtupleLambdabUPGBackground"]

        variables = signal.keys()

        X_sig = np.column_stack([
            signal[var].array(library="np")
            for var in variables
        ])

        X_bac = np.column_stack([
            background[var].array(library="np")
            for var in variables
        ])

        # Remove observations containing invalid values
        sig_mask = np.all(np.isfinite(X_sig), axis=1)
        bac_mask = np.all(np.isfinite(X_bac), axis=1)

        X_sig = X_sig[sig_mask]
        X_bac = X_bac[bac_mask]

    return X_sig, X_bac, variables

# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    with uproot.open(DATA_PATH) as root_file:
        display_root(root_file)
