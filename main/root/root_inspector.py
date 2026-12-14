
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

        # Remove constant variables (useless)
        sig_std = X_sig.std(axis=0)
        bac_std = X_bac.std(axis=0)
    
        # Identify constant variables
        const_mask = (sig_std == 0) & (bac_std == 0)
    
        if np.any(const_mask):
            print("\nConstant variables detected:")
            for var in np.array(variables)[const_mask]:
                print(f"  - {var}")
            
            # Remove constant variables
            X_sig = X_sig[:, ~const_mask]
            X_bac = X_bac[:, ~const_mask]
    
            # Update variable list
            variables = np.array(variables)[~const_mask]

        n_vars = len(variables)
        n_sig = len(X_sig)
        n_bac = len(X_bac)
    
        print()
        print(f"Load data")
        print("-"*34)
        print(f"Variables:               {n_vars:>9}")
        print(f"Signal observations:     {n_sig:>9}")
        print(f"Background observations: {n_bac:>9}")

    return X_sig, X_bac, variables

# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    with uproot.open(DATA_PATH) as root_file:
        display_root(root_file)
