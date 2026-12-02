#import matplotlib.pyplot as plt
import uproot

with uproot.open("./AnalysisResults.root") as file:
    keys = file.keys()
    print("Keys of the root file ", keys)
    #Lbtask = file["Lbtask"]
    #print("Lbtask key ", Lbtask)
    #lbtask_lamb_backg = file["Lbtask/fNtupleLambdabUPGBackground"]
    #print(lbtask_lamb_backg)
    class_names = file.classnames()
    del class_names['Lbtask;1']
    print("Classnames: ", class_names)
    class_keys = class_names.keys()
    members = {}
    for name in class_names:
        obj = file[name]
        members[name] = obj.all_members
        print(f"\nMembers of {name}:", members[name])

for key, value in members.items():
    print(f"\nvalues of {key}: ", value)



print("Script finished!")