import torch

print(torch.backends.mps.is_available())   # should be True on M1/M2/M3/M4
print(torch.backends.mps.is_built())        # confirms PyTorch was built with MPS support



