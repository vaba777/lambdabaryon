
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import average_precision_score
#from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path



device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

#set working direcory
ROOT = Path.cwd()
print(ROOT)


# load the dataset, split into input (X) and output (y) variables
n_data = 20000000
all_data = pd.read_parquet(f"main/data/preprocessed/training_test_val_data/training_{n_data}.parquet")

X = all_data.drop(columns=["label", "massCand", "promptLc"])
columns = X.columns.to_list()
print("Features in the dataset: ",columns)

len_columns = len(columns)
print("Amount of columns in the dataset: ", len_columns)

X = X.fillna(0).to_numpy()
Y = all_data["label"].to_numpy()

#rescale features
mean = X.mean(axis=0, dtype=np.float64)
std = X.std(axis=0, dtype=np.float64)
std[std == 0] = 1
X = torch.tensor((X - mean) / std, device=device, dtype=torch.float32)

y = torch.tensor(Y,device = device, dtype=torch.float32).reshape(-1, 1)

# define the model
class LambdaBaryonNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(len_columns, 256)
        self.act1 = nn.ReLU()
        self.hidden2 = nn.Linear(256, 256)
        self.act2 = nn.ReLU()
        self.output = nn.Linear(256, 1)
        self.act_output = nn.Sigmoid()

    def forward(self, x):
        x = self.act1(self.hidden1(x))
        x = self.act2(self.hidden2(x))
        x = self.act_output(self.output(x))
        return x

model = LambdaBaryonNN().to(device)
print(model)

# train the model
loss_fn   = nn.BCELoss()  # binary cross entropy
optimizer = optim.Adam(model.parameters(), lr=0.001)

n_epochs = 10
batch_size = 10_000

#loader = DataLoader(TensorDataset(X, y), batch_size=4096, shuffle=True)


for epoch in range(n_epochs):
    model.train()
    total = 0.0
    perm = torch.randperm(len(X), device=device)
    print(f"epoch {epoch} starts")
    for idx in perm.split(batch_size):
        loss = loss_fn(model(X[idx]), y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.detach() * len(idx)
    print(f"epoch {epoch}: loss {total.item() / len(X):.5f}")

model.eval()
with torch.no_grad():
    y_pred = torch.cat([model(xb) for xb in X.split(65536)])

y_pred = y_pred.to(device)
y = y.to(device)

accuracy = ((y_pred > 0.5) == y.bool()).float().mean().item()
print(f"Accuracy {accuracy:.4f}")

# copy the first 100 values over in one go for printing
'''
probs = y_pred[:100, 0].tolist()
labels = y[:100, 0].int().tolist()

for p, t in zip(probs, labels):
    print(f"{p:.4f} (expected {t})")
'''
y_true_np = y.cpu().numpy().ravel()
y_score_np = y_pred.cpu().numpy().ravel()

ap = average_precision_score(y_true_np, y_score_np)
print(f"Average precision: {ap:.4f}")
print(f"Random baseline:   {y_true_np.mean():.4f}")



#plot probs for background and signal
#y = y_val.to_numpy()
#raw = best_model_pca.decision_function(X_val)          # log-odds, before the sigmoid
bins = np.linspace(0, 1, 100)  # same bins for both classes

fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(y_score_np[y_true_np == 0], bins=bins, histtype="step", lw=1.5, color="#1f77b4", label="background")
ax.hist(y_score_np[y_true_np == 1], bins=bins, histtype="step", lw=1.5, color="#d95f02", label="signal")
ax.set_yscale("log")
ax.set_xlim(0, 1)
ax.set_ylabel("candidates per bin")
ax.set_xlabel("model score (probability)")
ax.legend(frameon=False)
plt.savefig("./results/figures/classification/NN/signal_background_overlap_NN.png")
plt.show()

print("Neural Network Training complete!")