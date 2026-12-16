
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

device = torch.accelerator.current_accelerator().type if torch.accelerator.is_available() else "cpu"
print(f"Using {device} device")

#set working direcory
#ROOT = Path.cwd().parents[1]
#print(ROOT)


# load the dataset, split into input (X) and output (y) variables
n_data = 20000000
all_data = pd.read_parquet(f"main/data/preprocessed/training_test_val_data/training_{n_data}.parquet")

X = all_data.drop(columns=["label", "massCand", "promptLc"])
X = X.fillna(0)
Y = all_data["label"]

columns = X.columns.to_list()
print("Features in the dataset: ",columns)

len_columns = len(columns)
print("Amount of columns in the dataset: ", len_columns)



X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(Y, dtype=torch.float32).reshape(-1, 1)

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

n_epochs = 100
batch_size = 1000

for epoch in range(n_epochs):
    for i in range(0, len(X), batch_size):
        Xbatch = X[i:i+batch_size]
        y_pred = model(Xbatch)
        ybatch = y[i:i+batch_size]
        loss = loss_fn(y_pred, ybatch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

# compute accuracy
y_pred = model(X)
accuracy = (y_pred.round() == y).float().mean()
print(f"Accuracy {accuracy}")

# make class predictions with the model
predictions = (model(X) > 0.5).int()
for i in range(5):
    print('%s => %d (expected %d)' % (X[i].tolist(), predictions[i], y[i]))

print("Neural Network Training complete!")