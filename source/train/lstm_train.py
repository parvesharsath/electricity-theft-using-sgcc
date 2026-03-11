print("LSTM TRAINING STARTED")

import pandas as pd
import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

from source.models.lstm import TheftDetectionLSTM
from source.utils.dataset import create_advanced_multivariate_sgcc


# -----------------------------------
# DEVICE
# -----------------------------------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Using device:", device)

print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))


# -----------------------------------
# LOAD DATA
# -----------------------------------

df = pd.read_csv("data/raw/data.csv")

X, y = create_advanced_multivariate_sgcc(df)

print("Final dataset shape:", X.shape)

print("Label Distribution")
print(pd.Series(y).value_counts())


# -----------------------------------
# NORMALIZATION
# -----------------------------------

samples, channels, timesteps = X.shape

scaler = MinMaxScaler()

for c in range(channels):
    X[:, c, :] = scaler.fit_transform(X[:, c, :])

X = np.nan_to_num(X)


# -----------------------------------
# TRAIN TEST SPLIT
# -----------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)


# -----------------------------------
# TENSORS
# -----------------------------------

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32)
y_test = torch.tensor(y_test, dtype=torch.float32)


train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=128,
    shuffle=True
)


# -----------------------------------
# CLASS WEIGHT
# -----------------------------------

num_neg = (y_train == 0).sum().item()
num_pos = (y_train == 1).sum().item()

ratio = num_neg / num_pos

pos_weight = torch.tensor([np.sqrt(ratio)]).to(device)

print("pos_weight:", pos_weight.item())


# -----------------------------------
# MODEL
# -----------------------------------

model = TheftDetectionLSTM(input_size=6).to(device)

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-5
)


epochs = 25


# -----------------------------------
# TRAINING
# -----------------------------------

for epoch in range(epochs):

    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for X_batch, y_batch in train_loader:

        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()

        outputs = model(X_batch).squeeze()

        loss = criterion(outputs, y_batch)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 5)

        optimizer.step()

        total_loss += loss.item()

        probs = torch.sigmoid(outputs)

        preds = (probs > 0.5).float()

        correct += (preds == y_batch).sum().item()
        total += y_batch.size(0)

    acc = correct / total

    print(f"Epoch {epoch+1}/{epochs} | Loss {total_loss/len(train_loader):.4f} | Train Acc {acc:.4f}")


print("TRAINING COMPLETED")


# -----------------------------------
# EVALUATION
# -----------------------------------

test_loader = DataLoader(
    TensorDataset(X_test, y_test),
    batch_size=128,
    shuffle=False
)

model.eval()

all_preds = []
all_probs = []
all_labels = []

with torch.no_grad():

    for X_batch, y_batch in test_loader:

        X_batch = X_batch.to(device)

        outputs = model(X_batch).squeeze()

        probs = torch.sigmoid(outputs)

        preds = (probs > 0.5).long()

        all_probs.extend(probs.cpu().numpy())
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(y_batch.numpy())


y_test_np = np.array(all_labels)
preds_np = np.array(all_preds)
probs_np = np.array(all_probs)


accuracy = (preds_np == y_test_np).sum() / len(y_test_np)

precision = precision_score(y_test_np, preds_np)
recall = recall_score(y_test_np, preds_np)
f1 = f1_score(y_test_np, preds_np)
roc_auc = roc_auc_score(y_test_np, probs_np)

cm = confusion_matrix(y_test_np, preds_np)


print("\nEVALUATION RESULTS")
print("Accuracy:", round(accuracy,4))
print("Precision:", round(precision,4))
print("Recall:", round(recall,4))
print("F1:", round(f1,4))
print("ROC AUC:", round(roc_auc,4))
print("Confusion Matrix")
print(cm)
# -----------------------------------
# SAVE MODEL
# -----------------------------------

torch.save(model.state_dict(), "lstm_model.pt")

print("MODEL SAVED")

torch.cuda.empty_cache()