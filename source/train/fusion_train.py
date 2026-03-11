import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score

from source.models.fusion import TheftDetectionFusion
from source.utils.dataset import create_advanced_multivariate_sgcc

  
def main():

    print("CNN + LSTM TRAINING STARTED")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Using device:", device)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))

    # Load dataset
    df = pd.read_csv("data/raw/data.csv")

    print("Original distribution:")
    print(df["FLAG"].value_counts())

    X, y = create_advanced_multivariate_sgcc(df)

    X = X.astype(np.float32)
    y = y.astype(np.float32)

    # Train test split

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    X_train = torch.tensor(X_train)
    X_test = torch.tensor(X_test)

    y_train = torch.tensor(y_train)
    y_test = torch.tensor(y_test)

    pos_weight = torch.tensor([6.0]).to(device)
    # -------------------------
# Weighted Random Sampler
# -------------------------

    class_counts = np.bincount(y_train.numpy().astype(int))

    print("Class counts:", class_counts)

    weights = 1. / class_counts

    sample_weights = weights[y_train.numpy().astype(int)]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=256,
        sampler=sampler
    )

    test_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=256
    )

    model = TheftDetectionFusion(in_channels=6).to(device)

    class FocalLoss(nn.Module):
        def __init__(self, alpha=0.25, gamma=2):
            super().__init__()
            self.alpha = alpha
            self.gamma = gamma

        def forward(self, inputs, targets):
            bce = F.binary_cross_entropy_with_logits(inputs, targets, reduction='none')
            pt = torch.exp(-bce)
            loss = self.alpha * (1 - pt) ** self.gamma * bce
            return loss.mean()

    criterion = FocalLoss(alpha=0.75, gamma=2)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0003,
        weight_decay=1e-4
    )

    epochs = 50

    # Training

    for epoch in range(epochs):

        model.train()

        total_loss = 0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs} | Loss {total_loss/len(train_loader):.4f}")

        

    print("Training completed")

    # Evaluation

    model.eval()

    all_preds = []
    all_probs = []
    all_labels = []

    with torch.no_grad():

        for X_batch, y_batch in test_loader:

            X_batch = X_batch.to(device)

            outputs = model(X_batch)

            probs = torch.sigmoid(outputs)

            preds = (probs > 0.15).float()

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y_batch.numpy())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    y_prob = np.array(all_probs)
    from sklearn.metrics import f1_score

    best_f1 = 0
    best_t = 0

    for t in np.arange(0.05, 0.5, 0.01):
        preds = (y_prob > t).astype(int)
        f1 = f1_score(y_true, preds)

        if f1 > best_f1:
            best_f1 = f1
            best_t = t
            torch.save(model.state_dict(), "best_fusion_model.pth")

    print("Best Threshold:", best_t)
    print("Best F1:", best_f1)

    print("\nEVALUATION RESULTS")

    print("Accuracy:", (y_pred == y_true).mean())
    print("Precision:", precision_score(y_true, y_pred, zero_division=0))
    print("Recall:", recall_score(y_true, y_pred))
    print("F1:", f1_score(y_true, y_pred))
    print("ROC AUC:", roc_auc_score(y_true, y_prob))

    print("Confusion Matrix")
    print(confusion_matrix(y_true, y_pred))

    print("Probability stats")
    print("min:", y_prob.min())
    print("max:", y_prob.max())
    print("mean:", y_prob.mean())   

    

    torch.save(model.state_dict(), "cnn_lstm_model.pth")

    print("MODEL SAVED")


if __name__ == "__main__":
    main()