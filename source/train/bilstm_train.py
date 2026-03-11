import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score , confusion_matrix

from source.utils.datasets import ElectricityDataset
from source.utils.dataset import create_advanced_multivariate_sgcc
from source.models.bilstm import CNN_BiLSTM_Attention


def main():

    print("CNN + BiLSTM + Attention TRAINING")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # ------------------------
    # Load dataset
    # ------------------------

    df = pd.read_csv("data/raw/data.csv")

    X, y = create_advanced_multivariate_sgcc(df)

    X = X.astype(np.float32)
    y = y.astype(np.float32)

    print("Dataset shape:", X.shape)

    # ------------------------
    # Train / Test split
    # ------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # ------------------------
    # Dataset objects
    # ------------------------

    train_dataset = ElectricityDataset(X_train, y_train)
    test_dataset = ElectricityDataset(X_test, y_test)

    # ------------------------
    # Handle class imbalance
    # ------------------------

    y_train_int = y_train.astype(int)

    class_counts = np.bincount(y_train_int)
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[y_train_int]

    sampler = WeightedRandomSampler(
        sample_weights,
        len(sample_weights),
        replacement=True
    )

    # ------------------------
    # DataLoaders
    # ------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=256,
        sampler=sampler
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=256
    )

    # ------------------------
    # Model
    # ------------------------

    model = CNN_BiLSTM_Attention().to(device)

    pos_weight = torch.tensor([8.0]).to(device)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='min',
    patience=3,
    factor=0.5
)

    # ------------------------
    # Training
    # ------------------------

    epochs = 30

    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for X_batch, y_batch in train_loader:

            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device).unsqueeze(1)

            optimizer.zero_grad()

            outputs = model(X_batch)

            loss = criterion(outputs, y_batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
        
        scheduler.step(total_loss)
        print(f"Epoch {epoch+1}/{epochs} | Loss {total_loss/len(train_loader):.4f}")

    print("Training finished")

    # ------------------------
    # Evaluation
    # ------------------------

    model.eval()

    preds = []
    labels = []

    with torch.no_grad():

        for X_batch, y_batch in test_loader:

            X_batch = X_batch.to(device)

            outputs = model(X_batch)

            probs = torch.sigmoid(outputs).squeeze()

            preds.extend(probs.cpu().numpy().flatten())
            labels.extend(y_batch.numpy())

    preds = np.array(preds)
    labels = np.array(labels)
    thresholds = np.arange(0.1,0.9,0.01)
    best_f1 = 0
    best_t = 0

    for t in thresholds:
        preds_bin = (preds > t).astype(int)
        f1 = f1_score(labels, preds_bin)
    
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
            torch.save(model.state_dict(), "best_bilstm_model.pth")

    print("Best Threshold:", best_t)
    print("Best F1:", best_f1)

    preds_binary = (preds > 0.70).astype(int)

    print("Accuracy:", accuracy_score(labels, preds_binary))
    print("Precision:", precision_score(labels, preds_binary))
    print("Recall:", recall_score(labels, preds_binary))
    print("F1:", f1_score(labels, preds_binary))
    print("ROC AUC:", roc_auc_score(labels, preds))

    cm = confusion_matrix(labels, preds_binary)

    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix")
    print(cm)

    print("\nDetailed Results")
    print("True Negatives :", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives :", tp)


    results = pd.DataFrame({
        "Actual": labels,
        "Predicted_Prob": preds,
        "Predicted_Class": preds_binary
    })

    results.to_csv("electricity_theft_predictions.csv", index=False)

    precision, recall, _ = precision_recall_curve(labels, preds)

    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision‑Recall Curve")
    plt.show()

    torch.save(model.state_dict(), "cnn_bilstm_attention_model.pth")
    print("Model saved!")


if __name__ == "__main__":
    main()