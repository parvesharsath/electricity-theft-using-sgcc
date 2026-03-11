import torch
import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

from source.utils.dataset import create_advanced_multivariate_sgcc
from source.models.bilstm import CNN_BiLSTM_Attention

print("CNN + BiLSTM + Attention TESTING")

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# Load Dataset
# -----------------------------

df = pd.read_csv("data/raw/data.csv")

X, y = create_advanced_multivariate_sgcc(df)

X = X.astype(np.float32)
y = y.astype(np.float32)

print("Dataset shape:", X.shape)

X = torch.tensor(X, dtype=torch.float32).to(device)

# -----------------------------
# Load Model
# -----------------------------

model = CNN_BiLSTM_Attention()

model.load_state_dict(torch.load("best_bilstm_model.pth"))

model.to(device)

model.eval()

print("Model loaded successfully")

# -----------------------------
# Run Inference
# -----------------------------

with torch.no_grad():

    outputs = model(X)

    probs = torch.sigmoid(outputs).cpu().numpy()

# -----------------------------
# Apply Best Threshold
# -----------------------------

threshold = 0.56   # best threshold from training

preds = (probs > threshold).astype(int)

# -----------------------------
# Evaluation Metrics
# -----------------------------

accuracy = accuracy_score(y, preds)
precision = precision_score(y, preds)
recall = recall_score(y, preds)
f1 = f1_score(y, preds)
roc_auc = roc_auc_score(y, probs)

print("\nEvaluation Results")
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print("ROC AUC:", roc_auc)

# -----------------------------
# Confusion Matrix
# -----------------------------

cm = confusion_matrix(y, preds)

tn, fp, fn, tp = cm.ravel()

print("\nConfusion Matrix")
print(cm)

print("\nDetailed Results")
print("True Negatives :", tn)
print("False Positives:", fp)
print("False Negatives:", fn)
print("True Positives :", tp)

# -----------------------------
# Save Predictions
# -----------------------------

results = pd.DataFrame({
    "Actual": y,
    "Probability": probs.flatten(),
    "Prediction": preds.flatten()
})

results.to_csv("bilstm_test_results.csv", index=False)

print("\nResults saved to bilstm_test_results.csv")