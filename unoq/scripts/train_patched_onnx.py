import os
import time
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

CSV_PATH = "/home/arduino/iot-ids/projects/cicids/data/live_train_clean.csv"
OUT_ONNX = "/home/arduino/iot-ids/projects/cicids/models/live_patched_mlp.onnx"
OUT_SCALER = "/home/arduino/iot-ids/projects/cicids/models/live_ga37_scaler.joblib"

GA_37_FEATURES = [
    "Destination Port", "Fwd Packet Length Min", "Flow Packets/s",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Mean", "Bwd IAT Max", "Fwd URG Flags", "Bwd URG Flags",
    "Bwd Header Length", "Fwd Packets/s", "Max Packet Length",
    "Packet Length Mean", "Packet Length Std", "Packet Length Variance",
    "FIN Flag Count", "SYN Flag Count", "PSH Flag Count", "ACK Flag Count",
    "ECE Flag Count", "Avg Bwd Segment Size", "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk",
    "Bwd Avg Bulk Rate", "Subflow Bwd Packets", "Init_Win_bytes_forward",
    "min_seg_size_forward", "Active Mean", "Active Max", "Idle Mean",
    "Idle Std", "Idle Max",
]


class LeanIDSNet(nn.Module):
    """Replaces redundant seq_len=1 BiLSTM with a fast tabular MLP."""
    def __init__(self, input_size=37, num_classes=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, x):
        return self.net(x)


df = pd.read_csv(CSV_PATH)
X_df = df[GA_37_FEATURES].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
y = (df["Label"].astype(str).str.upper() == "ATTACK").astype(np.int64).values

X_tr_df, X_te_df, y_tr, y_te = train_test_split(
    X_df, y, test_size=0.25, random_state=42, stratify=y
)

medians = X_tr_df.median().fillna(0.0)
X_tr = X_tr_df.fillna(medians).values.astype(np.float32)
X_te = X_te_df.fillna(medians).values.astype(np.float32)

scaler = StandardScaler().fit(X_tr)
X_tr_s = scaler.transform(X_tr).astype(np.float32)
X_te_s = scaler.transform(X_te).astype(np.float32)

n_benign = max(1, int((y_tr == 0).sum()))
n_attack = max(1, int((y_tr == 1).sum()))
weights = torch.tensor([len(y_tr) / (2.0 * n_benign), len(y_tr) / (2.0 * n_attack)], dtype=torch.float32)

model = LeanIDSNet(input_size=37)
optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
criterion = nn.CrossEntropyLoss(weight=weights)

loader = DataLoader(
    TensorDataset(torch.tensor(X_tr_s), torch.tensor(y_tr)),
    batch_size=64,
    shuffle=True,
)

model.train()
for epoch in range(1, 16):
    for bx, by in loader:
        optimizer.zero_grad()
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()

model.eval()
with torch.no_grad():
    preds = torch.argmax(model(torch.tensor(X_te_s)), dim=1).numpy()

print("=== Patched LeanIDSNet Held-Out Test Split (25%) ===")
print(confusion_matrix(y_te, preds, labels=[0, 1]))
print(classification_report(y_te, preds, target_names=["BENIGN", "ATTACK"], zero_division=0))

# Export to ONNX
dummy_input = torch.randn(1, 37, dtype=torch.float32)
torch.onnx.export(
    model,
    dummy_input,
    OUT_ONNX,
    input_names=["input"],
    output_names=["logits"],
    opset_version=13, dynamo=False,
)
size_kb = os.path.getsize(OUT_ONNX) / 1024.0
print(f"Exported ONNX model: {OUT_ONNX} ({size_kb:.2f} KB)")
