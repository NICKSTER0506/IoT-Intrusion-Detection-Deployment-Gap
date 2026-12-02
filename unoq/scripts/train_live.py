import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

torch.backends.quantized.engine = "qnnpack"

CSV_PATH = "/home/arduino/iot-ids/projects/cicids/data/live_train_clean.csv"
OUT_MODEL = "/home/arduino/iot-ids/projects/cicids/models/cicids_ga_live_quantised.pth"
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


class DNNBiLSTM(nn.Module):
    def __init__(self, input_size=37, hidden_size=64, num_classes=2):
        super().__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.lstm = nn.LSTM(
            input_size=64,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.fc3 = nn.Linear(hidden_size * 2, num_classes)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = x.unsqueeze(1)
        lstm_out, _ = self.lstm(x)
        return self.softmax(self.fc3(lstm_out[:, -1, :]))

    def forward_logits(self, x):
        x = self.relu1(self.fc1(x))
        x = self.relu2(self.fc2(x))
        x = x.unsqueeze(1)
        lstm_out, _ = self.lstm(x)
        return self.fc3(lstm_out[:, -1, :])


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

# Save live scaler
joblib.dump({"features": GA_37_FEATURES, "medians": medians.to_dict(), "scaler": scaler}, OUT_SCALER)

# Balanced class weights so minority BENIGN class isn't ignored
n_benign = max(1, int((y_tr == 0).sum()))
n_attack = max(1, int((y_tr == 1).sum()))
weights = torch.tensor([len(y_tr) / (2.0 * n_benign), len(y_tr) / (2.0 * n_attack)], dtype=torch.float32)

model = DNNBiLSTM(input_size=37)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss(weight=weights)

loader = DataLoader(
    TensorDataset(torch.tensor(X_tr_s), torch.tensor(y_tr)),
    batch_size=64,
    shuffle=True,
)

print(f"Training on {len(y_tr)} live flows (BENIGN={n_benign}, ATTACK={n_attack})...")
model.train()
for epoch in range(1, 16):
    total_loss = 0.0
    for bx, by in loader:
        optimizer.zero_grad()
        logits = model.forward_logits(bx)
        loss = criterion(logits, by)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if epoch % 5 == 0 or epoch == 1:
        print(f"Epoch {epoch:2d}/15 | Loss: {total_loss / len(loader):.4f}")

# Quantize dynamically just like the paper
model.eval()
q_model = torch.ao.quantization.quantize_dynamic(model, {nn.LSTM}, dtype=torch.qint8)
torch.save(q_model.state_dict(), OUT_MODEL)
print(f"\nSaved retrained quantized model to: {OUT_MODEL}")
print(f"Saved live scaler to: {OUT_SCALER}")

# Evaluate on held-out 25% live split
with torch.no_grad():
    probs = q_model(torch.tensor(X_te_s))
    preds = torch.argmax(probs, dim=1).numpy()

print("\n=== Held-Out Live Test Split (25%) ===")
print(confusion_matrix(y_te, preds, labels=[0, 1]))
print(classification_report(y_te, preds, target_names=["BENIGN", "ATTACK"], zero_division=0))
