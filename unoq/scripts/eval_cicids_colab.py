import argparse
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

DEFAULT_CSV_PATH = "/home/arduino/iot-ids/projects/cicids/data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
MODELS_DIR = "/home/arduino/iot-ids/projects/cicids/models"
OUT_DIR = "/home/arduino/iot-ids/projects/cicids/outputs"
os.makedirs(OUT_DIR, exist_ok=True)

torch.backends.quantized.engine = "qnnpack"

# Exact 37 GA-selected CICIDS features in notebook selection order
GA_37_FEATURES = [
    "Destination Port",
    "Fwd Packet Length Min",
    "Flow Packets/s",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Mean",
    "Bwd IAT Max",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "ECE Flag Count",
    "Avg Bwd Segment Size",
    "Fwd Header Length.1",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Bulk Rate",
    "Subflow Bwd Packets",
    "Init_Win_bytes_forward",
    "min_seg_size_forward",
    "Active Mean",
    "Active Max",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
]


class DNNBiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_classes=2):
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
        last_out = lstm_out[:, -1, :]
        out = self.fc3(last_out)
        return self.softmax(out)


def infer_input_dim(state_dict, fallback_dim=37):
    if isinstance(state_dict, dict) and "fc1.weight" in state_dict and hasattr(state_dict["fc1.weight"], "shape"):
        return int(state_dict["fc1.weight"].shape[1])
    return fallback_dim


def prepare_split_and_scale(X_raw, y, test_size, random_state=42):
    """Split first, compute medians & StandardScaler on train split only (zero test leakage)."""
    X_tr_df, X_te_df, _, y_te = train_test_split(
        X_raw, y, test_size=test_size, random_state=random_state, stratify=y
    )
    X_tr_df = X_tr_df.replace([np.inf, -np.inf], np.nan).copy()
    X_te_df = X_te_df.replace([np.inf, -np.inf], np.nan).copy()

    valid_cols = [c for c in X_tr_df.columns if not X_tr_df[c].isna().all()]
    X_tr_df = X_tr_df[valid_cols]
    X_te_df = X_te_df[valid_cols]

    train_medians = X_tr_df.median()
    X_tr = X_tr_df.fillna(train_medians).values.astype(np.float32)
    X_te = X_te_df.fillna(train_medians).values.astype(np.float32)

    scaler = StandardScaler().fit(X_tr)
    X_te_scaled = scaler.transform(X_te).astype(np.float32)
    return X_te_scaled, y_te, valid_cols


def load_cicids_splits(csv_path):
    df = pd.read_csv(csv_path, skipinitialspace=True)
    df.columns = df.columns.str.strip()

    label_col = "Label" if "Label" in df.columns else df.columns[-1]
    y_raw = df[label_col].astype(str).str.strip()
    y = (y_raw.str.upper() != "BENIGN").astype(np.int64).values

    numeric_df = df.drop(columns=[label_col]).select_dtypes(include=[np.number]).copy()

    # Full-feature 80/20 split (train-only imputation & scaling)
    X_te_full, y_te_full, _ = prepare_split_and_scale(numeric_df, y, test_size=0.2, random_state=42)

    # GA-37 feature split (70/30 split matching notebook, train-only imputation & scaling)
    ga_cols = [c.strip() for c in GA_37_FEATURES]
    if len(ga_cols) != 37:
        raise ValueError(f"Expected 37 GA features in list, got {len(ga_cols)}")
    missing_cols = [c for c in ga_cols if c not in numeric_df.columns]
    if missing_cols:
        raise ValueError(f"Missing GA columns in CSV: {missing_cols}")

    ga_df = numeric_df[ga_cols].copy()
    X_te_ga, y_te_ga, valid_ga_cols = prepare_split_and_scale(ga_df, y, test_size=0.3, random_state=42)
    if len(valid_ga_cols) != 37:
        raise ValueError(f"Expected 37 valid GA columns after cleaning, got {len(valid_ga_cols)}")

    return (X_te_full, y_te_full), (X_te_ga, y_te_ga)


def measure_single_sample_latency_ms(model, X_eval, max_samples=2000):
    model.eval()
    n = min(len(X_eval), max_samples)
    if n == 0:
        return 0.0, 0
    tensor_x = torch.tensor(X_eval[:n], dtype=torch.float32)

    # Brief warmup
    with torch.no_grad():
        for i in range(min(10, n)):
            _ = model(tensor_x[i : i + 1])

    start_t = time.perf_counter()
    with torch.no_grad():
        for i in range(n):
            _ = model(tensor_x[i : i + 1])
    elapsed = time.perf_counter() - start_t
    return (elapsed / n) * 1000.0, n


def evaluate_pytorch_model(model, X_eval, y_eval, label_name, model_path, split_desc, csv_name="", load_note=""):
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.tensor(X_eval, dtype=torch.float32), torch.tensor(y_eval, dtype=torch.long)),
        batch_size=512,
        shuffle=False,
    )
    preds = []
    probs = []
    start_t = time.perf_counter()
    with torch.no_grad():
        for bx, _ in loader:
            out = model(bx)
            probs.extend(out[:, 1].cpu().numpy().tolist())
            preds.extend(torch.argmax(out, dim=1).cpu().numpy().tolist())
    batch_elapsed = time.perf_counter() - start_t

    single_ms, single_n = measure_single_sample_latency_ms(model, X_eval, max_samples=2000)

    y_true = np.array(y_eval)
    y_pred = np.array(preds)
    y_prob = np.array(probs)
    n_samples = len(y_true)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, labels=[0, 1], average="binary", zero_division=0)
    rec = recall_score(y_true, y_pred, labels=[0, 1], average="binary", zero_division=0)
    f1 = f1_score(y_true, y_pred, labels=[0, 1], average="binary", zero_division=0)
    mae = mean_absolute_error(y_true, y_prob)
    mse = mean_squared_error(y_true, y_prob)
    rmse = np.sqrt(mse)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    batch_amortized_ms = (batch_elapsed / n_samples) * 1000.0 if n_samples > 0 else 0.0
    throughput_sps = n_samples / batch_elapsed if batch_elapsed > 0 else 0.0

    rep = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "ATTACK"],
        zero_division=0,
    )
    size_kb = os.path.getsize(model_path) / 1024.0
    rss_kb = psutil.Process(os.getpid()).memory_info().rss / 1024.0

    note_line = f"Load Note: {load_note}\n" if load_note else ""
    block = (
        f"=== {label_name} ({os.path.basename(model_path)}) ===\n"
        f"{note_line}"
        f"Dataset: {csv_name} | Test Split: {split_desc} | Samples Evaluated: {n_samples} | Features: {X_eval.shape[1]}\n"
        f"Checkpoint Storage Size: {size_kb:.2f} KB | Process RSS: {rss_kb:.1f} KB\n"
        f"Batch (512) Time: {batch_elapsed:.3f}s | Batch-Amortized Latency: {batch_amortized_ms:.4f} ms/sample | Throughput: {throughput_sps:.1f} samples/s\n"
        f"Single-Sample (batch=1, n={single_n}) Latency: {single_ms:.4f} ms/sample\n"
        f"Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}\n"
        f"FPR: {fpr:.4f} | FNR: {fnr:.4f} | Specificity: {specificity:.4f}\n"
        f"MAE: {mae:.4f} | MSE: {mse:.4f} | RMSE: {rmse:.4f}\n"
        f"Confusion Matrix [rows=true (BENIGN, ATTACK), cols=pred (BENIGN, ATTACK)]:\n{cm}\n"
        f"Classification Report:\n{rep}"
    )
    print("\n" + block)
    return block


def build_dataset_name(csv_path):
    base = os.path.basename(csv_path)
    stem, _ = os.path.splitext(base)
    if stem.endswith(".pcap_ISCX"):
        stem = stem[: -len(".pcap_ISCX")]
    return stem.replace(" ", "_")


def main():
    parser = argparse.ArgumentParser(description="Evaluate CICIDS models on Arduino UNO Q")
    parser.add_argument("--csv", default=DEFAULT_CSV_PATH, help="Path to CICIDS CSV file")
    args = parser.parse_args()

    csv_path = args.csv
    csv_name = os.path.basename(csv_path)
    dataset_name = build_dataset_name(csv_path)

    (X_te_full, y_te_full), (X_te_ga, y_te_ga) = load_cicids_splits(csv_path)
    print(
        f"[{csv_name}] Full test (20%): {X_te_full.shape[0]} rows ({X_te_full.shape[1]} feats) | "
        f"GA-37 test (30%): {X_te_ga.shape[0]} rows ({X_te_ga.shape[1]} feats)"
    )

    blocks = []

    base_path = os.path.join(MODELS_DIR, "cicids_model.pth")
    if os.path.exists(base_path):
        try:
            sd = torch.load(base_path, map_location="cpu", weights_only=False)
            in_dim = infer_input_dim(sd, fallback_dim=X_te_full.shape[1])
            if in_dim != X_te_full.shape[1]:
                raise ValueError(
                    f"Base model expects {in_dim} features, but full dataset has {X_te_full.shape[1]}"
                )
            model = DNNBiLSTM(input_size=in_dim)
            missing, unexpected = model.load_state_dict(sd, strict=False)
            note = f"strict=False (missing={len(missing)}, unexpected={len(unexpected)})"
            blocks.append(
                evaluate_pytorch_model(
                    model,
                    X_te_full,
                    y_te_full,
                    "Base CICIDS Model",
                    base_path,
                    "80/20 stratified (test=20%)",
                    csv_name,
                    load_note=note,
                )
            )
        except Exception as exc:
            err_msg = f"=== Base CICIDS Model ({os.path.basename(base_path)}) ===\nERROR: {exc}"
            print("\n" + err_msg)
            blocks.append(err_msg)

    ga_path = os.path.join(MODELS_DIR, "cicids_ga_model.pth")
    if os.path.exists(ga_path):
        try:
            sd_ga = torch.load(ga_path, map_location="cpu", weights_only=False)
            in_dim_ga = infer_input_dim(sd_ga, fallback_dim=37)
            if in_dim_ga != X_te_ga.shape[1]:
                raise ValueError(
                    f"GA model expects {in_dim_ga} features, but GA dataset has {X_te_ga.shape[1]}"
                )
            model_ga = DNNBiLSTM(input_size=in_dim_ga)
            missing, unexpected = model_ga.load_state_dict(sd_ga, strict=False)
            note = f"strict=False (missing={len(missing)}, unexpected={len(unexpected)})"
            blocks.append(
                evaluate_pytorch_model(
                    model_ga,
                    X_te_ga,
                    y_te_ga,
                    "GA CICIDS Model (37 GA Features)",
                    ga_path,
                    "70/30 stratified (test=30%)",
                    csv_name,
                    load_note=note,
                )
            )
        except Exception as exc:
            err_msg = f"=== GA CICIDS Model ({os.path.basename(ga_path)}) ===\nERROR: {exc}"
            print("\n" + err_msg)
            blocks.append(err_msg)

    q_path = os.path.join(MODELS_DIR, "cicids_ga_quantised_model.pth")
    if os.path.exists(q_path):
        try:
            sd_q = torch.load(q_path, map_location="cpu", weights_only=False)
            in_dim_q = infer_input_dim(sd_q, fallback_dim=37)
            if in_dim_q != X_te_ga.shape[1]:
                raise ValueError(
                    f"Quantized model expects {in_dim_q} features, but GA dataset has {X_te_ga.shape[1]}"
                )
            fp32_base = DNNBiLSTM(input_size=in_dim_q)
            q_model = torch.ao.quantization.quantize_dynamic(
                fp32_base, {nn.LSTM}, dtype=torch.qint8
            )
            missing, unexpected = q_model.load_state_dict(sd_q, strict=False)
            note = f"dynamic LSTM qint8 + fp32 Linear, strict=False (missing={len(missing)}, unexpected={len(unexpected)})"
            blocks.append(
                evaluate_pytorch_model(
                    q_model,
                    X_te_ga,
                    y_te_ga,
                    "Quantized GA CICIDS Model (37 GA Features)",
                    q_path,
                    "70/30 stratified (test=30%)",
                    csv_name,
                    load_note=note,
                )
            )
        except Exception as exc:
            err_msg = f"=== Quantized GA CICIDS Model ({os.path.basename(q_path)}) ===\nERROR: {exc}"
            print("\n" + err_msg)
            blocks.append(err_msg)

    if not blocks:
        raise FileNotFoundError(f"No model checkpoints found in {MODELS_DIR}")

    run_time = datetime.now().strftime("%H%M%S")
    out_file = os.path.join(OUT_DIR, f"{dataset_name}_{run_time}.txt")
    with open(out_file, "w") as f:
        f.write("\n\n".join(blocks) + "\n")
    print(f"\nSaved evaluation report to: {out_file}")


if __name__ == "__main__":
    main()
