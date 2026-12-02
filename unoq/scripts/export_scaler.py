import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

CSV_PATH = "/home/arduino/iot-ids/projects/cicids/data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
OUT_PATH = "/home/arduino/iot-ids/projects/cicids/models/friday_ga37_scaler.joblib"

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

df = pd.read_csv(CSV_PATH, skipinitialspace=True)
df.columns = df.columns.str.strip()

y = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(np.int64).values
ga_df = df[GA_37_FEATURES].copy()

X_tr_df, _, _, _ = train_test_split(ga_df, y, test_size=0.3, random_state=42, stratify=y)
X_tr_df = X_tr_df.replace([np.inf, -np.inf], np.nan)

medians = X_tr_df.median()
X_tr = X_tr_df.fillna(medians).values.astype(np.float32)
scaler = StandardScaler().fit(X_tr)

joblib.dump({"features": GA_37_FEATURES, "medians": medians.to_dict(), "scaler": scaler}, OUT_PATH)
print(f"Saved frozen scaler & medians to: {OUT_PATH}")
