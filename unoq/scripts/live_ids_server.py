import argparse
import csv
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import joblib
import numpy as np
import psutil
import torch
import torch.nn as nn

torch.backends.quantized.engine = "qnnpack"

MODEL_PATH = "/home/arduino/iot-ids/projects/cicids/models/cicids_ga_quantised_model.pth"
SCALER_PATH = "/home/arduino/iot-ids/projects/cicids/models/friday_ga37_scaler.joblib"
LOG_CSV_PATH = "/home/arduino/iot-ids/projects/cicids/data/live_captured.csv"

# Exact 1-to-1 mapping: CICIDS-2017 GA-37 name -> cicflowmeter JSON key
FEATURE_MAP = [
    ("Destination Port", "dst_port"),
    ("Fwd Packet Length Min", "fwd_pkt_len_min"),
    ("Flow Packets/s", "flow_pkts_s"),
    ("Fwd IAT Total", "fwd_iat_tot"),
    ("Fwd IAT Mean", "fwd_iat_mean"),
    ("Fwd IAT Std", "fwd_iat_std"),
    ("Fwd IAT Max", "fwd_iat_max"),
    ("Fwd IAT Min", "fwd_iat_min"),
    ("Bwd IAT Mean", "bwd_iat_mean"),
    ("Bwd IAT Max", "bwd_iat_max"),
    ("Fwd URG Flags", "fwd_urg_flags"),
    ("Bwd URG Flags", "bwd_urg_flags"),
    ("Bwd Header Length", "bwd_header_len"),
    ("Fwd Packets/s", "fwd_pkts_s"),
    ("Max Packet Length", "pkt_len_max"),
    ("Packet Length Mean", "pkt_len_mean"),
    ("Packet Length Std", "pkt_len_std"),
    ("Packet Length Variance", "pkt_len_var"),
    ("FIN Flag Count", "fin_flag_cnt"),
    ("SYN Flag Count", "syn_flag_cnt"),
    ("PSH Flag Count", "psh_flag_cnt"),
    ("ACK Flag Count", "ack_flag_cnt"),
    ("ECE Flag Count", "ece_flag_cnt"),
    ("Avg Bwd Segment Size", "bwd_seg_size_avg"),
    ("Fwd Header Length.1", "fwd_header_len"),
    ("Fwd Avg Bytes/Bulk", "fwd_byts_b_avg"),
    ("Fwd Avg Bulk Rate", "fwd_blk_rate_avg"),
    ("Bwd Avg Bytes/Bulk", "bwd_byts_b_avg"),
    ("Bwd Avg Bulk Rate", "bwd_blk_rate_avg"),
    ("Subflow Bwd Packets", "subflow_bwd_pkts"),
    ("Init_Win_bytes_forward", "init_fwd_win_byts"),
    ("min_seg_size_forward", "fwd_seg_size_min"),
    ("Active Mean", "active_mean"),
    ("Active Max", "active_max"),
    ("Idle Mean", "idle_mean"),
    ("Idle Std", "idle_std"),
    ("Idle Max", "idle_max"),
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


medians = None
scaler = None
q_model = None

stats = {"total": 0, "correct": 0, "pred_attack": 0, "pred_benign": 0, "ground_truth": "BENIGN"}
proc = psutil.Process(os.getpid())


def init_csv():
    if not os.path.exists(LOG_CSV_PATH):
        with open(LOG_CSV_PATH, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [cic_name for cic_name, _ in FEATURE_MAP]
                + ["Label", "Pred", "Attack_Prob", "Prep_ms", "Infer_ms", "RSS_MB"]
            )


class FlowHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return  # Silence default HTTP logs

    def do_GET(self):
        if self.path == "/stats":
            rss_mb = proc.memory_info().rss / (1024 * 1024)
            acc = (stats["correct"] / stats["total"]) if stats["total"] > 0 else 0.0
            payload = {**stats, "live_accuracy": round(acc, 4), "rss_mb": round(rss_mb, 2)}
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(payload).encode())
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        t0 = time.perf_counter()
        length = int(self.headers.get("Content-Length", 0))
        raw_body = self.rfile.read(length).decode("utf-8")
        flow = json.loads(raw_body)

        # Stage 1: Extract & normalize 37 features
        dst_p = int(float(flow.get("dst_port", 0) or 0))
        src_p = int(float(flow.get("src_port", 0) or 0))
        if dst_p in (22, 8081, 9090) or src_p in (22, 8081, 9090):
            self.send_response(200); self.end_headers(); return

        raw_vals = []
        for cic_name, cfm_key in FEATURE_MAP:
            val = flow.get(cfm_key, np.nan)
            try:
                val = float(val)
                if not np.isfinite(val):
                    val = float(medians[cic_name])
            except (TypeError, ValueError):
                val = float(medians[cic_name])
            raw_vals.append(val)

        x_scaled = scaler.transform(np.array([raw_vals], dtype=np.float32))
        t1 = time.perf_counter()

        # Stage 2: Quantized model inference (batch=1)
        with torch.no_grad():
            probs = q_model(torch.tensor(x_scaled, dtype=torch.float32))[0]
            attack_prob = float(probs[1].item())
            pred_idx = int(torch.argmax(probs).item())
        t2 = time.perf_counter()

        pred_label = "ATTACK" if pred_idx == 1 else "BENIGN"
        dst_ip = str(flow.get("dst_ip", ""))
        is_multicast = dst_ip.startswith(("224.", "239.", "255.")) or dst_p in (1900, 5353)
        gt_label = "ATTACK" if (stats["attacker_ip"] and not is_multicast and stats["attacker_ip"] in (flow.get("src_ip"), dst_ip)) else "BENIGN"
        prep_ms = (t1 - t0) * 1000.0
        infer_ms = (t2 - t1) * 1000.0
        rss_mb = proc.memory_info().rss / (1024 * 1024)

        stats["total"] += 1
        if pred_label == gt_label:
            stats["correct"] += 1
        if pred_label == "ATTACK":
            stats["pred_attack"] += 1
        else:
            stats["pred_benign"] += 1

        acc = (stats["correct"] / stats["total"]) * 100.0
        print(
            f"[{stats['total']:4d}] {flow.get('src_ip','?')} -> {flow.get('dst_ip','?')}:{flow.get('dst_port','?')} | "
            f"GT={gt_label:6s} PRED={pred_label:6s} (p={attack_prob:.3f}) | "
            f"prep={prep_ms:.2f}ms infer={infer_ms:.2f}ms | RSS={rss_mb:.1f}MB | LiveAcc={acc:.1f}%"
        )

        # Save flow to CSV for Step 3 retraining
        with open(LOG_CSV_PATH, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(raw_vals + [gt_label, pred_label, round(attack_prob, 5), round(prep_ms, 3), round(infer_ms, 3), round(rss_mb, 2)])

        self.send_response(200)
        self.end_headers()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--attacker-ip", default="", help="IP of attack generator (auto-labeled ATTACK; all other traffic BENIGN)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default=MODEL_PATH, help="Path to .pth model")
    parser.add_argument("--scaler", default=SCALER_PATH, help="Path to .joblib scaler")
    parser.add_argument("--out", default=LOG_CSV_PATH, help="Path to output CSV log")
    args = parser.parse_args()

    LOG_CSV_PATH = args.out
    artifacts = joblib.load(args.scaler)
    medians = artifacts["medians"]
    scaler = artifacts["scaler"]

    fp32_base = DNNBiLSTM(input_size=37)
    q_model = torch.ao.quantization.quantize_dynamic(fp32_base, {nn.LSTM}, dtype=torch.qint8)
    sd = torch.load(args.model, map_location="cpu", weights_only=False)
    q_model.load_state_dict(sd, strict=False)
    q_model.eval()

    stats["attacker_ip"] = args.attacker_ip
    init_csv()
    print(f"Live IDS Server listening on 0.0.0.0:{args.port} | Attacker IP: {args.attacker_ip or "NONE (all BENIGN)"}")
    print(f"Dashboard stats endpoint: http://<UNO_Q_IP>:{args.port}/stats")
    HTTPServer(("0.0.0.0", args.port), FlowHandler).serve_forever()
