import csv
import json
import os
import subprocess
import time
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer

VENV_PY = "/home/arduino/iot-ids/venv/bin/python3"
BASE = "/home/arduino/iot-ids/projects/cicids"
RUNS_DIR = f"{BASE}/data/runs"
MASTER_CSV = f"{BASE}/data/master_unoq_dataset.csv"
os.makedirs(RUNS_DIR, exist_ok=True)

SCENARIOS = {
    "paper": {
        "name": "Paper Quantized BiLSTM (2017 CICIDS)",
        "cmd": lambda ip, out: [
            VENV_PY, f"{BASE}/scripts/live_ids_server.py",
            "--attacker-ip", ip,
            "--model", f"{BASE}/models/cicids_ga_quantised_model.pth",
            "--scaler", f"{BASE}/models/friday_ga37_scaler.joblib",
            "--out", out,
        ],
    },
    "retrained": {
        "name": "Retrained BiLSTM (Live Traffic)",
        "cmd": lambda ip, out: [
            VENV_PY, f"{BASE}/scripts/live_ids_server.py",
            "--attacker-ip", ip,
            "--model", f"{BASE}/models/cicids_ga_live_quantised.pth",
            "--scaler", f"{BASE}/models/live_ga37_scaler.joblib",
            "--out", out,
        ],
    },
    "onnx": {
        "name": "Patched LeanIDSNet (ONNX Runtime)",
        "cmd": lambda ip, out: [
            VENV_PY, f"{BASE}/scripts/live_ids_onnx.py",
            "--attacker-ip", ip,
            "--out", out,
        ],
    },
}

state = {"proc": None, "scenario": "none", "attacker_ip": "", "run_id": "", "run_csv": ""}


def stop_active_process():
    if state["proc"] and state["proc"].poll() is None:
        state["proc"].terminate()
        try:
            state["proc"].wait(timeout=3)
        except subprocess.TimeoutExpired:
            state["proc"].kill()
    state["proc"] = None


def build_report_and_append():
    run_csv = state["run_csv"]
    run_id = state["run_id"]
    scenario = state["scenario"]

    if not run_csv or not os.path.exists(run_csv):
        return {"ok": False, "message": "No flows were captured during this run."}

    with open(run_csv, "r", newline="") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        return {"ok": False, "message": "Run CSV is empty (0 flows captured)."}

    tp = fp = tn = fn = 0
    preps, infers, rsss = [], [], []
    for r in rows:
        gt = r["Label"].strip().upper()
        pr = r["Pred"].strip().upper()
        if gt == "ATTACK" and pr == "ATTACK": tp += 1
        elif gt == "ATTACK" and pr == "BENIGN": fn += 1
        elif gt == "BENIGN" and pr == "ATTACK": fp += 1
        else: tn += 1
        preps.append(float(r["Prep_ms"]))
        infers.append(float(r["Infer_ms"]))
        rsss.append(float(r["RSS_MB"]))

    total = len(rows)
    acc = (tp + tn) / total if total else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    # Append to master GitHub-ready dataset
    master_exists = os.path.exists(MASTER_CSV)
    fieldnames = ["run_id", "captured_at", "scenario"] + list(rows[0].keys())
    ts = datetime.now().isoformat(timespec="seconds")
    with open(MASTER_CSV, "a", newline="") as mf:
        writer = csv.DictWriter(mf, fieldnames=fieldnames)
        if not master_exists:
            writer.writeheader()
        for r in rows:
            writer.writerow({"run_id": run_id, "captured_at": ts, "scenario": scenario, **r})

    # Count total rows in master dataset
    with open(MASTER_CSV, "r") as mf:
        master_total = sum(1 for _ in mf) - 1

    return {
        "ok": True,
        "run_id": run_id,
        "scenario_name": SCENARIOS.get(scenario, {}).get("name", scenario),
        "total": total,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": round(acc * 100, 2),
        "precision": round(prec * 100, 2),
        "recall": round(rec * 100, 2),
        "f1": round(f1 * 100, 2),
        "fpr": round(fpr * 100, 2),
        "avg_prep_ms": round(sum(preps) / total, 3),
        "avg_infer_ms": round(sum(infers) / total, 4),
        "avg_rss_mb": round(sum(rsss) / total, 1),
        "master_csv": MASTER_CSV,
        "master_total_rows": master_total,
    }


def start_scenario(key, attacker_ip):
    stop_active_process()
    time.sleep(0.5)
    run_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{key}"
    run_csv = f"{RUNS_DIR}/run_{run_id}.csv"
    cmd = SCENARIOS[key]["cmd"](attacker_ip, run_csv)
    state["proc"] = subprocess.Popen(cmd)
    state["scenario"] = key
    state["attacker_ip"] = attacker_ip
    state["run_id"] = run_id
    state["run_csv"] = run_csv


class ControllerHandler(BaseHTTPRequestHandler):
    def log_message(self, *args): return
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")

    def do_OPTIONS(self):
        self.send_response(200); self._cors(); self.end_headers()

    def do_GET(self):
        if self.path == "/stats":
            data = {"scenario": state["scenario"], "scenario_name": SCENARIOS.get(state["scenario"], {}).get("name", "Stopped"), "online": False}
            try:
                with urllib.request.urlopen("http://127.0.0.1:8080/stats", timeout=1.5) as r:
                    data.update(json.loads(r.read().decode()))
                    data["online"] = True
            except Exception:
                pass
            self.send_response(200); self._cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(data).encode())
            return
        self.send_response(404); self.end_headers()

    def do_POST(self):
        if self.path == "/switch":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length).decode())
            key = body.get("scenario", "paper")
            attacker_ip = body.get("attacker_ip", state["attacker_ip"])
            if key in SCENARIOS:
                start_scenario(key, attacker_ip)
            self.send_response(200); self._cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps({"status": "switched", "scenario": key, "run_id": state["run_id"]}).encode())
            return

        if self.path == "/stop":
            stop_active_process()
            report = build_report_and_append()
            state["scenario"] = "none"
            self.send_response(200); self._cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(json.dumps(report).encode())
            return

        self.send_response(404); self.end_headers()


if __name__ == "__main__":
    print("Uno Q Demo Controller listening on 0.0.0.0:8081")
    HTTPServer(("0.0.0.0", 8081), ControllerHandler).serve_forever()
