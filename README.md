# Real-World Audit of Quantized Deep Learning IDS on Arduino Uno Q

An end-to-end hardware evaluation of a published IEEE quantized BiLSTM Intrusion Detection System (IDS) on an **Arduino Uno Q** (Debian Linux). This project proves the gap between offline dataset accuracy and live edge deployment, fixes the architectural and runtime bottlenecks, and provides a live benchmarking dashboard with an open real-world flow dataset.

---

## Core Findings

1. **Dataset-to-Deployment Collapse (99.91% -> 1.92%):** The paper's quantized BiLSTM achieves 99.91% accuracy on offline 2017 CICIDS CSVs, but catches **0 out of 3,622** real SYN flood, UDP flood, and Nmap port-scan flows on live hardware.
2. **Live Retraining Fixes Detection (1.92% -> 99.90%):** Retraining the exact same architecture on live captured network flows recovers accuracy to 99.90% (99.92% attack recall, 0.27% FPR).
3. **Quantization Targets the Wrong Bottleneck:** Shrinking model weights from 317.5 KB to 126.5 KB saves 191 KB on disk, while the PyTorch runtime still consumes **345.2 MB of RAM** on the board.
4. **Architecture & Runtime Fix (51% Less RAM, 11x-18x Faster):** Replacing the redundant `seq_len=1` BiLSTM with a tabular MLP (`LeanIDSNet`) and migrating from PyTorch to **ONNX Runtime** cuts RAM to **168.9 MB** and drops inference latency to **0.76 ms**.
5. **The Unmeasured Pipeline Cost (82.3%):** Once inference is optimized to 0.76 ms, JSON parsing and feature scaling (`3.52 ms`) take **4.7x longer than the neural network itself**, accounting for 82.3% of per-flow compute time (excluding `cicflowmeter` packet capture overhead).

---

## Stage-by-Stage Breakdown: Paper Flaws vs. Our Resolutions

| Stage | Issue in the IEEE Paper | How We Resolved It | Effect on Results |
| :--- | :--- | :--- | :--- |
| **1. Offline Baseline** | Evaluated only on static 2017 CICIDS Friday DDoS CSVs using `batch=512` and ignored runtime RAM and feature extraction time. | Audited on Arduino Uno Q under both `batch=512` and realistic `batch=1`, plus cross-day shift (Thursday Infiltration). | Cross-day recall dropped to **9.09%**; `batch=1` latency jumped from 0.15 ms to **13.90 ms**; RAM hit **617 MB**. |
| **2. Live Deployment** | Never tested on live network packets or real-time flow extraction. | Deployed `cicflowmeter` on `wlan0` streaming live flows via HTTP POST to the model while firing real `hping3` and `nmap` attacks. | Accuracy collapsed to **1.92%** (**0.00% attack recall**, 0/3,622 attacks caught). |
| **3. Data & Scaling** | Frozen 2017 feature distributions and scaler do not match modern live network traffic. | Captured live benign and attack flows on the Uno Q, fitted a fresh scaler, and retrained the same BiLSTM with class-balanced loss. | Live accuracy recovered to **99.90%** (**99.92% recall**, **0.27% FPR**). RAM remained high at 345.2 MB. |
| **4. Architecture & Runtime** | Used a Bidirectional LSTM on single-row tabular flows (`seq_len=1`), and relied on heavy PyTorch + `qnnpack` at runtime. | Replaced `DNNBiLSTM` with `LeanIDSNet` (`37 -> 64 -> 32 -> 2` MLP + BatchNorm) and exported to **ONNX Runtime** (zero PyTorch imported). | Maintained **99.82% accuracy** (**99.93% recall**), cut RAM by **51.1%** (`168.9 MB`), and sped up inference to **0.76 ms**. |

---

## Master Benchmark Comparison (Arduino Uno Q)

| Scenario | Flows | Accuracy | Attack Recall | FPR | Infer Latency (`b=1`) | Prep Latency | Process RAM (RSS) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Paper Offline (Friday DDoS IID)** | 67,724 | 99.91% | 99.87% | 0.03% | 13.90 ms | Unmeasured | 617.0 MB |
| **2. Paper Cross-Day (Thursday Infiltration)** | 86,581 | 82.28% | 9.09% | 17.71% | 3.75 ms | Unmeasured | 634.4 MB |
| **3. Paper Live (Uno Q)** | 3,695 | **1.92%** | **0.00%** | 2.74% | ~4.8-8.5 ms | ~1.6-3.4 ms | 345.2 MB |
| **4. Retrained BiLSTM Live (Uno Q)** | 4,118 | **99.90%** | **99.92%** | **0.27%** | ~4.8-8.5 ms | ~1.6-3.4 ms | 345.2 MB |
| **5. Patched LeanIDSNet ONNX (Uno Q)** | 3,412 | **99.82%** | **99.93%** | 1.16% | **0.76 ms** | **3.52 ms** | **168.9 MB** |

---

## System Architecture

* **Arduino Uno Q (`unoq/`):**
  * `cicflowmeter` sniffs live packets on `wlan0` and streams 37-feature flow JSONs to `http://127.0.0.1:8080/predict`.
  * `demo_controller.py` (port `8081`) manages process lifecycles: switching scenarios kills the active runtime and boots the real PyTorch or ONNX server.
* **Traffic Generator (`traffic-gen/`):**
  * `traffic_api.py` (port `9090`) runs natively on Linux or inside Docker (`--net=host --cap-add=NET_RAW`) to fire repeatable benign bursts, SYN floods (`hping3`), Nmap SYN scans (`nmap -Pn -sS`), and UDP floods (`hping3 --udp -p 9999`).
* **Control Dashboard (`dashboard/dashboard.html`):**
  * Static HTML/JS interface opened on a laptop browser. Connects to the Uno Q (`:8081`) and Traffic Generator (`:9090`) to switch models, trigger real attacks, monitor live RSS/accuracy, and generate post-run reports.

---

## Repository Structure

```text
unoq-iot-ids-audit/
├── README.md                               # Project overview, benchmark tables, and demo runbook
├── .gitignore                              # Excludes venvs, caches, and raw 2017 CSVs
├── unoq/                                   # Code and models deployed on the Arduino Uno Q
│   ├── requirements.txt                    # Python dependencies from the Uno Q virtual environment
│   ├── scripts/
│   │   ├── demo_controller.py              # Port 8081: switches scenarios, stops runs, generates reports
│   │   ├── live_ids_server.py              # Port 8080: PyTorch BiLSTM live inference server
│   │   ├── live_ids_onnx.py                # Port 8080: PyTorch-free ONNX Runtime inference server
│   │   ├── train_live.py                   # Retrains the paper BiLSTM on live captured flows
│   │   └── train_patched_onnx.py           # Trains LeanIDSNet MLP and exports to ONNX
│   └── models/
│       ├── cicids_ga_quantised_model.pth   # Original 2017 CICIDS quantized BiLSTM (126.5 KB)
│       ├── friday_ga37_scaler.joblib       # Frozen 2017 Friday feature scaler
│       ├── cicids_ga_live_quantised.pth    # Live-retrained BiLSTM checkpoint
│       ├── live_ga37_scaler.joblib         # Live-fitted feature scaler
│       └── live_patched_mlp.onnx           # Patched LeanIDSNet ONNX model
├── traffic-gen/                            # Runs on laptop or homelab server
│   ├── Dockerfile                          # Portable Debian container with hping3 and nmap
│   └── traffic_api.py                      # Port 9090: HTTP API for repeatable benign and attack bursts
├── dashboard/                              # Runs in a local browser
│   └── dashboard.html                      # Live control panel, telemetry cards, and report viewer
└── data/                                   # Recorded evaluation datasets
    ├── master_unoq_dataset.csv             # Master appended dataset across all completed runs
    └── runs/                               # Per-run CSV logs (run_<timestamp>_<scenario>.csv)

---

## Quickstart & Live Demo Runbook

Connect both your **Arduino Uno Q** and **Laptop** to the same local network or mobile hotspot.

### 1. Arduino Uno Q (Terminal 1: Demo Controller)
```bash
hostname -I | awk '{print $1}'
pkill -f live_ids_ 2>/dev/null || true
python3 /home/arduino/iot-ids/projects/cicids/scripts/demo_controller.py

```

### 2. Arduino Uno Q (Terminal 2: Live Packet Sniffer)

```bash
sudo /home/arduino/iot-ids/venv/bin/cicflowmeter -i wlan0 -u [http://127.0.0.1:8080/predict](http://127.0.0.1:8080/predict)

```

### 3. Laptop (Terminal 1: Traffic & Attack API)

Run natively (requires `hping3` and `nmap`):

```bash
hostname -I | awk '{print $1}'
sudo python3 traffic-gen/traffic_api.py

```

Or via Docker:

```bash
cd traffic-gen
docker build -t iot-traffic-gen .
docker run -d --name traffic-gen --net=host --cap-add=NET_RAW iot-traffic-gen

```

### 4. Laptop Browser (`dashboard/dashboard.html`)

1. Open `dashboard/dashboard.html` and enter the **Uno Q IP** and **Traffic Gen IP**.
2. Click a scenario (**1. Paper BiLSTM**, **2. Retrained BiLSTM**, or **3. Patched LeanIDSNet ONNX**) and wait ~3 seconds for the green `UNO Q: ONLINE` badge.
3. Click **Full Attack Suite** and wait ~20 seconds after `Completed full_suite` so `cicflowmeter` flushes all active flows.
4. Click **Stop & Report** to stop the run, inspect the confusion matrix and hardware overhead, and archive the flows.

---

## Reports & Open Dataset

Every completed run is automatically logged and archived on the Arduino Uno Q:

* **Per-Run Logs:** `data/runs/run_<YYYYMMDD_HHMMSS>_<scenario>.csv`
* Contains all 37 CICIDS-mapped flow features, ground-truth `Label`, model `Pred`, `Attack_Prob`, `Prep_ms`, `Infer_ms`, and live `RSS_MB`.


* **Master Appended Dataset:** `data/master_unoq_dataset.csv`
* Every time **Stop & Report** is clicked on the dashboard, the run is tagged with `run_id`, `captured_at`, and `scenario`, then appended to `master_unoq_dataset.csv`.


* **Quick CLI Report Inspection:**
```bash
python3 -c '
import pandas as pd
df = pd.read_csv("data/master_unoq_dataset.csv")
print(df.groupby(["scenario", "Label", "Pred"]).size())
'

```



### Ground-Truth Labeling Note

To prevent management and OS broadcast traffic from polluting accuracy metrics when running on a single-laptop hotspot, the inference servers automatically ignore management ports (`22`, `8081`, `9090`) and label multicast/broadcast discovery traffic (`224.x`, `239.x`, `255.x`, ports `1900`/`5353`) as `BENIGN`. Only unicast traffic originating from the configured `--attacker-ip` is labeled `ATTACK`.

```

```
