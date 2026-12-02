import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

status = {"running": False, "last_profile": "IDLE", "log": "Ready."}

def run_profile(profile, target_ip):
    status["running"] = True
    status["last_profile"] = profile
    status["log"] = f"Running {profile} against {target_ip}..."
    cmds = {
        "benign": f"for i in $(seq 1 25); do curl -s --max-time 2 http://{target_ip}:8081/stats > /dev/null; ping -c 1 -W 1 {target_ip} > /dev/null; sleep 0.2; done",
        "syn_flood": f"timeout 10 hping3 -S -p 8080 -i u10000 {target_ip} || true",
        "port_scan": f"nmap -Pn -sS -T4 -p 1-1000 {target_ip}",
        "udp_flood": f"timeout 10 hping3 --udp -p 9999 -i u10000 {target_ip} || true",
        "full_suite": (
            f"timeout 8 hping3 -S -p 8080 -i u10000 {target_ip} || true; "
            f"nmap -Pn -sS -T4 -p 1-500 {target_ip}; "
            f"timeout 8 hping3 --udp -p 9999 -i u10000 {target_ip} || true"
        ),
    }
    cmd = cmds.get(profile)
    if cmd:
        subprocess.run(["bash", "-c", cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        status["log"] = f"Completed {profile} against {target_ip}."
    status["running"] = False

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args): return
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
    def do_OPTIONS(self):
        self.send_response(200); self._cors(); self.end_headers()
    def do_GET(self):
        self.send_response(200); self._cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(status).encode())
    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode())
        if not status["running"]:
            threading.Thread(target=run_profile, args=(body["profile"], body["target_ip"]), daemon=True).start()
        self.send_response(200); self._cors(); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps(status).encode())

if __name__ == "__main__":
    print("Traffic Generator API listening on 0.0.0.0:9090")
    HTTPServer(("0.0.0.0", 9090), Handler).serve_forever()
