"""TinyLM-Guard portable demo server.

Standard library only apart from NumPy (and pyserial, needed solely to talk to
the board). No Flask, no PyTorch, no dataset file -- so the bundle installs
almost anywhere and stays small.

    python app/server.py            # auto-detect board, else simulation
    python app/server.py --sim      # force simulation
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from engine import build_engine, load_scenarios          # noqa: E402

META = {
    "normal": ("Normal driving",
               "Real ambient traffic from a held-out drive. Nothing should be blocked."),
    "fuzzing": ("Fuzzing attack",
                "Attacker sprays random/unknown CAN IDs. The rule stage should kill these instantly."),
    "speedometer": ("Speedometer spoof",
                    "Forged speed readings injected on a legitimate ID."),
    "reverse_light": ("Reverse-light masquerade",
                      "The hard one: a valid ID carrying subtly forged data. Rules cannot see it."),
    "correlated": ("Correlated-signal attack",
                   "Multiple related signals falsified together to stay self-consistent."),
}

S = {"running": False, "engine": None, "note": None,
     "stop": threading.Event(), "scen": None}
_subs: list[queue.Queue] = []
_subs_lock = threading.Lock()


def emit(kind, **payload):
    msg = json.dumps({"kind": kind, **payload})
    with _subs_lock:
        for q in list(_subs):
            q.put(msg)


def run_scenario(key, delay, rules_on, thr, limit):
    eng = S["engine"]
    eng.reset()
    sc = S["scen"][key]
    frames = sc["frames"][:limit]
    label, blurb = META[key]
    st = dict(total=0, fwd=0, drop_rule=0, drop_ai=0, attacks=0,
              attacks_blocked=0, benign=0, benign_blocked=0, lat_sum=0, lat_n=0)
    emit("scenario", key=key, label=label, blurb=blurb, capture=sc["capture"],
         n=len(frames), rules_on=rules_on, thr=thr)

    for ts, cid, dlc, lab, *payload in frames:
        if S["stop"].is_set():
            break
        v = eng.check(cid, dlc, payload, ts, rules_enabled=rules_on)
        # Judge the model's raw score against the operator-chosen threshold, so
        # the slider behaves identically on hardware and in simulation.
        if v["stage"] != "rule" and v["nll"] is not None:
            v["thr"] = thr
            if v["nll"] > thr:
                v["verdict"], v["stage"] = "DROP", "ai"
                v["reason"] = "AI: sequence not plausible in context"
            else:
                v["verdict"], v["stage"], v["reason"] = "FWD", "none", "normal"
        blocked = v["verdict"] == "DROP"
        is_atk = lab == 1

        st["total"] += 1
        if blocked:
            st["drop_rule" if v["stage"] == "rule" else "drop_ai"] += 1
        else:
            st["fwd"] += 1
        if is_atk:
            st["attacks"] += 1; st["attacks_blocked"] += int(blocked)
        else:
            st["benign"] += 1; st["benign_blocked"] += int(blocked)
        if v.get("us"):
            st["lat_sum"] += v["us"]; st["lat_n"] += 1

        emit("frame", id=f"0x{cid:03X}", dlc=dlc,
             data=" ".join(f"{b:02X}" for b in payload[:dlc]),
             verdict=v["verdict"], stage=v["stage"], reason=v["reason"],
             nll=None if v["nll"] is None else round(v["nll"], 1),
             thr=round(v["thr"], 1), us=v["us"],
             truth="attack" if is_atk else "benign",
             correct=(blocked == is_atk),
             stats=dict(st, avg_us=int(st["lat_sum"] / st["lat_n"])
                        if st["lat_n"] else 0))
        time.sleep(delay)

    emit("done", **st)
    S["running"] = False


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):                     # keep the console clean
        pass

    def _send(self, code, body: bytes, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        p, qs = u.path, parse_qs(u.query)

        if p in ("/", "/index.html"):
            f = HERE / "static" / "index.html"
            return self._send(200, f.read_bytes(), "text/html; charset=utf-8")

        if p == "/api/status":
            e = S["engine"]
            return self._json(dict(
                mode=e.mode, note=S["note"], threshold=e.threshold,
                params=int(e.n_params), running=S["running"],
                rule_toggle=e.supports_rule_toggle,
                scenarios=[dict(key=k, label=META[k][0], blurb=META[k][1])
                           for k in S["scen"]]))

        if p.startswith("/api/run/"):
            key = p.rsplit("/", 1)[-1]
            if key not in S["scen"]:
                return self._json({"error": "unknown scenario"}, 404)
            if S["running"]:
                return self._json({"error": "already running"}, 409)
            e = S["engine"]
            rules_on = qs.get("rules", ["1"])[0] != "0"
            if not e.supports_rule_toggle:
                rules_on = True
            thr = float(qs.get("thr", [e.threshold])[0])
            limit = int(qs.get("n", ["140"])[0])
            S["stop"].clear(); S["running"] = True
            delay = 0.02 if e.mode.startswith("HARDWARE") else 0.04
            threading.Thread(target=run_scenario,
                             args=(key, delay, rules_on, thr, limit),
                             daemon=True).start()
            return self._json({"ok": True})

        if p == "/api/stop":
            S["stop"].set()
            return self._json({"ok": True})

        if p == "/api/stream":
            q: queue.Queue = queue.Queue()
            with _subs_lock:
                _subs.append(q)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                while True:
                    try:
                        msg = q.get(timeout=15)
                        self.wfile.write(f"data: {msg}\n\n".encode())
                    except queue.Empty:
                        self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                with _subs_lock:
                    if q in _subs:
                        _subs.remove(q)
            return

        self._send(404, b"not found", "text/plain")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="force simulation mode")
    ap.add_argument("--port", default=None, help="serial port of the ESP32")
    ap.add_argument("--http-port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    print("TinyLM-Guard demo starting ...")
    eng, note = build_engine(prefer_hardware=not args.sim, port=args.port)
    S["engine"], S["note"] = eng, note
    S["scen"] = load_scenarios()
    print(f"  mode : {eng.mode}")
    print(f"  note : {note}")

    url = f"http://127.0.0.1:{args.http_port}"
    print(f"\n  ->  {url}\n  (Ctrl+C to stop)\n")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    srv = ThreadingHTTPServer(("127.0.0.1", args.http_port), Handler)
    srv.daemon_threads = True
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("stopped")


if __name__ == "__main__":
    main()
