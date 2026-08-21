"""TinyLM-Guard live demo server.

Replays REAL frames from the ROAD dataset through the firewall (on the ESP32 if
it is plugged in, otherwise the identical model in Python) and streams every
verdict to a browser dashboard over SSE.

Every scenario uses HELD-OUT captures -- data the model never trained on -- and
carries ROAD's own ground-truth attack labels, so the dashboard can show live,
honest accuracy rather than a scripted animation.

    python demo/server.py            # auto-detect board, else simulation
    python demo/server.py --sim      # force simulation
    open http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from pathlib import Path

import pandas as pd
from flask import Flask, Response, jsonify, send_from_directory

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import build_engine                       # noqa: E402

BYTE_COLS = [f"b{i}" for i in range(8)]

# All held-out: never seen in training (see models/gru_road.meta.json).
SCENARIOS = {
    "normal": dict(
        capture="ambient_dyno_drive_basic_short", label="Normal driving",
        blurb="Real ambient traffic from a held-out drive. Nothing should be blocked.",
        n=140, attack_only=False),
    "fuzzing": dict(
        capture="fuzzing_attack_1", label="Fuzzing attack",
        blurb="Attacker sprays random/unknown CAN IDs. The rule stage should kill these instantly.",
        n=140, attack_only=False),
    "speedometer": dict(
        capture="max_speedometer_attack_1", label="Speedometer spoof",
        blurb="Forged speed readings injected on a legitimate ID.",
        n=140, attack_only=False),
    "reverse_light": dict(
        capture="reverse_light_on_attack_1", label="Reverse-light masquerade",
        blurb="The hard one: a valid ID carrying subtly forged data. Rules cannot see it.",
        n=140, attack_only=False),
    "correlated": dict(
        capture="correlated_signal_attack_1", label="Correlated-signal attack",
        blurb="Multiple related signals falsified together to stay self-consistent.",
        n=140, attack_only=False),
}

app = Flask(__name__, static_folder="static")
_events: queue.Queue = queue.Queue()
_state = {"running": False, "thread": None, "engine": None, "note": None,
          "stop": threading.Event()}
_df_cache = {}


def load_capture(name: str) -> pd.DataFrame:
    if name not in _df_cache:
        df = pd.read_parquet(REPO / "data" / "processed" / "road.parquet",
                             columns=["timestamp", "can_id", "dlc", "label",
                                      "capture"] + BYTE_COLS)
        for cap, g in df.groupby("capture"):
            _df_cache[cap] = g.reset_index(drop=True)
    return _df_cache[name]


def pick_window(g: pd.DataFrame, n: int) -> pd.DataFrame:
    """A window that shows normal traffic first, then the attack starting."""
    atk = g.index[g["label"] == 1]
    if len(atk) == 0:
        return g.iloc[:n]
    start = max(0, int(atk[0]) - n // 3)
    return g.iloc[start:start + n]


def emit(kind, **payload):
    _events.put(json.dumps({"kind": kind, **payload}))


def run_scenario(key: str, delay: float, rules_on: bool, thr: float):
    cfg = SCENARIOS[key]
    eng = _state["engine"]
    eng.reset()
    g = pick_window(load_capture(cfg["capture"]), cfg["n"])

    stats = dict(total=0, fwd=0, drop_rule=0, drop_ai=0,
                 attacks=0, attacks_blocked=0, benign=0, benign_blocked=0,
                 lat_sum=0, lat_n=0)
    emit("scenario", key=key, label=cfg["label"], blurb=cfg["blurb"],
         capture=cfg["capture"], n=len(g), rules_on=rules_on, thr=thr)

    t_base = float(g["timestamp"].iloc[0])
    for _, row in g.iterrows():
        if _state["stop"].is_set():
            break
        cid = int(row["can_id"]); dlc = int(row["dlc"])
        payload = [int(row[c]) for c in BYTE_COLS]
        ts = float(row["timestamp"]) - t_base
        is_atk = int(row["label"]) == 1

        v = eng.check(cid, dlc, payload, ts, rules_enabled=rules_on)
        # Re-apply the operator-selected threshold to the model's raw score, so
        # the slider works identically in both engines (the firmware reports its
        # nll, we just judge it here).
        if v["stage"] != "rule" and v["nll"] is not None:
            v["thr"] = thr
            if v["nll"] > thr:
                v["verdict"], v["stage"] = "DROP", "ai"
                v["reason"] = "AI: sequence not plausible in context"
            else:
                v["verdict"], v["stage"], v["reason"] = "FWD", "none", "normal"
        blocked = v["verdict"] == "DROP"

        stats["total"] += 1
        if blocked:
            stats["drop_rule" if v["stage"] == "rule" else "drop_ai"] += 1
        else:
            stats["fwd"] += 1
        if is_atk:
            stats["attacks"] += 1
            stats["attacks_blocked"] += int(blocked)
        else:
            stats["benign"] += 1
            stats["benign_blocked"] += int(blocked)
        if v.get("us"):
            stats["lat_sum"] += v["us"]; stats["lat_n"] += 1

        emit("frame",
             id=f"0x{cid:03X}", dlc=dlc,
             data=" ".join(f"{b:02X}" for b in payload[:dlc]),
             verdict=v["verdict"], stage=v["stage"], reason=v["reason"],
             nll=None if v["nll"] is None else round(v["nll"], 1),
             thr=round(v["thr"], 1), us=v["us"],
             truth="attack" if is_atk else "benign",
             correct=(blocked == is_atk),
             stats=dict(stats,
                        avg_us=int(stats["lat_sum"] / stats["lat_n"])
                        if stats["lat_n"] else 0))
        time.sleep(delay)

    emit("done", **stats)
    _state["running"] = False


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/status")
def status():
    eng = _state["engine"]
    return jsonify(mode=eng.mode, note=_state["note"],
                   threshold=eng.threshold, params=eng.n_params,
                   running=_state["running"],
                   rule_toggle=eng.supports_rule_toggle,
                   scenarios=[dict(key=k, label=v["label"], blurb=v["blurb"])
                              for k, v in SCENARIOS.items()])


@app.route("/api/run/<key>")
def run(key):
    if key not in SCENARIOS:
        return jsonify(error="unknown scenario"), 404
    if _state["running"]:
        return jsonify(error="already running"), 409
    from flask import request
    eng = _state["engine"]
    rules_on = request.args.get("rules", "1") != "0"
    if not eng.supports_rule_toggle:
        rules_on = True                     # firmware rules cannot be bypassed
    thr = float(request.args.get("thr", eng.threshold))

    _state["stop"].clear()
    _state["running"] = True
    delay = 0.02 if eng.mode.startswith("HARDWARE") else 0.05
    t = threading.Thread(target=run_scenario, args=(key, delay, rules_on, thr),
                         daemon=True)
    _state["thread"] = t
    t.start()
    return jsonify(ok=True)


@app.route("/api/stop")
def stop():
    _state["stop"].set()
    return jsonify(ok=True)


@app.route("/api/stream")
def stream():
    def gen():
        while True:
            try:
                yield f"data: {_events.get(timeout=15)}\n\n"
            except queue.Empty:
                yield ": keepalive\n\n"
    return Response(gen(), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache",
                             "X-Accel-Buffering": "no"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="force simulation mode")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--http-port", type=int, default=8000)
    args = ap.parse_args()

    print("loading firewall engine ...")
    eng, note = build_engine(prefer_hardware=not args.sim, port=args.port)
    _state["engine"], _state["note"] = eng, note
    print(f"  mode: {eng.mode}")
    if note:
        print(f"  note: {note}")
    print("warming up dataset ...")
    load_capture("ambient_dyno_drive_basic_short")
    print(f"\n  ->  http://127.0.0.1:{args.http_port}\n")
    app.run(host="127.0.0.1", port=args.http_port, threaded=True,
            debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
