"""Firewall engines for the portable demo — NumPy only, no PyTorch.

The GRU recurrence here is the same one verified in
src/model/parity_check_gru.py against the PyTorch reference (max difference
1.4e-5, i.e. float noise) and against the C firmware. Dropping PyTorch takes
the bundle from 5.4 GB to ~100 MB and removes the CUDA dependency entirely,
which is what makes this runnable on an arbitrary machine.

Two back ends behind one interface:
  HardwareEngine -- drives a real ESP32 over serial, parses the firmware's own
                    verdict lines. Used automatically when a board is present.
  NumpyEngine    -- same rule tables and same trained weights, in NumPy.
"""

from __future__ import annotations

import gzip
import json
import re
import time
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
FRAME_LEN = 9
BYTE_OFFSET = 3
UNK_ID = 2
ID_OFFSET = 3 + 256

RULE_NAMES = {
    1: "unknown CAN ID (not in learned allowlist)",
    2: "wrong DLC for this ID",
    3: "payload byte outside learned range",
    4: "arriving faster than this ID ever does (flood)",
}
# Operating point shipped in the firmware (gru_vocab.h).
THRESHOLD = 41.291


class Verdict(dict):
    pass


class RuleFilter:
    """Stage 1 — mirrors firmware/esp32/src/main.cpp rule_check()."""

    def __init__(self, path: Path):
        d = json.loads(path.read_text())
        self.dlc = {int(k): v for k, v in d["dlc"].items()}
        self.bmin = {int(k): v for k, v in d["bmin"].items()}
        self.bmax = {int(k): v for k, v in d["bmax"].items()}
        self.min_gap = {int(k): v for k, v in d.get("min_gap", {}).items()}
        self.slack = d.get("rate_slack", 0.5)
        self._last: dict[int, float] = {}

    def reset(self):
        self._last.clear()

    def check(self, can_id, dlc, payload, ts) -> int:
        if can_id not in self.dlc:
            return 1
        if dlc != self.dlc[can_id]:
            return 2
        lo, hi = self.bmin[can_id], self.bmax[can_id]
        for i in range(min(dlc, 8)):
            if payload[i] < lo[i] or payload[i] > hi[i]:
                return 3
        gap = self.min_gap.get(can_id, 0.0)
        last = self._last.get(can_id)
        if gap > 0 and last is not None and (ts - last) < self.slack * gap:
            self._last[can_id] = ts
            return 4
        self._last[can_id] = ts
        return 0


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyEngine:
    mode = "SIMULATION (same trained model, NumPy)"
    supports_rule_toggle = True

    def __init__(self):
        z = np.load(ASSETS / "gru_weights.npz")
        self.tok = z["tok.weight"].astype(np.float32)
        self.slot = z["slot.weight"].astype(np.float32)
        self.w_ih = z["gru.weight_ih_l0"].astype(np.float32)
        self.w_hh = z["gru.weight_hh_l0"].astype(np.float32)
        self.b_ih = z["gru.bias_ih_l0"].astype(np.float32)
        self.b_hh = z["gru.bias_hh_l0"].astype(np.float32)
        self.ln_w = z["ln_f.weight"].astype(np.float32)
        self.ln_b = z["ln_f.bias"].astype(np.float32)
        self.D = int(z["d_model"][0])
        self.lut = {int(c): ID_OFFSET + r for r, c in enumerate(z["id_list"])}
        self.n_params = (self.tok.size + self.slot.size + self.w_ih.size +
                         self.w_hh.size + self.b_ih.size + self.b_hh.size +
                         self.ln_w.size + self.ln_b.size)
        self.rules = RuleFilter(ASSETS / "rules_road.json")
        self.threshold = THRESHOLD
        self.h = np.zeros(self.D, dtype=np.float32)

    def reset(self):
        self.h = np.zeros(self.D, dtype=np.float32)
        self.rules.reset()

    def _tokens(self, can_id, payload):
        return [self.lut.get(can_id, UNK_ID)] + \
               [BYTE_OFFSET + int(payload[i]) for i in range(8)]

    def _frame_nll(self, tokens) -> float:
        """One frame: for each token, score it from the current hidden state,
        then advance the state with it. State persists across frames, exactly
        as the firmware does."""
        D, h = self.D, self.h
        total = 0.0
        for t, tid in enumerate(tokens):
            hn = (h - h.mean()) / np.sqrt(h.var() + 1e-5) * self.ln_w + self.ln_b
            logits = self.tok @ hn
            mx = logits.max()
            total += float(mx + np.log(np.exp(logits - mx).sum()) - logits[tid])

            x = self.tok[tid] + self.slot[t]
            gi = self.w_ih @ x + self.b_ih
            gh = self.w_hh @ h + self.b_hh
            r = _sigmoid(gi[:D] + gh[:D])
            zg = _sigmoid(gi[D:2 * D] + gh[D:2 * D])
            n = np.tanh(gi[2 * D:3 * D] + r * gh[2 * D:3 * D])
            h = (1 - zg) * n + zg * h
        self.h = h
        return total

    def check(self, can_id, dlc, payload, ts, rules_enabled=True) -> Verdict:
        r = self.rules.check(can_id, dlc, payload, ts) if rules_enabled else 0
        if r != 0:
            return Verdict(verdict="DROP", stage="rule", rule=r,
                           reason=RULE_NAMES[r], nll=None,
                           thr=self.threshold, us=None)
        t0 = time.perf_counter()
        nll = self._frame_nll(self._tokens(can_id, payload))
        us = int((time.perf_counter() - t0) * 1e6)
        if nll > self.threshold:
            return Verdict(verdict="DROP", stage="ai", rule=0,
                           reason="AI: sequence not plausible in context",
                           nll=nll, thr=self.threshold, us=us)
        return Verdict(verdict="FWD", stage="none", rule=0, reason="normal",
                       nll=nll, thr=self.threshold, us=us)


FWD_RE = re.compile(r"FWD nll=([\d.]+)<=thr=([\d.]+).*?\((\d+) us\)")
DROPLM_RE = re.compile(r"DROP lm nll=([\d.]+)>thr=([\d.]+).*?\((\d+) us\)")
DROPRULE_RE = re.compile(r"DROP rule=(\d+)")


class HardwareEngine:
    mode = "HARDWARE (live ESP32)"
    supports_rule_toggle = False        # rules are compiled into the firmware

    def __init__(self, port):
        import serial
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = 115200
        self.ser.timeout = 0.05
        self.ser.dtr = False
        self.ser.open()
        self.ser.setRTS(True); time.sleep(0.1); self.ser.setRTS(False)
        time.sleep(2.2)
        self.ser.reset_input_buffer()
        self.threshold = THRESHOLD
        self.n_params = 84608

    def reset(self):
        self.ser.setRTS(True); time.sleep(0.1); self.ser.setRTS(False)
        time.sleep(2.2)
        self.ser.reset_input_buffer()

    def check(self, can_id, dlc, payload, ts, rules_enabled=True) -> Verdict:
        line = f"{can_id:03X} {dlc} " + " ".join(f"{b:02X}" for b in payload[:8])
        self.ser.write((line + "\n").encode()); self.ser.flush()
        deadline = time.time() + 2.0
        while time.time() < deadline:
            ln = self.ser.readline().decode(errors="replace").strip()
            if not ln or "profile" in ln or "self-test" in ln or "BUS-OFF" in ln:
                continue
            m = FWD_RE.search(ln)
            if m:
                return Verdict(verdict="FWD", stage="none", rule=0,
                               reason="normal", nll=float(m.group(1)),
                               thr=float(m.group(2)), us=int(m.group(3)))
            m = DROPLM_RE.search(ln)
            if m:
                return Verdict(verdict="DROP", stage="ai", rule=0,
                               reason="AI: sequence not plausible in context",
                               nll=float(m.group(1)), thr=float(m.group(2)),
                               us=int(m.group(3)))
            m = DROPRULE_RE.search(ln)
            if m:
                r = int(m.group(1))
                return Verdict(verdict="DROP", stage="rule", rule=r,
                               reason=RULE_NAMES.get(r, f"rule {r}"), nll=None,
                               thr=self.threshold, us=None)
        return Verdict(verdict="TIMEOUT", stage="none", rule=0,
                       reason="no response from board", nll=None,
                       thr=self.threshold, us=None)


def find_port():
    """First plausible USB-serial device, across Linux/macOS/Windows."""
    try:
        from serial.tools import list_ports
    except Exception:                                   # noqa: BLE001
        return None
    for p in list_ports.comports():
        d = (p.device or "") + " " + (p.description or "")
        if any(k in d for k in ("USB", "ACM", "usbserial", "COM", "CH340",
                                "CP210", "wchusb")):
            return p.device
    return None


def build_engine(prefer_hardware=True, port=None):
    if prefer_hardware:
        port = port or find_port()
        if port:
            try:
                eng = HardwareEngine(port)
                probe = eng.check(0x0BA, 8,
                                  [0x06, 0x98, 0x1E, 0x44, 0x10, 0, 0x0C, 0x90], 0.0)
                if probe["verdict"] != "TIMEOUT":
                    return eng, f"connected on {port}"
                note = f"board on {port} did not answer; using simulation"
            except Exception as e:                      # noqa: BLE001
                note = f"could not open {port} ({e}); using simulation"
        else:
            note = "no board detected; using simulation"
    else:
        note = "simulation forced (--sim)"
    return NumpyEngine(), note


def load_scenarios():
    with gzip.open(ASSETS / "demo_frames.json.gz", "rt") as f:
        return json.load(f)
