"""Firewall engines for the live demo.

Two interchangeable back ends behind one interface, so the demo shows the same
pipeline (stage-1 rule filter -> stage-2 GRU) whether or not the board is
plugged in:

  HardwareEngine  -- drives the real ESP32 over serial. Frames are injected as
                     "ID dlc b0..b7" hex lines and the firmware's own verdict
                     line is parsed back. This is the actual on-device firewall,
                     including its measured inference time.
  SimEngine       -- same rule tables (models/rules_road.json) and the same
                     trained GRU checkpoint (models/gru_road.pt) run in PyTorch,
                     with the hidden state carried frame-to-frame exactly as the
                     firmware carries it. Used when no board is attached.

Both return the same verdict dict, so the UI never needs to know which is live.
The UI does display the mode, because "real silicon" vs "same model in Python"
is a meaningful distinction to state honestly during a demo.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "model"))

RULE_NAMES = {
    1: "unknown CAN ID (not in learned allowlist)",
    2: "wrong DLC for this ID",
    3: "payload byte outside learned range",
    4: "arriving faster than this ID ever does (flood)",
}


class Verdict(dict):
    """verdict: FWD | DROP ; stage: rule | ai | none ; plus reason/nll/thr/us."""


# --------------------------------------------------------------------------
# shared stage-1 rule filter (mirrors firmware/esp32/src/main.cpp rule_check)
# --------------------------------------------------------------------------
class RuleFilter:
    def __init__(self, path: Path):
        d = json.loads(path.read_text())
        self.dlc = {int(k): v for k, v in d["dlc"].items()}
        self.bmin = {int(k): v for k, v in d["bmin"].items()}
        self.bmax = {int(k): v for k, v in d["bmax"].items()}
        self.min_gap = {int(k): v for k, v in d.get("min_gap", {}).items()}
        self.slack = d.get("rate_slack", 0.5)
        self._last = {}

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


# --------------------------------------------------------------------------
class SimEngine:
    """Stage 1 + stage 2 in PyTorch. Same weights the firmware runs."""

    mode = "SIMULATION (same model, running in Python)"
    supports_rule_toggle = True

    def __init__(self):
        import torch
        from candata import BYTE_OFFSET, FRAME_LEN, UNK_ID, ID_OFFSET, Vocab
        from grulm import GRULM, GRUConfig

        self.torch = torch
        self.BYTE_OFFSET, self.FRAME_LEN = BYTE_OFFSET, FRAME_LEN
        self.rules = RuleFilter(REPO / "models" / "rules_road.json")

        ck = torch.load(REPO / "models" / "gru_road.pt",
                        map_location="cpu", weights_only=False)
        self.cfg = GRUConfig(**ck["config"])
        self.model = GRULM(self.cfg)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.n_params = self.model.num_params()

        id_list = ck["id_list"]
        self.lut = {cid: ID_OFFSET + r for r, cid in enumerate(id_list)}
        self.unk = UNK_ID
        # Same operating point the firmware ships (see gru_vocab.h).
        self.threshold = 41.291
        self.h = None

    def reset(self):
        self.h = None
        self.rules._last.clear()

    def _tokens(self, can_id, payload):
        t = [self.lut.get(can_id, self.unk)]
        t += [self.BYTE_OFFSET + int(payload[i]) for i in range(8)]
        return t

    def check(self, can_id, dlc, payload, ts, rules_enabled=True) -> Verdict:
        # rules_enabled=False bypasses stage 1 so the AI's standalone ability is
        # visible -- otherwise the rule filter catches most attacks first and the
        # neural stage never gets to demonstrate anything.
        r = self.rules.check(can_id, dlc, payload, ts) if rules_enabled else 0
        if r != 0:
            return Verdict(verdict="DROP", stage="rule", rule=r,
                           reason=RULE_NAMES[r], nll=None,
                           thr=self.threshold, us=None)

        torch, F = self.torch, __import__("torch.nn.functional",
                                          fromlist=["F"])
        t0 = time.perf_counter()
        with torch.no_grad():
            x = torch.tensor([self._tokens(can_id, payload)], dtype=torch.long)
            h_top = (self.h[-1] if self.h is not None
                     else torch.zeros(1, self.cfg.d_model))
            logit0 = self.model.head(self.model.ln_f(h_top))
            logits, self.h = self.model(x, h0=self.h)
            logp0 = F.log_softmax(logit0.float(), dim=-1)[0]
            logp = F.log_softmax(logits.float(), dim=-1)[0]
            tgt = x[0]
            nll = -logp0[tgt[0]]
            nll = nll + -(logp[:-1].gather(-1, tgt[1:, None]).squeeze(-1)).sum()
            nll = float(nll)
        us = int((time.perf_counter() - t0) * 1e6)

        if nll > self.threshold:
            return Verdict(verdict="DROP", stage="ai", rule=0,
                           reason="AI: sequence not plausible in context",
                           nll=nll, thr=self.threshold, us=us)
        return Verdict(verdict="FWD", stage="none", rule=0, reason="normal",
                       nll=nll, thr=self.threshold, us=us)


# --------------------------------------------------------------------------
FWD_RE = re.compile(r"FWD nll=([\d.]+)<=thr=([\d.]+).*?\((\d+) us\)")
DROPLM_RE = re.compile(r"DROP lm nll=([\d.]+)>thr=([\d.]+).*?\((\d+) us\)")
DROPRULE_RE = re.compile(r"DROP rule=(\d+)")


class HardwareEngine:
    """Drives the real ESP32. Verdicts come from the firmware itself."""

    mode = "HARDWARE (live ESP32)"

    def __init__(self, port="/dev/ttyUSB0", baud=115200):
        import serial
        self.ser = serial.Serial()
        self.ser.port = port
        self.ser.baudrate = baud
        self.ser.timeout = 0.05
        self.ser.dtr = False
        self.ser.open()
        self.ser.setRTS(True); time.sleep(0.1); self.ser.setRTS(False)
        time.sleep(2.2)                      # let it boot
        self.banner = []
        t0 = time.time()
        while time.time() - t0 < 1.5:
            ln = self.ser.readline().decode(errors="replace").strip()
            if ln:
                self.banner.append(ln)
        self.ser.reset_input_buffer()
        self.threshold = 41.291
        self.n_params = 84608

    def reset(self):
        self.ser.setRTS(True); time.sleep(0.1); self.ser.setRTS(False)
        time.sleep(2.2)
        self.ser.reset_input_buffer()

    # rules_enabled is accepted for interface parity but ignored: the rule stage
    # is compiled into the firmware, so it cannot be switched off without
    # reflashing. The UI disables that control in hardware mode.
    supports_rule_toggle = False

    def check(self, can_id, dlc, payload, ts, rules_enabled=True) -> Verdict:
        line = f"{can_id:03X} {dlc} " + " ".join(f"{b:02X}" for b in payload[:8])
        self.ser.write((line + "\n").encode())
        self.ser.flush()
        deadline = time.time() + 2.0        # GRU is ~26ms; 2s is generous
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
                               reason=RULE_NAMES.get(r, f"rule {r}"),
                               nll=None, thr=self.threshold, us=None)
        return Verdict(verdict="TIMEOUT", stage="none", rule=0,
                       reason="no response from board", nll=None,
                       thr=self.threshold, us=None)


def build_engine(prefer_hardware=True, port="/dev/ttyUSB0"):
    """Hardware if it's there and answering, otherwise the Python model."""
    if prefer_hardware and Path(port).exists():
        try:
            eng = HardwareEngine(port)
            probe = eng.check(0x0BA, 8, [0x06, 0x98, 0x1E, 0x44, 0x10, 0, 0x0C, 0x90], 0.0)
            if probe["verdict"] != "TIMEOUT":
                return eng, None
            note = "board present but not responding; using simulation"
        except Exception as e:                      # noqa: BLE001 - demo robustness
            note = f"could not open {port} ({e}); using simulation"
    else:
        note = "no board detected; using simulation"
    return SimEngine(), note
