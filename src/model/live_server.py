"""Stage-2 live scorer — the PC-side half of the ESP8266 bridge.

The NodeMCU (firmware/esp8266_bridge) runs the fast rule filter on-device and
only forwards frames that PASS it, over WiFi, as a text line: "ID dlc b0..b7"
(hex). This process holds a live TinyLM token window and answers each frame
with "FWD" or "DROP nll=.. thr=..", exactly mirroring the C firmware's intended
tlm_frame_nll() logic (see firmware/esp32/src/tinylm_infer.cpp) — this script
IS the "simulated ESP32" stand-in until real ESP32 hardware is available.

Usage:
    python src/model/live_server.py --dataset road --port 8765
Then flash firmware/esp8266_bridge with SERVER_HOST=<this machine's IP>.
Find your IP with `hostname -I` (Linux).
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candata import MODELS_DIR, Vocab, FRAME_LEN, BYTE_OFFSET, PAD
from tinylm import TinyLM, ModelConfig


class LiveScorer:
    """Holds one rolling token window and scores each new frame's surprise."""

    def __init__(self, dataset: str, dev: str = "cpu"):
        ck = torch.load(MODELS_DIR / f"tinylm_{dataset}.pt",
                        map_location=dev, weights_only=False)
        self.cfg = ModelConfig(**ck["config"])
        self.vocab = Vocab(id_list=ck["id_list"])
        self.model = TinyLM(self.cfg).to(dev)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.dev = dev
        self.lut = self.vocab.id_lut(4095)     # ROAD ids are dense up to 4095

        cal_path = MODELS_DIR / f"tinylm_{dataset}_idcal.json"
        self.threshold = (json.loads(cal_path.read_text())["global_threshold"]
                         if cal_path.exists() else 40.0)

        self.window = deque([PAD] * self.cfg.seq_len, maxlen=self.cfg.seq_len)
        print(f"LiveScorer: {self.model.num_params():,} params, "
              f"seq_len={self.cfg.seq_len}, threshold={self.threshold:.2f}, "
              f"device={dev}")

    @torch.no_grad()
    def score(self, can_id: int, dlc: int, payload: list[int]) -> tuple[bool, float]:
        tok_id = int(self.lut[can_id]) if can_id < len(self.lut) else self.vocab.size - 1
        frame_tokens = [tok_id] + [BYTE_OFFSET + b for b in payload[:8]]
        while len(frame_tokens) < FRAME_LEN:
            frame_tokens.append(BYTE_OFFSET)          # pad short DLC with byte-0 token
        self.window.extend(frame_tokens)              # deque maxlen auto-drops oldest

        xb = torch.tensor([list(self.window)], dtype=torch.long, device=self.dev)
        logits = self.model(xb).float()
        logp = F.log_softmax(logits, dim=-1)
        tgt = xb[:, -FRAME_LEN:]
        pred = logp[:, -FRAME_LEN - 1:-1, :]
        nll = -pred.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
        total = float(nll.sum().item())
        return total <= self.threshold, total


def parse_line(line: str):
    parts = line.strip().split()
    if len(parts) < 2:
        return None
    can_id = int(parts[0], 16)
    dlc = int(parts[1])
    payload = [int(x, 16) for x in parts[2:2 + dlc]]
    return can_id, dlc, payload


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="road")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="0.0.0.0")
    args = ap.parse_args()

    scorer = LiveScorer(args.dataset)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"listening on {args.host}:{args.port} — waiting for the NodeMCU...")

    while True:
        conn, addr = srv.accept()
        print(f"connected: {addr}")
        f = conn.makefile("rw")
        try:
            for line in f:
                parsed = parse_line(line)
                if parsed is None:
                    continue
                can_id, dlc, payload = parsed
                t0 = time.time()
                ok, nll = scorer.score(can_id, dlc, payload)
                dt = (time.time() - t0) * 1000
                verdict = "FWD" if ok else f"DROP nll={nll:.1f}>thr={scorer.threshold:.1f}"
                print(f"  id=0x{can_id:03X} dlc={dlc} -> {verdict}  ({dt:.1f}ms)")
                f.write(verdict + "\n"); f.flush()
        except (ConnectionResetError, BrokenPipeError):
            pass
        print(f"disconnected: {addr}")


if __name__ == "__main__":
    main()
