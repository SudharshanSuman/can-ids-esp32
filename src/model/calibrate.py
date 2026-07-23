"""Phase 5d: per-CAN-ID anomaly calibration.

The single global NLL threshold under-fires on subtle masquerade attacks
(reverse-light, max-speedometer) because those forge one signal on ONE valid ID
whose normal surprise is low and stable — the deviation is large *relative to
that ID* but small in absolute terms, so it hides under the global threshold.

Fix: learn each ID's own normal NLL distribution (mean, std) on ambient data and
score a frame by its per-ID z-score  z = (nll - mean_id) / std_id.  A per-ID
threshold  thr_id = mean_id + K * std_id  is then equivalent to a global z-cut.
The table is tiny (a few floats per ID) and is exported to firmware verbatim.

This module ONLY fits and saves the calibration; eval_lm.py --per-id consumes it.

Usage:
    python src/model/calibrate.py --dataset road --k 6
Artifact: models/tinylm_<dataset>_idcal.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candata import (MODELS_DIR, Vocab, load_processed, encode_capture,
                     FRAME_LEN, ID_OFFSET)
from tinylm import TinyLM, ModelConfig
from train_lm import TEST_ATTACK, TEST_AMBIENT, is_ambient
from eval_lm import frame_nll


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="road")
    ap.add_argument("--k", type=float, default=6.0,
                    help="threshold = per-ID mean + k*std (higher = fewer FPs)")
    ap.add_argument("--min-count", type=int, default=200,
                    help="IDs rarer than this fall back to the global threshold")
    ap.add_argument("--global-percentile", type=float, default=99.5)
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(MODELS_DIR / f"tinylm_{args.dataset}.pt",
                    map_location=dev, weights_only=False)
    cfg = ModelConfig(**ck["config"])
    vocab = Vocab(id_list=ck["id_list"])
    model = TinyLM(cfg).to(dev)
    model.load_state_dict(ck["state_dict"])

    df = load_processed(args.dataset)
    lut = vocab.id_lut(int(df["can_id"].max()))

    # accumulate per-ID nll stats over the AMBIENT captures NOT used for testing
    # (attack captures and the 3 test ambients are excluded -> honest calibration)
    sums, sqs, cnts = {}, {}, {}
    all_nll = []
    for cap, g in df.groupby("capture", sort=True):
        if not is_ambient(cap) or cap in TEST_AMBIENT:
            continue
        stream = encode_capture(g, lut)
        nll = frame_nll(model, cfg, stream, dev)
        cid = g["can_id"].to_numpy()
        all_nll.append(nll)
        for c in np.unique(cid):
            m = cid == c
            sums[c] = sums.get(c, 0.0) + float(nll[m].sum())
            sqs[c] = sqs.get(c, 0.0) + float((nll[m] ** 2).sum())
            cnts[c] = cnts.get(c, 0) + int(m.sum())

    all_nll = np.concatenate(all_nll)
    global_thr = float(np.percentile(all_nll, args.global_percentile))

    per_id_threshold, per_id_stats = {}, {}
    for c in sorted(cnts):
        n = cnts[c]
        mean = sums[c] / n
        var = max(0.0, sqs[c] / n - mean ** 2)
        std = var ** 0.5
        per_id_stats[str(int(c))] = {"mean": mean, "std": std, "count": n}
        if n >= args.min_count and std > 1e-6:
            per_id_threshold[str(int(c))] = mean + args.k * std
        else:
            per_id_threshold[str(int(c))] = global_thr        # rare-ID fallback

    out = {"global_threshold": global_thr,
           "global_percentile": args.global_percentile, "k": args.k,
           "min_count": args.min_count,
           "per_id_threshold": per_id_threshold,
           "per_id_stats": per_id_stats}
    path = MODELS_DIR / f"tinylm_{args.dataset}_idcal.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"calibrated {len(per_id_threshold)} IDs "
          f"(global thr {global_thr:.2f}, k={args.k}) -> {path}")


if __name__ == "__main__":
    main()
