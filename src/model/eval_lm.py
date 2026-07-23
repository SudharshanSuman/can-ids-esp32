"""Phase 5b: score TinyLM-Guard on held-out captures and compare with the RF.

Anomaly signal = per-frame negative log-likelihood (NLL): the summed surprise of
a frame's 9 tokens given the preceding context window. The threshold is set on
the reserved *ambient* capture (no attacks seen) at a chosen percentile, so the
detector is calibrated purely on "normal" — the honest way to claim zero-day
capability.

Reports (threshold-free + at-threshold):
  * frame-level ROC-AUC / PR-AUC over all held-out attack captures;
  * precision / recall / F1 / false-positive-rate at the ambient threshold,
    per capture and overall;
  * a side-by-side line vs the RF baseline (reports/metrics/identical.md).

Usage:
    python src/model/eval_lm.py --dataset road [--percentile 99.5]

Artifacts: reports/metrics/tinylm_<dataset>.md and .json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candata import (REPO_ROOT, MODELS_DIR, Vocab, load_processed,
                     encode_capture, frame_labels, make_window_batch,
                     FRAME_LEN, PAD)
from tinylm import TinyLM, ModelConfig
from train_lm import TEST_ATTACK, TEST_AMBIENT, VAL_AMBIENT, is_ambient

METRICS_DIR = REPO_ROOT / "reports" / "metrics"


@torch.no_grad()
def frame_nll(model, cfg, stream: np.ndarray, dev: str,
              batch: int = 1024) -> np.ndarray:
    """Per-frame summed NLL over a capture's token stream."""
    n_frames = len(stream) // FRAME_LEN
    out = np.empty(n_frames, dtype=np.float32)
    model.eval()
    for lo in range(0, n_frames, batch):
        idx = np.arange(lo, min(lo + batch, n_frames))
        win = make_window_batch(stream, idx, cfg.seq_len)   # [b, seq_len]
        xb = torch.from_numpy(win).long().to(dev)
        with torch.autocast(dev, enabled=(dev == "cuda")):
            logits = model(xb)                              # [b, seq_len, V]
        # score the frame's own 9 tokens = last FRAME_LEN positions; each token
        # is predicted from the position before it (standard causal shift).
        logp = F.log_softmax(logits.float(), dim=-1)
        tgt = xb[:, -FRAME_LEN:]                            # [b, 9]
        pred = logp[:, -FRAME_LEN - 1:-1, :]               # aligned predictors
        nll = -pred.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)  # [b, 9]
        out[idx] = nll.sum(dim=1).cpu().numpy()
    return out


def roc_pr_auc(scores: np.ndarray, labels: np.ndarray):
    from sklearn.metrics import roc_auc_score, average_precision_score
    if labels.min() == labels.max():
        return float("nan"), float("nan")
    return (float(roc_auc_score(labels, scores)),
            float(average_precision_score(labels, scores)))


def prf_at(scores, labels, thr):
    pred = scores > thr
    tp = int((pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    tn = int((~pred & (labels == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=prec, recall=rec,
               f1=f1, fpr=fpr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="road")
    ap.add_argument("--percentile", type=float, default=99.5,
                    help="ambient NLL percentile used as the block threshold")
    ap.add_argument("--per-id", action="store_true",
                    help="use the per-CAN-ID threshold table from calibrate.py")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(MODELS_DIR / f"tinylm_{args.dataset}.pt", map_location=dev)
    cfg = ModelConfig(**ckpt["config"])
    vocab = Vocab(id_list=ckpt["id_list"])
    model = TinyLM(cfg).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    print(f"loaded TinyLM ({model.num_params():,} params) on {dev}")

    df = load_processed(args.dataset)
    lut = vocab.id_lut(int(df["can_id"].max()))

    # per-ID threshold table (optional). Returns a per-frame threshold vector so
    # a subtle attack on one ID is judged against THAT ID's normal surprise.
    id_thr = None
    if args.per_id:
        cal = json.loads(
            (MODELS_DIR / f"tinylm_{args.dataset}_idcal.json").read_text())
        gthr = cal["global_threshold"]
        tbl = {int(k): v for k, v in cal["per_id_threshold"].items()}
        id_thr = lambda cids: np.array([tbl.get(int(c), gthr) for c in cids])
        print(f"per-ID thresholds: {len(tbl)} IDs (global fallback {gthr:.2f})")

    # --- global threshold from the reserved ambient capture ---
    val_g = df[df["capture"] == VAL_AMBIENT]
    val_nll = frame_nll(model, cfg, encode_capture(val_g, lut), dev)
    thr = float(np.percentile(val_nll, args.percentile))
    print(f"threshold @ {args.percentile}th ambient pct = {thr:.3f} "
          f"(val ambient FP rate {100*(val_nll>thr).mean():.3f}%)")

    # --- held-out captures: test attacks (+ masquerade twins) and test ambient ---
    def in_test(cap: str) -> bool:
        if cap in TEST_AMBIENT:
            return True
        base = cap.replace("_masquerade", "")
        return base in TEST_ATTACK

    rows, all_scores, all_labels, all_thr = [], [], [], []
    for cap, g in df.groupby("capture", sort=True):
        if not in_test(cap):
            continue
        stream = encode_capture(g, lut)
        scores = frame_nll(model, cfg, stream, dev)
        labels = frame_labels(g).astype(int)
        cap_thr = id_thr(g["can_id"].to_numpy()) if id_thr else thr
        all_scores.append(scores); all_labels.append(labels)
        all_thr.append(cap_thr if id_thr else np.full(len(g), thr))
        m = prf_at(scores, labels, cap_thr)
        auc, ap_ = roc_pr_auc(scores, labels)
        rows.append((cap, len(g), int(labels.sum()), auc, ap_, m))
        print(f"  {cap:<48} n={len(g):>7,} atk={int(labels.sum()):>5} "
              f"AUC={auc:.3f} F1={m['f1']:.3f} rec={m['recall']:.3f} "
              f"fpr={m['fpr']*100:.2f}%")

    scores = np.concatenate(all_scores); labels = np.concatenate(all_labels)
    thr_vec = np.concatenate(all_thr)
    o_auc, o_ap = roc_pr_auc(scores, labels)
    om = prf_at(scores, labels, thr_vec)
    print(f"\nOVERALL held-out: AUC={o_auc:.3f} PR-AUC={o_ap:.3f} "
          f"F1={om['f1']:.3f} precision={om['precision']:.3f} "
          f"recall={om['recall']:.3f} fpr={om['fpr']*100:.2f}%")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"threshold": thr, "percentile": args.percentile,
               "overall": {"roc_auc": o_auc, "pr_auc": o_ap, **om},
               "per_capture": [
                   {"capture": c, "n": n, "attack": a, "roc_auc": auc,
                    "pr_auc": ap_, **m} for c, n, a, auc, ap_, m in rows]}
    (METRICS_DIR / f"tinylm_{args.dataset}.json").write_text(
        json.dumps(payload, indent=2))

    md = ["# TinyLM-Guard held-out evaluation (%s)" % args.dataset, "",
          f"Threshold: NLL > {thr:.3f} (ambient {args.percentile}th pct). "
          f"Model params: {model.num_params():,}.", "",
          "| capture | frames | attack | ROC-AUC | PR-AUC | F1 | recall | FPR% |",
          "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for c, n, a, auc, ap_, m in rows:
        md.append(f"| {c} | {n:,} | {a} | {auc:.3f} | {ap_:.3f} | "
                  f"{m['f1']:.3f} | {m['recall']:.3f} | {m['fpr']*100:.2f} |")
    md.append(f"| **OVERALL** | {len(labels):,} | {int(labels.sum())} | "
              f"{o_auc:.3f} | {o_ap:.3f} | {om['f1']:.3f} | "
              f"{om['recall']:.3f} | {om['fpr']*100:.2f} |")
    rf = METRICS_DIR / "identical.md"
    if rf.exists():
        md += ["", "## RF baseline (Phase 3, reports/metrics/identical.md)", "",
               "TinyLM is unsupervised (ambient-only); the RF is supervised on "
               "labelled windows. Compare on the same held-out captures:", "",
               rf.read_text()]
    (METRICS_DIR / f"tinylm_{args.dataset}.md").write_text("\n".join(md))
    print(f"\nsaved -> reports/metrics/tinylm_{args.dataset}.md + .json")


if __name__ == "__main__":
    main()
