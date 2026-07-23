"""Phase 5a: self-supervised training of TinyLM-Guard.

The model is trained ONLY on ambient (normal) driving captures with a next-token
objective — it never sees an attack label. It learns "what normal CAN traffic
sounds like"; intrusions are later flagged at inference by high prediction
surprise (see eval_lm.py). This is what lets it react to unseen / zero-day
attacks by context rather than by signature.

Split: the held-out test captures (train_lm and the RF baseline share the same
list so the two models are compared on identical captures) are excluded; one
ambient capture is reserved for validation loss + the anomaly threshold.

Usage:
    python src/model/train_lm.py --dataset road [--epochs 3] [--smoke]

Artifacts (models/):
    tinylm_<dataset>.pt        weights + ModelConfig + Vocab id_list
    tinylm_<dataset>.meta.json training config + final losses
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candata import (MODELS_DIR, Vocab, load_processed, encode_capture,
                     build_chunks, PAD)
from tinylm import TinyLM, ModelConfig

# Held-out captures — MUST match src/train/train.py TEST_GROUPS so TinyLM and the
# RF baseline are evaluated on exactly the same data. Masquerade twins of a test
# attack capture also go to the test side (handled by prefix match in eval).
TEST_ATTACK = [
    "correlated_signal_attack_1", "fuzzing_attack_1", "max_speedometer_attack_1",
    "reverse_light_off_attack_1", "reverse_light_on_attack_1",
]
TEST_AMBIENT = [
    "ambient_dyno_drive_basic_short", "ambient_dyno_idle_radio_infotainment",
    "ambient_highway_street_driving_diagnostics",
]
VAL_AMBIENT = "ambient_dyno_drive_extended_long"     # reserved for val + threshold


def is_ambient(cap: str) -> bool:
    return cap.startswith("ambient")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="road")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--context-frames", type=int, default=16)
    ap.add_argument("--max-train-tokens", type=int, default=40_000_000,
                    help="cap on training tokens (chunks) for a fast first run")
    ap.add_argument("--smoke", action="store_true",
                    help="tiny end-to-end run: 1 epoch, ~200k tokens")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.smoke:
        args.epochs, args.max_train_tokens = 1, 200_000

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev}  dataset={args.dataset}  smoke={args.smoke}")

    df = load_processed(args.dataset)
    vocab = Vocab.build_from(df)
    lut = vocab.id_lut(int(df["can_id"].max()))
    print(f"vocab: {len(vocab.id_list)} CAN IDs -> vocab_size {vocab.size}")

    # encode ambient training captures (exclude test + val ambient)
    train_streams, n_train_frames = [], 0
    for cap, g in df.groupby("capture", sort=True):
        if not is_ambient(cap) or cap in TEST_AMBIENT or cap == VAL_AMBIENT:
            continue
        s = encode_capture(g, lut)
        train_streams.append(s)
        n_train_frames += len(g)
    if not train_streams:
        raise SystemExit("no training ambient captures found")

    cfg = ModelConfig(vocab_size=vocab.size, d_model=args.d_model,
                      n_layers=args.layers, n_heads=args.heads,
                      context_frames=args.context_frames)
    chunks = build_chunks(train_streams, cfg.seq_len, args.max_train_tokens, rng)
    print(f"train: {len(train_streams)} ambient captures, "
          f"{n_train_frames:,} frames -> {len(chunks):,} chunks "
          f"({chunks.size:,} tokens, seq_len {cfg.seq_len})")

    # validation chunks from the reserved ambient capture
    val_g = df[df["capture"] == VAL_AMBIENT]
    val_chunks = build_chunks([encode_capture(val_g, lut)], cfg.seq_len,
                              2_000_000, rng) if len(val_g) else chunks[:256]

    model = TinyLM(cfg).to(dev)
    print(f"model params: {model.num_params():,} "
          f"(~{model.num_params()/1024:.0f} KB int8)")

    train_ds = TensorDataset(torch.from_numpy(chunks).long())
    val_ds = TensorDataset(torch.from_numpy(val_chunks).long())
    dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                    num_workers=2, drop_last=True, pin_memory=(dev == "cuda"))
    vdl = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * max(1, len(dl))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))

    def run_val() -> float:
        model.eval()
        tot, ntok = 0.0, 0
        with torch.no_grad():
            for (xb,) in vdl:
                xb = xb.to(dev)
                logits = model(xb).float()          # fp32: avoid fp16 overflow
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, cfg.vocab_size),
                    xb[:, 1:].reshape(-1), ignore_index=PAD, reduction="sum")
                tot += loss.item()
                ntok += (xb[:, 1:] != PAD).sum().item()
        model.train()
        return tot / max(1, ntok)

    print(f"training: {args.epochs} epochs, {len(dl)} steps/epoch")
    t0 = time.time()
    for ep in range(args.epochs):
        run_loss, seen = 0.0, 0
        for i, (xb,) in enumerate(dl):
            xb = xb.to(dev, non_blocking=True)
            with torch.autocast(dev, enabled=(dev == "cuda")):
                logits = model(xb)
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, cfg.vocab_size),
                    xb[:, 1:].reshape(-1), ignore_index=PAD)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += loss.item(); seen += 1
            if i % 200 == 0:
                print(f"  ep{ep} step {i}/{len(dl)} "
                      f"loss {run_loss/seen:.4f} lr {sched.get_last_lr()[0]:.2e}")
                run_loss, seen = 0.0, 0
        vloss = run_val()
        print(f"epoch {ep}: val loss {vloss:.4f}  ppl {np.exp(vloss):.2f}  "
              f"({time.time()-t0:.0f}s elapsed)")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = MODELS_DIR / f"tinylm_{args.dataset}.pt"
    torch.save({"state_dict": model.state_dict(),
                "config": cfg.to_dict(),
                "id_list": vocab.id_list}, ckpt)
    (MODELS_DIR / f"tinylm_{args.dataset}.meta.json").write_text(json.dumps({
        "args": vars(args), "final_val_loss": run_val(),
        "num_params": model.num_params(),
        "test_attack": TEST_ATTACK, "test_ambient": TEST_AMBIENT,
        "val_ambient": VAL_AMBIENT}, indent=2))
    print(f"saved -> {ckpt}")


if __name__ == "__main__":
    main()
