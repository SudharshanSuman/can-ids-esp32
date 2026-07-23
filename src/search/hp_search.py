"""Phase 5f: constrained architecture search for the best TinyLM in the free
on-device memory budget.

Sweeps model shape (d_model, layers, heads, d_ff, context_frames) and, for the
configs that FIT the ESP32 budget (src/search/budget.py), trains each on ambient
traffic and scores held-out attacks — then reports the Pareto front of detection
quality vs. on-device cost. The winner is the config with the best held-out
ROC-AUC that still fits RAM/flash with margin.

Two modes:
  --plan   enumerate the grid, keep the ones that fit the budget, and print the
           estimated wall-clock to train them ALL. No torch, no training. Use
           this to decide the run before committing the GPU.
  --run    actually train+eval each surviving config (long). Writes a leaderboard
           to reports/metrics/hp_search.{csv,md}.

Per-config training is deliberately CHEAP (fewer tokens/epochs than the final
model) — enough to RANK configs. Re-train the winner at full budget afterwards.

Usage:
    python src/search/hp_search.py --plan
    python src/search/hp_search.py --run --epochs 3 --max-tokens 30000000
"""

from __future__ import annotations

import argparse
import csv
import gc
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "model"))
from budget import Arch, MODEL_RAM_BUDGET, FLASH_MODEL_BUDGET, KB

REPO_ROOT = Path(__file__).resolve().parents[2]
METRICS_DIR = REPO_ROOT / "reports" / "metrics"

# ---- the grid ----
GRID = dict(
    d_model=[32, 48, 64, 96, 128],
    n_layers=[1, 2, 3],
    n_heads=[2, 4, 8],
    d_ff_mult=[2, 4],                 # d_ff = mult * d_model
    context_frames=[8, 16, 32],
)

# ---- throughput model for the --plan time estimate ----
# Calibrated from the real reference run on this RTX 4070:
#   d=64,L=2,seq=144 trained 6 epochs x 120M tokens = 261 s.
#   => 720M token-steps / 261 s ~= 2.76e6 token-steps/s at "cost 1.0".
# Per-token cost scales ~ with FLOPs: layers*(d^2 + seq*d). We normalise every
# config's cost to that reference so the estimate tracks bigger/wider models.
REF_TOKENS_PER_S = 2.76e6
REF_D, REF_L, REF_SEQ = 64, 2, 144
REF_COST = REF_L * (REF_D * REF_D + REF_SEQ * REF_D)


def config_cost(a: Arch) -> float:
    return a.n_layers * (a.d_model ** 2 + a.seq_len * a.d_model) / REF_COST


def enumerate_fitting() -> list[Arch]:
    out = []
    for d, L, H, ffm, ctx in itertools.product(
            GRID["d_model"], GRID["n_layers"], GRID["n_heads"],
            GRID["d_ff_mult"], GRID["context_frames"]):
        a = Arch(d_model=d, n_layers=L, n_heads=H, d_ff=ffm * d,
                 context_frames=ctx)
        if a.valid_heads and a.fits():
            out.append(a)
    return out


def est_seconds(a: Arch, epochs: int, max_tokens: int, eval_frames: int) -> float:
    tok_steps = epochs * max_tokens
    train_s = tok_steps / (REF_TOKENS_PER_S / max(config_cost(a), 1e-6))
    # eval scores ~eval_frames windows, one forward each; ~same per-token cost.
    eval_s = eval_frames * config_cost(a) / (REF_TOKENS_PER_S / 9)
    return train_s + eval_s + 8.0        # +overhead: data load / build per config


def plan(args) -> None:
    fitting = enumerate_fitting()
    total_grid = (len(GRID["d_model"]) * len(GRID["n_layers"])
                  * len(GRID["n_heads"]) * len(GRID["d_ff_mult"])
                  * len(GRID["context_frames"]))
    print(f"budget: RAM <= {MODEL_RAM_BUDGET/KB:.0f} KB, "
          f"flash <= {FLASH_MODEL_BUDGET/KB:.0f} KB")
    print(f"grid: {total_grid} combos -> {len(fitting)} fit the budget\n")
    fitting.sort(key=lambda a: a.ram_bytes())
    total = 0.0
    for a in fitting:
        s = est_seconds(a, args.epochs, args.max_tokens, args.eval_frames)
        total += s
        print(f"  {a.summary()}  ~{s/60:.1f} min")
    print(f"\nsurviving configs: {len(fitting)}")
    print(f"per-config avg: ~{total/max(len(fitting),1)/60:.1f} min")
    print(f"ESTIMATED TOTAL (sequential on this GPU): "
          f"~{total/3600:.1f} h ({total/60:.0f} min)")
    print("note: --plan does not train. Re-train the winner at full "
          "tokens/epochs after the search.")


def run(args) -> None:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset

    from candata import (Vocab, load_processed, encode_capture, build_chunks,
                         frame_labels, PAD)
    from tinylm import TinyLM, ModelConfig
    from train_lm import TEST_ATTACK, TEST_AMBIENT, VAL_AMBIENT, is_ambient
    from eval_lm import frame_nll, roc_pr_auc, prf_at            # reuse scorers

    def in_test(cap: str) -> bool:                              # same split as eval
        return cap in TEST_AMBIENT or cap.replace("_masquerade", "") in TEST_ATTACK

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rng = np.random.default_rng(args.seed)
    df = load_processed(args.dataset)
    vocab = Vocab.build_from(df)
    lut = vocab.id_lut(int(df["can_id"].max()))

    # encode once; reused for every config
    train_streams = [encode_capture(g, lut) for cap, g in df.groupby("capture")
                     if is_ambient(cap) and cap not in TEST_AMBIENT
                     and cap != VAL_AMBIENT]
    val_stream = encode_capture(df[df["capture"] == VAL_AMBIENT], lut)
    test_caps = [(cap, encode_capture(g, lut), frame_labels(g).astype(int))
                 for cap, g in df.groupby("capture") if in_test(cap)]

    fitting = enumerate_fitting()
    if args.limit:
        fitting = fitting[:args.limit]
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # incremental CSV so a crash/OOM midway keeps every completed config.
    fields = ["d_model", "n_layers", "n_heads", "d_ff", "context_frames",
              "seq_len", "params", "flash_kb", "ram_kb", "roc_auc", "pr_auc",
              "f1", "recall", "fpr", "train_s"]
    csv_path = METRICS_DIR / "hp_search.csv"

    # --resume: skip configs already in the CSV and keep appending (survives a
    # crash without redoing finished work).
    rows, done = [], set()
    def key(r):                                        # config identity for resume
        return (int(r["d_model"]), int(r["n_layers"]), int(r["n_heads"]),
                int(r["d_ff"]), int(r["context_frames"]))
    int_fields = {"d_model", "n_layers", "n_heads", "d_ff", "context_frames",
                  "seq_len", "params"}
    if args.resume and csv_path.exists():
        with open(csv_path) as f:
            for r in csv.DictReader(f):
                if not r.get("roc_auc"):
                    continue
                for k in fields:                       # str -> number (match new rows)
                    r[k] = int(r[k]) if k in int_fields else float(r[k])
                rows.append(r); done.add(key(r))
        csv_f = open(csv_path, "a", newline="")
        writer = csv.DictWriter(csv_f, fieldnames=fields, extrasaction="ignore")
        print(f"resume: {len(done)} configs already done, "
              f"{len([a for a in fitting if a.tuple() not in done])} to go")
    else:
        csv_f = open(csv_path, "w", newline="")
        writer = csv.DictWriter(csv_f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader(); csv_f.flush()

    for i, a in enumerate(fitting):
        if a.tuple() in done:                          # already computed -> skip
            continue
        model = opt = dl = chunks = None               # so `finally` can free them
        try:
            cfg = ModelConfig(vocab_size=vocab.size, d_model=a.d_model,
                              n_layers=a.n_layers, n_heads=a.n_heads,
                              d_ff=a.d_ff, context_frames=a.context_frames)
            # GPU tensors scale with seq_len (logits are [B, seq, vocab]); shrink
            # the batch for long-context configs so seq288 can't OOM the card.
            tb = max(32, args.batch * 144 // cfg.seq_len)
            eb = max(32, args.eval_batch * 144 // cfg.seq_len)
            chunks = build_chunks(train_streams, cfg.seq_len, args.max_tokens, rng)
            model = TinyLM(cfg).to(dev)
            dl = DataLoader(TensorDataset(torch.from_numpy(chunks).long()),
                            batch_size=tb, shuffle=True, drop_last=True,
                            pin_memory=(dev == "cuda"))
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
            scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda"))
            t0 = time.time()
            for ep in range(args.epochs):
                for (xb,) in dl:
                    xb = xb.to(dev, non_blocking=True)
                    with torch.autocast(dev, enabled=(dev == "cuda")):
                        logits = model(xb)
                        loss = F.cross_entropy(
                            logits[:, :-1].reshape(-1, cfg.vocab_size),
                            xb[:, 1:].reshape(-1), ignore_index=PAD)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            # eval: global-threshold F1 + overall AUC on held-out
            thr = float(np.percentile(frame_nll(model, cfg, val_stream, dev, eb), 99.5))
            s_all, l_all = [], []
            for cap, stream, labels in test_caps:
                s_all.append(frame_nll(model, cfg, stream, dev, eb)); l_all.append(labels)
            s_all = np.concatenate(s_all); l_all = np.concatenate(l_all)
            auc, ap_ = roc_pr_auc(s_all, l_all)
            m = prf_at(s_all, l_all, thr)
            dt = time.time() - t0
            row = dict(**a.__dict__, seq_len=a.seq_len, params=a.params(),
                       flash_kb=round(a.flash_bytes()/KB, 1),
                       ram_kb=round(a.ram_bytes()/KB, 1),
                       roc_auc=round(auc, 4), pr_auc=round(ap_, 4),
                       f1=round(m["f1"], 4), recall=round(m["recall"], 4),
                       fpr=round(m["fpr"], 4), train_s=round(dt, 1))
            rows.append(row)
            writer.writerow(row); csv_f.flush()
            print(f"[{i+1}/{len(fitting)}] {a.summary()} -> AUC {auc:.3f} "
                  f"F1 {m['f1']:.3f} ({dt:.0f}s)", flush=True)
        except Exception as e:                       # OOM / numerical -> skip config
            print(f"[{i+1}/{len(fitting)}] {a.summary()} -> SKIPPED ({e})",
                  flush=True)
        finally:
            # drop refs FIRST, then reclaim — otherwise cached GPU memory stays
            # pinned and fragments across configs (that is what crashed the PC).
            model = opt = dl = chunks = None
            gc.collect()
            if dev == "cuda":
                torch.cuda.empty_cache()
            if args.cooldown:
                time.sleep(args.cooldown)             # thermal headroom
    csv_f.close()
    if not rows:
        print("no configs completed"); return

    rows.sort(key=lambda r: r["roc_auc"], reverse=True)
    md = ["# TinyLM architecture search (Pareto by ROC-AUC)", "",
          "| d | L | H | d_ff | ctx | params | flash KB | RAM KB | AUC | F1 | recall | FPR |",
          "|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|"]
    for r in rows:
        md.append(f"| {r['d_model']} | {r['n_layers']} | {r['n_heads']} | "
                  f"{r['d_ff']} | {r['context_frames']} | {r['params']//1000}k | "
                  f"{r['flash_kb']} | {r['ram_kb']} | {r['roc_auc']} | {r['f1']} "
                  f"| {r['recall']} | {r['fpr']} |")
    (METRICS_DIR / "hp_search.md").write_text("\n".join(md))
    print(f"\nsaved -> reports/metrics/hp_search.csv + .md  (best: "
          f"{rows[0]['d_model']}d/{rows[0]['n_layers']}L AUC {rows[0]['roc_auc']})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="estimate only, no train")
    ap.add_argument("--run", action="store_true", help="train+eval each config")
    ap.add_argument("--dataset", default="road")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=30_000_000)
    ap.add_argument("--eval-frames", type=int, default=5_000_000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--eval-batch", type=int, default=256,
                    help="eval forward batch; smaller = lower peak GPU memory")
    ap.add_argument("--limit", type=int, default=0, help="cap #configs (0=all)")
    ap.add_argument("--resume", action="store_true",
                    help="skip configs already in hp_search.csv, keep appending")
    ap.add_argument("--cooldown", type=float, default=0.0,
                    help="seconds to sleep between configs (thermal headroom)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.run:
        run(args)
    else:
        plan(args)                       # default is the safe, no-train estimate


if __name__ == "__main__":
    main()
