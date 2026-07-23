# TinyLM-Guard model (Phase 5)

A tiny decoder-only Transformer that reads the CAN bus as a *language* — each
frame is 9 tokens `[ID, b0..b7]` — and flags intrusions by **prediction
surprise** (per-frame negative log-likelihood). It is trained self-supervised on
**ambient (normal) traffic only**, so it detects unseen / zero-day attacks by
context rather than by signature. Because payload bytes are modelled, it catches
masquerade attacks (a legitimate ID carrying forged data), not just injected IDs.

```
candata.py   tokenizer + vocab + data windows (the reference the C port must match)
tinylm.py    the model + ModelConfig (defaults: d_model 64, 2 layers, ~169k params)
train_lm.py  self-supervised next-token training on ambient captures
eval_lm.py   per-frame NLL scoring, ambient-calibrated threshold, RF comparison
```

## Run it (with a .venv)

From the repo root (`~/can-ids-esp32`):

```bash
# 1. one-time environment (Python 3.12 — torch has no 3.14 wheels yet)
uv venv --python 3.12 .venv          # or: python3.12 -m venv .venv
source .venv/bin/activate
uv pip install numpy pandas pyarrow tqdm scikit-learn
uv pip install torch --index-url https://download.pytorch.org/whl/cu121   # CUDA 12.1
#   CPU-only box: `uv pip install torch` instead (training is slower but works)

# 2. sanity check the whole pipeline in ~1 minute
python src/model/train_lm.py --dataset road --smoke
python src/model/eval_lm.py  --dataset road

# 3. real training run (GPU, a few minutes on an RTX 4070)
python src/model/train_lm.py --dataset road --epochs 6 --batch 512 \
       --max-train-tokens 120000000
python src/model/eval_lm.py  --dataset road --percentile 99.5
```

Prereq: `data/processed/road.parquet` must exist (Phase-1 ingest). It already
does in this repo.

## Outputs

| file | what |
|---|---|
| `models/tinylm_road.pt` | weights + `ModelConfig` + vocab (`id_list`) |
| `models/tinylm_road.meta.json` | training args + final val loss + params |
| `reports/metrics/tinylm_road.md` / `.json` | held-out scores + RF comparison |
| `reports/metrics/tinylm_train.log` | full train+eval console log |

## Knobs worth tuning

- `--context-frames` (default 16): longer context = more causal memory, but more
  on-device compute per frame. This is the main accuracy/latency dial for the ESP32.
- `--d-model` / `--layers`: model capacity vs. flash/RAM footprint.
- `eval_lm.py --percentile`: block threshold. Lower = catch more attacks but more
  false positives (dropped-but-legit frames). Sweep it for the ROC operating point.

## Evaluation honesty

- Held-out **captures**, never random frame splits (stride/context overlap would
  leak). Same test captures as the RF baseline (`src/train/train.py`).
- Threshold calibrated on a **held-out ambient** capture the model never trained
  on — no attack frame touches threshold selection. That is what makes the
  zero-day claim defensible.
- Report ROC-AUC / PR-AUC (threshold-free) alongside F1 at the chosen threshold.

## Not done yet (next phases)

- **Leave-one-attack-type-out** eval regime (hold an entire attack family out of
  the ambient/eval split) — the strongest evidence for the zero-day claim.
- **int8 export** to a C weight table + a hand-rolled forward pass for the
  ESP32-S3 (`src/export/`, currently empty).
- **Firmware** dual-CAN gateway (native TWAI + MCP2515) in `firmware/esp32/`.
