# TinyLM-Guard — an edge-AI firewall for automotive CAN bus

A two-stage intrusion-prevention firewall that runs on a low-cost **ESP32 + MCP2515**
inline between a vehicle's OBD-II port and its internal ECU bus:

1. **Rule filter** (stage 1, µs) — an ambient-derived allowlist (ID / DLC / byte-range
   / rate) that instantly rejects malformed, unknown-ID, flooding, or fuzzing frames.
2. **TinyLM** (stage 2, ms) — a tiny decoder-only Transformer that reads the CAN
   stream *like a language* and flags frames that are **surprising** given recent
   context. Trained self-supervised on normal traffic only, so it catches unseen /
   zero-day attacks by context — including masquerade (a valid ID carrying forged
   data) — not by signature.

Prevention = **don't forward** (deterministic gateway), not an error-frame race.

## Results (ROAD dataset, held-out captures)

| model | ROC-AUC | RAM | note |
|---|--:|--:|---|
| RF baseline (Phase 3) | 0.705 | — | classical, supervised |
| TinyLM (first build, d64/L2/ctx16) | 0.971 | 149 KB | — |
| **TinyLM search winner (d64/L3/ctx8)** | **0.979** | **77 KB** | recommended deploy pick |
| TinyLM best-accuracy (d96/L2/ctx8) | 0.983 | 114 KB | max AUC |

Architecture search over 153 budget-fitting configs found that an **8-frame context
window** gives the best detection *and* the lowest on-device cost. Full analysis:
[`reports/metrics/model_selection.md`](reports/metrics/model_selection.md).

Honest caveat: subtle masquerade attacks (ROAD reverse-light) are near-normal to a
byte-level model — high AUC but low recall at a single global threshold; per-ID
calibration ([`src/model/calibrate.py`](src/model/calibrate.py)) recovers much of it.

## Repository layout

```
src/ingest/    raw CAN dataset parsers -> common schema (data/processed/*.parquet)
src/model/     tokenizer, TinyLM, self-supervised training, eval, per-ID calibration
src/filter/    stage-1 rule firewall (+ firmware rule_tables.h exporter)
src/export/    int8 quantizer -> firmware C headers
src/search/    memory-budget model + constrained architecture search
firmware/esp32/ ESP32 gateway firmware (rule + int8 TinyLM, dual CAN)  [see its README]
docs/          ARCHITECTURE.md — how the pieces fit + the memory budget
reports/       metrics, SHAP, search leaderboard
```

## Quick start (workstation, `.venv`)

```bash
uv venv --python 3.12 .venv        # torch has no 3.14 wheels yet
source .venv/bin/activate
uv pip install numpy pandas pyarrow tqdm scikit-learn
uv pip install torch --index-url https://download.pytorch.org/whl/cu121

# train + evaluate the neural stage (needs data/processed/road.parquet from ingest)
python src/model/train_lm.py  --dataset road --epochs 6 --batch 512 --max-train-tokens 120000000
python src/model/calibrate.py --dataset road
python src/model/eval_lm.py   --dataset road --per-id
```

Flashing to hardware, pin connections, and on-device testing:
[`firmware/esp32/README.md`](firmware/esp32/README.md).

## Status

Bench prototype. The workstation pipeline (ingest → features → model → search →
export) is complete; the firmware is written but **untested on hardware** (needs the
numerical parity check and a fail-open bypass relay before any vehicle test). Data
files and the venv are git-ignored — regenerate via the pipeline.
