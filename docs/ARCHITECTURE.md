# TinyLM-Guard — how the pieces fit

Two-stage inline CAN firewall on ESP32 (+MCP2515), between the OBD-II/external
bus and the ECU bus. Data flows: **RX → rule filter → TinyLM → forward-or-drop.**

```
                          ┌──────────────── ESP32 ────────────────┐
 [OBD-II / dongles] ──MCP2515──▶ rule filter ──▶ TinyLM ──▶ TWAI ──▶ [ECU bus]
   (untrusted)        (SPI)    (stage 1, µs)   (stage 2, ms)         (trusted)
                                   │drop            │drop
                                   ▼                ▼
                              unknown id /     surprising vs.
                              wrong dlc /      recent context
                              flood / range    (masquerade)
```

Prevention = **don't forward** (deterministic), not an error-frame race.

## Training & data pipeline (workstation, `.venv`)

| stage | file | what |
|---|---|---|
| ingest | `src/ingest/*` | raw CAN → common schema `data/processed/road.parquet` |
| tokenize | `src/model/candata.py` | frame → 9 tokens `[ID,b0..b7]`, vocab 921 |
| **train** | `src/model/train_lm.py` | next-token LM on **ambient only** (self-supervised) |
| calibrate | `src/model/calibrate.py` | per-CAN-ID threshold `mean+k·std` (subtle-attack recall) |
| eval | `src/model/eval_lm.py` | per-frame NLL, ROC/PR-AUC, F1, RF comparison |
| rules | `src/filter/rules.py` | ambient-derived allowlist/DLC/range/rate → `rule_tables.h` |
| export | `src/export/export_int8.py` | int8 weights → `tinylm_model.h` + `tinylm_vocab.h` |
| **search** | `src/search/hp_search.py` | find best arch within the ESP32 budget |

The Python tokenizer/model are the **bit-exact reference** the C firmware
(`firmware/esp32/src/tinylm_infer.cpp`) must reproduce; verify with the parity
check in the firmware README before trusting on-device numbers.

## Memory budget (ESP32-WROOM-32) — `src/search/budget.py`

The binding constraint is **SRAM for activations**, not flash (weights are
memory-mapped int8 from flash). Derivation:

| item | size |
|---|--:|
| physical SRAM | 520 KB |
| − IRAM / cache / ROM-reserved | → ~320 KB usable DRAM |
| − FreeRTOS + TWAI + SPI/MCP2515 + stacks + RX queues + heap overhead | −80 KB |
| − safety margin for context-window growth / peak transients | −40 KB |
| **= model activation budget** | **≈ 200 KB** |
| flash: 4 MB, model cap (weights+tables+code δ) | **512 KB** (not binding) |

Peak activation RAM ≈ `4·seq_len·d_model·4 B` (the X/K/V/H buffers) — so it grows
with **context_frames × d_model**, which is exactly why context length is the
dial that most risks an out-of-memory reset. The 40 KB margin exists for that.

Current shipped model: **169k params, 182 KB flash, 149 KB RAM — FITS with headroom.**

## Architecture search — `src/search/hp_search.py`

Grid over `d_model × layers × heads × d_ff × context_frames` = **270 combos;
153 fit the 200 KB / 512 KB budget.** `--plan` (no training) prints each config's
params/flash/RAM and a time estimate; `--run` trains each cheaply (to *rank*,
not to finalize) and writes a Pareto leaderboard by held-out ROC-AUC. Re-train
the winner at full tokens/epochs afterward.

Estimated sweep time on the RTX 4070 (3 epochs × 30M tokens per config):
**~1.8 h for all 153 fitting configs.**
