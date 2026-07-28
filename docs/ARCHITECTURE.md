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

Current shipped model (search winner, retrained at full budget): **d_model=64,
layers=3, heads=4, context_frames=8 → 214,208 params, 229 KB flash, 77 KB RAM
— FITS with headroom.** Held-out ROC-AUC 0.975.

## Architecture search — `src/search/hp_search.py`

Grid over `d_model × layers × heads × d_ff × context_frames` = **270 combos;
153 fit the 200 KB / 512 KB budget.** `--plan` (no training) prints each config's
params/flash/RAM and a time estimate; `--run` trains each cheaply (to *rank*,
not to finalize) and writes a Pareto leaderboard by held-out ROC-AUC. Re-train
the winner at full tokens/epochs afterward.

Estimated sweep time on the RTX 4070 (3 epochs × 30M tokens per config):
**~1.8 h for all 153 fitting configs.**

## Threat model & scope — what this design covers, and what it doesn't

This is a **frame-content and sequence** IDS/IPS: it inspects the ID, payload,
and timing of CAN *frames* as they arrive, and reasons over sequences of them.
That inspection surface covers most of the classic CAN attack classes, but not
attacks that operate below it, at the electrical/controller-state layer.

| Attack class | Coverage | Evidence / caveat |
|---|---|---|
| DoS flood | ✅ rule filter (rate-limit, R4) | validated |
| Fuzzing (unknown/random IDs) | ✅ rule filter (ID allowlist, R1) | validated, AUC ≈ 1.0 |
| Spoofing / masquerade (valid ID, forged data) | ✅ TinyLM (semantic surprise) | validated, AUC 0.95–1.00; recall at a fixed threshold is uneven across attack types — see `reports/metrics/model_selection.md` |
| Replay (valid frame, wrong time context) | ⚠️ plausible, **untested** | the model's positional/sequential structure should flag out-of-context replays in principle, but ROAD has no labeled replay-attack capture to confirm this against |
| **Bus-off / error-state attacks** | ❌ **out of scope** | these exploit CAN's fault-confinement state machine (forcing error frames to trip a victim node's error counters) — a controller/electrical-layer attack, invisible to frame-content inspection. Extending coverage would need polling the MCP2515 `EFLG` register / ESP32 TWAI error-state info for abnormal error-counter growth. Not implemented; no labeled bus-off data exists in ROAD to validate against even if it were. **Documented here as future work, not a current capability.** |

Framing this honestly matters: the paper's pitch should describe the prototype
as targeting frame-content and sequence-based attacks specifically, with
bus-off/error-state defense as a stated extension — not an already-covered case.
