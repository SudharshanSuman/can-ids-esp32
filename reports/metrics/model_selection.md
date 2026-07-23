# TinyLM-Guard — architecture search results & model selection

Search: 153 configs that fit the ESP32 budget (RAM ≤ 200 KB, flash ≤ 512 KB),
each trained on ambient-only traffic (3 epochs × 30 M tokens — reduced budget for
*ranking*) and scored on the same held-out captures as the RF baseline. Full
leaderboard in [`hp_search.csv`](hp_search.csv) / [`hp_search.md`](hp_search.md).

## Headline finding: short context wins

**Every one of the top-20 configs by ROC-AUC uses `context_frames = 8` (a 72-token
window).** Longer context (16 or 32 frames) did *not* improve detection and only
costs RAM and per-frame latency. For an on-device firewall this is the ideal
outcome — the best models are also the cheapest to run. The model only needs
~8 frames of history to judge whether the next frame is normal.

## Selection criteria (edge-firewall priority)

1. **ROC-AUC** — threshold-free detection quality (primary).
2. **Recall at low FPR** — catch attacks without dropping legit frames.
3. **RAM footprint** — lower = more headroom under the 200 KB budget.
4. **Latency** — `params × seq_len` proxy; smaller = faster on the 240 MHz core.

## The three picks

| role | config | params | RAM | ROC-AUC | PR-AUC | recall | FPR |
|---|---|--:|--:|--:|--:|--:|--:|
| **Best accuracy** | d96 L2 H4 ff384 **ctx8** | 320k | 114 KB | **0.983** | 0.345 | 0.299 | 0.46% |
| **Best balance (recommended)** | d64 L3 H4 ff256 **ctx8** | 214k | 77 KB | 0.979 | **0.373** | **0.331** | 0.62% |
| **Best efficiency / low-latency** | d48 L1 H4 ff96 **ctx8** | 67k | 58 KB | 0.953 | 0.226 | 0.317 | 0.42% |

Reference — the original shipped model (d64 L2 **ctx16**): ROC-AUC 0.971, 149 KB
RAM. **Beaten by many smaller ctx8 configs**, at half the RAM and lower latency.

### Recommendation

**d64 L3 H4 ff256 ctx8** is the deploy pick: highest PR-AUC (0.373) and recall
(0.331) of any efficient config, ROC-AUC 0.979, only 77 KB RAM, and the short
context keeps per-frame inference fast. Pick the d96 variant only if the paper
wants the absolute-max AUC headline; pick the d48/ctx8 variant if you need to
inspect at higher frame rates.

## Important caveat

These numbers come from the **reduced-budget ranking run** (3 epochs × 30 M
tokens). Re-train the chosen winner at full budget (6 epochs × 120 M tokens) and
run per-ID calibration before deployment — that lifts F1/recall further and
produces the final checkpoint the exporter/firmware consume:

```bash
python src/model/train_lm.py  --dataset road --d-model 64 --layers 3 --heads 4 \
       --context-frames 8 --epochs 6 --batch 512 --max-train-tokens 120000000
python src/model/calibrate.py --dataset road
python src/model/eval_lm.py   --dataset road --per-id
```
