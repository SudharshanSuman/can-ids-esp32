# TinyLM-Guard — live demo

An interactive dashboard that replays **real recorded CAN traffic** (ROAD dataset,
held-out captures the model never trained on) through the two-stage firewall and
shows every forward/block decision as it happens.

## Run it

```bash
cd ~/can-ids-esp32
source .venv/bin/activate
python demo/server.py
```

Then open **http://127.0.0.1:8000**.

- **ESP32 plugged in** → it auto-detects the board and every verdict comes from
  the real firmware, including its measured on-device inference time. Badge reads
  `● LIVE ON ESP32`.
- **No board** → it falls back to the identical trained model in PyTorch. Badge
  reads `● SIMULATION`. Everything still works, so the demo cannot fail on you.

Force simulation with `python demo/server.py --sim`.

## Suggested 4-minute script

**1. The problem (20s)**
> "CAN was designed in 1986 for reliability, not security. There's no
> authentication — anything you plug into the OBD-II port can send commands the
> car trusts completely. That's the hole insurance dongles and fleet trackers
> sit in."

**2. Normal traffic (30s)** — click **Normal driving**.
> "This is real recorded driving data. Every frame goes through two stages, and
> normal traffic flows straight through to the ECU bus."

Point at the pipeline counters filling on the right, and the green rows.

**3. An attack (45s)** — click **Fuzzing attack**.
> "Now an attacker sprays random CAN IDs. Stage 1 is a rule filter learned from
> normal traffic — unknown ID, wrong length, impossible byte value, flooding. It
> kills these in microseconds."

Point at the amber Stage-1 counter climbing and the scoreboard showing
**attacks blocked 8/8**.

**4. The AI's real job — the money shot (90s)**
Untick **Stage 1 rule filter**, click **Fuzzing attack** again.
> "Let me switch the rule filter off entirely, so only the AI is left. It was
> trained *only on normal driving* — it has never seen an attack in its life."

Result: **8/8 attacks still blocked, 131/132 normal traffic passed.**
> "It catches all of them anyway, because they don't fit the conversation. That's
> what protects you against an attack nobody has written a rule for yet."

Point at the score bars: normal frames sit around 13, attack frames spike to 50–65.

**5. The tradeoff (45s)** — click **Speedometer spoof**, then drag the sensitivity
slider down.
> "Here's an honest one. This subtler attack scores about 2.4× higher than normal
> traffic, but under our conservative default threshold it doesn't trip. Drag the
> threshold down and you catch it — at the cost of more false alarms. In a car,
> a false block is a safety problem, so that dial is a real engineering decision,
> not a number we get to fake."

## What the numbers mean

| Element | Meaning |
|---|---|
| Stage 1 counter | blocked by rules (unknown ID / DLC / byte range / rate) |
| Stage 2 counter | blocked by the GRU because the frame was implausible in context |
| Score bar | the model's surprise (NLL) for that frame; red tick = current threshold |
| Attacks blocked | vs ROAD's own ground-truth labels — live, not scripted |
| Red outline on a row | the firewall disagreed with ground truth |

## Honesty notes (worth saying out loud if asked)

- **Latency tile**: in hardware mode it's the real measured on-device time
  (~26 ms). In simulation it's PyTorch-on-PC time and is labelled as such —
  they are *not* the same thing.
- **26 ms is not CAN line rate.** A 500 kbps bus can deliver a frame every
  ~222 µs. This is honest and defensible for the OBD-II perimeter, where
  external dongle traffic is low-rate; it is not yet a full line-rate inline
  filter. That gap is documented and is the main remaining engineering work.
- **The rule toggle is simulation-only.** The rule stage is compiled into the
  firmware, so it can't be bypassed on the board without reflashing.
- **Subtle masquerade attacks** (reverse-light, speedometer) are scored well
  above normal but sit under the default threshold — full-test-set ROC-AUC is
  0.957, versus 0.705 for the classical Random-Forest baseline.
