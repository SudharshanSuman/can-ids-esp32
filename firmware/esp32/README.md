# TinyLM-Guard firmware (ESP32 + MCP2515)

Inline CAN firewall: stage-1 rule filter + stage-2 int8 TinyLM sitting between the
OBD-II/external bus and the ECU bus. **Bench prototype — not vehicle-ready** (see
[Safety](#safety)).

## Status (validated 2026-07-28, real ESP32 hardware)

- ✅ Compiles and flashes cleanly (RAM 30.9% / 101 KB of 320 KB, flash 17.6%).
  This was the *first* real build — it surfaced and fixed 3 real bugs: an
  exporter type-check bug that produced invalid C float literals, an enum name
  (`OK`) colliding with an ESP-IDF global symbol, and a stale rejected
  calibration profile that had silently overwritten the validated one (see git
  history for `f5a2cb2`).
- ✅ **TinyLM inference confirmed running natively on-chip** (not a PC): a real
  ROAD frame scores `nll=20.0 <= thr=33.2` → `FWD`; a tampered payload on the
  same ID → `DROP rule=3` (rule filter catches it before the LM even runs).
- ⚠️ MCP2515 not wired yet (`MCP2515: not responding (check SPI wiring)`,
  handled gracefully — no crash). See pin table below.
- ⏳ SN65HVD230 (ECU-side transceiver) on order — until it arrives, use the two
  test modes below (§5) to validate everything else.

```
src/main.cpp          gateway loop: RX -> rule check -> TinyLM -> forward/drop
src/tinylm_infer.*    int8 transformer forward pass (mirrors src/model/tinylm.py)
include/  (generated) tinylm_model.h, tinylm_vocab.h, rule_tables.h
```

## 1. Hardware & pin connections

You need: an **ESP32 dev board** (WROOM-32), an **MCP2515 CAN module** (external/OBD
side), and a **CAN transceiver** such as SN65HVD230 or TJA1050 (ECU side, driven by
the ESP32's built-in TWAI controller). Two physically separate CAN segments meet
only at the ESP32 — that is what makes it a firewall.

```
 [OBD-II / dongles] ──CANH/CANL──▶ MCP2515 ──SPI──▶ ESP32 ──▶ SN65HVD230 ──CANH/CANL──▶ [ECU bus]
      (untrusted)                                                                          (trusted)
```

### ESP32 ⇄ MCP2515 (external bus, SPI) — pins match `main.cpp`
| MCP2515 pin | ESP32 pin | note |
|---|---|---|
| VCC | **3V3** | power the module at 3.3 V so its logic matches the ESP32 (5 V modules can back-feed 5 V into MISO — re-jumper the module to 3.3 V or level-shift) |
| GND | GND | **common ground with everything** |
| SCK | GPIO18 | VSPI clock |
| SI (MOSI) | GPIO23 | |
| SO (MISO) | GPIO19 | |
| CS | GPIO5 | set in `main.cpp`: `MCP2515 mcp(5)` |
| INT | GPIO4 | RX interrupt (recommended; poll works for the bench) |

### ESP32 ⇄ SN65HVD230 (ECU bus, TWAI) — pins match `main.cpp`
| Transceiver pin | ESP32 pin | note |
|---|---|---|
| D (TXD) | GPIO21 | `TWAI_GENERAL_CONFIG_DEFAULT(GPIO_NUM_21, …)` |
| R (RXD) | GPIO22 | `…, GPIO_NUM_22, …` |
| VCC | 3V3 | SN65HVD230 is 3.3 V |
| GND | GND | common ground |
| CANH / CANL | to ECU bus | |

### Bus wiring rules (get these wrong and it "works on the bench, fails on the wire")
- **120 Ω termination** across CANH–CANL at *both physical ends* of *each* segment
  (two resistors per bus).
- **One common ground** shared by ESP32, MCP2515, both transceivers, and every
  node you connect.
- Twisted pair for CANH/CANL. Keep SPI leads short.

To change any pin, edit the `MCP2515 mcp(5)` CS and the `TWAI_GENERAL_CONFIG_DEFAULT`
TX/RX in [`src/main.cpp`](src/main.cpp).

## 2. Generate the model/rule headers (required before building)

Everything in `include/` is generated from the trained model and is git-ignored.
From the repo root with the `.venv` active:

```bash
# (train + calibrate first if you haven't — see repo README)
python src/filter/rules.py       --dataset road   # -> include/rule_tables.h
python src/export/export_int8.py  --dataset road   # -> include/tinylm_model.h, tinylm_vocab.h
```

## 3. Build & flash

```bash
pip install platformio            # once
cd firmware/esp32
pio run                           # compile
pio run -t upload --upload-port /dev/ttyUSB0   # flash (adjust port if needed)
pio device monitor -b 115200      # watch DROP / FWD decisions
```
(Arduino IDE alternative: board "ESP32 Dev Module", select the port, Upload.
Under the hood upload is `esptool.py write_flash`. If `pio device monitor`
errors under a non-interactive/background shell, use raw `pyserial` with an
explicit `timeout` and an RTS pulse to force a reset — see git history for a
working example script.)

## 4. Parity check (do this before trusting the firmware)

int8 quantization + hand-written C math must agree with the Python model:
1. In Python, print `frame_nll` for a few held-out frames (from `eval_lm.py`).
2. Feed the *same* frames into bench mode (below) and compare the printed `nll`.
   They should match within ~1–2 % (quantization). A large gap = a layout/scale
   bug in `tinylm_infer.cpp`, not a hardware problem.

## 5. Test it — before the SN65HVD230 arrives (no transceiver needed)

`main.cpp` has two test-mode flags, **both on by default** right now:

```c
#define MCP2515_TEST_LOOPBACK 1   // MCP2515 echoes its own TX to its own RX
#define TWAI_SELF_TEST 1          // TWAI in NO_ACK mode — no transceiver required
```

Inject test frames over USB serial as `ID dlc b0 b1 … b7` hex lines — with
`USE_MCP2515=1` and the MCP2515 wired (SPI side only, see pin table above), a
serial-injected line is sent as a real CAN TX through the actual chip, which
loops it back to its own RX — exercising the real SPI hardware, not just the
software logic:

```
0BA 8 06 98 1E 44 10 00 0C 90      # a real ambient frame -> FWD nll=..<=thr=..
0BA 8 FF FF FF FF FF FF FF FF      # same id, tampered payload -> DROP rule=3
```

If the MCP2515 isn't wired/responding yet, the firmware falls back to calling
the decision logic directly on the injected frame (same test, just without
exercising the SPI chip) — so you can test the rule filter + TinyLM with
*just* the bare ESP32.

For `TWAI_SELF_TEST`, add a plain jumper wire from **GPIO21 to GPIO22**
(TX→RX) to additionally validate the real `ecu_send()`/`twai_transmit()`
forwarding path with no transceiver at all.

**Once the SN65HVD230 arrives**, wire it per the pin table above, set both
`MCP2515_TEST_LOOPBACK` and `TWAI_SELF_TEST` to `0` in `main.cpp`, rebuild and
reflash — this switches from loopback self-tests to the real two-bus gateway.

### Full two-bus test (once the transceiver is wired and test modes are off)
1. Confirm both flags are `0`, rebuild, reflash.
2. On the external bus, replay a labelled ROAD capture with `can-utils`:
   `canplayer -I attacks/fuzzing_attack_1.log can0=can0` from a USB-CAN adapter.
3. Log what reaches the ECU bus and compare against the capture's ground-truth
   labels — this reproduces the Python precision/recall on real hardware.

## Latency reality

The forward pass is O(seq_len²·d_model·layers) per frame — **milliseconds, not
microseconds**, on a 240 MHz core. Fine for the OBD-II perimeter (external traffic
is low-rate and we *don't forward* rather than race an error frame), but not
sub-microsecond. The search picked a **ctx=8** model specifically to keep this
small. A KV-cache (score only the newest frame) is the obvious future speedup.

## Safety

- No hardware **fail-open bypass** yet — add a relay that shorts the two bus
  segments on watchdog reset / power loss so a firmware fault cannot strand the
  ECU bus mid-drive. Mandatory before any real-vehicle test.
- Dev-board ESP32/MCP2515 are not automotive-qualified (temp/EMI/vibration).
- No ISO 26262 / ISO 21434 / UNECE R155 work — future scope.
