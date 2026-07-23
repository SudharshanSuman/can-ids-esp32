# TinyLM-Guard firmware (ESP32 + MCP2515)

Inline CAN firewall: stage-1 rule filter + stage-2 int8 TinyLM sitting between the
OBD-II/external bus and the ECU bus. **Bench prototype — not vehicle-ready** (see
[Safety](#safety)).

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
pio run -t upload                 # flash over USB (auto-detects the port)
pio device monitor -b 115200      # watch DROP / forward decisions
```
(Arduino IDE alternative: board "ESP32 Dev Module", select the port, Upload.
Under the hood upload is `esptool.py write_flash`.)

## 4. Parity check (do this before trusting the firmware)

int8 quantization + hand-written C math must agree with the Python model:
1. In Python, print `frame_nll` for a few held-out frames (from `eval_lm.py`).
2. Feed the *same* frames into bench mode (below) and compare the printed `nll`.
   They should match within ~1–2 % (quantization). A large gap = a layout/scale
   bug in `tinylm_infer.cpp`, not a hardware problem.

## 5. Test it — bench mode (no MCP2515 needed yet)

With `USE_MCP2515 0` (default), the firewall reads frames from USB serial as
`ID dlc b0 b1 … b7` hex lines, so you can replay ROAD frames from a PC with no CAN
hardware. Open the serial monitor and send:

```
0D6 8 00 11 22 33 44 55 66 77      # a normal-looking frame -> forwarded
7FF 8 FF FF FF FF FF FF FF FF      # unknown id -> DROP rule=1
```

Expected output lines: `DROP rule=<n> id=…`, `DROP lm nll=…>thr=… id=…`, or silent
forward. To replay a whole capture, script a serial writer that streams the frames
of a ROAD `.log` at their timestamps.

### Full two-bus test (once the MCP2515 arrives)
1. Set `USE_MCP2515 1`, uncomment the `lib_deps` in `platformio.ini`, rebuild/flash.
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
