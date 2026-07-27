# TinyLM-Guard ESP8266 bridge (NodeMCU + MCP2515)

**Why this exists:** the connected board is an ESP8266 (NodeMCU), which has no CAN
controller and can't run the TinyLM in real time (no FPU, ~80 KB total RAM). So
the split is:

```
MCP2515 -> [NodeMCU: rule filter, REAL, on-device] -> WiFi -> [PC: TinyLM]
```

A frame the rule filter rejects never leaves the board. If the WiFi/PC link is
down, the rule stage still runs alone (fail-open only at the AI stage, never at
the rule stage) — verified below.

## Status (validated 2026-07-27)

- ✅ Firmware flashed, boots cleanly (no crash loop). What looks like garbled
  boot-time noise in a raw serial capture is normal ESP8266 boot-ROM output
  (always printed at 74880 baud, garbled when read at the app's 115200) — not
  a bug. The real app boot sequence is clean and prints exactly once.
- ✅ **Rule filter validated live**, using thresholds learned from real ROAD
  ambient data: a real frame (ID `0x0BA`) with its true payload → `PASS`; the
  same ID with a tampered payload → `DROP rule=3` (byte-range violation).
- ✅ **Full end-to-end pipeline validated over WiFi**: NodeMCU connects to
  WiFi, rule-passes a real frame, hops it to the PC over TCP, the PC's TinyLM
  scores it (8.8ms), and the verdict (`FWD`) round-trips back to the NodeMCU —
  confirmed on both sides' logs simultaneously.
- ⚠️ **MCP2515 not yet responding** — firmware reports
  `MCP2515: not responding (check wiring/pins)` and disables CAN cleanly
  (no crash). Wire it per the table below, then re-flash, to test with real
  CAN traffic instead of serial-injected test frames.

## 1. Wire the MCP2515 (once you're ready to test real CAN)

NodeMCU (ESP8266) uses **HSPI** with fixed SCK/MISO/MOSI pins. CS and INT are
moved off the D8/D0 boot-strapping pins to avoid boot issues:

| MCP2515 pin | NodeMCU pin | GPIO | note |
|---|---|---|---|
| VCC | 3V3 | — | ⚠️ most modules are 5V-tolerant on VCC but back-feed 5V on MISO — power at 3.3V or level-shift |
| GND | GND | — | common ground with everything |
| SCK | D5 | GPIO14 | fixed HSPI pin |
| SI (MOSI) | D7 | GPIO13 | fixed HSPI pin |
| SO (MISO) | D6 | GPIO12 | fixed HSPI pin |
| CS | D2 | GPIO4 | **not D8** (GPIO15 is a boot-strap pin) |
| INT | D1 | GPIO5 | |

Check the crystal on your MCP2515 board (the small silver can, etched
"8.000" or "16.000") — `main.cpp` defaults to `MCP_8MHZ`; change
`MCP_OSC_FREQ` if yours is 16 MHz.

## 2. Configure WiFi + the PC server

```bash
cp include/config.h.example include/config.h   # git-ignored, edit with real values
```
Fill in `WIFI_SSID`, `WIFI_PASSWORD`, and `SERVER_HOST` (your PC's IP —
`hostname -I` on Linux) in `config.h`.

## 3. Build & flash

```bash
python ../../src/filter/rules.py --dataset road   # generates ../common/include/rule_tables.h
pio run -t upload --upload-port /dev/ttyUSB0
pio device monitor --port /dev/ttyUSB0 --baud 115200
```

## 4. Run the PC-side AI (stage 2)

```bash
cd ../..                      # repo root
source .venv/bin/activate
python src/model/live_server.py --dataset road
```
It listens on port 8765 and prints every frame + verdict it receives.

## 5. Test — no CAN hardware needed yet

Inject test frames over the same USB serial cable (bypasses MCP2515 entirely
while it's unwired/unconfirmed):
```
0BA 8 06 98 1E 44 10 00 0C 90      # a real ambient frame -> PASS
0BA 8 FF FF FF FF FF FF FF FF      # same id, tampered payload -> DROP rule=3
```
Once the PC link is up, a frame that passes the rule filter also gets scored by
the TinyLM, and the verdict comes back over WiFi (e.g. `FWD` or `DROP nll=..`).

### Loopback mode (once MCP2515 is wired)
With `MCP2515_LOOPBACK 1` (default in `config.h.example`), the chip echoes its
own transmitted frames back to its own receiver — the same serial-injection
lines above will additionally exercise the real SPI/CAN path end-to-end, with
no second CAN node required. Set `MCP2515_LOOPBACK 0` once a real bus + second
node exists.

## Known limitations

- Single MCP2515 = single CAN bus tap, not a two-segment bridge (that needs two
  CAN-capable interfaces). This is a single-bus IDS, not the full inline gateway
  — that requires real ESP32 hardware (see `firmware/esp32/`).
- WiFi adds latency to the AI-stage round trip; fine for a bench demo, not for
  a production real-time firewall.
- This is a bridge to get a working demo without further purchases — the
  target architecture (both stages on-device, dual-bus gateway) still needs a
  real ESP32.
