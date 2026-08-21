# TinyLM-Guard — portable demo

Self-contained. Runs on any machine with **Python 3.9+**, with or without the
ESP32 board, with or without internet.

## Run it

**Recommended: copy the whole `TinyLM-Guard-Demo` folder off the pendrive to
the machine's desktop first.** It runs from the pendrive too, but copying is
faster and avoids FAT32 quirks.

**Linux / macOS**
```bash
bash run_linux.sh
```
(Use `bash run_linux.sh`, not `./run_linux.sh` — FAT32 cannot store the
executable bit, so the script loses it in transit. After copying to a normal
disk you can `chmod +x run_linux.sh` and use `./` if you prefer.)

**Windows** — double-click `run_windows.bat`

The browser opens automatically at http://127.0.0.1:8000.

First launch takes ~30 seconds while it builds a small environment in your
system temp folder (not on the pendrive — FAT32 can't hold a working venv).
Every launch after that is instant. Nothing is installed system-wide, and
deleting the temp folder undoes it completely.

## Board or no board

- **ESP32 plugged in** → auto-detected. Every verdict comes from the real
  firmware, including its measured on-device inference time.
  Badge reads `● LIVE ON ESP32`.
- **No board** → the same trained model runs in NumPy on the laptop.
  Badge reads `● SIMULATION`. The demo works either way.

Force simulation: `bash run_linux.sh --sim`
Pick a port manually: `bash run_linux.sh --port /dev/ttyUSB0` (or `--port COM5`)

If Linux refuses to open the port: `sudo usermod -aG dialout $USER`, then log
out and back in.

## What's inside

```
app/server.py            demo web server
app/engine.py            rule filter + GRU inference (NumPy) + serial driver
app/static/index.html    dashboard
app/assets/
  gru_weights.npz        the trained model (84,608 parameters)
  rules_road.json        stage-1 rule tables learned from normal traffic
  demo_frames.json.gz    2,000 real CAN frames from the ROAD dataset
wheels/                  offline copies of numpy (py3.10-3.14, Linux/Win/macOS) + pyserial
```

No PyTorch and no CUDA: the GRU runs through a NumPy implementation that was
parity-checked against the PyTorch reference to a maximum difference of
1.4 × 10⁻⁵ (float noise). That is what turns a 5.4 GB environment into ~100 MB.

## Honest notes

- The **latency tile** shows on-device time only in hardware mode. In
  simulation it is laptop time and is labelled as such — the real measured
  figure on the ESP32 is 26 ms per frame.
- **26 ms is not CAN line rate.** A 500 kbps bus can deliver a frame every
  ~222 µs. This is defensible at the OBD-II perimeter, where external dongle
  traffic is low-rate; it is not yet a full line-rate inline filter. Closing
  that gap is the main remaining engineering work.
- The **rule-filter toggle is simulation-only**. On the board the rule stage is
  compiled into the firmware and cannot be bypassed without reflashing.
- Accuracy shown on screen is scored live against the ROAD dataset's own
  ground-truth labels. It is not scripted.
