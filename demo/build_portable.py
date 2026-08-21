#!/usr/bin/env python3
"""Build a self-contained, portable copy of the TinyLM-Guard demo.

Why not just copy .venv: a virtualenv hard-codes absolute paths, uses symlinks
and Unix permission bits -- none of which survive a FAT32 pendrive or a move to
another machine. And 5.4 GB of it is PyTorch + CUDA that the demo does not need.

Instead this exports the trained GRU to a plain .npz and runs inference in
NumPy (the exact recurrence already parity-checked against PyTorch in
src/model/parity_check_gru.py, max diff 1.4e-5), so the whole bundle needs only
numpy + flask (+ pyserial for the board). ~100 MB instead of 5.4 GB, and it
runs on any machine with Python 3.9+.

    python demo/build_portable.py /media/you/USB/TinyLM-Guard-Demo
"""
from __future__ import annotations

import gzip
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src" / "model"))
from candata import BYTE_OFFSET, ID_OFFSET, UNK_ID          # noqa: E402

SCENARIO_CAPTURES = {
    "normal": "ambient_dyno_drive_basic_short",
    "fuzzing": "fuzzing_attack_1",
    "speedometer": "max_speedometer_attack_1",
    "reverse_light": "reverse_light_on_attack_1",
    "correlated": "correlated_signal_attack_1",
}
FRAMES_PER_SCENARIO = 400
DEFAULT_PLAY = 140      # frames the UI plays by default; window is aligned to this
BYTE_COLS = [f"b{i}" for i in range(8)]


def export_weights(dst: Path):
    ck = torch.load(REPO / "models" / "gru_road.pt",
                    map_location="cpu", weights_only=False)
    sd = ck["state_dict"]
    arrays = {k: sd[k].numpy().astype(np.float32) for k in
              ("tok.weight", "slot.weight", "gru.weight_ih_l0",
               "gru.weight_hh_l0", "gru.bias_ih_l0", "gru.bias_hh_l0",
               "ln_f.weight", "ln_f.bias")}
    arrays["id_list"] = np.asarray(ck["id_list"], dtype=np.int32)
    arrays["d_model"] = np.asarray([ck["config"]["d_model"]], dtype=np.int32)
    np.savez_compressed(dst, **arrays)
    n = sum(v.size for k, v in arrays.items() if k.endswith("weight") or "bias" in k)
    print(f"  weights -> {dst.name}  ({dst.stat().st_size/1024:.0f} KB, {n:,} values)")


def export_frames(dst: Path):
    df = pd.read_parquet(REPO / "data" / "processed" / "road.parquet",
                         columns=["timestamp", "can_id", "dlc", "label",
                                  "capture"] + BYTE_COLS)
    out = {}
    for key, cap in SCENARIO_CAPTURES.items():
        g = df[df["capture"] == cap].reset_index(drop=True)
        atk = g.index[g["label"] == 1]
        # Align so the default 140-frame run shows normal traffic then the attack
        # starting about a third of the way in (extra frames extend the attack).
        start = max(0, int(atk[0]) - DEFAULT_PLAY // 3) if len(atk) else 0
        w = g.iloc[start:start + FRAMES_PER_SCENARIO]
        t0 = float(w["timestamp"].iloc[0])
        out[key] = dict(
            capture=cap,
            frames=[[round(float(r["timestamp"]) - t0, 6), int(r["can_id"]),
                     int(r["dlc"]), int(r["label"])] +
                    [int(r[c]) for c in BYTE_COLS] for _, r in w.iterrows()])
    raw = json.dumps(out, separators=(",", ":")).encode()
    dst.write_bytes(gzip.compress(raw, 9))
    print(f"  frames  -> {dst.name}  ({dst.stat().st_size/1024:.0f} KB, "
          f"{sum(len(v['frames']) for v in out.values()):,} frames)")


def fetch_wheels(dst: Path):
    """Offline wheels so the demo installs with no internet at the venue.

    Only numpy is platform-specific, so grab it for the Python versions and
    OSes a demo laptop realistically has; pyserial is pure-Python (one
    universal wheel covers everything). Flask is not needed -- the server runs
    on the standard library.
    """
    dst.mkdir(parents=True, exist_ok=True)
    # uv-created venvs ship without pip, and while the venv is active `python3`
    # resolves to that same pip-less interpreter -- so probe explicit paths too.
    pip = None
    for cand in (sys.executable, shutil.which("python3"), "/usr/bin/python3",
                 str(Path.home() / "miniconda3/bin/python3")):
        if not cand or not Path(cand).exists():
            continue
        if subprocess.run([cand, "-m", "pip", "--version"],
                          capture_output=True).returncode == 0:
            pip = [cand, "-m", "pip"]
            break
    if pip is None:
        print("  ! no interpreter with pip found — first run will need internet")
        return

    ok = 0
    for plat in ("manylinux2014_x86_64", "win_amd64", "macosx_11_0_arm64"):
        for pyver in ("310", "311", "312", "313", "314"):
            r = subprocess.run(
                pip + ["download", "numpy", "-d", str(dst),
                       "--only-binary=:all:", "--platform", plat,
                       "--python-version", pyver, "--no-deps", "-q"],
                capture_output=True, text=True)
            ok += r.returncode == 0
    subprocess.run(pip + ["download", "pyserial", "-d", str(dst),
                          "--no-deps", "-q"], capture_output=True)

    files = list(dst.iterdir())
    tot = sum(f.stat().st_size for f in files) / 1e6
    print(f"  wheels  -> {len(files)} files, {tot:.0f} MB "
          f"({ok}/15 numpy targets)")
    if not files:
        print("  ! none downloaded — first run will need internet")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    app = root / "app"
    (app / "static").mkdir(parents=True, exist_ok=True)
    (app / "assets").mkdir(parents=True, exist_ok=True)
    print(f"building portable bundle at {root}")

    export_weights(app / "assets" / "gru_weights.npz")
    export_frames(app / "assets" / "demo_frames.json.gz")
    shutil.copy(REPO / "models" / "rules_road.json", app / "assets")
    shutil.copy(REPO / "demo" / "static" / "index.html", app / "static")
    shutil.copy(REPO / "demo" / "portable_engine.py", app / "engine.py")
    shutil.copy(REPO / "demo" / "portable_server.py", app / "server.py")

    (root / "requirements.txt").write_text("numpy\npyserial\n")

    (root / "run_linux.sh").write_text("""#!/usr/bin/env bash
# TinyLM-Guard demo launcher (Linux / macOS)
set -e
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python)
[ -z "$PY" ] && { echo "Python 3 not found. Install it and re-run."; exit 1; }

# A venv cannot live on the pendrive itself (FAT32 has no symlinks/permissions),
# so build a throwaway one in the system temp dir on first run.
VENV="${TMPDIR:-/tmp}/tinylmguard-venv"
if [ ! -x "$VENV/bin/python" ]; then
  echo "First run: creating environment in $VENV ..."
  "$PY" -m venv "$VENV"
  if [ -d wheels ] && [ -n "$(ls -A wheels 2>/dev/null)" ]; then
    "$VENV/bin/pip" install -q --no-index --find-links=wheels -r requirements.txt
  else
    "$VENV/bin/pip" install -q -r requirements.txt
  fi
fi
exec "$VENV/bin/python" app/server.py "$@"
""")
    (root / "run_linux.sh").chmod(0o755)

    (root / "run_windows.bat").write_text("""@echo off
REM TinyLM-Guard demo launcher (Windows)
cd /d "%~dp0"
where python >nul 2>nul || (echo Python 3 not found. Install from python.org & pause & exit /b 1)
set VENV=%TEMP%\\tinylmguard-venv
if not exist "%VENV%\\Scripts\\python.exe" (
  echo First run: creating environment in %VENV% ...
  python -m venv "%VENV%"
  if exist wheels\\* (
    "%VENV%\\Scripts\\pip" install -q --no-index --find-links=wheels -r requirements.txt
  ) else (
    "%VENV%\\Scripts\\pip" install -q -r requirements.txt
  )
)
"%VENV%\\Scripts\\python" app\\server.py %*
pause
""")

    fetch_wheels(root / "wheels")
    shutil.copy(REPO / "demo" / "PORTABLE_README.md", root / "README.md")

    size = sum(f.stat().st_size for f in root.rglob("*") if f.is_file()) / 1e6
    print(f"\ndone — {size:.0f} MB total at {root}")


if __name__ == "__main__":
    main()
