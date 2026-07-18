"""ACHILLES-style sliding-window feature engineering.

Operates ONLY on the Phase-1 common schema (data/processed/<dataset>.parquet).
Window: n = 10 consecutive messages within one capture, stride 1 (overlapping).
A window is labeled attack (1) if ANY of its 10 messages is labeled attack.

Feature definitions (window = frames i-9..i, timestamps t, "last frame" = i):
  dt_n    time gap between the last two frames of the window, t[i] - t[i-1]
  dt_ID_n time since the previous frame with the SAME CAN ID as frame i
          (searched over the whole capture, not just the window; for an ID's
          first occurrence: time since capture start)
  cmafid  occurrence count of the most frequent CAN ID in the window
  cmifid  occurrence count of the least frequent CAN ID in the window
  cmafpl  occurrence count of the most frequent payload (8 bytes) in the window
  cmifpl  occurrence count of the least frequent payload in the window
  uidc    number of unique CAN IDs in the window
  nuidc   uidc / n
  uplcw   number of unique payloads in the window
  nuplc   uplcw / n
  wmdt    mean inter-frame gap in the window, (t[i] - t[i-9]) / (n - 1)

All are computable incrementally on-device from a 10-frame ring buffer plus a
per-ID last-seen-timestamp table; the ESP32 firmware (Phase 6) must replicate
these definitions exactly.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
FEATURES_DIR = REPO_ROOT / "data" / "features"

N = 10
CHUNK = 4_000_000  # windows per vectorized chunk (memory bound)

FEATURE_COLS = ["dt_n", "dt_ID_n", "cmafid", "cmifid", "cmafpl", "cmifpl",
                "uidc", "nuidc", "uplcw", "nuplc", "wmdt"]


def _window_counts(values: np.ndarray):
    """Per-window unique count and max/min value-frequency for a value array.

    values: 1-D array (len >= N). Returns (unique, max_freq, min_freq) per
    window, each of length len(values) - N + 1. Fully vectorized: sort each
    10-element window row, assign run ids via cumsum of change points, then
    per-row bincount with a row-offset trick.
    """
    sw = np.lib.stride_tricks.sliding_window_view(values, N)
    out_u = np.empty(len(sw), dtype=np.int8)
    out_max = np.empty(len(sw), dtype=np.int8)
    out_min = np.empty(len(sw), dtype=np.int8)
    for lo in range(0, len(sw), CHUNK):
        s = np.sort(sw[lo:lo + CHUNK], axis=1)
        w = len(s)
        change = np.empty((w, N), dtype=np.int8)
        change[:, 0] = 0
        change[:, 1:] = s[:, 1:] != s[:, :-1]
        rid = np.cumsum(change, axis=1, dtype=np.int8)      # run id 0..9 per row
        out_u[lo:lo + CHUNK] = rid[:, -1] + 1
        flat = rid.astype(np.int64) + (np.arange(w, dtype=np.int64)[:, None] * N)
        cnt = np.bincount(flat.ravel(), minlength=w * N).reshape(w, N)
        out_max[lo:lo + CHUNK] = cnt.max(axis=1)
        out_min[lo:lo + CHUNK] = np.where(cnt == 0, N + 1, cnt).min(axis=1)
    return out_u, out_max, out_min


def features_for_capture(g: pd.DataFrame) -> pd.DataFrame:
    """Compute window features for one capture (already time-sorted)."""
    t = g["timestamp"].to_numpy()
    ids = g["can_id"].to_numpy(dtype=np.int64)
    labels = g["label"].to_numpy(dtype=np.int64)
    if len(g) < N:
        return pd.DataFrame(columns=FEATURE_COLS + ["label"])

    # payload as a single int64 key (b0..b7 packed big-endian)
    payload = np.zeros(len(g), dtype=np.int64)
    for i in range(8):
        payload = (payload << 8) | g[f"b{i}"].to_numpy(dtype=np.int64)

    # per-frame time since previous same-ID frame (capture-wide)
    dt_id = pd.Series(t).groupby(ids).diff().to_numpy()
    dt_id = np.where(np.isnan(dt_id), t - t[0], dt_id)

    dt = np.diff(t, prepend=t[0])                # gap to previous frame
    last = np.arange(N - 1, len(g))              # index of each window's last frame

    uidc, cmafid, cmifid = _window_counts(ids)
    uplcw, cmafpl, cmifpl = _window_counts(payload)

    lab_cum = np.concatenate([[0], np.cumsum(labels)])
    win_label = (lab_cum[last + 1] - lab_cum[last + 1 - N]) > 0

    return pd.DataFrame({
        "dt_n": dt[last].astype(np.float32),
        "dt_ID_n": dt_id[last].astype(np.float32),
        "cmafid": cmafid, "cmifid": cmifid,
        "cmafpl": cmafpl, "cmifpl": cmifpl,
        "uidc": uidc, "nuidc": (uidc / N).astype(np.float32),
        "uplcw": uplcw, "nuplc": (uplcw / N).astype(np.float32),
        "wmdt": ((t[last] - t[last - (N - 1)]) / (N - 1)).astype(np.float32),
        "label": win_label.astype(np.int8),
    })


def run(dataset: str) -> None:
    src = PROCESSED_DIR / f"{dataset}.parquet"
    if not src.exists():
        sys.exit(f"{src} not found — run the Phase 1 parser for '{dataset}' first.")
    df = pd.read_parquet(src)
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    parts = []
    for cap, g in df.groupby("capture", sort=True):
        f = features_for_capture(g.reset_index(drop=True))
        f["capture"] = cap
        parts.append(f)
        print(f"  {cap}: {len(f):,} windows, {int(f['label'].sum()):,} attack")
    out = pd.concat(parts, ignore_index=True)

    n_att = int(out["label"].sum())
    print(f"[{dataset}] windows={len(out):,}  attack={n_att:,} "
          f"({100 * n_att / len(out):.2f}%)")
    out.to_parquet(FEATURES_DIR / f"{dataset}.parquet", index=False)
    out.to_csv(FEATURES_DIR / f"{dataset}.csv", index=False, float_format="%.6g")
    print(f"saved -> {FEATURES_DIR}/{dataset}.parquet + .csv")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python windows.py <dataset>   (road|sad|can_ids|car_hack)")
    run(sys.argv[1])
