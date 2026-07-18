"""Common schema for all CAN IDS datasets.

Every parser in this package must emit a DataFrame with exactly these columns:

    timestamp : float64  seconds (dataset-native epoch or relative; monotonic per capture)
    can_id    : int32    numeric CAN arbitration ID
    dlc       : int8     data length code 0-8
    b0..b7    : uint8    payload bytes, zero-padded to 8
    label     : int8     0 = normal, 1 = attack
    capture   : str      source capture/file name; windows must never span captures

Downstream code (features, training) may only depend on this schema.
"""

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

BYTE_COLS = [f"b{i}" for i in range(8)]
SCHEMA_COLS = ["timestamp", "can_id", "dlc", *BYTE_COLS, "label", "capture"]

DTYPES = {
    "timestamp": "float64",
    "can_id": "int32",
    "dlc": "int8",
    **{c: "uint8" for c in BYTE_COLS},
    "label": "int8",
    "capture": "str",
}


def finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Order columns, enforce dtypes, sort by capture then timestamp."""
    df = df[SCHEMA_COLS].astype(DTYPES)
    df = df.sort_values(["capture", "timestamp"], kind="stable").reset_index(drop=True)
    return df


def save(df: pd.DataFrame, name: str) -> Path:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / f"{name}.parquet"
    df.to_parquet(out, index=False)
    return out


def summarize(df: pd.DataFrame, name: str) -> None:
    n = len(df)
    n_attack = int(df["label"].sum())
    print(f"[{name}] rows={n:,}  captures={df['capture'].nunique()}  "
          f"attack={n_attack:,} ({100 * n_attack / n:.2f}%)  "
          f"normal={n - n_attack:,} ({100 * (n - n_attack) / n:.2f}%)")
    per_cap = df.groupby("capture")["label"].agg(["size", "sum"])
    for cap, row in per_cap.iterrows():
        print(f"    {cap}: {row['size']:>9,} msgs, {row['sum']:>8,} attack")
