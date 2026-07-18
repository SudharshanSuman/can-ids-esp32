"""ROAD dataset parser (Real ORNL Automotive Dynamometer).

Raw format: candump text lines  `(timestamp) can0 ID#DATA`  with hex ID/payload.
Labels come from attacks/capture_metadata.json: a frame is malicious iff its
time relative to capture start falls inside `injection_interval` AND its ID
matches `injection_id` ("XXX" = any ID, fuzzing) AND its payload matches
`injection_data_str` (per-nibble "X" wildcards).

Excluded: accelerator_attack_* captures (injection_id is null — the attack
exploits an ECU vulnerability without injecting frames, so there is nothing to
label at frame level). Masquerade variants are parsed and tagged with a
"_masquerade" capture suffix; downstream selection decides whether to use them.
"""

import json
import re
import sys

import numpy as np
import pandas as pd

from common import RAW_DIR, BYTE_COLS, finalize, save, summarize

ROAD_DIR = RAW_DIR / "road" / "road"

# 2-hex-char -> int lookup; dict .map is far faster than int(x, 16) per cell
HEX2 = {f"{v:02X}": v for v in range(256)} | {f"{v:02x}": v for v in range(256)}


def parse_candump(path) -> pd.DataFrame:
    """Vectorized parse of a candump log to timestamp/can_id/dlc/b0..b7."""
    raw = pd.read_csv(path, sep=" ", header=None, names=["ts", "iface", "frame"],
                      dtype=str, engine="c")
    ts = raw["ts"].str.strip("()").astype("float64")
    id_data = raw["frame"].str.split("#", n=1, expand=True)
    can_id = id_data[0].map(lambda s: int(s, 16))
    payload = id_data[1].fillna("")
    dlc = (payload.str.len() // 2).astype("int8")
    padded = payload.str.pad(16, side="right", fillchar="0")
    bytes_df = pd.DataFrame(
        {f"b{i}": padded.str.slice(2 * i, 2 * i + 2).map(HEX2)
         for i in range(8)},
        dtype="uint8")
    df = pd.DataFrame({"timestamp": ts, "can_id": can_id.astype("int32"),
                       "dlc": dlc})
    return pd.concat([df, bytes_df], axis=1), payload


def payload_matches(payload_hex: pd.Series, pattern: str) -> np.ndarray:
    """Match 16-hex-char payloads against a pattern with 'X' nibble wildcards."""
    regex = "^" + re.escape(pattern).replace("X", "[0-9A-Fa-f]") + "$"
    return payload_hex.str.pad(16, side="right", fillchar="0").str.match(regex).to_numpy()


def label_attack_capture(df, payload, meta) -> np.ndarray:
    start, end = meta["injection_interval"]
    rel = df["timestamp"] - df["timestamp"].iloc[0]
    in_window = (rel >= start) & (rel <= end)
    inj_id = meta["injection_id"]
    if inj_id == "XXX":  # fuzzing: any ID, payload pattern decides
        id_ok = np.ones(len(df), dtype=bool)
    else:
        id_ok = (df["can_id"] == int(inj_id, 16)).to_numpy()
    return (in_window.to_numpy() & id_ok
            & payload_matches(payload, meta["injection_data_str"])).astype("int8")


def main() -> None:
    if not ROAD_DIR.is_dir():
        sys.exit(f"ROAD raw data not found. Download road.zip from "
                 f"https://zenodo.org/records/10462796 and extract under {ROAD_DIR.parent}/")

    frames = []

    for log in sorted((ROAD_DIR / "ambient").glob("*.log")):
        df, _ = parse_candump(log)
        df["label"] = np.int8(0)
        df["capture"] = log.stem
        frames.append(df)
        print(f"  parsed ambient/{log.name}: {len(df):,} msgs")

    meta_all = json.load(open(ROAD_DIR / "attacks" / "capture_metadata.json"))
    for log in sorted((ROAD_DIR / "attacks").glob("*.log")):
        base = log.stem.removesuffix("_masquerade")
        meta = meta_all[base]
        if meta["injection_id"] is None:
            print(f"  skipped attacks/{log.name}: no injected frames (frame labels undefined)")
            continue
        df, payload = parse_candump(log)
        df["label"] = label_attack_capture(df, payload, meta)
        df["capture"] = log.stem
        frames.append(df)
        print(f"  parsed attacks/{log.name}: {len(df):,} msgs, {int(df['label'].sum()):,} attack")

    out = finalize(pd.concat(frames, ignore_index=True))
    path = save(out, "road")
    summarize(out, "road")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
