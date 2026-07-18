"""Survival Analysis Dataset (SAD) parser — HCRL, Korea University.

Documented raw format (https://ocslab.hksecurity.net/Datasets/survival-ids):
CSV lines  `Timestamp, CAN ID (hex), DLC, DATA0..DATA{dlc-1}, Flag`
where Flag is T (injected/attack) or R (normal). Three vehicles
(Sonata, Soul, Spark) x attack types (Flooding, Fuzzy, Malfunction).

NOTE: written against the documented format before the raw data was available
(campus network blocks the Dropbox link) — re-validate field order and
delimiter on first real run. The HCRL archive password is on the dataset page.
"""

import sys

import numpy as np
import pandas as pd

from common import RAW_DIR, finalize, save, summarize

SAD_DIR = RAW_DIR / "sad"
MANUAL_HELP = f"""SAD raw data not found under {SAD_DIR}/.
Manual download (campus firewall blocks Dropbox):
  1. From an unrestricted network, visit
     https://ocslab.hksecurity.net/Datasets/survival-ids
  2. Click the dataset "Download" link (Dropbox folder) and download everything.
     Archive password is shown on that page next to the link.
  3. Extract and place the per-vehicle CSV/TXT files anywhere under {SAD_DIR}/
"""


def parse_hcrl_flagged_csv(path) -> pd.DataFrame:
    """Parse HCRL-style flagged CSV where byte count varies with DLC."""
    rows = []
    with open(path, errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in (line.split(",") if "," in line else line.split())]
            if len(parts) < 4:
                continue
            ts, can_id, dlc = float(parts[0]), int(parts[1], 16), int(parts[2])
            data = [int(b, 16) for b in parts[3:3 + dlc]]
            flag = parts[3 + dlc] if len(parts) > 3 + dlc else "R"
            rows.append((ts, can_id, dlc, *data, *([0] * (8 - dlc)),
                         1 if flag.upper() == "T" else 0))
    cols = ["timestamp", "can_id", "dlc", *[f"b{i}" for i in range(8)], "label"]
    return pd.DataFrame(rows, columns=cols)


def main() -> None:
    files = sorted(p for p in SAD_DIR.rglob("*")
                   if p.suffix.lower() in (".csv", ".txt") and p.stat().st_size > 0)
    if not files:
        sys.exit(MANUAL_HELP)

    frames = []
    for f in files:
        df = parse_hcrl_flagged_csv(f)
        df["capture"] = f.stem
        frames.append(df)
        print(f"  parsed {f.relative_to(SAD_DIR)}: {len(df):,} msgs, "
              f"{int(df['label'].sum()):,} attack")

    out = finalize(pd.concat(frames, ignore_index=True))
    path = save(out, "sad")
    summarize(out, "sad")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
