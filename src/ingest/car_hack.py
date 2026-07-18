"""Car Hacking: Attack & Defense Challenge 2020 parser — IEEE Dataport.

Documented raw format: CSV with header
  Timestamp, Arbitration_ID, DLC, Data, Class, SubClass
where Data is space- or empty-separated hex bytes and Class is Normal/Attack.

NOTE: written before raw data was available (IEEE Dataport requires a free
account login; no scriptable URL) — re-validate column names on first real run.
"""

import sys

import pandas as pd

from common import RAW_DIR, finalize, save, summarize

CH_DIR = RAW_DIR / "car_hack"
MANUAL_HELP = f"""Car Hacking Challenge 2020 raw data not found under {CH_DIR}/.
Manual download (requires free IEEE account — I cannot log in for you):
  1. Visit https://dx.doi.org/10.21227/qvr7-n418 (redirects to ieee-dataport.org)
  2. Sign in (or register, free), then use the dataset's download links/button.
  3. Extract all CSVs anywhere under {CH_DIR}/
"""


def parse_challenge_csv(path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, skipinitialspace=True)
    df.columns = [c.strip().lower() for c in df.columns]
    col = {c: c for c in df.columns}
    ts_col = next(c for c in df.columns if "time" in c)
    id_col = next(c for c in df.columns if "arbitration" in c or c == "can_id" or c == "id")
    dlc_col = next(c for c in df.columns if "dlc" in c)
    data_col = next(c for c in df.columns if c == "data" or "payload" in c)
    class_col = next(c for c in df.columns if c == "class")

    out = pd.DataFrame({
        "timestamp": df[ts_col].astype("float64"),
        "can_id": df[id_col].map(lambda s: int(str(s), 16)),
        "dlc": df[dlc_col].astype("int8"),
        "label": (df[class_col].str.strip().str.lower() == "attack").astype("int8"),
    })
    data = df[data_col].fillna("").str.replace(" ", "", regex=False)
    padded = data.str.pad(16, side="right", fillchar="0")
    for i in range(8):
        out[f"b{i}"] = padded.str.slice(2 * i, 2 * i + 2).map(lambda s: int(s, 16)).astype("uint8")
    return out


def main() -> None:
    files = sorted(p for p in CH_DIR.rglob("*.csv") if p.stat().st_size > 0)
    if not files:
        sys.exit(MANUAL_HELP)

    frames = []
    for f in files:
        df = parse_challenge_csv(f)
        df["capture"] = f.stem
        frames.append(df)
        print(f"  parsed {f.relative_to(CH_DIR)}: {len(df):,} msgs, "
              f"{int(df['label'].sum()):,} attack")

    out = finalize(pd.concat(frames, ignore_index=True))
    path = save(out, "car_hack")
    summarize(out, "car_hack")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
