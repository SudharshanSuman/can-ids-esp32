"""OTIDS / CAN intrusion dataset parser — HCRL, Korea University.

Documented raw format (https://ocslab.hksecurity.net/Dataset/CAN-intrusion-dataset):
text lines like
  Timestamp:          0.000000        ID: 0350    000    DLC: 8    05 20 ea 0a 20 1a 20 43
Four files: Attack_free, DoS_attack, Fuzzy_attack, Impersonation_attack.

Labeling: OTIDS ships NO per-frame labels. Conventions used here (from the
OTIDS paper's attack descriptions):
  - Attack_free      -> all normal
  - DoS_attack       -> frames with ID 0x000 are the injected flood -> attack
  - Impersonation    -> attack node impersonates ID 0x164 -> frames with that
                        ID after the documented onset are attack
  - Fuzzy_attack     -> injected frames use random IDs/payloads; HEURISTIC:
                        frames whose ID never appears in Attack_free are
                        labeled attack. This under-labels fuzzed frames that
                        reuse legitimate IDs — revisit once data is in hand.

NOTE: written before raw data was available (campus firewall blocks the
Dropbox link) — re-validate line format and labeling on first real run.
"""

import re
import sys

import pandas as pd

from common import RAW_DIR, finalize, save, summarize

OTIDS_DIR = RAW_DIR / "can_ids"
IMPERSONATION_ID = 0x164
IMPERSONATION_ONSET_S = 250.0

MANUAL_HELP = f"""OTIDS raw data not found under {OTIDS_DIR}/.
Manual download (campus firewall blocks Dropbox):
  1. From an unrestricted network, visit
     https://ocslab.hksecurity.net/Dataset/CAN-intrusion-dataset
  2. Click the dataset "Download" link (Dropbox folder); grab all four txt files
     (Attack_free, DoS_attack, Fuzzy_attack, Impersonation_attack).
  3. Place them anywhere under {OTIDS_DIR}/
"""

LINE_RE = re.compile(
    r"Timestamp:\s*([\d.]+)\s+ID:\s*([0-9a-fA-F]+)\s+(\d+)\s+DLC:\s*(\d+)\s*((?:[0-9a-fA-F]{2}\s*)*)")


def parse_otids_txt(path) -> pd.DataFrame:
    rows = []
    with open(path, errors="replace") as fh:
        for line in fh:
            m = LINE_RE.search(line)
            if not m:
                continue
            ts, can_id, _flags, dlc = (float(m.group(1)), int(m.group(2), 16),
                                       m.group(3), int(m.group(4)))
            data = [int(b, 16) for b in m.group(5).split()][:8]
            dlc = min(dlc, 8)
            rows.append((ts, can_id, dlc, *data, *([0] * (8 - len(data)))))
    cols = ["timestamp", "can_id", "dlc", *[f"b{i}" for i in range(8)]]
    return pd.DataFrame(rows, columns=cols)


def find_file(files, keyword):
    hits = [f for f in files if keyword.lower() in f.name.lower()]
    return hits[0] if hits else None


def main() -> None:
    files = sorted(p for p in OTIDS_DIR.rglob("*")
                   if p.suffix.lower() in (".txt", ".csv") and p.stat().st_size > 0
                   and p.suffix != ".bib")
    if not files:
        sys.exit(MANUAL_HELP)

    attack_free = find_file(files, "attack_free")
    if attack_free is None:
        sys.exit(f"Attack_free file required for fuzzy labeling; found only: "
                 f"{[f.name for f in files]}\n{MANUAL_HELP}")

    frames = []
    df_free = parse_otids_txt(attack_free)
    known_ids = set(df_free["can_id"].unique())
    df_free["label"] = 0
    df_free["capture"] = attack_free.stem
    frames.append(df_free)
    print(f"  parsed {attack_free.name}: {len(df_free):,} msgs (all normal, "
          f"{len(known_ids)} unique IDs)")

    for keyword, labeler in (
        ("dos", lambda d: (d["can_id"] == 0x000).astype("int8")),
        ("fuzzy", lambda d: (~d["can_id"].isin(known_ids)).astype("int8")),
        ("impersonation", lambda d: ((d["can_id"] == IMPERSONATION_ID)
                                     & (d["timestamp"] >= IMPERSONATION_ONSET_S)).astype("int8")),
    ):
        f = find_file(files, keyword)
        if f is None:
            print(f"  WARNING: no file matching '{keyword}' — skipped")
            continue
        df = parse_otids_txt(f)
        df["label"] = labeler(df)
        df["capture"] = f.stem
        frames.append(df)
        print(f"  parsed {f.name}: {len(df):,} msgs, {int(df['label'].sum()):,} attack")

    out = finalize(pd.concat(frames, ignore_index=True))
    path = save(out, "can_ids")
    summarize(out, "can_ids")
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
