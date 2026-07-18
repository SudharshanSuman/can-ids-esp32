"""Hand-computed sanity test for the window feature definitions.

Run: python3 test_windows.py
Also serves as the reference fixture for validating the C reimplementation
in firmware/esp32 (Phase 6) — same input, same expected outputs.
"""

import numpy as np
import pandas as pd

from windows import features_for_capture, N

# 12 frames -> 3 windows (last frames at index 9, 10, 11).
# Columns: timestamp, can_id, payload key (b0, rest 0), label
FRAMES = [
    # ts     id   b0  label
    (0.000, 0x100, 0xAA, 0),
    (0.010, 0x200, 0xBB, 0),
    (0.020, 0x100, 0xAA, 0),
    (0.030, 0x300, 0xCC, 0),
    (0.040, 0x100, 0xAA, 0),
    (0.050, 0x200, 0xBB, 0),
    (0.060, 0x100, 0xAA, 0),
    (0.070, 0x300, 0xCC, 0),
    (0.080, 0x100, 0xAA, 0),
    (0.095, 0x200, 0xDD, 0),   # window 1 ends here
    (0.100, 0x666, 0xEE, 1),   # attack frame; window 2 ends here
    (0.105, 0x666, 0xEE, 1),   # window 3 ends here
]


def make_df():
    rows = []
    for ts, cid, b0, lab in FRAMES:
        rows.append({"timestamp": ts, "can_id": cid, "dlc": 8,
                     **{f"b{i}": (b0 if i == 0 else 0) for i in range(8)},
                     "label": lab, "capture": "t"})
    return pd.DataFrame(rows)


# Expected values, computed by hand from the definitions in windows.py:
# Window 1 = frames 0..9:  IDs 100x5, 200x3, 300x2 -> uidc 3, cmafid 5, cmifid 2
#   payloads AAx5, BBx2, CCx2, DDx1 -> uplcw 4, cmafpl 5, cmifpl 1
#   dt_n = 0.095-0.080 = 0.015 ; dt_ID_n: prev 0x200 at 0.050 -> 0.045
#   wmdt = (0.095-0.000)/9 ; label 0
# Window 2 = frames 1..10: IDs 200x3,100x4,300x2,666x1 -> uidc 4, cmafid 4, cmifid 1
#   payloads BBx2? -> BB at 0.010,0.050 =2, AA x4, CC x2, DD x1, EE x1 -> uplcw 5, cmafpl 4, cmifpl 1
#   dt_n = 0.100-0.095 = 0.005 ; dt_ID_n: 0x666 first seen -> ts - t0 = 0.100
#   wmdt = (0.100-0.010)/9 ; label 1
# Window 3 = frames 2..11: IDs 100x4,300x2,200x2,666x2 -> uidc 4, cmafid 4, cmifid 2
#   payloads AAx4, CCx2, BBx1, DDx1, EEx2 -> uplcw 5, cmafpl 4, cmifpl 1
#   dt_n = 0.105-0.100 = 0.005 ; dt_ID_n: prev 0x666 at 0.100 -> 0.005
#   wmdt = (0.105-0.020)/9 ; label 1
EXPECTED = pd.DataFrame({
    "dt_n":    [0.015, 0.005, 0.005],
    "dt_ID_n": [0.045, 0.100, 0.005],
    "cmafid":  [5, 4, 4],
    "cmifid":  [2, 1, 2],
    "cmafpl":  [5, 4, 4],
    "cmifpl":  [1, 1, 1],
    "uidc":    [3, 4, 4],
    "nuidc":   [0.3, 0.4, 0.4],
    "uplcw":   [4, 5, 5],
    "nuplc":   [0.4, 0.5, 0.5],
    "wmdt":    [0.095 / 9, 0.090 / 9, 0.085 / 9],
    "label":   [0, 1, 1],
})


def main():
    got = features_for_capture(make_df())
    assert len(got) == len(FRAMES) - N + 1 == 3, f"window count {len(got)}"
    for col in EXPECTED.columns:
        np.testing.assert_allclose(
            got[col].to_numpy(dtype=float), EXPECTED[col].to_numpy(dtype=float),
            rtol=1e-5, err_msg=f"feature {col}")
    print(f"OK: {len(EXPECTED.columns)} features x 3 windows match hand-computed values")


if __name__ == "__main__":
    main()
