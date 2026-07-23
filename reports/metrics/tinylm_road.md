# TinyLM-Guard held-out evaluation (road)

Threshold: NLL > 34.854 (ambient 99.0th pct). Model params: 168,832.

| capture | frames | attack | ROC-AUC | PR-AUC | F1 | recall | FPR% |
|---|--:|--:|--:|--:|--:|--:|--:|
| ambient_dyno_drive_basic_short | 1,063,624 | 0 | nan | nan | 0.000 | 0.000 | 0.74 |
| ambient_dyno_idle_radio_infotainment | 1,572,318 | 0 | nan | nan | 0.000 | 0.000 | 0.06 |
| ambient_highway_street_driving_diagnostics | 1,124,751 | 0 | nan | nan | 0.000 | 0.000 | 2.72 |
| correlated_signal_attack_1 | 81,262 | 2086 | 1.000 | 0.999 | 0.773 | 1.000 | 1.54 |
| correlated_signal_attack_1_masquerade | 79,176 | 2086 | 1.000 | 0.999 | 0.778 | 1.000 | 1.54 |
| fuzzing_attack_1 | 49,342 | 591 | 1.000 | 0.997 | 0.611 | 1.000 | 1.54 |
| max_speedometer_attack_1 | 213,397 | 2443 | 0.994 | 0.432 | 0.634 | 0.756 | 0.73 |
| max_speedometer_attack_1_masquerade | 210,953 | 2443 | 0.991 | 0.361 | 0.479 | 0.519 | 0.76 |
| reverse_light_off_attack_1 | 67,902 | 672 | 0.947 | 0.079 | 0.000 | 0.000 | 0.69 |
| reverse_light_off_attack_1_masquerade | 67,230 | 672 | 0.949 | 0.083 | 0.000 | 0.000 | 0.70 |
| reverse_light_on_attack_1 | 133,237 | 1992 | 0.964 | 0.161 | 0.000 | 0.000 | 0.73 |
| reverse_light_on_attack_1_masquerade | 131,246 | 1992 | 0.963 | 0.160 | 0.000 | 0.000 | 0.74 |
| **OVERALL** | 4,794,438 | 14977 | 0.976 | 0.377 | 0.221 | 0.526 | 1.01 |

## RF baseline (Phase 3, reports/metrics/identical.md)

TinyLM is unsupervised (ambient-only); the RF is supervised on labelled windows. Compare on the same held-out captures:

| train   | test   |   threshold |   accuracy |   precision |   recall |     f1 |   kappa |   roc_auc |   ms_per_window_batch |   ms_per_window_single |   n_test_windows |   test_attack_frac |
|:--------|:-------|------------:|-----------:|------------:|---------:|-------:|--------:|----------:|----------------------:|-----------------------:|-----------------:|-------------------:|
| road    | road   |      0.5074 |     0.7984 |       0.071 |   0.4529 | 0.1227 |  0.0728 |    0.7045 |                0.0016 |                54.8552 |          4794330 |             0.0311 |