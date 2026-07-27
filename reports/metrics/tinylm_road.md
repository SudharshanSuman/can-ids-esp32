# TinyLM-Guard held-out evaluation (road)

Threshold: NLL > 40.009 (ambient 99.5th pct). Model params: 214,208.

| capture | frames | attack | ROC-AUC | PR-AUC | F1 | recall | FPR% |
|---|--:|--:|--:|--:|--:|--:|--:|
| ambient_dyno_drive_basic_short | 1,063,624 | 0 | nan | nan | 0.000 | 0.000 | 7.34 |
| ambient_dyno_idle_radio_infotainment | 1,572,318 | 0 | nan | nan | 0.000 | 0.000 | 1.17 |
| ambient_highway_street_driving_diagnostics | 1,124,751 | 0 | nan | nan | 0.000 | 0.000 | 13.46 |
| correlated_signal_attack_1 | 81,262 | 2086 | 1.000 | 1.000 | 0.370 | 1.000 | 8.98 |
| correlated_signal_attack_1_masquerade | 79,176 | 2086 | 1.000 | 0.999 | 0.375 | 1.000 | 9.02 |
| fuzzing_attack_1 | 49,342 | 591 | 1.000 | 0.985 | 0.159 | 1.000 | 12.79 |
| max_speedometer_attack_1 | 213,397 | 2443 | 0.990 | 0.319 | 0.127 | 0.380 | 5.36 |
| max_speedometer_attack_1_masquerade | 210,953 | 2443 | 0.989 | 0.312 | 0.089 | 0.266 | 5.48 |
| reverse_light_off_attack_1 | 67,902 | 672 | 0.961 | 0.106 | 0.000 | 0.001 | 5.75 |
| reverse_light_off_attack_1_masquerade | 67,230 | 672 | 0.960 | 0.105 | 0.000 | 0.000 | 6.27 |
| reverse_light_on_attack_1 | 133,237 | 1992 | 0.968 | 0.174 | 0.001 | 0.003 | 6.11 |
| reverse_light_on_attack_1_masquerade | 131,246 | 1992 | 0.967 | 0.173 | 0.001 | 0.002 | 6.22 |
| **OVERALL** | 4,794,438 | 14977 | 0.975 | 0.344 | 0.038 | 0.424 | 6.59 |

## RF baseline (Phase 3, reports/metrics/identical.md)

TinyLM is unsupervised (ambient-only); the RF is supervised on labelled windows. Compare on the same held-out captures:

| train   | test   |   threshold |   accuracy |   precision |   recall |     f1 |   kappa |   roc_auc |   ms_per_window_batch |   ms_per_window_single |   n_test_windows |   test_attack_frac |
|:--------|:-------|------------:|-----------:|------------:|---------:|-------:|--------:|----------:|----------------------:|-----------------------:|-----------------:|-------------------:|
| road    | road   |      0.5074 |     0.7984 |       0.071 |   0.4529 | 0.1227 |  0.0728 |    0.7045 |                0.0016 |                54.8552 |          4794330 |             0.0311 |