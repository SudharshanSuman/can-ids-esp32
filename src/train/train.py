"""Phase 3: Random Forest training + Optuna hyperparameter search.

Split design: stride-1 windows overlap in 9 of 10 frames, so a random row
split leaks between train and test. Splits are therefore BY CAPTURE, and a
masquerade log is always kept on the same side as its non-masquerade twin
(same underlying session). Optuna optimizes F1 via GroupKFold over capture
groups inside the training set.

Regimes (matching ACHILLES Tables II-IV):
  identical: train/test on held-out captures of the same dataset
  cross:     model trained on dataset A, evaluated on ALL windows of dataset B

Artifacts:
  models/<dataset>_rf.joblib            best tuned model + metadata
  models/<dataset>_feature_stats.json   train-set per-feature mean/std (for the
                                        firmware's "why" tag, Phase 6)
  reports/metrics/identical.csv|md, cross.csv|md
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR = REPO_ROOT / "data" / "features"
MODELS_DIR = REPO_ROOT / "models"
METRICS_DIR = REPO_ROOT / "reports" / "metrics"

FEATURE_COLS = ["dt_n", "dt_ID_n", "cmafid", "cmifid", "cmafpl", "cmifpl",
                "uidc", "nuidc", "uplcw", "nuplc", "wmdt"]

SEED = 42
N_TRIALS = 25
TUNE_SUBSAMPLE = 400_000   # rows used per Optuna trial
FIT_MAX_NORMAL = 1_500_000  # normal-window cap for the final fit

# Held-out test captures per dataset (group = capture minus "_masquerade").
# ROAD: one full run of each repeated attack type + 3 diverse ambient captures.
# The single-run coolant attack stays in train so every attack type is seen.
TEST_GROUPS = {
    "road": [
        "correlated_signal_attack_1", "fuzzing_attack_1",
        "max_speedometer_attack_1", "reverse_light_off_attack_1",
        "reverse_light_on_attack_1",
        "ambient_dyno_drive_basic_short", "ambient_dyno_idle_radio_infotainment",
        "ambient_highway_street_driving_diagnostics",
    ],
    # sad / can_ids / car_hack: define once their data is ingested.
}


def group_key(capture: str) -> str:
    return capture.removesuffix("_masquerade")


def load(dataset: str) -> pd.DataFrame:
    path = FEATURES_DIR / f"{dataset}.parquet"
    if not path.exists():
        sys.exit(f"{path} not found — run Phase 2 for '{dataset}' first.")
    df = pd.read_parquet(path)
    df["group"] = df["capture"].map(group_key)
    return df


def split(df: pd.DataFrame, dataset: str):
    """Capture-grouped split. Masquerade captures are excluded from TRAINING
    (their timing/frequency stats are near-normal by construction — label
    noise for this feature set) but kept in the TEST set for honest reporting."""
    if dataset not in TEST_GROUPS:
        sys.exit(f"No test-capture split defined for '{dataset}' yet — add it to "
                 f"TEST_GROUPS in {__file__} after inspecting its captures.")
    test_mask = df["group"].isin(TEST_GROUPS[dataset])
    train_df = df[~test_mask]
    train_df = train_df[~train_df["capture"].str.endswith("_masquerade")]
    return train_df, df[test_mask]


def subsample(df: pd.DataFrame, max_normal: int, max_attack: int | None = None,
              seed: int = SEED) -> pd.DataFrame:
    """Attack windows (optionally capped) + up to max_normal normal windows."""
    attack = df[df["label"] == 1]
    normal = df[df["label"] == 0]
    if max_attack is not None and len(attack) > max_attack:
        attack = attack.sample(max_attack, random_state=seed)
    if len(normal) > max_normal:
        normal = normal.sample(max_normal, random_state=seed)
    return pd.concat([attack, normal]).sample(frac=1, random_state=seed)


def tune(train_df: pd.DataFrame, dataset: str) -> dict:
    tune_df = subsample(train_df, max_normal=TUNE_SUBSAMPLE, max_attack=150_000)
    X = tune_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = tune_df["label"].to_numpy()
    groups = tune_df["group"].to_numpy()

    def objective(trial):
        params = dict(
            n_estimators=trial.suggest_int("n_estimators", 50, 300, step=25),
            max_depth=trial.suggest_int("max_depth", 6, 24),
            min_samples_leaf=trial.suggest_int("min_samples_leaf", 1, 20, log=True),
            max_features=trial.suggest_categorical("max_features", ["sqrt", "log2", 0.5]),
            class_weight=trial.suggest_categorical("class_weight", [None, "balanced"]),
        )
        # score = best-F1 operating point on the PR curve, averaged over folds
        # (the deployment threshold is chosen the same way, so this is the
        # quantity we actually care about)
        scores = []
        for tr, va in GroupKFold(n_splits=3).split(X, y, groups):
            clf = RandomForestClassifier(**params, n_jobs=-1, random_state=SEED)
            clf.fit(X[tr], y[tr])
            prec, rec, _ = precision_recall_curve(y[va], clf.predict_proba(X[va])[:, 1])
            f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
            scores.append(float(np.max(f1)))
        return float(np.mean(scores))

    MODELS_DIR.mkdir(exist_ok=True)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=SEED),
                                study_name=f"rf_{dataset}",
                                storage=f"sqlite:///{MODELS_DIR}/optuna_{dataset}.db",
                                load_if_exists=True)
    done = len([t for t in study.trials
                if t.state == optuna.trial.TrialState.COMPLETE])
    if done < N_TRIALS:
        study.optimize(objective, n_trials=N_TRIALS - done, show_progress_bar=False)
    print(f"[{dataset}] best CV F1={study.best_value:.4f}  params={study.best_params}")
    return study.best_params


def pick_threshold(params: dict, tune_df: pd.DataFrame) -> float:
    """Best-F1 threshold from out-of-fold probabilities on the training side."""
    X = tune_df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = tune_df["label"].to_numpy()
    groups = tune_df["group"].to_numpy()
    oof = np.zeros(len(y))
    for tr, va in GroupKFold(n_splits=3).split(X, y, groups):
        clf = RandomForestClassifier(**params, n_jobs=-1, random_state=SEED)
        clf.fit(X[tr], y[tr])
        oof[va] = clf.predict_proba(X[va])[:, 1]
    prec, rec, thr = precision_recall_curve(y, oof)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-12, None)
    best = int(np.argmax(f1[:-1]))
    print(f"  threshold={thr[best]:.4f} (oof F1={f1[best]:.4f} "
          f"prec={prec[best]:.4f} rec={rec[best]:.4f})")
    return float(thr[best])


def evaluate(clf, df: pd.DataFrame, threshold: float = 0.5) -> dict:
    X = df[FEATURE_COLS].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()
    t0 = time.perf_counter()
    proba = clf.predict_proba(X)[:, 1]
    batch_s = time.perf_counter() - t0
    pred = (proba >= threshold).astype(int)

    # single-window latency: median over 200 one-row predict_proba calls
    one = X[:1]
    lat = []
    for _ in range(200):
        t0 = time.perf_counter()
        clf.predict_proba(one)
        lat.append(time.perf_counter() - t0)

    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "kappa": cohen_kappa_score(y, pred),
        "roc_auc": roc_auc_score(y, proba) if len(np.unique(y)) > 1 else float("nan"),
        "ms_per_window_batch": 1000 * batch_s / len(X),
        "ms_per_window_single": 1000 * float(np.median(lat)),
        "n_test_windows": len(X),
        "test_attack_frac": float(y.mean()),
    }


def train_dataset(dataset: str):
    df = load(dataset)
    train_df, test_df = split(df, dataset)
    print(f"[{dataset}] train windows={len(train_df):,} "
          f"({train_df['label'].mean():.2%} attack)  "
          f"test windows={len(test_df):,} ({test_df['label'].mean():.2%} attack)")

    best = tune(train_df, dataset)
    threshold = pick_threshold(
        best, subsample(train_df, max_normal=TUNE_SUBSAMPLE, max_attack=150_000))

    fit_df = subsample(train_df, max_normal=FIT_MAX_NORMAL)
    X, y = fit_df[FEATURE_COLS].to_numpy(dtype=np.float32), fit_df["label"].to_numpy()
    clf = RandomForestClassifier(**best, n_jobs=-1, random_state=SEED)
    t0 = time.perf_counter()
    clf.fit(X, y)
    print(f"[{dataset}] final fit on {len(X):,} rows in {time.perf_counter()-t0:.1f}s")

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": clf, "params": best, "threshold": threshold,
                 "features": FEATURE_COLS, "dataset": dataset,
                 "test_groups": TEST_GROUPS[dataset]},
                MODELS_DIR / f"{dataset}_rf.joblib")
    stats = {c: {"mean": float(fit_df[c].mean()), "std": float(fit_df[c].std())}
             for c in FEATURE_COLS}
    (MODELS_DIR / f"{dataset}_feature_stats.json").write_text(json.dumps(stats, indent=2))

    return clf, threshold, evaluate(clf, test_df, threshold)


def main(datasets):
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    models, identical = {}, []
    for ds in datasets:
        clf, threshold, m = train_dataset(ds)
        models[ds] = (clf, threshold)
        identical.append({"train": ds, "test": ds, "threshold": threshold, **m})
        print(f"[identical {ds}] " + "  ".join(f"{k}={v:.4f}" for k, v in m.items()
                                              if isinstance(v, float)))

    ident = pd.DataFrame(identical)
    ident.to_csv(METRICS_DIR / "identical.csv", index=False)
    (METRICS_DIR / "identical.md").write_text(ident.round(4).to_markdown(index=False))

    if len(datasets) > 1:
        rows = []
        for a in datasets:
            for b in datasets:
                if a == b:
                    continue
                clf_a, thr_a = models[a]
                m = evaluate(clf_a, load(b), thr_a)
                rows.append({"train": a, "test": b, "threshold": thr_a, **m})
                print(f"[cross {a}->{b}] f1={m['f1']:.4f} auc={m['roc_auc']:.4f}")
        cross = pd.DataFrame(rows)
        cross.to_csv(METRICS_DIR / "cross.csv", index=False)
        (METRICS_DIR / "cross.md").write_text(cross.round(4).to_markdown(index=False))
    else:
        print("cross-dataset regime skipped: only one dataset available "
              "(waiting on manual downloads)")


if __name__ == "__main__":
    main(sys.argv[1:] or ["road"])
