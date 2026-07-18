"""Phase 4: SHAP global explainability for the tuned RF models.

For each dataset's model:
  reports/shap/<dataset>_importance.png   global mean-|SHAP| bar chart
  reports/shap/<dataset>_ranking.json     features ranked by mean |SHAP|
                                          (consumed by the firmware exporter as
                                          the alert "why" tag ordering)

SHAP values are computed on a stratified sample of windows (all-window SHAP is
unnecessary for a global ranking and TreeExplainer scales with rows x trees).
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

REPO_ROOT = Path(__file__).resolve().parents[2]
FEATURES_DIR = REPO_ROOT / "data" / "features"
MODELS_DIR = REPO_ROOT / "models"
SHAP_DIR = REPO_ROOT / "reports" / "shap"

SAMPLE_PER_CLASS = 10_000
SEED = 42


def stratified_sample(df: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for lab, g in df.groupby("label"):
        parts.append(g.sample(min(len(g), SAMPLE_PER_CLASS), random_state=SEED))
    return pd.concat(parts)


def class1_shap(explainer, X: np.ndarray) -> np.ndarray:
    """Return (n, features) SHAP values for the attack class across shap APIs."""
    sv = explainer.shap_values(X, check_additivity=False)
    if isinstance(sv, list):          # older API: [class0, class1]
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:                  # newer API: (n, features, classes)
        return sv[:, :, 1]
    return sv


def analyze(dataset: str) -> None:
    bundle = joblib.load(MODELS_DIR / f"{dataset}_rf.joblib")
    clf, feats = bundle["model"], bundle["features"]
    df = pd.read_parquet(FEATURES_DIR / f"{dataset}.parquet")
    sample = stratified_sample(df)
    X = sample[feats].to_numpy(dtype=np.float32)
    print(f"[{dataset}] SHAP on {len(X):,} sampled windows "
          f"({int(sample['label'].sum()):,} attack)")

    sv = class1_shap(shap.TreeExplainer(clf), X)
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1]

    ranking = [{"rank": i + 1, "feature": feats[j], "mean_abs_shap": float(mean_abs[j])}
               for i, j in enumerate(order)]
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    (SHAP_DIR / f"{dataset}_ranking.json").write_text(json.dumps(ranking, indent=2))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh([feats[j] for j in order[::-1]], mean_abs[order[::-1]], color="#4878CF")
    ax.set_xlabel("mean |SHAP value| (attack class)")
    ax.set_title(f"Global feature importance — {dataset} (tuned RF)")
    fig.tight_layout()
    fig.savefig(SHAP_DIR / f"{dataset}_importance.png", dpi=150)
    plt.close(fig)

    for r in ranking:
        print(f"  {r['rank']:>2}. {r['feature']:<8} {r['mean_abs_shap']:.5f}")
    print(f"saved -> {SHAP_DIR}/{dataset}_importance.png + _ranking.json")


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["road"]):
        analyze(ds)
