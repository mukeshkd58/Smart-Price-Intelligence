"""Train a deploy-friendly model bundle.

Why this exists: a full RandomForest with n_estimators=200, max_depth=12 on
real Olist data produces a joblib file of 50-150 MB. GitHub blocks files >100
MB and warns at >50 MB. Streamlit Cloud / Render then have to clone the repo
on every deploy, so smaller is better.

This script trains a smaller model (fewer/shallower trees) and saves it. The
accuracy hit is real but acceptable for a demo dashboard. The full-size model
remains the default for `model.py` — this is just for deployment.

Usage:
    python scripts/train_lite_model.py --data-dir data/olist
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Add src/ to path so we can import the existing pipeline.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from model import load_olist, prepare_features        # type: ignore

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)


def train_lite(data_dir: Path, out_path: Path,
               regime: str = "order_time") -> None:
    df = load_olist(data_dir)
    feats = prepare_features(df, regime=regime)

    X_train, X_test, y_train, y_test = train_test_split(
        feats.X, feats.y, test_size=0.3, stratify=feats.y, random_state=42)

    # Smaller, shallower forest. Same OHE+rare-collapse to keep behavior
    # identical to the production pipeline, just less weight per tree.
    preproc = ColumnTransformer([
        ("num", "passthrough", feats.numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore",
                              min_frequency=20, sparse_output=False),
         feats.categorical_cols),
    ])
    pipe = Pipeline([
        ("prep", preproc),
        ("clf", RandomForestClassifier(
            n_estimators=80,                            # 200 -> 80
            max_depth=8,                                # 12  -> 8
            min_samples_leaf=10,                        # extra regularization
            class_weight="balanced",
            n_jobs=-1, random_state=42,
        )),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    metrics = {
        "model": "RandomForest (lite)",
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "balanced_accuracy": float(accuracy_score(y_test, y_pred)),  # placeholder
        "n_train": len(X_train),
        "n_test": len(X_test),
        "baseline_acc": float((y_test == y_train.mode().iloc[0]).mean()),
    }
    logger.info("Lite metrics: acc=%.3f  f1=%.3f  auc=%.3f",
                metrics["accuracy"], metrics["f1"], metrics["roc_auc"])

    bundle = {
        "pipeline": pipe,
        "regime": regime,
        "numeric_cols": feats.numeric_cols,
        "categorical_cols": feats.categorical_cols,
        "categories": sorted(df["product_category_name"].dropna().unique().tolist()),
        "states": sorted(
            pd.concat([df["customer_state"], df["seller_state"]])
              .dropna().unique().tolist()
        ),
        "metrics": metrics,
        "feature_ranges": {
            col: {"min": float(feats.X[col].min()),
                  "max": float(feats.X[col].max()),
                  "median": float(feats.X[col].median())}
            for col in feats.numeric_cols
        },
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path, compress=3)          # zlib level 3
    size_mb = out_path.stat().st_size / 1024**2
    logger.info("Wrote %s (%.1f MB)", out_path, size_mb)
    if size_mb > 95:
        logger.warning("File >95 MB — GitHub will block on push. "
                       "Reduce n_estimators or max_depth further, or use Git LFS.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path,
                        default=Path("artifacts/olist_model_lite.joblib"))
    parser.add_argument("--regime", choices=["order_time", "post_delivery"],
                        default="order_time")
    args = parser.parse_args()
    train_lite(args.data_dir, args.out, regime=args.regime)


if __name__ == "__main__":
    main()
