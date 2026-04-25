"""ML pipeline for the Olist Brazilian e-commerce dataset.

Predicts customer satisfaction (review_score >= 4) at the order-item level.

Two model regimes:
    'order_time' - features available when the order is placed. Useful for
                   real-time risk scoring (flag risky orders before shipping).
    'post_delivery' - adds delivery-time features (days to deliver, lateness vs
                      estimate). Strictly more accurate but post-mortem.

Reports both so the gap is visible — that gap *is* the operational value of
on-time delivery.

Usage:
    python model.py --data-dir data/olist/ --regime order_time
    python model.py --data-dir data/olist/ --regime post_delivery --out figures/
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix, f1_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)


# Olist filename -> alias mapping. Real files are prefixed olist_*_dataset.csv.
OLIST_FILES = {
    "orders":    "olist_orders_dataset.csv",
    "items":     "olist_order_items_dataset.csv",
    "products":  "olist_products_dataset.csv",
    "reviews":   "olist_order_reviews_dataset.csv",
    "sellers":   "olist_sellers_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "category":  "product_category_name_translation.csv",
}


# ---------------------------------------------------------------------------
# Data loading and join
# ---------------------------------------------------------------------------

def _read(path: Path, name: str) -> pd.DataFrame:
    fpath = path / OLIST_FILES[name]
    if not fpath.exists():
        raise FileNotFoundError(
            f"Missing {fpath}. Download the Olist dataset from Kaggle and "
            f"unzip into {path}/"
        )
    return pd.read_csv(fpath)


def load_olist(data_dir: Path) -> pd.DataFrame:
    """Join Olist tables to one row per (order_id, product_id)."""
    orders    = _read(data_dir, "orders")
    items     = _read(data_dir, "items")
    products  = _read(data_dir, "products")
    reviews   = _read(data_dir, "reviews")
    sellers   = _read(data_dir, "sellers")
    customers = _read(data_dir, "customers")

    # category_translation is optional — script works without it.
    try:
        cat_trans = _read(data_dir, "category")
    except FileNotFoundError:
        cat_trans = None

    df = (items
          .merge(orders, on="order_id", how="inner")
          .merge(products, on="product_id", how="left")
          .merge(sellers, on="seller_id", how="left")
          .merge(customers, on="customer_id", how="left"))

    # Reviews can have multiple rows per order; take the first.
    rev = (reviews.sort_values("review_creation_date")
                  .drop_duplicates("order_id", keep="first")
                  [["order_id", "review_score"]])
    df = df.merge(rev, on="order_id", how="inner")     # drop orders with no review

    # Translate category names to English if translation table is present.
    if cat_trans is not None:
        df = df.merge(cat_trans, on="product_category_name", how="left")
        df["product_category_name"] = (
            df["product_category_name_english"].fillna(df["product_category_name"])
        )
        df = df.drop(columns="product_category_name_english")

    logger.info("Joined: %d order-item rows", len(df))
    return df


# ---------------------------------------------------------------------------
# Feature engineering (Olist-specific, on top of the universal ones)
# ---------------------------------------------------------------------------

@dataclass
class Features:
    X: pd.DataFrame
    y: pd.Series
    numeric_cols: list[str]
    categorical_cols: list[str]


def engineer_features(df: pd.DataFrame, regime: str = "order_time") -> tuple[pd.DataFrame, list[str], list[str]]:
    """Pure feature engineering — works for both training (whole frame) and
    prediction (a one-row frame). Returns (X, numeric_cols, categorical_cols).
    """
    df = df.copy()

    # --- Numeric features available at order time -----------------------
    df["log_price"] = np.log1p(df["price"])
    df["freight_ratio"] = df["freight_value"] / df["price"].clip(lower=0.01)
    df["log_weight"] = np.log1p(df["product_weight_g"].fillna(0))
    df["product_volume_cm3"] = (
        df["product_length_cm"].fillna(0)
        * df["product_height_cm"].fillna(0)
        * df["product_width_cm"].fillna(0)
    )
    df["log_volume"] = np.log1p(df["product_volume_cm3"])
    df["photos_qty"] = df["product_photos_qty"].fillna(0)
    df["description_length"] = df["product_description_length"].fillna(0)
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)

    numeric_cols = [
        "log_price", "freight_ratio", "log_weight", "log_volume",
        "photos_qty", "description_length", "same_state",
    ]

    # --- Post-delivery features -----------------------------------------
    if regime == "post_delivery":
        ts_cols = ["order_purchase_timestamp",
                   "order_delivered_customer_date",
                   "order_estimated_delivery_date"]
        for col in ts_cols:
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], errors="coerce")
        df["delivery_days"] = (
            (df["order_delivered_customer_date"] - df["order_purchase_timestamp"])
            .dt.total_seconds() / 86400
        )
        df["delivery_lateness"] = (
            (df["order_delivered_customer_date"] - df["order_estimated_delivery_date"])
            .dt.total_seconds() / 86400
        )
        numeric_cols += ["delivery_days", "delivery_lateness"]

    # --- Categorical ---------------------------------------------------
    df["product_category_name"] = df["product_category_name"].fillna("unknown")
    categorical_cols = ["product_category_name"]

    return df[numeric_cols + categorical_cols].copy(), numeric_cols, categorical_cols


def prepare_features(df: pd.DataFrame, regime: str = "order_time") -> Features:
    """Build feature matrix X and binary target y (review_score >= 4)."""
    df = df.dropna(subset=["review_score"]).copy()

    if regime == "post_delivery":
        # drop rows lacking delivery info
        if "order_delivered_customer_date" in df.columns:
            df = df.dropna(subset=["order_delivered_customer_date"])

    X, num_cols, cat_cols = engineer_features(df, regime=regime)
    y = (df["review_score"] >= 4).astype(int).reset_index(drop=True)
    X = X.reset_index(drop=True)

    logger.info("Regime=%s -> %d numeric, %d categorical features, n=%d",
                regime, len(num_cols), len(cat_cols), len(X))
    return Features(X=X, y=y, numeric_cols=num_cols, categorical_cols=cat_cols)


def predict_single(bundle: dict, raw_input: dict) -> dict:
    """Make a single prediction from a dict of raw values.

    `raw_input` keys: price, freight_value, product_weight_g,
    product_length_cm, product_height_cm, product_width_cm,
    product_photos_qty, product_description_length,
    product_category_name, customer_state, seller_state.
    """
    df = pd.DataFrame([raw_input])
    X, _, _ = engineer_features(df, regime=bundle["regime"])
    proba = float(bundle["pipeline"].predict_proba(X)[0, 1])
    return {
        "prob_positive": proba,
        "label_positive": int(proba >= 0.5),
        "regime": bundle["regime"],
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def build_models(numeric_cols: list[str], categorical_cols: list[str]) -> dict:
    """Return a dict of named sklearn pipelines with shared preprocessing."""
    preproc = ColumnTransformer([
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore",
                              min_frequency=20,            # collapse rare categories
                              sparse_output=False),
         categorical_cols),
    ])

    # Tree models don't need the scaler but the OHE+rare-collapse is still useful.
    tree_preproc = ColumnTransformer([
        ("num", "passthrough", numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore",
                              min_frequency=20, sparse_output=False),
         categorical_cols),
    ])

    models = {
        "LogReg (baseline)": Pipeline([
            ("prep", preproc),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced",
                                       random_state=42)),
        ]),
        "RandomForest": Pipeline([
            ("prep", tree_preproc),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=12,
                                           class_weight="balanced",
                                           n_jobs=-1, random_state=42)),
        ]),
    }

    # XGBoost is optional — gracefully fall back if not installed.
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = Pipeline([
            ("prep", tree_preproc),
            ("clf", XGBClassifier(
                n_estimators=300, max_depth=6, learning_rate=0.1,
                # XGBoost handles class imbalance via scale_pos_weight; we
                # set it dynamically below in fit_evaluate_all().
                scale_pos_weight=1.0,
                eval_metric="logloss", random_state=42, n_jobs=-1,
            )),
        ])
    except ImportError:
        logger.warning("xgboost not installed; skipping")

    return models


@dataclass
class ModelResult:
    name: str
    accuracy: float
    f1: float
    balanced_accuracy: float
    roc_auc: float
    confusion_matrix: np.ndarray
    fitted: Pipeline


def fit_evaluate_all(models: dict, X_train, y_train, X_test, y_test) -> list[ModelResult]:
    results = []
    # Class weight for XGBoost: scale_pos_weight = neg / pos.
    pos_rate = y_train.mean()
    spw = (1 - pos_rate) / max(pos_rate, 1e-9)

    for name, pipe in models.items():
        if name == "XGBoost":
            pipe.named_steps["clf"].set_params(scale_pos_weight=spw)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        results.append(ModelResult(
            name=name,
            accuracy=accuracy_score(y_test, y_pred),
            f1=f1_score(y_test, y_pred),
            balanced_accuracy=balanced_accuracy_score(y_test, y_pred),
            roc_auc=roc_auc_score(y_test, y_proba),
            confusion_matrix=confusion_matrix(y_test, y_pred),
            fitted=pipe,
        ))
        logger.info("%-20s  acc=%.3f  f1=%.3f  balacc=%.3f  auc=%.3f",
                    name, results[-1].accuracy, results[-1].f1,
                    results[-1].balanced_accuracy, results[-1].roc_auc)
    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_full_evaluation(results: list[ModelResult], X_test, y_test,
                         out_path: Path) -> None:
    """One row of confusion matrices + a single ROC plot with all models."""
    n = len(results)
    fig = plt.figure(figsize=(5 * n, 9))
    gs = fig.add_gridspec(2, n)

    # Top row: confusion matrices.
    for i, r in enumerate(results):
        ax = fig.add_subplot(gs[0, i])
        sns.heatmap(r.confusion_matrix, annot=True, fmt="d", cmap="Blues",
                    cbar=False, ax=ax,
                    xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"])
        ax.set_title(f"{r.name}\nacc={r.accuracy:.3f}  f1={r.f1:.3f}  auc={r.roc_auc:.3f}")
        ax.set_ylabel("True")
        ax.set_xlabel("Predicted")

    # Bottom row: shared ROC.
    ax = fig.add_subplot(gs[1, :])
    for r in results:
        proba = r.fitted.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        ax.plot(fpr, tpr, label=f"{r.name} (AUC={r.roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right")
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(result: ModelResult, X_test, y_test,
                            feature_names_out: list[str],
                            out_path: Path, top_k: int = 15) -> None:
    """Permutation importance — model-agnostic and more reliable than tree
    feature_importances_ (which inflates high-cardinality features)."""
    perm = permutation_importance(result.fitted, X_test, y_test,
                                  n_repeats=5, random_state=42, n_jobs=-1)
    # Permutation importance is computed on the input feature columns
    # (pre-OHE), so we use the original column names.
    importances = pd.Series(perm.importances_mean, index=X_test.columns)
    importances = importances.sort_values(ascending=False).head(top_k)

    fig, ax = plt.subplots(figsize=(8, max(4, 0.3 * len(importances))))
    sns.barplot(x=importances.values, y=importances.index, ax=ax,
                hue=importances.index, palette="viridis", legend=False)
    ax.set_title(f"Permutation importance — {result.name}")
    ax.set_xlabel("Mean drop in score when shuffled")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def run_pipeline(data_dir: Path, regime: str, figures_dir: Path,
                 test_size: float = 0.3, random_state: int = 42,
                 save_path: Optional[Path] = None) -> dict:
    df = load_olist(data_dir)
    feats = prepare_features(df, regime=regime)

    X_train, X_test, y_train, y_test = train_test_split(
        feats.X, feats.y, test_size=test_size,
        stratify=feats.y, random_state=random_state,
    )
    logger.info("Train: %d  Test: %d  pos_rate(train)=%.3f",
                len(X_train), len(X_test), y_train.mean())

    # Majority-class baseline.
    majority = y_train.mode().iloc[0]
    baseline_acc = (y_test == majority).mean()
    logger.info("Majority-class baseline accuracy on test: %.3f", baseline_acc)

    models = build_models(feats.numeric_cols, feats.categorical_cols)
    results = fit_evaluate_all(models, X_train, y_train, X_test, y_test)

    figures_dir.mkdir(parents=True, exist_ok=True)
    plot_full_evaluation(results, X_test, y_test,
                         figures_dir / f"model_eval_{regime}.png")
    best = max(results, key=lambda r: r.f1)
    plot_feature_importance(best, X_test, y_test, feats.X.columns.tolist(),
                            figures_dir / f"feature_importance_{regime}.png")
    logger.info("Best by F1: %s (f1=%.3f)", best.name, best.f1)

    # Save the model bundle for the dashboard.
    if save_path is not None:
        import joblib
        bundle = {
            "pipeline": best.fitted,
            "regime": regime,
            "numeric_cols": feats.numeric_cols,
            "categorical_cols": feats.categorical_cols,
            "categories": sorted(df["product_category_name"].dropna().unique().tolist()),
            "states": sorted(
                pd.concat([df["customer_state"], df["seller_state"]])
                  .dropna().unique().tolist()
            ),
            "metrics": {
                "model": best.name,
                "accuracy": best.accuracy,
                "f1": best.f1,
                "balanced_accuracy": best.balanced_accuracy,
                "roc_auc": best.roc_auc,
                "n_train": len(X_train),
                "n_test": len(X_test),
                "baseline_acc": baseline_acc,
            },
            "feature_ranges": {
                col: {"min": float(feats.X[col].min()),
                      "max": float(feats.X[col].max()),
                      "median": float(feats.X[col].median())}
                for col in feats.numeric_cols
            },
        }
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, save_path)
        logger.info("Saved model bundle to %s", save_path)

    return {"results": results, "best": best, "baseline_acc": baseline_acc,
            "n_train": len(X_train), "n_test": len(X_test)}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Olist customer-satisfaction model.")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Folder containing the unzipped Olist CSVs.")
    parser.add_argument("--regime", choices=["order_time", "post_delivery"],
                        default="order_time")
    parser.add_argument("--figures-dir", type=Path, default=Path("notebooks/figures"))
    parser.add_argument("--save", type=Path, default=None,
                        help="Save trained model bundle to this path "
                             "(e.g. artifacts/olist_model.joblib).")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    run_pipeline(args.data_dir, args.regime, args.figures_dir, save_path=args.save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
