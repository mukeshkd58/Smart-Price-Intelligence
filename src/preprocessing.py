"""Clean raw scraped product data into an analysis-ready CSV.

Pipeline:
    1. Load + validate columns
    2. Coerce types (numeric where applicable, strings stripped)
    3. Drop invalid rows (no title, missing/non-positive price)
    4. Deduplicate on UPC (fall back to URL)
    5. Fill missing values with field-appropriate defaults
    6. Add normalized rating (0-1 scale) and discount column if present

Usage:
    python preprocessing.py                                  # data/raw_products.csv -> data/clean_products.csv
    python preprocessing.py --in raw.csv --out clean.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["title", "price", "rating", "url"]
NUMERIC_INT_COLUMNS = ["rating", "availability", "num_reviews"]
TEXT_COLUMNS = ["title", "category", "upc", "description", "url"]


# ---------------------------------------------------------------------------
# Cleaning steps (each is pure: takes df, returns df)
# ---------------------------------------------------------------------------

def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing required column(s): {missing}")
    logger.info("Loaded %d row(s) from %s", len(df), path)
    return df


def coerce_types(df: pd.DataFrame) -> pd.DataFrame:
    """Best-effort numeric coercion; non-parseable values become NaN."""
    df = df.copy()

    # Price: strip currency symbols/commas if the column is still string-typed
    # (e.g. raw scraped data from a different source). Idempotent on numeric input.
    if not pd.api.types.is_numeric_dtype(df["price"]):
        df["price"] = (
            df["price"].astype("string")
                       .str.replace(r"[^\d.\-]", "", regex=True)
        )
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    for col in NUMERIC_INT_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    for col in TEXT_COLUMNS:
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip()
            # Treat empty strings as missing to unify with NaN downstream.
            df.loc[df[col] == "", col] = pd.NA

    return df


def drop_invalid(df: pd.DataFrame) -> pd.DataFrame:
    """A row is invalid if it has no title or no positive price."""
    n0 = len(df)
    mask = df["title"].notna() & df["price"].notna() & (df["price"] > 0)
    dropped = (~mask).sum()
    if dropped:
        logger.info("Dropped %d invalid row(s): missing title or non-positive price", dropped)
    return df[mask].copy()


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Prefer UPC as the natural key; fall back to URL when UPC is missing."""
    n0 = len(df)
    df = df.copy()
    # Build a synthetic key column so drop_duplicates handles both sources.
    if "upc" in df.columns:
        key = df["upc"].fillna(df["url"])
    else:
        key = df["url"]
    df = df.assign(_dedup_key=key).drop_duplicates(subset="_dedup_key", keep="first")
    df = df.drop(columns="_dedup_key")
    if (n0 - len(df)) > 0:
        logger.info("Dropped %d duplicate row(s)", n0 - len(df))
    return df


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Imputation choices documented per-column."""
    df = df.copy()
    if "availability" in df.columns:
        df["availability"] = df["availability"].fillna(0)              # blank => out of stock
    if "num_reviews" in df.columns:
        df["num_reviews"] = df["num_reviews"].fillna(0)                # blank => no reviews
    if "category" in df.columns:
        df["category"] = df["category"].fillna("Unknown")
    if "description" in df.columns:
        df["description"] = df["description"].fillna("")
    # rating: kept as NaN. Downstream EDA/model can decide whether to impute or drop.
    return df


def normalize_ratings(df: pd.DataFrame) -> pd.DataFrame:
    """Add rating_norm in [0, 1]. NaN ratings stay NaN."""
    df = df.copy()
    if "rating" in df.columns:
        rating = df["rating"].astype("Float64")
        # Source scale is 1-5; clip just in case a future source reports 0 or 6.
        rating = rating.clip(lower=1, upper=5)
        df["rating_norm"] = (rating - 1) / 4
    return df


def clean_discount(df: pd.DataFrame) -> pd.DataFrame:
    """If a 'discount' column exists, normalize it to a 0-1 fraction.

    Books.toscrape doesn't have one — this is a no-op there. The function lets
    the same script work on a real e-commerce dataset (e.g. Amazon) without edits.
    Accepts either '20%' / '20' (percent) or '0.20' (fraction).
    """
    if "discount" not in df.columns:
        return df
    df = df.copy()
    raw = df["discount"].astype("string").str.strip()
    has_percent = raw.str.endswith("%", na=False).fillna(False).to_numpy(dtype=bool)
    numeric = pd.to_numeric(raw.str.replace("%", "", regex=False), errors="coerce")
    # Anything formatted as a percent (or > 1 even without sign) is divided.
    over_one = (numeric > 1).fillna(False).to_numpy(dtype=bool)
    arr = numeric.to_numpy(dtype=float)            # NaN preserved
    df["discount"] = np.where(has_percent | over_one, arr / 100, arr)
    df["discount"] = df["discount"].clip(lower=0, upper=1)
    logger.info("Normalized 'discount' column to [0, 1] fraction")
    return df


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = coerce_types(df)
    df = drop_invalid(df)
    df = deduplicate(df)
    df = fill_missing(df)
    df = normalize_ratings(df)
    df = clean_discount(df)
    return df.reset_index(drop=True)


def summarize(df_in: pd.DataFrame, df_out: pd.DataFrame) -> None:
    logger.info("--- Summary ---")
    logger.info("Input rows:  %d", len(df_in))
    logger.info("Output rows: %d", len(df_out))
    logger.info("Columns:     %s", list(df_out.columns))
    if "price" in df_out.columns and len(df_out):
        logger.info("Price:    min=%.2f  median=%.2f  max=%.2f",
                    df_out["price"].min(), df_out["price"].median(), df_out["price"].max())
    if "rating" in df_out.columns:
        logger.info("Rating dist: %s",
                    dict(df_out["rating"].value_counts().sort_index()))
    nulls = df_out.isna().sum()
    nonzero = nulls[nulls > 0]
    if len(nonzero):
        logger.info("Remaining NaNs: %s", nonzero.to_dict())
    else:
        logger.info("No remaining NaNs in output.")


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Clean raw product CSV.")
    parser.add_argument("--in", dest="in_path", type=Path,
                        default=Path("data/raw_products.csv"))
    parser.add_argument("--out", dest="out_path", type=Path,
                        default=Path("data/clean_products.csv"))
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    raw = load_raw(args.in_path)
    cleaned = clean(raw)
    args.out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(args.out_path, index=False)
    summarize(raw, cleaned)
    logger.info("Wrote %s", args.out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
