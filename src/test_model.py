"""End-to-end test: synthesize Olist tables, run the full pipeline.

The synthesizer mimics the Olist schema and injects *real* signal between
features and review_score, so the trained model should beat the majority-class
baseline. If it doesn't, something's wrong with the pipeline.
"""

from pathlib import Path
import numpy as np
import pandas as pd

from model import run_pipeline, OLIST_FILES


def synthesize_olist(out_dir: Path, n_orders: int = 3000, seed: int = 7) -> None:
    """Write Olist-shaped CSVs into out_dir."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    # IDs ----------------------------------------------------------------
    n_products = max(200, n_orders // 10)
    n_sellers = max(50, n_orders // 50)
    n_customers = n_orders                                     # 1 cust per order

    order_ids    = [f"o{i:08d}" for i in range(n_orders)]
    product_ids  = [f"p{i:08d}" for i in range(n_products)]
    seller_ids   = [f"s{i:08d}" for i in range(n_sellers)]
    customer_ids = [f"c{i:08d}" for i in range(n_customers)]

    # Categories and states (realistic-ish cardinality) ------------------
    categories = ["electronics", "books", "home_appliance", "fashion", "toys",
                  "garden", "auto", "beauty", "sports", "food"]
    cat_pt2en = pd.DataFrame({
        "product_category_name": [f"{c}_pt" for c in categories],
        "product_category_name_english": categories,
    })
    states = ["SP", "RJ", "MG", "RS", "PR", "BA", "SC", "GO", "DF", "ES"]

    # --- products table -------------------------------------------------
    products = pd.DataFrame({
        "product_id": product_ids,
        "product_category_name": rng.choice(cat_pt2en["product_category_name"], n_products),
        "product_weight_g": rng.lognormal(6, 1, n_products).astype(int),
        "product_length_cm": rng.uniform(10, 80, n_products).round(0),
        "product_height_cm": rng.uniform(5, 50, n_products).round(0),
        "product_width_cm":  rng.uniform(10, 60, n_products).round(0),
        "product_photos_qty": rng.integers(1, 8, n_products),
        "product_description_length": rng.integers(50, 2000, n_products),
        "product_name_lenght": rng.integers(10, 80, n_products),
    })
    # Inject missing values in some products (real Olist has these).
    miss_idx = rng.choice(n_products, size=n_products // 30, replace=False)
    products.loc[miss_idx, ["product_weight_g", "product_length_cm"]] = np.nan

    # --- sellers and customers -----------------------------------------
    sellers = pd.DataFrame({
        "seller_id": seller_ids,
        "seller_zip_code_prefix": rng.integers(1000, 99999, n_sellers),
        "seller_city": [f"city{i}" for i in range(n_sellers)],
        "seller_state": rng.choice(states, n_sellers),
    })
    customers = pd.DataFrame({
        "customer_id": customer_ids,
        "customer_unique_id": [f"u{i:08d}" for i in range(n_customers)],
        "customer_zip_code_prefix": rng.integers(1000, 99999, n_customers),
        "customer_city": [f"city{i}" for i in range(n_customers)],
        "customer_state": rng.choice(states, n_customers),
    })

    # --- order_items ---------------------------------------------------
    item_product_idx = rng.integers(0, n_products, n_orders)
    item_seller_idx = rng.integers(0, n_sellers, n_orders)

    base_price = rng.lognormal(4.5, 0.8, n_orders).clip(5, 2000)
    freight_value = (base_price * rng.uniform(0.05, 0.3, n_orders)).round(2)
    items = pd.DataFrame({
        "order_id": order_ids,
        "order_item_id": 1,
        "product_id": [product_ids[i] for i in item_product_idx],
        "seller_id": [seller_ids[i] for i in item_seller_idx],
        "shipping_limit_date": "2018-01-01 00:00:00",
        "price": base_price.round(2),
        "freight_value": freight_value,
    })

    # --- orders ---------------------------------------------------------
    purchase_dt = pd.to_datetime("2018-01-01") + pd.to_timedelta(
        rng.integers(0, 365, n_orders), unit="D"
    )
    estimated_delivery = purchase_dt + pd.to_timedelta(
        rng.integers(7, 25, n_orders), unit="D"
    )
    # Real delivery distribution: most close to estimate, some very late.
    delivery_offset = rng.normal(-2, 4, n_orders)              # mean: 2 days early
    delivery_offset += rng.exponential(3, n_orders) * (rng.random(n_orders) < 0.15)
    actual_delivery = estimated_delivery + pd.to_timedelta(
        delivery_offset.astype(int), unit="D"
    )
    orders = pd.DataFrame({
        "order_id": order_ids,
        "customer_id": customer_ids,
        "order_status": "delivered",
        "order_purchase_timestamp": purchase_dt,
        "order_approved_at": purchase_dt,
        "order_delivered_carrier_date": purchase_dt + pd.Timedelta(days=2),
        "order_delivered_customer_date": actual_delivery,
        "order_estimated_delivery_date": estimated_delivery,
    })

    # --- reviews: inject REAL signal -----------------------------------
    # Probability of positive review depends on:
    #   - delivery lateness (strongly negative)
    #   - freight ratio (negative — high shipping cost annoys customers)
    #   - photos_qty (positive — well-listed products satisfy)
    p_lookup = products.set_index("product_id")
    photos = items["product_id"].map(p_lookup["product_photos_qty"]).fillna(2).to_numpy()

    lateness = (actual_delivery - estimated_delivery).total_seconds() / 86400
    freight_ratio = (freight_value / base_price).clip(0, 2)

    logit = (
        2.0                                         # baseline favoring positive
        - 0.4 * np.maximum(0, lateness)             # late => penalty
        - 1.5 * (freight_ratio - 0.15)              # high freight ratio => penalty
        + 0.1 * (photos - 3)                        # more photos => slight bonus
        + rng.normal(0, 0.5, n_orders)              # noise
    )
    p_pos = 1 / (1 + np.exp(-logit))
    is_pos = rng.random(n_orders) < p_pos
    review_score = np.where(is_pos,
                            rng.choice([4, 5], n_orders),
                            rng.choice([1, 2, 3], n_orders))

    reviews = pd.DataFrame({
        "review_id": [f"r{i:08d}" for i in range(n_orders)],
        "order_id": order_ids,
        "review_score": review_score,
        "review_comment_title": "",
        "review_comment_message": "",
        "review_creation_date": purchase_dt,
        "review_answer_timestamp": purchase_dt,
    })

    # --- write everything ----------------------------------------------
    products.to_csv(out_dir / OLIST_FILES["products"], index=False)
    sellers.to_csv(out_dir / OLIST_FILES["sellers"], index=False)
    customers.to_csv(out_dir / OLIST_FILES["customers"], index=False)
    items.to_csv(out_dir / OLIST_FILES["items"], index=False)
    orders.to_csv(out_dir / OLIST_FILES["orders"], index=False)
    reviews.to_csv(out_dir / OLIST_FILES["reviews"], index=False)
    cat_pt2en.to_csv(out_dir / OLIST_FILES["category"], index=False)

    print(f"Synthesized {n_orders} orders across {n_products} products, "
          f"{n_sellers} sellers. Positive-review rate: {is_pos.mean():.3f}")


if __name__ == "__main__":
    data_dir = Path("/tmp/olist_synth")
    figs_dir = Path("/tmp/olist_figs")
    synthesize_olist(data_dir, n_orders=5000)

    print("\n=== Regime: order_time ===")
    out_ot = run_pipeline(data_dir, regime="order_time", figures_dir=figs_dir)

    print("\n=== Regime: post_delivery ===")
    out_pd = run_pipeline(data_dir, regime="post_delivery", figures_dir=figs_dir)

    print("\n=== Comparison ===")
    print(f"Majority-class baseline: {out_ot['baseline_acc']:.3f}")
    print(f"Best order_time:    {out_ot['best'].name}  f1={out_ot['best'].f1:.3f}  auc={out_ot['best'].roc_auc:.3f}")
    print(f"Best post_delivery: {out_pd['best'].name}  f1={out_pd['best'].f1:.3f}  auc={out_pd['best'].roc_auc:.3f}")

    # Best post-delivery model should clearly beat best order-time model,
    # because we injected lateness as a strong driver of review score.
    assert out_pd['best'].roc_auc > out_ot['best'].roc_auc, \
        "post-delivery should outperform order-time"
    # Order-time should beat majority baseline.
    assert out_ot['best'].roc_auc > 0.55, \
        "order-time AUC should be meaningfully > 0.5"
    print("\nAll assertions passed.")
