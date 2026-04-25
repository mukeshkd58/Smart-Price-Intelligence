"""Streamlit dashboard for the Smart Price Intelligence project.

Three tabs:
  1. Overview — KPIs + price distribution + category breakdown (any CSV)
  2. Top Products — filterable, sortable table
  3. Predictor — load the trained Olist model bundle and score new orders

Usage:
    streamlit run app/streamlit_app.py
    # or with a default data path:
    DASHBOARD_DATA=data/olist_features.csv streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

# Make src/ importable so we can call predict_single without copying logic.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    from model import predict_single                   # type: ignore
except ImportError:
    predict_single = None                              # graceful degradation

# ----------------------------------------------------------------------------
# Page config + theme
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Smart Price Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

PLOTLY_TEMPLATE = "plotly_white"
COLORWAY = px.colors.sequential.Viridis


# ----------------------------------------------------------------------------
# Data + model loaders (cached)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_csv(path_or_buf) -> pd.DataFrame:
    return pd.read_csv(path_or_buf)


@st.cache_resource(show_spinner=False)
def load_model_bundle(path: str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    return joblib.load(p)


def detect_columns(df: pd.DataFrame) -> dict:
    """Detect which columns are present so the UI can adapt to any schema."""
    cols = set(df.columns)
    return {
        "price":    "price" if "price" in cols else None,
        "rating":   "rating" if "rating" in cols else (
                    "review_score" if "review_score" in cols else None),
        "category": "category" if "category" in cols else (
                    "product_category_name" if "product_category_name" in cols else None),
        "title":    "title" if "title" in cols else (
                    "product_id" if "product_id" in cols else None),
    }


# ----------------------------------------------------------------------------
# Sidebar: data + filters
# ----------------------------------------------------------------------------
st.sidebar.title("📊 Price Intelligence")
st.sidebar.caption("Smart e-commerce dashboard")

with st.sidebar:
    st.header("Data")
    # Prefer real data, fall back to bundled sample so cloud deploys "just work".
    candidates = [
        os.environ.get("DASHBOARD_DATA"),
        "data/clean_products.csv",
        "data/sample/sample_products.csv",
    ]
    default_path = next((p for p in candidates if p and Path(p).exists()), "")
    source = st.radio("Source", ["From path", "Upload CSV"],
                      horizontal=True, index=0)

    df: pd.DataFrame | None = None
    if source == "Upload CSV":
        up = st.file_uploader("Upload a CSV", type=["csv"])
        if up is not None:
            df = load_csv(up)
    else:
        path = st.text_input("CSV path",
                             value=default_path or "data/clean_products.csv")
        if path and Path(path).exists():
            df = load_csv(path)
        elif path:
            st.warning(f"File not found: {path}")

    st.divider()

    # Model bundle (for predictor tab)
    st.header("Model")
    # Prefer full model, fall back to lite version that's safe to commit.
    model_candidates = [
        "artifacts/olist_model.joblib",
        "artifacts/olist_model_lite.joblib",
    ]
    default_model = next((p for p in model_candidates if Path(p).exists()),
                         "artifacts/olist_model_lite.joblib")
    model_path = st.text_input("Model bundle path", value=default_model)
    bundle = load_model_bundle(model_path) if model_path else None
    if bundle is not None:
        m = bundle["metrics"]
        st.success(f"Loaded {m['model']} ({bundle['regime']})")
        st.caption(f"AUC {m['roc_auc']:.3f}  •  F1 {m['f1']:.3f}  •  "
                   f"trained on {m['n_train']:,}")
    else:
        st.info("No model loaded. Predictor tab will be disabled.")


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("Smart Price Intelligence")
st.caption("Explore product data and predict customer satisfaction.")

if df is None:
    st.info("👈 Choose a CSV in the sidebar to get started.")
    st.markdown(
        """
        **Expected schemas** (auto-detected):
        - **Books** (`clean_products.csv`): `title`, `price`, `rating`, `category`, ...
        - **Olist** (`olist_features.csv` after running `model.py` data load):
          `price`, `freight_value`, `product_category_name`, `review_score`, ...
        """
    )
    st.stop()

cols_map = detect_columns(df)
PRICE = cols_map["price"]
RATING = cols_map["rating"]
CATEGORY = cols_map["category"]
TITLE = cols_map["title"]


# ----------------------------------------------------------------------------
# Sidebar filters (depend on the loaded data)
# ----------------------------------------------------------------------------
with st.sidebar:
    st.divider()
    st.header("Filters")
    if CATEGORY is not None:
        cats = sorted(df[CATEGORY].dropna().unique())
        selected_cats = st.multiselect(
            "Categories", cats,
            default=[],
            help="Empty = all categories",
        )
    else:
        selected_cats = []
        st.caption("(no category column)")

    if PRICE is not None:
        pmin, pmax = float(df[PRICE].min()), float(df[PRICE].max())
        price_range = st.slider("Price range",
                                pmin, pmax, (pmin, pmax))
    else:
        price_range = None

# Apply filters
filtered = df.copy()
if selected_cats:
    filtered = filtered[filtered[CATEGORY].isin(selected_cats)]
if price_range is not None:
    filtered = filtered[(filtered[PRICE] >= price_range[0]) &
                        (filtered[PRICE] <= price_range[1])]


# ----------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------
tab_overview, tab_products, tab_predict = st.tabs([
    "📈 Overview", "🏷️ Top Products", "🔮 Predictor",
])


# --- Overview --------------------------------------------------------------
with tab_overview:
    st.subheader("Summary")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Products", f"{len(filtered):,}")
    if PRICE is not None and len(filtered):
        c2.metric("Median price", f"{filtered[PRICE].median():.2f}")
        c3.metric("Mean price", f"{filtered[PRICE].mean():.2f}")
    if RATING is not None and len(filtered):
        c4.metric("Avg rating", f"{filtered[RATING].mean():.2f}")

    st.divider()

    left, right = st.columns([3, 2])

    with left:
        st.subheader("Price distribution")
        if PRICE is not None and len(filtered):
            fig = px.histogram(filtered, x=PRICE, nbins=40,
                               template=PLOTLY_TEMPLATE,
                               color_discrete_sequence=[COLORWAY[3]])
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0),
                              height=380, bargap=0.05)
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No price column detected.")

    with right:
        st.subheader("Top categories")
        if CATEGORY is not None and len(filtered):
            top = (filtered[CATEGORY].value_counts().head(10).reset_index())
            top.columns = [CATEGORY, "count"]
            fig = px.bar(top, x="count", y=CATEGORY, orientation="h",
                         template=PLOTLY_TEMPLATE,
                         color="count", color_continuous_scale="Viridis")
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0),
                              height=380, yaxis={"categoryorder": "total ascending"},
                              coloraxis_showscale=False)
            st.plotly_chart(fig, width='stretch')
        else:
            st.info("No category column detected.")

    if PRICE is not None and CATEGORY is not None and len(filtered) > 5:
        st.subheader("Price by category")
        # Limit to top 12 categories to keep the chart readable.
        top_cats = filtered[CATEGORY].value_counts().head(12).index
        sub = filtered[filtered[CATEGORY].isin(top_cats)]
        fig = px.box(sub, x=CATEGORY, y=PRICE, template=PLOTLY_TEMPLATE,
                     color=CATEGORY,
                     color_discrete_sequence=COLORWAY)
        fig.update_layout(margin=dict(l=0, r=0, t=10, b=0),
                          height=400, showlegend=False,
                          xaxis_tickangle=-30)
        st.plotly_chart(fig, width='stretch')


# --- Top Products ----------------------------------------------------------
with tab_products:
    st.subheader("Filtered products")
    n_show = st.slider("Rows to display", 10, 500, 50)
    sort_options = [c for c in [PRICE, RATING, "num_reviews",
                                "bayesian_rating", "review_score"]
                    if c is not None and c in filtered.columns]
    if sort_options:
        sort_by = st.selectbox("Sort by", sort_options,
                               index=len(sort_options) - 1)
        ascending = st.checkbox("Ascending", value=False)
        view = filtered.sort_values(sort_by, ascending=ascending).head(n_show)
    else:
        view = filtered.head(n_show)

    # Hide noisy columns by default
    hide = ["upc", "url", "description"]
    display_cols = [c for c in view.columns if c not in hide]
    st.dataframe(view[display_cols], width='stretch', hide_index=True)

    # Quick download
    st.download_button("Download filtered CSV",
                       view.to_csv(index=False).encode("utf-8"),
                       file_name="filtered_products.csv")


# --- Predictor -------------------------------------------------------------
with tab_predict:
    st.subheader("Customer-satisfaction predictor")
    st.caption("Score a hypothetical Olist order before it ships.")

    if bundle is None or predict_single is None:
        st.warning(
            "No model bundle loaded. Train and save a model first:\n\n"
            "```\npython src/model.py --data-dir data/olist --regime order_time "
            "--save artifacts/olist_model.joblib\n```"
        )
    else:
        m = bundle["metrics"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model", m["model"])
        c2.metric("Accuracy", f"{m['accuracy']:.3f}",
                  delta=f"{m['accuracy'] - m['baseline_acc']:+.3f} vs baseline")
        c3.metric("F1", f"{m['f1']:.3f}")
        c4.metric("AUC", f"{m['roc_auc']:.3f}")

        st.divider()
        st.markdown("**Order details**")

        col1, col2, col3 = st.columns(3)
        with col1:
            price = st.number_input("Price (R$)", 1.0, 5000.0, 100.0, step=10.0)
            freight = st.number_input("Freight (R$)", 0.0, 1000.0, 15.0, step=2.5)
            installments = st.number_input("Payment installments", 1, 24, 1)
        with col2:
            weight = st.number_input("Weight (g)", 0, 30000, 800, step=100)
            length = st.number_input("Length (cm)", 0, 150, 30)
            height = st.number_input("Height (cm)", 0, 150, 15)
            width = st.number_input("Width (cm)", 0, 150, 20)
        with col3:
            photos = st.number_input("# Photos", 1, 20, 3)
            desc_len = st.number_input("Description length (chars)",
                                       0, 5000, 500, step=50)
            category = st.selectbox("Product category", bundle["categories"])
            states = bundle.get("states", ["SP", "RJ", "MG"])
            customer_state = st.selectbox("Customer state", states,
                                           index=states.index("SP") if "SP" in states else 0)
            seller_state = st.selectbox("Seller state", states,
                                         index=states.index("SP") if "SP" in states else 0)

        if st.button("Predict satisfaction", type="primary",
                     width='stretch'):
            raw = {
                "price": price, "freight_value": freight,
                "product_weight_g": weight,
                "product_length_cm": length,
                "product_height_cm": height,
                "product_width_cm": width,
                "product_photos_qty": photos,
                "product_description_length": desc_len,
                "product_category_name": category,
                "customer_state": customer_state,
                "seller_state": seller_state,
            }
            pred = predict_single(bundle, raw)
            p = pred["prob_positive"]

            st.markdown("---")
            r1, r2 = st.columns([1, 2])
            with r1:
                if p >= 0.6:
                    st.success(f"### ✅ Likely satisfied\n\n**{p:.1%}** probability")
                elif p >= 0.4:
                    st.warning(f"### ⚠️ Uncertain\n\n**{p:.1%}** probability")
                else:
                    st.error(f"### ❌ At risk\n\n**{p:.1%}** probability")
            with r2:
                # Probability bar
                fig = px.bar(x=[p, 1 - p],
                             y=["P(satisfied)", "P(unsatisfied)"],
                             orientation="h",
                             color=["P(satisfied)", "P(unsatisfied)"],
                             color_discrete_map={
                                 "P(satisfied)": "#2ecc71",
                                 "P(unsatisfied)": "#e74c3c",
                             },
                             template=PLOTLY_TEMPLATE)
                fig.update_layout(margin=dict(l=0, r=0, t=10, b=0),
                                  height=200, showlegend=False,
                                  xaxis_range=[0, 1],
                                  xaxis_title="Probability")
                st.plotly_chart(fig, width='stretch')

            with st.expander("Engineered features used"):
                from model import engineer_features          # type: ignore
                X_one, _, _ = engineer_features(
                    pd.DataFrame([raw]), regime=bundle["regime"])
                display = pd.DataFrame({
                    "feature": X_one.columns,
                    "value": X_one.iloc[0].astype(str).values,
                })
                st.dataframe(display, width='stretch', hide_index=True)
