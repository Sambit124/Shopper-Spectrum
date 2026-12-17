"""Shopper Spectrum - Streamlit app
Run:  streamlit run app.py
Needs the files created by the notebook inside ./models :
kmeans_model.pkl, scaler.pkl, cluster_labels.pkl, product_similarity.pkl, product_list.pkl
"""
import difflib
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_DIR = Path(__file__).parent / "models"

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="centered")


@st.cache_resource
def load_models():
    kmeans = joblib.load(MODEL_DIR / "kmeans_model.pkl")
    scaler = joblib.load(MODEL_DIR / "scaler.pkl")
    labels = joblib.load(MODEL_DIR / "cluster_labels.pkl")
    sim = pd.read_pickle(MODEL_DIR / "product_similarity.pkl")
    return kmeans, scaler, labels, sim


try:
    kmeans, scaler, cluster_labels, item_sim = load_models()
except FileNotFoundError as e:
    st.error(f"Model file missing: {e.filename}. Run the notebook first so it creates the `models/` folder.")
    st.stop()

SEGMENT_INFO = {
    "High-Value": ("🌟", "Recent, frequent, big spenders. Reward them with loyalty perks and early access."),
    "Regular": ("🙂", "Steady purchasers. Upsell and cross-sell to grow their basket."),
    "Occasional": ("🕓", "Rare, low-spend buyers. Nudge with discounts and reminders."),
    "At-Risk": ("⚠️", "Haven't purchased in a long time. Run win-back campaigns."),
}


def find_product(query: str):
    """Case-insensitive exact match, then partial match. Returns (matched_name, close_matches)."""
    names = item_sim.index
    q = query.strip().lower()
    exact = names[names.str.lower() == q]
    if len(exact):
        return exact[0], []
    partial = names[names.str.lower().str.contains(q, regex=False)]
    if len(partial):
        return partial[0], list(partial[1:6])
    return None, difflib.get_close_matches(query.upper(), list(names), n=5, cutoff=0.5)


def recommend(product: str, n: int = 5):
    sims = item_sim[product].drop(labels=[product]).sort_values(ascending=False).head(n)
    return sims


def predict_segment(recency, frequency, monetary):
    x = scaler.transform(np.log1p([[recency, frequency, monetary]]))
    return cluster_labels[int(kmeans.predict(x)[0])]


st.title("🛒 Shopper Spectrum")
st.caption("Customer segmentation and product recommendations for e-commerce")

tab1, tab2 = st.tabs(["🎯 Product Recommendations", "👥 Customer Segmentation"])

# ---------------- Module 1: product recommendations ----------------
with tab1:
    st.subheader("Find similar products")
    product_query = st.text_input("Product name", placeholder="e.g. WHITE HANGING HEART T-LIGHT HOLDER")
    if st.button("Get Recommendations", type="primary"):
        if not product_query.strip():
            st.warning("Please enter a product name.")
        else:
            matched, others = find_product(product_query)
            if matched is None:
                st.error("No matching product found.")
                if others:
                    st.info("Did you mean: " + ", ".join(others))
            else:
                if matched.lower() != product_query.strip().lower():
                    st.caption(f"Showing results for: **{matched}**")
                st.markdown(f"#### Customers who bought **{matched}** also like:")
                for i, (name, score) in enumerate(recommend(matched).items(), start=1):
                    with st.container(border=True):
                        st.markdown(f"**{i}. {name}**")
                        st.progress(float(max(0.0, min(1.0, score))), text=f"Similarity {score:.2f}")

# ---------------- Module 2: customer segmentation ----------------
with tab2:
    st.subheader("Predict a customer's segment")
    c1, c2, c3 = st.columns(3)
    recency = c1.number_input("Recency (days since last purchase)", min_value=0, value=30, step=1)
    frequency = c2.number_input("Frequency (number of purchases)", min_value=1, value=5, step=1)
    monetary = c3.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=10.0)

    if st.button("Predict Cluster", type="primary"):
        label = predict_segment(recency, frequency, monetary)
        icon, advice = SEGMENT_INFO.get(label, ("", ""))
        st.success(f"{icon} Predicted segment: **{label}**")
        st.write(advice)
