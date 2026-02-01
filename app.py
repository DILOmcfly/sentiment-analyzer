"""
Hospitality Review Sentiment Analyzer — Streamlit App
=====================================================
Interactive demo for analyzing hospitality reviews.

Author: Diego Farango Lopez
Domain: Hospitality + Data Science
"""

import streamlit as st
import pandas as pd
import numpy as np
from collections import Counter
import re

st.set_page_config(page_title="Hospitality Sentiment Analyzer", page_icon="🏨", layout="wide")

# --- Header ---
st.title("🏨 Hospitality Review Sentiment Analyzer")
st.markdown("*Combining hospitality expertise with data science to understand guest feedback*")
st.divider()

# --- Load Data ---
@st.cache_data
def load_data():
    return pd.read_csv("data/hospitality_reviews.csv")

df = load_data()

# --- Sidebar ---
st.sidebar.header("🔍 Filters")
categories = st.sidebar.multiselect("Category", df["category"].unique(), default=df["category"].unique())
sentiments = st.sidebar.multiselect("Sentiment", df["sentiment"].unique(), default=df["sentiment"].unique())
rating_range = st.sidebar.slider("Rating Range", 1, 5, (1, 5))

filtered = df[
    (df["category"].isin(categories)) &
    (df["sentiment"].isin(sentiments)) &
    (df["rating"].between(*rating_range))
]

# --- KPI Cards ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Total Reviews", len(filtered))
with col2:
    avg_rating = filtered["rating"].mean()
    st.metric("Avg Rating", f"{avg_rating:.1f} ⭐")
with col3:
    pos_pct = (filtered["sentiment"] == "positive").mean() * 100
    st.metric("Positive %", f"{pos_pct:.0f}%")
with col4:
    neg_pct = (filtered["sentiment"] == "negative").mean() * 100
    st.metric("Negative %", f"{neg_pct:.0f}%", delta=f"-{neg_pct:.0f}%", delta_color="inverse")

st.divider()

# --- Charts ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("📊 Sentiment Distribution")
    sent_counts = filtered["sentiment"].value_counts()
    st.bar_chart(sent_counts, color=["#4ade80"])

with col_right:
    st.subheader("⭐ Rating Distribution")
    rating_counts = filtered["rating"].value_counts().sort_index()
    st.bar_chart(rating_counts, color=["#c8a866"])

# --- Sentiment by Category ---
st.subheader("🏨 Sentiment by Category")
cross = pd.crosstab(filtered["category"], filtered["sentiment"], normalize="index") * 100
st.bar_chart(cross)

# --- Sentiment by Season ---
st.subheader("🌡️ Sentiment by Season")
season_order = ["winter", "spring", "summer", "autumn"]
season_sent = pd.crosstab(filtered["season"], filtered["sentiment"], normalize="index") * 100
season_sent = season_sent.reindex(season_order)
st.bar_chart(season_sent)

# --- Business Ranking ---
st.subheader("🏆 Business Ranking by Average Rating")
biz_stats = filtered.groupby("business_name").agg(
    avg_rating=("rating", "mean"),
    total_reviews=("review_id", "count"),
    positive_pct=("sentiment", lambda x: (x == "positive").mean() * 100)
).sort_values("avg_rating", ascending=False).round(1)
st.dataframe(biz_stats, use_container_width=True)

st.divider()

# --- Live Analyzer ---
st.subheader("🔬 Analyze Your Own Review")
user_review = st.text_area("Paste a hospitality review to analyze:", height=100,
    placeholder="e.g., The hotel was beautiful but the service was slow and the food was mediocre...")

if user_review:
    # Simple keyword-based analysis (portfolio demo)
    positive_words = {"excellent", "amazing", "wonderful", "fantastic", "outstanding", "perfect",
                     "beautiful", "stunning", "exceptional", "incredible", "lovely", "great",
                     "best", "recommended", "unforgettable", "impeccable", "delicious", "superb"}
    negative_words = {"terrible", "horrible", "awful", "disgusting", "worst", "rude", "dirty",
                     "overpriced", "disappointing", "cold", "slow", "broken", "stale", "noisy",
                     "misleading", "annoyed", "mediocre", "unacceptable", "insulting"}
    
    words = set(re.findall(r'\w+', user_review.lower()))
    pos_count = len(words & positive_words)
    neg_count = len(words & negative_words)
    
    if pos_count > neg_count:
        st.success(f"✅ **Positive Sentiment** (confidence: {pos_count}/{pos_count+neg_count+1:.0f})")
    elif neg_count > pos_count:
        st.error(f"❌ **Negative Sentiment** (confidence: {neg_count}/{pos_count+neg_count+1:.0f})")
    else:
        st.warning("🟡 **Neutral/Mixed Sentiment**")
    
    st.caption(f"Positive signals: {pos_count} | Negative signals: {neg_count}")

# --- Footer ---
st.divider()
st.markdown("""
<div style='text-align: center; color: #888; font-size: 12px;'>
Built by Diego Farango Lopez | Data Science Portfolio<br>
Domain: Hospitality + NLP | Stack: Python, pandas, scikit-learn, Streamlit<br>
<a href='https://github.com/DILOmcfly'>GitHub</a>
</div>
""", unsafe_allow_html=True)
