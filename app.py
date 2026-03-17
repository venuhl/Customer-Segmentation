import streamlit as st
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ================= LOAD FILES =================

model          = pickle.load(open('kmeans_model.pkl',  'rb'))
scaler         = pickle.load(open('scaler.pkl',        'rb'))
features       = pickle.load(open('features.pkl',      'rb'))
cluster_labels = pickle.load(open('cluster_labels.pkl','rb'))

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")

# ================= PRESET DEFAULTS =================

PRESETS = {
    "Custom": {
        "Income": 30000, "Recency": 30, "NumDealsPurchases": 2,
        "NumWebPurchases": 5,  "NumCatalogPurchases": 3, "NumStorePurchases": 6,
        "NumWebVisitsMonth": 8, "Age": 35, "childCount": 1,
        "Total_Accepted_Campaigns": 1, "Total_Purchases": 15, "Total_Spent": 300
    },
    "High Value": {
        "Income": 80000, "Recency": 5,  "NumDealsPurchases": 2,
        "NumWebPurchases": 10, "NumCatalogPurchases": 8, "NumStorePurchases": 12,
        "NumWebVisitsMonth": 4, "Age": 40, "childCount": 0,
        "Total_Accepted_Campaigns": 4, "Total_Purchases": 30, "Total_Spent": 1500
    },
    "Regular": {
        "Income": 45000, "Recency": 25, "NumDealsPurchases": 3,
        "NumWebPurchases": 5,  "NumCatalogPurchases": 3, "NumStorePurchases": 6,
        "NumWebVisitsMonth": 6, "Age": 38, "childCount": 1,
        "Total_Accepted_Campaigns": 1, "Total_Purchases": 14, "Total_Spent": 400
    },
    "Low Engagement": {
        "Income": 15000, "Recency": 70, "NumDealsPurchases": 1,
        "NumWebPurchases": 1,  "NumCatalogPurchases": 0, "NumStorePurchases": 2,
        "NumWebVisitsMonth": 2, "Age": 45, "childCount": 2,
        "Total_Accepted_Campaigns": 0, "Total_Purchases": 4,  "Total_Spent": 50
    },
}

CLUSTER_STYLE = {
    "Premium":        ("🏆", "success", "High-value customer with strong purchasing power and high spending."),
    "Regular":        ("🛒", "info",    "Moderate buyer with balanced spending across channels."),
    "Low Engagement": ("📉", "warning", "Low engagement customer with limited activity and spending."),
}

RECOMMENDATIONS = {
    "Premium":        "⭐ Offer premium products, exclusive loyalty rewards, and early access to new launches.",
    "Regular":        "🛒 Offer targeted discounts, combo deals, and seasonal promotions.",
    "Low Engagement": "📣 Run re-engagement campaigns, send reminder emails, and offer introductory incentives.",
}

# ================= HEADER =================

st.title("Customer Segmentation Dashboard")
st.markdown("### Predict customer cluster and analyze behavior")

# ================= SIDEBAR =================

st.sidebar.header("Customer Input")
use_slider = st.sidebar.checkbox("Use sliders instead of manual input")
preset     = st.sidebar.selectbox("Quick Customer Type", list(PRESETS.keys()))
st.sidebar.caption("Tip: Select a preset or enter custom values below")

# ================= SESSION STATE =================

if "last_preset" not in st.session_state:
    st.session_state["last_preset"] = preset

if st.session_state["last_preset"] != preset:
    for key, val in PRESETS[preset].items():
        st.session_state[key] = val
    st.session_state["last_preset"] = preset

for key, val in PRESETS["Custom"].items():
    if key not in st.session_state:
        st.session_state[key] = val

# ================= INPUT HELPER =================

def get_input(label, key, min_val, max_val, step=1):
    default = int(st.session_state[key])
    if use_slider:
        return st.sidebar.slider(label, min_val, max_val, default, step=step, key=f"w_{key}")
    else:
        return st.sidebar.number_input(label, min_val, max_val, default, step=step, key=f"w_{key}")

# ================= INPUTS =================

st.sidebar.markdown("---")
Income                   = get_input("Income ($)",           "Income",                    0,      150000, step=1000)
Total_Spent              = get_input("Total Amount Spent ($)","Total_Spent",               0,      5000,   step=50)
Total_Purchases          = get_input("Total Purchases",      "Total_Purchases",            0,      50)
Recency                  = get_input("Recency (days)",        "Recency",                   0,      100)
NumWebPurchases          = get_input("Web Purchases",         "NumWebPurchases",            0,      20)
NumCatalogPurchases      = get_input("Catalog Purchases",     "NumCatalogPurchases",        0,      20)
NumStorePurchases        = get_input("Store Purchases",       "NumStorePurchases",          0,      20)
NumDealsPurchases        = get_input("Deals Purchases",       "NumDealsPurchases",          0,      20)
NumWebVisitsMonth        = get_input("Website Visits/Month",  "NumWebVisitsMonth",          0,      20)
Age                      = get_input("Age",                   "Age",                        18,     80)
childCount               = get_input("Number of Children",    "childCount",                 0,      5)
Total_Accepted_Campaigns = get_input("Accepted Campaigns",    "Total_Accepted_Campaigns",   0,      6)

# ================= BUILD INPUT DF =================

input_data = pd.DataFrame([{
    'Income':                   Income,
    'Recency':                  Recency,
    'NumDealsPurchases':        NumDealsPurchases,
    'NumWebPurchases':          NumWebPurchases,
    'NumCatalogPurchases':      NumCatalogPurchases,
    'NumStorePurchases':        NumStorePurchases,
    'NumWebVisitsMonth':        NumWebVisitsMonth,
    'Age':                      Age,
    'childCount':               childCount,
    'Total_Accepted_Campaigns': Total_Accepted_Campaigns,
    'Total_Purchases':          Total_Purchases,
    'Total_Spent':              Total_Spent,
}])

input_data = input_data.reindex(columns=features, fill_value=0)

# ================= PREDICT =================

scaled       = scaler.transform(input_data)
cluster_num  = model.predict(scaled)[0]
cluster_name = cluster_labels[cluster_num]
icon, style, persona = CLUSTER_STYLE[cluster_name]

# ================= PREDICTED SEGMENT =================

st.markdown("## Predicted Customer Segment")
col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    if style == "success":
        st.success(f"{icon} Cluster {cluster_num} → **{cluster_name}**")
    elif style == "info":
        st.info(f"{icon} Cluster {cluster_num} → **{cluster_name}**")
    else:
        st.warning(f"{icon} Cluster {cluster_num} → **{cluster_name}**")

# ================= PERSONA =================

st.markdown("## Customer Persona")
st.write(persona)

col_a, col_b, col_c = st.columns(3)
col_a.metric("Income",          f"${Income:,}")
col_b.metric("Total Spent",     f"${Total_Spent:,}")
col_c.metric("Total Purchases", Total_Purchases)

# ================= CHARTS =================

colA, colB = st.columns(2)

with colA:
    st.subheader("Purchase Channels")
    fig, ax = plt.subplots(figsize=(5, 3))
    bars = ax.bar(
        ["Web", "Catalog", "Store", "Deals"],
        [NumWebPurchases, NumCatalogPurchases, NumStorePurchases, NumDealsPurchases],
        color=["#4C72B0", "#55A868", "#C44E52", "#E8A838"]
    )
    ax.bar_label(bars)
    ax.set_ylabel("Purchases")
    ax.set_ylim(0, max(NumWebPurchases, NumCatalogPurchases, NumStorePurchases, NumDealsPurchases) + 3)
    st.pyplot(fig)

with colB:
    st.subheader("Customer Profile")

    if Income > 60000:
        st.success("💰 High Income")
    elif Income > 30000:
        st.info("💵 Moderate Income")
    else:
        st.warning("💸 Low Income")

    if Total_Spent > 1000:
        st.success("🛍️ High Spender")
    elif Total_Spent > 300:
        st.info("🛍️ Moderate Spender")
    else:
        st.warning("🛍️ Low Spender")

    if childCount > 0:
        st.write("👨‍👩‍👧 Family-oriented customer")
    else:
        st.write("🧍 Independent customer")

    if NumWebVisitsMonth > 10:
        st.write("🌐 Highly active online")
    elif NumWebVisitsMonth > 5:
        st.write("🌐 Moderately active online")
    else:
        st.write("🌐 Low online activity")

# ================= BEHAVIOR SUMMARY =================

st.markdown("## Behavior Summary")

behavior = pd.DataFrame({
    "Feature": ["Income ($)", "Total Spent ($)", "Total Purchases", "Web Visits"],
    "Value":   [Income,        Total_Spent,        Total_Purchases,   NumWebVisitsMonth]
})
st.bar_chart(behavior.set_index("Feature"))

# ================= RECOMMENDATION =================

st.markdown("## Business Recommendation")

rec = RECOMMENDATIONS[cluster_name]
if style == "success":
    st.success(rec)
elif style == "info":
    st.info(rec)
else:
    st.warning(rec)

# ================= RAW DATA =================

with st.expander("View Input Data"):
    st.dataframe(input_data)