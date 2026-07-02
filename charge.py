import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(layout="wide")

st.title("📊 Payment Density Comparison Dashboard")

# =====================================================
# File Upload
# =====================================================

uploaded_file = st.file_uploader(
    "Upload your dataset (CSV or Excel)",
    type=["csv", "xlsx"]
)

if uploaded_file is None:
    st.info("Please upload a file to proceed.")
    st.stop()

# =====================================================
# Load Data
# =====================================================

@st.cache_data
def load_data(file):
    if file.name.endswith(".csv"):
        return pd.read_csv(file)
    else:
        return pd.read_excel(file, engine="openpyxl")

df = load_data(uploaded_file)

# =====================================================
# Validate Columns
# =====================================================

required_cols = [
    "branche",
    "CC526", "CC626",
    "Atyp526", "Atyp626",
    "CAT526", "CAT626"
]

missing_cols = [col for col in required_cols if col not in df.columns]

if missing_cols:
    st.error(f"Missing required columns: {missing_cols}")
    st.stop()

# =====================================================
# Data Preparation
# =====================================================

df["CC526"] = df["CC526"].fillna(0)
df["CC626"] = df["CC626"].fillna(0)

df_long = pd.DataFrame({
    "branche": np.concatenate([df["branche"], df["branche"]]),
    "month": ["2026-05"] * len(df) + ["2026-06"] * len(df),
    "payment": np.concatenate([df["CC526"], df["CC626"]]),
    "atyp": np.concatenate([df["Atyp526"], df["Atyp626"]]),
    "cat": np.concatenate([df["CAT526"], df["CAT626"]])
})

# =====================================================
# Sidebar Filters
# =====================================================

st.sidebar.header("🔎 Filters")

branches = st.sidebar.multiselect(
    "Select Branche",
    options=sorted(df_long["branche"].unique()),
    default=sorted(df_long["branche"].unique())
)

months = st.sidebar.multiselect(
    "Select Months (choose 2)",
    options=["2026-05", "2026-06"],
    default=["2026-05", "2026-06"]
)

include_atyp = st.sidebar.checkbox(
    "Include Atypical Payments",
    value=True
)

include_cat = st.sidebar.checkbox(
    "Include Catastrophic Payments",
    value=True
)

remove_zero = st.sidebar.checkbox(
    "Remove Zero Payments",
    value=False
)

# =====================================================
# Apply Filters
# =====================================================

filtered = df_long.copy()

filtered = filtered[
    filtered["branche"].isin(branches)
]

filtered = filtered[
    filtered["month"].isin(months)
]

if not include_atyp:
    filtered = filtered[
        filtered["atyp"] == 0
    ]

if not include_cat:
    filtered = filtered[
        filtered["cat"] == 0
    ]

if remove_zero:
    filtered = filtered[
        filtered["payment"] > 0
    ]


# =====================================================
# Density Distribution (Log-KDE transformed back)
# =====================================================

from scipy.stats import gaussian_kde

st.subheader("📈 Density Distribution")

fig, ax = plt.subplots(figsize=(12, 6))

for m in months:

    subset = filtered[
        (filtered["month"] == m)
        & (filtered["payment"] >= 0)
    ]["payment"]

    if len(subset) > 10:

        # Log transform
        log_values = np.log1p(subset)

        # KDE on log-scale
        kde = gaussian_kde(log_values)

        # Smooth grid
        log_x = np.linspace(
            log_values.min(),
            np.log1p(150000),
            1000
        )

        density = kde(log_x)

        # Transform back to payment scale
        payment_x = np.expm1(log_x)

        ax.plot(
            payment_x,
            density,
            linewidth=2,
            label=m
        )

        ax.fill_between(
            payment_x,
            density,
            alpha=0.25
        )

ax.set_xlim(0, 50000)
ax.set_xticks(np.arange(0, 50001, 10000))

ax.set_title("Payment Density Distribution")
ax.set_xlabel("Payment Amount")
ax.set_ylabel("Density")
ax.legend()
ax.grid(True, alpha=0.3)

st.pyplot(fig)

# =====================================================
# Log Density Distribution
# =====================================================

st.subheader("📉 Log-scale Density")

fig2, ax2 = plt.subplots(figsize=(12, 6))

for m in months:

    subset = filtered[
        filtered["month"] == m
    ]

    if len(subset) > 1:

        sns.kdeplot(
            np.log1p(subset["payment"]),
            fill=True,
            alpha=0.3,
            linewidth=2,
            bw_adjust=3,
            cut=0,
            label=m,
            ax=ax2
        )

ax2.set_title("Log Payment Density Distribution")
ax2.set_xlabel("log(1 + Payment)")
ax2.set_ylabel("Density")
ax2.legend()
ax2.grid(True, alpha=0.3)

st.pyplot(fig2)


# =====================================================
# Summary Statistics
# =====================================================

st.subheader("📊 Summary Statistics")

summary = filtered.groupby("month")["payment"].describe()

if len(months) == 2:

    month1 = months[0]
    month2 = months[1]

    row1 = summary.loc[month1]
    row2 = summary.loc[month2]

    pct_change = (
        (row2 - row1)
        / row1.replace(0, np.nan)
        * 100
    )

    pct_change = pct_change.apply(
        lambda x: f"{x:.1f}%"
        if pd.notnull(x)
        else "NA"
    )

    pct_change.name = "% Change"

    summary = pd.concat([
        summary,
        pct_change.to_frame().T
    ])

st.dataframe(summary, use_container_width=True)

# =====================================================
# Tail Behaviour
# =====================================================

st.subheader("⚠️ Tail Behaviour")

tail_stats = filtered.groupby(
    "month"
)["payment"].quantile(
    [0.90, 0.95, 0.99]
).unstack()

tail_stats.columns = [
    "90%",
    "95%",
    "99%"
]

if len(months) == 2:

    month1 = months[0]
    month2 = months[1]

    row1 = tail_stats.loc[month1]
    row2 = tail_stats.loc[month2]

    tail_pct = (
        (row2 - row1)
        / row1.replace(0, np.nan)
        * 100
    )

    tail_pct = tail_pct.apply(
        lambda x: f"{x:.1f}%"
        if pd.notnull(x)
        else "NA"
    )

    tail_pct.name = "% Change"

    tail_stats = pd.concat([
        tail_stats,
        tail_pct.to_frame().T
    ])

st.dataframe(tail_stats, use_container_width=True)

# =====================================================
# Distribution Difference
# =====================================================

st.subheader("📉 Distribution Difference")

if len(months) == 2:

    month1 = months[0]
    month2 = months[1]

    d1 = filtered.loc[
        filtered["month"] == month1,
        "payment"
    ]

    d2 = filtered.loc[
        filtered["month"] == month2,
        "payment"
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean Difference",
        f"{d2.mean() - d1.mean():,.2f}"
    )

    col2.metric(
        "Median Difference",
        f"{d2.median() - d1.median():,.2f}"
    )

    col3.metric(
        "99% Quantile Difference",
        f"{d2.quantile(0.99) - d1.quantile(0.99):,.2f}"
    )

    from scipy.stats import ks_2samp

    ks_stat, p_value = ks_2samp(d1, d2)

    st.write(f"**KS Statistic:** {ks_stat:.4f}")
    st.write(f"**KS Test p-value:** {p_value:.4f}")

else:
    st.warning(
        "Please select exactly 2 months to compare distributions."
    )

st.success("✅ Dashboard loaded successfully")