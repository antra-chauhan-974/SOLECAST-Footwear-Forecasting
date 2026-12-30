import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

st.set_page_config(page_title="SOLECAST | Footwear Forecasting", page_icon="👟", layout="wide")

st.markdown("""
<style>
.main {background: #f7f9fc;}
[data-testid="stMetric"] {background: white; padding: 14px; border-radius: 12px; border: 1px solid #e8edf3;}
h1 {color:#17324d;}
</style>
""", unsafe_allow_html=True)

st.title("👟 SOLECAST")
st.subheader("Footwear Demand Forecasting using Mamdani Fuzzy Logic")
st.caption("Academic demonstration • Harish Shoes, Kamla Nagar, Agra")

st.info("Upload your Excel workbook. This app uses three inputs — Historical Sales, Seasonal Demand and Customer Preference — and applies a Mamdani-style fuzzy inference system. The uploaded sample contains illustrative values, not verified shop sales.")

uploaded = st.file_uploader("Upload Excel file (.xlsx)", type=["xlsx"])

def tri(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x == b:
        return 1.0
    if x < b:
        return (x-a)/(b-a) if b != a else 1.0
    return (c-x)/(c-b) if c != b else 1.0

def memberships(x, lo=0, hi=100):
    # Shoulder functions ensure full membership at the ends.
    low = max(0.0, min(1.0, (55-x)/35))
    high = max(0.0, min(1.0, (x-45)/35))
    med = tri(x, 20, 50, 80)
    return {"Low": low, "Medium": med, "High": high}

def mamdani_forecast(sales, season, preference):
    labels = ["Low", "Medium", "High"]
    vals = [sales, season, preference]
    mus = [memberships(v) for v in vals]
    output_x = np.linspace(0, 120, 1201)
    aggregated = np.zeros_like(output_x)
    out_sets = {
        "Low": np.array([max(0.0, min(1.0, (45-x)/35)) for x in output_x]),
        "Medium": np.array([tri(x, 25, 60, 95) for x in output_x]),
        "High": np.array([max(0.0, min(1.0, (x-75)/35)) for x in output_x])
    }
    # 27-rule base: consequent is the rounded average of the three input levels.
    for i, a in enumerate(labels):
        for j, b in enumerate(labels):
            for k, c in enumerate(labels):
                strength = min(mus[0][a], mus[1][b], mus[2][c])
                level = int(round((i+j+k)/3))
                consequent = labels[level]
                clipped = np.minimum(strength, out_sets[consequent])
                aggregated = np.maximum(aggregated, clipped)
    if aggregated.max() == 0:
        return 0.0, "Low"
    crisp = float(np.sum(output_x * aggregated) / np.sum(aggregated))
    category = "Low" if crisp < 40 else ("Medium" if crisp < 80 else "High")
    return crisp, category

if uploaded is None:
    st.markdown("### Quick start")
    st.write("1. Upload `Harish_Shoes_Data.xlsx` using the box above.")
    st.write("2. Make sure the sheet contains: `Month`, `Season`, `Product`, `Historical_Sales`, `Seasonal_Demand`, `Customer_Preference`.")
    st.write("3. The dashboard will calculate monthly fuzzy demand estimates.")
    st.stop()

try:
    df = pd.read_excel(uploaded)
except Exception as e:
    st.error(f"Could not read this Excel file: {e}")
    st.stop()

required = ["Month", "Historical_Sales", "Seasonal_Demand", "Customer_Preference"]
missing = [c for c in required if c not in df.columns]
if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.write("Columns found:", list(df.columns))
    st.stop()

for col in ["Historical_Sales", "Seasonal_Demand", "Customer_Preference"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.dropna(subset=["Historical_Sales", "Seasonal_Demand", "Customer_Preference"]).copy()
if df.empty:
    st.error("No usable numeric rows found in the three input columns.")
    st.stop()

df["Forecast_Demand_Pairs"], df["Demand_Level"] = zip(*df.apply(
    lambda r: mamdani_forecast(r["Historical_Sales"], r["Seasonal_Demand"], r["Customer_Preference"]), axis=1
))
df["Forecast_Demand_Pairs"] = df["Forecast_Demand_Pairs"].round(1)

st.success(f"Loaded {len(df)} usable rows from your workbook.")
c1, c2, c3 = st.columns(3)
c1.metric("Rows analysed", len(df))
c2.metric("Average forecast", f'{df["Forecast_Demand_Pairs"].mean():.1f} pairs')
c3.metric("High-demand rows", int((df["Demand_Level"] == "High").sum()))

st.markdown("### Monthly forecast")
plot_df = df.copy()
if "Month" in plot_df.columns:
    fig = px.bar(plot_df, x="Month", y="Forecast_Demand_Pairs", color="Demand_Level",
                 title="Mamdani fuzzy demand estimate by month", text_auto=".1f")
    st.plotly_chart(fig, use_container_width=True)

st.markdown("### Forecast table")
show_cols = [c for c in ["Month", "Season", "Product", "Historical_Sales", "Seasonal_Demand",
                         "Customer_Preference", "Forecast_Demand_Pairs", "Demand_Level"] if c in df.columns]
st.dataframe(df[show_cols], use_container_width=True, hide_index=True)

st.markdown("### Stock planning")
st.write("Enter the stock currently available for one selected row. The app calculates a simple suggested replenishment amount.")
row_idx = st.selectbox("Choose a month / row", options=list(df.index),
                       format_func=lambda i: str(df.loc[i, "Month"]) + (f" — {df.loc[i, 'Product']}" if "Product" in df.columns else ""))
selected = df.loc[row_idx]
stock = st.number_input("Current stock (pairs)", min_value=0, value=0, step=1)
forecast = int(round(float(selected["Forecast_Demand_Pairs"])))
replenish = max(0, forecast - int(stock))
s1, s2 = st.columns(2)
s1.metric("Forecast demand", f"{forecast} pairs")
s2.metric("Suggested replenishment", f"{replenish} pairs")
st.caption("Stock suggestion = max(0, forecast demand − current stock). It is a planning estimate, not an automatic purchase order.")

csv = df[show_cols].to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download forecast results (CSV)", data=csv, file_name="SOLECAST_Forecast_Results.csv", mime="text/csv")

with st.expander("How the Mamdani model works"):
    st.write("""
    **1. Fuzzification:** Each input is converted into Low, Medium and High membership values.

    **2. Rule base:** 27 IF–THEN rules combine the three input levels. The consequent level is determined by the average of the input levels.

    **3. Inference and aggregation:** Minimum is used for rule conjunction and maximum for aggregation.

    **4. Defuzzification:** The centroid method converts the aggregated fuzzy output into a crisp demand estimate.

    This is a transparent rule-based academic model. Its membership ranges and rule base should be calibrated using verified historical shop data before business use.
    """)
