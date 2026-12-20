# ---- Automated EDA: explore the raw data and write an HTML report ----
import base64
import io
import os
from datetime import datetime
 
import matplotlib
 
matplotlib.use("Agg")  # draw charts to files, no window (needed inside Airflow)
import matplotlib.pyplot as plt
import pandas as pd
 
INPUT = "data/housing.csv"
OUTPUT = "reports/eda_report.html"
TARGET = "median_house_value"
 
 
def chart_to_html(fig):
    """Turn a matplotlib chart into an <img> tag that lives inside the HTML file."""
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    return '<img src="data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode() + '">'
 
 
def find_issues(df):
    """The findings: each one becomes a task for preprocessing or feature engineering."""
    findings = []
    for column, count in df.isna().sum().items():
        if count > 0:
            findings.append(f"{column} has {count} missing values: fill them with the training median (train.py)")
    duplicates = df.duplicated().sum()
    findings.append(f"{duplicates} duplicate rows: remove them if there are any (preprocess.py)")
    for column in df.select_dtypes("object").columns:
        findings.append(f"{column} is text: turn it into 0/1 columns (features.py)")
    capped = (df[TARGET] == df[TARGET].max()).sum()
    findings.append(f"{capped} districts sit at the top price {df[TARGET].max():,.0f}: the data is capped")
    return findings
 
 
def build_report(df):
    # ---- 1. Tables ----
    overview = pd.DataFrame({
        "type": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "unique values": df.nunique(),
    })
    # .T turns the table: one row per column, easier to read
    stats = df.describe().T.round(1)
    by_ocean = df.groupby("ocean_proximity")[TARGET].agg(["count", "mean"]).round(0)
    corr = df.select_dtypes("number").corr()[TARGET].sort_values(ascending=False).round(2)
 
    # ---- 2. Charts ----
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.hist(df[TARGET], bins=50)
    ax.set_xlabel("Median house value ($)")
    ax.set_ylabel("Districts")
    price_chart = chart_to_html(fig)
 
    fig, ax = plt.subplots(figsize=(6, 5))
    points = ax.scatter(df["longitude"], df["latitude"], c=df[TARGET], s=3, cmap="viridis")
    fig.colorbar(points, label="Median house value ($)")
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    map_chart = chart_to_html(fig)
 
    # ---- 3. The HTML page ----
    findings = "".join(f"<li>{f}</li>" for f in find_issues(df))
    return f"""<html><head><meta charset="utf-8"><title>EDA report</title>
<style>body{{font-family:Arial;margin:30px}} table{{border-collapse:collapse}}
td,th{{border:1px solid #ccc;padding:4px 8px;text-align:right}} h2{{color:#1F3864}}</style></head><body>
<h1>EDA report: California housing</h1>
<p>Data: {INPUT} | rows: {df.shape[0]:,} | columns: {df.shape[1]} | made: {datetime.now():%Y-%m-%d %H:%M}</p>
<h2>Findings</h2><ul>{findings}</ul>
<h2>Columns</h2>{overview.to_html()}
<h2>Statistics</h2>{stats.to_html()}
<h2>House prices</h2>{price_chart}
<h2>Price by ocean_proximity</h2>{by_ocean.to_html()}
<h2>Correlation with the price</h2>{corr.to_frame().to_html()}
<h2>Prices on the map</h2>{map_chart}
</body></html>"""
 
 
if __name__ == "__main__":
    df = pd.read_csv(INPUT)
    os.makedirs("reports", exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8") as f:
        f.write(build_report(df))
    for finding in find_issues(df):
        print("-", finding)
    print("Saved", OUTPUT)