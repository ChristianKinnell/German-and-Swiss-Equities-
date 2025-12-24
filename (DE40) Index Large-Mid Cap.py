import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import datetime as dt
import seaborn as sns
from sklearn.linear_model import LinearRegression
import yfinance as yf

# Parameters
START_DATE = "2020-01-01"
END_DATE = dt.datetime.now().strftime("%Y-%m-%d")
TICKERS = {
    "DAX (Germany Large)": "^GDAXI",
    "MDAX (Germany Mid)": "^MDAXI",
    "SMI (Switzerland)": "^SSMI"
}

# Data Retrieval
def fetch_prices(tickers_dict):
    frames = []
    for label, ticker in tickers_dict.items():
        print(f"Fetching {label} ({ticker})...")
        try:
            df = yf.download(ticker, start=START_DATE, end=END_DATE, progress=False, auto_adjust=True)
            if df.empty:
                print(f"  ⚠ No data for {ticker}")
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            close = df[["Close"]].rename(columns={"Close": label})
            frames.append(close)
            print(f"  ✓ {len(close)} rows")
        except Exception as e:
            print(f"  ✗ Error: {e}")
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, axis=1).sort_index().dropna()

prices = fetch_prices(TICKERS)

if prices.empty:
    raise RuntimeError("No data retrieved. Check internet connection.")

print(f"\n✓ Data retrieved. Shape: {prices.shape}")
print(prices.head())

# Retrun Calculations
returns = prices.pct_change().dropna()
cumulative = (1 + returns).cumprod() - 1

# Summary Statistics
ann_return = returns.mean() * 252
ann_vol = returns.std() * np.sqrt(252)
sharpe = ann_return / ann_vol

summary = pd.DataFrame({
    "Ann. Return (%)": ann_return * 100,
    "Ann. Volatility (%)": ann_vol * 100,
    "Sharpe Ratio": sharpe
}).round(2)

print("\n Annualised Performance Summary ")
print(summary)

# Correlation Matrix
corr = returns.corr()
print("\n Correlation Matrix ")
print(corr.round(2))

# Plotting
sns.set_style("whitegrid")

# 1. Cumulative Returns
fig, ax = plt.subplots(figsize=(12, 6))
for col in cumulative.columns:
    ax.plot(cumulative.index, cumulative[col] * 100, label=col, linewidth=2)
ax.set_title("Cumulative Returns: Germany Large/Mid vs Switzerland (SMI)")
ax.set_xlabel("Date")
ax.set_ylabel("Cumulative Return (%)")
ax.legend()
plt.tight_layout()
plt.savefig("cap_analysis_cumulative_returns.png", dpi=300)
print("\nSaved: cap_analysis_cumulative_returns.png")
plt.show()

# 2. Rolling 60-day Correlation (DAX vs SMI)
cols = list(prices.columns)
if len(cols) >= 2:
    rolling_corr = returns[cols[0]].rolling(60).corr(returns[cols[-1]])
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(rolling_corr.index, rolling_corr, color="purple", linewidth=1.5)
    ax.axhline(rolling_corr.mean(), linestyle="--", color="gray", label=f"Mean: {rolling_corr.mean():.2f}")
    ax.set_title(f"60-Day Rolling Correlation: {cols[0]} vs {cols[-1]}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Correlation")
    ax.legend()
    plt.tight_layout()
    plt.savefig("cap_analysis_rolling_corr.png", dpi=300)
    print("Saved: cap_analysis_rolling_corr.png")
    plt.show()

# 3. Correlation Heatmap
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", ax=ax)
ax.set_title("Return Correlation Heatmap")
plt.tight_layout()
plt.savefig("cap_analysis_corr_heatmap.png", dpi=300)
print("Saved: cap_analysis_corr_heatmap.png")
plt.show()

# 4. Risk-Return Scatter
fig, ax = plt.subplots(figsize=(8, 6))
colors = ['#1f77b4', '#ff7f0e', '#2ca02c']
ax.scatter(ann_vol * 100, ann_return * 100, s=150, c=colors[:len(cols)])
for i, col in enumerate(summary.index):
    ax.annotate(col, (ann_vol.iloc[i] * 100 + 0.3, ann_return.iloc[i] * 100), fontsize=9)
ax.set_xlabel("Annualised Volatility (%)")
ax.set_ylabel("Annualised Return (%)")
ax.set_title("Risk-Return Profile: Germany vs Switzerland")
plt.tight_layout()
plt.savefig("cap_analysis_risk_return.png", dpi=300)
print("Saved: cap_analysis_risk_return.png")
plt.show()

print("\n✓ Cap analysis complete.")