import yfinance as yf
import pandas as pd
import pandas_ta as ta

# ==============================
# DOWNLOAD DATA
# ==============================
df = yf.download("AAPL", start="2018-01-01", auto_adjust=False)

# ⭐ VERY IMPORTANT FIX
# Remove ticker level that creates "Price/AAPL" multi columns
df.columns = df.columns.get_level_values(0)

# Reset index so Date becomes normal column
df = df.reset_index()

# ==============================
# FEATURE ENGINEERING
# ==============================
df["SMA_20"] = ta.sma(df["Close"], length=20)
df["EMA_20"] = ta.ema(df["Close"], length=20)
df["RSI"] = ta.rsi(df["Close"], length=14)

# Remove missing rows
df = df.dropna()

# ==============================
# SAVE CLEAN FILE
# ==============================
df.to_csv("data/processed.csv", index=False)

print("✅ Clean dataset saved correctly!")