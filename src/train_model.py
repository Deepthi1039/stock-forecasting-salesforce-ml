import pandas as pd
from sklearn.ensemble import RandomForestRegressor
import joblib

# ===============================
# 1️⃣ LOAD DATA
# ===============================
df = pd.read_csv("data/processed.csv")

# Clean column names
df.columns = df.columns.str.strip()

print("\nColumns detected:")
print(df.columns)

# ===============================
# 2️⃣ REMOVE NON-NUMERIC ROWS
# ===============================
# Yahoo Finance sometimes inserts ticker rows like "AAPL"
# Convert only required columns to numeric and drop bad rows

cols_needed = ["SMA_20", "EMA_20", "RSI", "Volume", "Close"]

for col in cols_needed:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove rows that contain NaN after conversion
df = df.dropna(subset=cols_needed)

print("\nData shape after cleaning:", df.shape)

# ===============================
# 3️⃣ DEFINE FEATURES & TARGET
# ===============================
X = df[["SMA_20", "EMA_20", "RSI", "Volume"]]
y = df["Close"]

# ===============================
# 4️⃣ TRAIN MODEL
# ===============================
model = RandomForestRegressor(random_state=42)
model.fit(X, y)

# ===============================
# 5️⃣ SAVE MODEL
# ===============================
joblib.dump(model, "api/model.pkl")

print("\n✅ Model trained and saved successfully!")