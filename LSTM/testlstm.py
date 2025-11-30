import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# ----------------------------
# Paths
# ----------------------------
test_path = r"D:\btc-volatility v2\btc_test_14d.csv"
model_path = r"D:\btc-volatility v2\lstm_14d_model.h5"
scaler_path = r"D:\btc-volatility v2\scaler.pkl"
save_path = r"D:\btc-volatility v2\predictions_14d.csv"

# ----------------------------
# Load & Fix CSV (skip first two rows)
# ----------------------------
df = pd.read_csv(test_path, skiprows=2)

# Rename columns
df.columns = [
    "Date", "Close", "High", "Low", "Open", "Volume", "log_ret",
    "vol_7", "vol_14", "vol_30", "vol_chg_7", "log_vol", "rv_14"
]

# Convert date
df["Date"] = pd.to_datetime(df["Date"])
dates = df["Date"].copy()

# Remove Date for features
df_features = df.drop(["Date"], axis=1)

# ----------------------------
# Load scaler using joblib
# ----------------------------
scaler = joblib.load(scaler_path)

# Scale features
scaled_data = scaler.transform(df_features)

# ----------------------------
# Create sequences
# ----------------------------
def create_sequences(data, n_steps=60):
    X = []
    for i in range(len(data) - n_steps):
        X.append(data[i:i+n_steps])
    return np.array(X)

sequence_length = 60
X_test = create_sequences(scaled_data, sequence_length)

print("X_test shape:", X_test.shape)

# ----------------------------
# Load model (compile=False for HDF5 issues)
# ----------------------------
model = load_model(model_path, compile=False)
print("Model loaded successfully.")

# ----------------------------
# Predict
# ----------------------------
pred_scaled = model.predict(X_test)

# ----------------------------
# Inverse scale (only the target column)
# ----------------------------
dummy = np.zeros((len(pred_scaled), scaled_data.shape[1]))
dummy[:, df_features.columns.get_loc("rv_14")] = pred_scaled.flatten()
inv_pred = scaler.inverse_transform(dummy)[:, df_features.columns.get_loc("rv_14")]

# ----------------------------
# Save predictions
# ----------------------------
output = pd.DataFrame({
    "Date": dates.iloc[sequence_length:].values,
    "Predicted_14d": inv_pred
})

output.to_csv(save_path, index=False)
print(f"\nPredictions saved to: {save_path}")

# ----------------------------
# Evaluate predictions
# ----------------------------
y_true = df["rv_14"].iloc[sequence_length:].values
y_pred = inv_pred

mse = mean_squared_error(y_true, y_pred)
mae = mean_absolute_error(y_true, y_pred)
corr = np.corrcoef(y_true, y_pred)[0,1]

print(f"\nEvaluation Metrics:")
print(f"MSE: {mse:.6f}")
print(f"MAE: {mae:.6f}")
print(f"Correlation: {corr:.3f}")

# ----------------------------
# Plot actual vs predicted
# ----------------------------
plt.figure(figsize=(12,5))
plt.plot(dates.iloc[sequence_length:], y_true, label="Actual 14d Volatility")
plt.plot(dates.iloc[sequence_length:], y_pred, label="Predicted 14d Volatility")
plt.xlabel("Date")
plt.ylabel("Volatility")
plt.title("BTC 14-Day Volatility: Actual vs Predicted")
plt.legend()
plt.grid(True)
plt.show()
