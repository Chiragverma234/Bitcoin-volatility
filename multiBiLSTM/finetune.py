import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------
# Paths
# ----------------------------
test_path = r"D:\btc-volatility v2\btc_test_14d.csv"
model_path = r"D:\btc-volatility v2\multiBiLSTM\multivar_bilstm_model.keras"
scaler_path = r"D:\btc-volatility v2\multiBiLSTM\scaler_multivar.pkl"

# ----------------------------
# Load test CSV
# ----------------------------
def load_csv(path):
    df = pd.read_csv(path, skiprows=2)
    df.columns = [
        "Date", "Close", "High", "Low", "Open", "Volume", "log_ret",
        "vol_7", "vol_14", "vol_30", "vol_chg_7", "log_vol", "rv_14"
    ]
    df["Date"] = pd.to_datetime(df["Date"])
    return df

test_df = load_csv(test_path)

# ----------------------------
# Features
# ----------------------------
features = ["Close", "High", "Low", "Open", "Volume", "log_ret",
            "vol_7", "vol_14", "vol_30", "vol_chg_7", "log_vol", "rv_14"]

# Load scaler
with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

# Scale test data
test_scaled = scaler.transform(test_df[features])

# ----------------------------
# Create sequences
# ----------------------------
def create_sequences(data, n_steps=60):
    X, y = [], []
    for i in range(n_steps, len(data)):
        X.append(data[i-n_steps:i])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

n_steps = 60
X_test, y_test = create_sequences(test_scaled, n_steps)

print(f"X_test shape: {X_test.shape}")
print(f"y_test shape: {y_test.shape}")

# ----------------------------
# Load model & predict
# ----------------------------
model = load_model(model_path, compile=False)
print("✓ Model loaded successfully")

y_pred_scaled = model.predict(X_test, verbose=1)

# ----------------------------
# Inverse scale
# ----------------------------
dummy = np.zeros((len(y_pred_scaled), len(features)))
dummy[:, 0] = y_pred_scaled.flatten()
y_pred = scaler.inverse_transform(dummy)[:, 0]

y_test_dummy = np.zeros((len(y_test), len(features)))
y_test_dummy[:, 0] = y_test
y_test_inv = scaler.inverse_transform(y_test_dummy)[:, 0]

# ----------------------------
# Metrics
# ----------------------------
mae = mean_absolute_error(y_test_inv, y_pred)
mse = mean_squared_error(y_test_inv, y_pred)
rmse = np.sqrt(mse)
mape = np.mean(np.abs((y_test_inv - y_pred) / (y_test_inv + 1e-8))) * 100
r2 = r2_score(y_test_inv, y_pred)
corr = np.corrcoef(y_test_inv, y_pred)[0, 1]

print("\n" + "="*60)
print("TEST SET EVALUATION METRICS")
print("="*60)
print(f"MSE:         {mse:.2f}")
print(f"RMSE:        {rmse:.2f}")
print(f"MAE:         {mae:.2f}")
print(f"MAPE:        {mape:.2f}%")
print(f"R²:          {r2:.4f}")
print(f"Correlation: {corr:.4f}")
print("="*60)

# ----------------------------
# Plot results
# ----------------------------
plt.figure(figsize=(14, 6))
plt.plot(test_df['Date'].iloc[n_steps:], y_test_inv, label="Actual Close", color='blue', linewidth=2)
plt.plot(test_df['Date'].iloc[n_steps:], y_pred, label="Predicted Close", color='red', linewidth=2, alpha=0.8)
plt.xlabel("Date", fontsize=12)
plt.ylabel("Price (USD)", fontsize=12)
plt.title("BTC-USD Actual vs Predicted Prices (Fine-Tuned Multivariate BiLSTM)", fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ----------------------------
# Save predictions
# ----------------------------
output_df = pd.DataFrame({
    "Date": test_df['Date'].iloc[n_steps:].values,
    "Actual_Close": y_test_inv,
    "Predicted_Close": y_pred
})
output_df.to_csv(r"D:\btc-volatility v2\multiBiLSTM\predictions_test.csv", index=False)
print("\n✓ Predictions saved to: D:\\btc-volatility v2\\multiBiLSTM\\predictions_test.csv")
