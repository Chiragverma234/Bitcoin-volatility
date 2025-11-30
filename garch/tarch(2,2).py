import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt

# -----------------------------
# Load Data and Paths
# -----------------------------
train_path = r"D:\btc-volatility v2\btc_train_14d.csv"
test_path  = r"D:\btc-volatility v2\btc_test_14d.csv"

def load_csv(path):
    df = pd.read_csv(path, skiprows=2)
    df.columns = [
        "Date", "Close", "High", "Low", "Open", "Volume", "log_ret",
        "vol_7", "vol_14", "vol_30", "vol_chg_7", "log_vol", "rv_14"
    ]
    df["Date"] = pd.to_datetime(df["Date"])
    return df

train_df = load_csv(train_path)
test_df = load_csv(test_path)

# Use log returns for volatility
returns_train = train_df["log_ret"].astype(float) * 100
returns_test = test_df["log_ret"].astype(float) * 100

# -----------------------------
# Fit TARCH(2,2) on training set
# -----------------------------
tarch = arch_model(returns_train, vol='GARCH', p=2, o=2, q=2, power=2.0, mean="Zero", rescale=False)
tarch_fitted = tarch.fit(disp="off")

# -----------------------------
# Forecast Conditional Volatility
# -----------------------------
forecast = tarch_fitted.forecast(horizon=len(test_df), start=None)
tarch_vol = forecast.variance.values[-1, :]**0.5 / 100

# -------------------------------
# Realized 14d volatility
# -------------------------------
y_test = test_df["rv_14"].values

# -------------------------------
# Evaluation Metrics
# -------------------------------
def print_metrics(y_true, y_pred, label):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    r2 = r2_score(y_true, y_pred)
    corr = np.corrcoef(y_true, y_pred)[0, 1]
    print("\n" + "="*60)
    print(f"METRICS: {label}")
    print("="*60)
    print(f"MSE:         {mse:.7f}")
    print(f"RMSE:        {rmse:.7f}")
    print(f"MAE:         {mae:.7f}")
    print(f"MAPE:        {mape:.3f}%")
    print(f"R²:          {r2:.4f}")
    print(f"Correlation: {corr:.4f}")
    print("="*60)

print_metrics(y_test, tarch_vol, "TARCH(2,2) Volatility Forecast")

# -------------------------------
# Plot
# -------------------------------
plt.figure(figsize=(14, 6))
plt.plot(test_df["Date"], y_test, label="Actual 14d Volatility", color='blue')
plt.plot(test_df["Date"], tarch_vol, label="TARCH(2,2) Forecast", color='red', linestyle="--")
plt.title("BTC Realized Volatility: Actual vs TARCH(2,2) Forecast")
plt.xlabel("Date")
plt.ylabel("Volatility (rv_14)")
plt.legend(fontsize=12)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
