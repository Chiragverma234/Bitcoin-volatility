import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv1D, LSTM, Dense, Dropout, Bidirectional, MaxPooling1D
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------
# Paths
# ----------------------------
train_path = r"D:\btc-volatility v2\btc_train_14d.csv"
test_path  = r"D:\btc-volatility v2\btc_test_14d.csv"
model_path = r"D:\btc-volatility v2\1dConv+multiBiLSTM\conv1d_bilstm_model_morecap.keras"
scaler_path = r"D:\btc-volatility v2\1dConv+multiBiLSTM\scaler_conv1d.pkl"

# ----------------------------
# Data loading function
# ----------------------------
def load_csv(path):
    df = pd.read_csv(path, skiprows=2)
    df.columns = [
        "Date", "Close", "High", "Low", "Open", "Volume", "log_ret",
        "vol_7", "vol_14", "vol_30", "vol_chg_7", "log_vol", "rv_14"
    ]
    df["Date"] = pd.to_datetime(df["Date"])
    return df

# ----------------------------
# Training Data
# ----------------------------
train_df = load_csv(train_path)
features = ["Close", "High", "Low", "Open", "Volume", "log_ret",
            "vol_7", "vol_14", "vol_30", "vol_chg_7", "log_vol", "rv_14"]
scaler = StandardScaler()
scaler.fit(train_df[features])
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
train_scaled = scaler.transform(train_df[features])

def create_sequences(data, n_steps=60):
    X, y = [], []
    for i in range(n_steps, len(data)):
        X.append(data[i-n_steps:i])
        y.append(data[i, 0]) # predict 'Close'
    return np.array(X), np.array(y)

n_steps = 60
X_train, y_train = create_sequences(train_scaled, n_steps)
split_idx = int(len(X_train) * 0.85)
X_train_split, y_train_split = X_train[:split_idx], y_train[:split_idx]
X_val, y_val = X_train[split_idx:], y_train[split_idx:]

print(f"X_train: {X_train.shape}, X_val: {X_val.shape}")

# ----------------------------
# Model: More Capacity, Less Reg
# ----------------------------
model = Sequential([
    Conv1D(filters=256, kernel_size=3, activation="relu", input_shape=(n_steps, len(features))),
    Conv1D(filters=128, kernel_size=3, activation="relu"),
    MaxPooling1D(pool_size=2),
    Dropout(0.1),
    Bidirectional(LSTM(256, return_sequences=True)),
    Bidirectional(LSTM(128, return_sequences=True)),
    Bidirectional(LSTM(64)),
    Dropout(0.1),
    Dense(128, activation="relu"),
    Dense(64, activation="relu"),
    Dense(1)
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)
model.summary()

early_stop = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=0.00001, verbose=1)
checkpoint = ModelCheckpoint(model_path, monitor='val_loss', save_best_only=True, verbose=1)

history = model.fit(
    X_train_split, y_train_split,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=32,
    callbacks=[early_stop, reduce_lr, checkpoint],
    verbose=1
)

print(f"\n✓ Model saved to: {model_path}")

# ----------------------------
# TESTING
# ----------------------------
# Reload scaler/model for testing
with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)
model = load_model(model_path, compile=False)
test_df = load_csv(test_path)
test_scaled = scaler.transform(test_df[features])

X_test, y_test = create_sequences(test_scaled, n_steps)
print(f"X_test shape: {X_test.shape}, y_test shape: {y_test.shape}")

y_pred_scaled = model.predict(X_test, verbose=1)
dummy = np.zeros((len(y_pred_scaled), len(features)))
dummy[:, 0] = y_pred_scaled.flatten()
y_pred = scaler.inverse_transform(dummy)[:, 0]
y_test_dummy = np.zeros((len(y_test), len(features)))
y_test_dummy[:, 0] = y_test
y_test_inv = scaler.inverse_transform(y_test_dummy)[:, 0]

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

# Visualization
plt.figure(figsize=(14, 6))
plt.plot(test_df['Date'].iloc[n_steps:], y_test_inv, label="Actual Close", color='blue', linewidth=2)
plt.plot(test_df['Date'].iloc[n_steps:], y_pred, label="Predicted Close", color='red', linewidth=2, alpha=0.8)
plt.xlabel("Date", fontsize=12)
plt.ylabel("Price (USD)", fontsize=12)
plt.title("BTC-USD Actual vs Predicted (High Capacity, Low Reg)", fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
