import numpy as np
import pandas as pd
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Bidirectional, LSTM, Dense, Dropout, MaxPooling1D, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from sklearn.preprocessing import StandardScaler

# ----------------------------
# Paths
# ----------------------------
train_path = r"D:\btc-volatility v2\btc_train_14d.csv"
model_path = r"D:\btc-volatility v2\1dConv+multiBiLSTM\conv1d_bilstm_model.keras"
scaler_path = r"D:\btc-volatility v2\1dConv+multiBiLSTM\scaler_conv1d.pkl"

# ----------------------------
# Load CSV
# ----------------------------
def load_csv(path):
    df = pd.read_csv(path, skiprows=2)
    df.columns = [
        "Date", "Close", "High", "Low", "Open", "Volume", "log_ret",
        "vol_7", "vol_14", "vol_30", "vol_chg_7", "log_vol", "rv_14"
    ]
    df["Date"] = pd.to_datetime(df["Date"])
    return df

train_df = load_csv(train_path)

# ----------------------------
# Multivariate features
# ----------------------------
features = ["Close", "High", "Low", "Open", "Volume", "log_ret",
            "vol_7", "vol_14", "vol_30", "vol_chg_7", "log_vol", "rv_14"]

scaler = StandardScaler()
scaler.fit(train_df[features])

# Save scaler
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
print("✓ Scaler saved.")

train_scaled = scaler.transform(train_df[features])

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
X_train, y_train = create_sequences(train_scaled, n_steps)

print(f"X_train shape: {X_train.shape}")
print(f"y_train shape: {y_train.shape}")

# ----------------------------
# Train/Val split
# ----------------------------
split_idx = int(len(X_train) * 0.85)
X_train_split, y_train_split = X_train[:split_idx], y_train[:split_idx]
X_val, y_val = X_train[split_idx:], y_train[split_idx:]

# ----------------------------
# Fine-tuned Conv1D + BiLSTM model
# ----------------------------
model = Sequential([
    # Conv1D layers for local feature extraction
    Conv1D(filters=128, kernel_size=3, activation="relu", input_shape=(n_steps, len(features))),
    BatchNormalization(),
    MaxPooling1D(pool_size=2),
    Dropout(0.3),
    
    Conv1D(filters=64, kernel_size=3, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),
    
    # Bidirectional LSTM layers
    Bidirectional(LSTM(128, return_sequences=True)),
    BatchNormalization(),
    Dropout(0.3),
    
    Bidirectional(LSTM(64, return_sequences=True)),
    BatchNormalization(),
    Dropout(0.3),
    
    Bidirectional(LSTM(32)),
    BatchNormalization(),
    Dropout(0.2),
    
    # Dense layers
    Dense(64, activation="relu"),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1)
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# ----------------------------
# Callbacks
# ----------------------------
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=0.00001,
    verbose=1
)

checkpoint = ModelCheckpoint(
    model_path,
    monitor='val_loss',
    save_best_only=True,
    verbose=1
)

# ----------------------------
# Train model
# ----------------------------
history = model.fit(
    X_train_split, y_train_split,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=64,
    callbacks=[early_stop, reduce_lr, checkpoint],
    verbose=1
)

print(f"\n✓ Fine-tuned Conv1D + BiLSTM model saved to: {model_path}")
