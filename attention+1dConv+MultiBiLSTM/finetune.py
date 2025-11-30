import numpy as np
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Conv1D, MaxPooling1D, Bidirectional, LSTM, Dense, Dropout, Layer
)
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import tensorflow as tf

# ----------------------------
# Attention Layer
# ----------------------------
class Attention(Layer):
    def __init__(self, **kwargs):
        super(Attention, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(
            name="att_weight",
            shape=(input_shape[-1], input_shape[-1]),
            initializer="random_normal",
            trainable=True)
        self.b = self.add_weight(
            name="att_bias",
            shape=(input_shape[-1],),
            initializer="zeros",
            trainable=True)
        self.u = self.add_weight(
            name="context_vector",
            shape=(input_shape[-1], 1),
            initializer="random_normal",
            trainable=True)
        super(Attention, self).build(input_shape)

    def call(self, x):
        u_it = tf.tanh(tf.tensordot(x, self.W, axes=1) + self.b)
        att = tf.nn.softmax(tf.tensordot(u_it, self.u, axes=1), axis=1)
        output = tf.reduce_sum(x * att, axis=1)
        return output

# ----------------------------
# Paths
# ----------------------------
train_path  = r"D:\btc-volatility v2\btc_train_14d.csv"
test_path   = r"D:\btc-volatility v2\btc_test_14d.csv"
model_path  = r"D:\btc-volatility v2\attention+1dConv+MultiBiLSTM\conv1d_bilstm_attention_model.keras"
scaler_path = r"D:\btc-volatility v2\attention+1dConv+MultiBiLSTM\scaler_attention.pkl"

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
test_df  = load_csv(test_path)

# ----------------------------
# Features, scaling
# ----------------------------
features = ["Close", "High", "Low", "Open", "Volume", "log_ret",
            "vol_7", "vol_14", "vol_30", "vol_chg_7", "log_vol", "rv_14"]
scaler = StandardScaler()
scaler.fit(train_df[features])
with open(scaler_path, "wb") as f:
    pickle.dump(scaler, f)
train_scaled = scaler.transform(train_df[features])
test_scaled  = scaler.transform(test_df[features])

def create_sequences(data, n_steps=60):
    X, y = [], []
    for i in range(n_steps, len(data)):
        X.append(data[i-n_steps:i])
        y.append(data[i, 0])
    return np.array(X), np.array(y)

n_steps = 60
X_train, y_train = create_sequences(train_scaled, n_steps)
X_test, y_test   = create_sequences(test_scaled, n_steps)

print("X_train shape:", X_train.shape)
print("X_test shape: ", X_test.shape)

# ----------------------------
# Fine-tuned Conv1D + BiLSTM + Attention
# ----------------------------
inputs = Input(shape=(n_steps, len(features)))
x = Conv1D(128, kernel_size=3, activation="relu")(inputs)
x = Conv1D(64, kernel_size=3, activation="relu")(x)
x = MaxPooling1D(2)(x)
x = Dropout(0.1)(x)
x = Bidirectional(LSTM(256, return_sequences=True))(x)
x = Dropout(0.1)(x)
x = Bidirectional(LSTM(128, return_sequences=True))(x)
x = Dropout(0.1)(x)
x = Attention()(x)
x = Dense(64, activation="relu")(x)
x = Dropout(0.1)(x)
x = Dense(32, activation="relu")(x)
outputs = Dense(1)(x)
model = Model(inputs, outputs)

model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.summary()

# ----------------------------
# Training
# ----------------------------
early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=7, min_lr=0.00001, verbose=1)
checkpoint = ModelCheckpoint(model_path, monitor='val_loss', save_best_only=True, verbose=1)

history = model.fit(
    X_train, y_train,
    epochs=120,
    batch_size=32,
    validation_split=0.1,
    callbacks=[early_stop, reduce_lr, checkpoint],
    verbose=1
)
print(f"\n✓ Model saved to: {model_path}")

# ----------------------------
# Testing on test set
# ----------------------------
model = load_model(model_path, custom_objects={"Attention": Attention}, compile=False)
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
plt.title("BTC-USD Actual vs Predicted (Fine-Tuned Conv1D + BiLSTM + Attention)", fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
