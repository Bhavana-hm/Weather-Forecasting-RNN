
# ============================================================
# RNN MINOR PROJECT: WEATHER FORECASTING
# STEP: TRAIN LSTM MODEL
# ============================================================

import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ------------------------------------------------------------
# 1. LOAD SEQUENCE DATA
# ------------------------------------------------------------

data = np.load("data/weather_sequences.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)

# ------------------------------------------------------------
# 2. BUILD LSTM MODEL
# ------------------------------------------------------------

model = Sequential([
    Input(shape=(X_train.shape[1], X_train.shape[2])),

    LSTM(64, activation="tanh"),

    Dropout(0.2),

    Dense(32, activation="relu"),

    Dense(1)
])

# ------------------------------------------------------------
# 3. COMPILE MODEL
# ------------------------------------------------------------

optimizer = tf.keras.optimizers.Adam(
    learning_rate=0.001,
    clipnorm=1.0
)

model.compile(
    optimizer=optimizer,
    loss="mse",
    metrics=["mae"]
)

model.summary()

# ------------------------------------------------------------
# 4. CALLBACKS
# ------------------------------------------------------------

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=0.00001
)

# ------------------------------------------------------------
# 5. TRAIN MODEL
# ------------------------------------------------------------

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=256,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# ------------------------------------------------------------
# 6. SAVE MODEL
# ------------------------------------------------------------

model.save("models/lstm_weather_model.keras")

# ------------------------------------------------------------
# 7. SAVE TRAINING HISTORY
# ------------------------------------------------------------

np.savez(
    "outputs/lstm_training_history.npz",
    loss=history.history["loss"],
    val_loss=history.history["val_loss"],
    mae=history.history["mae"],
    val_mae=history.history["val_mae"]
)

print("\nLSTM training completed!")
print("Model saved: models/lstm_weather_model.keras")
print("History saved: outputs/lstm_training_history.npz")
