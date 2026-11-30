
# ============================================================
# WEATHER FORECASTING USING RNN
# MODEL 3: GRU
# ============================================================

import os
import numpy as np
import tensorflow as tf

# Load prepared sequences
data = np.load("data/weather_sequences.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)

# Build GRU model
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(144, 14)),

    tf.keras.layers.GRU(
        64,
        activation="tanh"
    ),

    tf.keras.layers.Dropout(0.2),

    tf.keras.layers.Dense(32, activation="relu"),

    tf.keras.layers.Dense(1)
])

# Compile model
model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001,
        clipnorm=1.0
    ),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# Training callbacks
early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=0.00001
)

# Train model
history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=256,
    callbacks=[early_stopping, reduce_lr],
    verbose=1
)

# Save trained model
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

model.save("models/gru_weather_model.keras")

# Save training history
np.savez(
    "outputs/gru_training_history.npz",
    loss=history.history["loss"],
    val_loss=history.history["val_loss"],
    mae=history.history["mae"],
    val_mae=history.history["val_mae"]
)

print("\nGRU training completed!")
print("Model saved: models/gru_weather_model.keras")
print("History saved: outputs/gru_training_history.npz")

