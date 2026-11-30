
import numpy as np
import tensorflow as tf
from pathlib import Path
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

# ==========================================
# STEP 1: LOAD SEQUENCES
# ==========================================

data = np.load("data/weather_sequences.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)

# ==========================================
# STEP 2: BUILD SIMPLERNN MODEL
# ==========================================

model = Sequential([
    tf.keras.Input(shape=(144, 14)),

    SimpleRNN(64, activation="tanh"),

    Dropout(0.2),

    Dense(32, activation="relu"),

    Dense(1)
])

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1.0),
    loss="mse",
    metrics=["mae"]
)

# ==========================================
# STEP 3: DISPLAY MODEL
# ==========================================

model.summary()

# ==========================================
# STEP 4: CALLBACKS
# ==========================================

early_stop = EarlyStopping(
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

# ==========================================
# STEP 5: TRAIN MODEL
# ==========================================

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=256,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# ==========================================
# STEP 6: SAVE MODEL
# ==========================================

model.save("models/simplernn_weather_model.keras")

np.savez(
    "outputs/simplernn_training_history.npz",
    loss=history.history["loss"],
    val_loss=history.history["val_loss"],
    mae=history.history["mae"],
    val_mae=history.history["val_mae"]
)

print("\nSimpleRNN training completed!")
print("Model saved successfully.")
