
import numpy as np
from pathlib import Path

# ==========================================
# STEP 1: LOAD PROCESSED DATA
# ==========================================

data = np.load("data/processed_weather_data.npz")

train_data = data["train"]
val_data = data["validation"]
test_data = data["test"]

feature_columns = data["feature_columns"].tolist()

target_index = feature_columns.index("T (degC)")

# ==========================================
# STEP 2: SEQUENCE CONFIGURATION
# ==========================================

LOOKBACK = 144
FORECAST_HORIZON = 6

print("Lookback steps:", LOOKBACK)
print("Forecast horizon:", FORECAST_HORIZON)
print("Number of features:", len(feature_columns))

# ==========================================
# STEP 3: CREATE SEQUENCES
# ==========================================

def create_sequences(data, lookback, horizon, target_index):

    X = []
    y = []

    for i in range(len(data) - lookback - horizon + 1):

        X.append(data[i:i + lookback])

        target_position = i + lookback + horizon - 1

        y.append(data[target_position, target_index])

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


# ==========================================
# STEP 4: GENERATE TRAINING SEQUENCES
# ==========================================

X_train, y_train = create_sequences(
    train_data, LOOKBACK, FORECAST_HORIZON, target_index
)

# ==========================================
# STEP 5: GENERATE VALIDATION SEQUENCES
# ==========================================

X_val, y_val = create_sequences(
    val_data, LOOKBACK, FORECAST_HORIZON, target_index
)

# ==========================================
# STEP 6: GENERATE TESTING SEQUENCES
# ==========================================

X_test, y_test = create_sequences(
    test_data, LOOKBACK, FORECAST_HORIZON, target_index
)

# ==========================================
# STEP 7: DISPLAY SHAPES
# ==========================================

print("\n========== SEQUENCE SHAPES ==========")

print("X_train:", X_train.shape)
print("y_train:", y_train.shape)

print("X_val:", X_val.shape)
print("y_val:", y_val.shape)

print("X_test:", X_test.shape)
print("y_test:", y_test.shape)

# ==========================================
# STEP 8: SAVE SEQUENCES
# ==========================================

np.savez_compressed(
    "data/weather_sequences.npz",
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test
)

print("\nSequences saved successfully!")
print("File: data/weather_sequences.npz")
