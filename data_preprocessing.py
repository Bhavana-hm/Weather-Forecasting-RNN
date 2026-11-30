
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------
# STEP 1: LOAD DATASET
# ------------------------------------------------

DATA_PATH = Path("data") / "jena_climate_2009_2016.csv"

df = pd.read_csv(DATA_PATH)

# ------------------------------------------------
# STEP 2: CONVERT DATE COLUMN
# ------------------------------------------------

df["Date Time"] = pd.to_datetime(
    df["Date Time"],
    format="%d.%m.%Y %H:%M:%S"
)

# ------------------------------------------------
# STEP 3: SELECT NUMERICAL FEATURES
# ------------------------------------------------

target_column = "T (degC)"

feature_columns = [
    col for col in df.columns
    if col != "Date Time"
]

data = df[feature_columns].copy()

print("Total observations:", len(data))
print("Total features:", len(feature_columns))
print("Target variable:", target_column)

# ------------------------------------------------
# STEP 4: CHRONOLOGICAL DATA SPLITTING
# ------------------------------------------------

total_rows = len(data)

train_end = int(total_rows * 0.70)
val_end = int(total_rows * 0.85)

train_data = data.iloc[:train_end].copy()
val_data = data.iloc[train_end:val_end].copy()
test_data = data.iloc[val_end:].copy()

print("\n========== DATA SPLITTING ==========")
print("Training rows:", len(train_data))
print("Validation rows:", len(val_data))
print("Testing rows:", len(test_data))

# ------------------------------------------------
# STEP 5: NORMALIZATION
# ------------------------------------------------

scaler = StandardScaler()

train_scaled = scaler.fit_transform(train_data)

val_scaled = scaler.transform(val_data)

test_scaled = scaler.transform(test_data)


# ------------------------------------------------
# STEP 6: SAVE PROCESSED DATA AND SCALER PARAMETERS
# ------------------------------------------------

target_index = feature_columns.index(target_column)

np.savez_compressed(
    "data/processed_weather_data.npz",
    train=train_scaled,
    validation=val_scaled,
    test=test_scaled,
    feature_columns=np.array(feature_columns),
    target_column=target_column,
    scaler_mean=scaler.mean_,
    scaler_scale=scaler.scale_,
    target_index=target_index
)

print("\n========== PREPROCESSING COMPLETED ==========")
print("Training shape:", train_scaled.shape)
print("Validation shape:", val_scaled.shape)
print("Testing shape:", test_scaled.shape)
print("Target index:", target_index)
print("Scaler parameters saved successfully!")
print("Saved: data/processed_weather_data.npz")


