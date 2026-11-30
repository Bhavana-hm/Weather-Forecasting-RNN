
import numpy as np
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------
# STEP 1: LOAD TEST DATA AND SCALER INFORMATION
# ------------------------------------------------

data = np.load("data/processed_weather_data.npz")

test_data = data["test"]

target_index = int(data["target_index"])
temperature_mean = data["scaler_mean"][target_index]
temperature_scale = data["scaler_scale"][target_index]

# Target temperature is the second feature (index 1)
y_test_scaled = test_data[144 + 6 - 1:, target_index]

# Load the saved test sequences
sequences = np.load("data/weather_sequences.npz")

X_test = sequences["X_test"]
y_test_scaled = sequences["y_test"]

# Convert actual temperatures to Celsius
y_test = (
    y_test_scaled * temperature_scale
    + temperature_mean
)

print("Test input shape:", X_test.shape)
print("Actual temperature shape:", y_test.shape)

# ------------------------------------------------
# STEP 2: LOAD TRAINED MODELS
# ------------------------------------------------

models = {
    "SimpleRNN": "models/simplernn_weather_model.keras",
    "LSTM": "models/lstm_weather_model.keras",
    "GRU": "models/gru_weather_model.keras"
}

results = []

# ------------------------------------------------
# STEP 3: EVALUATE EACH MODEL
# ------------------------------------------------

for model_name, model_path in models.items():

    print(f"\nEvaluating {model_name}...")

    model = tf.keras.models.load_model(model_path)

    predictions_scaled = model.predict(
        X_test,
        batch_size=256,
        verbose=1
    ).flatten()

    # Convert predictions to Celsius
    predictions = (
        predictions_scaled * temperature_scale
        + temperature_mean
    )

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append([
        model_name,
        mae,
        rmse,
        r2
    ])

    print("MAE:", round(mae, 4), "°C")
    print("RMSE:", round(rmse, 4), "°C")
    print("R2 Score:", round(r2, 4))

# ------------------------------------------------
# STEP 4: DISPLAY COMPARISON
# ------------------------------------------------

print("\n========== MODEL COMPARISON ==========")

print(
    f"{'Model':<12} {'MAE (°C)':<12} "
    f"{'RMSE (°C)':<12} {'R2 Score':<12}"
)

for result in results:
    print(
        f"{result[0]:<12} "
        f"{result[1]:<12.4f} "
        f"{result[2]:<12.4f} "
        f"{result[3]:<12.4f}"
    )

# ------------------------------------------------
# STEP 5: SAVE RESULTS
# ------------------------------------------------

np.save(
    "outputs/model_comparison_results.npy",
    np.array(results, dtype=object)
)

print("\nEvaluation completed!")
print("Results saved in outputs/model_comparison_results.npy")
