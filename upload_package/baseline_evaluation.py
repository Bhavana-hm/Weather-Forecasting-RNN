
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load test sequences and scaler information
sequences = np.load("data/weather_sequences.npz")
processed = np.load("data/processed_weather_data.npz")

X_test = sequences["X_test"]
y_test_scaled = sequences["y_test"]

target_index = int(processed["target_index"])
mean = processed["scaler_mean"][target_index]
scale = processed["scaler_scale"][target_index]

# Actual temperature in Celsius
y_test = y_test_scaled * scale + mean

# Persistence prediction:
# Use the last observed temperature as the forecast
predictions_scaled = X_test[:, -1, target_index]
predictions = predictions_scaled * scale + mean

# Calculate evaluation metrics
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== PERSISTENCE BASELINE ==========")
print("MAE:", round(mae, 4), "°C")
print("RMSE:", round(rmse, 4), "°C")
print("R2 Score:", round(r2, 4))

# Save results
np.savez(
    "outputs/baseline_results.npz",
    mae=mae,
    rmse=rmse,
    r2=r2
)

print("\nBaseline evaluation completed!")
