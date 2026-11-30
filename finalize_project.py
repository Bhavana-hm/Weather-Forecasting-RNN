import os
import csv
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ============================================================
# FINAL PROJECT OUTPUTS: WEATHER FORECASTING USING RNN
# Run from the Weather_Forecasting_RNN project folder:
# python finalize_project.py
# ============================================================

os.makedirs("outputs", exist_ok=True)

# 1. Load test sequences and scaler information
seq = np.load("data/weather_sequences.npz")
processed = np.load("data/processed_weather_data.npz")

X_test = seq["X_test"]
y_test_scaled = seq["y_test"]

target_index = int(processed["target_index"])
temp_mean = float(processed["scaler_mean"][target_index])
temp_scale = float(processed["scaler_scale"][target_index])

y_true = y_test_scaled * temp_scale + temp_mean

# 2. Load models, predict and calculate metrics
model_files = {
    "SimpleRNN": "models/simplernn_weather_model.keras",
    "LSTM": "models/lstm_weather_model.keras",
    "GRU": "models/gru_weather_model.keras"
}

predictions = {}
results = []

for name, path in model_files.items():
    print(f"\nEvaluating {name}...")
    model = tf.keras.models.load_model(path)
    pred_scaled = model.predict(X_test, batch_size=256, verbose=1).reshape(-1)
    pred = pred_scaled * temp_scale + temp_mean
    predictions[name] = pred

    mae = mean_absolute_error(y_true, pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, pred)))
    r2 = r2_score(y_true, pred)
    results.append([name, mae, rmse, r2])

# 3. Persistence baseline: last observed temperature
persistence_scaled = X_test[:, -1, target_index]
persistence_pred = persistence_scaled * temp_scale + temp_mean
predictions["Persistence"] = persistence_pred

p_mae = mean_absolute_error(y_true, persistence_pred)
p_rmse = float(np.sqrt(mean_squared_error(y_true, persistence_pred)))
p_r2 = r2_score(y_true, persistence_pred)
results.append(["Persistence", p_mae, p_rmse, p_r2])

# 4. Save final results CSV
csv_path = "outputs/final_results.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Model", "MAE_Celsius", "RMSE_Celsius", "R2"])
    writer.writerows([[n, f"{a:.4f}", f"{b:.4f}", f"{c:.4f}"] for n, a, b, c in results])

# 5. Model comparison graph (MAE and RMSE)
names = [r[0] for r in results]
maes = [r[1] for r in results]
rmses = [r[2] for r in results]
x = np.arange(len(names))
width = 0.36

plt.figure(figsize=(9, 5))
plt.bar(x - width/2, maes, width, label="MAE")
plt.bar(x + width/2, rmses, width, label="RMSE")
plt.xticks(x, names)
plt.ylabel("Error (°C)")
plt.title("Model Comparison: MAE and RMSE")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/final_model_comparison.png", dpi=300)
plt.close()

# 6. R2 comparison graph
plt.figure(figsize=(8, 5))
plt.bar(names, [r[3] for r in results])
plt.ylabel("R² score")
plt.ylim(0, 1.05)
plt.title("Model Comparison: R² Score")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/final_r2_comparison.png", dpi=300)
plt.close()

# 7. Actual vs predicted graph for SimpleRNN (first 500 test samples)
sample_count = min(500, len(y_true))
plt.figure(figsize=(12, 5))
plt.plot(y_true[:sample_count], label="Actual Temperature", linewidth=1.5)
plt.plot(predictions["SimpleRNN"][:sample_count], label="SimpleRNN Prediction", linewidth=1.2)
plt.xlabel("Test sample")
plt.ylabel("Temperature (°C)")
plt.title("Actual vs Predicted Temperature (SimpleRNN)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/actual_vs_predicted_simplernn.png", dpi=300)
plt.close()

# 8. Error distribution for SimpleRNN
errors = predictions["SimpleRNN"] - y_true
plt.figure(figsize=(9, 5))
plt.hist(errors, bins=50, edgecolor="black")
plt.xlabel("Prediction Error (°C)")
plt.ylabel("Frequency")
plt.title("SimpleRNN Prediction Error Distribution")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/simplernn_error_distribution.png", dpi=300)
plt.close()

# 9. Save predictions and errors for later analysis
np.savez_compressed(
    "outputs/test_predictions.npz",
    actual=y_true,
    simplernn=predictions["SimpleRNN"],
    lstm=predictions["LSTM"],
    gru=predictions["GRU"],
    persistence=predictions["Persistence"],
    simplernn_error=errors
)

# 10. Generate a factual project results summary
best_mae = min(results, key=lambda r: r[1])
best_rmse = min(results, key=lambda r: r[2])
best_r2 = max(results, key=lambda r: r[3])

summary = f"""WEATHER FORECASTING USING RECURRENT NEURAL NETWORKS
FINAL EXPERIMENTAL RESULTS

Task:
Forecast air temperature (T (degC)) one hour ahead using the previous
24 hours of weather observations (144 nominal 10-minute time steps).

Dataset:
Jena Climate Dataset, 2009-2016.
The project uses 14 numerical weather features.
Chronological split: 70% training, 15% validation, 15% testing.
StandardScaler was fitted on training data only.

Test sequence shape: {X_test.shape}
Number of test predictions: {len(y_true)}

MODEL METRICS
"""
for name, mae, rmse, r2 in results:
    summary += f"{name:12s} MAE={mae:.4f} °C | RMSE={rmse:.4f} °C | R2={r2:.4f}\n"

summary += f"""
Best MAE: {best_mae[0]} ({best_mae[1]:.4f} °C)
Best RMSE: {best_rmse[0]} ({best_rmse[2]:.4f} °C)
Best R2: {best_r2[0]} ({best_r2[3]:.4f})

INTERPRETATION
Lower MAE and RMSE indicate smaller prediction errors. Higher R2 indicates
that the model explains more variation in the target temperature.
The measured results show that {best_mae[0]} has the lowest MAE on this test set.

LIMITATIONS AND REPORTING NOTES
- The source timestamps contain a small number of irregular intervals;
  the preprocessing preserves the original row order and treats the data
  as nominally sampled every 10 minutes.
- The reported test metrics use the saved chronological test sequences.
- A separate comparison of 36-, 72-, and 144-step input windows has not
  been run by this script. Do not claim sequence-length experiment results
  unless those models are separately trained and evaluated.
- These results apply to this dataset split and experiment configuration.
"""
with open("outputs/project_results_summary.txt", "w", encoding="utf-8") as f:
    f.write(summary)

# 11. Print final metrics and saved files
print("\n========== FINAL TEST RESULTS ==========")
print(f"{'Model':<14} {'MAE (°C)':<12} {'RMSE (°C)':<12} {'R2':<10}")
for name, mae, rmse, r2 in results:
    print(f"{name:<14} {mae:<12.4f} {rmse:<12.4f} {r2:<10.4f}")

print("\nCreated files:")
for path in [
    csv_path,
    "outputs/final_model_comparison.png",
    "outputs/final_r2_comparison.png",
    "outputs/actual_vs_predicted_simplernn.png",
    "outputs/simplernn_error_distribution.png",
    "outputs/test_predictions.npz",
    "outputs/project_results_summary.txt"
]:
    print(" -", path)

print("\nFINAL PROJECT OUTPUT GENERATION COMPLETED.")
