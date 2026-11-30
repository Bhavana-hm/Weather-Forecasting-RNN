
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

Path("outputs").mkdir(exist_ok=True)

models = {
    "SimpleRNN": "outputs/simplernn_training_history.npz",
    "LSTM": "outputs/lstm_training_history.npz",
    "GRU": "outputs/gru_training_history.npz"
}

for model_name, file_path in models.items():

    history = np.load(file_path)

    epochs = range(1, len(history["loss"]) + 1)

    plt.figure(figsize=(9, 5))

    plt.plot(
        epochs,
        history["loss"],
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        epochs,
        history["val_loss"],
        marker="o",
        label="Validation Loss"
    )

    plt.title(f"{model_name} Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    output_path = f"outputs/{model_name.lower()}_loss_curve.png"

    plt.savefig(output_path, dpi=300)
    plt.show()
    plt.close()

    print("Saved:", output_path)

print("\nAll training graphs generated successfully!")
