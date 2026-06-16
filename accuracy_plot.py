import matplotlib.pyplot as plt
import os

# Create results folder if it doesn't exist
os.makedirs("results", exist_ok=True)

# Model names
models = [
    "Logistic Regression",
    "SVM",
    "Random Forest",
    "Quantum VQC"
]

# Replace with your actual results
accuracies = [
    0.96,
    1.00,
    1.00,
    0.80
]

plt.figure(figsize=(10, 6))

bars = plt.bar(models, accuracies)

plt.ylabel("Accuracy")
plt.xlabel("Models")
plt.title("Classical vs Quantum Model Comparison")

plt.ylim(0, 1.1)

# Add values above bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width()/2,
        height + 0.02,
        f"{height:.2f}",
        ha="center"
    )

plt.tight_layout()

plt.savefig(
    "results/accuracy_comparison.png",
    dpi=300
)

print("Saved: results/accuracy_comparison.png")

plt.show()