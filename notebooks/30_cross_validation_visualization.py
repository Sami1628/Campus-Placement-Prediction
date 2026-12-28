import matplotlib.pyplot as plt
import numpy as np

# Cross-validation results from Step 29
results = {
    "Logistic Regression": [51.95, 54.41, 45.29, 56.52, 53.13],
    "Decision Tree": [50.98, 41.87, 45.57, 48.38, 50.38],
    "Random Forest": [49.45, 46.68, 46.68, 52.63, 56.12],
    "Scaled Logistic Regression": [51.95, 54.41, 44.47, 56.52, 53.13]
}

print("CROSS-VALIDATION RESULTS VISUALIZATION")
print("--------------------------------------")

# Calculate averages
for name, scores in results.items():
    print(name, "Average:", round(np.mean(scores), 2), "%")

# Create chart
plt.figure(figsize=(10, 6))

for name, scores in results.items():
    plt.plot(
        range(1, 6),
        scores,
        marker="o",
        label=name
    )

plt.title("Five-Fold Cross-Validation Comparison")
plt.xlabel("Fold Number")
plt.ylabel("Balanced Accuracy (%)")
plt.xticks(range(1, 6))
plt.ylim(35, 65)
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()

# Save chart
plt.savefig("models/cross_validation_comparison.png")

plt.show()

print("\nCross-validation comparison chart saved successfully!")