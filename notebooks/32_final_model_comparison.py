import matplotlib.pyplot as plt
import pandas as pd

# Model evaluation results
results = {
    "Model": [
        "Baseline",
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Scaled Logistic Regression"
    ],
    "Balanced Accuracy": [
        50.00,
        52.26,
        47.44,
        50.31,
        52.10
    ]
}

df = pd.DataFrame(results)

print("FINAL MODEL EVALUATION")
print("----------------------")
print(df.to_string(index=False))

# Identify the best model
best_model = df.loc[
    df["Balanced Accuracy"].idxmax()
]

print("\nBest Model:")
print(best_model["Model"])
print("Balanced Accuracy:",
      best_model["Balanced Accuracy"], "%")

# Create comparison chart
plt.figure(figsize=(11, 6))

bars = plt.bar(
    df["Model"],
    df["Balanced Accuracy"]
)

plt.title("Final Model Comparison - Balanced Accuracy")
plt.xlabel("Machine Learning Models")
plt.ylabel("Balanced Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=20, ha="right")

# Display values above bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

plt.tight_layout()

plt.savefig("models/final_model_comparison.png")

plt.show()

print("\nFinal model comparison chart saved successfully!")