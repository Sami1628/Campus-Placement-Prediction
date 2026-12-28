
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("dataset/synthetic_student_placement.csv")

# Separate features and target
X = df.drop(["Student_ID", "Placed"], axis=1)
y = df["Placed"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Load trained models
models = {
    "Logistic Regression": joblib.load("models/logistic_regression_500.pkl"),
    "Decision Tree": joblib.load("models/decision_tree_500.pkl"),
    "Random Forest": joblib.load("models/random_forest_500.pkl")
}

# Calculate accuracy
results = []

for name, model in models.items():

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100

    results.append({
        "Model": name,
        "Accuracy": accuracy
    })

# Create comparison DataFrame
comparison = pd.DataFrame(results)

print("500 STUDENT MODEL COMPARISON")
print("----------------------------")
print(comparison.to_string(index=False))

# Find highest accuracy
best_model = comparison.loc[
    comparison["Accuracy"].idxmax()
]

print("\nHighest Accuracy Model:")
print(best_model["Model"])
print("Accuracy:", round(best_model["Accuracy"], 2), "%")

# Create bar chart
plt.figure(figsize=(9, 5))

plt.bar(
    comparison["Model"],
    comparison["Accuracy"]
)

plt.title("ML Model Accuracy Comparison - 500 Students")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
plt.xticks(rotation=10)

plt.tight_layout()

# Save chart
plt.savefig("models/model_comparison_500.png")

plt.show()

print("\nComparison chart saved successfully!")
