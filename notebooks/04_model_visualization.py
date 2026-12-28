
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("dataset/student_placement.csv")

# Separate input and output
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
    "Logistic Regression": joblib.load(
        "models/logistic_regression.pkl"
    ),
    "Decision Tree": joblib.load(
        "models/decision_tree.pkl"
    ),
    "Random Forest": joblib.load(
        "models/random_forest.pkl"
    )
}

# Calculate accuracy
model_names = []
accuracies = []

for name, model in models.items():

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100

    model_names.append(name)
    accuracies.append(accuracy)

# Create bar chart
plt.figure(figsize=(9, 5))

bars = plt.bar(model_names, accuracies)

# Add accuracy labels
for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height,
        f"{height:.1f}%",
        ha="center",
        va="bottom"
    )

# Chart details
plt.title("Machine Learning Model Accuracy Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy (%)")

plt.ylim(0, 110)
plt.xticks(rotation=10)

plt.tight_layout()

# Save chart
plt.savefig("models/model_comparison.png")

# Display chart
plt.show()

print("Model comparison chart saved successfully!")
