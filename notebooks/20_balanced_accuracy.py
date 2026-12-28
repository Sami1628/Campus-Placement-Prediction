import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score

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
    "Baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": joblib.load("models/logistic_regression_500.pkl"),
    "Decision Tree": joblib.load("models/decision_tree_500.pkl"),
    "Random Forest": joblib.load("models/random_forest_500.pkl")
}

results = []

# Train and evaluate models
for name, model in models.items():

    if name == "Baseline":
        model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions) * 100

    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    ) * 100

    results.append({
        "Model": name,
        "Accuracy": round(accuracy, 2),
        "Balanced Accuracy": round(balanced_accuracy, 2)
    })

# Display comparison
comparison = pd.DataFrame(results)

print("MODEL EVALUATION COMPARISON")
print("---------------------------")
print(comparison.to_string(index=False))

print("\nBalanced Accuracy measures performance across both classes.")