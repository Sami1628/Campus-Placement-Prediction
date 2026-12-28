import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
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

# Load both models
models = {
    "Original Logistic Regression":
        joblib.load("models/logistic_regression_500.pkl"),

    "Scaled Logistic Regression":
        joblib.load("models/scaled_logistic_regression_500.pkl")
}

results = []

# Evaluate models
for name, model in models.items():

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

print("ORIGINAL VS SCALED MODEL COMPARISON")
print("-----------------------------------")
print(comparison.to_string(index=False))

print("\nComparison completed successfully!")