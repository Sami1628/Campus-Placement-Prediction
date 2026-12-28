
import pandas as pd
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
logistic_model = joblib.load("models/logistic_regression.pkl")
decision_tree_model = joblib.load("models/decision_tree.pkl")
random_forest_model = joblib.load("models/random_forest.pkl")

# Make predictions
logistic_pred = logistic_model.predict(X_test)
decision_tree_pred = decision_tree_model.predict(X_test)
random_forest_pred = random_forest_model.predict(X_test)

# Calculate accuracy
logistic_accuracy = accuracy_score(y_test, logistic_pred)
decision_tree_accuracy = accuracy_score(y_test, decision_tree_pred)
random_forest_accuracy = accuracy_score(y_test, random_forest_pred)

# Display comparison
comparison = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest"
    ],
    "Accuracy": [
        logistic_accuracy * 100,
        decision_tree_accuracy * 100,
        random_forest_accuracy * 100
    ]
})

print("\nMODEL PERFORMANCE COMPARISON")
print("----------------------------")
print(comparison.to_string(index=False))

# Identify highest accuracy
best_model = comparison.loc[
    comparison["Accuracy"].idxmax()
]

print("\nBest Model based on this test split:")
print(best_model["Model"])
print("Accuracy:", best_model["Accuracy"], "%")
