
import pandas as pd
import joblib

from sklearn.model_selection import cross_val_score, StratifiedKFold

# Load dataset
df = pd.read_csv("dataset/student_placement.csv")

# Separate input and target
X = df.drop(["Student_ID", "Placed"], axis=1)
y = df["Placed"]

# Load trained models
models = {
    "Logistic Regression": joblib.load("models/logistic_regression.pkl"),
    "Decision Tree": joblib.load("models/decision_tree.pkl"),
    "Random Forest": joblib.load("models/random_forest.pkl")
}

# Create 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Store model results
results = []

print("CROSS-VALIDATION MODEL COMPARISON")
print("---------------------------------")

# Evaluate each model
for name, model in models.items():

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring="accuracy"
    )

    average_accuracy = scores.mean() * 100

    results.append({
        "Model": name,
        "Average Accuracy": round(average_accuracy, 2)
    })

    print("\nModel:", name)
    print("Fold Scores:", scores * 100)
    print("Average Accuracy:", round(average_accuracy, 2), "%")

# Create comparison table
comparison = pd.DataFrame(results)

print("\nFINAL MODEL COMPARISON")
print("----------------------")
print(comparison.to_string(index=False))

# Find highest average accuracy
best_model = comparison.loc[
    comparison["Average Accuracy"].idxmax()
]

print("\nHighest Average Accuracy:")
print(best_model["Model"])
print(best_model["Average Accuracy"], "%")
