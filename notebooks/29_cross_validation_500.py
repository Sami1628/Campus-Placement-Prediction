import pandas as pd
import joblib

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import make_scorer, balanced_accuracy_score

# Load dataset
df = pd.read_csv("dataset/synthetic_student_placement.csv")

# Separate features and target
X = df.drop(["Student_ID", "Placed"], axis=1)
y = df["Placed"]

# Load models
models = {
    "Logistic Regression": joblib.load("models/logistic_regression_500.pkl"),
    "Decision Tree": joblib.load("models/decision_tree_500.pkl"),
    "Random Forest": joblib.load("models/random_forest_500.pkl"),
    "Scaled Logistic Regression": joblib.load(
        "models/scaled_logistic_regression_500.pkl"
    )
}

# Create 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Balanced accuracy scorer
scorer = make_scorer(balanced_accuracy_score)

print("500 STUDENT 5-FOLD CROSS-VALIDATION")
print("-----------------------------------")

for name, model in models.items():

    scores = cross_val_score(
        model,
        X,
        y,
        cv=cv,
        scoring=scorer
    )

    print("\n" + name)
    print("-" * len(name))

    for i, score in enumerate(scores, start=1):
        print(f"Fold {i} Balanced Accuracy: {score * 100:.2f}%")

    print(
        "Average Balanced Accuracy:",
        round(scores.mean() * 100, 2),
        "%"
    )

print("\nCross-validation completed successfully!")