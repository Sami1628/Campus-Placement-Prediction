import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import balanced_accuracy_score

# Load dataset
df = pd.read_csv("dataset/synthetic_student_placement.csv")

# Separate features and target
X = df.drop(columns=["Student_ID", "Placed"])
y = df["Placed"]

# Five-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Baseline model
baseline = DummyClassifier(strategy="most_frequent")

scores = cross_val_score(
    baseline,
    X,
    y,
    cv=cv,
    scoring="balanced_accuracy"
)

print("BASELINE FIVE-FOLD CROSS-VALIDATION")
print("-----------------------------------")

for i, score in enumerate(scores, start=1):
    print(f"Fold {i} Balanced Accuracy: {score * 100:.2f}%")

print("\nBaseline Average Balanced Accuracy:",
      round(scores.mean() * 100, 2), "%")