
import pandas as pd
import joblib

from sklearn.model_selection import cross_val_score, StratifiedKFold

# Load dataset
df = pd.read_csv("dataset/student_placement.csv")

# Separate input features and target
X = df.drop(["Student_ID", "Placed"], axis=1)
y = df["Placed"]

# Load Logistic Regression model
model = joblib.load("models/logistic_regression.pkl")

# Create 5-fold cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Perform cross-validation
scores = cross_val_score(
    model,
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

# Display individual fold scores
print("5-FOLD CROSS-VALIDATION")
print("-----------------------")

for i, score in enumerate(scores, start=1):
    print(f"Fold {i} Accuracy: {score * 100:.2f}%")

# Calculate average accuracy
average_accuracy = scores.mean() * 100

print("\nAverage Cross-Validation Accuracy:")
print(round(average_accuracy, 2), "%")
