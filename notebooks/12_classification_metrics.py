
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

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

# Load model
model = joblib.load("models/logistic_regression.pkl")

# Make predictions
y_pred = model.predict(X_test)

# Calculate evaluation metrics
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

# Display results
print("MODEL EVALUATION METRICS")
print("------------------------")

print("Precision:", round(precision * 100, 2), "%")
print("Recall:", round(recall * 100, 2), "%")
print("F1-Score:", round(f1 * 100, 2), "%")

# Complete classification report
print("\nCLASSIFICATION REPORT")
print("---------------------")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Not Placed", "Placed"],
    zero_division=0
))
