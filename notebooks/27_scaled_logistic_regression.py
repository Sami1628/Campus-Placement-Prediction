import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report
)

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

# Create pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions) * 100

balanced_accuracy = balanced_accuracy_score(
    y_test, predictions
) * 100

print("SCALED LOGISTIC REGRESSION")
print("-------------------------")

print("Accuracy:", round(accuracy, 2), "%")
print("Balanced Accuracy:", round(balanced_accuracy, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    target_names=["Not Placed", "Placed"],
    zero_division=0
))

# Save model
joblib.dump(model, "models/scaled_logistic_regression_500.pkl")

print("\nScaled Logistic Regression model saved successfully!")