import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report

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

# Create baseline model
baseline_model = DummyClassifier(strategy="most_frequent")

# Train baseline model
baseline_model.fit(X_train, y_train)

# Make predictions
predictions = baseline_model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions) * 100

print("BASELINE MODEL EVALUATION")
print("-------------------------")

print("Baseline Strategy: Always predict the most frequent class")
print("Baseline Accuracy:", round(accuracy, 2), "%")

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    target_names=["Not Placed", "Placed"],
    zero_division=0
))