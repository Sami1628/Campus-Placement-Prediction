import pandas as pd

# Load dataset
df = pd.read_csv("dataset/student_placement.csv")

# Display first 5 records
print("First 5 Records:")
print(df.head())

# Display dataset information
print("\nDataset Information:")
df.info()

# Display number of rows and columns
print("\nDataset Shape:")
print(df.shape)

# Display statistical summary
print("\nStatistical Summary:")
print(df.describe())

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Separate input features and target variable

X = df.drop(['Student_ID', 'Placed'], axis=1)

y = df['Placed']

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nInput Shape:", X.shape)
print("Target Shape:", y.shape)

from sklearn.model_selection import train_test_split

# Split dataset into training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Display dataset shapes

print("\nTraining and Testing Data")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

from sklearn.linear_model import LogisticRegression

# Create Logistic Regression model
model = LogisticRegression()

# Train the model
model.fit(X_train, y_train)

print("\nLogistic Regression Model Trained Successfully!")

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Predict results using testing data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nActual Values:")
print(y_test.values)

print("\nPredicted Values:")
print(y_pred)

print("\nModel Accuracy:")
print(accuracy * 100, "%")

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Decision Tree Model
dt_model = DecisionTreeClassifier(random_state=42)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = accuracy_score(y_test, dt_pred)

print("\nDecision Tree Results")
print("Predictions:", dt_pred)
print("Accuracy:", dt_accuracy * 100, "%")


# Random Forest Model
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Results")
print("Predictions:", rf_pred)
print("Accuracy:", rf_accuracy * 100, "%")

import joblib

# Save trained models

joblib.dump(model, "models/logistic_regression.pkl")

joblib.dump(dt_model, "models/decision_tree.pkl")

joblib.dump(rf_model, "models/random_forest.pkl")

print("\nAll models saved successfully!")