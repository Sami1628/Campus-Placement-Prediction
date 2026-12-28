
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load 500 student records
df = pd.read_csv("dataset/synthetic_student_placement.csv")

# Separate input features and target
X = df.drop(["Student_ID", "Placed"], axis=1)
y = df["Placed"]

# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("DATASET SPLIT")
print("-------------")
print("Total Records:", len(df))
print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))

# Create models
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

# Train and evaluate models
for name, model in models.items():

    print("\n" + name.upper())
    print("-" * 30)

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)

    print("Accuracy:", round(accuracy * 100, 2), "%")

    # Classification report
    print("\nClassification Report:")
    print(classification_report(
        y_test,
        y_pred,
        target_names=["Not Placed", "Placed"],
        zero_division=0
    ))

    # Save trained model separately
    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/{filename}_500.pkl"
    )

    print("Model saved successfully!")

print("\nALL THREE MODELS TRAINED SUCCESSFULLY!")
