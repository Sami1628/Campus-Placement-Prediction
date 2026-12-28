import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load trained Random Forest model
model = joblib.load("models/random_forest_500.pkl")

# Feature names
feature_names = [
    "CGPA",
    "Aptitude_Score",
    "Communication_Skills",
    "Technical_Skills",
    "Internship"
]

# Get feature importance
importance = model.feature_importances_

# Create DataFrame
importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
})

# Sort by importance
importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)

print("RANDOM FOREST FEATURE IMPORTANCE")
print("--------------------------------")
print(importance_df.to_string(index=False))

# Create chart
plt.figure(figsize=(9, 5))

plt.bar(
    importance_df["Feature"],
    importance_df["Importance"]
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.xticks(rotation=15)

plt.tight_layout()

# Save chart
plt.savefig("models/random_forest_feature_importance.png")

plt.show()

print("\nFeature importance chart saved successfully!")