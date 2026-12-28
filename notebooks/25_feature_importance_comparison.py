import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load Random Forest model
model = joblib.load("models/random_forest_500.pkl")

# Compare manually assigned weights with model importance
comparison = pd.DataFrame({
    "Feature": [
        "CGPA",
        "Aptitude Score",
        "Communication Skills",
        "Technical Skills",
        "Internship"
    ],
    "Formula Weight (%)": [25, 20, 15, 25, 15],
    "Random Forest Importance (%)": (
        model.feature_importances_ * 100
    )
})

print("FEATURE IMPORTANCE COMPARISON")
print("-----------------------------")
print(comparison.round(2).to_string(index=False))

# Create comparison chart
comparison.plot(
    x="Feature",
    y=["Formula Weight (%)", "Random Forest Importance (%)"],
    kind="bar",
    figsize=(10, 6)
)

plt.title("Formula Weights vs Random Forest Feature Importance")
plt.xlabel("Features")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=15)
plt.legend()
plt.tight_layout()

# Save chart
plt.savefig("models/feature_importance_comparison.png")

plt.show()

print("\nComparison chart saved successfully!")