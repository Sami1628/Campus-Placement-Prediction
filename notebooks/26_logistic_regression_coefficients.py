import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Load Logistic Regression model
model = joblib.load("models/logistic_regression_500.pkl")

# Feature names
feature_names = [
    "CGPA",
    "Aptitude Score",
    "Communication Skills",
    "Technical Skills",
    "Internship"
]

# Extract coefficients
coefficients = model.coef_[0]

# Create DataFrame
coefficient_df = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

# Sort by coefficient
coefficient_df = coefficient_df.sort_values(
    by="Coefficient",
    ascending=False
)

print("LOGISTIC REGRESSION COEFFICIENT ANALYSIS")
print("----------------------------------------")
print(coefficient_df.round(4).to_string(index=False))

# Visualize coefficients
plt.figure(figsize=(9, 5))

plt.bar(
    coefficient_df["Feature"],
    coefficient_df["Coefficient"]
)

plt.axhline(y=0, linestyle="--")

plt.title("Logistic Regression Feature Coefficients")
plt.xlabel("Features")
plt.ylabel("Coefficient Value")
plt.xticks(rotation=15)

plt.tight_layout()

# Save chart
plt.savefig("models/logistic_regression_coefficients.png")

plt.show()

print("\nCoefficient chart saved successfully!")