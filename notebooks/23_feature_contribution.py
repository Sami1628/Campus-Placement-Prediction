import pandas as pd
import matplotlib.pyplot as plt

# Feature weights used in dataset generation
features = {
    "CGPA": 25,
    "Aptitude": 20,
    "Communication": 15,
    "Technical Skills": 25,
    "Internship": 15
}

# Convert into DataFrame
contribution = pd.DataFrame(
    list(features.items()),
    columns=["Feature", "Contribution (%)"]
)

print("FEATURE CONTRIBUTION ANALYSIS")
print("-----------------------------")
print(contribution.to_string(index=False))

# Plot feature contributions
plt.figure(figsize=(9, 5))

plt.bar(
    contribution["Feature"],
    contribution["Contribution (%)"]
)

plt.title("Feature Contribution in Placement Score")
plt.xlabel("Features")
plt.ylabel("Contribution (%)")
plt.ylim(0, 30)
plt.xticks(rotation=15)

plt.tight_layout()

# Save chart
plt.savefig("models/feature_contribution.png")

plt.show()

print("\nFeature contribution chart saved successfully!")