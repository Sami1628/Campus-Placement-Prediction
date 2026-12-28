import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/synthetic_student_placement.csv")

# Calculate placement score
df["Placement_Score"] = (
    (df["CGPA"] / 10) * 0.25 +
    (df["Aptitude_Score"] / 100) * 0.20 +
    (df["Communication_Skills"] / 10) * 0.15 +
    (df["Technical_Skills"] / 10) * 0.25 +
    df["Internship"] * 0.15
)

# Separate placement groups
placed = df[df["Placed"] == 1]["Placement_Score"]
not_placed = df[df["Placed"] == 0]["Placement_Score"]

# Display average scores
print("PLACEMENT SCORE COMPARISON")
print("--------------------------")

print("Average Score - Placed:", round(placed.mean(), 3))
print("Average Score - Not Placed:", round(not_placed.mean(), 3))

# Create histogram
plt.figure(figsize=(9, 5))

plt.hist(
    not_placed,
    bins=15,
    alpha=0.6,
    label="Not Placed"
)

plt.hist(
    placed,
    bins=15,
    alpha=0.6,
    label="Placed"
)

plt.title("Placement Score Distribution")
plt.xlabel("Placement Score")
plt.ylabel("Number of Students")
plt.legend()

plt.tight_layout()

# Save chart
plt.savefig("models/placement_score_distribution.png")

plt.show()

print("\nPlacement score chart saved successfully!")