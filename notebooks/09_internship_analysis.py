
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/student_placement.csv")

print("INTERNSHIP VS PLACEMENT ANALYSIS")
print("--------------------------------")

# Display internship and placement details
print(df[["Internship", "Placed"]])

# Count students with and without internships
internship_counts = df["Internship"].value_counts().sort_index()

print("\nInternship Distribution:")
print("Without Internship:", internship_counts.get(0, 0))
print("With Internship:", internship_counts.get(1, 0))

# Analyze placement based on internship
internship_analysis = pd.crosstab(
    df["Internship"],
    df["Placed"]
)

internship_analysis.index = ["No Internship", "Internship"]

print("\nInternship and Placement Comparison:")
print(internship_analysis)

# Calculate placement percentage
placement_percentage = pd.crosstab(
    df["Internship"],
    df["Placed"],
    normalize="index"
) * 100

print("\nPlacement Percentage:")
print(placement_percentage)

# Create bar chart
placement_percentage.plot(
    kind="bar",
    figsize=(8, 5)
)

plt.title("Internship Experience vs Placement")
plt.xlabel("Internship Experience")
plt.ylabel("Students (%)")

plt.xticks(rotation=0)
plt.legend(["Not Placed", "Placed"])

plt.tight_layout()

# Save chart
plt.savefig("models/internship_analysis.png")

# Display chart
plt.show()

print("\nInternship analysis chart saved successfully!")
