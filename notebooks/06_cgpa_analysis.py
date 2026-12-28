
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/student_placement.csv")

# Display CGPA and placement details
print("CGPA VS PLACEMENT ANALYSIS")
print("--------------------------")

print(df[["CGPA", "Placed"]])

# Calculate average CGPA
average_cgpa = df["CGPA"].mean()

print("\nAverage CGPA:", round(average_cgpa, 2))

# Calculate average CGPA by placement status
placement_analysis = df.groupby("Placed")["CGPA"].mean()

print("\nAverage CGPA by Placement Status:")
print(placement_analysis)

# Create scatter plot
plt.figure(figsize=(8, 5))

plt.scatter(
    df["CGPA"],
    df["Placed"]
)

plt.title("CGPA vs Student Placement")
plt.xlabel("CGPA")
plt.ylabel("Placement Status")

plt.yticks([0, 1], ["Not Placed", "Placed"])

plt.grid(True)
plt.tight_layout()

# Save chart
plt.savefig("models/cgpa_placement_analysis.png")

# Display chart
plt.show()

print("\nCGPA analysis chart saved successfully!")
