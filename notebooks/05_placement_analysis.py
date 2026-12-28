
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/student_placement.csv")

# Count placed and not placed students
placement_counts = df["Placed"].value_counts().sort_index()

# Display placement statistics
placed = placement_counts.get(1, 0)
not_placed = placement_counts.get(0, 0)

print("STUDENT PLACEMENT ANALYSIS")
print("--------------------------")

print("Total Students:", len(df))
print("Placed Students:", placed)
print("Not Placed Students:", not_placed)

# Calculate percentages
placed_percentage = (placed / len(df)) * 100
not_placed_percentage = (not_placed / len(df)) * 100

print("\nPlacement Percentage:", round(placed_percentage, 2), "%")
print("Not Placed Percentage:", round(not_placed_percentage, 2), "%")

# Create pie chart
labels = ["Placed", "Not Placed"]
values = [placed, not_placed]

plt.figure(figsize=(7, 7))

plt.pie(
    values,
    labels=labels,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Student Placement Distribution")

plt.tight_layout()

# Save chart
plt.savefig("models/placement_distribution.png")

# Display chart
plt.show()

print("Placement analysis chart saved successfully!")
