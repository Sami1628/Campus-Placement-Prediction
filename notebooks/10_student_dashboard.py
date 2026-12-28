
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/student_placement.csv")

# Display dashboard heading
print("=" * 45)
print("       STUDENT PLACEMENT DASHBOARD")
print("=" * 45)

# Overall statistics
total_students = len(df)
placed_students = (df["Placed"] == 1).sum()
not_placed_students = (df["Placed"] == 0).sum()

print("\nOVERALL STATISTICS")
print("------------------")
print("Total Students:", total_students)
print("Placed Students:", placed_students)
print("Not Placed Students:", not_placed_students)

print("\nAVERAGE STUDENT SCORES")
print("----------------------")
print("Average CGPA:", round(df["CGPA"].mean(), 2))
print("Average Aptitude:", round(df["Aptitude_Score"].mean(), 2))
print("Average Technical Skills:", round(df["Technical_Skills"].mean(), 2))
print("Average Communication Skills:", round(df["Communication_Skills"].mean(), 2))

# Create dashboard with multiple charts
fig, axes = plt.subplots(2, 2, figsize=(12, 9))

# Chart 1: Placement distribution
placement_counts = df["Placed"].value_counts().sort_index()

axes[0, 0].pie(
    [placement_counts.get(1, 0), placement_counts.get(0, 0)],
    labels=["Placed", "Not Placed"],
    autopct="%1.1f%%",
    startangle=90
)

axes[0, 0].set_title("Placement Distribution")

# Chart 2: CGPA comparison
df.groupby("Placed")["CGPA"].mean().plot(
    kind="bar",
    ax=axes[0, 1]
)

axes[0, 1].set_title("Average CGPA by Placement")
axes[0, 1].set_xlabel("Placement Status")
axes[0, 1].set_ylabel("Average CGPA")
axes[0, 1].set_xticklabels(["Not Placed", "Placed"], rotation=0)

# Chart 3: Technical skills comparison
df.groupby("Placed")["Technical_Skills"].mean().plot(
    kind="bar",
    ax=axes[1, 0]
)

axes[1, 0].set_title("Technical Skills by Placement")
axes[1, 0].set_xlabel("Placement Status")
axes[1, 0].set_ylabel("Average Technical Skills")
axes[1, 0].set_xticklabels(["Not Placed", "Placed"], rotation=0)

# Chart 4: Internship comparison
internship_data = pd.crosstab(
    df["Internship"],
    df["Placed"],
    normalize="index"
) * 100

internship_data.plot(
    kind="bar",
    ax=axes[1, 1]
)

axes[1, 1].set_title("Internship vs Placement")
axes[1, 1].set_xlabel("Internship (0 = No, 1 = Yes)")
axes[1, 1].set_ylabel("Students (%)")
axes[1, 1].set_xticklabels(["No", "Yes"], rotation=0)
axes[1, 1].legend(["Not Placed", "Placed"])

# Adjust layout
plt.suptitle(
    "Student Placement Analysis Dashboard",
    fontsize=16
)

plt.tight_layout()

# Save dashboard
plt.savefig("models/student_dashboard.png")

# Display dashboard
plt.show()

print("\nDashboard saved successfully!")
