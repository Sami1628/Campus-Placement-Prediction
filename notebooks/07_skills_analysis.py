
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/student_placement.csv")

print("TECHNICAL SKILLS VS PLACEMENT ANALYSIS")
print("-------------------------------------")

# Display technical skills and placement
print(df[["Technical_Skills", "Placed"]])

# Calculate average technical skills
average_skills = df["Technical_Skills"].mean()

print("\nAverage Technical Skills:", round(average_skills, 2))

# Calculate average skills by placement status
skills_analysis = df.groupby("Placed")["Technical_Skills"].mean()

print("\nAverage Technical Skills by Placement Status:")
print(skills_analysis)

# Create bar chart
plt.figure(figsize=(8, 5))

skills_analysis.plot(kind="bar")

plt.title("Average Technical Skills vs Placement")
plt.xlabel("Placement Status")
plt.ylabel("Average Technical Skills")

plt.xticks(
    [0, 1],
    ["Not Placed", "Placed"],
    rotation=0
)

plt.tight_layout()

# Save chart
plt.savefig("models/technical_skills_analysis.png")

# Display chart
plt.show()

print("\nTechnical skills analysis chart saved successfully!")
