
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("dataset/student_placement.csv")

print("COMMUNICATION SKILLS VS PLACEMENT ANALYSIS")
print("------------------------------------------")

# Display communication skills and placement
print(df[["Communication_Skills", "Placed"]])

# Calculate average communication skills
average_communication = df["Communication_Skills"].mean()

print(
    "\nAverage Communication Skills:",
    round(average_communication, 2)
)

# Calculate average communication by placement status
communication_analysis = df.groupby("Placed")[
    "Communication_Skills"
].mean()

print("\nAverage Communication Skills by Placement Status:")
print(communication_analysis)

# Create bar chart
plt.figure(figsize=(8, 5))

communication_analysis.plot(kind="bar")

plt.title("Average Communication Skills vs Placement")
plt.xlabel("Placement Status")
plt.ylabel("Average Communication Skills")

plt.xticks(
    [0, 1],
    ["Not Placed", "Placed"],
    rotation=0
)

plt.tight_layout()

# Save chart
plt.savefig("models/communication_analysis.png")

# Display chart
plt.show()

print("\nCommunication analysis chart saved successfully!")
