import pandas as pd

# Load synthetic dataset
df = pd.read_csv("dataset/synthetic_student_placement.csv")

# Calculate placement score using the original formula
df["Placement_Score"] = (
    (df["CGPA"] / 10) * 0.25 +
    (df["Aptitude_Score"] / 100) * 0.20 +
    (df["Communication_Skills"] / 10) * 0.15 +
    (df["Technical_Skills"] / 10) * 0.25 +
    df["Internship"] * 0.15
)

# Calculate placement probability
df["Placement_Probability"] = (
    df["Placement_Score"] * 0.85 + 0.05
)

print("PLACEMENT FORMULA ANALYSIS")
print("--------------------------")

print("\nFirst 10 Students:")
print(df[[
    "CGPA",
    "Aptitude_Score",
    "Communication_Skills",
    "Technical_Skills",
    "Internship",
    "Placement_Score",
    "Placement_Probability",
    "Placed"
]].head(10).round(3).to_string(index=False))

print("\nAverage Placement Score:")
print(round(df["Placement_Score"].mean(), 3))

print("\nAverage Placement Probability:")
print(round(df["Placement_Probability"].mean(), 3))

print("\nAverage Placement Score by Actual Generated Label:")
print(df.groupby("Placed")["Placement_Score"].mean().round(3))

print("\nFormula Analysis Completed!")