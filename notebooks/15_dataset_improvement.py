
import pandas as pd

# Load the new synthetic dataset
df = pd.read_csv("dataset/synthetic_student_placement.csv")

print("500 STUDENT DATASET QUALITY CHECK")
print("---------------------------------")

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nDuplicate Student IDs:")
print(df["Student_ID"].duplicated().sum())

print("\nScore Ranges:")
print(df[[
    "CGPA",
    "Aptitude_Score",
    "Communication_Skills",
    "Technical_Skills"
]].describe())

print("\nPlacement Distribution:")
print(df["Placed"].value_counts())

print("\nDataset Inspection Completed!")
