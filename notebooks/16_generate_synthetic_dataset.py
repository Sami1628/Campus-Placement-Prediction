
import pandas as pd
import numpy as np

# Set random seed for reproducible results
np.random.seed(42)

# Number of students
total_students = 500

# Generate student details
student_ids = range(1, total_students + 1)

cgpa = np.round(np.random.uniform(5.0, 10.0, total_students), 2)

aptitude = np.random.randint(40, 101, total_students)

communication = np.random.randint(1, 11, total_students)

technical = np.random.randint(1, 11, total_students)

internship = np.random.randint(0, 2, total_students)

# Calculate a simulated placement score
placement_score = (
    (cgpa / 10) * 0.25 +
    (aptitude / 100) * 0.20 +
    (communication / 10) * 0.15 +
    (technical / 10) * 0.25 +
    internship * 0.15
)

# Generate simulated placement outcomes
probability = np.clip(
    placement_score * 0.85 + 0.05,
    0.05,
    0.95
)

placed = np.random.binomial(1, probability)

# Create DataFrame
df = pd.DataFrame({
    "Student_ID": student_ids,
    "CGPA": cgpa,
    "Aptitude_Score": aptitude,
    "Communication_Skills": communication,
    "Technical_Skills": technical,
    "Internship": internship,
    "Placed": placed
})

# Save synthetic dataset
df.to_csv(
    "dataset/synthetic_student_placement.csv",
    index=False
)

# Display results
print("SYNTHETIC DATASET GENERATED")
print("---------------------------")

print("\nDataset Shape:")
print(df.shape)

print("\nFirst 10 Records:")
print(df.head(10))

print("\nPlacement Distribution:")
print(df["Placed"].value_counts())

print("\nPlacement Percentage:")
print(
    (df["Placed"].value_counts(normalize=True) * 100).round(2)
)

print("\nDataset saved successfully!")
