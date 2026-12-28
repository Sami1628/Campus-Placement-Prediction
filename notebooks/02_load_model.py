import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/logistic_regression.pkl")

print("Student Placement Prediction System")

# Get student details
cgpa = float(input("Enter CGPA: "))
aptitude = int(input("Enter Aptitude Score: "))
communication = int(input("Enter Communication Skills (1-10): "))
technical = int(input("Enter Technical Skills (1-10): "))
internship = int(input("Internship (1 for Yes, 0 for No): "))

# Prepare student data
student = pd.DataFrame([{
    "CGPA": cgpa,
    "Aptitude_Score": aptitude,
    "Communication_Skills": communication,
    "Technical_Skills": technical,
    "Internship": internship
}])

# Predict placement
prediction = model.predict(student)

if prediction[0] == 1:
    print("\nPrediction: Student is PLACED")
else:
    print("\nPrediction: Student is NOT PLACED")