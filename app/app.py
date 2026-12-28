
from flask import Flask, render_template, request, redirect, session
import joblib
import pandas as pd
from datetime import datetime

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static",
    static_url_path="/static"
)

# Secret key for storing student information between steps
app.secret_key = "student_placement_prediction_secret_key"

# Load trained Logistic Regression model
model = joblib.load("models/logistic_regression_500.pkl")


# HOME PAGE
@app.route("/")
def home():
    session.clear()
    return render_template("index.html", step="student")


# STEP 1: SUBMIT STUDENT INFORMATION
@app.route("/student-details", methods=["POST"])
def student_details():

    try:
        student_name = request.form["student_name"].strip()
        department = request.form["department"]
        branch = request.form["branch"]
        passing_date = request.form["passing_year"]

        if not student_name:
            raise ValueError("Please enter the student name.")

        if len(student_name) > 100:
            raise ValueError("Student name cannot exceed 100 characters.")

        allowed_departments = [
            "Computer Science and Engineering",
            "Electronics and Communication Engineering",
            "Electrical and Electronics Engineering",
            "Mechanical Engineering",
            "Civil Engineering",
            "Information Technology",
            "Other"
        ]

        allowed_branches = [
            "General",
            "Artificial Intelligence and Machine Learning",
            "Data Science",
            "Cyber Security",
            "Internet of Things",
            "Other"
        ]

        if department not in allowed_departments:
            raise ValueError("Please select a valid department.")

        if branch not in allowed_branches:
            raise ValueError("Please select a valid branch.")

        try:
            selected_date = datetime.strptime(
                passing_date, "%Y-%m-%d"
            ).date()
        except ValueError:
            raise ValueError("Please select a valid passing date.")

        if not 2020 <= selected_date.year <= 2035:
            raise ValueError("Select a passing year between 2020 and 2035.")

        # Store student information in session
        session["student_details"] = {
            "Student Name": student_name,
            "Department": department,
            "Branch": branch,
            "Year of Passing": selected_date.year
        }

        # Move to assignment section
        return redirect("/assignment")

    except (ValueError, TypeError, KeyError) as error:

        return render_template(
            "index.html",
            step="student",
            error=str(error)
        )


# STEP 2: ASSIGNMENT SECTION
@app.route("/assignment")
def assignment():

    if "student_details" not in session:
        return redirect("/")

    return render_template("index.html", step="assignment")


# STEP 3: SUBMIT ASSESSMENT AND PREDICT
@app.route("/predict", methods=["POST"])
def predict():

    if "student_details" not in session:
        return redirect("/")

    try:
        # GET ASSESSMENT DETAILS
        cgpa = float(request.form["cgpa"])
        aptitude = int(request.form["aptitude"])
        communication = int(request.form["communication"])
        technical = int(request.form["technical"])
        internship = int(request.form["internship"])

        # VALIDATE INPUTS
        if not 0 <= cgpa <= 10:
            raise ValueError("CGPA must be between 0 and 10.")

        if not 0 <= aptitude <= 100:
            raise ValueError("Aptitude score must be between 0 and 100.")

        if not 1 <= communication <= 10:
            raise ValueError("Communication skills must be between 1 and 10.")

        if not 1 <= technical <= 10:
            raise ValueError("Technical skills must be between 1 and 10.")

        if internship not in [0, 1]:
            raise ValueError("Please select a valid internship option.")

        # PREPARE DATA FOR ML MODEL
        student = pd.DataFrame([{
            "CGPA": cgpa,
            "Aptitude_Score": aptitude,
            "Communication_Skills": communication,
            "Technical_Skills": technical,
            "Internship": internship
        }])

        # PREDICT PLACEMENT
        prediction = model.predict(student)

        probabilities = model.predict_proba(student)[0]

        predicted_probability = probabilities[
            list(model.classes_).index(prediction[0])
        ]

        probability_percentage = round(
            predicted_probability * 100, 2
        )

        if prediction[0] == 1:
            result = "Student is predicted to be PLACED"
        else:
            result = "Student is predicted to be NOT PLACED"

        # GET STORED STUDENT INFORMATION
        student_details = session["student_details"]

        # PREPARE ASSESSMENT INFORMATION
        assessment_details = {
            "CGPA": cgpa,
            "Aptitude Score": aptitude,
            "Communication Skills": communication,
            "Technical Skills": technical,
            "Internship": "Yes" if internship == 1 else "No"
        }

        # DISPLAY FINAL RESULT AND BOTH DETAIL BLOCKS
        return render_template(
            "index.html",
            result=result,
            probability=probability_percentage,
            student_details=student_details,
            assessment_details=assessment_details
        )

    except (ValueError, TypeError, KeyError) as error:

        return render_template(
            "index.html",
            step="assignment",
            error=str(error)
        )


# START A NEW PREDICTION
@app.route("/reset")
def reset():
    session.clear()
    return redirect("/")


if __name__ == "__main__":
    app.run(debug=True)
