
from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(
    __name__,
    template_folder="../templates",
    static_folder="../static",
    static_url_path="/static"
)

# Load Logistic Regression model trained on 500 synthetic records
model = joblib.load("models/logistic_regression_500.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Get student details
        cgpa = float(request.form["cgpa"])
        aptitude = int(request.form["aptitude"])
        communication = int(request.form["communication"])
        technical = int(request.form["technical"])
        internship = int(request.form["internship"])

        # Validate inputs
        if not 0 <= cgpa <= 10:
            raise ValueError("CGPA must be between 0 and 10.")

        if not 0 <= aptitude <= 100:
            raise ValueError("Aptitude score must be between 0 and 100.")

        if not 1 <= communication <= 10:
            raise ValueError("Communication skills must be between 1 and 10.")

        if not 1 <= technical <= 10:
            raise ValueError("Technical skills must be between 1 and 10.")

        if internship not in [0, 1]:
            raise ValueError("Select a valid internship option.")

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

        # Get model-estimated probabilities
        probabilities = model.predict_proba(student)[0]

        # Find probability for the predicted class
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

        # Student details
        student_details = {
            "CGPA": cgpa,
            "Aptitude Score": aptitude,
            "Communication Skills": communication,
            "Technical Skills": technical,
            "Internship": "Yes" if internship == 1 else "No"
        }

        return render_template(
            "index.html",
            result=result,
            probability=probability_percentage,
            student_details=student_details
        )

    except (ValueError, TypeError, KeyError) as error:
        return render_template(
            "index.html",
            error=str(error)
        )


if __name__ == "__main__":
    app.run(debug=True)
