# Campus Placement Prediction Using Machine Learning

## Project Overview

This project demonstrates a student placement prediction system using Machine Learning.

Users can enter academic details such as CGPA, aptitude score, communication skills, technical skills, and internship experience to receive a predicted placement category.

The project also includes data analysis, model comparison, evaluation, and a Flask-based web application.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Flask
- HTML
- CSS
- Joblib

## Dataset

This project uses a synthetic dataset containing 500 artificially generated student records.

Features:

- CGPA
- Aptitude Score
- Communication Skills
- Technical Skills
- Internship

Target:

- Placed (1)
- Not Placed (0)

**Note:** The dataset is artificially generated and does not represent actual student placement records.

## Machine Learning Models

The following models were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Scaled Logistic Regression

## Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Balanced Accuracy
- 5-Fold Stratified Cross-Validation

The best cross-validation balanced accuracy was approximately 52.26% for Logistic Regression.

The results indicate weak predictive performance and should be interpreted as an educational demonstration rather than a reliable placement prediction system.

## Web Application

The project includes a Flask web application where users can:

- Enter student academic details.
- Submit information through a form.
- View the predicted placement category.
- View the model-estimated probability.
- Review submitted student details.

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd Campus_Placement_Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Flask application

```bash
python app/app.py
```

### 5. Open in your browser

```text
http://127.0.0.1:5000/
```

## Project Structure

```text
Campus_Placement_Prediction/
│
├── app/
├── dataset/
├── models/
├── notebooks/
├── static/
├── templates/
├── requirements.txt
└── README.md
```

## Disclaimer

This project is developed for educational and demonstration purposes. It uses synthetic data, and its predictions do not represent actual placement outcomes or guarantee employment.
