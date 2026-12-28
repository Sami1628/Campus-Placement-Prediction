# Campus Placement Prediction Using Machine Learning

A machine learning web application that predicts student placement outcomes based on academic performance, aptitude, communication skills, technical skills, and internship experience.

## 🌐 Live Demo

**[Visit Campus Placement Prediction Website](https://campus-placement-prediction-9024.onrender.com/)**

The application is deployed using Render and works on desktop and mobile devices.

## 📌 Project Overview

This project explores how student academic and skill-related information can be used to build a machine learning classification model.

Users can enter student details and assessment information to receive a predicted placement outcome.

**Note:** This educational project uses a synthetic dataset generated programmatically. Its predictions are experimental and should not be interpreted as actual placement chances.

## ✨ Features

## 📸 Application Screenshots

### 1. Student Information Page

![Student Information](Screenshots/Student_details.png)

### 2. Placement Assessment Page

![Placement Assessment](Screenshots/Assignment_details.png)

### 3. Prediction Result Page

![Prediction Result](Screenshots/Result_details.png)

- Student information form
- Placement assessment form
- Machine learning-based prediction
- Prediction probability display
- Student details summary
- Responsive user interface
- Desktop and mobile support

## 🛠️ Technologies Used

- Python
- Flask
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- HTML
- CSS
- Git and GitHub
- Render

## 🤖 Machine Learning Models

The project explores and compares:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

The deployed application uses the Logistic Regression model.

## 📊 Dataset Information

The project uses a synthetic dataset containing 500 student records.

Features include:

- CGPA
- Aptitude Score
- Communication Skills
- Technical Skills
- Internship Experience
- Placement Status

The dataset is artificially generated for learning and experimentation. It does not represent verified student placement records.

## 📂 Project Structure

```text
Campus_Placement_Prediction/
│
├── app/
│   └── app.py
│
├── dataset/
│   ├── student_placement.csv
│   └── synthetic_student_placement.csv
│
├── models/
│   ├── logistic_regression_500.pkl
│   ├── decision_tree_500.pkl
│   └── random_forest_500.pkl
│
├── notebooks/
│   └── Model analysis and experiments
│
├── templates/
│   └── index.html
│
├── static/
│   └── style.css
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 💻 Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/Sami1628/Campus-Placement-Prediction.git
```

### 2. Open the project folder

```bash
cd Campus-Placement-Prediction
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Flask application

```bash
python app/app.py
```

### 7. Open in your browser

```text
http://127.0.0.1:5000/
```

## 🚀 Deployment

The application is deployed on **Render**.

[Live Website](https://campus-placement-prediction-9024.onrender.com/)

## 🎯 Project Objective

The objective is to understand the application of machine learning classification algorithms, data preprocessing, model comparison, and web application development through a practical student placement prediction project.

## 👨‍💻 Author

### Project Note

Built as an educational machine learning project using Python and Flask.

GitHub: [Sami1628](https://github.com/Sami1628)

---

*Built as an educational machine learning project using Python and Flask.*
