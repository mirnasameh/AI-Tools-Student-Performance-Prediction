# AI Tools Student Performance Prediction

## Project Overview

This project aims to analyze and predict students' academic performance using machine learning techniques.

It explores the relationship between students' study habits, personal information, and AI tool usage to understand how these factors relate to academic performance.

The project uses data preprocessing, exploratory data analysis, and machine learning classification to predict students' performance levels.

## Project Objectives

- Analyze students' academic performance and study habits.
- Explore the relationship between AI tool usage and academic performance.
- Identify factors that may influence students' performance.
- Build machine learning models to classify students into performance categories.
- Compare different classification algorithms and evaluate their performance.

## Dataset

The dataset contains:

- **8,000 student records**
- **29 features**

The dataset includes information related to:

- **Student Information:** Age, gender, and educational information.
- **AI Usage:** AI tools, usage time, purposes, and dependency.
- **Study Habits:** Study hours, sleep hours, and other learning habits.
- **Academic Performance:** Exam scores, assignment averages, attendance, and final scores.
- **AI Feedback:** Accuracy, satisfaction, and time saved.

## Project Workflow

The project follows these main stages:

1. Data Collection
2. Data Merging
3. Data Cleaning
4. Exploratory Data Analysis (EDA)
5. Data Preprocessing
6. Feature Selection
7. Model Training
8. Model Evaluation
9. Model Comparison

## Data Processing

The data processing stage prepares the dataset for machine learning.

Main tasks include:

- Removing duplicate records.
- Handling missing values.
- Cleaning and standardizing column names.
- Converting columns to appropriate data types.
- Encoding categorical features.
- Scaling numerical features.

## Machine Learning – Classification

The classification task predicts students' academic performance levels.

### Target Variable

A new target column named `performance_level` is created using `final_score`.

| Final Score | Performance Level |
|---|---|
| Below 50 | Low |
| 50 to below 70 | Medium |
| 70 or above | High |

### Input Features

The models use the available student information, AI usage, study habits, and other relevant features.

The following columns are excluded:

- `student_id`: Identifier only.
- `final_score`: Used to create the target variable.
- `passed`: Existing academic outcome.
- `performance_category`: Existing category not used for the new target.
- `performance_level`: Target variable, not an input feature.

### Classification Algorithms

Two algorithms are used:

**1. K-Nearest Neighbors (KNN)**

KNN predicts a student's performance level by comparing the student with similar records in the training dataset.

**2. Logistic Regression**

Logistic Regression predicts the probability that a student belongs to each performance category and selects the most likely class.

Both models use the same training and testing data to ensure a fair comparison.

## Model Evaluation

The classification models are evaluated using:

- **Accuracy:** Measures the proportion of correctly classified students.
- **Macro F1-Score:** Measures the balance between precision and recall across all performance classes, giving each class equal importance.

Confusion matrices are also generated to visualize correct and incorrect predictions for Low, Medium, and High performance.

The models are compared to identify the better-performing algorithm.

## Project Structure

```text
AI-Tools-Student-Performance-Prediction/
│
├── data/
│   └── cleaned_dataset.xlsx
│
├── src/
│   ├── __init__.py
│   ├── data_preparation.py
│   ├── classification.py
│   └── evaluation.py
│
├── models/
│
├── results/
│   ├── figures/
│   └── metrics/
│
├── notebooks/
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Excel
- Git and GitHub

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/mirnasameh/AI-Tools-Student-Performance-Prediction.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Tools-Student-Performance-Prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Project

```bash
python main.py
```

## Expected Outputs

The project generates:

- Trained KNN and Logistic Regression models.
- Classification accuracy and Macro F1-score.
- Classification model comparison results.
- Confusion matrix visualizations.
- Saved evaluation metrics.

## Future Improvements

- Develop a regression model to predict students' numerical final scores.
- Explore additional machine learning techniques.
- Perform feature importance analysis.
- Improve model performance through hyperparameter tuning.
- Develop an interactive dashboard to present the findings.

## Repository

GitHub: [AI Tools Student Performance Prediction](https://github.com/mirnasameh/AI-Tools-Student-Performance-Prediction)

---

**Project:** AI Tools Student Performance Prediction  
**Field:** Machine Learning and Data Science  
**Task:** Student Academic Performance Classification
