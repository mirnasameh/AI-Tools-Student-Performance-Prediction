# AI Tools & Student Performance Prediction

## Project Overview

This project explores the relationship between AI tool usage, student learning behavior, and academic performance using data analysis and machine learning.

It uses student-related information, including study habits, AI usage patterns, attendance, previous academic performance, and other behavioral features to build machine learning models.

The project includes two main machine learning tasks:

1. **Classification:** Predicting a student's performance level (Low, Average, or High).
2. **Regression:** Predicting a student's numerical final score before the final exam.

The goal is to investigate how student behavior and AI usage relate to academic performance and evaluate the predictive capabilities of different machine learning algorithms.

---

## Dataset

The project uses a student dataset containing:

- **8,000 student records**
- **29 features**

The dataset includes information related to:

- Student demographics
- AI tools and platforms usage
- AI usage purposes and behavior
- Study habits
- Attendance
- Previous academic performance
- Final academic scores

### Data Processing

The project includes two main data preparation scripts:

- `mergedata.py`: Combines the original datasets using their student identifiers.
- `cleandata.py`: Cleans the merged dataset, handles missing values, removes duplicates, and prepares the data for analysis and modeling.

The cleaned dataset is saved as:

`data/cleaned_dataset.xlsx`

---

## Machine Learning Tasks

### 1. Classification – Student Performance Prediction

**Objective:** Predict the student's performance category based on available features.

The target variable is `performance_level`, created from `final_score` using the following thresholds:

| Performance Level | Final Score |
|---|---|
| Low | Below 60 |
| Average | 60 to below 80 |
| High | 80 or above |

**Algorithms:**

- Logistic Regression
- K-Nearest Neighbors (KNN)

**Evaluation Metrics:**

- Accuracy
- Precision
- Recall
- F1-score

The models are compared to evaluate their ability to classify students into the correct performance categories.

### 2. Regression – Final Score Prediction

**Objective:** Predict a student's numerical `final_score` before the final exam takes place.

The model uses information available before the final exam, such as:

- Study habits
- AI usage behavior
- Attendance
- Previous exam performance
- Assignment performance
- Other available student-related features

The target variable is `final_score`.

**Algorithms:**

- Linear Regression
- Random Forest Regressor

**Evaluation Metrics:**

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)

Lower MAE and MSE values indicate better prediction performance.

The models are compared to determine which provides more accurate numerical predictions.

---

## Data Preprocessing

Both machine learning tasks use preprocessing pipelines to prepare the input features.

The preprocessing steps include:

- Handling missing numerical values using median imputation.
- Handling missing categorical values using most-frequent imputation.
- Scaling numerical features using StandardScaler.
- Encoding categorical features using OneHotEncoder.
- Selecting a small set of the most informative transformed features inside each model pipeline.
- Splitting the dataset into training and testing sets.

The dataset is divided using an 80% training and 20% testing split, with `random_state=42`.

The preprocessing transformations are fitted within Scikit-learn pipelines to avoid fitting transformations on the test data.

Model hyperparameters (regularisation strength, KNN neighbourhood size,
random-forest settings) and the number of selected features were tuned with
5-fold cross-validation on the training split; the held-out test split is used
only for final reporting.

### Target Leakage Prevention

Features that directly reveal the prediction target are excluded.

For regression, `final_score` is the target and is not used as an input feature. Identifiers and final-performance-derived columns such as `passed` and `performance_category` are also excluded.

Previous exam and assignment scores are used only when they are available before the final exam.

---

## Project Structure

```text
AI-Tools-Student-Performance-Prediction/
│
├── app.py                          # Streamlit entry point (navigation + theme)
├── data/
│   ├── mergedata.xlsx
│   ├── Ai_Impact.xlsx
│   ├── ai_impact_student_performance_dataset.xlsx
│   └── cleaned_dataset.xlsx
│
├── src/
│   ├── app_data.py                 # cached data loading + dashboard statistics
│   ├── ui_theme.py                 # shared dark theme (HTML/CSS + Plotly styling)
│   ├── model_service.py            # cached training/evaluation of the existing models
│   ├── dashboard_page.py           # dashboard / home page
│   ├── regression_page.py          # interactive final-score prediction
│   ├── classification_page.py      # interactive performance-level prediction
│   │
│   ├── data_preparation.py
│   ├── logistic_regression.py
│   ├── knn.py
│   ├── classification_evaluation.py
│   ├── main.py
│   │
│   ├── regression_data_preparation.py
│   ├── linear_regression.py
│   ├── random_forest_regression.py
│   ├── regression_evaluation.py
│   ├── regression_main.py
│   │
│   └── results/
│       ├── figures/
│       ├── metrics/
│       └── predictions/
│
├── .streamlit/config.toml
├── requirements.txt
└── README.MD
```

---

## Interactive Dashboard (Streamlit)

`app.py` provides a dark-themed analytics workspace built on top of the existing
machine-learning modules. It does not modify any preprocessing, training or
evaluation logic — it only loads the cleaned dataset and reuses the project's
preparation and training functions (cached with Streamlit) to display live
statistics, metrics and predictions.

**Pages**

- **Dashboard** — headline KPIs, performance-band distribution, score histogram,
  AI adoption and tool usage, score-by-adoption and score-by-purpose comparisons,
  performance mix by grade level, and the strongest numerical correlations with
  `final_score`.
- **Regression** — adjust a student profile in a form and predict `final_score`
  with either Linear Regression or Random Forest. Shows MAE/MSE on the held-out
  test split, a model-comparison table and an actual-vs-predicted scatter plot.
- **Classification** — adjust a student profile in a form and predict
  `performance_level` (Low, Average, or High) with either Logistic Regression
  or KNN. Shows accuracy and weighted precision/recall/F1 on the held-out test
  split along with a side-by-side comparison of both classifiers.

All metrics are computed live from the dataset at load time; none are hard-coded.
Performance bands follow the project definition: **Low < 60**, **Average 60 to < 80**,
**High ≥ 80**. Pass rate is derived from `final_score ≥ 60` (the dataset's `passed`
column is intentionally not used because it conflicts with `final_score`).

### Run the dashboard

From the project root:

```bash
pip install -r requirements.txt
streamlit run app.py
```

Then open the local URL printed in the terminal (usually
`http://localhost:8501`). Use the sidebar to switch between pages; the current
page can also be deep-linked with `?page=dashboard`, `?page=regression` or
`?page=classification`.

---

## Running the Machine-Learning Scripts

The command-line scripts reproduce the saved figures and metrics under
`src/results/`:

```bash
# Classification (Logistic Regression + KNN)
python src/main.py

# Regression (Linear Regression + Random Forest)
python src/regression_main.py
```

---

## Notes & Limitations

- `accuracy_rating`, `satisfaction_score` and `time_saved_hours_per_week` come
  from a 288-row side file merged onto the 8,000 students and are therefore
  mostly imputed. They are kept out of the dashboard's headline charts and
  exposed only as optional inputs on the regression and classification pages.
- The classification target used throughout the project (`performance_level`)
  is derived from `final_score`; the legacy `performance_category` column uses a
  different scheme and is not used.
- The dataset is imbalanced (Low performers dominate), which is why weighted
  precision, recall and F1 are reported for classification.